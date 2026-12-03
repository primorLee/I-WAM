"""Exact robot-window caching and bounded CPU-only input lookahead.

Lookahead uses a private Python RNG. Only taking a prepared microbatch commits
its RNG state; saving/restoring never consumes or skips a pending microbatch.
"""
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch


LATENT_RECIPE = 'Wan2.2-48-1shistory-4sfuture-v1'


def latent_cache_path(cfg, source_sha256, source_indices):
    # Intentionally identical to the existing cache key, including JSON spaces.
    key = hashlib.sha256(json.dumps([source_sha256, source_indices,
        cfg['height'], cfg['width'], LATENT_RECIPE]).encode()).hexdigest()
    return Path(cfg['latent_cache']) / (key + '.pt')


def load_robot_latent(cfg, source_sha256, source_indices):
    path = latent_cache_path(cfg, source_sha256, source_indices)
    if not path.is_file():
        return None
    latent = torch.load(path, map_location='cpu', weights_only=True)
    expected = (1, 48, 31, cfg['height']//16, cfg['width']//16)
    if not isinstance(latent, torch.Tensor) or latent.shape != expected:
        raise ValueError('Robot latent cache has an invalid shape: ' + str(path))
    if not latent.is_floating_point() or not torch.isfinite(latent).all():
        raise ValueError('Robot latent cache contains invalid values: ' + str(path))
    return latent


def move_cached_sample(sample, device):
    """Transfer only immutable tokens here; CPU decoding never touches CUDA."""
    result = dict(sample)
    result['cached_tokens'] = {
        side: (values.to(device=device, dtype=torch.float32), metadata)
        for side, (values, metadata) in sample['cached_tokens'].items()}
    result['teacher'] = {
        side: {m[:3]: v for m, v in zip(metadata, values)}
        for side, (values, metadata) in result['cached_tokens'].items()}
    return result


@torch.no_grad()
def encode_robot_latents(vae, cfg, samples, device, batch_size=1):
    """Cache the original unmasked 1+4-second target, without crop changes."""
    began = time.monotonic()
    latents = [None] * len(samples)
    missing = []
    for i, sample in enumerate(samples):
        cached = sample.get('robot_latent')
        if cached is None:
            cached = load_robot_latent(cfg, sample['source_sha256'], sample['robot_source_indices'])
        if cached is None:
            if sample['robot_rgb'] is None:
                raise ValueError('An uncached robot window has no source pixels')
            missing.append(i)
        else:
            latents[i] = cached.to(device)
    hits = len(samples) - len(missing)
    for offset in range(0, len(missing), batch_size):
        group = missing[offset:offset + batch_size]
        if len(group) == 1:
            sample = samples[group[0]]
            pixels = torch.from_numpy(sample['robot_rgb']).permute(3, 0, 1, 2).to(device).float()/127.5-1
            with torch.autocast(device.type, dtype=torch.bfloat16):
                encoded = torch.stack(vae.encode([pixels])).detach()
            outputs = [encoded]
        else:
            pixels = torch.stack([torch.from_numpy(samples[i]['robot_rgb']).permute(3, 0, 1, 2)
                                  for i in group]).to(device).float()/127.5-1
            # Native encode(list) serializes videos. Its underlying causal
            # encoder supports a real batch, with independent caches per item.
            # Match the wrapper's precision; FP32 here intentionally disables
            # the surrounding BF16 context used by the trainable transformer.
            with torch.autocast(device.type, dtype=vae.dtype, enabled=vae.dtype!=torch.float32):
                encoded = vae.model.encode(pixels, vae.scale).float().detach()
            outputs = [encoded[j:j+1] for j in range(len(group))]
        del pixels
        for i, latent in zip(group, outputs):
            expected = (1, 48, 31, cfg['height']//16, cfg['width']//16)
            if latent.shape != expected:
                raise ValueError('Encoded robot latent does not match the original temporal contract')
            path = latent_cache_path(cfg, samples[i]['source_sha256'], samples[i]['robot_source_indices'])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
            # Own CPU storage avoids serializing an entire batch through a view.
            torch.save(latent.cpu().clone(), tmp)
            tmp.replace(path)
            latents[i] = latent
    return latents, dict(vae_cache_hit_fraction=hits/len(samples),
                         vae_prepare_seconds=time.monotonic()-began,
                         vae_encode_batch=float(batch_size))


class OrderedCPUInputPrefetch:
    """One future microbatch; prepare(key, private_rng) must be CPU-only."""
    def __init__(self, prepare):
        self.prepare = prepare
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='qc-input')
        self.future = None
        self.key = None
        self.before = None
        self.closed = False

    def _work(self, key, before):
        rng = random.Random()
        rng.setstate(before)
        began = time.monotonic()
        value = self.prepare(key, rng)
        return value, rng.getstate(), time.monotonic() - began

    def submit(self, key):
        assert not self.closed and self.future is None
        self.key, self.before = key, random.getstate()
        self.future = self.executor.submit(self._work, key, self.before)

    def take(self, key):
        if self.future is None:
            self.submit(key)
        assert self.key == key, 'Prefetch changed the sampling order'
        assert random.getstate() == self.before, 'Global Python RNG changed during CPU lookahead'
        value, after, seconds = self.future.result()
        random.setstate(after)
        self.future = self.key = self.before = None
        return value, seconds

    def pause(self):
        # Finish CPU work before validation, pool mutation or a checkpoint. The
        # unconsumed RNG state stays private, and the result may still be reused.
        if self.future is not None:
            self.future.result()

    def discard(self):
        self.pause()
        self.future = self.key = self.before = None

    def close(self):
        if not self.closed:
            self.executor.shutdown(wait=True, cancel_futures=False)
            self.future = self.key = self.before = None
            self.closed = True
