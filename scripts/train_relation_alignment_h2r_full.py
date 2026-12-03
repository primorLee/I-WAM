"""All-H2R relation alignment, with auditable coverage and restartable sampling."""
import argparse
from collections import Counter, OrderedDict
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from relation_progress_alignment_pilot import (
    RelationTemporalAdapter, load_dtw, objective, pack_batch, sample_indices,
    save_json, self_test, sha,
)


class Corpus:
    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, out
        rows = json.loads(Path(cfg['manifest']).read_text())['records']
        self.rows = {r['episode_id']: r for r in rows if r['split'] in ('train', 'validation')}
        train = {r['source_sha256'] for r in rows if r['split'] == 'train'}
        heldout = {r['source_sha256'] for r in rows if r['split'] in ('validation', 'test', 'quarantine')}
        assert not train & heldout, 'Source hash crosses train/held-out boundary'
        self.expected = Counter(r['split'] for r in self.rows.values())
        self.ready, self.memory, self.verified = {}, OrderedDict(), {}
        self.scan()

    def scan(self):
        root = Path(self.cfg['relation_cache']); missing = []
        for key, row in self.rows.items():
            if key in self.ready:
                continue
            path = root / row['cache_name']; receipt = path.with_suffix('.json')
            if not path.is_file() or not receipt.is_file():
                missing.append({'episode_id': key, 'task': row['task'], 'split': row['split'], 'reason': 'relation_cache_not_ready'})
                continue
            meta = json.loads(receipt.read_text())
            assert meta['source_sha256'] == row['source_sha256'] and meta['episode_id'] == key
            assert meta['feature_width'] == 512 and meta['bytes'] == path.stat().st_size
            assert meta['frames'] >= 8
            self.ready[key] = meta
        save_json(self.out/'data_status.json', {
            'expected': dict(self.expected),
            'ready': dict(Counter(self.rows[k]['split'] for k in self.ready)),
            'missing': missing, 'updated_unix': time.time(), 'test_split_used': False,
            'integrity_policy': 'receipt identity/size checked at admission; full SHA and tensor metadata checked before first training or validation use',
        })

    def keys(self, split):
        return sorted(k for k in self.ready if self.rows[k]['split'] == split)

    def get(self, key):
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        row = self.rows[key]; path = Path(self.cfg['relation_cache'])/row['cache_name']
        if key not in self.verified:
            assert sha(path) == self.ready[key]['sha256'], f'Cache SHA mismatch: {key}'
        p = torch.load(path, map_location='cpu', weights_only=False)
        assert p['source_sha256'] == row['source_sha256'] and p['episode_id'] == key and p['split'] == row['split']
        assert p['schema'] == 'progress_relation512_v1' and p['feature_width'] == 512
        indices = p['source_indices'].numpy()
        assert len(indices) >= 8 and np.all(np.diff(indices) > 0)
        item = {'row': row, 'indices': indices, 'frame_count': int(p['source_frame_count'])}
        for side in ('human', 'robot'):
            s = p[side]
            assert s['features'].shape[1] == 512 and torch.isfinite(s['features']).all()
            frames = [s['features'][a:b].float() for a, b in zip(s['offsets'][:-1], s['offsets'][1:])]
            assert len(frames) == len(indices) and all(len(f) > 0 for f in frames)
            item[side] = frames
        self.verified[key] = self.ready[key]['sha256']
        self.memory[key] = item
        while len(self.memory) > self.cfg['memory_cache_episodes']:
            self.memory.popitem(last=False)
        return item


class EpochSampler:
    def __init__(self, corpus, rng):
        self.corpus, self.rng = corpus, rng
        self.epoch, self.cursor, self.order, self.visits = -1, 0, [], Counter()
        self.history = []

    def take(self, count):
        result = []
        while len(result) < count:
            if self.cursor == len(self.order):
                self.corpus.scan()
                keys = self.corpus.keys('train')
                if not keys:
                    raise RuntimeError('No H2R training cache is ready')
                self.order = [keys[i] for i in self.rng.permutation(len(keys))]
                self.epoch += 1; self.cursor = 0
                self.history.append({'epoch': self.epoch, 'episodes': len(keys), 'time': time.time()})
            n = min(count-len(result), len(self.order)-self.cursor)
            part = self.order[self.cursor:self.cursor+n]
            self.visits.update(part); result.extend(part); self.cursor += n
        return result

    def state(self):
        return {'epoch': self.epoch, 'cursor': self.cursor, 'order': self.order,
                'visits': dict(self.visits), 'history': self.history}

    def restore(self, state):
        self.epoch, self.cursor, self.order = state['epoch'], state['cursor'], state['order']
        self.visits, self.history = Counter(state['visits']), state['history']


def stratified_fixed_validation(corpus, count, seed):
    rng = np.random.default_rng(seed)
    buckets = {}
    for key in corpus.keys('validation'):
        buckets.setdefault(corpus.rows[key]['task'], []).append(key)
    for keys in buckets.values():
        rng.shuffle(keys)
    selected = []
    while len(selected) < count and any(buckets.values()):
        for task in sorted(buckets):
            if buckets[task] and len(selected) < count:
                selected.append(buckets[task].pop())
    return selected


def learning_rate_at(cfg, step):
    horizon = cfg.get('lr_schedule_steps', cfg['steps'])
    warmup = cfg['warmup_steps']
    if step <= warmup:
        return cfg['learning_rate'] * min(1.0, step / warmup)
    fraction = min(1.0, max(0.0, (step - warmup) / (horizon - warmup)))
    factor = cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * (1 + math.cos(math.pi * fraction)) / 2
    return cfg['learning_rate'] * factor


@torch.inference_mode()
def validate(model, corpus, keys, cfg, dtw, device):
    model.eval(); summed = Counter(); count = 0
    for offset in range(0, len(keys), cfg['microbatch_size']):
        items = [corpus.get(k) for k in keys[offset:offset+cfg['microbatch_size']]]
        indices = [sample_indices(len(p['indices']), cfg['sample_frames']) for p in items]
        x, mx, px = pack_batch(items, 'human', indices, device)
        y, my, py = pack_batch(items, 'robot', indices, device)
        _, met = objective(model(x, mx), model(y, my), px, py, cfg, dtw)
        for k, v in met.items():
            summed[k] += v*len(items)
        count += len(items)
    return {**{k: v/max(1, count) for k, v in summed.items()}, 'evaluated_pairs': count}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true'); parser.add_argument('--self-test-only', action='store_true')
    args = parser.parse_args(); cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg['output']); out.mkdir(parents=True, exist_ok=True)
    lock = (out/'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'complete.json').exists():
        raise RuntimeError('Completed run is immutable; use a new output path')
    torch.set_num_threads(cfg['cpu_threads']); device = torch.device(cfg['device'])
    torch.cuda.set_device(device); torch.cuda.set_per_process_memory_fraction(cfg['gpu_memory_limit_fraction'], device)
    dtw = load_dtw(cfg['host_smooth_dtw'])
    if args.self_test_only:
        result = self_test(cfg, dtw, device); save_json(out/'self_test.json', result); print(result); return
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    state = {'phase': 'loading_dataset', 'pid': os.getpid(), 'step': 0, 'config': cfg, 'started_unix': time.time()}
    save_json(out/'status.json', state)
    corpus = Corpus(cfg, out); rng = np.random.default_rng(cfg['seed']); sampler = EpochSampler(corpus, rng)
    model = RelationTemporalAdapter(cfg['hidden_dim']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    start = 0; fixed = stratified_fixed_validation(corpus, cfg['validation_fixed_pairs'], cfg['seed'])
    if args.resume:
        ckpt = torch.load(out/'latest.pt', map_location='cpu', weights_only=False)
        assert ckpt['source_manifest_sha256'] == sha(cfg['manifest'])
        previous_cfg = ckpt['config']
        changeable = {'microbatch_size', 'steps', 'lr_schedule_steps'}
        comparable_old = {k: v for k, v in previous_cfg.items() if k not in changeable}
        comparable_new = {k: v for k, v in cfg.items() if k not in changeable}
        assert comparable_old == comparable_new, 'Resume configuration differs beyond execution microbatch or budget extension'
        assert cfg['steps'] >= previous_cfg['steps'] >= ckpt['step'], 'Cannot shorten an existing training budget'
        old_horizon = previous_cfg.get('lr_schedule_steps', previous_cfg['steps'])
        assert cfg.get('lr_schedule_steps', cfg['steps']) == old_horizon, 'Continuation must preserve the previous LR schedule'
        if previous_cfg['microbatch_size'] != cfg['microbatch_size']:
            with (out/'execution_changes.jsonl').open('a') as f:
                f.write(json.dumps({'resume_step': ckpt['step'], 'time': time.time(),
                    'old_microbatch': previous_cfg['microbatch_size'], 'new_microbatch': cfg['microbatch_size'],
                    'effective_batch': cfg['batch_size'], 'learning_rate_schedule_changed': False})+'\n')
        model.load_state_dict(ckpt['model']); optimizer.load_state_dict(ckpt['optimizer'])
        rng.bit_generator.state = ckpt['numpy_rng_state']; torch.set_rng_state(ckpt['torch_rng_state'])
        torch.cuda.set_rng_state(ckpt['cuda_rng_state'], device); sampler.restore(ckpt['sampler'])
        fixed, start = ckpt['validation_fixed'], ckpt['step']
        state.update(phase='resuming', step=start, resumed_from_step=start,
                     target_step=cfg['steps'], optimizer_learning_rates=[g['lr'] for g in optimizer.param_groups])
        save_json(out/'status.json', state)
        with (out/'resume_history.jsonl').open('a') as f:
            f.write(json.dumps({'time': time.time(), 'pid': os.getpid(), 'checkpoint_step': start,
                'target_step': cfg['steps'], 'optimizer_learning_rates': [g['lr'] for g in optimizer.param_groups],
                'numpy_rng_restored': True, 'torch_cpu_and_cuda_rng_restored': True,
                'sampler_epoch': sampler.epoch, 'sampler_cursor': sampler.cursor,
                'fixed_validation_preserved': True, 'lr_schedule_steps': old_horizon})+'\n')
    elif (out/'latest.pt').exists() or (out/'metrics.jsonl').exists():
        raise RuntimeError('Existing run requires --resume')
    source_sha = sha(cfg['manifest'])
    save_json(out/'manifest.json', {'records': list(corpus.rows.values()), 'validation_fixed': fixed,
        'source_manifest_sha256': source_sha, 'test_split_used': False, 'all_tasks_and_versions': True})
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(out/'tensorboard'), purge_step=start+1 if args.resume else None)
    writer.add_custom_scalars({'H2R full training set': {
        'Self-supervised objective': ['Multiline', ['train/loss', 'validation_fixed/loss']],
        'Cycle-return error (not a human-robot accuracy)': ['Multiline', ['train/cycle_return_mae', 'validation_fixed/cycle_return_mae']],
        'Data coverage': ['Multiline', ['data/train_ready', 'data/train_visited', 'data/train_expected']],
    }})
    stop = {'requested': False}
    def request_stop(*_):
        stop['requested'] = True
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    def log(phase, step, metrics):
        row = {'phase': phase, 'step': step, 'wall_time': time.time(), **metrics}
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(f'{phase}/{key}', value, step)
        if phase != 'train' or step % 10 == 0:
            print(json.dumps(row), flush=True)
    def checkpoint(step):
        packet = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step, 'config': cfg,
            'source_manifest_sha256': source_sha, 'numpy_rng_state': rng.bit_generator.state,
            'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state(device),
            'sampler': sampler.state(), 'validation_fixed': fixed, 'verified_cache_hashes': corpus.verified}
        temp = out/'latest.pt.tmp'; torch.save(packet, temp); temp.replace(out/'latest.pt')
        save_json(out/'coverage.json', {'expected': dict(corpus.expected), 'visited_train': len(sampler.visits),
            'visits_by_episode': dict(sampler.visits), 'epoch_history': sampler.history,
            'step': step, 'complete_train_coverage': len(sampler.visits) == corpus.expected['train']})
        writer.flush()
    state.update(parameters=sum(p.numel() for p in model.parameters()), train_expected=corpus.expected['train'],
        validation_expected=corpus.expected['validation'], validation_fixed=len(fixed))
    if not args.resume:
        log('validation_fixed', 0, validate(model, corpus, fixed, cfg, dtw, device)); checkpoint(0)
    for step in range(start+1, cfg['steps']+1):
        began = time.monotonic(); keys = sampler.take(cfg['batch_size']); model.train()
        lr = learning_rate_at(cfg, step)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True); total = Counter()
        for offset in range(0, len(keys), cfg['microbatch_size']):
            part = keys[offset:offset+cfg['microbatch_size']]
            items = [corpus.get(k) for k in part]
            ih = [sample_indices(len(p['indices']), cfg['sample_frames'], rng) for p in items]
            ir = [sample_indices(len(p['indices']), cfg['sample_frames'], rng) for p in items]
            x, mx, px = pack_batch(items, 'human', ih, device)
            y, my, py = pack_batch(items, 'robot', ir, device)
            loss, met = objective(model(x, mx), model(y, my), px, py, cfg, dtw)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at {step}')
            weight = len(part)/len(keys); (loss*weight).backward()
            for key, value in met.items():
                total[key] += value*weight
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        if not torch.isfinite(norm):
            raise FloatingPointError(f'Nonfinite gradients at {step}')
        optimizer.step()
        log('train', step, {**total, 'learning_rate': lr, 'grad_norm': float(norm),
            'seconds': time.monotonic()-began, 'epoch_fraction': sampler.epoch+sampler.cursor/len(sampler.order)})
        counts = {'train_ready': len(corpus.keys('train')), 'train_expected': corpus.expected['train'],
                  'train_visited': len(sampler.visits), 'validation_ready': len(corpus.keys('validation'))}
        if step % 10 == 0 or step == 1:
            log('data', step, counts)
        state.update(phase='training', step=step, updated_unix=time.time(), **counts, **total)
        save_json(out/'status.json', state)
        if step % cfg['validation_interval'] == 0:
            log('validation_fixed', step, validate(model, corpus, fixed, cfg, dtw, device))
        if step % cfg['checkpoint_interval'] == 0 or stop['requested']:
            checkpoint(step)
        if stop['requested']:
            state.update(phase='stopped_at_saved_step', updated_unix=time.time()); save_json(out/'status.json', state)
            writer.close(); return
    corpus.scan(); checkpoint(cfg['steps'])
    all_val = corpus.keys('validation')
    log('validation_available', cfg['steps'], validate(model, corpus, all_val, cfg, dtw, device))
    complete = len(sampler.visits) == corpus.expected['train'] and len(all_val) == corpus.expected['validation']
    state.update(phase='complete' if complete else 'budget_finished_with_data_gaps',
        updated_unix=time.time(), finished_unix=time.time(), complete_h2r_coverage=complete,
        validation_evaluated=len(all_val), checkpoint_sha256=sha(out/'latest.pt'))
    save_json(out/'status.json', state); save_json(out/'complete.json' if complete else out/'partial_completion.json', state)
    writer.close(); print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
