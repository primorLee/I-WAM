"""Explicit 2026-11-05 token-pretraining contract and paired H2R sampling."""
import math

import numpy as np
import torch

SCHEMA = 'iwam_token_pretrain_round20261105_v1'


def validate_config(cfg):
    if cfg.get('training_protocol') != SCHEMA:
        raise ValueError('Stage B --config requires an explicit round20261105 protocol')
    if cfg['training_world_size'] != 2 or cfg['max_steps'] != 1000:
        raise ValueError('Round stage B requires 2 GPUs and 1000 updates')
    if cfg['learning_rate'] != 1e-4 or cfg['sampling_domains'] != ['H2R']:
        raise ValueError('Round stage B uses LR 1e-4 and paired H2R supervision')
    batch = cfg['effective_batch']
    if batch != cfg['episodes_per_step'] or batch % cfg['training_world_size']:
        raise ValueError('Stage B global batch must match actual per-rank microbatches')
    if cfg.get('lr_schedule', 'warmup_constant') != 'warmup_constant':
        raise ValueError('Round stage B keeps warmup followed by constant learning rate')
    dimensions = cfg['q_dimensions']
    expected = dict(channels=48, dim=256, entities=6, entity_tokens=4,
                    pair_tokens=2, heads=8, layers=4, grid=[8, 12])
    if any(dimensions.get(k) != value for k, value in expected.items()):
        raise ValueError('Stage B must preserve the specified 55-token Q architecture')
    if dimensions['pair_indices'] != [[i, j] for i in range(6) for j in range(i+1, 6)]:
        raise ValueError('Stage B must preserve all 15 low-slot-to-high-slot pairs')
    if not math.isfinite(cfg['weight_decay']) or cfg['weight_decay'] < 0:
        raise ValueError('Invalid stage B weight decay')
    return cfg


def validate_stage_a(cp, cfg):
    validate_config(cfg)
    expected = cfg['stage_A_step']
    if cp['step'] != expected or expected != 9274:
        raise ValueError('Stage B must read the completed 9274-update stage A checkpoint')
    source = cp['config']
    if not source.get('cached_interaction_tokens') or source.get('source_checkpoint') is not None:
        raise ValueError('Round stage B requires official-Wan stage A with frozen 512-D caches')
    if source.get('source_step') != 0 or cp.get('new_updates') != expected:
        raise ValueError('Stage A step count must start at official Wan update zero')
    return dict(stage_A_step=expected, stage_A_official_initialization=True,
                world_model_forward_required=False, world_model_updated=False)


def learning_rate(cfg, update):
    if not 1 <= update <= cfg['max_steps']:
        raise ValueError('Invalid stage B update')
    warm = cfg['warmup_steps']
    return cfg['learning_rate'] * (min(1., update/warm) if warm else 1.)


def validate_resume(packet, cfg, source_sha, manifest_sha, wm_step):
    if packet.get('training_config') != cfg:
        raise ValueError('Stage B resume configuration changed')
    if packet.get('source_checkpoint_sha256') != source_sha or packet['wm_step'] != wm_step:
        raise ValueError('Stage B resume references a different world-model variant')
    if packet.get('data_manifest_sha256') != manifest_sha:
        raise ValueError('Stage B retained training manifest changed')
    if packet.get('sampler_counter') != packet['pretrain_step']*cfg['effective_batch']:
        raise ValueError('Stage B resume sampler counter disagrees with optimizer updates')
    if not 0 <= packet['pretrain_step'] <= cfg['max_steps']:
        raise ValueError('Stage B resume update is outside the configured budget')
    return packet['pretrain_step']


class PairedH2RSampler:
    """Visit all retained episodes before repeating; no census or simulation dependency.

    The global counter is recoverable from completed updates. Every rank and
    microbatch has a distinct position; bad assets/windows fail with their exact
    episode identity instead of silently shrinking the cohort.
    """
    def __init__(self, data, cfg, world):
        self.data, self.cfg, self.world = data, cfg, world
        self.rows = data.records['train']
        if world != cfg['training_world_size'] or not self.rows:
            raise ValueError('Stage B training world or retained H2R cohort is invalid')
        self.microbatches = cfg['effective_batch']//world
        if cfg.get('require_full_train_pass') and cfg['max_steps']*cfg['effective_batch'] < len(self.rows):
            raise ValueError('Stage B update budget cannot visit the complete retained H2R cohort')
        self.orders = {}

    def row(self, step, rank, micro):
        if not 0 <= rank < self.world or not 0 <= micro < self.microbatches or step < 0:
            raise ValueError('Invalid stage B sampler position')
        counter = step*self.cfg['effective_batch'] + micro*self.world + rank
        epoch, index = divmod(counter, len(self.rows))
        if epoch not in self.orders:
            self.orders.clear()
            self.orders[epoch] = np.random.default_rng([self.cfg['seed'], epoch]).permutation(len(self.rows))
        return self.rows[int(self.orders[epoch][index])], counter

    def draw(self, step, rank, micro):
        row, counter = self.row(step, rank, micro)
        generator = np.random.default_rng([self.cfg['seed'], step, rank, micro])
        last = max(0, row['frames']-1-round(4*row['estimated_source_fps']))
        start = int(generator.integers(0, last+1))
        try:
            sample = self.data.load(row, start, torch.device('cpu'))
        except Exception as error:
            raise RuntimeError(f'Stage B H2R episode {row["episode_id"]}, start={start}, counter={counter}: {error}') from error
        sample['_info'] = dict(demo=row['episode_id'], robot=row['episode_id'],
            two_cube=False, step=step, rank=rank, micro=micro, counter=counter,
            start=start, demo_start=start)
        return sample
