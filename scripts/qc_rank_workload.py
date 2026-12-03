"""Unequal work per DDP rank, preserving the global example-mean objective."""
import hashlib
import json


def config_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def rank_batches(cfg):
    world = cfg['world_size']
    sizes = cfg.get('rank_microbatch_sizes', [cfg['microbatch_size']] * world)
    assert isinstance(sizes, list) and len(sizes) == world
    assert all(type(n) is int and n > 0 for n in sizes), 'Every rank needs real examples'
    assert sum(sizes) * cfg['gradient_accumulation'] == cfg['effective_batch']
    return tuple(sizes)


def sample_counter(cfg, rank, update, micro, item):
    sizes = rank_batches(cfg)
    assert 0 <= rank < len(sizes) and 0 <= item < sizes[rank]
    assert update >= 1 and 0 <= micro < cfg['gradient_accumulation']
    return (cfg.get('source_sampler_counter', 0) + (update - 1) * cfg['effective_batch']
            + micro * sum(sizes) + sum(sizes[:rank]) + item)


def backward_scale(cfg, rank):
    # DDP averages gradients over ranks. Local loss is already averaged over
    # examples, so undo rank weighting and normalize by the GLOBAL batch.
    sizes = rank_batches(cfg)
    return len(sizes) * sizes[rank] / cfg['effective_batch']


def local_metric_sums(stats, cfg, rank):
    sizes = rank_batches(cfg)
    weight = len(sizes) * sizes[rank] / sum(sizes)
    accumulation = cfg['gradient_accumulation']
    # Model statistics are per-example means. actual_forward_batch is a rank
    # property; its unweighted mean continues to be global_batch / world.
    return {k: v * (1. if k == 'actual_forward_batch' else weight) / accumulation
            for k, v in stats.items()}


def validate_transition(old_cfg, new_cfg, transition, source_step):
    changed = {k for k in set(old_cfg) | set(new_cfg) if old_cfg.get(k) != new_cfg.get(k)}
    if transition.get('kind') == 'eight_to_four':
        assert changed == {'world_size', 'gradient_accumulation', 'rank_microbatch_sizes', 'physical_gpu_ids'}
        assert old_cfg['world_size'] == 8 and new_cfg['world_size'] == 4
        assert old_cfg['gradient_accumulation'] == 1 and new_cfg['gradient_accumulation'] == 2
        assert old_cfg['effective_batch'] == new_cfg['effective_batch'] == 24
        assert new_cfg['microbatch_size'] == 3 and list(rank_batches(new_cfg)) == [3]*4
        physical = new_cfg['physical_gpu_ids']
        assert len(physical) == len(set(physical)) == 4 and all(type(i) is int and 0 <= i < 8 for i in physical)
        old_physical = old_cfg.get('physical_gpu_ids', list(range(8)))
        assert transition['rng_source_ranks'] == [old_physical.index(i) for i in physical]
        assert transition['old_rank_microbatch_sizes'] == list(rank_batches(old_cfg))
        assert transition['new_rank_microbatch_sizes'] == list(rank_batches(new_cfg))
        assert transition['source_step'] == source_step
        assert transition['old_config_sha256'] == config_sha(old_cfg)
        assert transition['new_config_sha256'] == config_sha(new_cfg)
        assert transition['global_batch_preserved'] == 24
        return transition
    assert changed == {'rank_microbatch_sizes'}, 'Only rank workload may change'
    old_sizes, new_sizes = rank_batches(old_cfg), rank_batches(new_cfg)
    assert len(old_sizes) == len(new_sizes) == 8 and sum(old_sizes) == sum(new_sizes) == 24
    assert old_cfg['gradient_accumulation'] == new_cfg['gradient_accumulation'] == 1
    assert transition['source_step'] == source_step
    assert transition['old_config_sha256'] == config_sha(old_cfg)
    assert transition['new_config_sha256'] == config_sha(new_cfg)
    assert transition['old_rank_microbatch_sizes'] == list(old_sizes)
    assert transition['new_rank_microbatch_sizes'] == list(new_sizes)
    assert transition['global_batch_preserved'] == 24
    return transition


def workload_contract(cfg):
    sizes = rank_batches(cfg)
    return dict(version='sample_weighted_DDP_v1', rank_microbatch_sizes=list(sizes),
                physical_gpu_ids=cfg.get('physical_gpu_ids', list(range(cfg['world_size']))),
                global_batch=cfg['effective_batch'], accumulation=cfg['gradient_accumulation'],
                local_mean_backward_scales=[backward_scale(cfg, rank) for rank in range(len(sizes))],
                rank_sample_offsets=[sum(sizes[:rank]) for rank in range(len(sizes))],
                example_mean_objective_preserved=True)
