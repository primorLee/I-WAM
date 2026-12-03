"""Official-Wan stage A initialization without importing historical training state.

Legacy configs keep their original, combined C optimizer layout. New stage A
configs explicitly split the relation projection into its own optimizer so its
learning rate and complete resume state are unambiguous.
"""
import hashlib
import math
from pathlib import Path

import torch


def official_bootstrap(cfg):
    fresh = cfg.get('source_checkpoint') is None
    if fresh:
        for field in ('source_step', 'source_sampler_counter', 'lr_update_offset'):
            if cfg.get(field, 0) != 0:
                raise ValueError(f'Official Wan initialization requires {field}=0')
        if cfg.get('source_checkpoint_sha256') is not None:
            raise ValueError('Official Wan initialization cannot reference a historical checkpoint SHA')
        if not cfg.get('cached_interaction_tokens'):
            raise ValueError('Official stage A requires frozen 512-D RelateAnything caches')
    return fresh


def learning_rate_factor(cfg, update):
    """Warmup/cosine indexed by optimizer updates, including legacy offsets."""
    current = update + cfg.get('lr_update_offset', 0)
    warm = cfg['warmup_steps']
    total = cfg['additional_steps'] + cfg.get('lr_update_offset', 0)
    if not 1 <= update <= cfg['additional_steps'] or not 0 <= warm < total:
        raise ValueError('Invalid stage A learning rate update/budget')
    if current <= warm:
        return current / warm
    return cfg['minimum_lr_ratio'] + (1-cfg['minimum_lr_ratio']) * .5 * (
        1 + math.cos(math.pi*(current-warm)/(total-warm)))


def optimizer_groups(model, control, cfg, q=None):
    branch = list(control.branch_parameters())
    projection = list(control.semantic_projection.parameters())
    separate = cfg.get('projection_learning_rate') is not None
    projection_ids = {id(p) for p in projection}
    groups = {
        'c': [p for p in branch if not separate or id(p) not in projection_ids],
        'lora': [p for n, p in model.base.named_parameters() if '.lora_' in n],
    }
    if separate:
        groups['projection'] = projection
    if q is not None:
        groups['q'] = [p for p in q.parameters() if p.requires_grad]
    owned = [id(p) for group in groups.values() for p in group]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if len(owned) != len(set(owned)) or set(owned) != trainable:
        raise ValueError('Optimizer groups must own every trainable parameter exactly once')
    return groups


def parameter_probes(groups, control, cfg):
    """Small probes that can change at update 1 despite zero control connectors."""
    probes = {name: values[-4:] for name, values in groups.items()}
    if cfg.get('projection_learning_rate') is not None:
        # Internal copied blocks are behind zero output gates at initialization.
        # Probe the output gates themselves instead of asserting that all
        # internal parameters must have nonzero first-update gradients.
        probes['c'] = [block.after.bias for block in control.control_blocks]
    return probes


def validate_gradient_norm(group, norm):
    value = float(norm)
    if not math.isfinite(value) or value < 0:
        raise FloatingPointError('Nonfinite or negative gradient norm: '+group)
    if value == 0 and group != 'projection':
        raise RuntimeError('Expected a nonzero video-training gradient: '+group)
    # With zero C/attention outputs and no accepted alignment labels, the
    # projection has no gradient path during initial updates. AdamW's normal
    # step/decay/state semantics are intentionally preserved by the caller.
    return value


def audit_official_control(control):
    if not all(not p.requires_grad for p in control.base.parameters()):
        raise ValueError('Official Wan base must be frozen before LoRA installation')
    copied = 0
    connectors = []
    for layer, branch in zip(control.layers, control.control_blocks):
        source = control.base.blocks[layer].state_dict()
        actual = branch.block.state_dict()
        if source.keys() != actual.keys():
            raise ValueError(f'Copied block {layer} has different state keys')
        for name, tensor in source.items():
            if not torch.equal(actual[name], tensor.to(actual[name])):
                raise ValueError(f'Control block {layer}/{name} differs from official Wan')
            copied += tensor.numel()
        projections = [('after', branch.after)]
        if branch.before is not None:
            projections.append(('before', branch.before))
        if hasattr(branch, 'q_attention'):
            projections.append(('q_attention_output', branch.q_attention.to_out[0]))
        for name, projection in projections:
            if any(torch.count_nonzero(p).item() for p in projection.parameters()):
                raise ValueError(f'Control block {layer} {name} is not zero initialized')
            connectors.append(f'{layer}.{name}')
    channels = control.base.config.in_channels
    embedding = control.control_embedding.weight
    source = control.base.patch_embedding.weight.to(embedding)
    if not torch.equal(embedding[:, :channels], source) or not torch.equal(embedding[:, channels:2*channels], source):
        raise ValueError('Control latent embeddings must copy official Wan')
    if torch.count_nonzero(embedding[:, 2*channels:]).item():
        raise ValueError('Control mask embedding must be zero initialized')
    return dict(version='official_wan_copied_control_v1', layers=list(control.layers),
                copied_parameters=copied, copied_blocks_exact=True, zero_connectors=connectors,
                wan_frozen=True, optimizer_fresh=True, sampler_counter=0,
                learning_rate_offset=0, checkpoint_step=0)


def official_source_receipt(cfg):
    """Hash the actual official transformer and VAE, once on rank zero."""
    from wan5b_native_weights import base_model_dir
    root = base_model_dir(cfg)
    paths = sorted(root.glob('diffusion_pytorch_model-*-of-*.safetensors'))
    paths += [root/'Wan2.2_VAE.pth']
    if len(paths) < 2 or any(not path.is_file() for path in paths):
        raise FileNotFoundError('Official Wan transformer shards and Wan2.2_VAE.pth are required')
    files = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                digest.update(block)
        files.append(dict(file=path.name, bytes=path.stat().st_size, sha256=digest.hexdigest()))
    return dict(kind='official_Wan2.2_TI2V_5B', base_model=str(root), files=files)


def freeze_vae(vae):
    model = getattr(vae, 'model', vae)
    model.eval().requires_grad_(False)
    return dict(vae_frozen=all(not p.requires_grad for p in model.parameters()),
                vae_parameters=sum(p.numel() for p in model.parameters()))
