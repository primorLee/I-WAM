"""Record and validate the intended removal of the feature-preservation loss."""
from qc_rank_workload import config_sha


def validate_anchor_removal(old_cfg,new_cfg,transition,source_step):
    changed={k for k in set(old_cfg)|set(new_cfg) if old_cfg.get(k)!=new_cfg.get(k)}
    assert changed=={'teacher_anchor_weight'}, 'Only the feature-preservation weight may change'
    assert old_cfg.get('cached_interaction_tokens') and new_cfg.get('cached_interaction_tokens')
    assert old_cfg.get('teacher_anchor_weight',.25)==.25 and new_cfg['teacher_anchor_weight']==0.
    assert transition['kind']=='remove_teacher_anchor'
    assert transition['source_step']==source_step
    assert transition['old_config_sha256']==config_sha(old_cfg)
    assert transition['new_config_sha256']==config_sha(new_cfg)
    assert transition['old_teacher_anchor_weight']==.25 and transition['new_teacher_anchor_weight']==0.
    assert transition['interaction_loss_weight_preserved']==new_cfg['interaction_loss_weight']
    assert transition['optimizer_sampler_rng_lr_preserved'] is True
    return transition


def loss_contract(cfg):
    anchor=cfg.get('teacher_anchor_weight',.25)
    scale=cfg['interaction_loss_weight']
    return dict(version='cached512_interaction_loss_v2',video_weight=1.,alignment_weight=scale,
                feature_preservation_weight=scale*anchor,teacher_anchor_weight=anchor,
                reference_projection_forward_enabled=bool(anchor),
                cached_visual_Q_frozen=True,alignment_updates_C_projection=True)
