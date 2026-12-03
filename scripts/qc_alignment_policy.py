"""Versioned confidence policy over immutable frozen-teacher correspondences.

Ambiguity reduces a target's weight instead of removing otherwise consistent
DTW matches. These weights are heuristics, never calibrated accuracy scores.
"""
import math


SOFT_MARGIN_POLICY = dict(
    version='cycle_cosine_soft_margin_v1',
    max_cycle_sampled_frames=2.0,
    min_cosine=0.5,
    margin_center=0.01,
    margin_temperature=0.01,
    minimum_ambiguity_weight=0.25,
    select_supervised_origins=True,
    labels_are_pseudo=True,
    confidence_calibrated=False,
    offline_teacher_retrained=False,
)


def validate_policy(policy):
    assert policy['version']==SOFT_MARGIN_POLICY['version']
    assert policy['max_cycle_sampled_frames']>=0
    assert -1<=policy['min_cosine']<=1
    assert policy['margin_temperature']>0
    assert 0<policy['minimum_ambiguity_weight']<=1
    assert policy['labels_are_pseudo'] and not policy['confidence_calibrated']
    assert not policy['offline_teacher_retrained']


def frame_supervision(label,policy=None):
    """Return eligible frames and absolute loss weights; leave source JSON intact."""
    original=label['trusted_for_training']
    if policy is None:return list(map(bool,original)),[1.0 if x else 0.0 for x in original]
    validate_policy(policy)
    fields=[label[k] for k in ('cycle_return_sampled_frames','matched_cosine','distant_candidate_margin')]
    assert all(len(v)==len(original) for v in fields)
    keep=[];weights=[]
    for cycle,cosine,margin in zip(*fields):
        valid=(math.isfinite(cycle) and math.isfinite(cosine)
               and cycle<=policy['max_cycle_sampled_frames'] and cosine>=policy['min_cosine'])
        keep.append(valid)
        if not valid:weights.append(0.0);continue
        # A missing distant competitor provides no evidence of uniqueness.
        if margin is None or not math.isfinite(margin):ambiguity=0.5
        else:
            scaled=max(-60.,min(60.,(margin-policy['margin_center'])/policy['margin_temperature']))
            ambiguity=1./(1.+math.exp(-scaled))
        floor=policy['minimum_ambiguity_weight']
        weights.append(floor+(1.-floor)*ambiguity)
    return keep,weights


def choose_origin(origins,start,eligible,policy=None):
    assert origins
    if policy is None or not policy['select_supervised_origins']:
        return origins[start%len(origins)]
    candidates=[i for i in origins if eligible[i]]
    if not candidates:raise ValueError('No cycle-consistent frozen alignment origin')
    # Keep the existing RNG draw and episode cursor; project its uniform index
    # onto usable origins. No episode is discarded merely for ambiguity.
    position=(start%len(origins))*len(candidates)//len(origins)
    return candidates[position]
