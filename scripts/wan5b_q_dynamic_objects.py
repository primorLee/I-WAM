"""Actor-only fixed role; all other identities are local to their own video.

This module has no ML imports so CPU label preparation need not load torch.
The per-view region assignment is not a human-to-robot correspondence label.
"""

DYNAMIC_SLOT_POLICY = 'actor_zero_independent_objects_v1'
CORRESPONDENCE_CONTRACT = 'learned_object_attention_no_fixed_pairs_v1'
DYNAMIC_PROTOCOL = 'compact_q_gripper_dynamic_v4'
DYNAMIC_SCHEMA = 'paired_q_gripper_dynamic_manifest_v4'
DYNAMIC_ARCHITECTURE = 'shared_wan_vae_gripper_dynamic_q_v4'
LABEL_SCHEMA = 'independent_q_gripper_labels_v4'
LABEL_VERSION = 'independent_objects_native_gripper_progress_v1'
FORBIDDEN_PAIR_FIELDS = ('canonical_object_slots', 'matches', 'object_correspondence',
                         'matching_similarity', 'slot_indices')


def independent_track_roles(row, side, seeds, capacity=6):
    """Verify each side separately without imposing a shared slot order."""
    if (row.get('schema') != LABEL_SCHEMA or row.get('slot_policy') != DYNAMIC_SLOT_POLICY
            or row.get('correspondence_contract') != CORRESPONDENCE_CONTRACT):
        raise ValueError('Independent-object label contract required')
    if any(key in row for key in FORBIDDEN_PAIR_FIELDS):
        raise ValueError('Fixed cross-view pairs/slots are not allowed in dynamic labels')
    if side not in ('human', 'robot'):
        raise ValueError('Unknown video side')
    roles = [s['role'] for s in seeds]
    ids = [int(s['id']) for s in seeds]
    if (len(ids) != len(set(ids)) or roles.count('effector') != 1
            or any(r not in ('effector', 'object') for r in roles)):
        raise ValueError('Need one independently identified actor per video')
    if len(ids) > capacity:
        raise ValueError('More objects than per-video Q capacity; retain all tracks for repair')
    if row.get('actor_track_ids', {}).get(side) != ids[roles.index('effector')]:
        raise ValueError('Actor track does not match this video')
    return roles, ids
