"""Versioned contract for dedicated Q tokens; no ML dependencies."""
PROTOCOL = 'dedicated_q_geometry_v5'
SCHEMA = 'paired_q_dedicated_manifest_v5'
ARCHITECTURE = 'shared_wan_vae_dedicated_q_v5'
LOSS_CONTRACT = 'dedicated_observed_geometry_paired_gripper_v1'
TOKEN_CONTRACT = 'object_location1_appearance3_actor_state1_pair_position1_change1_v1'
GRIPPER_SCOPE = 'robot_actual_and_verified_human_paired_target'
OBJECTIVES = ('object_region', 'local_feature', 'gripper_state', 'relative_position',
              'relative_change', 'demo_progress')


def validate_contract(data):
    from wan5b_q_dynamic_objects import DYNAMIC_SLOT_POLICY, CORRESPONDENCE_CONTRACT
    expected = dict(slot_policy=DYNAMIC_SLOT_POLICY, fixed_object_pair_labels=False,
                    correspondence_contract=CORRESPONDENCE_CONTRACT,
                    token_contract=TOKEN_CONTRACT, loss_contract=LOSS_CONTRACT,
                    gripper_scope=GRIPPER_SCOPE)
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError('Dedicated Q token/supervision contract mismatch')

