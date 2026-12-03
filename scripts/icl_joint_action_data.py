"""Timestamp/receipt checked action windows; no action interpolation or fake labels."""
import hashlib,json
from pathlib import Path
import numpy as np

def action_window(folder,start_frame,end_frame,*,verify=True):
    folder=Path(folder);receipt=json.loads((folder/'receipt.json').read_text())
    path=folder/'trajectory.npz'
    if verify:
        from copied_c_checkpoint_codec import digest_file
        actual=digest_file(path)
        if actual!=receipt['trajectory_sha256']:raise ValueError('Trajectory hash mismatch')
    if receipt['action_alignment']!='action[t] maps observation[t] to observation[t+1]':raise ValueError('Unknown action alignment')
    convention=''.join(receipt['action_space'].split())
    prefix='arm0thenarm1:normalizedworld-frameOSCdelta xyz/axis-angle+gripper'.replace(' ','')
    if convention not in (prefix+'(-1open,0holdfingertarget,+1close)',prefix+'(-1open,+1close)'):
        raise ValueError('Unknown controller convention')
    with np.load(path,allow_pickle=False) as z:
        mapping=z['video_control_index'];clock=z['observation_time'];a=z['action_teacher'];at=z['action_time']
        if not 0<=start_frame<end_frame<len(mapping):raise ValueError('Action window out of video range')
        if len(clock)!=len(a)+1 or a.shape[1:]!=(14,) or not np.allclose(at,clock[:-1],rtol=0,atol=1e-8):raise ValueError('PRE-action timestamp mismatch')
        if not (np.diff(clock)>0).all() or not (np.diff(mapping)>=0).all():raise ValueError('Unordered source timestamps')
        first,last=int(mapping[start_frame]),int(mapping[end_frame])
        if first>=last or last>len(a):raise ValueError('No complete command interval')
        valid=z['teacher_label_mask'][first:last].astype(bool)
        actions=a[first:last].astype(np.float32)
        state=np.concatenate((z['observation_joint_position'][first].reshape(-1),
          z['observation_joint_velocity'][first].reshape(-1),z['observation_eef_world'][first].reshape(-1),
          z['observation_gripper_opening_m'][first].reshape(-1)/.08)).astype(np.float32)
        if state.shape!=(44,) or not np.isfinite(state).all() or not np.isfinite(actions[valid]).all():raise ValueError('Invalid native state/action')
        return dict(actions=actions,action_seconds=(at[first:last]-clock[first]).astype(np.float32),
          action_valid=valid,current_state=state,start_control_index=first,end_control_index=last,
          observation_seconds=float(clock[first]),trajectory_sha256=receipt['trajectory_sha256'],
          convention='world_osc_arm0_then_arm1; -1_open_0_hold_1_close')
