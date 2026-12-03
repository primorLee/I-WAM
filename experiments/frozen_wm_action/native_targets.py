"""Native observed-state and target adapters. Never invent absent robot controls."""
import numpy as np
from scipy.spatial.transform import Rotation

def future_measured(xyz,rot,grip,valid,offsets):
    n,arms,_=xyz.shape;poses=np.zeros((n,len(offsets),2,6),np.float32)
    opening=np.zeros((n,len(offsets),2),np.float32);mask=np.zeros((n,len(offsets),2),bool)
    for j,k in enumerate(offsets):
        count=n-k
        if count<=0:continue
        poses[:count,j,:arms,:3]=xyz[k:]-xyz[:-k]
        # World-frame relative rotation, not an Euler-angle subtraction.
        delta=rot[k:]@np.swapaxes(rot[:-k],-1,-2)
        poses[:count,j,:arms,3:]=Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(count,arms,3)
        opening[:count,j,:arms]=grip[k:]
        mask[:count,j,:arms]=valid[k:]&valid[:-k]
    return poses,opening,mask

def observed_state(xyz,rot,grip,qpos=None,qvel=None):
    n,arms,_=xyz.shape;state=np.zeros((n,2,24),np.float32);mask=np.zeros_like(state,bool)
    # xyz relative to the measured first frame; no simulator object positions.
    state[:,:arms,:3]=xyz-xyz[:1]
    state[:,:arms,3:9]=rot[...,:2].reshape(n,arms,6)
    state[:,:arms,9]=grip;mask[:,:arms,:10]=True
    if qpos is not None:
        q=np.asarray(qpos).reshape(n,arms,-1);assert q.shape[-1]==7
        state[:,:arms,10:17]=q;mask[:,:arms,10:17]=np.isfinite(q)
    if qvel is not None:
        q=np.asarray(qvel).reshape(n,arms,-1);assert q.shape[-1]==7
        state[:,:arms,17:24]=q;mask[:,:arms,17:24]=np.isfinite(q)
    state[~mask]=0
    return state.reshape(n,48),mask.reshape(n,48)

def h2r(path):
    with np.load(path,allow_pickle=False) as z:
        pose=z['end_position'].astype(np.float64);n=len(pose)
        valid=z['robot_state_valid'].astype(bool)[:,None]
        clean=np.where(np.isfinite(pose),pose,0.)
        xyz=clean[:,:3,None].transpose(0,2,1)
        rot=Rotation.from_euler('xyz',clean[:,3:],degrees=True).as_matrix()[:,None]
        grip=z['gripper_state'].reshape(n,1).astype(np.float32)
        assert np.isin(grip[valid],[0,1]).all()
        state,state_mask=observed_state(xyz,rot,grip,z['qpos'] if 'qpos' in z else None,z['qvel'] if 'qvel' in z else None)
        state_mask[:,0:24]&=valid;state[~state_mask]=0
        target,opening,mask=future_measured(xyz,rot,grip,valid,[1,4,8])
        return dict(domain='h2r',state=state,state_mask=state_mask,pose=target,opening=opening,
            pose_valid=mask,commands=np.zeros((n,14),np.float32),command_valid=np.zeros(n,bool),
            source_frame_indices=np.arange(n),offsets=[1,4,8],position_units='native_H2R_translation_units',
            rotation_units='radians_relative_world_rotvec',supervision='future_measured_states',
            estimated_timing_only=True)

def simulation(path):
    with np.load(path,allow_pickle=False) as z:
        commands=z['action_teacher'].astype(np.float32);n=len(commands)
        eef=z['observation_eef_world'][:n].astype(np.float64)
        assert eef.shape==(n,2,7)
        xyz=eef[:,:,:3];quat=eef[:,:,3:7][...,[1,2,3,0]]
        rot=Rotation.from_quat(quat.reshape(-1,4)).as_matrix().reshape(n,2,3,3)
        grip=(z['observation_gripper_opening_m'][:n]/.08).clip(0,1).astype(np.float32)
        valid=np.isfinite(eef).all(-1)
        state,state_mask=observed_state(xyz,rot,grip,z['observation_joint_position'][:n],z['observation_joint_velocity'][:n])
        target,opening,mask=future_measured(xyz,rot,grip,valid,[1,5,10])
        teacher=z['teacher_label_mask'].astype(bool)
        # An unlabelled learner rollout must not become an imitation target.
        for j,k in enumerate([1,5,10]):
            for t in range(max(0,n-k)):
                mask[t,j]&=bool(teacher[t:t+k].all())
        return dict(domain='simulation',state=state,state_mask=state_mask,pose=target,opening=opening,
            pose_valid=mask,commands=commands,command_valid=teacher,
            source_frame_indices=np.arange(n),offsets=[1,5,10],position_units='metres',
            rotation_units='radians_relative_world_rotvec',supervision='native_OSC_commands_and_future_measured_states',
            estimated_timing_only=False,video_control_index=z['video_control_index'].copy())
