"""Six seconds of demonstration, four seconds of robot target at 24 model fps."""
import math
import random
import numpy as np
import torch
from torch.nn import functional as F
from wan5b_masked_completion import pack_mask


def source_indices(episode,start,seconds=6.0,model_fps=24):
    fps=float(episode['source_fps'])
    if not math.isfinite(fps) or fps<=0:raise ValueError('Invalid source timebase')
    frames=round(seconds*model_fps)+1
    indices=tuple(int(start)+int(round(i*fps/model_fps)) for i in range(frames))
    if min(indices)<0 or max(indices)>=int(episode['frames']):
        raise ValueError('Six-second source window unavailable; original episode is preserved')
    return indices


def sample_six_second_start(episode,num_frames=97,rng=random):
    required=round(6.0*float(episode['source_fps']))+1
    if int(episode['frames'])<required:
        raise ValueError('Episode is shorter than six seconds; retain in length audit')
    return rng.randint(0,int(episode['frames'])-required)


def load_six_to_four(data,episode,start,*,height,width,stage,rgb_side):
    ix=source_indices(episode,start)
    sample=data.load(episode,start,height=height,width=width,num_frames=145,
        stage=stage,rgb_side=rgb_side,source_indices=ix,target_num_frames=97)
    sample.update(demonstration_seconds=6.,target_seconds=4.,model_fps=24,
                  source_fps=float(episode['source_fps']))
    return sample


@torch.no_grad()
def encode_six_to_four(encode_pixels,robot_rgb,demonstration_rgb,edit_mask,stage):
    robot=np.asarray(robot_rgb); demo=np.asarray(demonstration_rgb); mask=np.asarray(edit_mask)
    if robot.shape[0]!=97 or demo.shape[0]!=145 or robot.shape[1:]!=demo.shape[1:]:
        raise ValueError('Expected 97 robot frames and 145 demonstration frames at 24 fps')
    if (robot.dtype!=np.uint8 or demo.dtype!=np.uint8 or mask.shape!=robot.shape[:-1]
            or not np.isin(mask,[0,1]).all() or mask[0].any()):
        raise ValueError('Invalid RGB or target-space completion mask')
    if stage not in ('completion','forecast') or (stage=='forecast' and not np.all(mask[1:]==1)):
        raise ValueError('Invalid completion/strict-forecast condition')
    def encode(pixels):
        x=torch.from_numpy(np.ascontiguousarray(pixels)).permute(3,0,1,2)[None]
        z=encode_pixels(x)
        if z.requires_grad:raise ValueError('VAE must remain frozen')
        return z
    target=encode(robot.astype(np.float32)/127.5-1)
    anchor=encode(robot[:1].astype(np.float32)/127.5-1)
    known=encode((robot.astype(np.float32)/127.5-1)*(1-mask[...,None]))
    demo_z=encode(demo.astype(np.float32)/127.5-1)
    if target.shape[2]!=25 or demo_z.shape[2]!=37 or target.shape!=known.shape:
        raise ValueError('Unexpected Wan temporal compression')
    known[:,:,:1]=anchor
    target_mask=pack_mask(mask,25).to(known)
    tail=demo_z.shape[2]-target.shape[2]
    # Only empty robot channels beyond 4 s. All 6 s of demo latents stay intact.
    known=F.pad(known,(0,0,0,0,0,tail))
    control_mask=F.pad(target_mask,(0,0,0,0,0,tail),value=1)
    return dict(target=target,anchor=anchor,control=torch.cat((known,demo_z,control_mask),dim=1),
                target_mask=target_mask)


def six_to_four_objective(model,schedule,data,text,relations,weights=None,noise=None,timestep=None):
    # Existing objective computes diagnostics from target-length masks. The model
    # receives the full control timeline, while losses only cover the 4 s target.
    from wan5b_vace_control import token_timesteps
    from wan5b_sketch_objective import flow_batch
    from wan5b_region_loss import weighted_flow_error
    core=model.module if hasattr(model,'module') else model
    x,velocity,t,_=flow_batch(schedule,data['target'],data['anchor'],noise,timestep)
    k=data['anchor'].shape[2]
    prediction=model(x,token_timesteps(x,t,core.base.config.patch_size,known_frames=k),text,data['control'],relations)
    error=weighted_flow_error(prediction,velocity,weights,known_frames=k)
    raw=(prediction[:,:,k:].float()-velocity[:,:,k:].float()).square().mean(1,keepdim=True)
    m=data['target_mask'][:,:,k:].float().mean(1,keepdim=True)
    loss=(schedule.training_weight(t).to(error)*error).mean()
    stats=dict(total=float(loss.detach()),video_flow=float(raw.mean().detach()),weighted_flow=float(error.detach()),
        masked_flow=float(((raw*m).sum()/m.sum().clamp_min(1)).detach()),
        background_flow=float(((raw*(1-m)).sum()/(1-m).sum().clamp_min(1)).detach()),
        mask_coverage=float(m.mean()),relation_tokens=len(relations.features),timestep=float(t.item()),
        demonstration_seconds=6.,target_seconds=4.,robot_history_seconds=(k-1)/6.)
    return loss,stats
