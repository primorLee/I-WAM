"""Direct official sketch -> C -> frozen WM; near/far training primitives."""
import random
import torch
from wan5b_vace_control import token_timesteps

def human_probability(step, start=0.2, end=1.0, ramp_steps=5000):
    if not 0 <= start <= end <= 1 or ramp_steps <= 0:
        raise ValueError('Invalid sketch curriculum')
    return start+(end-start)*min(max(step,0)/ramp_steps,1)

def choose_mode(step, rng, curriculum):
    # Exact 1:1 over each pair of optimizer steps; condition source sampled independently.
    return ('far' if step%2 else 'near'), ('human' if rng.random()<human_probability(step,**curriculum) else 'robot')

def context(sketch, inactive, anchor, mask_channels=256):
    """No independent reference supplied: only the actual first video slot is known."""
    if sketch.shape != inactive.shape or anchor.shape != sketch[:,:,:1].shape:
        raise ValueError('Control tensor shape mismatch')
    a=inactive.clone(); a[:,:,:1]=anchor
    b=sketch.clone(); b[:,:,:1]=0
    mask=torch.ones((sketch.shape[0],mask_channels,*sketch.shape[2:]),device=sketch.device,dtype=sketch.dtype)
    mask[:,:,:1]=0
    return torch.cat((a,b,mask),dim=1)

def flow_batch(schedule, target, anchor, noise=None, timestep=None):
    """Same noise, velocity target and weighting as pinned FlowMatchSFTLoss."""
    if timestep is None:
        tid=torch.randint(0,len(schedule.timesteps),(1,))
        timestep=schedule.timesteps[tid].to(target)
    if noise is None: noise=torch.randn_like(target)
    noisy=schedule.add_noise(target,noise,timestep)
    velocity=schedule.training_target(target,noise,timestep)
    k=anchor.shape[2]
    if not 1 <= k < target.shape[2] or anchor.shape != target[:,:,:k].shape:
        raise ValueError('History must be a matching clean latent prefix')
    noisy=noisy.clone(); noisy[:,:,:k]=anchor
    return noisy,velocity,timestep,noise

def flow_error(prediction, velocity):
    # Known first image never contributes to the prediction loss.
    return (prediction[:,:,1:].float()-velocity[:,:,1:].float()).square().mean()

def predict(model,noisy,timestep,text,control):
    times=token_timesteps(noisy,timestep,model.base.config.patch_size)
    return model(noisy,times,text,control,scale=1.0)

def objective(model,schedule,target,anchor,text,sketch,inactive,wrong_sketch=None,
              rank_weight=0.1,rank_margin=0.01,noise=None,timestep=None,mask_channels=256):
    x,y,t,noise=flow_batch(schedule,target,anchor,noise,timestep)
    good=context(sketch,inactive,anchor,mask_channels)
    good_error=flow_error(predict(model,x,t,text,good),y)
    rank=good_error.new_zeros(()); bad_error=None
    if wrong_sketch is not None:
        bad=context(wrong_sketch,inactive,anchor,mask_channels)
        # Identical noisy target, timestep, text, anchor and inactive channel for both calls.
        bad_error=flow_error(predict(model,x,t,text,bad),y)
        rank=torch.relu(rank_margin+good_error-bad_error)
    weight=schedule.training_weight(t).to(good_error)
    loss=weight*(good_error+rank_weight*rank)
    return loss.mean(),{'correct_error':float(good_error.detach()),
        'wrong_error':None if bad_error is None else float(bad_error.detach()),
        'ranking_loss':float(rank.detach()),'timestep':float(t.item()),
        'ranking_basis':'shared-noise future flow prediction MSE; not measured RGB rollout error'}

@torch.no_grad()
def rollout(model,Schedule,anchor,text,sketch,inactive,steps,seed,mask_channels=256):
    """No future robot target argument: self-generated bridge cannot teacher-force."""
    was_training=model.training;model.eval()
    try:
        schedule=Schedule('Wan');schedule.set_timesteps(steps)
        gen=torch.Generator(device=sketch.device).manual_seed(seed)
        x=torch.randn(sketch.shape,device=sketch.device,dtype=sketch.dtype,generator=gen)
        x[:,:,:1]=anchor
        c=context(sketch,inactive,anchor,mask_channels)
        for timestep in schedule.timesteps:
            t=timestep.reshape(1).to(x)
            v=predict(model,x,t,text,c)
            x=schedule.step(v,timestep,x)
            x[:,:,:1]=anchor
        return x.detach()
    finally: model.train(was_training)

def donor_candidates(records,second):
    # Same split and different complete episode; known duplicate groups excluded as well.
    return [r for r in records if r['split']==second['split'] and r['episode']!=second['episode']
            and r.get('group',r['episode'])!=second.get('group',second['episode'])]

def motion_difference(a,b):
    """Operational rejection of nearly identical or static negative controls."""
    if a.shape!=b.shape: raise ValueError('Negative sketch shape mismatch')
    da=a[:,:,1:].float()-a[:,:,:-1].float()
    db=b[:,:,1:].float()-b[:,:,:-1].float()
    return float((da-db).square().mean().sqrt())
