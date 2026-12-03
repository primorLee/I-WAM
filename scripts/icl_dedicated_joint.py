"""Dedicated observed tokens and a timestamped action decoder for existing C10.

No visual backbone or C10 weights are replaced. Supervision is kept outside the
token reader; future robot states/masks are never observation conditions.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from wan5b_q_dedicated import DedicatedSupervisedQ, geometry_examples
from wan5b_q_compact import assign_regions
from wan5b_q_dynamic_objects import DYNAMIC_SLOT_POLICY

OBJECTIVES=('object_region','local_feature','gripper_state','relative_position','relative_change','demo_progress','action_flow','token_alignment')

class DedicatedObservedTokens(nn.Module):
    def __init__(self, dim=256, heads=8, layers=4, grid=(8,12)):
        super().__init__()
        self.model=DedicatedSupervisedQ(dim=dim,heads=heads,layers=layers,grid=grid)
        self.dim=dim
        self.relation_projection=nn.Linear(512,dim)
        self.relation_norm=nn.LayerNorm(dim)
        self.relation_reader=nn.MultiheadAttention(dim,heads,batch_first=True,dropout=0.)
        self.view_embedding=nn.Embedding(4,dim)  # human, main, left wrist, right wrist
        self.arm_embedding=nn.Embedding(2,dim)
        self.extra_actor_reader=nn.MultiheadAttention(dim,heads,batch_first=True,dropout=0.)

    def forward(self, observed, relations=None, *, view=0, actors=1):
        if actors not in (1,2):raise ValueError('One observed human actor or at most two robot arms')
        z=self.model.q(observed)
        b,t,_,_=z['tokens'].shape
        tokens=z['tokens'].flatten(1,2)+self.view_embedding.weight[view]
        if relations is not None and relations.shape[1]:
            memory=self.relation_projection(relations.detach().to(tokens))
            tokens=tokens+self.relation_reader(self.relation_norm(tokens),memory,memory,need_weights=False)[0]
        tokens=tokens.reshape(b,t,55,self.dim)
        entities=tokens[:,:,:24].reshape(b,t,6,4,self.dim)
        actor=tokens[:,:,24:25]
        if actors==2:
            query=actor+self.arm_embedding.weight[1]
            extra=self.extra_actor_reader(query.flatten(1,2),tokens.flatten(1,2),tokens.flatten(1,2),need_weights=False)[0]
            actor=torch.cat((actor+self.arm_embedding.weight[0],extra.reshape(b,t,1,self.dim)),2)
        pairs=tokens[:,:,25:].reshape(b,t,15,2,self.dim)
        structured=dict(entities=entities,actor_state=actor,pairs=pairs,
                        tokens=torch.cat((entities.flatten(2,3),actor,pairs.flatten(2,3)),2))
        readout=self.model.readouts(dict(structured,actor_state=actor[:,:,:1]))
        readout['gripper_logits']=self.model.gripper(actor).squeeze(-1)
        return structured,readout

    def progress(self,human,robot):
        memory,_=self.model.object_alignment(human['entities'],robot['entities'],robot['tokens'])
        return self.model.token_progress(human['tokens'],memory)

class StructuredResidual(nn.Module):
    """A small independent attention path; exactly zero initial contribution."""
    def __init__(self, wm_dim, token_dim=256, heads=8):
        super().__init__()
        self.norm=nn.LayerNorm(wm_dim)
        self.query=nn.Linear(wm_dim,token_dim)
        self.attention=nn.MultiheadAttention(token_dim,heads,batch_first=True,dropout=0.)
        self.output=nn.Linear(token_dim,wm_dim)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self, hidden, memory, valid=None):
        q=self.query(self.norm(hidden.float()).to(self.query.weight.dtype))
        value=self.attention(q,memory.to(q),memory.to(q),
                             key_padding_mask=None if valid is None else ~valid,need_weights=False)[0]
        return hidden+self.output(value).to(hidden.dtype)

def own_view_losses(pred,target,pair_indices):
    """Five typed readouts; unknown targets are never evaluated, including NaNs."""
    terms={};counts={}
    def add(name,value,count):
        terms[name]=terms.get(name,0)+value;counts[name]=counts.get(name,0)+int(count)
    if target.get('masks') is not None:
        assignment=assign_regions(pred,target,DYNAMIC_SLOT_POLICY)
        for obj,slot in assignment.items():
            valid=target['mask_valid'][obj]
            logits=pred['region_logits'][0,valid,slot].float();mask=target['masks'][obj,valid].float()
            prob=logits.sigmoid()
            dice=1-(2*(prob*mask).sum((-1,-2))+1e-6)/((prob+mask).sum((-1,-2))+1e-6)
            bce=F.binary_cross_entropy_with_logits(logits,mask,reduction='none').mean((-1,-2))
            add('object_region',(bce+dice).sum(),valid.sum())
            known=target['feature_valid'][obj]&valid[:,None,None]
            if known.any():
                actual=pred['local_feature'][0,:,slot].movedim(1,-1)[known].float()
                expected=target['local_features'][obj].movedim(1,-1)[known].detach().float()
                add('local_feature',(F.normalize(actual,dim=-1)-F.normalize(expected,dim=-1)).square().sum(-1).sum(),known.sum())
        for name,estimate,expected in geometry_examples(pred,target,pair_indices,assignment):
            add(name,F.smooth_l1_loss(estimate.float(),expected.float(),beta=.1,reduction='none').mean(-1).sum(),len(estimate))
    if target.get('gripper_valid') is not None:
        known=target['gripper_valid'];truth=target['gripper_state'];logits=pred['gripper_logits'][0]
        if known.shape!=logits.shape or known.dtype!=torch.bool:raise ValueError('Per-arm state labels required')
        if known.any():
            y=truth[known]
            if not torch.isfinite(y).all() or ((y<0)|(y>1)).any():raise ValueError('Invalid open fraction/state')
            add('gripper_state',F.binary_cross_entropy_with_logits(logits[known].float(),y.float(),reduction='sum'),known.sum())
    return {k:terms[k]/counts[k] for k in terms},counts

def pool_video_memory(hidden,shape,views,grid=(2,2)):
    """Pool spatially within each camera, retaining time and camera identity."""
    b,t,h,w,d=shape
    if w%views or hidden.shape!=(b,t*h*w,d):raise ValueError('Aligned view/patch grid required')
    x=hidden.reshape(b,t,h,views,w//views,d).permute(0,3,1,5,2,4)
    x=F.adaptive_avg_pool2d(x.reshape(b*views*t,d,h,w//views),grid)
    return x.reshape(b,views,t,d,*grid).permute(0,2,1,4,5,3).reshape(b,t,views,grid[0]*grid[1],d)

class ActionFlowDecoder(nn.Module):
    """Conditional flow on native dual-arm 14-D OSC commands, including hold=0."""
    def __init__(self,wm_dim,dim=256,heads=8,layers=3,state_dim=44):
        super().__init__();self.dim=dim;self.state_dim=state_dim
        self.video=nn.Linear(wm_dim,dim);self.action=nn.Linear(14,dim);self.state=nn.Linear(state_dim,dim)
        self.time=nn.Sequential(nn.Linear(4,dim),nn.SiLU(),nn.Linear(dim,dim))
        self.view=nn.Embedding(3,dim)
        layer=nn.TransformerDecoderLayer(dim,heads,4*dim,dropout=0.,batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,layers,norm=nn.LayerNorm(dim))
        self.output=nn.Linear(dim,14)

    def forward(self,noisy,sigma,action_seconds,video,structured,current_state,valid=None):
        b,n,a=noisy.shape
        if a!=14 or current_state.shape!=(b,self.state_dim) or action_seconds.shape!=(b,n):raise ValueError('Action/state contract mismatch')
        sigma=sigma.reshape(b,1).expand(b,n)
        position=torch.stack((action_seconds,torch.sin(math.pi*action_seconds),torch.cos(math.pi*action_seconds),sigma),-1)
        queries=self.action(noisy)+self.time(position.to(noisy))+self.state(current_state.to(noisy))[:,None]
        v=self.video(video)+self.view.weight[:video.shape[2]][None,None,:,None]
        # Preserve a true timestamp for every pooled video time, not just flatten order.
        times=torch.linspace(-1.,4.,video.shape[1],device=noisy.device,dtype=noisy.dtype)
        vt=torch.stack((times,torch.sin(math.pi*times),torch.cos(math.pi*times),torch.zeros_like(times)),-1)
        v=v+self.time(vt)[None,:,None,None]
        memory=torch.cat((v.flatten(1,3),structured,self.state(current_state.to(noisy))[:,None]),1)
        hidden=self.decoder(queries,memory,tgt_key_padding_mask=None if valid is None else ~valid)
        return self.output(hidden)

    def loss(self,actions,seconds,video,structured,state,valid,*,noise=None,sigma=None):
        if valid.dtype!=torch.bool or valid.shape!=actions.shape[:2] or not valid.any():raise ValueError('Native valid action labels required')
        if not torch.isfinite(actions[valid]).all():raise ValueError('Nonfinite action labels')
        clean=torch.where(valid[:,:,None],actions,torch.zeros_like(actions))
        if noise is None:noise=torch.randn_like(clean)
        if sigma is None:sigma=torch.rand(clean.shape[0],device=clean.device,dtype=clean.dtype)
        s=sigma[:,None,None];noisy=(1-s)*clean+s*noise
        prediction=self(noisy,sigma,seconds,video,structured,state,valid)
        target=noise-clean
        error=(prediction.float()-target.float())[valid].square().mean(-1)
        return error.mean(),{'action_commands':int(valid.sum()),'action_scalars':int(valid.sum())*14}

    @torch.no_grad()
    def sample(self,seconds,video,structured,state,steps=20,generator=None):
        if steps<1:raise ValueError('Positive integration step count required')
        x=torch.randn((*seconds.shape,14),device=seconds.device,dtype=video.dtype,generator=generator)
        for i in range(steps):
            sigma=x.new_full((len(x),),1-i/steps)
            x=x-self(x,sigma,seconds,video,structured,state)/steps
        return x
