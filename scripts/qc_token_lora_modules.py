"""Token-only Q+C training: frozen DINO, trainable relation stack and Wan LoRA."""
import math
import re
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

POST_DINO=('box_prompt_encoder','geo_encoder','spatial_pool','pair_proj',
           'rel_transformer','deformable_read','rel_interaction')

def freeze_dino_train_interactions(q):
    for name,p in q.named_parameters():p.requires_grad_(name.split('.')[0] in POST_DINO)
    q.eval()
    names=[n for n,p in q.named_parameters() if p.requires_grad]
    assert names and not any(p.requires_grad for p in q.backbone.parameters())
    return names

class LoRALinear(nn.Module):
    def __init__(self,linear,rank=16,alpha=16):
        super().__init__();self.base=linear.requires_grad_(False);self.scale=alpha/rank
        self.lora_A=nn.Parameter(torch.empty(rank,linear.in_features,device=linear.weight.device,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(linear.out_features,rank,device=linear.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
    @property
    def weight(self):return self.base.weight
    @property
    def bias(self):return self.base.bias
    def forward(self,x):
        original=self.base(x)
        # Adapters follow the active autocast type; master weights stay float32.
        delta=F.linear(F.linear(x,self.lora_A.to(x.dtype)),self.lora_B.to(x.dtype))
        return original+delta.to(original.dtype)*self.scale

def install_wan_lora(base,rank=16,alpha=16):
    base.requires_grad_(False);selected=[]
    pattern=re.compile(r'^blocks\.\d+\.attn[12]\.(to_[qkv]|to_out\.0)$')
    for name,module in list(base.named_modules()):
        if pattern.fullmatch(name) and isinstance(module,nn.Linear):
            parent,leaf=name.rsplit('.',1);setattr(base.get_submodule(parent),leaf,LoRALinear(module,rank,alpha));selected.append(name)
    assert len(selected)==len(base.blocks)*8, (len(selected),len(base.blocks))
    return selected

def lora_state(base):return {n:p.detach().cpu() for n,p in base.named_parameters() if '.lora_' in n}

def token_only_control(anchor,target_shape):
    """Only known robot history can supply pixels. No future/ human RGB argument."""
    b,c,t,h,w=target_shape;k=anchor.shape[2]
    assert c==48 and anchor.shape==(b,c,k,h,w) and 1<=k<t
    known=anchor.new_zeros(target_shape);known[:,:,:k]=anchor
    absent_demo=torch.zeros_like(known)
    unknown=anchor.new_ones((b,256,t,h,w));unknown[:,:,:k]=0
    return torch.cat((known,absent_demo,unknown),1)

def extract_tokens(q,prepared):
    """Prepared images/boxes are observed demonstration regions, not masked video."""
    chunks=[];metadata=[]
    for frame in prepared:
        # Bind metadata per call: backward recomputation must not use the next frame.
        counts=frame['box_counts']
        def frozen_call(image,boxes,cov,fill,counts=counts):
            with torch.autocast(device_type=image.device.type,enabled=False):
                o=q(image.float(),boxes.float(),box_counts=counts,targets=None,cov=cov.float(),fill=fill.float())
            return o['pair_features'],o['sub_idx'],o['obj_idx'],o['valid_mask']
        args=tuple(frame[k] for k in ('image','boxes','cov','fill'))
        values=checkpoint(frozen_call,*args,use_reentrant=False) if torch.is_grad_enabled() else frozen_call(*args)
        features,sub,obj,valid=(x[0] for x in values);ids=frame['ids'];n=len(ids)
        mask=valid.bool()&(sub>=0)&(obj>=0)&(sub<n)&(obj<n)&(sub!=obj)
        indices=torch.where(mask)[0];v=features[indices]
        chunks.append(v)
        pairs=torch.stack((ids[sub[indices]],ids[obj[indices]]),-1).detach().cpu().tolist()
        metadata.extend((frame['frame'],a,b,frame['position']) for a,b in pairs)
    if not chunks or not sum(map(len,chunks)):raise ValueError('No real interaction pair in sampled window')
    return torch.cat(chunks),metadata

def relation_sequence(features,metadata,window_indices):
    from wan5b_relation_rgb import RelationSequence
    device=features.device
    vectors=[torch.tensor([m[i] for m in metadata],device=device,dtype=torch.long) for i in (3,0,1,2)]
    return RelationSequence(features,*vectors,tuple(window_indices))

def aligned_token_loss(human,robot,links,teacher_h,teacher_r,temperature=.1,link_weights=None,anchor_weight=.25):
    """Supervise teacher-selected cross-domain pairs; anchoring is optional.

    IDs are matched only within their own video. `links` carries independent
    human/robot token indices chosen by the fixed teacher, never equal-ID guesses.
    """
    assert math.isfinite(anchor_weight) and anchor_weight>=0
    if not links:
        zero=(human.sum()+robot.sum())*0
        return zero,dict(token_alignment=0.,token_alignment_raw=0.,teacher_anchor=0.,aligned_pairs=0,
                         alignment_weight_mean=0.,alignment_weight_sum=0.)
    hi=torch.tensor([p[0] for p in links],device=human.device);ri=torch.tensor([p[1] for p in links],device=robot.device)
    h=F.normalize(human[hi].float(),dim=-1);r=F.normalize(robot[ri].float(),dim=-1)
    weights=torch.ones(len(links),device=human.device) if link_weights is None else torch.as_tensor(link_weights,device=human.device,dtype=torch.float32)
    assert weights.shape==(len(links),) and torch.isfinite(weights).all() and (weights>0).all() and (weights<=1).all()
    raw_pair=1-(h*r).sum(-1)
    pair=(raw_pair*weights).mean()
    anchor=pair.new_zeros(())
    if anchor_weight:
        th=F.normalize(teacher_h[hi].detach().float(),dim=-1);tr=F.normalize(teacher_r[ri].detach().float(),dim=-1)
        anchor=(((1-(h*th).sum(-1))+(1-(r*tr).sum(-1)))*.5*weights).mean()
    return pair+anchor_weight*anchor,dict(token_alignment=float(pair.detach()),token_alignment_raw=float(raw_pair.detach().mean()),
        teacher_anchor=float(anchor.detach()),aligned_pairs=len(links),alignment_weight_mean=float(weights.mean()),
        alignment_weight_sum=float(weights.sum()))

class TokenOnlyJoint(nn.Module):
    def __init__(self,control,q,lora_rank=16,lora_alpha=16):
        super().__init__();self.control=control;self.q=q
        self.q_trainable_names=freeze_dino_train_interactions(q)
        self.lora_modules=install_wan_lora(control.base,lora_rank,lora_alpha)
    @property
    def base(self):return self.control.base
    def train(self,mode=True):
        super().train(mode);self.q.eval();self.base.eval();return self
    def forward(self,noisy,timesteps,text,condition,sample,supervise=True):
        samples=sample if isinstance(sample,(list,tuple)) else [sample]
        assert noisy.shape[0]==len(samples)
        human=[extract_tokens(self.q,s['human']) for s in samples]
        relations=[relation_sequence(h,hm,s['window_indices']) for (h,hm),s in zip(human,samples)]
        # One actual batched C/Wan forward, with separately masked attention
        # sequences. This is not gradient accumulation over individual clips.
        prediction=self.control(noisy,timesteps,text,condition,relations)
        if not supervise:return prediction,sum(h.sum()*0 for h,_ in human),{}
        from qc_token_lora_data import teacher_links
        losses=[];rows=[]
        for s,(h,hm) in zip(samples,human):
            if s['robot'] and s.get('frame_pairs',True):
                r,rm=extract_tokens(self.q,s['robot'])
                links,th,tr=teacher_links(s,hm,rm,h.device)
                loss,stats=aligned_token_loss(h,r,links,th,tr)
                nr=len(r)
            else:
                loss=h.sum()*0;nr=0
                stats=dict(token_alignment=0.,token_alignment_raw=0.,teacher_anchor=0.,aligned_pairs=0,
                           alignment_weight_mean=0.,alignment_weight_sum=0.)
            losses.append(loss);rows.append(dict(stats,human_tokens=len(h),robot_tokens=nr))
        return prediction,torch.stack(losses).mean(),{k:sum(s[k] for s in rows)/len(rows) for k in rows[0]}

@torch.no_grad()
def forecast_latents(model,schedule,robot_history,text,human_input,seed=1729):
    """Inference has no robot future target, RGB demo shortcut or completion input."""
    from wan5b_vace_control import token_timesteps
    assert robot_history.ndim==5 and robot_history.shape[1:3]==(48,7)
    clean_input={k:human_input[k] for k in ('human','window_indices')}
    shape=(robot_history.shape[0],48,31,*robot_history.shape[-2:])
    condition=token_only_control(robot_history,shape)
    gen=torch.Generator(device=robot_history.device).manual_seed(seed)
    z=torch.randn(shape,device=robot_history.device,dtype=robot_history.dtype,generator=gen)
    z[:,:,:7]=robot_history
    trained=model.training;model.eval()
    try:
        # Q is fixed during this rollout; encode its demonstration only once.
        h,hm=extract_tokens(model.q,clean_input['human'])
        relations=relation_sequence(h,hm,clean_input['window_indices'])
        for timestep in schedule.timesteps:
            t=timestep.reshape(1).to(z)
            with torch.autocast(device_type=z.device.type,dtype=torch.bfloat16):
                pred=model.control(z,token_timesteps(z,t,model.base.config.patch_size,known_frames=7),text,condition,relations)
            z=schedule.step(pred,timestep,z);z[:,:,:7]=robot_history
        return z
    finally:model.train(trained)

def self_test():
    torch.manual_seed(3)
    linear=nn.Linear(12,9);x=torch.randn(2,12);before=linear(x).detach();m=LoRALinear(linear,4,4)
    assert torch.equal(m(x),before)
    m(x).square().mean().backward();assert m.lora_B.grad.abs().sum()>0 and m.base.weight.grad is None
    anchor=torch.randn(1,48,7,2,3);c=token_only_control(anchor,(1,48,31,2,3))
    assert torch.equal(c[:,:48,:7],anchor) and not c[:,48:96].any() and not c[:,:48,7:].any()
    h=torch.randn(5,512,requires_grad=True);r=torch.randn(7,512,requires_grad=True)
    th=torch.randn_like(h);tr=torch.randn_like(r)
    loss,_=aligned_token_loss(h,r,[(0,3),(1,4)],th,tr);loss.backward()
    assert h.grad.abs().sum()>0 and r.grad.abs().sum()>0 and th.grad is None
    return dict(zero_effect_lora=True,frozen_base=True,no_human_or_future_rgb=True,alignment_gradients_both_sides=True)

if __name__=='__main__':print(self_test())
