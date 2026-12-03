"""Cached 512-D conditioning; optimize C and Wan LoRA, never a visual Q."""
import copy,os
import torch
from torch import nn
from qc_token_lora_modules import install_wan_lora,relation_sequence,aligned_token_loss,token_only_control
from qc_token_lora_data import teacher_links
from qc_frozen_pair_links import FrozenPairLinks


class CachedTokenOnly(nn.Module):
    def __init__(self,control,lora_rank=16,lora_alpha=16,teacher_anchor_weight=.25):
        super().__init__();self.control=control
        assert teacher_anchor_weight>=0
        self.teacher_anchor_weight=teacher_anchor_weight
        # Keep this frozen state solely for compatibility with complete saved
        # checkpoints. With weight zero, no reference forward is performed.
        self.reference_projection=copy.deepcopy(control.semantic_projection).eval().requires_grad_(False)
        self.lora_modules=install_wan_lora(control.base,lora_rank,lora_alpha)
        self.frozen_pair_links=FrozenPairLinks()

    @property
    def base(self):return self.control.base

    def train(self,mode=True):
        super().train(mode);self.base.eval();self.reference_projection.eval();return self

    def forward(self,noisy,timesteps,text,condition,sample,supervise=True):
        samples=sample if isinstance(sample,(tuple,list)) else [sample]
        assert len(samples)==noisy.shape[0]
        pairs=[s['cached_tokens']['human'] for s in samples]
        from wan5b_relation_rgb import MissingRelation
        relations=[relation_sequence(h.detach(),hm,s['window_indices']) if len(h) else
                   MissingRelation(h.detach(),tuple(s['window_indices'])) for (h,hm),s in zip(pairs,samples)]
        prediction=self.control(noisy,timesteps,text,condition,relations)
        if not supervise:return prediction,prediction.sum()*0,{}
        losses=[];stats=[];projection=self.control.semantic_projection
        for s,(h,hm) in zip(samples,pairs):
            r,rm=s['cached_tokens']['robot'];links=[]
            if len(h) and len(r) and s.get('frame_pairs',True):
                if os.environ.get('IWAM_INPUT_PIPELINE')=='baseline':links,_,_=teacher_links(s,hm,rm,h.device)
                else:links=self.frozen_pair_links(s,h,hm,r,rm)
            # The auxiliary loss learns C's existing input projection. Computing
            # a loss between two fixed cached tensors alone cannot train anything.
            projected_h=projection(h.detach().to(projection.weight))
            if links:
                projected_r=projection(r.detach().to(projection.weight))
                reference_h=reference_r=None
                if self.teacher_anchor_weight:
                    with torch.no_grad():
                        reference_h=self.reference_projection(h.detach().to(self.reference_projection.weight))
                        reference_r=self.reference_projection(r.detach().to(self.reference_projection.weight))
                frame_weights=s.get('frame_pair_weights',{})
                link_weights=[frame_weights.get((hm[a][0],rm[b][0]),1.) for a,b in links]
                loss,row=aligned_token_loss(projected_h,projected_r,links,reference_h,reference_r,
                    link_weights=link_weights,anchor_weight=self.teacher_anchor_weight)
            else:
                loss=projected_h.sum()*0;row=dict(token_alignment=0.,token_alignment_raw=0.,teacher_anchor=0.,aligned_pairs=0,
                                               alignment_weight_mean=0.,alignment_weight_sum=0.)
            losses.append(loss);stats.append(dict(row,human_tokens=len(h),robot_tokens=len(r),
                missing_relation=float(not len(h)),
                missing_local_rgb=float(s.get('local_rgb_audit',{}).get('missing',False)),
                contact_regions_available=float(s['contact_regions_available']),
                interaction_supervised_example=float(bool(links)),
                rh20t_examples=float(s['dataset']=='RH20T'),
                rh20t_supervised_examples=float(s['dataset']=='RH20T' and bool(links))))
        return prediction,torch.stack(losses).mean(),{k:sum(r[k] for r in stats)/len(stats) for k in stats[0]}


@torch.no_grad()
def forecast_cached_latents(model,schedule,robot_history,text,human_tokens,metadata,window_indices,seed=1729):
    """Inference needs the same 512-D cache and actual robot history as training."""
    from wan5b_vace_control import token_timesteps
    assert robot_history.ndim==5 and robot_history.shape[1:3]==(48,7)
    shape=(robot_history.shape[0],48,31,*robot_history.shape[-2:])
    condition=token_only_control(robot_history,shape)
    gen=torch.Generator(device=robot_history.device).manual_seed(seed)
    z=torch.randn(shape,device=robot_history.device,dtype=robot_history.dtype,generator=gen);z[:,:,:7]=robot_history
    relations=relation_sequence(human_tokens.detach(),metadata,window_indices)
    previous=model.training;model.eval()
    try:
        for timestep in schedule.timesteps:
            t=timestep.reshape(1).to(z)
            with torch.autocast(z.device.type,dtype=torch.bfloat16):
                pred=model.control(z,token_timesteps(z,t,model.base.config.patch_size,known_frames=7),text,condition,relations)
            z=schedule.step(pred,timestep,z);z[:,:,:7]=robot_history
        return z
    finally:model.train(previous)
