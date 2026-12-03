"""A longer RGB control timeline with an unchanged, shorter Wan output timeline.

No new parameters: all copied C blocks and their optimizer state are reusable.
The full demonstration goes through C. Only hints for the robot target prefix
are injected into the base. There is no learned progress or temporal rescaling.
"""
import torch
from torch.nn import functional as F
from wan5b_relation_rgb import Wan5BRelationRGBControl


class Wan5BLongDemoRelationRGBControl(Wan5BRelationRGBControl):
    conditioning_contract = 'relateanything512_rgb_longer_demo_target_prefix_v1'

    def forward(self, latents, timestep, text, control, relations, scale=1.0):
        if control.shape[2] == latents.shape[2]:
            return super().forward(latents,timestep,text,control,relations,scale)
        if (latents.shape[0]!=1 or control.shape[:2]!=(1,self.control_channels)
                or control.shape[2]<latents.shape[2] or control.shape[3:]!=latents.shape[3:]):
            raise ValueError('Long demonstration requires the same spatial grid and a shorter target prefix')
        base=self.base
        b,_,f,h,w=latents.shape; fc=control.shape[2]
        pt,ph,pw=base.config.patch_size
        if f%pt or fc%pt:raise ValueError('Temporal patch boundaries must align')
        x=base.patch_embedding(latents).flatten(2).transpose(1,2)
        c=self.control_embedding(control).flatten(2).transpose(1,2)
        nx,nc=x.shape[1],c.shape[1]
        if timestep.ndim!=2 or timestep.shape!=(b,nx):
            raise ValueError('Native first-frame timesteps must cover the target tokens')
        # Demo-only positions contain no robot video, including no predicted future.
        xc=F.pad(x,(0,0,0,nc-nx))
        tc=torch.cat((timestep,timestep[:,-1:].expand(-1,nc-nx)),dim=1)
        temb,tproj,context,_=base.condition_embedder(
            timestep.flatten(),text,None,timestep_seq_len=nx)
        _,cproj,_,_=base.condition_embedder(tc.flatten(),text,None,timestep_seq_len=nc)
        tproj=tproj.unflatten(2,(6,-1)); cproj=cproj.unflatten(2,(6,-1))
        rope=base.rope(latents)
        c_rope=base.rope(latents[:,:,:1].expand(-1,-1,fc,-1,-1))
        semantics=relations.conditioning_tokens().to(self.control_embedding.weight)
        q_context=self.semantic_projection(semantics)
        hints={}
        for layer,block in zip(self.layers,self.control_blocks):
            c,hint=self._run(block,c,xc,context,cproj,c_rope,q_context)
            hints[layer]=hint[:,:nx]
        for i,block in enumerate(base.blocks):
            x=self._run(block,x,context,tproj,rope)
            if i in hints:x=x+scale*hints.pop(i)
        shift,gain=(base.scale_shift_table.unsqueeze(0)+temb.unsqueeze(2)).chunk(2,dim=2)
        shift,gain=shift.squeeze(2),gain.squeeze(2)
        x=(base.norm_out(x.float())*(1+gain)+shift).type_as(x)
        x=base.proj_out(x).reshape(b,f//pt,h//ph,w//pw,pt,ph,pw,-1)
        return x.permute(0,7,1,4,2,5,3,6).flatten(6,7).flatten(4,5).flatten(2,3)
