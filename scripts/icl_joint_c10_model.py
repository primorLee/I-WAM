"""C10-preserving video/action model with separately supervised dedicated tokens."""
import torch
from torch import nn
from torch.nn import functional as F
from qc_cached512_modules import CachedTokenOnly
from qc_token_lora_modules import relation_sequence,aligned_token_loss
from wan5b_long_demo_microbatch import relation_batch
from icl_dedicated_joint import DedicatedObservedTokens,StructuredResidual,ActionFlowDecoder,own_view_losses,pool_video_memory

def controlled_forward(control,latents,timestep,text,condition,relations,dedicated,bridges):
    """Same legacy arithmetic plus independent, initially-zero residuals."""
    b,_,f,h,w=latents.shape;base=control.base;pt,ph,pw=base.config.patch_size
    if condition.shape[2:]!=latents.shape[2:]:raise ValueError('Current joint stage uses the existing token-only temporal grid')
    if text.shape[0]==1:text=text.expand(b,-1,-1)
    x=base.patch_embedding(latents).flatten(2).transpose(1,2)
    c=control.control_embedding(condition).flatten(2).transpose(1,2)
    nx=x.shape[1]
    temb,tproj,context,_=base.condition_embedder(timestep.flatten(),text,None,timestep_seq_len=nx)
    tproj=tproj.unflatten(2,(6,-1));rope=base.rope(latents)
    semantics,valid=relation_batch(relations)
    q_context=(control.semantic_projection(semantics.to(control.control_embedding.weight)),valid)
    hints={}
    for layer,block,bridge in zip(control.layers,control.control_blocks,bridges):
        # The original block.after is applied after the new residual so it enters
        # both the next C block and this block's hint. At zero initialization this
        # is identical to the original forward, not a second copy of a hint.
        c,_=control._run(block,c,x,context,tproj,rope,q_context)
        c=control._run(bridge,c,dedicated)
        hints[layer]=block.after(c)
    for i,block in enumerate(base.blocks):
        x=control._run(block,x,context,tproj,rope)
        if i in hints:x=x+hints.pop(i)
    shift,gain=(base.scale_shift_table.unsqueeze(0)+temb.unsqueeze(2)).chunk(2,dim=2)
    hidden=(base.norm_out(x.float())*(1+gain.squeeze(2))+shift.squeeze(2)).type_as(x)
    prediction=base.proj_out(hidden).reshape(b,f//pt,h//ph,w//pw,pt,ph,pw,-1)
    prediction=prediction.permute(0,7,1,4,2,5,3,6).flatten(6,7).flatten(4,5).flatten(2,3)
    return prediction,hidden,(b,f//pt,h//ph,w//pw,hidden.shape[-1])

class JointC10(CachedTokenOnly):
    def __init__(self,control,lora_rank=16,lora_alpha=16,teacher_anchor_weight=0,auxiliary_seed=None):
        super().__init__(control,lora_rank,lora_alpha,teacher_anchor_weight)
        width=control.semantic_projection.out_features
        if auxiliary_seed is None:self.dedicated=DedicatedObservedTokens()
        else:
            # Match Stage B's fresh Q initialization independently of the WM
            # constructor's RNG consumption. Preserve bridge/action RNG too.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(auxiliary_seed))
                self.dedicated=DedicatedObservedTokens()
        self.bridges=nn.ModuleList([StructuredResidual(width) for _ in control.layers])
        self.action_decoder=ActionFlowDecoder(width)
        self.loss_weights=dict(object_region=1.,local_feature=1.,gripper_state=1.,relative_position=1.,
            relative_change=1.,demo_progress=.25,action_flow=1.,token_alignment=.1)
        self._local_rgb_cfg={'local_rgb_enabled':False}
        # A frozen native VAE wrapper must not become a registered child module
        # or be copied into the C10/LoRA model checkpoints and optimizer groups.
        object.__setattr__(self,'_local_rgb_vae',None)

    def configure_readout_supervision(self,enabled=True):
        self.readout_supervision_enabled=bool(enabled)
        for name in ('object_region','local_feature','gripper_state','relative_position','relative_change'):
            self.loss_weights[name]=1. if enabled else 0.

    def configure_local_rgb(self,vae,cfg):
        self._local_rgb_cfg=dict(cfg)
        object.__setattr__(self,'_local_rgb_vae',vae)
        if cfg.get('local_rgb_enabled',False) and vae is None:
            raise ValueError('The enabled Stage C local RGB path requires the frozen native VAE')

    def auxiliary_parameters(self):
        for module in (self.dedicated,self.bridges,self.action_decoder):yield from module.parameters()

    def auxiliary_state_dict(self):
        return {name:{k:v.detach().cpu() for k,v in getattr(self,name).state_dict().items()}
                for name in ('dedicated','bridges','action_decoder')}

    def load_auxiliary_state(self,state):
        for name in ('dedicated','bridges','action_decoder'):getattr(self,name).load_state_dict(state[name],strict=True)

    def forward(self,noisy,timesteps,text,condition,sample,supervise=True):
        samples=sample if isinstance(sample,(list,tuple)) else [sample]
        if len(samples)!=noisy.shape[0] or any('joint' not in s for s in samples):raise ValueError('Verified observed inputs are mandatory for every sample')
        relations=[];memories=[];action_context=[];sums={};counts={};local_conditions=[]
        def add(name,value,count):
            if count:
                sums[name]=sums.get(name,0)+value*count;counts[name]=counts.get(name,0)+int(count)
        for s in samples:
            from wan5b_relation_rgb import MissingRelation
            pair,meta=s['cached_tokens']['human']
            rel=relation_sequence(pair.detach(),meta,s['window_indices']) if len(pair) else MissingRelation(pair.detach(),tuple(s['window_indices']))
            relations.append(rel)
            pack=s['joint']
            human,hp=self.dedicated(pack['human'],rel.conditioning_tokens(),view=0)
            robot=[]
            for entry in pack['robots']:
                rz,rp=self.dedicated(entry['observed'],view=entry['view'],actors=entry['actors']);robot.append(rz)
                if supervise and getattr(self,'readout_supervision_enabled',True):
                    ls,ns=own_view_losses(rp,entry['target'],self.dedicated.model.q.pair_indices)
                    for name,value in ls.items():add(name,value,ns[name])
            robot_memory=torch.cat([r['tokens'] for r in robot],2)
            progress,_=self.dedicated.progress(human,dict(robot[0],tokens=robot_memory))
            if self._local_rgb_cfg.get('local_rgb_enabled',False):
                from round_local_rgb import encode_local_rgb_condition
                views=int(pack['view_count'])
                if condition.shape[-1]%views:
                    raise ValueError('Local RGB must preserve every simulation view tile')
                view_width=condition.shape[-1]//views
                local_cfg=dict(self._local_rgb_cfg,height=condition.shape[-2]*16,width=view_width*16)
                # Q sees only observed robot history and the unmasked demo.
                # Neither target/future latents nor ground-truth progress choose
                # this local window, including teacher-forced validation.
                source_sample=dict(s,local_rgb_sources=pack['local_rgb_sources'])
                index=len(local_conditions)
                observed=condition[index:index+1,:48,:7,:,:view_width].detach()
                shape=(1,48,noisy.shape[2],noisy.shape[-2],view_width)
                local,audit=encode_local_rgb_condition(source_sample,self._local_rgb_vae,local_cfg,
                    noisy.device,shape,0,validation=not self.training,anchor=observed,
                    estimated_progress=progress,stage='C')
                full=condition[index:index+1].clone()
                full[:,48:96]=local[:,48:96].repeat(1,1,1,1,views)
                if local_cfg.get('confirmed_input_policy'):
                    full[:,-1:]=local[:,-1:].repeat(1,1,1,1,views)
                local_conditions.append(full)
                audit.update(view_count=views,human_reference_broadcast_to_view_tiles=views>1)
                pack['local_rgb_audit']=audit
            clock=torch.linspace(0,1,human['tokens'].shape[1],device=noisy.device)
            emphasis=.25+.75*torch.exp(-.5*((clock-progress[0])/.2).square())
            memory=(human['tokens']*emphasis[None,:,None,None]).flatten(1,2)
            memories.append(memory);action_context.append(torch.cat((memory,robot_memory.flatten(1,2)),1))
            if supervise:
                if getattr(self,'readout_supervision_enabled',True):
                    ls,ns=own_view_losses(hp,pack['human_target'],self.dedicated.model.q.pair_indices)
                    for name,value in ls.items():add(name,value,ns[name])
                if pack['progress_valid']:
                    add('demo_progress',F.smooth_l1_loss(progress.float(),progress.new_tensor([pack['progress_target']]).float(),beta=.1),1)
                robot_features,rm=s['cached_tokens']['robot']
                if len(pair) and len(robot_features) and s.get('frame_pairs',True) and s['_info']['demo']==s['episode']:
                    links=self.frozen_pair_links(s,pair,meta,robot_features,rm)
                    if links:
                        projection=self.control.semantic_projection
                        h=projection(pair.detach().to(projection.weight));r=projection(robot_features.detach().to(projection.weight))
                        loss,_=aligned_token_loss(h,r,links,None,None,anchor_weight=0.)
                        add('token_alignment',loss,len(links))
        if len({m.shape[1] for m in memories})!=1:raise ValueError('Configured full-demo representation lengths must match')
        if local_conditions:condition=torch.cat(local_conditions)
        prediction,hidden,shape=controlled_forward(self.control,noisy,timesteps,text,condition,relations,torch.cat(memories),self.bridges)
        if supervise:
            for i,s in enumerate(samples):
                pack=s['joint'];actions=pack['actions']
                if actions is None:continue
                v=pool_video_memory(hidden[i:i+1],(1,*shape[1:]),pack['view_count'])
                sigma=(timesteps[i].max()/1000).clamp(0,1).reshape(1).to(v)
                loss,n=self.action_decoder.loss(actions['actions'].to(v),actions['action_seconds'].to(v),v,
                    action_context[i].to(v),actions['current_state'].to(v),actions['action_valid'],sigma=sigma)
                add('action_flow',loss,n['action_commands'])
        aux=prediction.sum()*0;logs={}
        for name in self.loss_weights:
            count=counts.get(name,0);value=sums[name]/count if count else aux*0
            aux=aux+self.loss_weights[name]*value
            logs['aux/'+name]=float(value.detach());logs['count/'+name]=count
        return prediction,aux,logs
