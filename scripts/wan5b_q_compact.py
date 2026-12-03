"""Three representation objectives and causal continuous demo-position readout.

Masks and frozen-VAE reconstruction targets are supervision only. No category,
event class, physical-state label, mask or contact bit enters the Q forward pass.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from wan5b_vae_token_q import SharedVAETokenQ

OBJECTIVES = ('object_region', 'local_feature', 'sparse_contact', 'demo_progress')
LOSS_CONTRACT = 'normalized_features_valid_count_v1'
from wan5b_q_canonical_slots import FIXED_SLOT_POLICY
DIMENSIONS = dict(channels=48, dim=256, entities=6, entity_tokens=4,
                  pair_tokens=2, heads=8, layers=4, grid=(8, 12))


class CompactSupervisedQ(nn.Module):
    architecture = 'shared_wan_vae_compact_q_v2'

    def __init__(self, **dimensions):
        super().__init__()
        self.q = SharedVAETokenQ(**(DIMENSIONS | dimensions))
        d, c, k = self.q.dim, self.q.channels, self.q.entity_tokens
        self.region = nn.Sequential(nn.LayerNorm(k*d), nn.Linear(k*d, math.prod(self.q.grid)))
        self.local_feature = nn.Sequential(nn.LayerNorm(k*d), nn.Linear(k*d, d),
                                          nn.GELU(), nn.Linear(d, 4*c))
        self.contact = nn.Sequential(nn.LayerNorm(self.q.pair_tokens*d),
                                    nn.Linear(self.q.pair_tokens*d, d), nn.GELU(), nn.Linear(d, 1))
        self.progress_human = nn.Linear(d, d)
        self.progress_robot = nn.Linear(d, d)
        self.progress = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, 1))

    def readouts(self, z):
        b, t, e, _, _ = z['entities'].shape
        x = z['entities'].flatten(-2)
        # One logit per unordered object pair: contact is symmetric.
        return dict(region_logits=self.region(x).reshape(b,t,e,*self.q.grid),
                    local_feature=self.local_feature(x).reshape(b,t,e,self.q.channels,2,2),
                    contact_logits=self.contact(z['pairs'].flatten(-2)).squeeze(-1))

    def forward(self, human_latents, robot_observations, human_indices=None):
        if human_latents.ndim != 5 or human_latents.shape[0] != 1:
            raise ValueError('Expected one complete human demonstration')
        if robot_observations.ndim != 5 or robot_observations.shape[2] < 1:
            raise ValueError('Expected independently encoded causal robot observation windows')
        from wan5b_q_chunked_forward import read_observed
        h,r_all=read_observed(self.q,human_latents,robot_observations,
            chunk_size=getattr(self,'robot_forward_chunk_size',0),
            recompute=self.training and getattr(self,'checkpoint_q_features',False))
        # Each batch element ends at its actual observation time; other windows
        # (including later observations) never enter its attention memory.
        r = {k:v[:,-1:].transpose(0,1) for k,v in r_all.items()}
        alignment={}
        if hasattr(self,'token_progress'):
            progress_memory=r_all['tokens']
            if hasattr(self,'object_alignment'):
                progress_memory,alignment=self.object_alignment(h['entities'],r_all['entities'],progress_memory)
            progress,scores=self.token_progress(h['tokens'],progress_memory)
        else:
            h_summary = h['tokens'].mean(2)[0]
            r_summary = r['tokens'].mean(2)[0]
            scores = self.progress_robot(r_summary) @ self.progress_human(h_summary).T / math.sqrt(self.q.dim)
            context = scores.softmax(-1) @ h_summary
            progress = self.progress(torch.cat((r_summary,context),-1)).sigmoid().squeeze(-1)
        selected = h if human_indices is None else {k:v[:,human_indices] for k,v in h.items()}
        return dict(human=self.readouts(selected), robot=self.readouts(r), progress=progress,
                    demo_alignment=scores, human_tokens=h['tokens'], robot_tokens=r['tokens'], **alignment)

    def conditions(self, human_latents, robot_observations, *,
                   demonstration_source='human', training_condition=False):
        """Human tokens always condition C; current robot tokens only in robot-demo training.

        Robot observations still drive progress for every mode. The RGB first
        frame belongs to the world model's separate native conditioning path.
        """
        if demonstration_source not in ('human','robot') or type(training_condition) is not bool:
            raise ValueError('Explicit human/robot demo source and training boolean required')
        if demonstration_source == 'robot' and not training_condition:
            raise ValueError('Robot-token conditioning is only enabled for robot-demo training')
        if robot_observations.shape[0] != 1:
            raise ValueError('One actual robot observation window per generation')
        result = self(human_latents,robot_observations)
        human = result['human_tokens'].flatten(1,2) + self.q.source_embedding[0]
        tokens = human
        if training_condition and demonstration_source == 'robot':
            robot = result['robot_tokens'].flatten(1,2) + self.q.source_embedding[1]
            tokens = torch.cat((human,robot),1)
        return dict(tokens=tokens, progress=result['progress'])


def mask_feature_targets(latents, masks, valid):
    """Object masks [O,T,H,W] -> mask grid and masked object-relative 2x2 VAE target.

    Targets are detached. Empty/occluded regions stay unknown. Each 2x2 cell has
    its own validity flag; missing object pixels are not zero-valued targets.
    Latents here are [C,T,H,W], sampled from the frozen encoder.
    """
    z=latents.detach().float(); m=masks.detach().float()
    if z.ndim!=4 or m.ndim!=4 or m.shape[1]!=z.shape[1] or valid.shape!=m.shape[:2]:
        raise ValueError('Incompatible object/feature target shapes')
    if valid.dtype!=torch.bool or not torch.isfinite(m).all() or ((m<0)|(m>1)).any():
        raise ValueError('Mask targets must be finite occupancy values with boolean validity')
    o,t=m.shape[:2]; h,w=z.shape[-2:]
    grid=F.adaptive_avg_pool2d(m.reshape(o*t,1,*m.shape[-2:]),(h,w)).reshape(o,t,h,w)
    region_valid=valid & (grid.flatten(2).sum(-1)>0)
    features=z.new_zeros(o,t,z.shape[0],2,2)
    feature_valid=torch.zeros(o,t,2,2,dtype=torch.bool,device=z.device)
    for oi,ti in torch.nonzero(region_valid).tolist():
        mask=grid[oi,ti]; yy,xx=torch.where(mask>0)
        ya,yb=int(yy.min()),int(yy.max())+1; xa,xb=int(xx.min()),int(xx.max())+1
        crop=mask[ya:yb,xa:xb]
        numerator=F.adaptive_avg_pool2d((z[:,ti,ya:yb,xa:xb]*crop)[None],(2,2))[0]
        denominator=F.adaptive_avg_pool2d(crop[None,None],(2,2))[0,0]
        features[oi,ti]=numerator/denominator.clamp_min(1e-8)
        feature_valid[oi,ti]=denominator>0
    return dict(masks=grid,mask_valid=region_valid,local_features=features,
                feature_valid=feature_valid)


def assign_regions(prediction, target, slot_policy='hungarian'):
    from scipy.optimize import linear_sum_assignment
    from wan5b_q_dynamic_objects import DYNAMIC_SLOT_POLICY
    logits=prediction['region_logits'][0].transpose(0,1) # slots,time,h,w
    masks,valid=target['masks'],target['mask_valid']
    if valid.dtype!=torch.bool or masks.ndim!=4 or valid.shape!=masks.shape[:2]:
        raise ValueError('Invalid mask supervision')
    if len(masks)>len(logits):raise ValueError('More objects than Q slots; do not silently discard')
    known=torch.where(valid.any(1))[0]
    if slot_policy == FIXED_SLOT_POLICY:
        slots=target.get('slot_indices')
        roles=target.get('object_roles')
        if (slots is None or slots.dtype!=torch.long or slots.shape!=(len(masks),)
                or roles is None or len(roles)!=len(masks)):
            raise ValueError('Fixed slots require audited canonical slot indices and object roles')
        values=slots.tolist()
        if len(set(values))!=len(values) or any(s<0 or s>=len(logits) for s in values):
            raise ValueError('Canonical slots must be unique and in range')
        if any(role not in ('effector','object') or (role=='effector')!=(s==0)
               for s,role in zip(values,roles)):
            raise ValueError('Only the acting subject may occupy slot zero')
        return {int(i):int(slots[i]) for i in known.tolist()}
    result={}; available=list(range(len(logits)))
    if slot_policy == DYNAMIC_SLOT_POLICY:
        if any(k in target for k in ('slot_indices','canonical_object_slots','object_correspondence','matches')):
            raise ValueError('Dynamic per-view targets must not contain fixed slots or pairs')
        roles=target.get('object_roles',[])
        if (len(roles)!=len(masks) or roles.count('effector')!=1
                or any(r not in ('effector','object') for r in roles)):
            raise ValueError('Independent targets require exactly one actor role')
        actor=roles.index('effector')
        if actor in known.tolist():result[actor]=0
        known=known[known!=actor];available=list(range(1,len(logits)))
    elif slot_policy != 'hungarian':raise ValueError('Unknown Q slot policy')
    if not len(known):return result
    with torch.no_grad():
        costs=[]
        for i in known.tolist():
            selected=logits[available][:,valid[i]]
            p=selected.sigmoid();g=masks[i,valid[i]][None]
            if not torch.isfinite(g).all() or ((g<0)|(g>1)).any():raise ValueError('Bad mask values')
            intersection=(p*g).sum((-1,-2));denominator=(p+g).sum((-1,-2))
            dice=1-(2*intersection+1e-6)/(denominator+1e-6)
            bce=F.binary_cross_entropy_with_logits(selected,g.expand_as(p),reduction='none').mean((-1,-2))
            costs.append((dice+bce).mean(1))
        # One assignment for a whole single-view track, never per-frame swaps
        # and never a human-object to robot-object pseudo label.
        slot,object_col=linear_sum_assignment(torch.stack(costs,1).cpu().numpy())
    result.update({int(known[j]):int(available[i]) for i,j in zip(slot,object_col)})
    return result


def compact_loss(prediction, labels, pair_indices, weights=None, slot_policy='hungarian', return_components=False):
    weights=dict(object_region=1.,local_feature=1.,sparse_contact=1.,demo_progress=.25) | (weights or {})
    if set(weights)!=set(OBJECTIVES) or any(not math.isfinite(v) or v<0 for v in weights.values()):
        raise ValueError('Unexpected objective or weight')
    terms={};counts={}
    def add(name,loss_sum,count):
        terms.setdefault(name,[]).append(loss_sum);counts[name]=counts.get(name,0)+int(count)
    pair_map={tuple(map(int,p)):i for i,p in enumerate(pair_indices.tolist())}
    for side in ('human','robot'):
        p,g=prediction[side],labels[side];assignment=assign_regions(p,g,slot_policy)
        for obj,slot in assignment.items():
            valid=g['mask_valid'][obj];logits=p['region_logits'][0,:,slot][valid];mask=g['masks'][obj][valid]
            if not torch.isfinite(mask).all() or ((mask<0)|(mask>1)).any():raise ValueError('Bad mask values')
            prob=logits.sigmoid();dice=1-(2*(prob*mask).sum((-1,-2))+1e-6)/((prob+mask).sum((-1,-2))+1e-6)
            bce=F.binary_cross_entropy_with_logits(logits.float(),mask.float(),reduction='none').mean((-1,-2))
            add('object_region',(bce+dice).sum(),valid.sum())
            known=g['feature_valid'][obj]
            if known.dtype!=torch.bool:raise ValueError('Feature validity must be boolean')
            known=known & valid[:,None,None]
            if known.any():
                # Each valid ROI cell is one feature vector, not C scalar labels.
                target=g['local_features'][obj].detach().movedim(1,-1)[known].float()
                if not torch.isfinite(target).all():raise ValueError('Invalid frozen-VAE target')
                features=p['local_feature'][0,:,slot].movedim(1,-1)[known].float()
                squared_distance=(F.normalize(features,dim=-1,eps=1e-8)-F.normalize(target,dim=-1,eps=1e-8)).square().sum(-1)
                add('local_feature',squared_distance.sum(),known.sum())
        if 'contact_valid' in g:
            valid=g['contact_valid']
            if valid.dtype!=torch.bool:raise ValueError('Contact validity must be boolean')
            for i in assignment:
                for j in assignment:
                    if i>=j:continue
                    known=valid[i,j]
                    # Contact is only usable where both physical identities are visible/tracked.
                    known=known & g['mask_valid'][i] & g['mask_valid'][j]
                    if not known.any():continue
                    y=g['contact'][i,j,known]
                    if not torch.isfinite(y).all() or ((y!=0)&(y!=1)).any():raise ValueError('Known contact must be 0 or 1')
                    pair=pair_map[tuple(sorted((assignment[i],assignment[j])))]
                    add('sparse_contact',F.binary_cross_entropy_with_logits(p['contact_logits'][0,known,pair].float(),y.float(),reduction='sum'),known.sum())
    if 'progress_valid' in labels:
        known=labels['progress_valid']
        if known.dtype!=torch.bool:raise ValueError('Progress validity must be boolean')
        if known.any():
            target=labels['progress'][known]
            if not torch.isfinite(target).all() or ((target<0)|(target>1)).any():raise ValueError('Invalid matched demo position')
            add('demo_progress',F.smooth_l1_loss(prediction['progress'][known],target.float(),beta=.1,reduction='sum'),known.sum())
    if not terms:raise ValueError('No supervised targets')
    # Never evaluate unknown target values (including NaNs) in a loss term.
    total=prediction['progress'].sum()*0
    logs={};sums={}
    for name,values in terms.items():
        sums[name]=torch.stack(values).sum()
        value=sums[name]/counts[name];total=total+weights[name]*value
        logs[name]=dict(loss=float(value.detach()),known_count=counts[name])
    if return_components:return total,logs,dict(sums=sums,counts=counts)
    return total,logs
