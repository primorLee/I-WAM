"""Typed-token pretraining independent of the world-model forward."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from icl_dedicated_joint import DedicatedObservedTokens,own_view_losses
NAMES=('object_region','local_feature','gripper_state','relative_position','relative_change','demo_progress')
class TokenPretrain(nn.Module):
    def __init__(self,reader=None,loss_weights=None):
        super().__init__();self.dedicated=reader if reader is not None else DedicatedObservedTokens()
        self.loss_weights=dict(loss_weights) if loss_weights is not None else {name:(.25 if name=='demo_progress' else 1.) for name in NAMES}
        if set(self.loss_weights)!=set(NAMES) or any(not math.isfinite(value) or value<0 for value in self.loss_weights.values()):
            raise ValueError('Explicit nonnegative finite weights required for every token-pretraining objective')
    def forward(self,pack,relations):
        reader=self.dedicated;human,hp=reader(pack['human'],relations,view=0)
        sums={};counts={}
        def add(name,value,n):
            if n:sums[name]=sums.get(name,0)+value*n;counts[name]=counts.get(name,0)+int(n)
        def observe(pred,target):
            ls,ns=own_view_losses(pred,target,reader.model.q.pair_indices)
            for name,v in ls.items():add(name,v,ns[name])
        observe(hp,pack['human_target']);robots=[]
        for entry in pack['robots']:
            z,p=reader(entry['observed'],view=entry['view'],actors=entry['actors']);robots.append(z);observe(p,entry['target'])
        progress,_=reader.progress(human,dict(robots[0],tokens=torch.cat([r['tokens'] for r in robots],2)))
        if pack['progress_valid']:add('demo_progress',F.smooth_l1_loss(progress.float(),progress.new_tensor([pack['progress_target']]).float(),beta=.1),1)
        total=human['tokens'].sum()*0;logs={}
        for name in NAMES:
            n=counts.get(name,0);value=sums[name]/n if n else total*0
            total=total+self.loss_weights[name]*value
            logs[name]=float(value.detach());logs['count/'+name]=n
        return total,logs
