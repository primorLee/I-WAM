"""Same observed-Q computation with bounded robot batches and recomputation."""
import torch
from torch.utils.checkpoint import checkpoint


def read_observed(q,human,robot,chunk_size=0,recompute=False):
    use_checkpoint=recompute and torch.is_grad_enabled()
    def read(x):return checkpoint(q,x,use_reentrant=False) if use_checkpoint else q(x)
    h=read(human)
    if not chunk_size or len(robot)<=chunk_size:return h,read(robot)
    outputs=[read(robot[i:i+chunk_size]) for i in range(0,len(robot),chunk_size)]
    return h,{k:torch.cat([v[k] for v in outputs],dim=0) for k in outputs[0]}
