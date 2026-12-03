"""Avoid Python-per-byte conversion when collecting multi-GB ZeRO states."""
import io
import torch
import torch.distributed as dist


def broadcast_checkpoint_object(obj,src_rank,group=dist.group.WORLD,device=torch.device('cpu')):
    if dist.get_rank()==src_rank:
        buffer=io.BytesIO();torch.save(obj,buffer)
        view=buffer.getbuffer()
        length=torch.tensor([view.nbytes],device=device,dtype=torch.long)
        # torch.ByteTensor(bytearray(...)) iterates billions of Python bytes.
        # frombuffer reads exactly the same serialized bytes in bulk.
        payload=torch.frombuffer(view,dtype=torch.uint8).to(device)
        dist.broadcast(length,src=src_rank,group=group)
        dist.broadcast(payload,src=src_rank,group=group)
    else:
        length=torch.zeros(1,device=device,dtype=torch.long)
        dist.broadcast(length,src=src_rank,group=group)
        payload=torch.empty(int(length.item()),device=device,dtype=torch.uint8)
        dist.broadcast(payload,src=src_rank,group=group)
        obj=torch.load(io.BytesIO(payload.cpu().numpy()),map_location=device,weights_only=False)
    return obj


def install():
    import torch.distributed.optim.zero_redundancy_optimizer as zero
    zero._broadcast_object=broadcast_checkpoint_object


if __name__=='__main__':
    import os
    rank=int(os.environ['RANK']);dist.init_process_group('gloo')
    for source in range(dist.get_world_size()):
        expected=torch.arange(2**20,dtype=torch.float32)+source
        obj={'state':{3:{'exp_avg':expected,'step':torch.tensor(7.)}},'param_groups':[{'params':[3],'lr':1e-5}]} if rank==source else None
        got=broadcast_checkpoint_object(obj,source,device=torch.device('cpu'))
        assert torch.equal(got['state'][3]['exp_avg'],expected) and got['state'][3]['step'].item()==7
        assert got['param_groups']==[{'params':[3],'lr':1e-5}]
    if rank==0:print('EIGHT_RANK_BULK_SERIALIZATION_EXACT_VALUES_PASSED',flush=True)
    dist.destroy_process_group()
