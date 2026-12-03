"""Read structured Q sequences, not a mean of the last observation's tokens."""
import math
import torch
from torch import nn

PROGRESS_CONTRACT='full_demo_and_causal_window_tokens_attention_v1'


class TokenSequenceProgress(nn.Module):
    def __init__(self,dim,heads=8,read_queries=4):
        super().__init__()
        if dim%heads:raise ValueError('Progress heads must divide token dimension')
        self.dim,self.heads,self.read_queries=dim,heads,read_queries
        self.query=nn.Parameter(torch.randn(1,read_queries,dim)*.02)
        self.time=nn.Linear(3,dim)
        self.norm=nn.LayerNorm(dim)
        self.robot_reader=nn.MultiheadAttention(dim,heads,dropout=0.,batch_first=True)
        self.human_key=nn.Linear(dim,dim);self.human_value=nn.Linear(dim,dim)
        self.human_query=nn.Linear(dim,dim)
        self.fusion=nn.Sequential(nn.LayerNorm(2*read_queries*dim),nn.Linear(2*read_queries*dim,dim),nn.GELU(),nn.Linear(dim,1))

    def memory(self,tokens):
        if tokens.ndim!=4:raise ValueError('Expected B,time,object-and-relation-tokens,dim')
        t=torch.linspace(0,1,tokens.shape[1],device=tokens.device,dtype=tokens.dtype)
        position=self.time(torch.stack((t,torch.sin(math.pi*t),torch.cos(math.pi*t)),-1))
        return (self.norm(tokens)+position[None,:,None,:]).flatten(1,2)

    def forward(self,human,robot):
        if human.shape[0]!=1 or human.shape[-1]!=self.dim or robot.shape[-1]!=self.dim:
            raise ValueError('One full demonstration and independent causal robot windows required')
        n=robot.shape[0];hm=self.memory(human);rm=self.memory(robot)
        query=self.query.expand(n,-1,-1)
        observed,_=self.robot_reader(query,rm,rm,need_weights=False)
        width=self.dim//self.heads
        q=self.human_query(observed).reshape(n,self.read_queries,self.heads,width).transpose(1,2)
        k=self.human_key(hm).reshape(1,-1,self.heads,width).transpose(1,2)
        v=self.human_value(hm).reshape(1,-1,self.heads,width).transpose(1,2)
        weights=(q@k.transpose(-1,-2)/math.sqrt(width)).softmax(-1)
        context=(weights@v).transpose(1,2).reshape(n,self.read_queries,self.dim)
        progress=self.fusion(torch.cat((observed.flatten(1),context.flatten(1)),dim=-1)).sigmoid().squeeze(-1)
        temporal_alignment=weights.mean((1,2)).reshape(n,human.shape[1],human.shape[2]).sum(-1)
        return progress,temporal_alignment
