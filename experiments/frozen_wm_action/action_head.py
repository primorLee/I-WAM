"""Shared recurrent native-action head over frozen observed features.

No phase IDs, task IDs, object truth or future frames are policy inputs.
Each arm queries the same observed visual memory using its measured state.
"""
import torch
from torch import nn

class NativeActionHead(nn.Module):
 def __init__(self,wm_dim=3072,variant='H0',dim=256):
  super().__init__();assert variant in ['H0','H1','H2','H3','H3P'];self.variant=variant;self.dim=dim
  self.raw=nn.Linear(48,dim);self.wm=nn.Linear(wm_dim,dim)
  self.token=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,dim))
  self.state=nn.Sequential(nn.Linear(48,dim),nn.SiLU(),nn.Linear(dim,dim))
  self.domain=nn.Embedding(2,dim);self.arm=nn.Embedding(2,dim);self.kind=nn.Embedding(5,dim)
  self.view=nn.Embedding(3,dim);self.spatial=nn.Embedding(4,dim)
  self.demo_time=nn.Sequential(nn.Linear(3,dim),nn.SiLU(),nn.Linear(dim,dim))
  self.reader=nn.TransformerDecoder(nn.TransformerDecoderLayer(dim,8,dim*4,dropout=0.,
   batch_first=True,norm_first=True),2,norm=nn.LayerNorm(dim))
  self.memory=nn.GRU(dim,dim,batch_first=True)
  self.pose=nn.Linear(dim,18);self.opening=nn.Linear(dim,3)
  self.native=nn.Linear(dim,6);self.command_gripper=nn.Linear(dim,3)
  if variant=='H3P':
   # Replace the removed WM/token projections with a useful nonlinear RGB path.
   # This differs from leaving hundreds of thousands of disconnected parameters.
   del self.wm,self.token
   self.capacity=nn.Sequential(nn.Linear(48,2796),nn.SiLU(),nn.Linear(2796,dim))

 def forward(self,batch,hidden=None):
  state=batch['state'];b,t=state.shape[:2]
  # arm-specific 24 measured fields and their 24 availability bits.
  q=self.state(torch.cat((state.reshape(b*t,2,24),batch['state_mask'].reshape(b*t,2,24).float()),-1))
  q=q+self.domain(batch['domain'])[:,None,None].expand(b,t,2,self.dim).reshape(b*t,2,self.dim)+self.arm.weight[None]
  mem=[];masks=[]
  paths=[(0,'robot_raw',self.raw),(1,'human_raw',self.raw)]
  if self.variant=='H3P':paths += [(0,'robot_raw',self.capacity),(1,'human_raw',self.capacity)]
  else:paths += [(2,'wm',self.wm),(3,'robot_tokens',self.token),(4,'human_tokens',self.token)]
  for kind,key,project in paths:
   if key=='wm' and self.variant in ['H1','H3']:continue
   if key in ['robot_tokens','human_tokens'] and self.variant in ['H2','H3']:continue
   x=batch[key].reshape(b*t,-1,batch[key].shape[-1])
   value=project(x)+self.kind.weight[kind];index=torch.arange(x.shape[1],device=x.device)
   if key in ['wm','robot_raw']:
    value=value+self.view(index//4)[None]+self.spatial(index%4)[None]
   elif key=='robot_tokens':value=value+self.view((index//56).clamp_max(2))[None]
   elif key=='human_raw':
    clock=(index//4).float()/16
    value=value+self.spatial(index%4)[None]+self.demo_time(torch.stack((clock,torch.sin(torch.pi*clock),torch.cos(torch.pi*clock)),-1))[None]
   mem.append(value);masks.append(batch[key+'_valid'].reshape(b*t,-1))
  memory=torch.cat(mem,1);valid=torch.cat(masks,1);assert valid.any(-1).all()
  features=self.reader(q,memory,memory_key_padding_mask=~valid)
  seq=features.reshape(b,t,2,self.dim).permute(0,2,1,3).reshape(b*2,t,self.dim)
  seq,hidden=self.memory(seq,hidden)
  h=seq.reshape(b,2,t,self.dim).permute(0,2,1,3)
  return dict(pose=self.pose(h).reshape(b,t,2,3,6).transpose(2,3),
   opening=self.opening(h).transpose(2,3),native=self.native(h),
   command_gripper=self.command_gripper(h),hidden=hidden)
