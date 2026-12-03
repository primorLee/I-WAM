"""Causal cache joining and train-only native-domain normalization."""
import numpy as np,torch
from torch.nn import functional as F

def sequence(packet,start,length,stats):
 labels=packet['labels'];n=len(labels['state']);ix=np.minimum(np.arange(start,start+length),n-1)
 real=np.arange(start,start+length)<n;domain=0 if packet['domain']=='h2r' else 1
 state=torch.tensor(labels['state'][ix],dtype=torch.float32)
 mask=torch.tensor(labels['state_mask'][ix],dtype=torch.bool)
 state=(state-stats['state_mean'][domain])/stats['state_std'][domain];state[~mask]=0
 anchors=np.asarray([x['control_index'] for x in packet['rows']]);pick=np.searchsorted(anchors,ix,side='right')-1
 assert (pick>=0).all() and (anchors[pick]<=ix).all()
 out=dict(state=state,state_mask=mask,domain=torch.tensor(domain),
  target_pose=torch.tensor(labels['pose'][ix],dtype=torch.float32)/stats['pose_std'][domain],
  pose_valid=torch.tensor(labels['pose_valid'][ix]&real[:,None,None]),
  target_opening=torch.tensor(labels['opening'][ix],dtype=torch.float32),
  target_commands=torch.tensor(labels['commands'][ix],dtype=torch.float32),
  command_valid=torch.tensor(labels['command_valid'][ix]&real))
 limits=dict(wm=(12,3072),robot_tokens=(168,256),robot_raw=(12,48),human_tokens=(935,256),human_raw=(68,48))
 for key,(count,width) in limits.items():
  values=[];valid=[]
  for i in pick:
   row=packet['rows'][int(i)]
   value={'wm':row['wm'],'robot_tokens':row['tokens'],'robot_raw':row['raw'],
    'human_tokens':packet['human_tokens'],'human_raw':packet['human_raw']}[key].float().reshape(-1,width)
   assert len(value)<=count,(key,value.shape)
   values.append(F.pad(value,(0,0,0,count-len(value))));valid.append(torch.arange(count)<len(value))
  out[key]=torch.stack(values);out[key+'_valid']=torch.stack(valid)
 return out

def statistics(packets):
 # Streaming sums over measured fields. Validation and test are never touched.
 sums=np.zeros((2,48));squares=sums.copy();counts=sums.copy();ps=np.zeros((2,3,2,6));pc=ps.copy()
 for p in packets:
  assert p['split']=='train';d=0 if p['domain']=='h2r' else 1;x=p['labels']
  state=x['state'].astype(np.float64);valid=x['state_mask'];sums[d]+=(state*valid).sum(0);squares[d]+=(state**2*valid).sum(0);counts[d]+=valid.sum(0)
  target=x['pose'].astype(np.float64);mask=x['pose_valid'][...,None];ps[d]+=(target**2*mask).sum(0);pc[d]+=np.broadcast_to(mask,target.shape).sum(0)
 mean=sums/np.maximum(counts,1);sd=np.sqrt(np.maximum(squares/np.maximum(counts,1)-mean**2,1e-6))
 pose_std=np.sqrt(ps/np.maximum(pc,1)).clip(.001)
 return {k:torch.tensor(v,dtype=torch.float32) for k,v in dict(state_mean=mean,state_std=sd,pose_std=pose_std).items()}

def losses(pred,batch):
 known=batch['pose_valid'];zero=pred['pose'].sum()*0
 pose=F.smooth_l1_loss(pred['pose'][known],batch['target_pose'][known]) if known.any() else zero
 opening=F.binary_cross_entropy_with_logits(pred['opening'][known],batch['target_opening'][known]) if known.any() else zero
 cm=batch['command_valid'];truth=batch['target_commands'].reshape(*cm.shape,2,7)
 native=F.smooth_l1_loss(pred['native'][cm],truth[cm][...,:6],beta=.1) if cm.any() else zero
 grip=F.cross_entropy(pred['command_gripper'][cm].reshape(-1,3),(truth[cm][...,6].round().long()+1).reshape(-1)) if cm.any() else zero
 return pose+opening+native+grip,dict(pose=pose,opening=opening,native=native,command_gripper=grip,
  valid_pose_labels=int(known.sum()),valid_native_commands=int(cm.sum())*2)
