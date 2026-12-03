"""Pretrain typed visual tokens; the existing WM and its optimizers are read-only."""
import argparse,contextlib,hashlib,json,os,signal,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from icl_token_pretrain_loss import TokenPretrain,NAMES
from icl_token_checkpoint import retire_token_optimizers,dedicated_optimizer_subset
from icl_joint_observations import JointObservations
from train_icl_joint_c10 import Demos,draw,remap,validation_set,atomic_json,digest
from qc_token_lora_modules import relation_sequence
from round_token_pretrain import (validate_config,validate_stage_a,validate_resume,learning_rate,PairedH2RSampler)
from qc_stage_a_bootstrap import freeze_vae

def main():
 p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--output');p.add_argument('--checkpoint');p.add_argument('--sim-manifest');p.add_argument('--sim-val-manifest');p.add_argument('--updates',type=int);p.add_argument('--smoke',action='store_true');p.add_argument('--initialize-from-joint',action='store_true');p.add_argument('--full-validation-interval',type=int,default=0);a=p.parse_args()
 round_cfg=validate_config(json.loads(Path(a.config).read_text())) if a.config else None
 if round_cfg:
  if a.initialize_from_joint or a.sim_manifest or a.sim_val_manifest:p.error('Round stage B starts fresh and uses paired H2R only')
  if a.updates is not None and a.updates!=round_cfg['max_steps']:p.error('--updates must match the locked round configuration')
  a.output=a.output or round_cfg['output'];a.checkpoint=a.checkpoint or round_cfg['stage_A_checkpoint'];a.updates=round_cfg['max_steps']
 else:
  if not all((a.output,a.checkpoint,a.sim_manifest,a.sim_val_manifest)):p.error('Legacy mode requires --output, --checkpoint and both simulation manifests')
  a.updates=1000 if a.updates is None else a.updates
 root=Path(os.environ.get('IWAM_ROOT',Path(__file__).resolve().parents[1])).resolve();os.chdir(root)
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 preloaded=None
 if round_cfg and round_cfg.get('round20261105_full_cohort'):
  from round_training_readiness import enforce_full_readiness
  preloaded=torch.load(a.checkpoint,map_location='cpu',mmap=True,weights_only=False)
  validate_stage_a(preloaded,round_cfg)
  readiness_cfg=dict(remap(preloaded['config']),round20261105_full_cohort=True,
   training_stage='B',output_dir=str(out),local_rgb_enabled=False,full_demo_rgb_enabled=False)
  enforce_full_readiness(readiness_cfg,'B',out)
 rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);device=torch.device('cuda',local)
 if round_cfg and world!=round_cfg['training_world_size']:raise ValueError('Round stage B requires exactly two GPU ranks')
 torch.cuda.set_device(device);dist.init_process_group('nccl',device_id=device);torch.set_num_threads(4)
 import fcntl
 lock=(out/f'rank{rank}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 run_started=time.time();previous_gpu_hours=0.
 stopping=False
 def stop(*_):
  nonlocal stopping
  stopping=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGUSR1,stop)
 def status(phase,**kw):atomic_json(out/f'status_rank{rank}.json',dict(phase=phase,rank=rank,pid=os.getpid(),unix=time.time(),**kw))
 status('preparing_token_pretrain')
 import cv2;cv2.setNumThreads(1)
 from qc_cached512_data import Cached512H2R
 from wan5b_native_weights import make_native_vae
 cp=preloaded if preloaded is not None else torch.load(a.checkpoint,map_location='cpu',mmap=True,weights_only=False)
 preloaded=None;wm_step=int(cp['step'])
 if round_cfg:validate_stage_a(cp,round_cfg)
 else:assert wm_step>=17780
 source_sha=digest(a.checkpoint) if rank==0 else None
 source_sha_message=[source_sha];dist.broadcast_object_list(source_sha_message,src=0);source_sha=source_sha_message[0]
 source_reader=cp['joint']['dedicated'] if a.initialize_from_joint else None
 source_pretrain_step=int(cp.get('dedicated_pretrain_step',0))
 cfg=remap(cp['config'])
 if round_cfg:
  cfg=dict(cfg,training_stage='B',output_dir=str(out),local_rgb_enabled=False,full_demo_rgb_enabled=False)
 else:
  pool=Path(remap(cp['active_training_pool']['path']));assert digest(pool)==cp['active_training_pool']['sha256']
  ids={v['episode'] for v in json.loads(pool.read_text())['records'] if v['dataset']=='H2R'}
 del cp
 data=Cached512H2R(cfg);data.records={k:[remap(r) for r in rs] for k,rs in data.records.items()}
 if round_cfg:
  from types import SimpleNamespace
  demos=SimpleNamespace(data=data)
  sampler=PairedH2RSampler(data,round_cfg,world)
  valrobots=sorted(data.records['validation'],key=lambda r:r['episode_id']);sim=simval=None;extra_rows=[]
 else:
  import render_qc_cached512_full_rollouts as legacy
  from h2r_sim_mixed_data import SimData
  from icl_joint_validation import HeldoutSimData
  demos=Demos(data,cfg,legacy,ids);sim=SimData(a.sim_manifest,root,demos);simval=HeldoutSimData(a.sim_val_manifest,root,demos,allow_partial=False)
  valrobots,_=validation_set(demos);assert len(demos.two)+len(demos.general)==388 and len(sim.rows)==318 and len(valrobots)==18 and len(simval.rows)==28
  extra_rows=[r['human_row'] for d in (sim,simval) for r in d.rows]
 vae=make_native_vae(cfg);vae_contract=freeze_vae(vae);observations=JointObservations(root,cfg,demos,vae,device,extra_rows)
 seed=round_cfg['seed'] if round_cfg else 20261027
 lr=round_cfg['learning_rate'] if round_cfg else 1e-4
 decay=round_cfg['weight_decay'] if round_cfg else .01
 microbatches=sampler.microbatches if round_cfg else 2
 weights=round_cfg['loss_weights'] if round_cfg else None
 torch.manual_seed(seed);model=TokenPretrain(loss_weights=weights).to(device);network=DDP(model,device_ids=[local],find_unused_parameters=True)
 opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=decay,
  betas=tuple(round_cfg['optimizer_betas']) if round_cfg else (.9,.999),eps=round_cfg['optimizer_eps'] if round_cfg else 1e-8)
 step=0;initial=None
 if a.initialize_from_joint:
  assert source_reader is not None and source_pretrain_step>=1000
  model.dedicated.load_state_dict(source_reader,strict=True);del source_reader
  shard_path=Path(a.checkpoint).parent/f'opt_step{wm_step:06d}_rank{rank}.pt'
  shard=torch.load(shard_path,map_location='cpu',mmap=True,weights_only=False)
  opt.load_state_dict(dedicated_optimizer_subset(shard['aux'],model.dedicated))
  torch.set_rng_state(shard['rng_cpu']);torch.cuda.set_rng_state(shard['rng_cuda']);step=source_pretrain_step
  status('token_initialized_from_current_joint',source_step=wm_step,pretrain_step=step,aux_updates=shard['aux_updates'],optimizer_restored=True)
  del shard
 latest=out/'latest.json'
 if latest.exists():
  state=json.loads(latest.read_text());path=Path(state['weights']);assert digest(path)==state['sha256']
  d=torch.load(path,map_location=device,weights_only=False)
  if round_cfg:
   validate_resume(d,round_cfg,source_sha,data.summary['holdout_exclusion']['remaining_manifest_sha256'],wm_step)
   previous_gpu_hours=float(d.get('gpu_hours',0.))
  model.dedicated.load_state_dict(d['dedicated']);opt.load_state_dict(d['optimizer']);step=d['pretrain_step'];initial=d['initial_validation'];del d
  if round_cfg:
   rng_path=out/f'rng_step{step:06d}_rank{rank}.pt';rng_receipt=json.loads(rng_path.with_suffix('.json').read_text())
   assert rng_receipt['complete'] and rng_receipt['rank']==rank and rng_receipt['step']==step and rng_receipt['sha256']==digest(rng_path)
  rng=torch.load(out/f'rng_step{step:06d}_rank{rank}.pt',map_location='cpu',weights_only=False);torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['cuda'])
 elif not a.initialize_from_joint:torch.manual_seed(seed+rank)
 writer=None
 if rank==0:
  atomic_json(out/'data.json',dict(stage='dedicated_token_pretraining',h2r_train=len(sampler.rows) if round_cfg else 388,
   simulation_train=len(sim.rows) if sim else 0,h2r_validation=len(valrobots),simulation_validation=len(simval.rows) if simval else 0,
   world_size=world,global_batch=world*microbatches,wm_step=wm_step,wm_parameters_updated=False,objectives=list(NAMES),
   updates=a.updates,learning_rate=lr,source_checkpoint=str(Path(a.checkpoint).resolve()),source_checkpoint_sha256=source_sha,
   training_config=round_cfg,data_version=data.summary,vae=vae_contract))
  if round_cfg:
   from torch.utils.tensorboard import SummaryWriter
   writer=SummaryWriter(str(out/'tensorboard'),purge_step=step+1 if latest.exists() else None)
   atomic_json(out/'config.json',round_cfg)
 @torch.no_grad()
 def prepare(s):
  if '_info' not in s:s['_info']=dict(demo=s['episode'],robot=s['episode'],two_cube=False)
  z=s.get('robot_latent')
  if z is None:
   views=s.get('robot_views');views=views if views is not None else [s['robot_rgb']]
   zz=[]
   with torch.autocast('cuda',dtype=torch.bfloat16):
    for view in views:
     pixels=torch.from_numpy(view[:25]).permute(3,0,1,2).to(device).float()/127.5-1
     zz.append(torch.stack(vae.encode([pixels])).detach())
   z=torch.cat(zz,dim=-1)
  z=z.to(device);pack=observations.prepare(s,z,with_actions=False)
  from wan5b_relation_rgb import MissingRelation
  h,meta=s['cached_tokens']['human'];h=h.detach().to(device)
  rel=(relation_sequence(h,meta,s['window_indices']) if len(h) else MissingRelation(h,tuple(s['window_indices']))).conditioning_tokens()
  return pack,rel
 def average(rows):
  result={};total=0.
  for name in NAMES:
   count=sum(v['count/'+name] for v in rows)
   mean=sum(v[name]*v['count/'+name] for v in rows)/max(count,1)
   result[name]=mean;result['count/'+name]=count;total+=model.loss_weights[name]*mean
  result['loss']=total;return result
 @torch.no_grad()
 def validate(short=False):
  model.eval();rows=[]
  jobs=[('h2r',i) for i in range(len(valrobots))]+([('sim',i) for i in range(len(simval.rows))] if simval else [])
  if short:jobs=[('h2r',i) for i in range(min(4,len(valrobots)))]+([('sim',i) for i in range(min(4,len(simval.rows)))] if simval else [])
  for domain,i in jobs[rank::world]:
   if domain=='h2r':
    row=valrobots[i];origin=round(row['estimated_source_fps'])
    if round_cfg:origin=min(origin,max(0,row['frames']-1-round(4*row['estimated_source_fps'])))
    s=data.load(row,origin,torch.device('cpu'))
   else:s=simval.load(i)
   pack,rel=prepare(s)
   with torch.autocast('cuda',dtype=torch.bfloat16):_,logs=model(pack,rel)
   rows.append(dict(logs,domain=domain,episode=s['episode']))
  allrows=[None]*world;dist.all_gather_object(allrows,rows);allrows=sum(allrows,[])
  result=dict(step=step,wm_step=wm_step,full=not short,scalars=average(allrows),rows=allrows,unix=time.time())
  if rank==0:
   with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
   print(json.dumps(dict(tb_event=True,step=step,scalars={'token_val/'+k:v for k,v in result['scalars'].items()})),flush=True)
   if writer:
    for k,v in result['scalars'].items():writer.add_scalar('validation/'+k,v,step)
    writer.flush()
  model.train();return result
 def save(reason):
  path=out/f'token_step{step:06d}.pt'
  if rank==0:
   named={n:{k:(v.detach().cpu() if torch.is_tensor(v) else v) for k,v in opt.state[p].items()} for n,p in model.dedicated.named_parameters() if p in opt.state}
   packet=dict(schema='dedicated_token_pretrain_v1',pretrain_step=step,wm_step=wm_step,
    dedicated={k:v.detach().cpu() for k,v in model.dedicated.state_dict().items()},optimizer=opt.state_dict(),
    named_optimizer=named,initial_validation=initial,config=dict(lr=lr,weight_decay=decay,objectives=list(NAMES)))
   if round_cfg:packet.update(training_config=round_cfg,source_checkpoint_sha256=source_sha,
    data_manifest_sha256=data.summary['holdout_exclusion']['remaining_manifest_sha256'],sampler_counter=step*round_cfg['effective_batch'],
    gpu_hours=previous_gpu_hours+world*(time.time()-run_started)/3600)
   temp=path.with_suffix('.tmp');torch.save(packet,temp);temp.replace(path)
   atomic_json(path.with_suffix('.json'),dict(complete=True,step=step,bytes=path.stat().st_size,sha256=digest(path),wm_step=wm_step))
   weights=out/f'token_step{step:06d}_weights_only.pt'
   weights_packet={k:v for k,v in packet.items() if k not in ('optimizer','named_optimizer','initial_validation')}
   weights_packet['schema']='dedicated_token_weights_v1';weights_packet['objectives']=list(NAMES)
   torch.save(weights_packet,weights)
   rec=dict(complete=True,pretrain_step=step,wm_step=wm_step,bytes=weights.stat().st_size,sha256=digest(weights),optimizer_included=False)
   atomic_json(weights.with_suffix('.json'),rec)
   print(json.dumps(dict(token_checkpoint_local_ready=True,path=str(weights),**rec)),flush=True)
  rng=out/f'rng_step{step:06d}_rank{rank}.pt';temp=rng.with_suffix('.tmp');torch.save(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),temp);temp.replace(rng)
  atomic_json(rng.with_suffix('.json'),dict(complete=True,step=step,rank=rank,sha256=digest(rng)))
  dist.barrier()
  if rank==0:atomic_json(latest,dict(complete=True,pretrain_step=step,wm_step=wm_step,weights=str(path),sha256=digest(path),reason=reason))
  dist.barrier()
  # Optimizer only exists in the newest full pretraining packet; preserve older weights separately.
  if rank==0:
   retire_token_optimizers(out,path)
   for old in out.glob('rng_step*.pt'):
    if f'step{step:06d}_' not in old.name:old.unlink();old.with_suffix('.json').unlink(missing_ok=True)
  dist.barrier()
 if initial is None:
  status('token_baseline_validation',pretrain_step=step)
  initial=validate(short=a.smoke)
  if not a.smoke:save('initial_state_before_any_update')
 while step<a.updates:
  began=time.time();logslist=[];opt.zero_grad(set_to_none=True)
  for micro in range(microbatches):
   s=sampler.draw(step,rank,micro) if round_cfg else (sim.draw(seed,step,rank,micro,0) if micro==1 else draw(demos,'paired',seed,step,rank,micro,0,.5))
   if round_cfg:
    with (out/f'sampled_episodes_rank{rank}.jsonl').open('a') as stream:
     stream.write(json.dumps(dict(update=step+1,**s['_info'],source_sha256=s.get('source_sha256'),teacher_feature_sha256=s.get('teacher_feature_sha256')))+'\n')
   pack,rel=prepare(s)
   with network.no_sync() if micro<microbatches-1 else contextlib.nullcontext():
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,logs=network(pack,rel)
    (loss/microbatches).backward()
   logslist.append(logs)
  grad=torch.nn.utils.clip_grad_norm_(model.parameters(),round_cfg['grad_clip'] if round_cfg else 1.)
  assert torch.isfinite(grad),'Nonfinite pretraining gradient before update'
  if a.smoke:
   norms={n:sum(float(p.grad.float().norm()) for p in module.parameters() if p.grad is not None) for n,module in dict(region=model.dedicated.model.region,appearance=model.dedicated.model.local_feature,gripper=model.dedicated.model.gripper,position=model.dedicated.model.relative_position,change=model.dedicated.model.relative_change,progress=model.dedicated.model.token_progress).items()}
   atomic_json(out/f'pretrain_gradient_rank{rank}.json',dict(complete=True,pretrain_step=step,optimizer_updates=0,gradients=norms,logs=average(logslist)))
   if writer:writer.close()
   dist.barrier();status('token_pretrain_smoke_passed',pretrain_step=step);dist.destroy_process_group();return
  for group in opt.param_groups:group['lr']=learning_rate(round_cfg,step+1) if round_cfg else lr*min(1.,(step+1)/50)
  opt.step();step+=1
  gathered=[None]*world;dist.all_gather_object(gathered,logslist);metrics=average(sum(gathered,[]));metrics.update(seconds=time.time()-began,grad_norm=float(grad),lr=opt.param_groups[0]['lr'])
  if round_cfg:
   usage=torch.tensor([torch.cuda.max_memory_allocated()/2**30,time.time()-began],device=device);dist.all_reduce(usage,op=dist.ReduceOp.MAX)
   metrics.update(peak_memory_max_gib=float(usage[0]),step_wall_max_seconds=float(usage[1]),gpu_hours=previous_gpu_hours+world*(time.time()-run_started)/3600)
  if rank==0:
   row=dict(step=step,pretrain_step=step,wm_step=wm_step,scalars=metrics,unix=time.time())
   with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   print(json.dumps(dict(tb_event=True,step=step,scalars={'token_pretrain/'+k:v for k,v in metrics.items()})),flush=True)
   if writer:
    for k,v in metrics.items():writer.add_scalar('train/'+k,v,step)
    writer.flush()
  status('token_pretraining',pretrain_step=step,wm_step=wm_step,seconds=time.time()-began)
  request=torch.tensor([int(stopping or (rank==0 and (out/'SAVE_AND_STOP').exists()))],device=device);dist.all_reduce(request,op=dist.ReduceOp.MAX)
  if request.item():
   save('coordinated_save_and_stop');status('token_saved_and_stopped',pretrain_step=step)
   if writer:writer.close()
   dist.destroy_process_group();return
  if step%(round_cfg['validation_every'] if round_cfg else 250)==0 and step<a.updates:
   full_due=bool(a.full_validation_interval) and (not round_cfg or step%a.full_validation_interval==0)
   validate(short=not full_due)
  if step%(round_cfg['save_every'] if round_cfg else 100)==0 or step==a.updates:save('scheduled_token_checkpoint')
 final=validate();counts=final['scalars'];valid=all(counts['count/'+k]>0 and np.isfinite(counts[k]) for k in NAMES)
 passed=valid and counts['loss']<initial['scalars']['loss']
 result=dict(complete=True,gate_passed=passed,wm_step=wm_step,pretrain_step=step,initial_validation=initial,final_validation=final,latest=json.loads(latest.read_text()),meaning='fixed held-out layouts and native H2R; lower supervised loss is not action success',unix=time.time())
 if round_cfg:result['gpu_hours']=previous_gpu_hours+world*(time.time()-run_started)/3600
 if rank==0:atomic_json(out/'PRETRAIN_COMPLETE.json',result);print(json.dumps(dict(stage='token_pretraining_complete',step=step,gate_passed=passed,initial_loss=initial['scalars']['loss'],final_loss=counts['loss'])),flush=True)
 if writer:writer.close()
 dist.barrier();status('token_pretrain_complete',pretrain_step=step,gate_passed=passed);dist.destroy_process_group()
if __name__=='__main__':main()
