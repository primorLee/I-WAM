"""Frozen-cache action training; complete update-boundary recovery and saves."""
import pathlib,json,hashlib,time,random,collections,argparse,fcntl,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/'scripts'))
from round20261105_holdouts import filter_holdouts
import numpy as np,torch
from torch.utils.tensorboard import SummaryWriter
from action_head import NativeActionHead
from training_data import sequence,statistics,losses
E=pathlib.Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,x):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def main():
 global E
 p=argparse.ArgumentParser();p.add_argument('--variant',choices=['H0','H1','H2','H3','H3P'],required=True)
 p.add_argument('--seed',type=int,required=True);p.add_argument('--updates',type=int,default=20000)
 p.add_argument('--data-root',type=pathlib.Path,default=E)
 p.add_argument('--output-root',type=pathlib.Path)
 p.add_argument('--base-step',type=int,default=None,help='Step of the frozen world model whose features are cached (default: read from the feature cache)');a=p.parse_args();E=a.data_root.resolve()
 assert (E/'ALL_FEATURES_COMPLETE.json').exists(),'All eligible training and validation episodes must be ready'
 if a.base_step is None:a.base_step=json.loads((E/'ALL_FEATURES_COMPLETE.json').read_text())['base_step']
 assert json.loads((E/'HEAD_CONTRACT_VERIFIED.json').read_text())['all_passed']
 D=(a.output_root.resolve() if a.output_root else E/'runs')/f'{a.variant}_seed{a.seed}';D.mkdir(parents=True,exist_ok=True)
 lock=(D/'train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (D/'TRAIN_COMPLETE.json').exists():return
 assert not (D/'SAVE_AND_STOP').exists(),'Preserve and resolve an old stop request before resuming'
 torch.set_num_threads(3);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
 rng=np.random.default_rng(a.seed);device=torch.device('cuda')
 files=sorted((E/'features').glob('*.pt'));train=[];val=[];manifest=[];candidates=[];cache=collections.OrderedDict()
 def load(path):
  if path in cache:cache.move_to_end(path);return cache[path]
  x=torch.load(path,map_location='cpu',weights_only=False);cache[path]=x
  if len(cache)>48:cache.popitem(last=False)
  return x
 groups=collections.defaultdict(lambda:collections.defaultdict(list))
 for path in files:
  receipt=json.loads(path.with_suffix('.json').read_text());assert sha(path)==receipt['sha256']
  x=load(path);assert x['observed_only'] and x['base_step']==a.base_step
  candidates.append(dict(file=path.name,sha256=receipt['sha256'],split=x['split'],task=x['task'],domain=x['domain']))
  if x['split'] not in ('train','validation'):raise ValueError('Test sample in training feature cache')
 expected=json.loads((E/'ALL_FEATURES_COMPLETE.json').read_text());assert len(files)==expected['h2r']+expected['simulation']
 manifest,holdout_audit=filter_holdouts(candidates,stage='D',source='H2R+simulation',audit_path=D/'HOLDOUT_EXCLUSION.json')
 for row in manifest:
  path=E/'features'/row['file']
  if row['split']=='train':train.append(path);groups[row['domain']][row['task']].append(path)
  else:val.append(path)
 assert set(groups)=={'h2r','simulation'}
 manifest_sha=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
 stats=statistics(load(path) for path in train);model=NativeActionHead(variant=a.variant).to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.001)
 step=0;best=float('inf');seen=collections.Counter();best_step=None
 latest=D/'latest.json'
 if latest.exists():
  rec=json.loads(latest.read_text());op=D/rec['optimizer'];mp=D/rec['model']
  assert sha(op)==rec['optimizer_sha256'] and sha(mp)==rec['model_sha256']
  r=torch.load(op,map_location=device,weights_only=False);m=torch.load(mp,map_location=device,weights_only=False)
  assert r['step']==m['step']==rec['step'] and r['manifest_sha256']==manifest_sha
  assert r['variant']==a.variant and r['seed']==a.seed
  model.load_state_dict(m['model']);opt.load_state_dict(r['optimizer']);step=r['step'];best=r['best'];best_step=r['best_step'];seen.update(r['seen'])
  random.setstate(r['python_rng']);rng.bit_generator.state=r['numpy_rng'];torch.set_rng_state(r['torch_rng'].cpu());torch.cuda.set_rng_state(r['cuda_rng'].cpu())
  atomic(D/'RESUMED.json',dict(step=step,complete_optimizer_and_rng=True,unix=time.time()))
 writer=SummaryWriter(str(D/'tensorboard'/f'Frozen-WM-{a.variant}-seed{a.seed}'))
 config=dict(variant=a.variant,seed=a.seed,updates=a.updates,global_batch=8,sequence_length=32,
  lr=1e-4,source_sampling='four H2R + four simulation per update',manifest_sha256=manifest_sha,
  head_parameters=sum(p.numel() for p in model.parameters()),base_step=a.base_step,wm_optimizer_parameters=0,
  train_episodes=len(train),validation_episodes=len(val),holdout_exclusion={k:v for k,v in holdout_audit.items() if k!='removed'},unix=time.time())
 atomic(D/'CONFIG.json',config);atomic(D/'DATA_MANIFEST.json',manifest)
 def batch_for(paths,starts):
  samples=[sequence(load(p),int(start),32,stats) for p,start in zip(paths,starts)]
  return {k:torch.stack([x[k] for x in samples]).to(device) for k in samples[0]}
 @torch.no_grad()
 def evaluate():
  model.eval();values=collections.defaultdict(list);counts=collections.Counter()
  for path in val:
   x=load(path);starts=list(range(0,len(x['labels']['state']),32));episode=[]
   for i in range(0,len(starts),8):
    chunk=starts[i:i+8];b=batch_for([path]*len(chunk),chunk);l,parts=losses(model(b),b)
    if parts['valid_pose_labels'] or parts['valid_native_commands']:episode.append((float(l),len(chunk)))
    counts[x['domain']]+=int(parts['valid_pose_labels'])
   assert episode
   values[(x['domain'],x['task'])].append(sum(v*w for v,w in episode)/sum(w for _,w in episode))
  task_scores={k:float(np.mean(v)) for k,v in values.items()}
  domains={d:float(np.mean([v for (dd,t),v in task_scores.items() if dd==d])) for d in ['h2r','simulation']}
  model.train();return dict(score=float(np.mean(list(domains.values()))),domains=domains,valid_pose_labels=dict(counts),episodes=len(val))
 def save(reason):
  old=json.loads(latest.read_text()) if latest.exists() else None
  payload=dict(step=step,base_step=a.base_step,variant=a.variant,seed=a.seed,model=model.state_dict(),
   stats=stats,manifest_sha256=manifest_sha,config=config)
  mp=D/f'model_step{step:06d}.pt';op=D/f'optimizer_step{step:06d}.pt'
  torch.save(payload,mp.with_suffix('.tmp'));mp.with_suffix('.tmp').replace(mp)
  torch.save(dict(step=step,variant=a.variant,seed=a.seed,optimizer=opt.state_dict(),best=best,best_step=best_step,
   manifest_sha256=manifest_sha,seen=dict(seen),python_rng=random.getstate(),numpy_rng=rng.bit_generator.state,
   torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),op.with_suffix('.tmp'));op.with_suffix('.tmp').replace(op)
  rec=dict(step=step,model=mp.name,model_sha256=sha(mp),optimizer=op.name,optimizer_sha256=sha(op),
   reason=reason,unix=time.time());atomic(latest,rec)
  # Remove only this run's previous optimizer after both new files are complete.
  if old and old['optimizer']!=op.name:
   previous=(D/old['optimizer']).resolve();assert previous.parent==D.resolve() and previous.name.startswith('optimizer_step')
   assert sha(previous)==old['optimizer_sha256'];previous.unlink()
 started=time.time()
 for step in range(step+1,a.updates+1):
  paths=[];starts=[]
  for domain in ['h2r','simulation']:
   tasks=sorted(groups[domain])
   for _ in range(4):
    task=tasks[int(rng.integers(len(tasks)))];choices=groups[domain][task];path=choices[int(rng.integers(len(choices)))]
    n=len(load(path)['labels']['state']);paths.append(path);starts.append(int(rng.integers(max(1,n-1))));seen[path.name]+=1
  batch=batch_for(paths,starts);opt.zero_grad(set_to_none=True);pred=model(batch);loss,parts=losses(pred,batch)
  if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; latest complete checkpoint is retained')
  loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.);assert torch.isfinite(grad);opt.step()
  if step%25==0:
   rec=dict(step=step,loss=float(loss.detach()),gradient=float(grad),unique_train_episodes_seen=len(seen),
    valid_pose_labels=parts['valid_pose_labels'],valid_native_commands=parts['valid_native_commands'],elapsed=time.time()-started,unix=time.time())
   atomic(D/'STATUS.json',rec)
   with (D/'metrics.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
   for key in ['pose','opening','native','command_gripper']:writer.add_scalar('action/train_'+key,float(parts[key].detach()),step)
   writer.add_scalar('action/train_loss',float(loss.detach()),step);writer.flush()
  if step%500==0:
   val_result=evaluate();atomic(D/'VALIDATION.json',dict(step=step,**val_result))
   writer.add_scalar('action/validation_loss',val_result['score'],step)
   for domain,v in val_result['domains'].items():writer.add_scalar('action/validation_'+domain,v,step)
   if val_result['score']<best:
    best=val_result['score'];best_step=step
    torch.save(dict(step=step,base_step=a.base_step,model=model.state_dict(),stats=stats,config=config,validation=val_result),D/'model_best.tmp')
    (D/'model_best.tmp').replace(D/'model_best.pt')
  if step%1000==0:save('periodic')
  if (D/'SAVE_AND_STOP').exists():save('user_control');writer.close();atomic(D/'STOPPED.json',dict(step=step,unix=time.time()));return
 save('budget_complete');writer.close()
 atomic(D/'TRAIN_COMPLETE.json',dict(step=step,selected_step=best_step,selected_model_sha256=sha(D/'model_best.pt'),
  unique_train_episodes_seen=len(seen),total_train_episodes=len(train),closed_loop_success_not_yet_evaluated=True,unix=time.time()))
if __name__=='__main__':main()
