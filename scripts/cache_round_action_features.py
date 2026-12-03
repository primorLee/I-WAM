"""Frozen per-variant observed features in the native action-head cache format."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/frozen_wm_action'))
from native_targets import h2r, simulation
from qc_token_lora_modules import relation_sequence,token_only_control
from wan5b_relation_rgb import MissingRelation
from icl_dedicated_joint import pool_video_memory
from icl_joint_c10_model import JointC10,controlled_forward
from icl_joint_observations import JointObservations
from wan5b_native_weights import load_base,make_native_vae
from qc_stage_a_bootstrap import freeze_vae
from wan5b_long_demo_microbatch import Wan5BMicrobatchRelationRGBControl
from qc_cached512_data import read_video
from round20261105_holdouts import filter_holdouts


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def causal_indices(ends,frame,history=7):
    last=int(np.searchsorted(ends,frame,side='right')-1)
    if last<0:raise ValueError('No already-observed latent')
    indices=np.maximum(0,np.arange(last-history+1,last+1))
    if np.any(ends[indices]>frame):raise ValueError('Feature cache would use future RGB')
    return indices


def native_h2r(source,folder):
    folder.mkdir(parents=True,exist_ok=True);path=folder/(source['source_sha256']+'.npz')
    if not path.exists():
        with h5py.File(source['path']) as f:
            pose=f['end_position'][:];grip=f['gripper_state'][:]
        valid=np.isfinite(pose).all(-1)&np.isfinite(grip)&np.isin(grip,[0,1])
        temporary=path.with_suffix('.partial')
        with temporary.open('wb') as output:
            np.savez_compressed(output,end_position=pose,gripper_state=grip,robot_state_valid=valid)
        temporary.replace(path)
        write(path.with_suffix('.json'),dict(original_source_sha256=source['source_sha256'],
            original_source=source['path'],measured_fields=['end_position','gripper_state'],sha256=sha(path)))
    return h2r(path)


class Extractor:
    def __init__(self,root,checkpoint):
        self.root,self.checkpoint=Path(root),Path(checkpoint)
        receipt=json.loads(self.checkpoint.with_suffix('.json').read_text())
        if not receipt['complete'] or sha(checkpoint)!=receipt['sha256']:raise ValueError('Incomplete world-model source')
        cp=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
        if 'joint' not in cp or cp['new_updates']!=10000 or cp.get('stage_origin_step')!=9274 or cp.get('args',{}).get('budget_profile')!='reduced_20261106':raise ValueError('Features require the completed reduced Stage C variant')
        self.step,self.source_sha=cp['step'],receipt['sha256'];self.cfg=cp['config'];self.device=torch.device('cuda')
        control_cfg=json.loads(Path(self.cfg['control_config']).read_text())
        control=Wan5BMicrobatchRelationRGBControl(load_base(self.cfg),**control_cfg['control'])
        missing,extra=control.load_state_dict(cp['control'],strict=False)
        if extra or any(not n.startswith('base.') for n in missing):raise ValueError('World-model control state mismatch')
        self.model=JointC10(control,self.cfg['lora_rank'],self.cfg['lora_alpha']).to(self.device)
        values=dict(self.model.base.named_parameters())
        with torch.no_grad():
            for name,value in cp['lora'].items():values[name].copy_(value)
        self.model.load_auxiliary_state(cp['joint']);self.model.eval().requires_grad_(False)
        self.vae=make_native_vae(self.cfg)
        freeze_vae(self.vae)
        self.humans={r['episode_id']:r for r in json.loads(Path(self.cfg['dataset']).read_text())['records']}
        records={s:[r for r in self.humans.values() if r['split']==s] for s in ('train','validation')}
        self.observations=JointObservations(root,self.cfg,SimpleNamespace(data=SimpleNamespace(records=records)),self.vae,self.device)
        self.parameter_versions={n:p._version for n,p in self.model.named_parameters()}
        del cp

    @torch.inference_mode()
    def human(self,row,z):
        import render_qc_cached512_full_rollouts as legacy
        packet=legacy.load_human_packet(row,self.cfg)[0]
        pair,meta,window,_=legacy.tokens_for_window(packet,row,self.cfg,0.,self.device)
        relation=relation_sequence(pair,meta,window) if len(pair) else MissingRelation(pair,tuple(window))
        indices=np.rint(np.linspace(0,z.shape[2]-1,min(17,z.shape[2]))).astype(int)
        z=z[:,:,indices].to(self.device).float()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            human,_=self.model.dedicated(z,None if not len(pair) else relation.conditioning_tokens(),view=0)
        raw=F.adaptive_avg_pool3d(z,(z.shape[2],2,2)).permute(0,2,3,4,1).flatten(1,3)
        return human,relation,raw[0].cpu().half()

    @torch.inference_mode()
    def observed(self,views,human,relation,row,actors):
        views=[z.to(self.device).float() for z in views];anchor=torch.cat(views,-1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            robot=[self.model.dedicated(z,view=i+1,actors=actors)[0] for i,z in enumerate(views)]
            tokens=torch.cat([r['tokens'] for r in robot],2)
            progress,_=self.model.dedicated.progress(human,dict(robot[0],tokens=tokens))
            # Two explicit unknown slots accommodate the current local-reference
            # condition. No robot RGB or state after the observation is read.
            shape=(1,48,9,*anchor.shape[-2:]);z=anchor.new_zeros(shape);z[:,:,:7]=anchor
            condition=token_only_control(anchor,shape)
            if self.cfg.get('local_rgb_enabled'):
                from round_local_rgb import h2r_sources,encode_local_rgb_condition
                labels=self.observations.label(row['episode_id'])
                source=h2r_sources(row,Path(self.cfg['h2r_annotation_overlay']),labels,0)['human']
                local_cfg=dict(self.cfg,height=views[0].shape[-2]*16,width=views[0].shape[-1]*16)
                local,_=encode_local_rgb_condition(dict(local_rgb_sources={'human':source}),self.vae,local_cfg,self.device,
                    (1,48,9,*views[0].shape[-2:]),0,anchor=views[0],estimated_progress=progress,stage='inference')
                condition[:,48:96]=local[:,48:96].repeat(1,1,1,1,len(views))
                condition[:,-1:]=local[:,-1:].repeat(1,1,1,1,len(views))
            clock=torch.linspace(0,1,human['tokens'].shape[1],device=self.device)
            emphasis=.25+.75*torch.exp(-.5*((clock-progress[0])/.2).square())
            memory=(human['tokens']*emphasis[None,:,None,None]).flatten(1,2)
            from wan5b_vace_control import token_timesteps
            times=token_timesteps(z,z.new_full((1,),1000.),self.model.base.config.patch_size,known_frames=7)
            _,hidden,grid=controlled_forward(self.model.control,z,times,self.text,condition,[relation],memory,self.model.bridges)
            b,t,h,w,d=grid
            history=hidden.reshape(b,t,h,w,d)[:,:7].reshape(b,7*h*w,d)
            wm=pool_video_memory(history,(b,7,h,w,d),len(views))[0].float().mean(0)
        raw=torch.stack([F.adaptive_avg_pool2d(v[0,:,-1],(2,2)).permute(1,2,0).reshape(4,48) for v in views])
        return dict(wm=wm.cpu().half(),tokens=tokens[0].float().mean(0).cpu().half(),
                    raw=raw.cpu().half(),progress=float(progress))

    def frozen(self):
        if any(p.requires_grad or p.grad is not None or p._version!=self.parameter_versions[n] for n,p in self.model.named_parameters()):
            raise ValueError('Feature extractor modified the world model')


def run(args):
    root,out=Path(args.root).resolve(),Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);extractor=Extractor(root,args.checkpoint)
    extractor.text=torch.load(root/'cache/qc_token_text.pt',map_location='cuda',weights_only=True)
    sources=json.loads(Path(extractor.cfg['dataset']).read_text())['records']
    hrows,_=filter_holdouts([r for r in sources if r['split'] in ('train','validation')],stage='D',source='H2R')
    sims=[]
    for name in ['stage_C_sim_manifest.json','stage_C_sim_validation_manifest.json']:
        sims+=json.loads((root/'data/round20261105'/name).read_text())['samples']
    jobs=[('h2r',row) for row in hrows]+[('simulation',row) for row in sims]
    from round_training_readiness import InputProofs
    proofs=InputProofs(extractor.cfg)
    features=out/'features';features.mkdir(exist_ok=True);done=[]
    for domain,row in jobs[args.rank::args.world]:
        key='h2r_'+row['episode_id'] if domain=='h2r' else 'sim_'+row['trajectory_sha256']
        dest=features/(key+'.pt')
        if dest.with_suffix('.json').exists():
            rec=json.loads(dest.with_suffix('.json').read_text())
            if rec.get('base_sha256')!=extractor.source_sha or sha(dest)!=rec['sha256']:raise ValueError('Feature source changed')
            done.append(key);continue
        rows=[]
        if domain=='h2r':
            path=root/'cache/progress_vae_h2r_v1'/row['split']/(Path(row['cache_name']).stem+'.h5')
            proofs.ingest(root/'receipts/streaming_preprocess'/row['episode_id']/'VAE_COMPLETE.json')
            proofs.verify(path,json.loads(path.with_suffix('.json').read_text())['sha256'])
            proofs.verify(row['path'],row['source_sha256'])
            with h5py.File(path) as f:
                if f.attrs['source_sha256']!=row['source_sha256']:raise ValueError('Causal VAE source mismatch')
                ends=f['latent_end_source_frames'][:];hz=f['human/latent'][:];rz=f['robot/latent'][:]
            human,relation,hraw=extractor.human(row,torch.from_numpy(hz).permute(1,0,2,3)[None])
            labels=native_h2r(row,out/'native')
            for frame in sorted(set(range(0,len(labels['state']),16))|{len(labels['state'])-1}):
                ii=causal_indices(ends,frame);view=torch.from_numpy(rz[ii]).permute(1,0,2,3)[None]
                result=extractor.observed([view],human,relation,row,1)
                rows.append(dict(result,control_index=frame,latent_end=int(ends[ii[-1]])))
            source_sha=row['source_sha256']
        else:
            hr=row['human_row'];hz,_=extractor.observations.human(hr['episode_id']);human,relation,hraw=extractor.human(hr,hz)
            folder=root/row['folder'];labels=simulation(folder/'trajectory.npz');mapping=labels['video_control_index']
            for frame in range(0,len(mapping)-1,3):
                indices=np.maximum(0,np.rint(np.linspace(frame-row['video_fps'],frame,25)).astype(int)).tolist();views=[]
                if max(indices)>frame:raise ValueError('Simulation feature uses future frames')
                for name in ('main','left_wrist','right_wrist'):
                    rgb=read_video(folder/(name+'.mp4'),indices,416,256)
                    pixels=torch.from_numpy(rgb).permute(3,0,1,2).to('cuda').float()/127.5-1
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):views.append(torch.stack(extractor.vae.encode([pixels])).detach())
                result=extractor.observed(views,human,relation,hr,2)
                rows.append(dict(result,control_index=int(mapping[frame]),video_frame=frame))
            source_sha=row['trajectory_sha256']
        extractor.frozen()
        packet=dict(schema='native_action_frozen_features_v1',episode=key,task=row['task'],split=row['split'],domain=domain,
            source_sha256=source_sha,base_step=extractor.step,base_sha256=extractor.source_sha,
            human_tokens=human['tokens'][0].cpu().half(),human_raw=hraw,rows=rows,labels=labels,
            observed_only=True,future_rgb_used=False,continuous_history=domain=='h2r',
            feature_contract='seven_observed_latents_two_explicit_unknown_slots_pool_observed_only_v1')
        temporary=dest.with_suffix('.partial');torch.save(packet,temporary);temporary.replace(dest)
        write(dest.with_suffix('.json'),dict(episode=key,sha256=sha(dest),bytes=dest.stat().st_size,base_sha256=extractor.source_sha,
            base_step=extractor.step,split=row['split'],anchors=len(rows),observed_only=True))
        done.append(key);write(out/f'status_rank{args.rank}.json',dict(phase='extracting_features',pid=os.getpid(),completed=len(done),
            required=len(jobs[args.rank::args.world]),current=key,updated_unix=time.time()))
    write(out/f'FEATURE_SHARD_{args.rank}.json',dict(complete=True,rank=args.rank,world=args.world,episodes=done,
        base_sha256=extractor.source_sha,h2r_expected=len(hrows),simulation_expected=len(sims)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    run(p.parse_args())
