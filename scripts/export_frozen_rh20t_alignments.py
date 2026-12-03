"""Inference-only RH20T correspondences with immutable teacher and source hashes.

Consumes existing frozen-Q features. Never trains Q or the temporal adapter, and
never treats the resulting correspondences or confidence scores as human truth.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from rh20t_cfg5_safe_npy import color_timestamps
from relation_progress_alignment_pilot import RelationTemporalAdapter, alignment, sha


def save(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)); tmp.replace(path)


@torch.inference_mode()
def embeddings(model, side):
    frames=side['features']; k=max(map(len,frames))
    x=torch.zeros(1,len(frames),k,512); valid=torch.zeros(1,len(frames),k,dtype=torch.bool)
    for i,features in enumerate(frames):
        assert features.ndim==2 and features.shape[1]==512 and torch.isfinite(features).all()
        x[0,i,:len(features)]=features.float(); valid[0,i,:len(features)]=True
    return model(x,valid)[0].numpy()


def timestamps(row, side, frames):
    record=row[side]['timestamps']; assert sha(record['path'])==record['sha256']
    raw=color_timestamps(record['path'])
    assert len(raw)==row[side]['timing']['timestamp_count'] and (np.diff(raw)>=0).all()
    return ((raw-raw[0])/row[side]['timing']['unit_scale'])[np.asarray(frames,dtype=int)]


def export_one(model,row,root,out,teacher):
    folder=root/'features'/row['pair_id']; receipt=json.loads((folder/'receipt.json').read_text())
    source=folder/'features.pt'; feature_hash=sha(source)
    assert feature_hash==receipt['sha256']
    packet=torch.load(source,map_location='cpu',weights_only=False)
    assert packet['schema']=='rh20t_relation512_independent_clocks_v1'
    assert packet['pair_id']==row['pair_id'] and packet['split']==row['split']==receipt['split']
    assert receipt['source_hashes']=={s:row[s]['video']['sha256'] for s in ('human','robot')}
    if any(not packet[s]['features'] for s in ('human','robot')) or row['robot']['timing']['source_span_seconds']<4:
        # Missing features do not become a fabricated DTW alignment or a
        # reason to remove a video. Real robot timestamps still define origins.
        rs=np.arange(row['robot']['timing']['timestamp_count'],dtype=int)
        rt=timestamps(row,'robot',rs)
        hs=packet['human']['source_frames']
        value=dict(schema='rh20t_frozen_teacher_alignment_v1',pair_id=row['pair_id'],
            split=row['split'],task_id=row['task_id'],dedup_group=row['dedup_group'],
            teacher=teacher,feature_sha256=feature_hash,feature_path=str(source),
            feature_encoder_sha256=packet['relation_sha256'],source_video_sha256=receipt['source_hashes'],
            pseudo_labels=True,human_verified=False,optimization_performed=False,
            algorithm='explicit_missing_relation_no_alignment',alignment_missing=True,
            robot_source_frames=rs.tolist(),robot_seconds=rt.tolist(),
            matched_human_source_frames=[0.]*len(rs),matched_human_seconds=[0.]*len(rs),
            human_sampled_source_frames=np.asarray(hs).tolist(),human_sampled_seconds=timestamps(row,'human',hs).tolist(),
            path=[],path_cost=None,matched_cosine=[0.]*len(rs),cycle_return_sampled_frames=[None]*len(rs),
            distant_candidate_margin=[None]*len(rs),trusted_for_training=[False]*len(rs),
            placeholder_indices_are_not_alignment=True,created_unix=time.time())
        destination=out/'pairs'/f"{row['pair_id']}.json";save(destination,value)
        return dict(pair_id=row['pair_id'],split=row['split'],path=str(destination),sha256=sha(destination),
                    sampled_robot_frames=len(rs),trusted_frames=0,path_cost=None)
    h,r=(embeddings(model,packet[s]) for s in ('human','robot'))
    mapped,sim,path,cost=alignment(r,h)
    reverse,_,_,_=alignment(h,r)
    matched=np.rint(mapped).astype(int); matched=np.clip(matched,0,len(h)-1)
    cycle=np.abs(np.interp(mapped,np.arange(len(h)),reverse)-np.arange(len(r)))
    assigned=sim[np.arange(len(r)),matched]
    far=np.abs(np.arange(len(h))[None,:]-mapped[:,None])>3
    competitor=np.where(far,sim,-np.inf).max(1)
    margin=assigned-competitor
    # These are transparent heuristic gates, not calibrated correctness scores.
    accepted=(cycle<=2)&(assigned>=.5)&(margin>=.01)&np.isfinite(margin)
    hs=packet['human']['source_frames']; rs=packet['robot']['source_frames']
    ht=timestamps(row,'human',hs); rt=timestamps(row,'robot',rs)
    value=dict(schema='rh20t_frozen_teacher_alignment_v1',pair_id=row['pair_id'],
        split=row['split'],task_id=row['task_id'],dedup_group=row['dedup_group'],
        teacher=teacher,feature_sha256=feature_hash,feature_path=str(source),
        feature_encoder_sha256=packet['relation_sha256'],source_video_sha256=receipt['source_hashes'],
        pseudo_labels=True,human_verified=False,optimization_performed=False,
        algorithm='normalized temporal embeddings + endpoint-constrained monotonic DTW',
        robot_source_frames=np.asarray(rs).tolist(),robot_seconds=rt.tolist(),
        matched_human_source_frames=np.interp(mapped,np.arange(len(h)),hs).tolist(),
        matched_human_seconds=np.interp(mapped,np.arange(len(h)),ht).tolist(),
        human_sampled_source_frames=np.asarray(hs).tolist(),human_sampled_seconds=ht.tolist(),
        path=[[int(a),int(b)] for a,b in path],path_cost=cost,
        matched_cosine=assigned.tolist(),cycle_return_sampled_frames=cycle.tolist(),
        distant_candidate_margin=[float(v) if np.isfinite(v) else None for v in margin],
        trusted_for_training=accepted.tolist(),
        confidence_policy=dict(max_cycle_sampled_frames=2,min_cosine=.5,min_distant_margin=.01,
                               excluded_human_neighbor_radius=3,calibrated=False),
        created_unix=time.time())
    destination=out/'pairs'/f"{row['pair_id']}.json"; save(destination,value)
    return dict(pair_id=row['pair_id'],split=row['split'],path=str(destination),sha256=sha(destination),
                sampled_robot_frames=len(r),trusted_frames=int(accepted.sum()),path_cost=cost)


def main():
    p=argparse.ArgumentParser();p.add_argument('--teacher',required=True);p.add_argument('--watch',action='store_true')
    args=p.parse_args();teacher=json.loads(Path(args.teacher).read_text());out=Path(args.teacher).parent
    root=Path(teacher['source_run']);assert teacher['frozen'] and not teacher['optimizer_updates_allowed']
    assert sha(teacher['checkpoint'])==teacher['sha256']
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    cp=torch.load(teacher['checkpoint'],map_location='cpu',weights_only=False)
    assert cp['step']==teacher['step']
    model=RelationTemporalAdapter(cp['config']['hidden_dim']).eval().requires_grad_(False)
    model.load_state_dict(cp['model'],strict=True);del cp
    assert not any(p.requires_grad for p in model.parameters())
    rows=json.loads((root/'manifest.json').read_text())['records']
    teacher=dict(teacher,manifest_sha256=sha(root/'manifest.json'))
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    import fcntl
    lock=(out/'export.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    completed={};errors={};last_save=0
    for row in rows:
        dest=out/'pairs'/f"{row['pair_id']}.json"
        if dest.exists():
            v=json.loads(dest.read_text());assert v['teacher']['sha256']==teacher['sha256']
            completed[row['pair_id']]=dict(pair_id=row['pair_id'],split=row['split'],path=str(dest),
                sha256=sha(dest),sampled_robot_frames=len(v['robot_source_frames']),
                trusted_frames=sum(v['trusted_for_training']),path_cost=v['path_cost'])
    def status(phase,pending):
        save(out/'status.json',dict(phase=phase,pid=os.getpid(),teacher_step=teacher['step'],
            optimizer_updates=0,device='cpu',completed=len(completed),
            by_split=dict(Counter(v['split'] for v in completed.values())),
            trusted_frames=sum(v['trusted_frames'] for v in completed.values()),
            pending_features=pending,errors=errors,updated_unix=time.time()))
        save(out/'index.json',dict(teacher=teacher,records=list(completed.values()),
            train_validation_split_preserved=True,labels_are_pseudo=True))
    while not stopping:
        pending=0
        for row in rows:
            key=row['pair_id']
            if key in completed or key in errors:continue
            folder=root/'features'/key
            if not (folder/'receipt.json').exists():
                if not (folder/'failure.json').exists():pending+=1
                continue
            try:completed[key]=export_one(model,row,root,out,teacher)
            except Exception as error:
                errors[key]=dict(type=type(error).__name__,message=str(error))
                save(out/'errors.json',errors)
            if time.monotonic()-last_save>15:
                status('exporting',pending);last_save=time.monotonic()
            if stopping:break
        status('stopped' if stopping else 'waiting_for_features' if pending and args.watch else 'pass_complete',pending)
        if stopping or not args.watch or not pending:break
        for _ in range(30):
            if stopping:break
            time.sleep(1)
    assert sha(teacher['checkpoint'])==teacher['sha256']


if __name__=='__main__':main()
