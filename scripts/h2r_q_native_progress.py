"""Progress supervision from H&R's native synchronized frame pairs, no VLM."""
import hashlib
import json
from pathlib import Path
import numpy as np

VERSION='h2r_native_paired_timestamp_progress_v6'
SOURCE='https://arxiv.org/html/2502.16587v1#S3'


def paired_progress(timestamps,indices,frame_count):
    t=np.asarray(timestamps,dtype=np.float64).reshape(-1)
    if len(t)!=frame_count or frame_count<2 or not np.isfinite(t).all():
        raise ValueError('Original shared timestamps must cover all paired RGB frames')
    if (np.diff(t)<0).any() or t[-1]<=t[0]:
        raise ValueError('Original shared timestamps invalid; retain episode for timing repair')
    maps={}
    for side in ('human','robot'):
        ix=indices[side]
        if not ix or ix!=sorted(set(ix)) or min(ix)<0 or max(ix)>=frame_count:
            raise ValueError('Invalid original frame mapping')
        maps[side]={int(raw):i for i,raw in enumerate(ix)}
    pairs=[]
    for raw,ri in maps['robot'].items():
        if raw not in maps['human']:continue
        pairs.append(dict(robot_sample=ri,human_sample=maps['human'][raw],
            source_frame=raw,progress=float((t[raw]-t[0])/(t[-1]-t[0])),
            evidence='Native H&R synchronized human/robot source frame; normalized original shared timestamp'))
    if not pairs:raise ValueError('No native paired sample intersection; repair source indices')
    return dict(matches=pairs),dict(frame_count=frame_count,known_pairs=len(pairs),
        timestamp_sha256=hashlib.sha256(t.astype('<f8').tobytes()).hexdigest(),
        repeated_timestamp_count=int((np.diff(t)==0).sum()),
        progress_definition='(source_timestamp - episode_first_timestamp) / (episode_last_timestamp - episode_first_timestamp)',
        time_is_supervision_only=True,pairing='same original frame in native H&R episode',dataset_documentation=SOURCE)


def load_native_progress(ep,indices):
    p=Path(ep['path']);n=int(ep['frames'])
    if p.suffix.lower() in ('.hdf5','.h5'):
        import h5py
        with h5py.File(p,'r') as f:
            if any(len(f['cam_data/'+side+'_camera'])!=n for side in ('human','robot')):
                raise ValueError('Native paired RGB frame counts disagree')
            t=f['timestamp'][:]
        provenance=dict(path=str(p),field='/timestamp',storage='original H2R HDF5')
    else:
        p2=p.parent/'selected_fields.npz'
        if p2.is_file():
            with np.load(p2,allow_pickle=False) as z:
                if not np.array_equal(z['frame_index'],np.arange(n)):
                    raise ValueError('Selected metadata lost original frame order')
                t=z['timestamp'].copy()
            provenance=dict(path=str(p2),field='timestamp',storage='preserved original H2R selected fields')
        elif (p.parent/'source_timestamps.npy').is_file():
            p2=p.parent/'source_timestamps.npy'
            t=np.load(p2,allow_pickle=False)
            provenance=dict(path=str(p2),field='source_timestamps',storage='preserved shared source timeline')
        else:
            receipt=json.loads(p.read_text())
            if receipt.get('source')!=ep['source'] or any(receipt.get('cameras',{}).get(side,{}).get('frames')!=n for side in ('human','robot')):
                raise ValueError('Need verified full native paired RGB receipt')
            if 'every source frame' not in receipt.get('storage',''):
                raise ValueError('Native frame order not recorded')
            t=np.arange(n,dtype=np.float64)
            provenance=dict(path=str(p),field='native_paired_source_frame_index',storage='full native frame-order RGB; absolute timestamps not retained',time_unit='source_frame_not_seconds')
    from h2r_native_timing import verified_progress_clock
    # HDF5 camera lengths were checked above; RGB metadata also needs the receipt.
    if p.suffix.lower() not in ('.hdf5','.h5'):
        receipt=json.loads(p.read_text())
        if receipt.get('source')!=ep['source'] or 'every source frame' not in receipt.get('storage',''):
            raise ValueError('Missing native paired RGB provenance')
        paired_counts=[receipt.get('cameras',{}).get(s,{}).get('frames') for s in ('human','robot')]
    else:paired_counts=[n,n]
    t,fallback=verified_progress_clock(t,n,paired_counts)
    if fallback:
        provenance=dict(provenance,invalid_timestamp_fallback=fallback,time_unit='source_frame_not_seconds')
    pairs,report=paired_progress(t,indices,n)
    if fallback:
        for match in pairs['matches']:match['evidence']='Verified native paired source frame; damaged timestamp fallback, not measured seconds'
    if provenance.get('time_unit')=='source_frame_not_seconds':
        report['progress_definition']='source_frame_index / (original_frame_count - 1)'
    report['source']=provenance
    return pairs,report


def validate_native_progress(row,ep):
    expected,provenance=load_native_progress(ep,row['indices'])
    if row.get('progress',{}).get('candidate')!=expected or row.get('progress_source')!=provenance:
        raise ValueError('Native paired progress labels/source changed')
    return expected


def validate_candidate(candidate,indices):
    issues=[];seen=set()
    if not isinstance(candidate,dict) or not isinstance(candidate.get('matches'),list):return ['missing_native_pairs']
    for x in candidate['matches']:
        h,r=x.get('human_sample'),x.get('robot_sample');p=x.get('progress')
        if type(h)!=int or type(r)!=int or not 0<=h<len(indices['human']) or not 0<=r<len(indices['robot']):
            issues.append('invalid_sample');continue
        if indices['human'][h]!=indices['robot'][r] or x.get('source_frame')!=indices['robot'][r]:issues.append('not_native_paired_frame')
        if r in seen:issues.append('duplicate_robot_sample')
        seen.add(r)
        if not isinstance(p,(int,float)) or not np.isfinite(p) or not 0<=p<=1:issues.append('invalid_progress')
    return sorted(set(issues))
