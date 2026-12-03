"""Read frozen RH20T human tokens and timestamp-correct observed RGB for previews.

The offline paired correspondence schedules demonstration windows. It is an
oracle timing replay diagnostic, not an online progress estimate or closed loop.
Robot pixels/tokens after the initial observed second never enter model calls.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from copied_c_checkpoint_codec import digest_file
from qc_cached512_data import unique_frame_positions,validate_human_frame_mapping,read_video


def clock(row,side):
    meta=row[side]['timestamps'];assert digest_file(meta['path'])==meta['sha256']
    raw=np.asarray(np.load(meta['path']),dtype=np.float64).reshape(-1)
    value=(raw-raw[0])/row[side]['timing']['unit_scale']
    assert len(value)>1 and np.isfinite(value).all() and np.all(np.diff(value)>=0)
    return value


def nearest(values,targets):
    i=np.searchsorted(values,targets);right=np.minimum(i,len(values)-1);left=np.maximum(i-1,0)
    return np.where(abs(values[right]-targets)<abs(values[left]-targets),right,left)


def load_packet(row,cfg):
    folder=Path(row['feature_folder']);receipt=json.loads((folder/'receipt.json').read_text())
    assert digest_file(folder/'features.pt')==receipt['sha256']
    assert receipt['source_hashes']=={s:row[s]['video']['sha256'] for s in ('human','robot')}
    assert digest_file(row['labels'])==row['labels_sha256']
    packet=torch.load(folder/'features.pt',map_location='cpu',weights_only=False)
    assert packet['pair_id']==row['pair_id'] and packet['split']==row['split']==receipt['split']
    packet.pop('robot',None)
    packet['_human_clock']=clock(row,'human')
    packet['_human_regions']={int(r['source_frame']):r for r in json.loads((folder/'human_regions.json').read_text())['records']}
    packet['_label']=json.loads(Path(row['labels']).read_text())
    assert packet['_label']['feature_sha256']==receipt['sha256']
    return packet,receipt['sha256']


def aligned_human_time(label,robot_time):
    return float(np.interp(robot_time,label['robot_seconds'],label['matched_human_seconds']))


def tokens_for_window(packet,row,cfg,seconds,device):
    times=packet['_human_clock'];label=packet['_label']
    htime=min(max(0.,aligned_human_time(label,seconds)),max(0.,times[-1]-6))
    human=packet['human'];source=np.asarray(human['source_frames'],dtype=np.int64)
    chosen=source[(times[source]>=htime)&(times[source]<=htime+6)]
    assert len(chosen),'No cached human token in the scheduled observed window'
    chosen=chosen[np.unique(np.rint(np.linspace(0,len(chosen)-1,min(cfg['human_token_frames'],len(chosen)))).astype(int))]
    frames=sorted(unique_frame_positions(chosen.tolist(),lambda f:24+round((times[f]-htime)*24),169))
    window=[0]*24+nearest(times,htime+np.arange(145)/24).tolist()
    values=[];metadata=[]
    for frame in frames:
        index=int(np.where(source==frame)[0][0]);features=human['features'][index]
        count=len(packet['_human_regions'][frame]['detections']);ids=list(range(1,count+1))
        pairs=[(a,b) for a in ids for b in ids if a!=b]
        assert len(features)==len(pairs),'Preserve the cached ordered object-pair identities'
        position=24+round((times[frame]-htime)*24);assert 0<=position<169;window[position]=frame
        for (a,b),value in zip(pairs,features):
            values.append(value.float());metadata.append((frame,a,b,position))
    validate_human_frame_mapping(metadata,window)
    value=torch.stack(values).to(device);assert value.ndim==2 and value.shape[1]==512 and torch.isfinite(value).all()
    audit=dict(source_frames=frames,real_demo_seconds=[htime,min(float(times[-1]),htime+6)],
        partial_terminal_demo=bool(htime+6>times[-1]),tokens=len(values),
        feature_tensor_sha256=hashlib.sha256(np.ascontiguousarray(value.cpu().numpy()).tobytes()).hexdigest(),
        timing_source='frozen paired offline correspondence; oracle demonstration scheduling',
        alignment_label_sha256=row['labels_sha256'])
    return value,metadata,window,audit


def initial_history(row,cfg):
    times=clock(row,'robot');indices=nearest(times,np.arange(25)/24)
    return read_video(row['robot']['video']['path'],indices,cfg['width'],cfg['height'])


def references(row,cfg,frames):
    robot_times=clock(row,'robot');human_times=clock(row,'human')
    label=json.loads(Path(row['labels']).read_text());elapsed=np.arange(frames)/24
    aligned=np.interp(elapsed,label['robot_seconds'],label['matched_human_seconds'])
    human=read_video(row['human']['video']['path'],nearest(human_times,aligned),cfg['width'],cfg['height'])
    robot=read_video(row['robot']['video']['path'],nearest(robot_times,elapsed),cfg['width'],cfg['height'])
    actual_count=round(human_times[-1]*24)
    full_demo=read_video(row['human']['video']['path'],nearest(human_times,np.arange(actual_count)/24),cfg['width'],cfg['height'])
    return human,robot,full_demo
