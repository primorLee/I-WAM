"""Read immutable 512-D tokens directly; never load a live visual encoder.

Robot pixels are read only for the known history and future training target.
Existing region masks may weight that target, but are not model inputs and
their absence never triggers detection or segmentation.
"""
from collections import OrderedDict
import io,json,math,os,zipfile
from pathlib import Path
import cv2,h5py,numpy as np,torch
from rh20t_cfg5_safe_npy import color_timestamps
from copied_c_checkpoint_codec import digest_file
from qc_token_lora_data import H2RTokenData
from qc_token_rh20t_data import RH20TTokenData,nearest
from progress_relation512_cache import region_arrays
from wan5b_contact_regions import contact_regions,temporal_confidence
from qc_alignment_policy import frame_supervision,choose_origin,validate_policy
from qc_input_pipeline import load_robot_latent


def read_video(path,indices,width,height):
    wanted=sorted(set(map(int,indices)));frames={};cap=cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,wanted[0]);need=set(wanted)
        for i in range(wanted[0],wanted[-1]+1):
            ok,bgr=cap.read()
            if not ok:raise ValueError('Unreadable verified robot video frame')
            if i in need:frames[i]=cv2.cvtColor(cv2.resize(bgr,(width,height)),cv2.COLOR_BGR2RGB)
    finally:cap.release()
    return np.stack([frames[int(i)] for i in indices])


class PackCache:
    def __init__(self):self.memory=OrderedDict()
    def packet(self,path,sha):
        path=Path(path);key=(str(path),sha)
        if key not in self.memory:
            assert digest_file(path)==sha,'Cached token SHA256 mismatch'
            self.memory[key]=torch.load(path,map_location='cpu',weights_only=False)
            while len(self.memory)>24:self.memory.popitem(last=False)
        self.memory.move_to_end(key);return self.memory[key]


def finish_tokens(features,metadata,teacher,side,device):
    if not features:return (torch.empty(0,512,device=device),[])
    out=torch.stack(features).to(device=device,dtype=torch.float32).detach()
    assert out.ndim==2 and out.shape[1]==512 and torch.isfinite(out).all()
    assert len(out)==len(metadata)
    teacher[side]={m[:3]:v for m,v in zip(metadata,out)}
    return out,metadata


def unique_frame_positions(frames,position_for,window_length):
    """Keep one real source frame per condition slot, with the first winning.

    A cache may contain the penultimate and final frame less than 1/24 s apart.
    Both round to the same slot; overwriting its source index would invalidate
    tokens from the earlier frame. Do not average or relabel frozen features.
    """
    by_position={}
    for frame in frames:
        position=position_for(frame)
        if not 0<=position<window_length:raise ValueError('Cached interaction frame is outside the condition window')
        by_position.setdefault(position,int(frame))
    return list(by_position.values())


def validate_human_frame_mapping(metadata,window):
    """Reject bad condition metadata while sampling, before DDP forward."""
    if not metadata:raise ValueError('No real human interaction token in this window')
    for frame,subject,object_id,position in metadata:
        if not 0<=position<len(window) or window[position]!=frame:
            raise ValueError('Cached human token and condition source frame differ')
        if subject==object_id:raise ValueError('Cached human interaction cannot be a self pair')


class Cached512H2R(H2RTokenData,PackCache):
    def __init__(self,cfg):H2RTokenData.__init__(self,cfg);PackCache.__init__(self)

    def load(self,row,start,device):
        cfg=self.cfg;fps=row['estimated_source_fps'];height,width=cfg['height'],cfg['width'];ep=row['episode_id']
        cache=Path(cfg['teacher_feature_cache'])/row['cache_name'];meta=json.loads(cache.with_suffix('.json').read_text())
        packet=self.packet(cache,meta['sha256'])
        assert packet['episode_id']==ep and packet['split']==row['split'] and packet['source_sha256']==row['source_sha256']
        base=self.regions;overlay=Path(cfg['h2r_annotation_overlay']);rel=Path('data/h2r_q_independent_labels_v4')/ep/'labels.json'
        if (overlay/rel).is_file():base=overlay
        labels=json.loads((base/rel).read_text());assert packet['source_label_sha256']==digest_file(base/rel)
        source=np.asarray(packet['source_indices']);valid=np.where((source>=start)&(source<=start+6*fps))[0]
        if len(valid)<2 and not cfg.get('confirmed_input_policy'):raise ValueError('Insufficient cached interaction frames in this window')
        take=valid[np.unique(np.rint(np.linspace(0,len(valid)-1,min(cfg['human_token_frames'],len(valid)))).astype(int))]
        times={'human':[int(source[i]) for i in take], 'robot':[int(source[i]) for i in take if source[i]<=start+4*fps]}
        if not times['robot'] and not cfg.get('confirmed_input_policy'):raise ValueError('No cached robot token in target window')
        nominal_robot_ix=tuple(max(0,start+round((i-24)*fps/24)) for i in range(121))
        robot_ix=tuple(min(row['frames']-1,i) for i in nominal_robot_ix) if cfg.get('confirmed_input_policy') else nominal_robot_ix
        assert max(robot_ix)<row['frames']
        window=[max(0,start+round((i-24)*fps/24)) for i in range(24)]+[min(row['frames']-1,start+round(i*fps/24)) for i in range(145)]
        times['human']=unique_frame_positions(times['human'],lambda index:24+round((index-start)/fps*24),len(window))
        times['robot']=[index for index in times['robot'] if index in set(times['human'])]
        teacher={};tokens={};scores={};contacts={};groups=labels['object_groups']
        for side,wanted in times.items():
            values=[];metadata=[];scores[side]={};contacts[side]={};s=packet[side]
            for index in wanted:
                position=24+round((index-start)/fps*24);assert 0<=position<len(window)
                if side=='human':window[position]=index
                t=int(np.where(source==index)[0][0]);a,b=map(int,s['offsets'][t:t+2])
                for j in range(a,b):
                    metadata.append((index,int(s['subjects'][j]),int(s['objects'][j]),position));values.append(s['features'][j].float())
            tokens[side]=finish_tokens(values,metadata,teacher,side,device)
            folder=base/'data/h2r_ram_dino_sam_q_batch_v1/episodes'/ep/side
            maskfile=folder/'masks.zip'
            if not maskfile.exists():continue
            rec=json.loads((folder/'archive_receipt.json').read_text())
            if ep not in self.verified:assert digest_file(maskfile)==rec['sha256']==labels['geometry_hashes'][side]
            seeds=json.loads((folder/'seeds_selected.json').read_text());members={m for g in groups[side] for m in g['members']}
            conf=[float(s.get('score',0)) for s in seeds if s.get('id') in members];reliability=min(conf) if conf else 0.
            actor=next(g['id'] for g in groups[side] if g['role']=='effector')
            with zipfile.ZipFile(maskfile) as archive:
                for index in wanted:
                    with np.load(io.BytesIO(archive.read(f'{index:06d}.npz')),allow_pickle=False) as z:
                        regions=region_arrays(z['masks'],z['obj_ids'],groups[side])
                    if len(regions)<2:continue
                    eff=next((g[2] for g in regions if g[0]==actor),np.zeros_like(regions[0][2]))
                    others=[g[2] for g in regions if g[0]!=actor];obj=np.logical_or.reduce(others) if others else np.zeros_like(eff)
                    region=contact_regions(eff,obj,segmentation_reliability=reliability)
                    scores[side][index]=region;contacts[side][index]=region['contact']
        if tokens['human'][1] or not cfg.get('confirmed_input_policy'):validate_human_frame_mapping(tokens['human'][1],window)
        common=sorted(set(scores['human'])&set(scores['robot']))
        heat=np.zeros((121,height,width),np.float32) if common else None
        hs=temporal_confidence([scores['human'][i]['score'] for i in common],[scores['human'][i]['valid'] for i in common]) if common else []
        rs=temporal_confidence([scores['robot'][i]['score'] for i in common],[scores['robot'][i]['valid'] for i in common]) if common else []
        for index,a,b in zip(common,hs,rs):
            position=24+round((index-start)/fps*24)
            if 25<=position<121:heat[position]=cv2.resize(contacts['robot'][index].astype(np.float32),(width,height),interpolation=cv2.INTER_NEAREST)*(.5*(a+b))
        # Restored RGB keeps every original frame, with a receipt linking it to
        # the native episode. The cache still refers to those original indices.
        rgb_source=row.get('robot_rgb')
        if rgb_source:
            path=Path(rgb_source['path'])
            if ep not in self.verified:
                assert digest_file(path)==rgb_source['sha256'],'Restored robot RGB changed'
                assert int(rgb_source['frames'])==row['frames']==int(packet['source_frame_count'])
            pixel_sha256=rgb_source['sha256']
            latent=None if os.environ.get('IWAM_INPUT_PIPELINE')=='baseline' else load_robot_latent(cfg,pixel_sha256,robot_ix)
            rgb=read_video(path,robot_ix,width,height) if latent is None else None
        else:
            pixel_sha256=row['source_sha256']
            latent=None if os.environ.get('IWAM_INPUT_PIPELINE')=='baseline' else load_robot_latent(cfg,pixel_sha256,robot_ix)
            rgb=None
            if latent is None:
                with h5py.File(row['path'],'r') as raw:
                    pixels={i:cv2.cvtColor(cv2.resize(np.asarray(raw['cam_data/robot_camera'][i]).astype(np.uint8),(width,height)),cv2.COLOR_BGR2RGB) for i in sorted(set(robot_ix))}
                    rgb=np.stack([pixels[i] for i in robot_ix])
        self.verified.add(ep)
        result=dict(cached_tokens=tokens,window_indices=window,teacher=teacher,groups=groups,robot_rgb=rgb,robot_latent=latent,contact=heat,
            contact_regions_available=bool(common),robot_source_indices=robot_ix,dataset='H2R',episode=ep,start=start,
            source_sha256=pixel_sha256,native_source_sha256=row['source_sha256'],teacher_feature_sha256=meta['sha256'],split=row['split'],fps=fps,
            feature_encoder_sha256=packet['relation_checkpoint_sha256'],alignment_source='native paired frame indices and frozen-token mutual matching')
        if cfg.get('confirmed_input_policy'):
            result['valid_target_latent_count']=sum(nominal_robot_ix[4*i]<row['frames'] for i in range(31))
            result['target_padding_frames']=sum(i>=row['frames'] for i in nominal_robot_ix)
        if cfg.get('local_rgb_enabled',False):
            from round_local_rgb import h2r_sources
            result['local_rgb_sources']=h2r_sources(row,base,labels,start)
        return result


class Cached512RH20T(RH20TTokenData,PackCache):
    def __init__(self,cfg):
        RH20TTokenData.__init__(self,cfg);PackCache.__init__(self)
        policy_path=Path(cfg.get('alignment_policy_path',Path(cfg['project_root'])/cfg['output_dir']/'rh20t_alignment_policy.json'))
        self.alignment_policy=json.loads(policy_path.read_text()) if policy_path.exists() else None
        if self.alignment_policy is not None:validate_policy(self.alignment_policy)
        self.alignment_policy_contract=dict(
            version=self.alignment_policy['version'] if self.alignment_policy else 'legacy_hard_margin',
            sha256=digest_file(policy_path) if self.alignment_policy else None,
            policy=self.alignment_policy,
        )
        self.summary=dict(self.summary,alignment_supervision_policy=self.alignment_policy_contract)

    def load(self,row,start,device):
        cfg=self.cfg;ep=row['pair_id'];folder=Path(row['feature_folder'])
        assert digest_file(row['labels'])==row['labels_sha256']
        label=json.loads(Path(row['labels']).read_text());receipt=json.loads((folder/'receipt.json').read_text())
        assert label['feature_sha256']==receipt['sha256']
        packet=self.packet(folder/'features.pt',receipt['sha256'])
        assert packet['pair_id']==ep and packet['split']==row['split']==receipt['split']
        assert receipt['source_hashes']=={s:row[s]['video']['sha256'] for s in ('human','robot')}
        eligible,confidence_weights=frame_supervision(label,self.alignment_policy)
        origin=choose_origin(row['eligible_origins'],start,eligible,self.alignment_policy)
        rtime=float(label['robot_seconds'][origin])
        htime=min(max(0.,label['matched_human_seconds'][origin]),max(0.,row['human']['timing']['source_span_seconds']-6))
        clocks={}
        for side in ('human','robot'):
            if ep not in self.verified:
                assert digest_file(row[side]['timestamps']['path'])==row[side]['timestamps']['sha256']
                if side=='robot':assert digest_file(row[side]['video']['path'])==row[side]['video']['sha256']
            raw=color_timestamps(row[side]['timestamps']['path'])
            clocks[side]=(raw-raw[0])/row[side]['timing']['unit_scale']
        robot_ix=nearest(clocks['robot'],np.maximum(0,rtime+np.arange(-24,97)/24))
        window=[0]*24+nearest(clocks['human'],htime+np.arange(145)/24).tolist()
        hs=np.asarray(packet['human']['source_frames']);paired=[];frame_weights={}
        for i,(trusted,t) in enumerate(zip(eligible,label['robot_seconds'])):
            if trusted and rtime<=t<=rtime+4:
                h=int(hs[np.argmin(np.abs(hs-label['matched_human_source_frames'][i]))]);r=int(label['robot_source_frames'][i])
                if htime<=clocks['human'][h]<=htime+6:
                    paired.append((h,r));frame_weights[(h,r)]=confidence_weights[i]
        selected=hs[(clocks['human'][hs]>=htime)&(clocks['human'][hs]<=htime+6)]
        if not len(selected) and not cfg.get('confirmed_input_policy'):raise ValueError('No cached human interaction in selected window')
        if len(selected)>cfg['human_token_frames']:selected=selected[np.unique(np.rint(np.linspace(0,len(selected)-1,cfg['human_token_frames'])).astype(int))]
        ht=sorted(unique_frame_positions(sorted(set(selected.tolist())|{h for h,r in paired}),
            lambda h:24+round((clocks['human'][h]-htime)*24),len(window)))
        paired=[(h,r) for h,r in paired if h in ht]
        if self.alignment_policy is not None and not paired and not cfg.get('confirmed_input_policy'):
            raise ValueError('No cycle-consistent frame remains in the observed demonstration window')
        wanted={'human':ht,'robot':sorted({r for h,r in paired})};tokens={};targets={};roles={};scores={};contacts={}
        for side,frames in wanted.items():
            metadata={int(r['source_frame']):r for r in json.loads((folder/f'{side}_regions.json').read_text())['records']}
            s=packet[side];source=np.asarray(s['source_frames']);values=[];ms=[];roles[side]={};scores[side]={};contacts[side]={}
            path=folder/'intermediate_v2'/f'{side}_regions.pt';regions=None
            if path.exists():
                meta=json.loads(path.with_suffix('.pt.json').read_text());regions=self.packet(path,meta['sha256'])
                from round_local_rgb import _rh20t_frame_map
                region_index=_rh20t_frame_map({'frame_count':s['frame_count']},regions)
            for index in frames:
                t=int(np.where(source==index)[0][0]);features=s['features'][t];detections=metadata[index]['detections']
                count=len(detections);ids=list(range(1,count+1));order=[(a,b) for a in ids for b in ids if a!=b]
                assert len(order)==len(features),'Object identities must agree with the original cached pair order'
                position=24+round((clocks[side][index]-(htime if side=='human' else rtime))*24);assert 0<=position<len(window)
                if side=='human':window[position]=index
                for oid,rec in zip(ids,detections):roles[side][(index,oid)]='effector' if rec['effector'] else 'object'
                for (a,b),v in zip(order,features):ms.append((index,a,b,position));values.append(v.float())
                if regions is not None:
                    gs=regions['groups'][region_index[index]];assert [int(g['id']) for g in gs]==ids
                    masks=[np.unpackbits(g['bits'],count=int(np.prod(g['shape']))).reshape(g['shape']).astype(bool) for g in gs]
                    eff_masks=[m for m,rec in zip(masks,detections) if rec['effector']];obj_masks=[m for m,rec in zip(masks,detections) if not rec['effector']]
                    eff=np.logical_or.reduce(eff_masks) if eff_masks else np.zeros_like(masks[0]);obj=np.logical_or.reduce(obj_masks) if obj_masks else np.zeros_like(masks[0])
                    region=contact_regions(eff,obj,segmentation_reliability=min(float(rec['score']) for rec in detections))
                    contacts[side][index]=region['contact'];scores[side][index]=region['score']
            tokens[side]=finish_tokens(values,ms,targets,side,device)
        if tokens['human'][1] or not cfg.get('confirmed_input_policy'):validate_human_frame_mapping(tokens['human'][1],window)
        heat=None;contact_count=0
        for h,r in paired:
            position=24+round((clocks['robot'][r]-rtime)*24)
            if 25<=position<121 and h in scores['human'] and r in scores['robot']:
                if heat is None:heat=np.zeros((121,cfg['height'],cfg['width']),np.float32)
                heat[position]=cv2.resize(contacts['robot'][r].astype(np.float32),(cfg['width'],cfg['height']),interpolation=cv2.INTER_NEAREST)*(.5*(scores['human'][h]+scores['robot'][r]));contact_count+=1
        latent=None if os.environ.get('IWAM_INPUT_PIPELINE')=='baseline' else load_robot_latent(cfg,row['robot']['video']['sha256'],robot_ix.tolist())
        rgb=read_video(row['robot']['video']['path'],robot_ix,cfg['width'],cfg['height']) if latent is None else None
        self.verified.add(ep)
        result=dict(cached_tokens=tokens,window_indices=window,teacher=targets,roles_per_frame=roles,frame_pairs=paired,
            frame_pair_weights={pair:frame_weights[pair] for pair in paired},
            alignment_policy_version=self.alignment_policy_contract['version'],
            alignment_policy_sha256=self.alignment_policy_contract['sha256'],
            robot_rgb=rgb,robot_latent=latent,robot_source_indices=robot_ix.tolist(),contact=heat,contact_regions_available=bool(contact_count),
            episode=ep,start=rtime,source_sha256=row['robot']['video']['sha256'],teacher_feature_sha256=receipt['sha256'],
            feature_encoder_sha256=packet['relation_sha256'],alignment_source=label['teacher'],alignment_label_sha256=row['labels_sha256'],
            split=row['split'],fps=(len(clocks['robot'])-1)/clocks['robot'][-1],dataset='RH20T')
        if cfg.get('confirmed_input_policy'):
            result['valid_target_latent_count']=int(sum(rtime+(4*i-24)/24<=clocks['robot'][-1]+1e-6 for i in range(31)))
            result['target_padding_frames']=int(sum(rtime+(i-24)/24>clocks['robot'][-1]+1e-6 for i in range(121)))
        if cfg.get('local_rgb_enabled',False):
            from round_local_rgb import rh20t_sources
            result['local_rgb_sources']=rh20t_sources(row,packet,clocks,
                float(label['matched_human_seconds'][origin]),rtime)
            if label.get('alignment_missing'):result['local_rgb_sources']['human']['alignment_missing']=True
        return result
