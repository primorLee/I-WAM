"""Read frozen RH20T pseudo correspondences; no aligner optimizer or forward training."""
import io,json,random
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from copied_c_checkpoint_codec import digest_file
from qc_token_lora_data import teacher_links
from round20261105_holdouts import filter_holdouts
from wan5b_contact_regions import contact_regions

def prepare_manifest(cfg):
    teacher_path=Path(cfg['rh20t_teacher']);teacher=json.loads(teacher_path.read_text())
    assert teacher['frozen'] and not teacher['optimizer_updates_allowed'] and digest_file(teacher['checkpoint'])==teacher['sha256']
    root=Path(teacher['source_run']);source=json.loads((root/'manifest.json').read_text())['records']
    audit_dir=Path(cfg.get('holdout_audit_dir',Path(cfg['project_root'])/cfg['output_dir']/'holdouts'))
    source,holdout_audit=filter_holdouts(source,stage=cfg.get('training_stage','A'),source='RH20T',audit_path=audit_dir/'RH20T_source.json')
    records=[];excluded=Counter()
    for row in source:
        if cfg.get('all_candidate_episodes'):
            if not cfg.get('confirmed_input_policy') and (row['robot']['timing']['source_span_seconds']<4 or row['human']['timing']['source_span_seconds']<1):
                excluded['insufficient_observed_duration']+=1;continue
            records.append(dict(**row,cache_on_first_use=True));continue
        label=teacher_path.parent/'pairs'/f"{row['pair_id']}.json";folder=root/'features'/row['pair_id']
        overlay=Path(cfg['rh20t_training_manifest']).parent/'validation_overlay'
        if row['split']=='validation' and (overlay/'pairs'/label.name).exists():
            label=overlay/'pairs'/label.name;folder=overlay/'features'/row['pair_id']
        if not label.exists():excluded['alignment_not_exported']+=1;continue
        if any(not (folder/'intermediate_v2'/f'{s}_regions.pt').exists() for s in ('human','robot')):
            excluded['missing_reusable_region_masks']+=1;continue
        if row['human']['timing']['source_span_seconds']<6 or row['robot']['timing']['source_span_seconds']<5:
            excluded['video_too_short']+=1;continue
        labels=json.loads(label.read_text());assert labels['teacher']['sha256']==teacher['sha256']
        receipt=json.loads((folder/'receipt.json').read_text())
        assert labels['feature_sha256']==receipt['sha256'], 'Frozen correspondence and live-Q regions must share the same teacher features'
        possible=[i for i,t in enumerate(labels['robot_seconds'])
                  if 0<=t<=row['robot']['timing']['source_span_seconds']-4]
        if not possible:excluded['no_full_forecast_origin']+=1;continue
        records.append(dict(**row,labels=str(label),labels_sha256=digest_file(label),feature_folder=str(folder),eligible_origins=possible))
    result=dict(schema='rh20t_qc_token_training_manifest_v1',teacher=teacher,source_manifest_sha256=digest_file(root/'manifest.json'),
        counts=dict(Counter(r['split'] for r in records)),excluded=dict(excluded),records=records,holdout_exclusion=holdout_audit,
        cache_policy='prepare_missing_real_regions_and_frozen_labels_on_first_use' if cfg.get('all_candidate_episodes') else 'ready_only',
        confidence_policy='gate_token_alignment_targets_only; do_not_remove_low_confidence_episodes',
        source_groups_disjoint=not ({r['dedup_group'] for r in records if r['split']=='train'}&{r['dedup_group'] for r in records if r['split']=='validation'}))
    assert result['source_groups_disjoint']
    target=Path(cfg['rh20t_training_manifest']);target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(target)
    return {k:v for k,v in result.items() if k!='records'}

def nearest(times,targets):
    right=np.searchsorted(times,targets).clip(0,len(times)-1);left=(right-1).clip(0)
    return np.where(np.abs(times[left]-targets)<=np.abs(times[right]-targets),left,right)

def read_frames(path,indices):
    cap=cv2.VideoCapture(path);frames={}
    try:
        for i in sorted(set(map(int,indices))):
            cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,bgr=cap.read()
            if not ok:raise ValueError('Unreadable verified RH20T frame')
            frames[i]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:cap.release()
    return frames

class RH20TTokenData:
    def __init__(self,cfg):
        self.cfg=cfg;manifest=json.loads(Path(cfg['rh20t_training_manifest']).read_text())
        audit_dir=Path(cfg.get('holdout_audit_dir',Path(cfg['project_root'])/cfg['output_dir']/'holdouts'))
        records,audit=filter_holdouts(manifest['records'],stage=cfg.get('training_stage','A'),source='RH20T',audit_path=audit_dir/'RH20T.json')
        self.records={s:[r for r in records if r['split']==s] for s in ('train','validation')}
        self.summary={k:v for k,v in manifest.items() if k!='records'};self.summary['holdout_exclusion']=audit;self.verified=set()

    def load(self,row,start,device):
        from relsgg.api import RelateAnything
        cfg=self.cfg;folder=Path(row['feature_folder']);ep=row['pair_id']
        assert digest_file(row['labels'])==row['labels_sha256']
        labels=json.loads(Path(row['labels']).read_text());receipt=json.loads((folder/'receipt.json').read_text())
        assert labels['feature_sha256']==receipt['sha256']
        if ep not in self.verified:assert digest_file(folder/'features.pt')==receipt['sha256']
        teacher=torch.load(folder/'features.pt',map_location='cpu',weights_only=False)
        origin=row['eligible_origins'][start%len(row['eligible_origins'])]
        rtime=float(labels['robot_seconds'][origin]);htime=min(max(0.,labels['matched_human_seconds'][origin]),max(0.,row['human']['timing']['source_span_seconds']-6))
        clocks={}
        for side in ('human','robot'):
            if ep not in self.verified:
                assert digest_file(row[side]['timestamps']['path'])==row[side]['timestamps']['sha256']
                assert digest_file(row[side]['video']['path'])==row[side]['video']['sha256']
            from rh20t_cfg5_safe_npy import color_timestamps
            raw=color_timestamps(row[side]['timestamps']['path'])
            clocks[side]=(raw-raw[0])/row[side]['timing']['unit_scale']
        robot_ix=nearest(clocks['robot'],np.maximum(0,rtime+np.arange(-24,97)/24))
        demo_ix=nearest(clocks['human'],htime+np.arange(145)/24);window=[0]*24+demo_ix.tolist()
        hs=np.asarray(teacher['human']['source_frames']);rs=np.asarray(teacher['robot']['source_frames'])
        paired=[]
        for i,(valid,t) in enumerate(zip(labels['trusted_for_training'],labels['robot_seconds'])):
            if valid and rtime<=t<=rtime+4:
                h=int(hs[np.argmin(np.abs(hs-labels['matched_human_source_frames'][i]))]);r=int(labels['robot_source_frames'][i])
                if htime<=clocks['human'][h]<=htime+6:paired.append((h,r))
        selected=hs[(clocks['human'][hs]>=htime)&(clocks['human'][hs]<=htime+6)]
        if not len(selected):raise ValueError('No observed human interaction in selected window')
        if len(selected)>cfg['human_token_frames']:selected=selected[np.unique(np.rint(np.linspace(0,len(selected)-1,cfg['human_token_frames'])).astype(int))]
        ht=sorted(set(selected.tolist())|{h for h,r in paired})
        # At most one source frame occupies each 24 Hz temporal position.
        # This matters for very short human demonstrations sampled densely.
        per_position={}
        for h in ht:per_position.setdefault(24+round((clocks['human'][h]-htime)*24),h)
        ht=sorted(per_position.values());paired=[(h,r) for h,r in paired if h in ht]
        rt=sorted({r for h,r in paired})
        prepared={};targets={};roles={};contacts={};scores={};region_provenance={}
        for side,wanted in [('human',ht),('robot',rt)]:
            path=folder/'intermediate_v2'/f'{side}_regions.pt';meta=json.loads(path.with_suffix('.pt.json').read_text())
            if ep not in self.verified:assert digest_file(path)==meta['sha256']
            region_provenance[side]=meta['sha256'];pack=torch.load(path,map_location='cpu',weights_only=False)
            from round_local_rgb import _rh20t_frame_map
            all_frames=np.asarray(list(_rh20t_frame_map({'frame_count':teacher[side]['frame_count']},pack)),dtype=np.int64)
            # Cache sampled every side independently with at most 48 source frames.
            assert len(all_frames)==len(pack['groups'])
            images=read_frames(row[side]['video']['path'],list(wanted)+(robot_ix.tolist() if side=='robot' else []))
            if side=='robot':robot_rgb=np.stack([cv2.resize(images[int(i)],(cfg['width'],cfg['height'])) for i in robot_ix])
            prepared[side]=[];targets[side]={};roles[side]={};contacts[side]={};scores[side]={}
            for index in wanted:
                j=int(np.where(all_frames==index)[0][0]);regions=pack['groups'][j];records=pack['metadata'][j]['detections']
                assert len(regions)==len(records)
                masks=[np.unpackbits(g['bits'],count=int(np.prod(g['shape']))).reshape(g['shape']).astype(bool) for g in regions]
                ids=[int(g['id']) for g in regions];boxes=np.stack([g['box'] for g in regions]).astype(np.float32)
                rgb=images[index];h,w=rgb.shape[:2];assert all(m.shape==(h,w) for m in masks)
                image,_,_=RelateAnything._to_chw(Image.fromarray(rgb),cfg['q_image_size'])
                b=torch.tensor(boxes,device=device)/torch.tensor([w,h,w,h],device=device);b=torch.cat(((b[:,:2]+b[:,2:])*.5,b[:,2:]-b[:,:2]),-1)[None]
                cov,fill=RelateAnything._rasterize(masks,boxes,w,h)
                position=24+int(round((clocks[side][index]-(htime if side=='human' else rtime))*24))
                assert 0<=position<len(window),(ep,side,index,position)
                if side=='human':window[position]=index
                prepared[side].append(dict(frame=index,position=position,image=image.to(device),boxes=b,cov=cov.to(device),fill=fill.to(device),ids=torch.tensor(ids,device=device),box_counts=torch.tensor([len(ids)],device=device)))
                for oid,record in zip(ids,records):roles[side][(index,oid)]='effector' if record['effector'] else 'object'
                t=int(np.where(np.asarray(teacher[side]['source_frames'])==index)[0][0]);features=teacher[side]['features'][t]
                order=sorted((a,b) for a in ids for b in ids if a!=b);assert len(order)==len(features)
                for pair,feature in zip(order,features):targets[side][(index,*pair)]=feature.float()
                eff=np.logical_or.reduce([m for m,rec in zip(masks,records) if rec['effector']]);obj=np.logical_or.reduce([m for m,rec in zip(masks,records) if not rec['effector']])
                region=contact_regions(eff,obj,segmentation_reliability=min(float(rec['score']) for rec in records));contacts[side][index]=region['contact'];scores[side][index]=region['score']
        heat=np.zeros((121,cfg['height'],cfg['width']),np.float32)
        for h,r in paired:
            pos=24+round((clocks['robot'][r]-rtime)*24)
            if 25<=pos<121:heat[pos]=cv2.resize(contacts['robot'][r].astype(np.float32),(cfg['width'],cfg['height']),interpolation=cv2.INTER_NEAREST)*(.5*(scores['human'][h]+scores['robot'][r]))
        self.verified.add(ep)
        return dict(**prepared,window_indices=window,teacher=targets,roles_per_frame=roles,frame_pairs=paired,
            robot_rgb=robot_rgb,robot_source_indices=robot_ix.tolist(),contact=heat,episode=ep,start=rtime,
            source_sha256=row['robot']['video']['sha256'],teacher_feature_sha256=receipt['sha256'],
            alignment_source=labels['teacher'],alignment_label_sha256=row['labels_sha256'],region_provenance=region_provenance,
            split=row['split'],fps=(len(clocks['robot'])-1)/clocks['robot'][-1],dataset='RH20T')

if __name__=='__main__':
    import sys
    print(json.dumps(prepare_manifest(json.loads(Path(sys.argv[1]).read_text())),indent=2))
