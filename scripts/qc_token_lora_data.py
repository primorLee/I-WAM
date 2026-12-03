"""H2R native paired windows, preserved holdouts, real regions and frozen targets."""
from collections import Counter
import io,json,zipfile
from pathlib import Path
import cv2,h5py,numpy as np
import torch
from PIL import Image
from progress_relation512_cache import region_arrays
from copied_c_checkpoint_codec import digest_file
from wan5b_contact_regions import contact_regions,temporal_confidence

class H2RTokenData:
    def __init__(self,cfg):
        self.cfg=cfg;self.regions=Path(cfg['annotation_root']);self.verified=set()
        original=json.loads(Path(cfg['dataset']).read_text());self.records={s:[] for s in ('train','validation')};self.excluded=[]
        from round20261105_holdouts import filter_holdouts
        audit_dir=Path(cfg.get('holdout_audit_dir',Path(cfg['project_root'])/cfg.get('output_dir','.')/'holdouts'))
        records,holdouts=filter_holdouts(original['records'],stage=cfg.get('training_stage','A'),source='H2R',
            audit_path=audit_dir/'H2R.json' if 'output_dir' in cfg else None)
        for r in records:
            if r['split'] not in self.records:continue
            cache=Path(cfg['teacher_feature_cache'])/r['cache_name']
            label=self.regions/'data/h2r_q_independent_labels_v4'/r['episode_id']/'labels.json'
            reason=None
            if cfg.get('all_candidate_episodes'):
                reason='less_than_four_seconds' if r['source_span_seconds']<4 and not cfg.get('confirmed_input_policy') else None
            elif not cache.exists() or not cache.with_suffix('.json').exists():reason='missing_verified_teacher_features'
            elif not label.exists():reason='missing_real_region_annotations'
            elif r['source_span_seconds']<6:reason='less_than_six_seconds'
            if reason:self.excluded.append(dict(episode=r['episode_id'],reason=reason));continue
            self.records[r['split']].append(r)
        assert all(self.records.values())
        a={r['split_group'] for r in self.records['train']};b={r['split_group'] for r in self.records['validation']};assert not a&b
        self.summary=dict(counts={s:len(v) for s,v in self.records.items()},excluded=dict(Counter(r['reason'] for r in self.excluded)),
            manifest_sha256=digest_file(cfg['dataset']),holdout_exclusion=holdouts,test_used=False,source_groups_disjoint=True,
            source_time='H2R integer-second source duration; per-frame time interpolated, not precision timestamps')
        cv2.setNumThreads(1)

    def load(self,row,start,device):
        cfg=self.cfg;fps=row['estimated_source_fps'];height,width=cfg['height'],cfg['width'];ep=row['episode_id']
        cache=Path(cfg['teacher_feature_cache'])/row['cache_name'];meta=json.loads(cache.with_suffix('.json').read_text())
        if ep not in self.verified:assert digest_file(cache)==meta['sha256']
        teacher=torch.load(cache,map_location='cpu',weights_only=False)
        assert teacher['episode_id']==ep and teacher['split']==row['split'] and teacher['source_sha256']==row['source_sha256']
        annotation_base=self.regions
        overlay=Path(cfg.get('h2r_annotation_overlay',str(self.regions)))
        if (overlay/'data/h2r_q_independent_labels_v4'/ep/'labels.json').exists():annotation_base=overlay
        label_path=annotation_base/'data/h2r_q_independent_labels_v4'/ep/'labels.json';labels=json.loads(label_path.read_text())
        assert teacher['source_label_sha256']==digest_file(label_path)
        robot_ix=tuple(max(0,start+round((i-24)*fps/24)) for i in range(121))
        demo_ix=[min(row['frames']-1,start+round(i*fps/24)) for i in range(145)]
        assert min(robot_ix)>=0 and max(demo_ix)<row['frames']
        source=np.asarray(teacher['source_indices']);valid=np.where((source>=start)&((source-start)<=6*fps))[0]
        if len(valid)<2:raise ValueError('Insufficient annotated interaction frames in this window')
        take=valid[np.unique(np.rint(np.linspace(0,len(valid)-1,min(cfg['human_token_frames'],len(valid)))).astype(int))]
        ht=[int(source[i]) for i in take];robot_take=[int(i) for i in take if int(source[i])-start<=4*fps]
        if not robot_take:raise ValueError('No paired token supervision in four-second target')
        rt=[int(source[i]) for i in robot_take]
        window=[max(0,start+round((i-24)*fps/24)) for i in range(24)]+demo_ix
        from relsgg.api import RelateAnything
        prepared={};teacher_map={};groups=labels['object_groups'];contact={};score={};reliability={}
        with h5py.File(row['path'],'r') as f:
            pixels={i:cv2.cvtColor(cv2.resize(np.asarray(f['cam_data/robot_camera'][i]).astype(np.uint8),(width,height)),cv2.COLOR_BGR2RGB) for i in sorted(set(robot_ix))}
            robot=np.stack([pixels[i] for i in robot_ix])
            for side,wanted in [('human',ht),('robot',rt)]:
                folder=annotation_base/'data/h2r_ram_dino_sam_q_batch_v1/episodes'/ep/side
                rec=json.loads((folder/'archive_receipt.json').read_text());maskfile=folder/'masks.zip'
                if ep not in self.verified:assert digest_file(maskfile)==rec['sha256']==labels['geometry_hashes'][side]
                dimensions=json.loads((folder/'source.json').read_text())
                seeds=json.loads((folder/'seeds_selected.json').read_text());members={m for g in groups[side] for m in g['members']}
                values=[float(s.get('score',0)) for s in seeds if s.get('id') in members];reliability[side]=min(values) if values else 0.
                actor=next(g['id'] for g in groups[side] if g['role']=='effector')
                prepared[side]=[];teacher_map[side]={};contact[side]={};score[side]={}
                with zipfile.ZipFile(maskfile) as archive:
                    for index in wanted:
                        with np.load(io.BytesIO(archive.read(f'{index:06d}.npz')),allow_pickle=False) as z:
                            regions=region_arrays(z['masks'],z['obj_ids'],groups[side])
                        if len(regions)<2:raise ValueError('Teacher frame no longer has original regions')
                        raw=np.asarray(f[f'cam_data/{side}_camera'][index]).astype(np.uint8)
                        rgb=cv2.cvtColor(cv2.resize(raw,(dimensions['width'],dimensions['height']),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                        boxes=np.stack([g[1] for g in regions]).astype(np.float32);masks=[g[2] for g in regions];ids=[g[0] for g in regions]
                        h,w=rgb.shape[:2];image,_,_=RelateAnything._to_chw(Image.fromarray(rgb),cfg['q_image_size'])
                        norm=torch.tensor(boxes,device=device)/torch.tensor([w,h,w,h],device=device)
                        b=torch.cat(((norm[:,:2]+norm[:,2:])*.5,norm[:,2:]-norm[:,:2]),-1)[None]
                        cov,fill=RelateAnything._rasterize(masks,boxes,w,h)
                        pos=24+round((index-start)/fps*24)
                        assert 0<=pos<len(window),(ep,index,start,fps,pos,len(window))
                        if side=='human':window[pos]=index
                        prepared[side].append(dict(frame=index,position=pos,image=image.to(device),boxes=b,
                            cov=cov.to(device),fill=fill.to(device),ids=torch.tensor(ids,device=device),
                            box_counts=torch.tensor([len(ids)],device=device)))
                        t=int(np.where(source==index)[0][0]);s=teacher[side];a,b0=map(int,s['offsets'][t:t+2])
                        for j in range(a,b0):teacher_map[side][(index,int(s['subjects'][j]),int(s['objects'][j]))]=s['features'][j].float()
                        eff=next((g[2] for g in regions if g[0]==actor),np.zeros((h,w),bool))
                        others=[g[2] for g in regions if g[0]!=actor];obj=np.logical_or.reduce(others) if others else np.zeros_like(eff)
                        region=contact_regions(eff,obj,segmentation_reliability=reliability[side]);contact[side][index]=region['contact'];score[side][index]=region
        self.verified.add(ep)
        # Region maps weight supervised future errors only; never become conditions.
        heat=np.zeros((121,height,width),np.float32)
        common=sorted(set(score['robot'])&set(score['human']))
        hs=temporal_confidence([score['human'][i]['score'] for i in common],[score['human'][i]['valid'] for i in common])
        rs=temporal_confidence([score['robot'][i]['score'] for i in common],[score['robot'][i]['valid'] for i in common])
        for index,a,b in zip(common,hs,rs):
            pos=24+round((index-start)/fps*24)
            if 25<=pos<121:heat[pos]=cv2.resize(contact['robot'][index].astype(np.float32),(width,height),interpolation=cv2.INTER_NEAREST)*(.5*(a+b))
        result=dict(**prepared,window_indices=window,teacher=teacher_map,groups=groups,robot_rgb=robot,contact=heat,
            robot_source_indices=robot_ix,dataset='H2R',
            episode=ep,start=start,source_sha256=row['source_sha256'],teacher_feature_sha256=meta['sha256'],
            alignment_source='H2R native paired frame indices + frozen-Q mutual pair matching',
            split=row['split'],fps=fps)
        if cfg.get('local_rgb_enabled',False):
            from round_local_rgb import h2r_sources
            result['local_rgb_sources']=h2r_sources(row,annotation_base,labels,start)
        return result


def teacher_links(sample,hm,rm,device):
    h=torch.stack([sample['teacher']['human'][m[:3]] for m in hm]).to(device)
    r=torch.stack([sample['teacher']['robot'][m[:3]] for m in rm]).to(device)
    hn=torch.nn.functional.normalize(h,dim=-1);rn=torch.nn.functional.normalize(r,dim=-1)
    roles={s:{g['id']:g['role'] for g in sample['groups'][s]} for s in ('human','robot')} if 'groups' in sample else None
    def role(side,meta,endpoint):
        return roles[side][meta[endpoint]] if roles else sample['roles_per_frame'][side][(meta[0],meta[endpoint])]
    links=[]
    frame_pairs=sample.get('frame_pairs',[(f,f) for f in sorted({m[0] for m in hm}&{m[0] for m in rm})])
    for human_frame,robot_frame in frame_pairs:
        hi=[i for i,m in enumerate(hm) if m[0]==human_frame];ri=[i for i,m in enumerate(rm) if m[0]==robot_frame]
        if not hi or not ri:continue
        sim=hn[hi]@rn[ri].T
        compatible=torch.tensor([[(role('human',hm[i],1),role('human',hm[i],2))==
                                 (role('robot',rm[j],1),role('robot',rm[j],2)) for j in ri] for i in hi],device=device)
        sim=sim.masked_fill(~compatible,-2)
        forward=sim.argmax(1);backward=sim.argmax(0)
        for a,b in enumerate(forward.tolist()):
            if backward[b].item()==a and sim[a,b].item()>=.5:links.append((hi[a],ri[b]))
    return links,h,r
