"""On-demand immutable teacher inputs for the complete episode manifest.

The live Q changes every optimizer update, so only detector regions and frozen
teacher features are cached. Never cache trainable interaction-token outputs.
"""
import gc,io,json,os,time,zipfile
from pathlib import Path
import cv2,h5py,numpy as np,torch
from copied_c_checkpoint_codec import digest_file
from export_frozen_rh20t_alignments import export_one,save
from progress_relation512_cache import run_episode,cache_signature


class FrozenInputCache:
    def __init__(self,cfg,device,rank,run):
        self.cfg,self.device,self.rank,self.run=cfg,device,rank,Path(run)
        self.root=Path(cfg['full_data_cache']);self.root.mkdir(parents=True,exist_ok=True)
        self.teacher=json.loads(Path(cfg['rh20t_teacher']).read_text())
        assert self.teacher['frozen'] and not self.teacher['optimizer_updates_allowed']
        assert digest_file(self.teacher['checkpoint'])==self.teacher['sha256']
        self.old=Path(self.teacher['source_run']);self.engine=None;self.aligner=None;self.active=False
        self.ready=set()

    def status(self,phase,**kw):
        save(self.run/f'cache_rank{self.rank}.json',dict(phase=phase,pid=os.getpid(),updated_unix=time.time(),optimizer_updates=0,**kw))

    def activate(self):
        if getattr(self,'forbid_gpu_preparation',False):
            raise ValueError('Input is pending: GPU detection/segmentation is disabled in ready-first training')
        if self.engine is None:
            from rh20t_cache_fast import Engine
            cfg=json.loads((self.old/'config.json').read_text())
            cfg.update(output=str(self.root),training_enabled=False,detector_batch=2,sam_batch=2,relation_batch=8,
                       fast_memory_fraction=1.,cpu_threads=2,minimum_valid_frames=8,minimum_time_coverage=.25)
            self.engine=Engine(cfg,self.device.index)
        elif not self.active:
            for model in (self.engine.model,self.engine.regions.detector,self.engine.regions.sam):model.to(self.device)
        self.active=True
        return self.engine

    def release(self):
        if self.active:
            for model in (self.engine.model,self.engine.regions.detector,self.engine.regions.sam):model.cpu()
            self.active=False;gc.collect();torch.cuda.empty_cache()
        self.status('ready_inputs_only_no_GPU_preprocessing' if getattr(self,'forbid_gpu_preparation',False) else 'frozen_preprocessing_models_on_cpu')

    def ensure(self,domain,row):
        import fcntl
        key=row.get('episode_id',row.get('pair_id'))
        if (domain,key) in self.ready:return row
        folder=self.root/'locks';folder.mkdir(exist_ok=True)
        with (folder/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self.status('checking_persistent_cache',dataset=domain,episode=key)
            if domain=='H2R':self.h2r(row)
            else:self.rh20t(row)
        self.ready.add((domain,key));return row

    def h2r(self,row):
        cfg=self.cfg;dest=Path(cfg['teacher_feature_cache'])/row['cache_name']
        if dest.exists() and dest.with_suffix('.json').exists():return
        engine=self.activate();qcfg=dict(engine.relation_cfg)
        base=Path(cfg['annotation_root']);rel=Path('data/h2r_q_independent_labels_v4')/row['episode_id']/'labels.json'
        if not (base/rel).exists():
            base=Path(cfg['h2r_annotation_overlay'])
            if not (base/rel).exists():self.annotate_h2r(row,base,engine)
        qcfg['annotation_root']=str(base)
        packet=run_episode(row,qcfg,engine.model,self.device)
        dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_name(dest.name+f'.{os.getpid()}.tmp')
        torch.save(packet,tmp);tmp.replace(dest)
        save(dest.with_suffix('.json'),dict(signature=cache_signature(qcfg),sha256=digest_file(dest),source_sha256=row['source_sha256'],
            episode_id=row['episode_id'],frames=len(packet['source_indices']),bytes=dest.stat().st_size,feature_width=512,
            human_pairs=len(packet['human']['features']),robot_pairs=len(packet['robot']['features']),
            source_label_sha256=packet['source_label_sha256'],mask_archive_sha256=packet['mask_archive_sha256'],
            purpose='frozen_teacher_only_not_live_Q'))

    @torch.inference_mode()
    def annotate_h2r(self,row,base,engine):
        """Only missing annotations: real detected pixels, explicitly automatic.

        Object IDs here are frame-local slots, not identities shared across time
        or embodiments. All effectors merge into role 1; real objects occupy 2+.
        """
        ep=row['episode_id'];wanted=np.unique(np.rint(np.linspace(0,row['frames']-1,min(64,row['frames']))).astype(int))
        labels=dict(episode=ep,object_groups={},geometry_hashes={},annotation_source='frozen_GroundingDINO_SAM2_auto_regions',
                    source_sha256=row['source_sha256'],object_ids_are_frame_local=True,human_verified=False)
        assert digest_file(row['path'])==row['source_sha256']
        with h5py.File(row['path'],'r') as f:
            for side in ('human','robot'):
                self.status('repairing_missing_H2R_regions',episode=ep,side=side)
                images=[cv2.cvtColor(cv2.resize(np.asarray(f[f'cam_data/{side}_camera'][int(i)]).astype(np.uint8),(426,240)),cv2.COLOR_BGR2RGB) for i in wanted]
                groups,metadata,_=engine.regions.many(images,side,2,2)
                folder=base/'data/h2r_ram_dino_sam_q_batch_v1/episodes'/ep/side;folder.mkdir(parents=True,exist_ok=True)
                path=folder/'masks.zip';tmp=folder/f'masks.{os.getpid()}.tmp';max_id=1;confidence={}
                with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                    for i,regions,meta in zip(wanted,groups,metadata):
                        if not regions:continue
                        detections=meta['detections'];assert len(regions)==len(detections)
                        eff=[g[2] for g,d in zip(regions,detections) if d['effector']]
                        obj=[g[2] for g,d in zip(regions,detections) if not d['effector']]
                        if not eff or not obj:continue
                        masks=np.stack([np.logical_or.reduce(eff),*obj]);ids=np.arange(1,len(masks)+1)
                        max_id=max(max_id,len(masks));confidence[1]=min(confidence.get(1,1.),min(d['score'] for d in detections if d['effector']))
                        for oid,d in enumerate((d for d in detections if not d['effector']),2):confidence[oid]=min(confidence.get(oid,1.),d['score'])
                        b=io.BytesIO();np.savez_compressed(b,masks=masks,obj_ids=ids);z.writestr(f'{int(i):06d}.npz',b.getvalue())
                tmp.replace(path);sha=digest_file(path)
                save(folder/'archive_receipt.json',dict(sha256=sha,automatic=True));save(folder/'source.json',dict(width=426,height=240,frames=row['frames']))
                save(folder/'seeds_selected.json',[dict(id=k,score=v) for k,v in confidence.items()])
                save(folder/'automatic_region_provenance.json',dict(source_indices=wanted.tolist(),frame_metadata=metadata,
                    source_sha256=row['source_sha256'],models=engine.region_model_signature,frame_local_ids=True))
                labels['geometry_hashes'][side]=sha
                labels['object_groups'][side]=[dict(id=i,members=[i],role='effector' if i==1 else 'object') for i in range(1,max_id+1)]
        save(base/'data/h2r_q_independent_labels_v4'/ep/'labels.json',labels)

    def rh20t(self,row):
        key=row['pair_id']
        possible_roots=[self.root,Path(self.cfg['rh20t_training_manifest']).parent/'validation_overlay',
                        Path(self.cfg.get('project_root','.'))/'data/rh20t_qc_frozen8308/validation_overlay',self.old]
        folder=None
        for root in possible_roots:
            p=root/'features'/key
            if (p/'receipt.json').exists() and all((p/'intermediate_v2'/f'{s}_regions.pt.json').exists() for s in ('human','robot')):
                folder=p;break
        if folder is None:
            engine=self.activate();self.status('building_RH20T_cache',episode=key)
            engine.cache_one(row,lambda phase,**kw:self.status(phase,episode=key,**kw))
            folder=self.root/'features'/key
        receipt=json.loads((folder/'receipt.json').read_text());label=self.root/'pairs'/f'{key}.json'
        # Existing exported labels may belong to older features. Only exact
        # hashes are reused; never silently relabel a different feature tensor.
        if not label.exists():
            candidates=[Path(self.cfg['rh20t_teacher']).parent/'pairs'/label.name,
                        Path(self.cfg.get('project_root','.'))/'data/rh20t_qc_frozen8308/validation_overlay/pairs'/label.name]
            for candidate in candidates:
                if candidate.exists():
                    value=json.loads(candidate.read_text())
                    if value['feature_sha256']==receipt['sha256'] and value['teacher']['sha256']==self.teacher['sha256']:
                        save(label,value);break
        if not label.exists() or json.loads(label.read_text())['feature_sha256']!=receipt['sha256']:
            if self.aligner is None:
                from relation_progress_alignment_pilot import RelationTemporalAdapter
                cp=torch.load(self.teacher['checkpoint'],map_location='cpu',weights_only=False)
                self.aligner=RelationTemporalAdapter(cp['config']['hidden_dim']).eval().requires_grad_(False)
                self.aligner.load_state_dict(cp['model']);del cp
            export_one(self.aligner,row,folder.parent.parent,self.root,self.teacher)
        labels=json.loads(label.read_text())
        origins=[i for i,t in enumerate(labels['robot_seconds']) if 0<=t<=max(0.,row['robot']['timing']['source_span_seconds']-4)]
        if not origins:raise ValueError('No four-second future at valid teacher source positions')
        row.update(labels=str(label),labels_sha256=digest_file(label),feature_folder=str(folder),eligible_origins=origins)
        save(self.root/'ready'/f'{key}.json',dict(pair_id=key,split=row['split'],feature_folder=str(folder),
            labels_sha256=row['labels_sha256'],feature_sha256=receipt['sha256'],teacher_sha256=self.teacher['sha256'],
            trusted_frames=sum(labels['trusted_for_training']),confidence_removes_episode=False))
