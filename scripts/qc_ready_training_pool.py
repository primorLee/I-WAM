"""Versioned, ready-input training pools; original dataset splits stay immutable.

This module uses only file metadata/JSON. It never starts a detector, a GPU,
or an optimizer. Each published pool is immutable and hash-addressed.
"""
import argparse
from collections import Counter
import hashlib,json,os,time
from pathlib import Path


def read(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True));tmp.replace(path)


def key(domain,row):return domain+':'+row.get('episode_id',row.get('pair_id'))


def source_hashes(cfg):
    return dict(H2R=sha(cfg['dataset']),RH20T=sha(cfg['rh20t_training_manifest']))


class CacheInventory:
    def __init__(self,cfg,include_rh20t=True):
        self.cfg=cfg;self.teacher=read(cfg['rh20t_teacher']) if include_rh20t else {}
        if not include_rh20t:
            self.roots=[];self.ids={};return
        self.roots=[Path(cfg['full_data_cache']),Path(cfg['rh20t_training_manifest']).parent/'validation_overlay',
                    Path(cfg['project_root'])/'data/rh20t_qc_frozen8308/validation_overlay',Path(self.teacher['source_run'])]
        self.ids={root:{p.name for p in (root/'features').iterdir()} if (root/'features').is_dir() else set() for root in self.roots}

    def h2r(self,row):
        cfg=self.cfg;ep=row['episode_id'];base=Path(cfg['annotation_root']);overlay=Path(cfg['h2r_annotation_overlay'])
        rel=Path('data/h2r_q_independent_labels_v4')/ep/'labels.json'
        if (overlay/rel).is_file():base=overlay
        feature=Path(cfg['teacher_feature_cache'])/row['cache_name'];meta=read(feature.with_suffix('.json'));label=read(base/rel)
        if not feature.is_file() or not meta.get('sha256') or not label:return None,'missing_features_or_regions'
        if cfg.get('cached_interaction_tokens'):
            if meta.get('source_label_sha256')!=sha(base/rel):return None,'label_provenance_mismatch'
            return dict(dataset='H2R',episode=ep,split=row['split'],teacher_feature_sha256=meta['sha256'],label_sha256=sha(base/rel)),None
        for side in ('human','robot'):
            folder=base/'data/h2r_ram_dino_sam_q_batch_v1/episodes'/ep/side
            if any(not (folder/name).is_file() for name in ('masks.zip','archive_receipt.json','source.json','seeds_selected.json')):
                return None,'incomplete_region_files'
            if read(folder/'archive_receipt.json').get('sha256')!=label.get('geometry_hashes',{}).get(side):
                return None,'region_receipt_mismatch'
        return dict(dataset='H2R',episode=ep,split=row['split'],teacher_feature_sha256=meta['sha256'],label_sha256=sha(base/rel)),None

    def rh20t(self,row):
        ep=row['pair_id'];folder=None
        for root in self.roots:
            if ep not in self.ids[root]:continue
            p=root/'features'/ep
            needed=[p/'receipt.json',p/'features.pt']
            for side in ('human','robot'):
                if self.cfg.get('cached_interaction_tokens'):needed.append(p/f'{side}_regions.json')
                else:needed.extend((p/'intermediate_v2'/f'{side}_regions.pt',p/'intermediate_v2'/f'{side}_regions.pt.json'))
            if all(f.is_file() for f in needed):folder=p;break
        if folder is None:return None,'missing_features_or_regions'
        receipt=read(folder/'receipt.json')
        if receipt.get('split')!=row['split'] or receipt.get('source_hashes')!={s:row[s]['video']['sha256'] for s in ('human','robot')}:
            return None,'feature_source_or_split_mismatch'
        labels=[self.roots[0]/'pairs'/f'{ep}.json',Path(self.cfg['rh20t_teacher']).parent/'pairs'/f'{ep}.json',
                Path(self.cfg['project_root'])/'data/rh20t_qc_frozen8308/validation_overlay/pairs'/f'{ep}.json']
        for p in labels:
            lab=read(p)
            if (lab.get('feature_sha256')==receipt.get('sha256') and lab.get('teacher',{}).get('sha256')==self.teacher['sha256']
                and lab.get('split')==row['split'] and lab.get('pair_id')==ep):
                origins=[i for i,t in enumerate(lab['robot_seconds']) if 0<=t<=max(0.,row['robot']['timing']['source_span_seconds']-4)]
                if not origins:return None,'no_four_second_origin'
                return dict(dataset='RH20T',episode=ep,split=row['split'],feature_folder=str(folder),
                            labels=str(p),labels_sha256=sha(p),eligible_origins=origins,
                            teacher_feature_sha256=receipt['sha256'],teacher_sha256=self.teacher['sha256']),None
        return None,'needs_frozen_CPU_alignment'


def select_ready_validation(cfg,domain,rows):
    """Select verified validation inputs without changing any source split."""
    assert domain in ('H2R','RH20T')
    inventory=CacheInventory(cfg);ready=[];unavailable=[];source_count=len(rows)
    strict=cfg.get('round20261105_full_cohort',False)
    if strict:
        from round_training_readiness import fixed_validation_rows
        rows=fixed_validation_rows(cfg,domain,rows,stage='A')
    for row in rows:
        assert row['split']=='validation', 'Validation must never use training rows'
        if domain=='H2R' and row['source_span_seconds']<4 and not cfg.get('confirmed_input_policy'):
            item,reason=None,'no_four_second_origin'
        else:
            item,reason=(inventory.h2r(row) if domain=='H2R' else inventory.rh20t(row))
        if item is None:
            if strict:raise ValueError('Required fixed validation episode unavailable: '+key(domain,row)+': '+str(reason))
            unavailable.append(dict(episode=row.get('episode_id',row.get('pair_id')),reason=reason))
            continue
        verified=dict(row)
        if domain=='RH20T':
            verified.update({k:item[k] for k in ('feature_folder','labels','labels_sha256','eligible_origins')})
        ready.append(verified)
    return ready,dict(dataset=domain,source_validation_episodes=source_count,fixed_validation_selection=bool(strict),
                     available_validation_episodes=len(ready),unavailable=unavailable,
                     source_splits_preserved=True,training_rows_used=0)


def publish(cfg,run,progress=None):
    if cfg.get('round20261105_full_cohort'):
        from round_training_readiness import enforce_full_readiness
        receipt=enforce_full_readiness(cfg,'A',run)
        return dict(**receipt['pool'],pending=0,full_cohort_ready=True)
    run=Path(run);directory=run/'ready_pools';directory.mkdir(exist_ok=True)
    inv=CacheInventory(cfg);records=[];pending=[];counts=Counter();holdouts=Counter()
    sources=source_hashes(cfg)
    for domain,path in (('H2R',cfg['dataset']),('RH20T',cfg['rh20t_training_manifest'])):
        for i,row in enumerate(read(path)['records']):
            if progress and i%500==0:progress(domain,i)
            if row['split']!='train':holdouts[domain+'/'+row['split']]+=1;continue
            if domain=='H2R' and row['source_span_seconds']<4 and not cfg.get('confirmed_input_policy'):continue
            item,reason=(inv.h2r(row) if domain=='H2R' else inv.rh20t(row))
            if item is None:pending.append(dict(key=key(domain,row),reason=reason));continue
            records.append(item);counts[domain]+=1
    assert counts['H2R']>0 and counts['RH20T']>0 and len(records)>=24
    records.sort(key=lambda r:(r['dataset'],r['episode']))
    body=dict(schema='qc_ready_input_pool_v1',source_manifests=sources,records=records,counts=dict(counts),
              total=len(records),holdouts_preserved=dict(holdouts),all_rows_are_train=True)
    raw=json.dumps(body,ensure_ascii=False,sort_keys=True).encode();digest=hashlib.sha256(raw).hexdigest()
    path=directory/(digest+'.json')
    if not path.exists():
        tmp=path.with_suffix('.tmp');tmp.write_bytes(raw);tmp.replace(path)
    assert sha(path)==digest
    pointer=dict(path=str(path),sha256=digest,counts=dict(counts),total=len(records),source_manifests=sources)
    write(directory/'pending.json',dict(updated_unix=time.time(),count=len(pending),records=pending,
                                      reason_counts=dict(Counter(x['reason'] for x in pending))))
    write(directory/'current.json',pointer)
    return dict(**pointer,pending=len(pending))


def bind_rows(full_rows,snapshot):
    available={(domain,row.get('episode_id',row.get('pair_id'))):(dataset,row)
               for dataset,row in full_rows for domain in ('RH20T' if 'pair_id' in row else 'H2R',)}
    selected=[];seen=set()
    for item in snapshot['records']:
        pair=(item['dataset'],item['episode']);assert pair not in seen;seen.add(pair)
        dataset,row=available[pair];assert item['split']==row['split']=='train'
        if item['dataset']=='RH20T':row.update({k:item[k] for k in ('feature_folder','labels','labels_sha256','eligible_origins')})
        row['_ready_pool_input']=item
        selected.append((dataset,row))
    assert len(selected)==snapshot['total']>=24
    return selected


class ReadyTrainingPool:
    def __init__(self,cfg,run,full_rows,checkpoint_state=None):
        self.cfg,self.run,self.full_rows=cfg,Path(run),full_rows
        self.policy=read(self.run/'ready_pool_policy.json');self.state=None;self.rows=full_rows
        self.strict=cfg.get('round20261105_full_cohort',False)
        self.enabled=self.policy.get('mode') in ('ready_first','full_cohort')
        if self.policy.get('mode')=='full_cohort':assert self.strict,'Full-cohort policy requires explicit round opt-in'
        if self.strict:
            from round_training_readiness import POOL_POLICY
            assert self.policy==POOL_POLICY,'The complete cohort must be verified and frozen before GPU startup'
        if not self.enabled:
            assert checkpoint_state is None,'Do not silently discard a resumed ready-pool sampling policy'
            return
        assert self.policy['block_on_missing_GPU_cache'] is False
        self.sources=source_hashes(cfg)
        chosen=checkpoint_state or read(self.run/'ready_pools/current.json')
        self.install(chosen)

    def install(self,pointer):
        path=Path(pointer['path']);assert path.resolve().is_relative_to((self.run/'ready_pools').resolve())
        assert sha(path)==pointer['sha256']
        snapshot=read(path);assert snapshot['source_manifests']==self.sources
        if self.strict:
            from round_training_readiness import POLICY
            assert snapshot.get('cohort_policy')==POLICY
            expected={('RH20T' if 'pair_id' in row else 'H2R',row.get('episode_id',row.get('pair_id'))) for _,row in self.full_rows}
            actual={(item['dataset'],item['episode']) for item in snapshot['records']}
            assert expected==actual and len(actual)==len(snapshot['records']),'The immutable pool must cover every eligible training row exactly once'
            locked=read(self.run/'full_cohort_lock.json')
            assert locked.get('pool_file_sha256')==pointer['sha256'],'Cannot switch full-cohort inputs on resume'
        self.rows=bind_rows(self.full_rows,snapshot)
        self.state={k:pointer[k] for k in ('path','sha256','counts','total','source_manifests')}

    def refresh(self,update,rank,dist):
        if self.strict:return False
        if not self.enabled or update%int(self.policy.get('refresh_every_updates',100)):return False
        pointer=read(self.run/'ready_pools/current.json') if rank==0 else None
        message=[pointer];dist.broadcast_object_list(message,src=0);pointer=message[0]
        if pointer['sha256']==self.state['sha256']:return False
        # An automatic refresh may add completed inputs, but not drop a prior pool.
        old={(r.get('episode_id',r.get('pair_id')),'RH20T' if 'pair_id' in r else 'H2R') for _,r in self.rows}
        self.install(pointer)
        new={(r.get('episode_id',r.get('pair_id')),'RH20T' if 'pair_id' in r else 'H2R') for _,r in self.rows}
        assert old<=new,'Pool shrink needs an explicit, verified transition'
        return True


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--watch',action='store_true');args=p.parse_args()
    cfg=read(args.config);run=Path(cfg['project_root'])/cfg['output_dir']
    import fcntl
    lock=(run/'ready_pool_publisher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        started=time.time()
        def progress(domain,n):
            write(run/'ready_pool_publisher_status.json',dict(phase='scanning_cached_inputs',pid=os.getpid(),domain=domain,checked=n,updated_unix=time.time(),GPU_used=False))
            if not args.watch:print(json.dumps(dict(domain=domain,checked=n)),flush=True)
        try:result=publish(cfg,run,progress)
        except RuntimeError as error:
            if not cfg.get('round20261105_full_cohort') or not args.watch:raise
            result=dict(full_cohort_ready=False,error=str(error),GPU_used=False)
        phase='waiting_for_complete_cohort' if result.get('full_cohort_ready') is False else 'watching_for_new_completed_inputs'
        write(run/'ready_pool_publisher_status.json',dict(phase=phase,pid=os.getpid(),updated_unix=time.time(),seconds=time.time()-started,GPU_used=False,**result))
        print(json.dumps(result),flush=True)
        if not args.watch or (run/'STOP_READY_POOL_PUBLISHER').exists():return
        time.sleep(300)


if __name__=='__main__':main()
