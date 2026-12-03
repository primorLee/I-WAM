"""RH20T relation adapter: grouped split, frozen-feature cache, independent clocks.

The objective is self-supervised. Neither regions nor temporal correspondences
are claimed to be human annotations. H2R initialization is kept immutable.
"""
import argparse
from collections import Counter, OrderedDict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relation_progress_alignment_pilot import RelationTemporalAdapter, load_dtw, objective, sha, self_test
from train_relation_alignment_h2r_full import EpochSampler

SIDES = ('human', 'robot')
REGION_POLICY = dict(version='rh20t_preview_per_frame_v1', detector_threshold=.25,
    text_threshold=.20, nms_iou=.65, max_objects=8,
    object_prompt='cube . block . cup . mug . pen . pencil . pen holder . container . bottle . bowl . plate . cup rack .',
    masks='SAM2 per frame, automatic, no cross-video IDs', human_prompt='human hand .',
    robot_prompt='robot gripper . robot arm .', require_effector_and_object=True)


def save_json(path,value):
    # Supervisor and trainer may both publish coverage: temporary paths must differ.
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8');temp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare(cfg):
    out = Path(cfg['output']); out.mkdir(parents=True, exist_ok=True)
    destination = out/'manifest.json'
    if destination.exists():
        plan = json.loads(destination.read_text())
        assert plan['preparation_config_sha256'] == digest(cfg)
        print(json.dumps(plan['summary']), flush=True); return
    assert sha(cfg['initial_checkpoint']) == cfg['initial_checkpoint_sha256']
    cameras = json.loads(Path(cfg['official_camera_config']).read_text())
    excluded = {int(c['conf_num']): set(c['in_hand']) for c in cameras}
    preview = json.loads(Path(cfg['preview_manifest']).read_text())['selected']
    forced_ids = {r['pair_id']: r for r in preview}
    parent, hashes, candidates = {}, {}, []
    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]; k = parent[k]
        return k
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[max(a,b)] = min(a,b)
    total = 0
    with Path(cfg['catalog']).open() as stream:
        for line in stream:
            row = json.loads(line); total += 1; group = str(row['split_group']); find(group)
            # Deduplicate across every available view, before selecting tasks/views.
            for side in SIDES:
                for camera in row[side+'_cameras']:
                    h = camera.get('video', {}).get('sha256')
                    if h:
                        if h in hashes: union(group, hashes[h])
                        else: hashes[h] = group
            if int(row['task_id']) not in cfg['task_ids']: continue
            views = {}
            for side in SIDES:
                views[side] = {c['camera_id']: c for c in row[side+'_cameras']
                    if c.get('video', {}).get('bytes', 0) > 0
                    and c.get('timing', {}).get('gap_checked_positive_span')
                    and c['timing']['timestamp_count'] >= cfg['minimum_valid_frames']
                    and c['timing']['source_span_seconds'] >= 4
                    and c['camera_id'] not in excluded[int(row['cfg'])]}
            common = set(views['human']) & set(views['robot'])
            if not common: continue
            cam = (forced_ids[row['pair_id']]['camera_id'] if row['pair_id'] in forced_ids
                   else ('037522062165' if '037522062165' in common else sorted(common)[0]))
            if cam not in common: continue
            rec = {k:row[k] for k in ('dataset','cfg','pair_id','split_group','task_id','human_episode','robot_episode')}
            rec.update(camera_id=cam, human=views['human'][cam], robot=views['robot'][cam])
            candidates.append(rec)
    forced_groups = {find(str(r['split_group'])) for r in preview}
    for row in candidates:
        group = find(str(row['split_group'])); row['dedup_group'] = group
        row['split'] = 'validation' if group in forced_groups or int(digest([cfg['seed'],group])[:8],16)%5 == 0 else 'train'
        row['order_key'] = digest([cfg['seed'],row['pair_id']])
    selected, used = [], set()
    for row in sorted(candidates,key=lambda r:r['order_key']):
        if row['pair_id'] in forced_ids and row['dedup_group'] not in used:
            selected.append(row); used.add(row['dedup_group'])
    for split, limit in [('validation',cfg['max_validation_pairs']),('train',cfg['max_train_pairs'])]:
        buckets = {}
        for row in sorted(candidates,key=lambda r:r['order_key']):
            if row['split'] == split:
                buckets.setdefault((row['cfg'],row['task_id']), []).append(row)
        count = sum(r['split'] == split for r in selected)
        while count < limit and any(buckets.values()):
            for key in sorted(buckets):
                while buckets[key] and buckets[key][0]['dedup_group'] in used: buckets[key].pop(0)
                if buckets[key] and count < limit:
                    row = buckets[key].pop(0); selected.append(row); used.add(row['dedup_group']); count += 1
    # All selected views and connected original groups must be disjoint.
    a = {r['dedup_group'] for r in selected if r['split']=='train'}
    b = {r['dedup_group'] for r in selected if r['split']=='validation'}
    assert not a & b and not a & forced_groups
    htrain = {r[s]['video']['sha256'] for r in selected if r['split']=='train' for s in SIDES}
    hval = {r[s]['video']['sha256'] for r in selected if r['split']=='validation' for s in SIDES}
    assert not htrain & hval
    summary = dict(catalog_pairs=total, eligible_four_task_pairs=len(candidates),
        selected=dict(Counter(r['split'] for r in selected)),
        by_configuration=dict(Counter(str(r['cfg']) for r in selected)),
        by_task=dict(Counter(str(r['task_id']) for r in selected)),
        preview_pairs_held_out=sorted(set(forced_ids) & {r['pair_id'] for r in selected}),
        group_disjoint=True, video_hash_disjoint=True, selection_before_losses=True)
    assert summary['selected'].get('train',0) >= cfg['min_train_ready']
    save_json(destination, dict(records=selected,summary=summary,preparation_config_sha256=digest(cfg),
        catalog_sha256=sha(cfg['catalog']),created_unix=time.time(),region_policy=REGION_POLICY,
        annotations='episode-level task pairing only; no human/robot frame correspondence labels'))
    save_json(out/'config.json',cfg)
    print(json.dumps(summary),flush=True)


class Regions:
    def __init__(self,cfg,device):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Model, Sam2Processor
        root = Path(cfg['region_models']); self.device = device
        for name in ('grounding-dino-tiny','sam2.1-hiera-large'):
            receipt = json.loads((root/(name+'.json')).read_text())
            for rec in receipt['files']:
                assert sha(root/name/rec['path']) == rec['sha256']
        self.dp = AutoProcessor.from_pretrained(root/'grounding-dino-tiny',local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(root/'grounding-dino-tiny',local_files_only=True).to(device).eval().requires_grad_(False)
        self.sp = Sam2Processor.from_pretrained(root/'sam2.1-hiera-large',local_files_only=True)
        self.sam = Sam2Model.from_pretrained(root/'sam2.1-hiera-large',local_files_only=True).to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self,rgb,side):
        from PIL import Image
        from torchvision.ops import nms
        h,w = rgb.shape[:2]; image = Image.fromarray(rgb)
        inputs = self.dp(images=image,text=REGION_POLICY[side+'_prompt']+' '+REGION_POLICY['object_prompt'],return_tensors='pt').to(self.device)
        output = self.detector(**inputs)
        det = self.dp.post_process_grounded_object_detection(output,inputs.input_ids,
            threshold=REGION_POLICY['detector_threshold'],text_threshold=REGION_POLICY['text_threshold'],target_sizes=[(h,w)])[0]
        names = det.get('text_labels',det.get('labels')); boxes = det['boxes'].float(); scores = det['scores'].float()
        if not len(boxes): return [],{'reason':'no_detection'}
        boxes[:,0::2].clamp_(0,w); boxes[:,1::2].clamp_(0,h)
        area = (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
        ids = ((area>16)&(area<.8*w*h)).nonzero().flatten()
        ids = ids[nms(boxes[ids],scores[ids],REGION_POLICY['nms_iou'])]
        records = [dict(name=str(names[int(i)]),box=boxes[i].tolist(),score=float(scores[i]),
            effector=any(t in str(names[int(i)]) for t in ('hand','gripper','robot arm'))) for i in ids]
        records.sort(key=lambda r:(not r['effector'],-r['score'])); records = records[:REGION_POLICY['max_objects']]
        if not any(r['effector'] for r in records) or not any(not r['effector'] for r in records):
            return [],dict(reason='missing_effector_or_object',detections=records)
        inputs = self.sp(images=image,input_boxes=[[r['box'] for r in records]],return_tensors='pt').to(self.device)
        with torch.autocast('cuda',dtype=torch.bfloat16): output = self.sam(**inputs,multimask_output=False)
        masks = self.sp.post_process_masks(output.pred_masks.float().cpu(),inputs['original_sizes'])[0][:,0].numpy().astype(bool)
        groups, kept = [],[]
        for mask,rec in zip(masks,records):
            yy,xx = np.where(mask)
            if len(xx)<8 or len(xx)>.8*w*h: continue
            if any((mask&old[2]).sum()/max(1,(mask|old[2]).sum())>.85 for old in groups): continue
            groups.append((len(groups)+1,np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1]),mask)); kept.append(rec)
        if not any(r['effector'] for r in kept) or not any(not r['effector'] for r in kept):
            return [],dict(reason='missing_regions_after_segmentation',detections=kept)
        return groups,dict(detections=kept,region_annotation='automatic_noisy_spatial_regions')


@torch.inference_mode()
def cache_one(row,cfg,relation_cfg,model,regions,device,status):
    import cv2
    from PIL import Image,ImageDraw
    from progress_relation512_cache import extract
    folder = Path(cfg['output'])/'features'/row['pair_id']; folder.mkdir(parents=True,exist_ok=True)
    signature = digest(dict(regions=REGION_POLICY,relation=relation_cfg['relation_sha256'],
        samples=cfg['source_samples_per_side'],minimum_frames=cfg['minimum_valid_frames'],
        sources={s:row[s]['video']['sha256'] for s in SIDES}))
    packet = dict(schema='rh20t_relation512_independent_clocks_v1',pair_id=row['pair_id'],
        split=row['split'],dedup_group=row['dedup_group'],task_id=row['task_id'],signature=signature,
        feature_width=512,relation_sha256=relation_cfg['relation_sha256'],region_policy=REGION_POLICY)
    tiles = []
    for side in SIDES:
        source = row[side]['video']; assert sha(source['path']) == source['sha256']
        cap = cv2.VideoCapture(source['path']); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n >= cfg['minimum_valid_frames'] and n == row[side]['timing']['timestamp_count']
        wanted = np.unique(np.rint(np.linspace(0,n-1,cfg['source_samples_per_side'])).astype(int))
        values, accepted, records = [],[],[]
        for j,index in enumerate(wanted):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(index)); ok,bgr = cap.read()
            if not ok: raise ValueError(f'{side}: unreadable frame {index}')
            rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); groups,meta = regions(rgb,side)
            result = extract(model,rgb,groups,relation_cfg,device) if len(groups)>=2 else None
            records.append(dict(source_frame=int(index),accepted=result is not None,**meta))
            if result is not None:
                values.append(result['features']); accepted.append(int(index))
            if j in (0,len(wanted)//2,len(wanted)-1):
                canvas = Image.fromarray(rgb); draw = ImageDraw.Draw(canvas)
                for g in groups: draw.rectangle(g[1].tolist(),outline='lime',width=2)
                tile = Image.new('RGB',(320,204),'#101821'); tile.paste(canvas.resize((320,180)),(0,24))
                ImageDraw.Draw(tile).text((3,4),f'{side} {index}/{n} | {len(groups)} regions',fill='white'); tiles.append(tile)
            if j%8==0: status('extracting',pair_id=row['pair_id'],side=side,frame=j+1,total=len(wanted))
        cap.release()
        save_json(folder/(side+'_regions.json'),dict(records=records))
        if len(accepted) < cfg['minimum_valid_frames']:
            raise ValueError(f'{side}: only {len(accepted)}/{len(wanted)} valid frames')
        coverage = (accepted[-1]-accepted[0])/max(1,n-1)
        if coverage<cfg['minimum_time_coverage']: raise ValueError(f'{side}: interval coverage {coverage:.3f}')
        packet[side] = dict(features=values,source_frames=np.array(accepted),frame_count=n,
            source_video=source,source_interval_coverage=coverage)
    sheet = Image.new('RGB',(960,408))
    for i,tile in enumerate(tiles): sheet.paste(tile,((i%3)*320,(i//3)*204))
    sheet.save(folder/'regions_overview.jpg',quality=90)
    path = folder/'features.pt'; temporary = path.with_suffix('.partial')
    torch.save(packet,temporary); temporary.replace(path)
    save_json(folder/'receipt.json',dict(pair_id=row['pair_id'],split=row['split'],signature=signature,
        bytes=path.stat().st_size,sha256=sha(path),frames={s:len(packet[s]['features']) for s in SIDES},
        source_hashes={s:row[s]['video']['sha256'] for s in SIDES},created_unix=time.time()))


def cache_worker(cfg,gpu):
    import cv2
    from progress_relation512_cache import load_model
    out = Path(cfg['output']); workers = out/'workers'; workers.mkdir(exist_ok=True)
    lock = (workers/f'gpu{gpu}.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(cfg['cpu_threads']); cv2.setNumThreads(1)
    device = torch.device(f'cuda:{gpu}'); torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(cfg['cache_gpu_memory_limit_fraction'],device)
    state = dict(pid=os.getpid(),gpu=gpu,started_unix=time.time(),completed=0,failed=0)
    def status(phase,**kw):
        state.update(phase=phase,updated_unix=time.time(),**kw); save_json(workers/f'gpu{gpu}.json',state)
    status('loading_frozen_encoders')
    relation_cfg = json.loads(Path(cfg['relation_config']).read_text())
    model = load_model(relation_cfg,device); regions = Regions(cfg,device)
    rows = json.loads((out/'manifest.json').read_text())['records']
    # Validation is attempted first. GPU0 receives half the static job weight.
    slots = [1,2,3,4,5,6,7,0,1,2,3,4,5,6,7]
    mine = [r for i,r in enumerate(rows) if slots[i%len(slots)]==gpu]
    if cfg.get('cache_validation_first', False):
        # Keep GPU assignment unchanged while preventing the large training queue
        # from delaying all held-out feature preparation until the very end.
        mine.sort(key=lambda r: r['split'] != 'validation')
    for row in mine:
        folder = out/'features'/row['pair_id']; folder.mkdir(parents=True,exist_ok=True)
        receipt = folder/'receipt.json'; failure = folder/'failure.json'
        if receipt.exists() or failure.exists(): continue
        try:
            cache_one(row,cfg,relation_cfg,model,regions,device,status); state['completed']+=1
        except Exception as exc:
            save_json(failure,dict(pair_id=row['pair_id'],split=row['split'],error=repr(exc),time=time.time()))
            state['failed']+=1; traceback.print_exc()
            if isinstance(exc,torch.cuda.OutOfMemoryError): raise
        status('pair_finished',pair_id=row['pair_id'])
    status('complete')


class Corpus:
    def __init__(self,cfg,out):
        self.cfg,self.out = cfg,out
        rows = json.loads((out/'manifest.json').read_text())['records']
        self.rows = {r['pair_id']:dict(r,task=r['task_id']) for r in rows}
        self.expected = Counter(r['split'] for r in rows)
        self.ready,self.verified,self.memory = {},{},OrderedDict(); self.scan()

    def scan(self):
        failures = []; pending = Counter()
        for key,row in self.rows.items():
            if key in self.ready: continue
            folder = self.out/'features'/key; receipt = folder/'receipt.json'
            if receipt.exists():
                meta = json.loads(receipt.read_text()); path = folder/'features.pt'
                assert meta['pair_id']==key and meta['split']==row['split']
                assert meta['bytes']==path.stat().st_size and min(meta['frames'].values())>=self.cfg['minimum_valid_frames']
                assert meta['source_hashes']=={s:row[s]['video']['sha256'] for s in SIDES}
                self.ready[key] = meta
            elif (folder/'failure.json').exists(): failures.append(json.loads((folder/'failure.json').read_text()))
            else: pending[row['split']]+=1
        self.failures = failures; self.pending = pending
        save_json(self.out/'data_status.json',dict(expected=dict(self.expected),ready=dict(Counter(self.rows[k]['split'] for k in self.ready)),
            pending=dict(pending),failures=failures,updated_unix=time.time()))

    def keys(self,split): return sorted(k for k in self.ready if self.rows[k]['split']==split)

    def get(self,key):
        if key in self.memory:
            self.memory.move_to_end(key); return self.memory[key]
        path = self.out/'features'/key/'features.pt'
        if key not in self.verified: assert sha(path)==self.ready[key]['sha256']
        packet = torch.load(path,map_location='cpu',weights_only=False)
        assert packet['pair_id']==key and packet['split']==self.rows[key]['split']
        assert packet['schema']=='rh20t_relation512_independent_clocks_v1' and packet['feature_width']==512
        for side in SIDES:
            s = packet[side]; assert np.all(np.diff(s['source_frames'])>0)
            assert len(s['source_frames'])==len(s['features'])
            assert all(f.ndim==2 and f.shape[-1]==512 and len(f)>0 and torch.isfinite(f).all() for f in s['features'])
        self.verified[key] = self.ready[key]['sha256']; self.memory[key] = packet
        while len(self.memory)>self.cfg['memory_cache_episodes']: self.memory.popitem(last=False)
        return packet


def indices(length,count,rng=None):
    assert length>=count
    if rng is None: return np.rint(np.linspace(0,length-1,count)).astype(int)
    # Distinct frames, independently sampled on the two clocks; preserve endpoints.
    return np.r_[0,np.sort(rng.choice(np.arange(1,length-1),count-2,replace=False)),length-1]


def pack(items,side,index_lists,device):
    kmax = max(len(p[side]['features'][int(i)]) for p,inds in zip(items,index_lists) for i in inds)
    x = torch.zeros(len(items),len(index_lists[0]),kmax,512)
    mask = torch.zeros(x.shape[:-1],dtype=torch.bool); positions = []
    for b,(packet,inds) in enumerate(zip(items,index_lists)):
        s = packet[side]
        for t,i in enumerate(inds):
            f = s['features'][int(i)]; x[b,t,:len(f)] = f; mask[b,t,:len(f)] = True
        positions.append(s['source_frames'][inds]/max(1,s['frame_count']-1))
    return x.to(device),mask.to(device),torch.tensor(np.array(positions),device=device,dtype=torch.float32)


@torch.inference_mode()
def validate(model,corpus,keys,cfg,dtw,device):
    model.eval(); total = Counter()
    for offset in range(0,len(keys),cfg['microbatch_size']):
        items = [corpus.get(k) for k in keys[offset:offset+cfg['microbatch_size']]]
        packs = [pack(items,s,[indices(len(p[s]['features']),cfg['sample_frames']) for p in items],device) for s in SIDES]
        x,mx,px = packs[0]; y,my,py = packs[1]
        _,met = objective(model(x,mx),model(y,my),px,py,cfg,dtw)
        for k,v in met.items(): total[k]+=v*len(items)
    return {**{k:v/len(keys) for k,v in total.items()},'evaluated_pairs':len(keys)}


def extra_tests(cfg,dtw,device):
    result = self_test(cfg,dtw,device)
    rng = np.random.default_rng(37)
    item = {s:dict(features=[torch.randn(2,512) for _ in range(n)],source_frames=np.arange(n)*stride,
                    frame_count=n*stride) for s,n,stride in [('human',39,3),('robot',48,7)]}
    hs,rs = (indices(len(item[s]['features']),32,rng) for s in SIDES)
    x,mx,px = pack([item],'human',[hs],device); y,my,py = pack([item],'robot',[rs],device)
    assert len(np.unique(hs))==32 and len(np.unique(rs))==32
    assert np.allclose(px.cpu().numpy()[0],item['human']['source_frames'][hs]/116)
    assert np.allclose(py.cpu().numpy()[0],item['robot']['source_frames'][rs]/335)
    result.update(independent_side_positions=True,distinct_temporal_samples=True)
    net = RelationTemporalAdapter(cfg['hidden_dim']).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'])
    before = next(net.parameters()).detach().clone()
    loss,_ = objective(net(x,mx),net(y,my),px,py,cfg,dtw); loss.backward(); opt.step()
    assert not torch.equal(before,next(net.parameters()))
    result['actual_parameter_update'] = True
    return result


def train(cfg):
    stop_marker = Path(cfg['output'])/'DO_NOT_RESUME_ALIGNER_TRAINING.json'
    if stop_marker.exists():
        raise RuntimeError('Offline aligner training is disabled by a stop marker; use frozen inference only: '+str(stop_marker))
    out = Path(cfg['output']); lock = (out/'train.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'complete.json').exists(): return
    torch.set_num_threads(cfg['cpu_threads']); device = torch.device(cfg['device']); torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_memory_limit_fraction'],device)
    dtw = load_dtw(cfg['host_smooth_dtw']); save_json(out/'self_test.json',extra_tests(cfg,dtw,device))
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    corpus = Corpus(cfg,out); rng = np.random.default_rng(cfg['seed']); sampler = EpochSampler(corpus,rng)
    state = dict(pid=os.getpid(),phase='loading',step=cfg['base_step'],target_step=cfg['steps'],started_unix=time.time())
    model = RelationTemporalAdapter(cfg['hidden_dim']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    source_sha = sha(out/'manifest.json'); resume = (out/'latest.pt').exists()
    checkpoint_path = out/'latest.pt' if resume else Path(cfg['initial_checkpoint'])
    if not resume: assert sha(checkpoint_path)==cfg['initial_checkpoint_sha256']
    ckpt = torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model'],strict=True); optimizer.load_state_dict(ckpt['optimizer']); start = ckpt['step']
    initial_model = {k:v.detach().cpu().clone() for k,v in ckpt['model'].items()}
    if resume:
        previous_cfg = ckpt['config']
        changed = {k for k in set(previous_cfg)|set(cfg) if previous_cfg.get(k)!=cfg.get(k)}
        allowed = {'sampling_policy','require_full_coverage'}
        assert not changed or (changed<=allowed and cfg.get('sampling_policy')=='cycle_available_caches_prioritize_new_pairs_v1' and cfg.get('require_full_coverage') is False), 'Unexpected resume configuration change'
        assert ckpt['source_manifest_sha256']==source_sha
        if changed:
            save_json(out/'resume_sampling_change.json',dict(step=start,changed=sorted(changed),
                before={k:previous_cfg.get(k) for k in changed},after={k:cfg.get(k) for k in changed},
                optimizer_restored=True,learning_rate_schedule_unchanged=True,manifest_unchanged=True))
        rng.bit_generator.state = ckpt['numpy_rng_state']; torch.set_rng_state(ckpt['torch_rng_state'])
        torch.cuda.set_rng_state(ckpt['cuda_rng_state'],device); sampler.restore(ckpt['sampler']); fixed = ckpt['validation_fixed']
    else:
        assert start==cfg.get('initial_step',cfg['base_step'])
        assert len(corpus.keys('train'))>=cfg['min_train_ready']
        if cfg.get('fixed_validation'):
            fixed=cfg['fixed_validation']
            assert set(fixed)<=set(corpus.keys('validation'))
        else:
            assert corpus.pending.get('validation',0)==0
            fixed=corpus.keys('validation')
        assert len(fixed)>=cfg['min_validation_ready']
        if cfg.get('restore_initial_rng',False):
            rng.bit_generator.state=ckpt['numpy_rng_state'];torch.set_rng_state(ckpt['torch_rng_state'])
            torch.cuda.set_rng_state(ckpt['cuda_rng_state'],device)
        save_json(out/'initialization.json',dict(initial_checkpoint=str(checkpoint_path),sha256=cfg['initial_checkpoint_sha256'],
            checkpoint_step=start,optimizer_moments_restored=True,new_dataset_sampler=True,fixed_validation=fixed,
            validation_cache_hashes={k:corpus.ready[k]['sha256'] for k in fixed},config=cfg))
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(out/'tensorboard'),purge_step=start+1 if resume else None)
    writer.add_custom_scalars({cfg.get('chart_title','RH20T adaptation'):{
        'Training and fixed-validation objective':['Multiline',['train/loss','validation_fixed/loss']],
        'Cycle-return error (not a manual alignment error)':['Multiline',['train/cycle_return_mae','validation_fixed/cycle_return_mae']],
        'Relation-feature data coverage':['Multiline',['data/train_ready','data/train_visited','data/train_expected']]}})
    stopping = {'requested':False}
    def stop(*_): stopping['requested']=True
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    def log(phase,step,met):
        row = dict(phase=phase,step=step,adaptation_step=step-cfg['base_step'],wall_time=time.time(),**met)
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        for k,v in met.items():
            if isinstance(v,(int,float)): writer.add_scalar(phase+'/'+k,v,step)
        if phase!='train' or step%10==0: print(json.dumps(row),flush=True)
    def save(step,name='latest.pt'):
        payload = dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,config=cfg,
            source_manifest_sha256=source_sha,numpy_rng_state=rng.bit_generator.state,
            torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(device),
            sampler=sampler.state(),validation_fixed=fixed,verified_cache_hashes=corpus.verified)
        temp = out/(name+'.tmp'); torch.save(payload,temp); temp.replace(out/name); writer.flush()
        save_json(out/'coverage.json',dict(step=step,visited=len(sampler.visits),visits=dict(sampler.visits),epochs=sampler.history))
    best = json.loads((out/'best.json').read_text()) if (out/'best.json').exists() else None
    def keep_best(step,metrics):
        nonlocal best
        if best is None or metrics['loss']<best['metrics']['loss']:
            save(step,'best.pt')
            best=dict(step=step,metrics=metrics,criterion='fixed RH20T self-supervised objective, not semantic alignment accuracy',
                      checkpoint_sha256=sha(out/'best.pt'))
            save_json(out/'best.json',best)
    if not resume:
        baseline = validate(model,corpus,fixed,cfg,dtw,device); log('validation_fixed',start,baseline)
        save_json(out/'baseline.json',dict(step=start,validation_fixed=fixed,metrics=baseline)); save(start); keep_best(start,baseline)
    for step in range(start+1,cfg['steps']+1):
        keys=sampler.take(cfg['batch_size'])
        while keys is None:
            if state['phase']!='waiting_for_new_features':save(step-1)
            state.update(phase='waiting_for_new_features',step=step-1,updated_unix=time.time(),
                batch_size=cfg['batch_size'],train_ready=len(corpus.keys('train')),
                train_expected=corpus.expected['train'],train_visited=len(sampler.visits),pending=dict(corpus.pending))
            save_json(out/'status.json',state)
            if stopping['requested']:
                save(step-1);state.update(phase='stopped_at_saved_step');save_json(out/'status.json',state);writer.close();return
            time.sleep(cfg.get('feature_poll_seconds',15));keys=sampler.take(cfg['batch_size'])
        began=time.monotonic();model.train();optimizer.zero_grad(set_to_none=True)
        fraction=min(1.0,max(0.0,(step-cfg.get('lr_schedule_base_step',cfg['base_step']))/cfg.get('lr_schedule_steps',cfg['additional_steps'])))
        lr = cfg['min_learning_rate']+(cfg['learning_rate']-cfg['min_learning_rate'])*(1+math.cos(math.pi*fraction))/2
        for group in optimizer.param_groups: group['lr']=lr
        total = Counter()
        for offset in range(0,len(keys),cfg['microbatch_size']):
            part = keys[offset:offset+cfg['microbatch_size']]; items = [corpus.get(k) for k in part]
            hx = [indices(len(p['human']['features']),cfg['sample_frames'],rng) for p in items]
            rx = [indices(len(p['robot']['features']),cfg['sample_frames'],rng) for p in items]
            x,mx,px = pack(items,'human',hx,device); y,my,py = pack(items,'robot',rx,device)
            loss,met = objective(model(x,mx),model(y,my),px,py,cfg,dtw)
            if not torch.isfinite(loss): raise FloatingPointError(f'Non-finite loss at step {step}')
            weight = len(part)/len(keys); (loss*weight).backward()
            for k,v in met.items(): total[k]+=v*weight
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),3.0)
        if not torch.isfinite(norm): raise FloatingPointError(f'Non-finite gradient at {step}')
        optimizer.step()
        met = dict(total,learning_rate=lr,grad_norm=float(norm),seconds=time.monotonic()-began,
                   epoch_fraction=sampler.epoch+sampler.cursor/max(1,len(sampler.order)),
                   batch_size=len(keys),microbatch_size=cfg['microbatch_size'],
                   peak_memory_gib=torch.cuda.max_memory_allocated(device)/(1024**3))
        log('train',step,met)
        state.update(phase='training',step=step,updated_unix=time.time(),**met)
        if step==start+1:
            delta = sum(float((v.detach().cpu()-initial_model[k]).square().sum()) for k,v in model.state_dict().items())**.5
            assert delta>0
            save_json(out/'first_update.json',dict(step=step,parameter_l2_change=delta,grad_norm=float(norm),frozen_encoder=True,
                batch_size=len(keys),microbatch_size=cfg['microbatch_size'],peak_memory_gib=met['peak_memory_gib']))
            save(step)
        if step%10==0 or step==start+1:
            log('data',step,dict(train_ready=len(corpus.keys('train')),train_expected=corpus.expected['train'],train_visited=len(sampler.visits)))
        save_json(out/'status.json',state)
        if step%cfg['validation_interval']==0:
            metrics=validate(model,corpus,fixed,cfg,dtw,device)
            log('validation_fixed',step,metrics);keep_best(step,metrics)
        if step%cfg['checkpoint_interval']==0 or stopping['requested']: save(step)
        if stopping['requested']:
            state.update(phase='stopped_at_saved_step',updated_unix=time.time()); save_json(out/'status.json',state); writer.close(); return
    corpus.scan();save(cfg['steps'])
    if cfg.get('require_full_coverage',False):
        assert corpus.pending.get('train',0)==0 and set(corpus.keys('train'))<=set(sampler.visits), 'Budget exhausted without full usable training coverage'
        while corpus.pending.get('validation',0):
            state.update(phase='budget_finished_waiting_validation_features',step=cfg['steps'],updated_unix=time.time(),pending=dict(corpus.pending))
            save_json(out/'status.json',state)
            if stopping['requested']:
                state.update(phase='stopped_at_saved_step');save_json(out/'status.json',state);writer.close();return
            time.sleep(cfg.get('feature_poll_seconds',15));corpus.scan()
        log('validation_all_available',cfg['steps'],validate(model,corpus,corpus.keys('validation'),cfg,dtw,device))
    state.update(phase='complete',finished_unix=time.time(),additional_updates=cfg['additional_steps'],
        train_ready=len(corpus.keys('train')),train_expected=corpus.expected['train'],train_visited=len(sampler.visits),
        validation_pairs=len(fixed),cache_failures=len(corpus.failures),pending_cache_pairs=sum(corpus.pending.values()),
        checkpoint_sha256=sha(out/'latest.pt'))
    save_json(out/'status.json',state); save_json(out/'complete.json',state); writer.close()


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--config',required=True)
    parser.add_argument('--mode',required=True,choices=['prepare','cache','train','test']); parser.add_argument('--gpu',type=int,default=7)
    args = parser.parse_args(); cfg = json.loads(Path(args.config).read_text())
    assert cfg['steps']==cfg['base_step']+cfg['additional_steps'] and cfg['additional_steps']>0
    if args.mode=='prepare': prepare(cfg)
    elif args.mode=='cache': cache_worker(cfg,args.gpu)
    elif args.mode=='train': train(cfg)
    else:
        torch.set_num_threads(2); device = torch.device(cfg['device']); torch.cuda.set_device(device)
        result = extra_tests(cfg,load_dtw(cfg['host_smooth_dtw']),device)
        save_json(Path(cfg['output'])/'self_test.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__': main()
