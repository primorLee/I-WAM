"""Batched, resumable frozen RH20T relation extraction; no optimizer entry point."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

import rh20t_alignment_adaptation as core
from progress_relation512_cache import extract, load_model


VERSION = 'rh20t_batched_regions_relations_v2'


def atomic_packet(path, value):
    temporary = path.with_name(path.name + '.partial')
    torch.save(value, temporary)
    temporary.replace(path)


def read_frames(source, samples, expected_frames, scratch_root):
    """Copy/hash once from CFS, then seek in the node-local temporary file."""
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='icl-rh20t-', dir=scratch_root) as temp:
        local = Path(temp) / ('video' + Path(source['path']).suffix)
        digest = hashlib.sha256()
        with open(source['path'], 'rb') as incoming, local.open('wb') as outgoing:
            while block := incoming.read(4 * 1024 * 1024):
                digest.update(block)
                outgoing.write(block)
        if digest.hexdigest() != source['sha256']:
            raise ValueError('Source video hash mismatch')
        copy_seconds = time.perf_counter() - start
        cap = cv2.VideoCapture(str(local))
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n != expected_frames:
                raise ValueError(f'Frame count mismatch: {n} != {expected_frames}')
            wanted = np.unique(np.rint(np.linspace(0, n-1, samples)).astype(int))
            frames = []
            for index in wanted:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f'Unreadable source frame {index}')
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
    return frames, wanted, n, dict(copy_and_hash=copy_seconds,
        decode=time.perf_counter()-start-copy_seconds)


def pack_regions(groups, metadata):
    packed = []
    for frame in groups:
        packed.append([dict(id=gid, box=box, shape=mask.shape,
            bits=np.packbits(mask.reshape(-1))) for gid, box, mask in frame])
    return dict(groups=packed, metadata=metadata)


def unpack_regions(packet):
    groups = []
    for frame in packet['groups']:
        groups.append([(r['id'], r['box'], np.unpackbits(r['bits'],
            count=int(np.prod(r['shape']))).reshape(r['shape']).astype(bool)) for r in frame])
    return groups, packet['metadata']


class BatchedRegions(core.Regions):
    def __init__(self,cfg,device):
        super().__init__(cfg,device)
        self.actor_only_allowed=bool(cfg.get('confirmed_input_policy'))

    @torch.inference_mode()
    def many(self, rgbs, side, detector_batch, sam_batch, progress=None):
        from torchvision.ops import nms
        policy = core.REGION_POLICY
        images = [Image.fromarray(rgb) for rgb in rgbs]
        records = [None] * len(images)
        groups = [[] for _ in images]
        metadata = [None] * len(images)
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        for offset in range(0, len(images), detector_batch):
            batch = images[offset:offset+detector_batch]
            prompts = [policy[side+'_prompt']+' '+policy['object_prompt']] * len(batch)
            inputs = self.dp(images=batch, text=prompts, padding=True, return_tensors='pt').to(self.device)
            output = self.detector(**inputs)
            found = self.dp.post_process_grounded_object_detection(output, inputs.input_ids,
                threshold=policy['detector_threshold'], text_threshold=policy['text_threshold'],
                target_sizes=[(image.height, image.width) for image in batch])
            for j, det in enumerate(found):
                index = offset+j
                w, h = images[index].size
                names = det.get('text_labels', det.get('labels'))
                boxes, scores = det['boxes'].float(), det['scores'].float()
                if not len(boxes):
                    metadata[index] = dict(reason='no_detection')
                    continue
                boxes[:, 0::2].clamp_(0, w)
                boxes[:, 1::2].clamp_(0, h)
                area = (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])
                ids = ((area > 16) & (area < .8*w*h)).nonzero().flatten()
                ids = ids[nms(boxes[ids], scores[ids], policy['nms_iou'])]
                candidates = [dict(name=str(names[int(i)]), box=boxes[i].tolist(),
                    score=float(scores[i]), effector=any(t in str(names[int(i)])
                    for t in ('hand', 'gripper', 'robot arm'))) for i in ids]
                candidates.sort(key=lambda r: (not r['effector'], -r['score']))
                candidates = candidates[:policy['max_objects']]
                if not any(r['effector'] for r in candidates) or (not self.actor_only_allowed and not any(not r['effector'] for r in candidates)):
                    metadata[index] = dict(reason='missing_effector_or_object', detections=candidates)
                else:
                    records[index] = candidates
            del inputs, output, found
            if progress:
                progress('detecting_batch', side=side, frame=min(offset+detector_batch, len(images)), total=len(images))
        torch.cuda.synchronize(self.device)
        detect_seconds = time.perf_counter()-start
        start = time.perf_counter()
        # SAM2's box interface forbids padding. Group by box count, keeping
        # exactly the same real boxes and source coordinates as the serial path.
        buckets = defaultdict(list)
        for i, value in enumerate(records):
            if value:
                buckets[len(value)].append(i)
        for indices in buckets.values():
            for offset in range(0, len(indices), sam_batch):
                batch_ids = indices[offset:offset+sam_batch]
                inputs = self.sp(images=[images[i] for i in batch_ids],
                    input_boxes=[[r['box'] for r in records[i]] for i in batch_ids],
                    return_tensors='pt').to(self.device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    output = self.sam(**inputs, multimask_output=False)
                masks_batch = self.sp.post_process_masks(output.pred_masks.float().cpu(), inputs['original_sizes'])
                for i, raw_masks in zip(batch_ids, masks_batch):
                    w, h = images[i].size
                    kept, frame_groups = [], []
                    for mask, rec in zip(raw_masks[:, 0].numpy().astype(bool), records[i]):
                        yy, xx = np.where(mask)
                        if len(xx) < 8 or len(xx) > .8*w*h:
                            continue
                        if any((mask & old[2]).sum()/max(1, (mask | old[2]).sum()) > .85 for old in frame_groups):
                            continue
                        frame_groups.append((len(frame_groups)+1,
                            np.array([xx.min(), yy.min(), xx.max()+1, yy.max()+1]), mask))
                        kept.append(rec)
                    if not any(r['effector'] for r in kept) or (not self.actor_only_allowed and not any(not r['effector'] for r in kept)):
                        metadata[i] = dict(reason='missing_regions_after_segmentation', detections=kept)
                    else:
                        groups[i] = frame_groups
                        metadata[i] = dict(detections=kept, region_annotation='automatic_noisy_spatial_regions')
                del inputs, output, masks_batch
                if progress:
                    progress('segmenting_batch', side=side,
                        frame=sum(bool(x) for x in groups), total=len(images))
        torch.cuda.synchronize(self.device)
        return groups, metadata, dict(detection=detect_seconds, segmentation=time.perf_counter()-start)


def prepare_relation(rgb, grouped, image_size):
    from relsgg.api import RelateAnything
    h, w = rgb.shape[:2]
    ids = torch.tensor([g[0] for g in grouped], dtype=torch.long)
    boxes = np.stack([g[1] for g in grouped]).astype(np.float32)
    masks = [g[2] for g in grouped]
    if any(mask.shape != (h, w) for mask in masks):
        raise ValueError('Object masks and RGB coordinates differ')
    image, _, _ = RelateAnything._to_chw(Image.fromarray(rgb), image_size)
    b = torch.tensor(boxes) / torch.tensor([w, h, w, h])
    boxes = torch.cat(((b[:, :2]+b[:, 2:])*.5, b[:, 2:]-b[:, :2]), -1)
    cov, fill = RelateAnything._rasterize(masks, np.stack([g[1] for g in grouped]).astype(np.float32), w, h)
    return image, boxes, cov[0], fill[0], ids


@torch.inference_mode()
def extract_many(model, rgbs, groups, cfg, device, batch_size, cpu_pool=None):
    results = [None] * len(rgbs)
    valid = [i for i, g in enumerate(groups) if len(g) >= 2]
    for offset in range(0, len(valid), batch_size):
        indices = valid[offset:offset+batch_size]
        if cpu_pool:
            futures = [cpu_pool.submit(prepare_relation, rgbs[i], groups[i], cfg['image_size']) for i in indices]
            prepared = [f.result() for f in futures]
        else:
            prepared = [prepare_relation(rgbs[i], groups[i], cfg['image_size']) for i in indices]
        counts = [len(x[4]) for x in prepared]
        width = max(counts)
        images = torch.cat([x[0] for x in prepared]).to(device)
        boxes = torch.zeros(len(indices), width, 4, device=device)
        cov = torch.zeros(len(indices), width, *prepared[0][2].shape[-2:], device=device)
        fill = torch.zeros(len(indices), width, device=device)
        for j, item in enumerate(prepared):
            n = counts[j]
            boxes[j, :n] = item[1].to(device)
            cov[j, :n] = item[2].to(device)
            fill[j, :n] = item[3].to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(images, boxes, box_counts=torch.tensor(counts, device=device),
                targets=None, cov=cov, fill=fill)
        for j, i in enumerate(indices):
            ids = prepared[j][4].to(device)
            sub, obj = output['sub_idx'][j], output['obj_idx'][j]
            mask = output['valid_mask'][j].bool() & (sub >= 0) & (obj >= 0) & (sub < len(ids)) & (obj < len(ids)) & (sub != obj)
            features = output['pair_features'][j, mask].float()
            if not len(features) or features.shape[-1] != 512 or not torch.isfinite(features).all():
                raise ValueError('Invalid batched 512-dimensional relation features')
            subjects, objects = ids[sub[mask]].cpu(), ids[obj[mask]].cpu()
            order = sorted(range(len(features)), key=lambda x: (int(subjects[x]), int(objects[x])))
            results[i] = dict(features=features[order].to(torch.float16).cpu(),
                subjects=subjects[order], objects=objects[order])
    return results


def load_verified(path, signature):
    receipt = path.with_suffix(path.suffix+'.json')
    if not path.exists() or not receipt.exists():
        return None
    rec = json.loads(receipt.read_text())
    if rec['signature'] != signature or rec['bytes'] != path.stat().st_size or rec['sha256'] != core.sha(path):
        raise ValueError('Intermediate cache verification failed: '+str(path))
    return torch.load(path, map_location='cpu', weights_only=False)


def save_verified(path, signature, value):
    atomic_packet(path, value)
    core.save_json(path.with_suffix(path.suffix+'.json'), dict(signature=signature,
        bytes=path.stat().st_size, sha256=core.sha(path)))


class Engine:
    def __init__(self, cfg, gpu):
        self.cfg, self.device = cfg, torch.device(f'cuda:{gpu}')
        torch.set_num_threads(cfg['cpu_threads'])
        cv2.setNumThreads(1)
        torch.cuda.set_device(self.device)
        torch.cuda.set_per_process_memory_fraction(cfg.get('fast_memory_fraction', .45), self.device)
        self.relation_cfg = json.loads(Path(cfg['relation_config']).read_text())
        self.model = load_model(self.relation_cfg, self.device)
        self.regions = BatchedRegions(cfg, self.device)
        self.io_pool = ThreadPoolExecutor(max_workers=2)
        self.prepare_pool = ThreadPoolExecutor(max_workers=cfg.get('prepare_threads', 2))
        self.detector_batch = cfg.get('detector_batch', 4)
        self.sam_batch = cfg.get('sam_batch', 4)
        self.relation_batch = cfg.get('relation_batch', 8)
        self.region_model_signature = core.digest({name: core.sha(Path(cfg['region_models'])/(name+'.json'))
            for name in ('grounding-dino-tiny', 'sam2.1-hiera-large')})

    def signature(self, row):
        return core.digest(dict(regions=core.REGION_POLICY, relation=self.relation_cfg['relation_sha256'],
            samples=self.cfg['source_samples_per_side'], minimum_frames=self.cfg['minimum_valid_frames'],
            confirmed_input_policy=self.cfg.get('confirmed_input_policy'),
            sources={s: row[s]['video']['sha256'] for s in core.SIDES}))

    @torch.inference_mode()
    def cache_one(self, row, status):
        cfg = self.cfg
        folder = Path(cfg['output'])/'features'/row['pair_id']
        folder.mkdir(parents=True, exist_ok=True)
        signature = self.signature(row)
        packet = dict(schema='rh20t_relation512_independent_clocks_v1', pair_id=row['pair_id'],
            split=row['split'], dedup_group=row['dedup_group'], task_id=row['task_id'], signature=signature,
            feature_width=512, relation_sha256=self.relation_cfg['relation_sha256'], region_policy=core.REGION_POLICY,
            cache_execution=dict(version=VERSION, detector_batch=self.detector_batch,
                sam_batch=self.sam_batch, relation_batch=self.relation_batch))
        intermediate = folder/'intermediate_v2'
        intermediate.mkdir(exist_ok=True)
        sides, futures, timings, tiles = {}, {}, {}, []
        start = time.perf_counter()
        for side in core.SIDES:
            side_sig = core.digest(dict(signature=signature, side=side, region_models=self.region_model_signature))
            saved = load_verified(intermediate/(side+'_features.pt'), side_sig)
            if saved is not None:
                sides[side] = saved
                timings[side] = dict(reused_features=True)
            else:
                futures[side] = self.io_pool.submit(read_frames, row[side]['video'],
                    cfg['source_samples_per_side'], row[side]['timing']['timestamp_count'],
                    cfg.get('scratch_root', tempfile.gettempdir()))
        for side in core.SIDES:
            side_sig = core.digest(dict(signature=signature, side=side, region_models=self.region_model_signature))
            if side in sides:
                packet[side] = sides[side]['packet']
                tiles += [Image.fromarray(x) for x in sides[side]['tiles']]
                continue
            rgbs, wanted, n, io_times = futures[side].result()
            status('regions', side=side, frame=0, total=len(rgbs))
            region_sig = core.digest(dict(source=row[side]['video']['sha256'], side=side,
                policy=core.REGION_POLICY, samples=wanted.tolist(), region_models=self.region_model_signature,
                confirmed_input_policy=cfg.get('confirmed_input_policy')))
            region_path = intermediate/(side+'_regions.pt')
            saved_regions = load_verified(region_path, region_sig)
            if saved_regions is not None:
                groups, metadata = unpack_regions(saved_regions)
                region_times = dict(reused_regions=True)
            else:
                groups, metadata, region_times = self.regions.many(rgbs, side,
                    self.detector_batch, self.sam_batch, status)
                propagation=None
                if cfg.get('confirmed_input_policy'):
                    from round_actor_propagation import propagate_actor
                    groups,metadata,propagation=propagate_actor(self,rgbs,groups,metadata)
                packed=pack_regions(groups,metadata)
                packed['source_indices']=np.asarray(wanted,dtype=np.int64)
                if propagation is not None:
                    packed.update(propagation_attempted=True,actor_propagation=propagation,
                                  frame_shape=list(rgbs[0].shape[:2]),confirmed_input_policy=cfg['confirmed_input_policy'])
                save_verified(region_path, region_sig, packed)
            valid_indices = [int(i) for i, g in zip(wanted, groups) if len(g) >= 2]
            records = [dict(source_frame=int(i), accepted=len(g)>=2, **m)
                for i, g, m in zip(wanted, groups, metadata)]
            core.save_json(folder/(side+'_regions.json'), dict(records=records))
            if len(valid_indices) < cfg['minimum_valid_frames'] and not cfg.get('confirmed_input_policy'):
                raise ValueError(f'{side}: only {len(valid_indices)}/{len(wanted)} valid frames')
            coverage = (valid_indices[-1]-valid_indices[0])/max(1, n-1) if valid_indices else 0.
            if coverage < cfg['minimum_time_coverage'] and not cfg.get('confirmed_input_policy'):
                raise ValueError(f'{side}: interval coverage {coverage:.3f}')
            status('encoding_relations_batch', side=side, frame=0, total=len(rgbs))
            torch.cuda.synchronize(self.device)
            t = time.perf_counter()
            features = extract_many(self.model, rgbs, groups, self.relation_cfg,
                self.device, self.relation_batch, self.prepare_pool)
            torch.cuda.synchronize(self.device)
            relation_seconds = time.perf_counter()-t
            values = [f['features'] for f in features if f is not None]
            accepted = [int(i) for i, f in zip(wanted, features) if f is not None]
            assert accepted == valid_indices
            packet[side] = dict(features=values, source_frames=np.array(accepted,dtype=np.int64), frame_count=n,
                source_video=row[side]['video'], source_interval_coverage=coverage,relation_missing=not bool(accepted))
            side_tiles = []
            for j in (0, len(wanted)//2, len(wanted)-1):
                canvas = Image.fromarray(rgbs[j])
                draw = ImageDraw.Draw(canvas)
                for g in groups[j]:
                    draw.rectangle(g[1].tolist(), outline='lime', width=2)
                tile = Image.new('RGB', (320, 204), '#101821')
                tile.paste(canvas.resize((320, 180)), (0, 24))
                ImageDraw.Draw(tile).text((3, 4), f'{side} {wanted[j]}/{n} | {len(groups[j])} regions', fill='white')
                tiles.append(tile)
                side_tiles.append(np.asarray(tile))
            save_verified(intermediate/(side+'_features.pt'), side_sig,
                dict(packet=packet[side], tiles=side_tiles))
            timings[side] = dict(**io_times, **region_times, relation_encoding=relation_seconds)
        sheet = Image.new('RGB', (960, 408))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i%3)*320, (i//3)*204))
        sheet.save(folder/'regions_overview.jpg', quality=90)
        path = folder/'features.pt'
        atomic_packet(path, packet)
        core.save_json(folder/'receipt.json', dict(pair_id=row['pair_id'], split=row['split'],
            signature=signature, bytes=path.stat().st_size, sha256=core.sha(path),
            frames={s: len(packet[s]['features']) for s in core.SIDES},
            source_hashes={s: row[s]['video']['sha256'] for s in core.SIDES},
            created_unix=time.time(), cache_execution=packet['cache_execution']))
        core.save_json(folder/'cache_timing_v2.json', dict(seconds=time.perf_counter()-start, stages=timings))
        return timings
