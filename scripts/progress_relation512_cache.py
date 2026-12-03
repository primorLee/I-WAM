"""Cache frozen upstream RelateAnything pair_features; never construct an optimizer."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import cv2
import h5py
import numpy as np
from PIL import Image
import torch

from progress_q_data import atomic_json, sha
from round20261105_holdouts import filter_holdouts


def load_model(cfg, device):
    # RelateAnything source tree (provides the relsgg package); IWAM_RELATE_ANYTHING_DIR overrides the config.
    sys.path.insert(0, os.environ.get('IWAM_RELATE_ANYTHING_DIR', cfg['upstream_source']))
    from relsgg.checkpoint import build_model_from_ckpt
    if sha(cfg['relation_checkpoint']) != cfg['relation_sha256']:
        raise ValueError('Relation checkpoint hash changed')
    ckpt = torch.load(cfg['relation_checkpoint'], map_location='cpu', weights_only=False)
    for key in ('model', 'ema_model'):
        if ckpt.get(key):
            ckpt[key] = {k.replace('backbone.model.model.layer.', 'backbone.model.layer.', 1): v
                         for k, v in ckpt[key].items()}
    model = build_model_from_ckpt(ckpt, strict=True).to(device).eval().requires_grad_(False)
    if model.backbone.d_model != 384 or model.config.d_model != 512:
        raise ValueError('Unexpected encoder dimensions')
    return model


def region_arrays(raw_masks, raw_ids, groups):
    masks = {int(oid): mask.astype(bool) for oid, mask in zip(raw_ids, raw_masks)}
    grouped = []
    for group in groups:
        members = [masks[int(i)] for i in group['members'] if int(i) in masks]
        if not members:
            continue
        mask = np.logical_or.reduce(members)
        yy, xx = np.where(mask)
        if not len(xx):
            continue
        grouped.append((int(group['id']), np.array([xx.min(), yy.min(), xx.max()+1, yy.max()+1]), mask))
    grouped.sort(key=lambda x: x[0])
    return grouped


@torch.inference_mode()
def extract(model, rgb, grouped, cfg, device):
    from relsgg.api import RelateAnything
    if len(grouped) < 2:
        return None
    h, w = rgb.shape[:2]
    ids = torch.tensor([g[0] for g in grouped], device=device, dtype=torch.long)
    boxes = np.stack([g[1] for g in grouped]).astype(np.float32)
    masks = [g[2] for g in grouped]
    if any(m.shape != (h, w) for m in masks):
        raise ValueError('Object masks and native RGB have different coordinates')
    image, _, _ = RelateAnything._to_chw(Image.fromarray(rgb), cfg['image_size'])
    b = torch.tensor(boxes, device=device) / torch.tensor([w, h, w, h], device=device)
    cxcywh = torch.cat(((b[:, :2]+b[:, 2:])*.5, b[:, 2:]-b[:, :2]), -1)[None]
    cov, fill = RelateAnything._rasterize(masks, boxes, w, h)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(image.to(device), cxcywh, box_counts=torch.tensor([len(ids)], device=device),
                    targets=None, cov=cov.to(device), fill=fill.to(device))
    sub, obj = out['sub_idx'][0], out['obj_idx'][0]
    valid = out['valid_mask'][0].bool() & (sub >= 0) & (obj >= 0) & (sub < len(ids)) & (obj < len(ids)) & (sub != obj)
    features = out['pair_features'][0, valid].float()
    if not len(features) or features.shape[-1] != 512 or not torch.isfinite(features).all():
        raise ValueError('Invalid 512-dimensional pair_features')
    subjects, objects = ids[sub[valid]], ids[obj[valid]]
    order = sorted(range(len(features)), key=lambda i: (int(subjects[i]), int(objects[i])))
    return {'features': features[order].to(torch.float16).cpu(),
            'subjects': subjects[order].cpu(), 'objects': objects[order].cpu()}


def cache_signature(cfg):
    values = {k: cfg[k] for k in ('relation_sha256', 'upstream_source_sha256', 'image_size', 'sample_fps_approx')}
    values['method'] = 'upstream_pair_features_with_grouped_SAM_masks_v1'
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def pack_side(frames):
    lengths = [len(x['features']) for x in frames]
    return dict(features=torch.cat([x['features'] for x in frames]) if frames else torch.empty(0,512,dtype=torch.float16),
                subjects=torch.cat([x['subjects'] for x in frames]) if frames else torch.empty(0,dtype=torch.long),
                objects=torch.cat([x['objects'] for x in frames]) if frames else torch.empty(0,dtype=torch.long),
                offsets=torch.tensor([0, *np.cumsum(lengths).tolist()], dtype=torch.long))


def run_episode(row, cfg, model, device):
    root = Path(cfg['annotation_root'])
    label_path = root/'data/h2r_q_independent_labels_v4'/row['episode_id']/'labels.json'
    labels = json.loads(label_path.read_text())
    if labels['episode'] != row['episode_id']:
        raise ValueError('Episode annotation mismatch')
    groups = labels['object_groups']
    metadata, archives, available, provenance = {}, {}, {}, {}
    try:
        for side in ('human', 'robot'):
            folder = root/'data/h2r_ram_dino_sam_q_batch_v1/episodes'/row['episode_id']/side
            metadata[side] = json.loads((folder/'source.json').read_text())
            if metadata[side]['frames'] != row['frames']:
                raise ValueError('Native source frame count differs from old annotation')
            mask_path = folder/'masks.zip'
            source_sha = sha(mask_path)
            receipt = json.loads((folder/'archive_receipt.json').read_text())
            if source_sha != receipt['sha256'] or source_sha != labels['geometry_hashes'][side]:
                raise ValueError('Mask archive integrity mismatch')
            archives[side] = zipfile.ZipFile(mask_path)
            available[side] = {int(Path(x).stem) for x in archives[side].namelist() if x.endswith('.npz')}
            provenance[side] = source_sha
        common = sorted(available['human'] & available['robot'])
        stride = max(1, round(row['estimated_source_fps']/cfg['sample_fps_approx']))
        desired = sorted(set(range(0, row['frames'], stride)) | {row['frames']-1})
        selected = sorted(set(min(common, key=lambda j: abs(j-i)) for i in desired)) if common else []
        if len(selected) < 8 and not cfg.get('retain_missing_relations'):
            raise ValueError('Too few frames with real object annotations')
        results = {'human': [], 'robot': []}; accepted = []; skipped = []
        with h5py.File(row['path'], 'r') as raw:
            for index in selected:
                frame_outputs = {}
                for side in ('human', 'robot'):
                    with np.load(io.BytesIO(archives[side].read(f'{index:06d}.npz')), allow_pickle=False) as z:
                        regions = region_arrays(z['masks'], z['obj_ids'], groups[side])
                    pixels = np.asarray(raw[f'cam_data/{side}_camera'][index])
                    if pixels.min() < 0 or pixels.max() > 255:
                        raise ValueError('Unexpected RGB range')
                    h, w = pixels.shape[:2]
                    target_size = (int(metadata[side]['width']), int(metadata[side]['height']))
                    if (w, h) != target_size:
                        # Existing SAM annotations were generated on the original full frame resized to 426x240.
                        pixels = cv2.resize(pixels.astype(np.uint8), target_size, interpolation=cv2.INTER_AREA)
                    rgb = np.ascontiguousarray(pixels.astype(np.uint8)[..., ::-1])
                    frame_outputs[side] = extract(model, rgb, regions, cfg, device)
                if any(value is None for value in frame_outputs.values()):
                    skipped.append(dict(frame=index, reason='fewer_than_two_visible_grouped_objects'))
                    continue
                accepted.append(index)
                for side in results:
                    results[side].append(frame_outputs[side])
        if len(accepted) < 8 and not cfg.get('retain_missing_relations'):
            raise ValueError('Too few valid paired relation frames')
        return {'schema': 'progress_relation512_v1', 'episode_id': row['episode_id'],
                'source_sha256': row['source_sha256'], 'source_indices': torch.tensor(accepted,dtype=torch.long),
                'source_frame_count': row['frames'], 'split': row['split'],
                'source_label_sha256': sha(label_path), 'mask_archive_sha256': provenance,
                'relation_checkpoint_sha256': cfg['relation_sha256'], 'signature': cache_signature(cfg),
                'feature_width': 512, 'subject_object_ids_are_view_local': True,
                'sampled_source_indices': selected, 'skipped_frames': skipped,
                'relation_missing':not bool(accepted), 'missing_relation_policy':'zero_token_no_supervision' if cfg.get('retain_missing_relations') else None,
                'human': pack_side(results['human']), 'robot': pack_side(results['robot'])}
    finally:
        for archive in archives.values():
            archive.close()


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True); p.add_argument('--device', type=int, required=True)
    p.add_argument('--shard', type=int, default=0); p.add_argument('--weights', default='1,2,2,2,2,2,2,2')
    p.add_argument('--limit', type=int)
    a = p.parse_args(); cfg = json.loads(Path(a.config).read_text())
    if cfg.get('training_enabled') is not False:
        raise ValueError('This is a cache-only job; training must remain disabled')
    cv2.setNumThreads(1); torch.set_num_threads(2); torch.cuda.set_device(a.device)
    device = torch.device('cuda', a.device)
    cache = Path(cfg['cache']); cache.mkdir(parents=True, exist_ok=True)
    lock = (cache/f'shard{a.shard}.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows = json.loads(Path(cfg['manifest']).read_text())['records']
    rows,holdout_audit = filter_holdouts(rows,stage='A/B/C_cache',source='H2R_relation512',audit_path=cache/'HOLDOUT_EXCLUSION.json')
    rows = sorted([r for r in rows if r['split'] in ('train', 'validation')], key=lambda r: r['episode_id'])
    weights = [int(x) for x in a.weights.split(',')]
    cycle = [i for i, w in enumerate(weights) for _ in range(w)]
    selected = [r for i, r in enumerate(rows) if cycle[i % len(cycle)] == a.shard]
    if a.limit:
        selected = selected[:a.limit]
    model = load_model(cfg, device)
    state = dict(phase='caching_relations', total=len(selected), completed=0, missing_annotations=[],
                 failures=[], device=a.device, train_started=False, started_unix=time.time())
    sig = cache_signature(cfg)
    for row in selected:
        path = cache/row['cache_name']; receipt = path.with_suffix('.json')
        label = Path(cfg['annotation_root'])/'data/h2r_q_independent_labels_v4'/row['episode_id']/'labels.json'
        if not label.is_file():
            state['missing_annotations'].append(row['episode_id'])
        else:
            try:
                if receipt.exists() and path.exists():
                    old = json.loads(receipt.read_text())
                    if old['signature'] == sig and old['sha256'] == sha(path):
                        state['completed'] += 1
                        continue
                packet = run_episode(row, cfg, model, device)
                temporary = path.with_name(path.name+'.tmp'); torch.save(packet, temporary); temporary.replace(path)
                atomic_json(receipt, dict(signature=sig, sha256=sha(path), source_sha256=row['source_sha256'],
                    episode_id=row['episode_id'], frames=len(packet['source_indices']), bytes=path.stat().st_size,
                    feature_width=512, human_pairs=len(packet['human']['features']), robot_pairs=len(packet['robot']['features']),
                    source_label_sha256=packet['source_label_sha256'], mask_archive_sha256=packet['mask_archive_sha256']))
                state['completed'] += 1
            except Exception as exc:
                state['failures'].append(dict(episode=row['episode_id'], error=repr(exc)))
        state.update(updated_unix=time.time(), episode=row['episode_id'])
        atomic_json(cache/f'status_shard{a.shard}.json', state)
        if state['completed'] % 10 == 0:
            print(json.dumps(state), flush=True)
    state['phase'] = 'complete' if not state['missing_annotations'] and not state['failures'] else 'partial_needs_annotation_check'
    atomic_json(cache/f'status_shard{a.shard}.json', state)
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
