"""Nine tracked demonstration frames for the 2026-11-05 C10 experiments.

The global relation/token inputs are never modified.  Only this separate RGB
branch masks the actor.  Source descriptors are lazy so a prefetched sample
uses the *current optimizer update*, rather than the update at prefetch time.
Robot demonstration pixels are an explicitly training-only Stage A teacher.
"""
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import cv2
import h5py
import numpy as np
import torch


class UnknownActor(ValueError):
    """Detection/tracking did not establish actor presence or absence."""


class MissingLocalRGB(ValueError):
    """A real source image or tracked mask required by the recipe is missing."""


def curriculum_state(update, cfg, *, validation=False, stage='A'):
    """Updates 1..1500 transition from 10:1/partial to 0:1/full masking."""
    enabled = bool(cfg.get('local_rgb_enabled', False))
    curriculum = bool(cfg.get('local_rgb_curriculum_enabled', True))
    if not enabled:
        return dict(enabled=False, robot_probability=0., mask_fraction=1.)
    if validation or stage != 'A' or not curriculum:
        return dict(enabled=True, robot_probability=0., mask_fraction=1.)
    duration = int(cfg.get('local_rgb_curriculum_updates', 1500))
    if duration != 1500:
        raise ValueError('The locked Stage A curriculum lasts exactly 1500 updates')
    initial_mask = float(cfg.get('local_rgb_initial_mask_fraction', .1))
    if not 0 < initial_mask < 1:
        raise ValueError('Initial actor masking must cover a proper, nonempty part')
    phase = min(1., max(0., (int(update)-1)/(duration-1)))
    ratio = 10.*(1.-phase)
    return dict(enabled=True, robot_probability=ratio/(1.+ratio),
                mask_fraction=initial_mask+(1.-initial_mask)*phase)


def _source_draw(sample, cfg, update):
    # No process-dependent hash or mutable RNG: resume/prefetch/order independent.
    fields = (cfg.get('seed', 0), update, sample.get('episode'), sample.get('start'),
              sample.get('demo_episode', sample.get('_info', {}).get('demo')))
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64


@lru_cache(maxsize=2048)
def _verified(path, expected, size, mtime_ns):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise MissingLocalRGB('Local RGB asset SHA256 mismatch: '+path)
    return path


def verified_path(path, expected):
    path = Path(path)
    if not path.is_file():
        raise MissingLocalRGB('Missing local RGB asset: '+str(path))
    if not isinstance(expected, str) or len(expected) != 64:
        raise MissingLocalRGB('Missing SHA256 for local RGB asset: '+str(path))
    stat = path.stat()
    return Path(_verified(str(path), expected, stat.st_size, stat.st_mtime_ns))


def h2r_sources(row, annotation_base, labels, start):
    """Describe real HDF5/restored RGB and the corresponding tracked archives."""
    result = {}
    for side in ('human', 'robot'):
        restored = row.get(side+'_rgb')
        if restored and int(restored['frames']) != int(row['frames']):
            raise MissingLocalRGB('Restored '+side+' RGB no longer has native frame identities')
        rgb = (dict(kind='video', path=restored['path'], sha256=restored['sha256'])
               if restored else dict(kind='hdf5', path=row['path'],
                                     sha256=row['source_sha256'], camera=side+'_camera'))
        folder = (Path(annotation_base)/'data/h2r_ram_dino_sam_q_batch_v1/episodes'
                  /row['episode_id']/side)
        result[side] = dict(rgb=rgb, masks=dict(kind='h2r_zip', path=str(folder/'masks.zip'),
            sha256=labels['geometry_hashes'][side], groups=labels['object_groups'][side]),
            frame_count=int(row['frames']), sync_center_frame=float(start),
            timebase=dict(fps=float(row['estimated_source_fps'])))
    return result


def rh20t_sources(row, packet, clocks, human_seconds, robot_seconds):
    result = {}
    for side, seconds in (('human', human_seconds), ('robot', robot_seconds)):
        folder = Path(row['feature_folder'])/'intermediate_v2'
        path = folder/(side+'_regions.pt')
        receipt = path.with_suffix('.pt.json')
        if not receipt.is_file():
            raise MissingLocalRGB('Missing RH20T tracked-mask receipt: '+str(receipt))
        sha = json.loads(receipt.read_text())['sha256']
        clock = np.asarray(clocks[side], dtype=np.float64)
        result[side] = dict(rgb=dict(kind='video', **row[side]['video']),
            masks=dict(kind='rh20t_packed', path=str(path), sha256=sha,
                       frame_count=int(packet[side]['frame_count'])),
            frame_count=len(clock), sync_center_frame=float(np.argmin(abs(clock-seconds))),
            timebase=dict(timestamps=clock.tolist()))
    return result


@lru_cache(maxsize=128)
def _packed_masks(path, sha):
    verified_path(path, sha)
    return torch.load(path, map_location='cpu', weights_only=False)


def _rh20t_frame_map(masks,pack):
    raw=pack.get('source_indices')
    if raw is not None and (np.asarray(raw).ndim!=1 or not np.issubdtype(np.asarray(raw).dtype,np.integer)):
        raise MissingLocalRGB('RH20T source frame identities must be integer indices')
    frames=(list(map(int,raw)) if raw is not None else
            np.unique(np.rint(np.linspace(0,masks['frame_count']-1,len(pack['groups']))).astype(int)).tolist())
    if (len(frames)!=len(pack['groups']) or len(pack['metadata'])!=len(frames)
            or any(b<=a for a,b in zip(frames,frames[1:]))
            or (frames and (frames[0]<0 or frames[-1]>=masks['frame_count']))):
        raise MissingLocalRGB('RH20T region sampling has duplicate or missing frame identities')
    return {frame:i for i,frame in enumerate(frames)}


def available_mask_frames(source):
    masks = source['masks']
    path = verified_path(masks['path'], masks['sha256'])
    if masks['kind'] == 'h2r_zip':
        with zipfile.ZipFile(path) as archive:
            frames = sorted(int(Path(name).stem) for name in archive.namelist()
                            if name.endswith('.npz') and Path(name).stem.isdigit())
    elif masks['kind'] == 'rh20t_packed':
        pack = _packed_masks(str(path), masks['sha256'])
        # This is the exact sampling rule used by rh20t_cache_fast, not guessed
        # correspondences to another video's frame indices.
        mapping=_rh20t_frame_map(masks,pack)
        frames=[]
        for frame,i in mapping.items():
            groups=pack['groups'][i];records=pack['metadata'][i].get('detections',[])
            # Failed detections remain in the source packet, but provide no
            # actor/object masks and cannot become local RGB conditioning.
            if (groups and len(groups)==len(records)
                    and any(r.get('effector',False) for r in records)):
                frames.append(frame)
    else:
        raise ValueError('Unknown tracked local RGB mask format')
    if len(frames) < 9 and not source.get('confirmed_input_policy'):
        raise MissingLocalRGB('Local RGB needs 9 real tracked frames; found '+str(len(frames)))
    if frames and (frames[0] < 0 or frames[-1] >= int(source['frame_count'])):
        raise MissingLocalRGB('Tracked local RGB frame is outside its own source')
    return frames


def local_frame_indices(available, center):
    """Nine consecutive *tracked* source frames closest to the progress center.

    Sparse archives do not supply dense 24 Hz masks. We keep their real indices
    and report the resulting span instead of attaching a nearby mask to a
    different video frame or manufacturing tracking coverage.
    """
    frames = np.asarray(available, dtype=np.int64)
    if len(frames) < 9 or np.any(np.diff(frames) <= 0) or not math.isfinite(center):
        raise MissingLocalRGB('Nine distinct, ordered tracked frames are required')
    middle = int(np.argmin(abs(frames-center)))
    begin = min(max(0, middle-4), len(frames)-9)
    return frames[begin:begin+9].tolist()


def _frame_masks(source, indices):
    masks = source['masks']
    actor, objects = [], []
    if masks['kind'] == 'h2r_zip':
        groups = masks['groups']
        actors = {int(group['id']) for group in groups if group['role'] == 'effector'}
        if not actors:
            raise MissingLocalRGB('Local RGB needs an actor role annotation')
        with zipfile.ZipFile(masks['path']) as archive:
            for index in indices:
                with np.load(io.BytesIO(archive.read(f'{index:06d}.npz')), allow_pickle=False) as z:
                    by_id = {int(oid): mask.astype(bool) for oid, mask in zip(z['obj_ids'], z['masks'])}
                regions = []
                for group in groups:
                    members = [by_id[int(member)] for member in group['members'] if int(member) in by_id]
                    if not members and group['role']!='effector' and source.get('confirmed_input_policy'):continue
                    if not members:
                        raise MissingLocalRGB(f'Tracked mask for group {group["id"]} unknown at frame {index}')
                    regions.append((int(group['id']), np.logical_or.reduce(members)))
                eff = [mask for oid, mask in regions if oid in actors]
                obj = [mask for oid, mask in regions if oid not in actors]
                # A supplied, empty tracked mask is a known absence. A missing
                # group above is unknown and must never become a fabricated zero.
                actor.append(np.logical_or.reduce(eff))
                objects.append(np.logical_or.reduce(obj) if obj else np.zeros_like(actor[-1]))
    else:
        pack = _packed_masks(masks['path'], masks['sha256'])
        # Keep indices into the original packet. Removing failed frames must
        # not renumber the surviving masks or attach one to different pixels.
        lookup = _rh20t_frame_map(masks,pack)
        for index in indices:
            j = lookup[index]
            gs, records = pack['groups'][j], pack['metadata'][j]['detections']
            if not gs and records:raise UnknownActor(f'No actor mask at source frame {index}')
            if len(gs) != len(records):
                raise MissingLocalRGB('RH20T mask roles no longer match cached groups')
            decoded = [np.unpackbits(group['bits'], count=int(np.prod(group['shape'])))
                       .reshape(group['shape']).astype(bool) for group in gs]
            eff = [mask for mask, rec in zip(decoded, records) if rec['effector']]
            obj = [mask for mask, rec in zip(decoded, records) if not rec['effector']]
            if not eff:
                proof=pack['metadata'][j].get('actor_absence_proof',{})
                if (proof.get('source_frame')==index and proof.get('source_video_sha256')==source['rgb']['sha256']
                        and proof.get('method') in ('source_visual_review','sam2_object_presence')
                        and pack.get('frame_shape')):
                    eff=[np.zeros(pack['frame_shape'],dtype=bool)]
                else:raise UnknownActor(f'RH20T actor state unknown at tracked frame {index}')
            actor.append(np.logical_or.reduce(eff))
            objects.append(np.logical_or.reduce(obj) if obj else np.zeros_like(actor[-1]))
    return actor, objects


def read_source_rgb(source, indices, width, height):
    rgb = source['rgb']
    path = verified_path(rgb['path'], rgb['sha256'])
    if rgb['kind'] == 'video':
        from qc_cached512_data import read_video
        return read_video(path, indices, width, height)
    if rgb['kind'] != 'hdf5':
        raise ValueError('Unsupported local RGB source')
    with h5py.File(path, 'r') as handle:
        key = 'cam_data/'+rgb['camera']
        if key not in handle:
            raise MissingLocalRGB(f'Missing H2R source camera: {path}:{key}')
        if 'frame_count' in source and len(handle[key]) != int(source['frame_count']):
            raise MissingLocalRGB('H2R RGB frame count differs from its paired tracked source')
        pixels = {}
        for index in sorted(set(indices)):
            bgr = np.asarray(handle[key][index])
            if bgr.ndim != 3 or bgr.shape[-1] != 3 or bgr.min() < 0 or bgr.max() > 255:
                raise MissingLocalRGB('Invalid source RGB pixels')
            pixels[index] = cv2.cvtColor(cv2.resize(bgr.astype(np.uint8), (width, height)),
                                        cv2.COLOR_BGR2RGB)
    return np.stack([pixels[index] for index in indices])


def mask_actor_preserve_objects(rgb, actor, objects, fraction=1.):
    """Mask a deterministic interior subset, expanding to actor minus objects."""
    if not 0 < fraction <= 1 or rgb.dtype != np.uint8 or rgb.shape[-1] != 3:
        raise ValueError('Expected uint8 local RGB and a positive masking fraction')
    if len(actor) != len(rgb) or len(objects) != len(rgb):
        raise ValueError('Every local RGB frame needs its own tracked masks')
    effective = []
    for eff, obj in zip(actor, objects):
        if eff.shape != obj.shape or eff.ndim != 2:
            raise ValueError('Actor and object tracking coordinates differ')
        # Subtract before resizing, then subtract once more after nearest resize.
        # This prevents actor/object overlap from being erased by the curriculum.
        h, w = rgb.shape[1:3]
        eff = cv2.resize(eff.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        obj = cv2.resize(obj.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        mask = eff & ~obj
        if fraction < 1 and mask.any():
            distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
            candidates = np.flatnonzero(mask)
            count = max(1, int(math.ceil(len(candidates)*fraction)))
            order = np.argsort(-distance.flat[candidates], kind='stable')
            partial = np.zeros_like(mask)
            partial.flat[candidates[order[:count]]] = True
            mask = partial
        effective.append(mask)
    effective = np.stack(effective)
    masked = rgb.copy()
    masked[effective] = 0
    return masked, effective


def confirmed_local_window(source,center):
    """Keep verified masks, use window-local replacements, or mark local input missing."""
    if source.get('alignment_missing'):
        return None,dict(reason='demonstration_alignment_unknown',replacement_count=0)
    mask=source['masks'];verified_path(mask['path'],mask['sha256'])
    if mask['kind']=='h2r_zip':
        with zipfile.ZipFile(mask['path']) as archive:
            available=sorted(int(Path(n).stem) for n in archive.namelist() if n.endswith('.npz'))
        propagated=True
    else:
        pack=_packed_masks(mask['path'],mask['sha256'])
        available=list(_rh20t_frame_map(mask,pack));propagated=bool(pack.get('propagation_attempted'))
        # Existing successful sparse inputs already meet the per-frame rule.
        known=available_mask_frames(source)
        if len(known)>=9:
            proposed=local_frame_indices(known,center)
            try:
                actors,_=_frame_masks(source,proposed)
                if all(a.any() for a in actors):return proposed,dict(replacement_count=0,propagation_attempted=propagated)
            except UnknownActor:pass
    if not available:return None,dict(reason='no_tracked_source_frames',replacement_count=0)
    if len(available)>=9:requested=local_frame_indices(available,center)
    else:requested=available+[available[-1]]*(9-len(available))
    valid=[]
    for frame in sorted(set(requested)):
        try:
            actors,_=_frame_masks(source,[frame])
        except UnknownActor:continue
        if actors[0].any():valid.append(frame)
        elif mask['kind']=='rh20t_packed':
            meta=pack['metadata'][_rh20t_frame_map(mask,pack)[frame]]
            proof=meta.get('actor_absence_proof',{})
            if proof.get('source_frame')==frame and proof.get('source_video_sha256')==source['rgb']['sha256'] and proof.get('method') in ('source_visual_review','sam2_object_presence'):valid.append(frame)
    if len(valid)<len(set(requested)) and not propagated:
        raise MissingLocalRGB('SAM2 propagation must be attempted before local-frame replacement')
    if not valid:return None,dict(reason='no_known_actor_state_in_window_after_propagation',replacement_count=0,propagation_attempted=propagated)
    actual=[frame if frame in valid else min(valid,key=lambda j:(abs(j-frame),j)) for frame in requested]
    return actual,dict(requested_frame_indices=requested,replacement_count=sum(a!=b for a,b in zip(actual,requested)),propagation_attempted=propagated)


def prepare_local_rgb(sample, cfg, update, *, validation=False, stage='A', estimated_progress=None):
    state = curriculum_state(update, cfg, validation=validation, stage=stage)
    if not state['enabled']:
        return None, dict(state, source='disabled')
    source_side = 'robot' if _source_draw(sample, cfg, update) < state['robot_probability'] else 'human'
    if (validation or stage != 'A') and source_side != 'human':
        raise AssertionError('Robot teacher pixels may only enter Stage A training')
    try:
        source = sample['local_rgb_sources'][source_side]
    except KeyError as error:
        raise MissingLocalRGB('No verified local RGB descriptor for '+source_side) from error
    if stage != 'A':
        if estimated_progress is None:
            raise ValueError('Stage C/inference local RGB requires Q-estimated progress')
        progress = float(torch.as_tensor(estimated_progress).detach().cpu().reshape(()))
        if not math.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError('Q-estimated progress must be finite and in [0,1]')
        center = progress*(int(source['frame_count'])-1)
        progress_source = 'Q_estimated'
    else:
        center = float(source['sync_center_frame'])
        progress_source = 'paired_sync_current_observation'
    source=dict(source,confirmed_input_policy=bool(cfg.get('confirmed_input_policy')))
    if cfg.get('confirmed_input_policy'):
        frames, extra = confirmed_local_window(source,center)
        if frames is None:
            audit=dict(state,source=source_side,missing=True,missing_marker='local_rgb_missing',
                frame_indices=[],center_frame=center,progress_source=progress_source,
                source_sha256=source['rgb']['sha256'],mask_sha256=source['masks']['sha256'],**extra)
            sample['local_rgb_audit']=audit
            return None,audit
    else:
        frames=local_frame_indices(available_mask_frames(source),center);extra={}
    raw = read_source_rgb(source, frames, int(cfg['width']), int(cfg['height']))
    actor, objects = _frame_masks(source, frames)
    masked, effective = mask_actor_preserve_objects(raw, actor, objects, state['mask_fraction'])
    audit = dict(state, source=source_side, frame_indices=frames, center_frame=center,
        progress_source=progress_source, masked_pixel_fraction=float(effective.mean()),
        source_sha256=source['rgb']['sha256'], mask_sha256=source['masks']['sha256'],
        tracking_sampling='nine_nearest_real_tracked_frames', global_demo_unmodified=True,
        robot_teacher_training_only=True,missing=False,**extra)
    if 'fps' in source.get('timebase', {}):
        audit['source_span_seconds'] = (frames[-1]-frames[0])/source['timebase']['fps']
    elif 'timestamps' in source.get('timebase', {}):
        times = source['timebase']['timestamps']
        audit['source_span_seconds'] = float(times[frames[-1]]-times[frames[0]])
    return (raw, masked, effective), audit


def insert_local_latent(anchor, target_shape, local_latent):
    from qc_token_lora_modules import token_only_control
    control = token_only_control(anchor, target_shape)
    if local_latent is None:
        return control
    if (local_latent.ndim != 5 or local_latent.shape[:3] != (target_shape[0], 48, 3)
            or local_latent.shape[-2:] != target_shape[-2:] or local_latent.requires_grad):
        raise ValueError('Frozen VAE must encode nine local RGB frames into three aligned latents')
    start = anchor.shape[2]-1
    if start+3 > target_shape[2]:
        raise ValueError('Local latent window exceeds C10 temporal grid')
    control[:, 48:96, start:start+3] = local_latent.to(control)
    return control


@torch.no_grad()
def encode_local_rgb_condition(sample, vae, cfg, device, target_shape, update,
                               validation=False, anchor=None, estimated_progress=None, stage='A'):
    if anchor is None:
        raise ValueError('The local condition needs separately verified observed robot history')
    prepared, audit = prepare_local_rgb(sample, cfg, update, validation=validation,
                                        stage=stage, estimated_progress=estimated_progress)
    if prepared is None:
        control=insert_local_latent(anchor,target_shape,None)
        if cfg.get('confirmed_input_policy'):
            control[:,-1,anchor.shape[2]-1:anchor.shape[2]+2]=1
        sample['local_rgb_audit']=audit
        return control,audit
    pixels = torch.from_numpy(np.ascontiguousarray(prepared[1])).permute(3, 0, 1, 2)
    pixels = pixels.to(device=device, dtype=torch.float32)/127.5-1
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        local_latent = torch.stack(vae.encode([pixels])).detach()
    control = insert_local_latent(anchor, target_shape, local_latent)
    if cfg.get('confirmed_input_policy'):control[:,-1,anchor.shape[2]-1:anchor.shape[2]+2]=0
    audit['latent_shape'] = list(local_latent.shape)
    audit['control_demo_slots'] = [int(anchor.shape[2]-1), int(anchor.shape[2]+1)]
    sample['local_rgb_audit'] = audit
    return control, audit


def write_local_rgb_audit(destination, prepared, audit):
    """One raw/masked/mask contact sheet plus the exact source-frame receipt."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if prepared is None:
        destination.with_suffix('.json').write_text(json.dumps(audit,indent=2)+'\n');return
    raw, masked, masks = prepared
    rows = []
    for i in range(9):
        panels = [cv2.resize(frame, (208, 120)) for frame in (raw[i], masked[i],
                  np.repeat(masks[i, ..., None].astype(np.uint8)*255, 3, axis=-1))]
        rows.append(np.concatenate(panels, axis=1))
    if not cv2.imwrite(str(destination.with_suffix('.png')), cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR)):
        raise OSError('Failed to write local RGB inspection image')
    destination.with_suffix('.json').write_text(json.dumps(audit, indent=2)+'\n')
