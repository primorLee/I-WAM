"""Derive observed geometry and explicitly paired state targets from retained sources."""
import torch
from h2r_gripper_labels import load_record
from h2r_q_native_progress import validate_native_progress
from wan5b_q_dedicated_contract import validate_contract


def observed_geometry(masks, valid, history_available=True):
    if masks.ndim != 4 or valid.dtype != torch.bool or valid.shape != masks.shape[:2]:
        raise ValueError('Expected own-view O,T,H,W masks and boolean validity')
    m = masks.detach().float()
    if not torch.isfinite(m).all() or ((m < 0) | (m > 1)).any():
        raise ValueError('Invalid mask occupancy')
    o, t, h, w = m.shape
    area = m.sum((-1, -2)); known = valid & (area > 0)
    x = (torch.arange(w, device=m.device)+.5)/w
    y = (torch.arange(h, device=m.device)+.5)/h
    centers = torch.stack(((m.sum(-2)*x).sum(-1), (m.sum(-1)*y).sum(-1)), -1)/area.clamp_min(1e-8)[..., None]
    previous = torch.arange(t, device=m.device, dtype=torch.long)-1
    if not history_available:
        previous.fill_(-1)
    return dict(centers=centers, center_valid=known, previous_observed_index=previous)


def paired_human_gripper(row, episode, record):
    # This rechecks native counts, order, source time and immutable pairing evidence.
    # It does not use predicted cross-view object matches.
    validate_native_progress(row, episode)
    values, known, source = load_record(record, episode, row['indices']['human'])
    return dict(paired_robot_gripper_state=torch.from_numpy(values),
                paired_robot_gripper_valid=torch.from_numpy(known),
                paired_gripper_source=dict(meaning='robot_gripper_state_corresponding_to_human_demo',
                    native_sync_verified=True, physical_contact=False, record_sha256=source['sha256'],
                    record_path=source['path'], source_frame_indices=source['source_frame_indices'],
                    convention=source['convention'], progress_source=row['progress_source']))


def geometry_counts(target):
    valid = target['center_valid']; previous = target['previous_observed_index']
    position = 0; change = 0
    for i in range(len(valid)):
        for j in range(i+1, len(valid)):
            known = valid[i] & valid[j]
            position += int(known.sum())
            change += int((known & (previous >= 0) & known[previous.clamp_min(0)]).sum())
    return dict(relative_position=position, relative_change=change)


def validate_packet(packet):
    validate_contract(packet['metadata'])
    labels = packet['labels']
    for side in ('human', 'robot'):
        target = labels[side]; valid = target['center_valid']; previous = target['previous_observed_index']
        times = packet['human_source_frames'] if side == 'human' else packet['robot_source_frames'][:, -1]
        if (times.ndim != 1 or previous.shape != times.shape or valid.shape != target['mask_valid'].shape
                or previous.dtype != torch.long or valid.dtype != torch.bool
                or target['centers'].shape != (*valid.shape, 2) or valid.shape[1] != len(times)):
            raise ValueError('Dedicated geometry/source dimensions differ')
        if (times[1:] <= times[:-1]).any() or ((previous < -1) | (previous >= torch.arange(len(times), device=times.device))).any():
            raise ValueError('Geometry endpoints must be ordered actual observations')
        if side == 'human':
            indices = packet['human_indices']
            from wan5b_q_time_supervision import validate_unique_readouts
            validate_unique_readouts(indices, target)
            if (indices.shape != times.shape or indices.min() < 0 or indices.max() >= packet['human_latents'].shape[2]):
                raise ValueError('Human readouts outside observed demonstration')
            source = target.get('paired_gripper_source', {})
            if (source.get('source_frame_indices') != times.tolist()
                    or source.get('native_sync_verified') is not True or not source.get('record_sha256')
                    or source.get('convention') != {'0':'closed', '1':'open'}
                    or source.get('meaning') != 'robot_gripper_state_corresponding_to_human_demo'
                    or source.get('physical_contact') is not False):
                raise ValueError('Human paired-state source differs from its observed frame indices')
        else:
            windows = packet['robot_source_frames']
            if windows.shape != (packet['robot_frames'].shape[0], packet['robot_frames'].shape[2]) or (windows[:, 1:] < windows[:, :-1]).any():
                raise ValueError('Invalid causal robot windows')
            for current in torch.where(previous >= 0)[0].tolist():
                if not (windows[current] == times[previous[current]]).any():
                    raise ValueError('Relative change endpoint is absent from this robot observation window')
    return True

