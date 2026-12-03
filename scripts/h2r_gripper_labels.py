"""Dataset-native gripper state, never a physical-contact or human-hand label."""
import hashlib
import json
from pathlib import Path
import numpy as np

SCHEMA = 'h2r_gripper_state_v1'
CONVENTION = {'0': 'closed', '1': 'open'}


def sample_gripper_states(values, source_indices, frame_count):
    values = np.asarray(values)
    if values.shape not in ((frame_count,), (frame_count, 1)):
        raise ValueError('gripper_state must have one scalar per original robot frame')
    values = values.reshape(-1)
    indices = np.asarray(source_indices)
    if indices.ndim != 1 or indices.dtype.kind not in 'iu' or len(indices) == 0:
        raise ValueError('Explicit integer source-frame indices required')
    if (np.diff(indices) <= 0).any() or indices.min() < 0 or indices.max() >= frame_count:
        raise ValueError('Robot frame indices must be strictly increasing and in range')
    if values.dtype.kind not in 'biuf':
        raise ValueError('Numeric gripper_state required')
    # Invalid/missing values remain unknown; no rounding, interpolation or inversion.
    valid = np.isfinite(values) & ((values == 0) | (values == 1))
    selected = values[indices]
    known = valid[indices]
    return np.where(known, selected, 0).astype(np.float32), known


def make_record(ep, values, provenance):
    if ep['split'] not in ('train', 'validation'):
        raise ValueError('Test episodes excluded from label development')
    n = int(ep['frames'])
    y, valid = sample_gripper_states(values, np.arange(n), n)
    return dict(schema=SCHEMA, episode=ep['episode'], split=ep['split'], source=ep['source'],
                frame_count=n, convention=CONVENTION, source_field='/gripper_state',
                label_scope='robot_actual_observation', physical_contact=False,
                values=[int(v) if k else None for v, k in zip(y, valid)],
                source_frame_indices=list(range(n)), valid_count=int(valid.sum()),
                open_count=int(((y == 1) & valid).sum()),
                closed_count=int(((y == 0) & valid).sum()), provenance=provenance)


def load_record(path, ep, indices):
    path = Path(path)
    raw = path.read_bytes()
    d = json.loads(raw)
    if (d.get('schema') != SCHEMA or d.get('convention') != CONVENTION
            or d.get('source_field') != '/gripper_state'
            or d.get('label_scope') != 'robot_actual_observation'
            or d.get('physical_contact') is not False):
        raise ValueError('Not original binary gripper-state supervision')
    if any(d.get(k) != ep[k] for k in ('episode', 'split', 'source')):
        raise ValueError('Gripper label episode/source/split mismatch')
    n = int(ep['frames'])
    if d.get('frame_count') != n or d.get('source_frame_indices') != list(range(n)):
        raise ValueError('Gripper labels not aligned to original RGB frames')
    y, valid = sample_gripper_states(np.asarray(d['values'], dtype=float), indices, n)
    return y, valid, dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                         convention=CONVENTION, source_field='/gripper_state',
                         source_frame_indices=list(map(int, indices)))
