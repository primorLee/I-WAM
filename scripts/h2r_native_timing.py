"""Preserve native pairing when timestamps fail; never invent source seconds."""
import hashlib
import numpy as np


def verified_progress_clock(timestamps,frame_count,paired_frame_counts):
    if frame_count<2 or list(paired_frame_counts)!=[frame_count,frame_count]:
        raise ValueError('Cannot use frame progress without equal full native paired cameras')
    t=np.asarray(timestamps,dtype=np.float64).reshape(-1)
    valid=len(t)==frame_count and np.isfinite(t).all() and (np.diff(t)>=0).all() and t[-1]>t[0]
    if valid:return t,None
    return np.arange(frame_count,dtype=np.float64),dict(
        reason='invalid original timestamp array; verified native paired frame indices are used instead',
        original_timestamp_sha256=hashlib.sha256(t.astype('<f8').tobytes()).hexdigest(),
        original_timestamp_count=len(t),paired_camera_frames=list(paired_frame_counts),
        progress_definition='source_frame_index / (original_frame_count - 1)',time_unit='source_frame_not_seconds')


def export_timing(timestamps,frame_count,paired_frame_counts):
    clock,fallback=verified_progress_clock(timestamps,frame_count,paired_frame_counts)
    if fallback:return 24.,dict(**fallback,playback_fps=24.,playback_rate_is_source_measurement=False)
    m=np.median(abs(clock));scale=1e9 if m>1e17 else 1e6 if m>1e14 else 1e3 if m>1e11 else 1
    fps=(frame_count-1)/((clock[-1]-clock[0])/scale)
    if not 0<fps<1000:raise ValueError('Timestamp units unresolved; preserve source for repair')
    return fps,dict(playback_fps=fps,playback_rate_is_source_measurement=True,time_unit='source_timestamps',scale=scale)
