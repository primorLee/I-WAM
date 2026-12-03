"""HOST-style demonstration window selection for our existing progress reader.

Window centering is adapted from HOST's _frame_to_window_center_impl:
https://github.com/CGuangyan-BIT/HOST/blob/9f3bba57792aa5053ac600b1b7a4625f96ea6662/policy_training/eval/real_openloop/self_grounded_predictor_eval.py
Copyright (c) 2026 The FastWAM Authors, MIT (see licenses/HOST-MIT.txt).

Our reader predicts GLOBAL [0,1] progress. HOST's original predictor instead
returns two LOCAL [-1,1] endpoints. This adapter does not import that predictor,
its training losses, action expert, or its local progress conversion.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DemoWindow:
    frame_indices: tuple[int, ...]
    matched_frame: int
    total_frames: int


def select_demo_window(progress, total_frames, num_frames=49, frame_stride=1):
    """Center on visually predicted progress; retain the previous reader ABI.

    Pass None only for initialization, before a visual prediction exists.
    No elapsed time, future robot observation, or target label is consumed.
    RGB and relation extraction must use this SAME frame_indices tuple.
    """
    for name, value in (("total_frames", total_frames), ("num_frames", num_frames),
                        ("frame_stride", frame_stride)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (num_frames - 1) % 4:
        raise ValueError("Wan video windows require 4n+1 frames")
    if progress is None:
        matched_frame, start_frame = 0, 0
    else:
        progress = float(progress)
        if not math.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError("Expected current reader's GLOBAL progress in [0,1]")
        matched_frame = int(progress * (total_frames - 1))
        # HOST's centering / boundary adjustment, with explicit parameters.
        start_frame = max(0, matched_frame - (num_frames // 2) * frame_stride)
        end_frame = start_frame + (num_frames - 1) * frame_stride
        if end_frame >= total_frames:
            start_frame = max(0, total_frames - (num_frames - 1) * frame_stride - 1)
    indices = tuple(min(start_frame + i * frame_stride, total_frames - 1)
                    for i in range(num_frames))
    return DemoWindow(indices, matched_frame, total_frames)


def window_from_q_prediction(prediction, total_frames, **kwargs):
    """Use the existing Q reader's scalar, not attention argmax or robot time.

    Q may still inspect the full demonstration and causal actual observations.
    Its tokens are NOT returned here as a ControlNet condition.
    """
    progress = prediction["progress"]
    if hasattr(progress, "numel"):
        if progress.numel() != 1:
            raise ValueError("Select one actual robot observation per generation")
        progress = progress.detach().float().item()
    return select_demo_window(progress, total_frames, **kwargs)
