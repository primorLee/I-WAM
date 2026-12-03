"""RelateAnything pair_features + native RGB as two separate C conditions.

This adapter calls the upstream model instead of copying its relation network.
Its 512-D outputs are continuous, directed pair features, not relation labels.
Input boxes/masks must belong to the demonstration, not robot future targets.
The existing Q may remain a progress reader but is not a C condition here.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch
from PIL import Image

from host_demo_window import DemoWindow
from wan5b_vace_control import Wan5BVACEControl


@dataclass
class MissingRelation:
    """Explicit absent conditioning: one zero token, with no invented pair/position."""
    features: torch.Tensor
    window_indices: tuple[int, ...]
    missing: bool = True

    def conditioning_tokens(self):
        if self.features.shape != (0, 512):
            raise ValueError('MissingRelation must contain no measured pair features')
        return self.features.new_zeros((1, 1, 512))


@dataclass
class RelationSequence:
    features: torch.Tensor       # [N,512], unchanged upstream pair_features
    time_positions: torch.Tensor # [N], index in the selected RGB window
    source_frames: torch.Tensor  # [N], absolute demonstration frame
    subjects: torch.Tensor       # [N], this view's tracked object IDs
    objects: torch.Tensor        # [N], ordered endpoint, NOT an unordered pair
    window_indices: tuple[int, ...]

    def conditioning_tokens(self):
        """Keep valid directed pairs, and add fixed temporal position encoding.

        Cross-attention has no inherent ordering of condition tokens. Position
        encoding distinguishes e.g. opening then closing from the reverse.
        Object IDs are metadata, never forced human/robot identity labels.
        """
        if self.features.ndim != 2 or self.features.shape[1] != 512:
            raise ValueError("RelateAnything condition must have width 512")
        n = len(self.features)
        for value in (self.time_positions, self.source_frames, self.subjects, self.objects):
            if value.shape != (n,) or value.dtype != torch.long:
                raise ValueError("Relation metadata must be aligned int64 vectors")
        if (self.time_positions < 0).any() or (self.time_positions >= len(self.window_indices)).any():
            raise ValueError("Relation frame is outside the RGB window")
        if n == 0:
            raise ValueError("No valid object pair in this window; do not invent relation tokens")
        if not torch.isfinite(self.features).all() or (self.subjects == self.objects).any():
            raise ValueError("Invalid relation features or self pair")
        expected = torch.tensor(self.window_indices, device=self.source_frames.device)
        if not torch.equal(expected[self.time_positions], self.source_frames):
            raise ValueError("RGB and relation source frames differ")
        position = self.time_positions.to(device=self.features.device, dtype=torch.float32)
        frequency = torch.exp(torch.arange(0, 512, 2, device=self.features.device)
                              * (-math.log(10000.0) / 512))
        phase = position[:, None] * frequency[None]
        encoding = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        return (self.features + encoding.to(self.features.dtype)).unsqueeze(0)


def extract_relation_window(api, rgb, boxes_xyxy, object_ids, window: DemoWindow, masks=None):
    """Extract features for exactly the frames used by the RGB branch.

    `api` is upstream relsgg.RelateAnything.from_pretrained(...).
    `rgb` is the already selected [window_T,H,W,3] uint8 RGB (NOT BGR).
    boxes/IDs/masks are lists aligned to the window; IDs come from same-view
    tracking. No named predicate, confidence cutoff or top-1 label filters the
    continuous representation. Training/freeze mode is owned by the caller.
    """
    rgb = np.asarray(rgb)
    length = len(window.frame_indices)
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or len(rgb) != length:
        raise ValueError("Expected selected window_T,H,W,3 uint8 RGB")
    if len(boxes_xyxy) != length or len(object_ids) != length or (masks is not None and len(masks) != length):
        raise ValueError("Every RGB frame needs its own box/ID/mask record")
    features, positions, frames, subjects, objects = [], [], [], [], []
    for t, (pixels, boxes, ids) in enumerate(zip(rgb, boxes_xyxy, object_ids)):
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        ids = np.asarray(ids)
        if ids.shape != (len(boxes),) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids):
            raise ValueError("Tracked object IDs must be unique integers within a frame")
        h, w = pixels.shape[:2]
        if (not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any()
                or (boxes < 0).any() or (boxes[:, [0, 2]] > w).any() or (boxes[:, [1, 3]] > h).any()):
            raise ValueError("Boxes must be finite, nonempty and inside their RGB frame")
        if len(boxes) < 2:
            continue
        # Upstream interprets ndarray images as BGR; PIL explicitly preserves RGB.
        image, _, _ = api._to_chw(Image.fromarray(pixels), api.img_size)
        normalized = torch.as_tensor(boxes, device=api.device) / torch.tensor([w, h, w, h], device=api.device)
        boxes_cxcywh = torch.cat(((normalized[:, :2] + normalized[:, 2:]) * .5,
                                 normalized[:, 2:] - normalized[:, :2]), dim=-1)[None]
        region = {}
        if masks is not None:
            cov, fill = api._rasterize(masks[t], boxes, w, h)
            region = dict(cov=cov.to(api.device), fill=fill.to(api.device))
        out = api.model(image.to(api.device), boxes_cxcywh,
                        box_counts=torch.tensor([len(boxes)], device=api.device), targets=None, **region)
        sub, obj, valid = out['sub_idx'][0], out['obj_idx'][0], out['valid_mask'][0].bool()
        valid = valid & (sub >= 0) & (obj >= 0) & (sub < len(ids)) & (obj < len(ids)) & (sub != obj)
        values = out['pair_features'][0, valid]
        if values.ndim != 2 or values.shape[-1] != 512:
            raise ValueError("This route requires the upstream 512-D relation model")
        if len(values):
            ids_t = torch.as_tensor(ids, dtype=torch.long, device=values.device)
            features.append(values)
            positions.append(torch.full((len(values),), t, device=values.device, dtype=torch.long))
            frames.append(torch.full((len(values),), window.frame_indices[t], device=values.device, dtype=torch.long))
            subjects.append(ids_t[sub[valid]])
            objects.append(ids_t[obj[valid]])
    if not features:
        raise ValueError("No valid object pairs; retain the sample for annotation repair")
    return RelationSequence(*(torch.cat(x, dim=0) for x in (features, positions, frames, subjects, objects)),
                            window.frame_indices)


class Wan5BRelationRGBControl(Wan5BVACEControl):
    """Existing VACE RGB stream plus an independent 512-D relation stream.

    One actual RGB window per microbatch avoids inventing tokens for padding.
    Use the existing per-sample gradient accumulation for larger effective batch.
    This class is opt-in and never changes a live Q or old C checkpoint.
    """
    conditioning_contract = 'relateanything_512_independent_attention_rgb_v1'

    def __init__(self, base, layers=(0, 5, 10, 15, 20, 25), spatial_scale=16):
        super().__init__(base, layers=layers, spatial_scale=spatial_scale)
        self.configure_semantic_tokens(512, mode='independent')

    def forward(self, latents, timestep, text, control, relations: RelationSequence, scale=1.0):
        if latents.shape[0] != 1:
            raise ValueError("Use one window per forward and accumulate gradients")
        return super().forward(latents, timestep, text, control, scale=scale,
                               semantic_tokens=relations.conditioning_tokens())


def prepare_relation_rgb_condition(api, full_demo_rgb, boxes_xyxy, object_ids,
                                   q_prediction, masks=None, num_frames=49, frame_stride=1):
    """Route one Q progress prediction to both RGB and relation conditions.

    Only the prediction's progress scalar is consumed. Old Q token tensors may
    remain in the prediction dictionary but never enter this C route.
    This function accepts a human demonstration, not a robot future target.
    """
    from host_demo_window import window_from_q_prediction
    rgb = np.asarray(full_demo_rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or len(rgb) < 1:
        raise ValueError('Expected full human RGB demonstration T,H,W,3 uint8')
    if len(boxes_xyxy) != len(rgb) or len(object_ids) != len(rgb) or (masks is not None and len(masks) != len(rgb)):
        raise ValueError('Full demonstration annotations must preserve source-frame indices')
    window = window_from_q_prediction(q_prediction, len(rgb), num_frames=num_frames, frame_stride=frame_stride)
    indices = window.frame_indices
    selected_rgb = np.ascontiguousarray(rgb[list(indices)])
    relations = extract_relation_window(api, selected_rgb,
        [boxes_xyxy[i] for i in indices], [object_ids[i] for i in indices], window,
        masks=None if masks is None else [masks[i] for i in indices])
    return dict(demonstration_rgb=selected_rgb, relations=relations, window=window)
