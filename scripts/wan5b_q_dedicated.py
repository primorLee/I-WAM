"""Dedicated readout routing over observed RGB/VAE features, not future prediction."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from wan5b_vae_token_q import SharedVAETokenQ
from wan5b_q_compact import CompactSupervisedQ, DIMENSIONS, assign_regions, compact_loss as region_loss
from wan5b_q_token_progress import TokenSequenceProgress
from wan5b_q_object_attention import DynamicObjectAttention
from wan5b_q_dynamic_objects import DYNAMIC_SLOT_POLICY
from wan5b_q_dedicated_contract import *


class DedicatedVAETokenQ(SharedVAETokenQ):
    architecture = ARCHITECTURE

    def __init__(self, pair_indices=None, **dimensions):
        super().__init__(**(DIMENSIONS | dimensions))
        if self.entity_tokens != 4 or self.pair_tokens != 2:
            raise ValueError('Dedicated Q requires 1+3 object tokens and 2 pair tokens')
        if pair_indices is not None:
            pairs = torch.as_tensor(pair_indices, dtype=torch.long)
            if (pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs)
                    or (pairs[:, 0] >= pairs[:, 1]).any() or (pairs < 0).any()
                    or (pairs >= self.entities).any() or len(pairs.unique(dim=0)) != len(pairs)):
                raise ValueError('Pairs must be unique ordered slot indices i<j')
            self.pair_indices = pairs
        self.actor_seed = nn.Parameter(torch.randn(1, self.dim) * .02)
        # location, appearance, actor state, relative position, relative change
        self.type_embedding = nn.Parameter(torch.randn(5, self.dim) * .02)

    def forward(self, latents):
        if latents.ndim != 5 or latents.shape[1] != self.channels:
            raise ValueError('Expected B,C,T,H,W observed Wan VAE features')
        b, _, t, _, _ = latents.shape
        clock = torch.linspace(0, 1, t, device=latents.device) if t > 1 else latents.new_zeros(1)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, self.grid[0], device=latents.device),
                                torch.linspace(-1, 1, self.grid[1], device=latents.device), indexing='ij')
        xy = torch.stack((xx, yy), -1)[None].expand(t, -1, -1, -1)
        tt = clock[:, None, None, None].expand(-1, *self.grid, 1)
        coarse = F.adaptive_avg_pool3d(latents.float(), (t, *self.grid)).permute(0, 2, 3, 4, 1)
        memory = (self.memory_projection(coarse) + self.position(torch.cat((tt, xy), -1))[None]).flatten(1, 3)
        time = self.time_projection(torch.stack((clock, torch.sin(torch.pi*clock), torch.cos(torch.pi*clock)), -1))
        kinds = self.type_embedding[torch.tensor([0, 1, 1, 1], device=latents.device)]
        objects = (self.entity_seed + kinds[None]).flatten(0, 1)
        actor = self.actor_seed + self.entity_seed[0, 0] + self.type_embedding[2]
        queries = torch.cat((objects, actor), 0)[None, None] + time[None, :, None]
        queries = queries.expand(b, -1, -1, -1)
        values = self.reader(queries.flatten(1, 2), memory).reshape(b, t, -1, self.dim)
        entities = values[:, :, :-1].reshape(b, t, self.entities, 4, self.dim)
        actor_state = values[:, :, -1:]
        flat = entities.flatten(-2)
        pairs = self.pair_reader(torch.cat((flat[:, :, self.pair_indices[:, 0]],
                                           flat[:, :, self.pair_indices[:, 1]]), -1))
        pairs = pairs + time[None, :, None, None] + self.type_embedding[3:5][None, None, None]
        return dict(entities=entities, actor_state=actor_state, pairs=pairs,
                    tokens=torch.cat((entities.flatten(2, 3), actor_state, pairs.flatten(2, 3)), 2))


class DedicatedSupervisedQ(CompactSupervisedQ):
    architecture = ARCHITECTURE
    token_contract = TOKEN_CONTRACT
    progress_contract = 'full_demo_causal_appearance_dynamic_attention_dedicated_v5'

    def __init__(self, feature_target_channels=None, **dimensions):
        nn.Module.__init__(self)
        self.q = DedicatedVAETokenQ(**dimensions)
        self.feature_target_channels = self.q.channels if feature_target_channels is None else feature_target_channels
        if type(self.feature_target_channels) is not int or self.feature_target_channels < 1:
            raise ValueError('Invalid frozen local feature target channel count')
        d, c = self.q.dim, self.feature_target_channels
        self.region = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, math.prod(self.q.grid)))
        self.local_feature = nn.Sequential(nn.LayerNorm(3*d), nn.Linear(3*d, d), nn.GELU(), nn.Linear(d, 4*c))
        self.gripper = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.relative_position = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        self.relative_change = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        self.token_progress = TokenSequenceProgress(d, dimensions.get('heads', DIMENSIONS['heads']))
        self.object_alignment = DynamicObjectAttention(d, 4, dimensions.get('heads', DIMENSIONS['heads']), feature_start=1)

    def readouts(self, z):
        b, t, e, _, _ = z['entities'].shape
        return dict(region_logits=self.region(z['entities'][..., 0, :]).reshape(b, t, e, *self.q.grid),
                    local_feature=self.local_feature(z['entities'][..., 1:, :].flatten(-2)).reshape(b, t, e, self.feature_target_channels, 2, 2),
                    gripper_logits=self.gripper(z['actor_state'][..., 0, :]).squeeze(-1),
                    relative_position=self.relative_position(z['pairs'][..., 0, :]),
                    relative_change=self.relative_change(z['pairs'][..., 1, :]))


def geometry_examples(prediction, target, pair_indices, assignment):
    """Map own-view tracked targets into predicted slots, preserving direction."""
    centers, valid = target['centers'], target['center_valid']
    previous = target['previous_observed_index']
    o, t = valid.shape
    if centers.shape != (o, t, 2) or valid.dtype != torch.bool or previous.shape != (t,) or previous.dtype != torch.long:
        raise ValueError('Invalid observed geometry targets')
    if ((previous < -1) | (previous >= torch.arange(t, device=previous.device))).any():
        raise ValueError('Geometry changes must refer to earlier observed samples')
    if (valid & ~target['mask_valid']).any() or not torch.isfinite(centers[valid]).all():
        raise ValueError('Invalid/unknown geometry must be excluded')
    if ((centers[valid] < 0) | (centers[valid] > 1)).any():
        raise ValueError('Expected normalized per-view center coordinates')
    slot_to_object = {slot:obj for obj, slot in assignment.items()}
    for pi, (si, sj) in enumerate(pair_indices.tolist()):
        if si not in slot_to_object or sj not in slot_to_object:
            continue
        i, j = slot_to_object[si], slot_to_object[sj]
        known = valid[i] & valid[j]
        # Always j minus i in *predicted slot* order, not arbitrary annotation ID order.
        relative = centers[j] - centers[i]
        if known.any():
            yield 'relative_position', prediction['relative_position'][0, known, pi], relative[known].detach()
        safe_previous = previous.clamp_min(0)
        change_known = known & (previous >= 0) & known[safe_previous]
        if change_known.any():
            delta = relative[change_known] - relative[safe_previous[change_known]]
            yield 'relative_change', prediction['relative_change'][0, change_known, pi], delta.detach()


def compact_loss(prediction, labels, pair_indices, weights=None, slot_policy=DYNAMIC_SLOT_POLICY, return_components=False):
    if slot_policy != DYNAMIC_SLOT_POLICY:
        raise ValueError('Dedicated Q requires independent per-view object slots')
    if weights is None or set(weights) != set(OBJECTIVES) or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError('Explicit finite weights for every dedicated Q objective required')
    for side in ('human', 'robot'):
        if any(k in labels[side] for k in ('contact', 'contact_valid', 'sparse_contact')):
            raise ValueError('No physical-contact labels in dedicated Q')
    if any(k in labels['human'] for k in ('gripper_state', 'gripper_valid')):
        raise ValueError('Human targets must explicitly be paired robot states, not measured human labels')
    _, _, components = region_loss(prediction, labels, pair_indices,
        dict(object_region=1., local_feature=1., sparse_contact=0., demo_progress=1.), slot_policy, True)
    sums, counts = components['sums'], components['counts']
    def add(name, value, count):
        sums[name] = sums.get(name, 0) + value
        counts[name] = counts.get(name, 0) + int(count)
    for side in ('human', 'robot'):
        p, g = prediction[side], labels[side]
        prefix = 'paired_robot_' if side == 'human' else ''
        if side == 'human':
            source = g.get('paired_gripper_source', {})
            if (source.get('meaning') != 'robot_gripper_state_corresponding_to_human_demo'
                    or source.get('native_sync_verified') is not True or not source.get('record_sha256')
                    or source.get('physical_contact') is not False):
                raise ValueError('Verified native paired human-target provenance required')
        y, valid = g[prefix+'gripper_state'], g[prefix+'gripper_valid']
        logits = p['gripper_logits'][0]
        if valid.dtype != torch.bool or valid.shape != logits.shape or y.shape != logits.shape:
            raise ValueError('Gripper target/readout shape mismatch')
        if valid.any():
            target = y[valid]
            if not torch.isfinite(target).all() or ((target != 0) & (target != 1)).any():
                raise ValueError('Known gripper targets must be 1=open, 0=closed')
            add('gripper_state', F.binary_cross_entropy_with_logits(logits[valid].float(), target.float(), reduction='sum'), valid.sum())
        assignment = assign_regions(p, g, slot_policy)
        for name, estimated, target in geometry_examples(p, g, pair_indices, assignment):
            add(name, F.smooth_l1_loss(estimated.float(), target.float(), beta=.1, reduction='none').mean(-1).sum(), len(target))
    total = prediction['progress'].sum()*0
    logs = {}
    for name, value in sums.items():
        normalized = value/counts[name]
        total = total + weights[name]*normalized
        logs[name] = dict(loss=float(normalized.detach()), known_count=counts[name])
    return (total, logs, components) if return_components else (total, logs)
