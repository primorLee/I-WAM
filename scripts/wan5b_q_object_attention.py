"""Learned soft cross-view object correspondence, with a no-match option.

Only actor role zero is anchored. Object IDs, masks, paired timestamps and
cross-view labels never enter this module. Weights are attention allocations,
not calibrated probabilities or a certified one-to-one object matching.
"""
import math
import torch
from torch import nn

from wan5b_q_dynamic_objects import CORRESPONDENCE_CONTRACT


class DynamicObjectAttention(nn.Module):
    contract = CORRESPONDENCE_CONTRACT

    def __init__(self, dim, entity_tokens, heads=8, feature_start=0):
        super().__init__()
        if dim % heads:
            raise ValueError('Object attention heads must divide feature dimension')
        self.dim, self.entity_tokens, self.heads = dim, entity_tokens, heads
        if not 0 <= feature_start < entity_tokens:
            raise ValueError("Invalid appearance-token slice")
        self.feature_start = feature_start
        width = (entity_tokens-feature_start)*dim
        self.features = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim), nn.GELU())
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)
        self.no_match_key = nn.Parameter(torch.zeros(1, 1, dim))
        self.no_match_value = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, human_entities, robot_entities, robot_tokens):
        # Human: full demonstration. Robot: independent causal history windows.
        if human_entities.ndim != 5 or robot_entities.ndim != 5:
            raise ValueError('Expected B,time,objects,tokens,features')
        if human_entities.shape[0] != 1 or human_entities.shape[-2:] != robot_entities.shape[-2:]:
            raise ValueError('One complete human demonstration and shared Q features required')
        n, tr, er, k, d = robot_entities.shape
        _, th, eh, _, _ = human_entities.shape
        if (k, d) != (self.entity_tokens, self.dim) or robot_tokens.shape[:2] != (n, tr):
            raise ValueError('Incompatible structured robot tokens')
        if robot_tokens.shape[-1] != d or robot_tokens.shape[2] < er*k:
            raise ValueError('Missing object tokens')
        h = self.features(human_entities[..., self.feature_start:, :].flatten(-2)).flatten(1, 2)
        r = self.features(robot_entities[..., self.feature_start:, :].flatten(-2)).flatten(1, 2)
        width = d // self.heads
        q = self.query(r).reshape(n, tr*er, self.heads, width).transpose(1, 2)
        keys = torch.cat((self.key(h), self.no_match_key), 1)
        values = torch.cat((self.value(h), self.no_match_value), 1)
        keys = keys.reshape(1, th*eh+1, self.heads, width).transpose(1, 2)
        values = values.reshape(1, th*eh+1, self.heads, width).transpose(1, 2)
        r_actor = torch.arange(tr*er, device=q.device) % er == 0
        h_actor = torch.arange(th*eh, device=q.device) % eh == 0
        allowed = torch.cat((r_actor[:, None] == h_actor[None, :], (~r_actor)[:, None]), 1)
        logits = (q @ keys.transpose(-1, -2)) / math.sqrt(width)
        attention = logits.masked_fill(~allowed, float('-inf')).softmax(-1)
        context = (attention @ values).transpose(1, 2).reshape(n, tr, er, d)
        context = self.output(context)
        # Enrich progress memory only: per-view mask/feature/gripper readouts
        # remain computed from their own observations, without human leakage.
        objects = robot_entities + context[:, :, :, None, :]
        memory = torch.cat((objects.flatten(2, 3), robot_tokens[:, :, er*k:]), 2)
        mean = attention.mean(1).reshape(n, tr, er, th*eh+1)
        details = dict(object_attention=mean[..., :-1].reshape(n, tr, er, th, eh),
                       no_match_attention=mean[..., -1])
        return memory, details
