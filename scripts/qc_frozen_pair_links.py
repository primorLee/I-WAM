"""Reuse immutable per-frame teacher matches and read GPU decisions in bulk.

The normalization, matrix multiply, role mask, argmax and 0.5 threshold are the
original operations. No approximate CPU matching or new pseudo labels are used.
"""
from collections import OrderedDict

import torch
from torch.nn import functional as F


class FrozenPairLinks:
    def __init__(self, max_frames=32768):
        self.memory = OrderedDict()
        self.max_frames = max_frames
        self.last_hits = self.last_misses = 0

    @torch.no_grad()
    def __call__(self, sample, h, hm, r, rm):
        roles = {s: {g['id']: g['role'] for g in sample['groups'][s]}
                 for s in ('human', 'robot')} if 'groups' in sample else None

        def role(side, meta, endpoint):
            return (roles[side][meta[endpoint]] if roles else
                    sample['roles_per_frame'][side][(meta[0], meta[endpoint])])

        frame_pairs = sample.get('frame_pairs', [(f, f) for f in
            sorted({m[0] for m in hm} & {m[0] for m in rm})])
        specifications, decisions, pending = [], {}, []
        signature = sample.get('teacher_feature_sha256')
        precision = (str(h.device), str(h.dtype), torch.get_float32_matmul_precision(),
                     torch.backends.cuda.matmul.allow_tf32,
                     torch.is_autocast_enabled(h.device.type), torch.get_autocast_dtype(h.device.type))
        self.last_hits = self.last_misses = 0
        for hf, rf in frame_pairs:
            hi = [i for i, m in enumerate(hm) if m[0] == hf]
            ri = [i for i, m in enumerate(rm) if m[0] == rf]
            if not hi or not ri:
                continue
            hs = tuple((hm[i][1], hm[i][2], role('human', hm[i], 1),
                        role('human', hm[i], 2)) for i in hi)
            rs = tuple((rm[i][1], rm[i][2], role('robot', rm[i], 1),
                        role('robot', rm[i], 2)) for i in ri)
            key = (signature, int(hf), int(rf), hs, rs, precision)
            frame = len(specifications)
            specifications.append((key, hi, ri, hs, rs))
            if signature and key in self.memory:
                decisions[frame] = self.memory[key]
                self.memory.move_to_end(key)
                self.last_hits += 1
            else:
                pending.append(frame)
                self.last_misses += 1
        if pending:
            hn, rn = F.normalize(h.detach(), dim=-1), F.normalize(r.detach(), dim=-1)
            results = []
            for frame in pending:
                _, hi, ri, hs, rs = specifications[frame]
                sim = hn[hi] @ rn[ri].T
                compatible = torch.tensor([[a[2:] == b[2:] for b in rs]
                                           for a in hs], device=h.device)
                sim = sim.masked_fill(~compatible, -2)
                forward, backward = sim.argmax(1), sim.argmax(0)
                a = torch.arange(len(hi), device=h.device)
                accepted = (backward[forward] == a) & (sim[a, forward] >= .5)
                # Keep a fixed-size dense result. Boolean indexing/nonzero on
                # CUDA would synchronize once per frame to determine its size.
                results.append(torch.stack((torch.full_like(a, frame), a,
                                             forward, accepted.long()), dim=1))
                decisions[frame] = []
            for frame, a, b, accepted in torch.cat(results).cpu().tolist():
                if accepted:
                    decisions[frame].append((a, b))
            for frame in pending:
                key = specifications[frame][0]
                if signature:
                    self.memory[key] = tuple(decisions[frame])
                    self.memory.move_to_end(key)
                    while len(self.memory) > self.max_frames:
                        self.memory.popitem(last=False)
        links = []
        for frame, (_, hi, ri, _, _) in enumerate(specifications):
            links.extend((hi[a], ri[b]) for a, b in decisions[frame])
        return links
