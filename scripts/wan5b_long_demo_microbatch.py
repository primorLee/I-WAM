"""True multi-clip C forwards with independent relation attention and flow noise.

No model parameters or frozen feature recipes change. Padding only aligns the
relation sequence lengths and is excluded from attention. Each example retains
its original mask-normalized loss and independently sampled diffusion time.
"""
import os,torch
from torch.nn import functional as F

from wan5b_long_demo_control import Wan5BLongDemoRelationRGBControl
from wan5b_region_loss import weighted_flow_error
from wan5b_six_to_four import six_to_four_objective
from wan5b_sketch_objective import flow_batch
from wan5b_vace_control import token_timesteps


def relation_batch(relations):
    values = [r.conditioning_tokens() for r in relations]
    longest = max(v.shape[1] for v in values)
    tokens = torch.cat([F.pad(v, (0, 0, 0, longest-v.shape[1])) for v in values])
    lengths = torch.tensor([v.shape[1] for v in values], device=tokens.device)
    valid = torch.arange(longest, device=tokens.device)[None] < lengths[:, None]
    return tokens, valid[:, None, None, :]


def collate_conditions(prepared):
    if not prepared:
        raise ValueError('A microbatch needs real examples')
    keys = prepared[0][0].keys()
    data = {k: torch.cat([p[0][k] for p in prepared], dim=0) for k in keys}
    return data, tuple(p[1] for p in prepared), torch.cat([p[2] for p in prepared], dim=0)


class Wan5BMicrobatchRelationRGBControl(Wan5BLongDemoRelationRGBControl):
    def forward(self, latents, timestep, text, control, relations, scale=1.0):
        if not isinstance(relations, (tuple, list)):
            return super().forward(latents, timestep, text, control, relations, scale)
        b, _, f, h, w = latents.shape
        if (len(relations) != b or control.shape[:2] != (b, self.control_channels)
                or control.shape[2] < f or control.shape[3:] != (h, w)):
            raise ValueError('Each clip needs its own aligned RGB and relation conditions')
        if text.shape[0] == 1:
            text = text.expand(b, -1, -1)
        if text.shape[0] != b:
            raise ValueError('Text batch does not match the real clips')
        base = self.base
        fc = control.shape[2]
        pt, ph, pw = base.config.patch_size
        if f % pt or fc % pt:
            raise ValueError('Temporal patch boundaries must align')
        x = base.patch_embedding(latents).flatten(2).transpose(1, 2)
        c = self.control_embedding(control).flatten(2).transpose(1, 2)
        nx, nc = x.shape[1], c.shape[1]
        if timestep.shape != (b, nx):
            raise ValueError('Each example needs its own per-token diffusion times')
        xc = F.pad(x, (0, 0, 0, nc-nx))
        tc = torch.cat((timestep, timestep[:, -1:].expand(-1, nc-nx)), dim=1)
        temb, tproj, context, _ = base.condition_embedder(
            timestep.flatten(), text, None, timestep_seq_len=nx)
        # Token-only history has the same temporal grid as the target. Reusing
        # this frozen, deterministic embedding avoids a duplicate large tensor.
        if nc==nx and os.environ.get('IWAM_INPUT_PIPELINE')!='baseline':cproj=tproj
        else:_, cproj, _, _ = base.condition_embedder(tc.flatten(), text, None, timestep_seq_len=nc)
        tproj = tproj.unflatten(2, (6, -1)); cproj = cproj.unflatten(2, (6, -1))
        rope = base.rope(latents)
        c_rope = base.rope(latents[:, :, :1].expand(-1, -1, fc, -1, -1))
        semantics, valid = relation_batch(relations)
        q_context = (self.semantic_projection(semantics.to(self.control_embedding.weight)), valid)
        hints = {}
        for layer, block in zip(self.layers, self.control_blocks):
            c, hint = self._run(block, c, xc, context, cproj, c_rope, q_context)
            hints[layer] = hint[:, :nx]
        for i, block in enumerate(base.blocks):
            x = self._run(block, x, context, tproj, rope)
            if i in hints:
                x = x + scale*hints.pop(i)
        shift, gain = (base.scale_shift_table.unsqueeze(0)+temb.unsqueeze(2)).chunk(2, dim=2)
        shift, gain = shift.squeeze(2), gain.squeeze(2)
        x = (base.norm_out(x.float())*(1+gain)+shift).type_as(x)
        x = base.proj_out(x).reshape(b, f//pt, h//ph, w//pw, pt, ph, pw, -1)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)


def microbatch_objective(model, schedule, data, text, relations, weights=None, noise=None, timestep=None):
    if not isinstance(relations, (tuple, list)):
        return six_to_four_objective(model, schedule, data, text, relations, weights, noise, timestep)
    core = model.module if hasattr(model, 'module') else model
    b = data['target'].shape[0]
    if len(relations) != b:
        raise ValueError('Relation batch mismatch')
    xs, velocities, times, token_times = [], [], [], []
    k = data['anchor'].shape[2]
    for i in range(b):
        ti = None if timestep is None else torch.as_tensor(timestep).reshape(-1)
        if ti is not None:
            if ti.numel() not in (1, b):
                raise ValueError('Diffusion time must be scalar or per example')
            ti = ti[0:1] if ti.numel() == 1 else ti[i:i+1]
            ti = ti.to(data['target'])
        x, velocity, t, _ = flow_batch(schedule, data['target'][i:i+1], data['anchor'][i:i+1],
                                      None if noise is None else noise[i:i+1], ti)
        xs.append(x); velocities.append(velocity); times.append(t)
        token_times.append(token_timesteps(x, t, core.base.config.patch_size, known_frames=k))
    prediction = model(torch.cat(xs), torch.cat(token_times), text, data['control'], relations)
    losses, rows = [], []
    for i, (velocity, t) in enumerate(zip(velocities, times)):
        pred = prediction[i:i+1]
        error = weighted_flow_error(pred, velocity, None if weights is None else weights[i:i+1], known_frames=k)
        raw = (pred[:, :, k:].float()-velocity[:, :, k:].float()).square().mean(1, keepdim=True)
        m = data['target_mask'][i:i+1, :, k:].float().mean(1, keepdim=True)
        loss = (schedule.training_weight(t).to(error)*error).mean()
        losses.append(loss)
        rows.append(dict(total=float(loss.detach()), video_flow=float(raw.mean().detach()),
            weighted_flow=float(error.detach()), masked_flow=float(((raw*m).sum()/m.sum().clamp_min(1)).detach()),
            background_flow=float(((raw*(1-m)).sum()/(1-m).sum().clamp_min(1)).detach()),
            mask_coverage=float(m.mean()), relation_tokens=len(relations[i].features), timestep=float(t.item()),
            demonstration_seconds=6., target_seconds=4., robot_history_seconds=(k-1)/6.))
    return torch.stack(losses).mean(), {k: sum(r[k] for r in rows)/b for k in rows[0]}
