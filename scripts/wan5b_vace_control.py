"""VACE-style control branch on the unmodified Wan2.2 TI2V base.

Uses Diffusers' Wan blocks, preserving Wan2.2's per-token first-frame timestep.
The copied blocks and zero input/output projections follow Alibaba VACE:
https://github.com/ali-vilab/VACE/blob/main/vace/models/wan/modules/model.py
This is a local 5B adaptation, not an official pretrained VACE-5B checkpoint.
"""
import copy

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class ControlBlock(nn.Module):
    def __init__(self, source, dim, first=False):
        super().__init__()
        self.block = copy.deepcopy(source).float().requires_grad_(True)
        self.before = nn.Linear(dim, dim) if first else None
        self.after = nn.Linear(dim, dim)
        for projection in (self.before, self.after):
            if projection is not None:
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)

    def configure_q_attention(self):
        """Copy Wan's attention details; a zero output starts as an identity."""
        if hasattr(self, 'q_attention'):
            raise RuntimeError('Q attention is already configured')
        self.q_attention = copy.deepcopy(self.block.attn2).requires_grad_(True)
        self.q_norm = copy.deepcopy(self.block.norm2).requires_grad_(True)
        if getattr(self.q_attention, 'add_k_proj', None) is not None:
            raise ValueError('Dedicated Q attention requires the native 5B text-only attention ABI')
        nn.init.zeros_(self.q_attention.to_out[0].weight)
        if self.q_attention.to_out[0].bias is not None:
            nn.init.zeros_(self.q_attention.to_out[0].bias)

    def forward(self, control, image_tokens, context, time, rope, q_context=None):
        if self.before is not None:
            control = self.before(control) + image_tokens
        control = self.block(control, context, time, rope)
        if q_context is not None:
            if not hasattr(self, 'q_attention'):
                raise ValueError('Independent Q attention was not configured')
            normalized = self.q_norm(control.float()).type_as(control)
            # A batched relation stream masks padding independently in each clip.
            q_tokens, q_mask = q_context if isinstance(q_context, tuple) else (q_context, None)
            control = control + self.q_attention(normalized, q_tokens, q_mask, None)
        return control, self.after(control)


class Wan5BVACEControl(nn.Module):
    def __init__(self, base, layers=(0, 5, 10, 15, 20, 25), spatial_scale=16):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.layers = tuple(layers)
        if not self.layers or self.layers[0] != 0 or sorted(set(layers)) != list(layers):
            raise ValueError("Control layers must be increasing, unique and start at zero")
        if self.layers[-1] >= len(base.blocks):
            raise ValueError("Control layer lies outside the base transformer")
        cfg = base.config
        self.control_channels = 2 * cfg.in_channels + spatial_scale ** 2
        dim = cfg.num_attention_heads * cfg.attention_head_dim
        self.control_embedding = nn.Conv3d(
            self.control_channels, dim, cfg.patch_size, stride=cfg.patch_size
        )
        # VACE context tokenization, paper section 3.3.1. Both latent
        # groups inherit the pretrained embedder; mask weights start at zero.
        # Resume loading subsequently restores the trained branch parameters.
        source_embedding = base.patch_embedding
        channels = cfg.in_channels
        if source_embedding.weight.shape != self.control_embedding.weight[:, :channels].shape:
            raise ValueError("Base patch embedding does not match the control latent channels")
        with torch.no_grad():
            self.control_embedding.weight.zero_()
            self.control_embedding.weight[:, :channels].copy_(source_embedding.weight)
            self.control_embedding.weight[:, channels:2 * channels].copy_(source_embedding.weight)
            if source_embedding.bias is None:
                self.control_embedding.bias.zero_()
            else:
                self.control_embedding.bias.copy_(source_embedding.bias)
        self.control_blocks = nn.ModuleList([
            ControlBlock(base.blocks[i], dim, first=(j == 0))
            for j, i in enumerate(self.layers)
        ])
        self.checkpointing = True

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def branch_parameters(self):
        return (p for n, p in self.named_parameters() if not n.startswith("base."))

    def branch_state_dict(self):
        return {n: p.detach().cpu() for n, p in self.state_dict().items()
                if not n.startswith("base.")}

    def _run(self, module, *args):
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def configure_semantic_tokens(self, dim, mode='independent'):
        """Configure before optimizer construction; legacy is explicit for old checkpoints.

        RGB remains in the video condition stream. Dedicated Q keys/values are
        never appended to text, and never reach the frozen base text attention.
        """
        if hasattr(self, 'semantic_projection'):
            raise RuntimeError('Q conditioning is already configured; do not replace optimizer parameters')
        if dim < 1 or mode not in ('independent', 'legacy_text_concat'):
            raise ValueError('Invalid Q conditioning width or mode')
        width = self.base.config.num_attention_heads * self.base.config.attention_head_dim
        self.q_conditioning_mode = mode
        self.semantic_projection = nn.Linear(dim, width).to(self.control_embedding.weight)
        if mode == 'independent':
            for block in self.control_blocks:
                block.configure_q_attention()

    def forward(self, latents, timestep, text, control, scale=1.0, semantic_tokens=None):
        if control.shape[1] != self.control_channels or control.shape[2:] != latents.shape[2:]:
            raise ValueError("Control channel/spatiotemporal shape does not match the 5B latent grid")
        base = self.base
        b, _, f, h, w = latents.shape
        pt, ph, pw = base.config.patch_size
        rope = base.rope(latents)
        x = base.patch_embedding(latents).flatten(2).transpose(1, 2)
        sequence_length = timestep.shape[1] if timestep.ndim == 2 else None
        if sequence_length is not None and sequence_length != x.shape[1]:
            raise ValueError("Wan2.2 timestep must cover every patch token")
        temb, tproj, context, _ = base.condition_embedder(
            timestep.flatten() if sequence_length is not None else timestep,
            text, None, timestep_seq_len=sequence_length,
        )
        tproj = tproj.unflatten(2 if sequence_length is not None else 1, (6, -1))
        c = self.control_embedding(control).flatten(2).transpose(1, 2)
        control_context, q_context = context, None
        if semantic_tokens is not None:
            if not hasattr(self, 'semantic_projection'):
                raise ValueError('Configure the compressed Z adapter before constructing the optimizer')
            if (semantic_tokens.ndim != 3 or semantic_tokens.shape[0] != b
                    or semantic_tokens.shape[1] < 1
                    or semantic_tokens.shape[2] != self.semantic_projection.in_features):
                raise ValueError('Q conditioning requires B,N,D continuous tokens')
            z_context = self.semantic_projection(semantic_tokens.to(self.control_embedding.weight))
            if self.q_conditioning_mode == 'independent':
                q_context = z_context
            else:
                control_context = torch.cat((context, z_context), dim=1)
        hints = {}
        for layer, block in zip(self.layers, self.control_blocks):
            c, hint = self._run(block, c, x, control_context, tproj, rope, q_context)
            hints[layer] = hint
        for i, block in enumerate(base.blocks):
            x = self._run(block, x, context, tproj, rope)
            if i in hints:
                x = x + scale * hints.pop(i)
        if temb.ndim == 3:
            shift, gain = (base.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift, gain = shift.squeeze(2), gain.squeeze(2)
        else:
            shift, gain = (base.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        x = (base.norm_out(x.float()) * (1 + gain) + shift).type_as(x)
        x = base.proj_out(x)
        x = x.reshape(b, f // pt, h // ph, w // pw, pt, ph, pw, -1)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)


def conditioned_noisy_latents(target, reference, noise, sigma):
    """Only the independent first-frame encoding is a clean robot condition."""
    noisy = (1 - sigma) * target + sigma * noise
    return torch.cat((reference, noisy[:, :, 1:]), dim=2)


def token_timesteps(latents, value, patch_size=(1, 2, 2), known_frames=1):
    b, _, f, h, w = latents.shape
    pt, ph, pw = patch_size
    times = torch.ones((b, f // pt, h // ph, w // pw), device=latents.device, dtype=torch.float32)
    if not 1 <= known_frames <= f or known_frames % pt:
        raise ValueError('Known latent prefix must end on a temporal patch boundary')
    times[:, :known_frames // pt] = 0
    return times.flatten(1) * value


def future_flow_loss(prediction, noise, target):
    """First-frame prediction is not trained: it is clamped during native I2V."""
    return (prediction[:, :, 1:].float() - (noise - target)[:, :, 1:].float()).square().mean()
