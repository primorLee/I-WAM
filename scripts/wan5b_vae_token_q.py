"""Shared trainable Q over frozen Wan VAE latents, with no Cosmos dependency.

The compact entity/pair reader follows the existing Q interface. Its tokens are
not claimed to have learned event/role semantics without labelled pretraining.
"""
import torch
from torch import nn
from torch.nn import functional as F


class SharedVAETokenQ(nn.Module):
    architecture = "shared_wan_vae_token_q_v1"

    def __init__(self, channels=48, dim=128, entities=6, entity_tokens=4,
                 pair_tokens=2, heads=8, layers=2, grid=(8, 12)):
        super().__init__()
        if dim % heads or min(channels, dim, entities, entity_tokens, pair_tokens, layers, *grid) < 1:
            raise ValueError("Invalid Q dimensions")
        self.channels, self.dim = channels, dim
        self.entities, self.entity_tokens, self.pair_tokens = entities, entity_tokens, pair_tokens
        self.grid = tuple(grid)
        self.memory_projection = nn.Linear(channels, dim)
        self.position = nn.Linear(3, dim)
        self.time_projection = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.entity_seed = nn.Parameter(torch.randn(entities, entity_tokens, dim) * 0.02)
        layer = nn.TransformerDecoderLayer(dim, heads, 4 * dim, dropout=0,
                                          batch_first=True, activation="gelu", norm_first=True)
        self.reader = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(dim))
        self.register_buffer("pair_indices", torch.combinations(torch.arange(entities), r=2), persistent=False)
        self.pair_reader = nn.Sequential(nn.Linear(2 * entity_tokens * dim, 2 * dim),
                                         nn.GELU(), nn.Linear(2 * dim, pair_tokens * dim), nn.Unflatten(-1, (pair_tokens, dim)))
        # Human-demo and observed-robot labels distinguish the condition source;
        # the actual Q weights are shared across both views.
        self.source_embedding = nn.Parameter(torch.randn(2, dim) * 0.02)

    def forward(self, latents):
        if latents.ndim != 5 or latents.shape[1] != self.channels:
            raise ValueError("Q expects B,C,T,H,W normalized Wan VAE latents")
        b, _, t, _, _ = latents.shape
        latent_time = torch.linspace(0, 1, t, device=latents.device) if t > 1 else latents.new_zeros(1)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, self.grid[0], device=latents.device),
                                torch.linspace(-1, 1, self.grid[1], device=latents.device), indexing="ij")
        xy = torch.stack((xx, yy), -1)[None].expand(t, -1, -1, -1)
        tt = latent_time[:, None, None, None].expand(-1, *self.grid, 1)
        position = self.position(torch.cat((tt, xy), -1).float())
        coarse = F.adaptive_avg_pool3d(latents.float(), (t, *self.grid)).permute(0, 2, 3, 4, 1)
        memory = (self.memory_projection(coarse) + position[None]).flatten(1, 3)
        time_features = torch.stack((latent_time, torch.sin(torch.pi * latent_time), torch.cos(torch.pi * latent_time)), -1)
        # This coordinate is within-clip time, not a supervised event progress.
        query = self.entity_seed[None, None] + self.time_projection(time_features)[None, :, None, None]
        query = query.expand(b, -1, -1, -1, -1).reshape(b, -1, self.dim)
        entities = self.reader(query, memory).reshape(b, t, self.entities, self.entity_tokens, self.dim)
        flat = entities.flatten(-2)
        left = flat[:, :, self.pair_indices[:, 0]]
        right = flat[:, :, self.pair_indices[:, 1]]
        pairs = self.pair_reader(torch.cat((left, right), -1))
        tokens = torch.cat((entities.flatten(2, 3), pairs.flatten(2, 3)), 2)
        return {"entities": entities, "pairs": pairs, "tokens": tokens}

    def conditions(self, human_latents, robot_observation):
        if robot_observation.shape[2] != 1:
            raise ValueError("Current observation contract is exactly one independently encoded robot frame")
        human = self(human_latents)["tokens"].flatten(1, 2) + self.source_embedding[0]
        robot = self(robot_observation)["tokens"].flatten(1, 2) + self.source_embedding[1]
        return torch.cat((human, robot), 1)
