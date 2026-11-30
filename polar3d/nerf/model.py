"""Minimal NeRF with analytic normals for polarization supervision.

The field predicts density sigma and RGB. Surface normals come from -grad(sigma),
are alpha-composited along each ray, and are compared to the measured AoLP in
losses.py. Deliberately small (no hierarchical sampling, no hash grid) so it is
easy to read and modify; swap in nerfstudio/instant-ngp if you need speed.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, n_freqs: int):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freqs) * torch.pi, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = x[..., None] * self.freqs  # (..., 3, F)
        enc = torch.cat([torch.sin(xb), torch.cos(xb)], dim=-1).flatten(-2)
        return torch.cat([x, enc], dim=-1)

    def out_dim(self, d: int) -> int:
        return d + d * 2 * self.freqs.numel()


class PolarNeRF(nn.Module):
    def __init__(self, pos_freqs: int = 10, dir_freqs: int = 4, width: int = 256, depth: int = 8):
        super().__init__()
        self.pe_x = PositionalEncoding(pos_freqs)
        self.pe_d = PositionalEncoding(dir_freqs)
        dx, dd = self.pe_x.out_dim(3), self.pe_d.out_dim(3)
        self.skip = depth // 2
        layers = []
        for i in range(depth):
            d_in = dx if i == 0 else width + (dx if i == self.skip else 0)
            layers.append(nn.Linear(d_in, width))
        self.trunk = nn.ModuleList(layers)
        self.sigma = nn.Linear(width, 1)
        self.feat = nn.Linear(width, width)
        self.rgb = nn.Sequential(nn.Linear(width + dd, width // 2), nn.ReLU(), nn.Linear(width // 2, 3))

    def forward(self, x: torch.Tensor, d: torch.Tensor):
        ex = self.pe_x(x)
        h = ex
        for i, layer in enumerate(self.trunk):
            if i == self.skip:
                h = torch.cat([h, ex], dim=-1)
            h = F.relu(layer(h))
        # softplus (not relu) keeps grad(sigma) informative in empty space
        sigma = F.softplus(self.sigma(h).squeeze(-1) - 1.0)
        rgb = torch.sigmoid(self.rgb(torch.cat([self.feat(h), self.pe_d(d)], dim=-1)))
        return sigma, rgb


def density_normals(model: PolarNeRF, x: torch.Tensor, d: torch.Tensor):
    """Run the field and return (sigma, rgb, unit normals = -grad sigma)."""
    with torch.enable_grad():
        x = x.requires_grad_(True)
        sigma, rgb = model(x, d)
        (g,) = torch.autograd.grad(sigma.sum(), x, create_graph=True)
    n = -F.normalize(g, dim=-1, eps=1e-6)
    return sigma, rgb, n
