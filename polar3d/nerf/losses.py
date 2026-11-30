"""Polarization losses for the NeRF.

AoLP is pi-periodic and only says where the normal's azimuth points up to a
flip, so compare doubled angles: (cos 2a, sin 2a) is invariant to a -> a + pi.
For diffuse reflection the predicted AoLP is the normal azimuth; for specular
it is azimuth + pi/2, which flips the sign of both doubled-angle components.
Pixels with low DoLP have unreliable AoLP, so weight by measured DoLP.
"""
from __future__ import annotations

import torch


def aolp_loss(pred_azimuth: torch.Tensor, meas_aolp: torch.Tensor, meas_dolp: torch.Tensor,
              reflection: str = "diffuse", dolp_min: float = 0.02, mask: torch.Tensor | None = None):
    pc, ps = torch.cos(2 * pred_azimuth), torch.sin(2 * pred_azimuth)
    if reflection == "specular":
        pc, ps = -pc, -ps
    mc, ms = torch.cos(2 * meas_aolp), torch.sin(2 * meas_aolp)
    # 1 - cos(2 * angle difference), in [0, 2]
    err = 1.0 - (pc * mc + ps * ms)
    w = meas_dolp * (meas_dolp > dolp_min)
    if mask is not None:
        w = w * mask
    return (w * err).sum() / w.sum().clamp_min(1e-6)


def rgb_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2)


def psnr(mse: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(mse.clamp_min(1e-10))
