"""Synthetic polarized captures with known ground truth, for testing both pipelines."""
from __future__ import annotations

import numpy as np

from .polarization import malus
from .sfp import diffuse_dolp


def sphere(H: int = 256, W: int = 256, radius_frac: float = 0.4):
    """Orthographic unit-albedo sphere. Returns (normals (H,W,3), depth (H,W), mask (H,W))."""
    r = radius_frac * min(H, W)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    x = xx - (W - 1) / 2
    y = yy - (H - 1) / 2
    d2 = x**2 + y**2
    mask = d2 < (r * 0.98) ** 2
    zc = np.sqrt(np.clip(r**2 - d2, 0, None))
    n = np.stack([x, y, -zc], axis=-1) / r
    n[~mask] = 0.0
    depth = np.where(mask, -zc, np.nan)
    return n, depth, mask


def render_polarized(normals, mask, angles_rad, n_ior: float = 1.5, albedo=(0.8, 0.6, 0.4),
                     light=(0.0, 0.0, -1.0), noise_std: float = 0.0, seed: int = 0):
    """Lambertian shading + diffuse polarization. Returns (K, H, W, 3) linear RGB images."""
    rng = np.random.default_rng(seed)
    L = np.asarray(light, dtype=np.float64)
    L = L / np.linalg.norm(L)
    shade = np.clip(normals @ L, 0, None) * mask
    zen = np.arccos(np.clip(-normals[..., 2], -1, 1))
    rho = np.where(mask, diffuse_dolp(zen, n_ior), 0.0)
    phi = np.mod(np.arctan2(normals[..., 1], normals[..., 0]), np.pi)
    imgs = []
    for t in angles_rad:
        I = malus(shade, rho, phi, t)[..., None] * np.asarray(albedo)[None, None, :]
        if noise_std > 0:
            I = I + rng.normal(0, noise_std, I.shape)
        imgs.append(np.clip(I, 0, 1))
    return np.stack(imgs)
