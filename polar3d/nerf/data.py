"""Multi-view polarized dataset for the NeRF. Format: docs/data_format.md."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..io import load_image
from ..polarization import aolp, collapse_channels, dolp, fit_stokes
from .render import get_rays


def load_polar_scene(root: str | Path, downscale: int = 1, linearize: bool = True):
    """Returns a dict of flat per-ray tensors: rays_o, rays_d, c2w_rot, rgb, aolp, dolp, plus H, W, focal."""
    root = Path(root)
    meta = json.loads((root / "transforms.json").read_text())
    rays_o, rays_d, rots, rgbs, aolps, dolps = [], [], [], [], [], []
    H = W = focal = None
    for fr in meta["frames"]:
        angles = sorted(fr["images"], key=float)
        imgs = []
        for a in angles:
            im = load_image(root / fr["images"][a], linearize=linearize)
            if downscale > 1:
                im = im[::downscale, ::downscale]
            imgs.append(im)
        imgs = np.stack(imgs)
        S = fit_stokes(imgs, np.radians([float(a) for a in angles]))  # (3, H, W, 3)
        Sg = collapse_channels(S)
        H, W = imgs.shape[1:3]
        focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
        c2w = torch.tensor(fr["transform_matrix"], dtype=torch.float32)
        o, d = get_rays(H, W, focal, c2w)
        rays_o.append(o.reshape(-1, 3))
        rays_d.append(d.reshape(-1, 3))
        rots.append(c2w[:3, :3].expand(H * W, 3, 3))
        # unpolarized color = S0 per channel (S0 = total intensity; keep it in [0, 1])
        rgbs.append(torch.from_numpy(np.clip(S[0], 0, 1).reshape(-1, 3)).float())
        aolps.append(torch.from_numpy(aolp(Sg).reshape(-1)).float())
        dolps.append(torch.from_numpy(dolp(Sg).reshape(-1)).float())
    cat = lambda xs: torch.cat(xs, 0)
    return {
        "rays_o": cat(rays_o), "rays_d": cat(rays_d), "c2w_rot": cat(rots),
        "rgb": cat(rgbs), "aolp": cat(aolps), "dolp": cat(dolps),
        "H": H, "W": W, "focal": float(focal),
        "near": float(meta.get("near", 2.0)), "far": float(meta.get("far", 6.0)),
        "n_views": len(meta["frames"]),
    }
