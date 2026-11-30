"""Ray generation and volume rendering (NeRF / OpenGL camera convention: x right, y up, z back)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import PolarNeRF, density_normals


def get_rays(H: int, W: int, focal: float, c2w: torch.Tensor):
    """c2w: (3, 4) or (4, 4). Returns rays_o, rays_d of shape (H, W, 3)."""
    j, i = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    dirs = torch.stack([(i - 0.5 * W + 0.5) / focal, -(j - 0.5 * H + 0.5) / focal, -torch.ones_like(i)], dim=-1)
    rays_d = dirs @ c2w[:3, :3].T
    rays_o = c2w[:3, 3].expand_as(rays_d)
    return rays_o, rays_d


def world_normals_to_image_azimuth(n_world: torch.Tensor, c2w_rot: torch.Tensor) -> torch.Tensor:
    """World normals (N, 3) + per-ray camera rotations (N, 3, 3) -> azimuth in the OpenCV image plane.

    The image-plane azimuth is what AoLP measures (mod pi), using the convention in
    polar3d/polarization.py (angle from image +x toward image +y, y pointing down).
    """
    n_cam = torch.einsum("nji,nj->ni", c2w_rot, n_world)  # R^T n, OpenGL camera frame
    x_cv, y_cv = n_cam[:, 0], -n_cam[:, 1]  # OpenGL -> OpenCV flips y (and z)
    return torch.atan2(y_cv, x_cv)


def render_rays(model: PolarNeRF, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float,
                n_samples: int = 64, perturb: bool = True, white_bkgd: bool = False, with_normals: bool = True):
    """Volume-render a batch of rays. Returns dict with rgb, depth, acc, and (optionally) normal."""
    N = rays_o.shape[0]
    t = torch.linspace(0.0, 1.0, n_samples, device=rays_o.device)
    z = near * (1 - t) + far * t
    z = z.expand(N, n_samples)
    if perturb:
        mids = 0.5 * (z[:, 1:] + z[:, :-1])
        upper = torch.cat([mids, z[:, -1:]], -1)
        lower = torch.cat([z[:, :1], mids], -1)
        z = lower + (upper - lower) * torch.rand_like(z)
    pts = rays_o[:, None, :] + rays_d[:, None, :] * z[..., None]
    dirs = F.normalize(rays_d, dim=-1)[:, None, :].expand_as(pts)

    flat_p, flat_d = pts.reshape(-1, 3), dirs.reshape(-1, 3)
    if with_normals:
        sigma, rgb, nrm = density_normals(model, flat_p, flat_d)
        nrm = nrm.reshape(N, n_samples, 3)
    else:
        sigma, rgb = model(flat_p, flat_d)
    sigma = sigma.reshape(N, n_samples)
    rgb = rgb.reshape(N, n_samples, 3)

    delta = torch.cat([z[:, 1:] - z[:, :-1], torch.full_like(z[:, :1], 1e10)], -1)
    delta = delta * rays_d.norm(dim=-1, keepdim=True)
    alpha = 1.0 - torch.exp(-sigma * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], -1), -1)[:, :-1]
    w = alpha * trans

    out = {
        "rgb": (w[..., None] * rgb).sum(1),
        "depth": (w * z).sum(1),
        "acc": w.sum(1),
        "weights": w,
    }
    if white_bkgd:
        out["rgb"] = out["rgb"] + (1.0 - out["acc"][:, None])
    if with_normals:
        out["normal"] = F.normalize((w[..., None] * nrm).sum(1), dim=-1, eps=1e-6)
    return out
