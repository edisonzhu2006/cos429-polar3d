"""Run VGGT (Wang et al., CVPR 2025) on a single image and return depth, points, normals.

Install: uv pip install -e ".[vggt]"   (weights: facebook/VGGT-1B, ~5 GB, downloaded on first use)

VGGT expects ordinary (gamma-encoded) photos in [0, 1], with width 518 and both
sides divisible by 14. We resize to that grid, run the model, then resample the
outputs back to the input resolution so they line up pixel-for-pixel with SfP and GT.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn.functional as F

from .eval import normals_from_points, unproject_depth

_MODEL = None


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_vggt(device: str | None = None):
    global _MODEL
    if _MODEL is None:
        from vggt.models.vggt import VGGT

        _MODEL = VGGT.from_pretrained("facebook/VGGT-1B").to(device or _device()).eval()
    return _MODEL


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


@torch.no_grad()
def run_vggt(image_srgb: np.ndarray, width: int = 518, device: str | None = None) -> dict:
    """image_srgb: (H, W, 3) in [0, 1]. Returns depth, depth_conf, points, normals (all at H x W), K."""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    dev = device or _device()
    model = load_vggt(dev)
    H, W = image_srgb.shape[:2]
    h = max(14, int(round(H * width / W / 14)) * 14)
    x = torch.from_numpy(image_srgb).float().permute(2, 0, 1)[None]
    x = F.interpolate(x, size=(h, width), mode="bilinear", align_corners=False).clamp(0, 1).to(dev)

    use_bf16 = dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        pred = model(x)  # [S, 3, H, W] -> batch dim added inside
    _, K = pose_encoding_to_extri_intri(pred["pose_enc"], (h, width))
    depth = pred["depth"][0, 0, ..., 0].float().cpu().numpy()
    conf = pred["depth_conf"][0, 0].float().cpu().numpy()
    K = K[0, 0].float().cpu().numpy()

    P = unproject_depth(depth, K)
    n = normals_from_points(P)

    def up(a):  # (h, w, C) -> (H, W, C)
        t = torch.from_numpy(np.ascontiguousarray(a)).float().permute(2, 0, 1)[None]
        return F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()

    n_up = up(n)
    n_up /= np.maximum(np.linalg.norm(n_up, axis=-1, keepdims=True), 1e-12)
    # rescale intrinsics to the original grid (for anyone who wants to re-unproject)
    K_up = K.copy()
    K_up[0] *= W / width
    K_up[1] *= H / h
    return {
        "depth": up(depth[..., None])[..., 0],
        "depth_conf": up(conf[..., None])[..., 0],
        "points": up(P),
        "normals": n_up,
        "K": K_up,
    }


@torch.no_grad()
def run_vggt_multi(images_srgb: list, width: int = 518, device: str | None = None) -> dict:
    """Several views of one scene in one VGGT pass. Returns world points (S, H, W, 3) in the
    first camera's frame (depth unprojected with the predicted cameras), depth and confidence."""
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    dev = device or _device()
    model = load_vggt(dev)
    H, W = images_srgb[0].shape[:2]
    h = max(14, int(round(H * width / W / 14)) * 14)
    x = torch.stack([torch.from_numpy(np.ascontiguousarray(im)).float().permute(2, 0, 1) for im in images_srgb])
    x = F.interpolate(x, size=(h, width), mode="bilinear", align_corners=False).clamp(0, 1).to(dev)
    use_bf16 = dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        pred = model(x)
    E, K = pose_encoding_to_extri_intri(pred["pose_enc"], (h, width))
    depth = pred["depth"][0].float().cpu().numpy()  # (S, h, w, 1)
    conf = pred["depth_conf"][0].float().cpu().numpy()
    P = unproject_depth_map_to_point_map(depth, E[0].float().cpu().numpy(), K[0].float().cpu().numpy())

    def up(a):  # (S, h, w, C) -> (S, H, W, C)
        t = torch.from_numpy(np.ascontiguousarray(a)).float().permute(0, 3, 1, 2)
        return F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).numpy()

    Ks = K[0].float().cpu().numpy().copy()  # intrinsics rescaled to the input grid
    Ks[:, 0] *= W / width
    Ks[:, 1] *= H / h
    return {"points": up(P), "depth": up(depth)[..., 0], "conf": up(conf[..., None])[..., 0],
            "extrinsics": E[0].float().cpu().numpy(), "intrinsics": Ks}
