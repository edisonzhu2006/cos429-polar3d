"""Geometry metrics shared by all methods (SfP, VGGT, NeRF).

Normals are compared directly (they are scale-free). Depth from monocular
methods is only defined up to scale and shift (and SfP integration up to a
shift), so depth is least-squares aligned to GT on the mask before scoring.
"""
from __future__ import annotations

import numpy as np


def normals_from_points(P: np.ndarray) -> np.ndarray:
    """Camera-frame point map (H, W, 3), OpenCV convention -> unit normals facing the camera."""
    Pu = np.gradient(P, axis=1)
    Pv = np.gradient(P, axis=0)
    n = np.cross(Pv, Pu)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    flip = np.sum(n * P, axis=-1, keepdims=True) > 0  # must point back along the viewing ray
    return np.where(flip, -n, n)


def unproject_depth(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Depth (H, W) + intrinsics (3, 3) -> camera-frame points (H, W, 3)."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], axis=-1)


def align_scale_shift(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask & np.isfinite(pred) & np.isfinite(gt)
    A = np.stack([pred[m], np.ones(m.sum())], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, gt[m], rcond=None)
    return s * pred + t


def normal_metrics(n: np.ndarray, n_gt: np.ndarray, mask: np.ndarray) -> dict:
    cos = np.clip(np.sum(n * n_gt, axis=-1), -1.0, 1.0)
    e = np.degrees(np.arccos(cos))[mask]
    return {
        "normal_mean_deg": float(e.mean()),
        "normal_median_deg": float(np.median(e)),
        "pct_lt_11.25": float((e < 11.25).mean() * 100),
        "pct_lt_22.5": float((e < 22.5).mean() * 100),
        "pct_lt_30": float((e < 30).mean() * 100),
    }


def depth_metrics(z: np.ndarray, z_gt: np.ndarray, mask: np.ndarray) -> dict:
    """RMSE after scale+shift alignment, as % of GT depth range, plus Pearson r."""
    m = mask & np.isfinite(z) & np.isfinite(z_gt)
    za = align_scale_shift(z, z_gt, m)
    rng = np.ptp(z_gt[m])
    return {
        "depth_rmse_pct_range": float(np.sqrt(np.mean((za[m] - z_gt[m]) ** 2)) / rng * 100),
        "depth_pearson_r": float(np.corrcoef(z[m], z_gt[m])[0, 1]),
    }


def angular_error_map(n: np.ndarray, n_gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    e = np.degrees(np.arccos(np.clip(np.sum(n * n_gt, axis=-1), -1.0, 1.0)))
    return np.where(mask, e, np.nan)
