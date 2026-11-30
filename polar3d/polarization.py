"""Linear polarization basics: Stokes fitting, DoLP, AoLP, Malus synthesis.

Conventions (used everywhere in this repo):
  * Image frame is OpenCV: x right, y down.
  * Polarizer angle theta and AoLP are measured from the image +x axis toward
    image +y, in radians, and AoLP lives in [0, pi).
  * Intensity behind a linear polarizer at angle theta:
        I(theta) = 0.5 * (S0 + S1 cos 2theta + S2 sin 2theta)

If your polarizer's 0 deg mark is not aligned with image +x, or it rotates the
other way, calibrate an offset/sign once (see docs/plan.md) and apply it to the
angles before calling these functions.
"""
from __future__ import annotations

import numpy as np


def stokes_design_matrix(angles_rad: np.ndarray) -> np.ndarray:
    """Rows [0.5, 0.5 cos 2t, 0.5 sin 2t] so that I = A @ [S0, S1, S2]."""
    a = np.asarray(angles_rad, dtype=np.float64).reshape(-1)
    return 0.5 * np.stack([np.ones_like(a), np.cos(2 * a), np.sin(2 * a)], axis=1)


def fit_stokes(images: np.ndarray, angles_rad: np.ndarray) -> np.ndarray:
    """Least-squares Stokes fit from >= 3 polarizer angles (any angles, not just 0/45/90/135).

    images: (K, H, W) or (K, H, W, C) intensities, linear (not gamma encoded).
    returns: (3, H, W) or (3, H, W, C) array of S0, S1, S2.
    """
    imgs = np.asarray(images, dtype=np.float64)
    k = imgs.shape[0]
    if k < 3:
        raise ValueError("need at least 3 polarizer angles to fit S0, S1, S2")
    A = stokes_design_matrix(angles_rad)
    if A.shape[0] != k:
        raise ValueError(f"{k} images but {A.shape[0]} angles")
    flat = imgs.reshape(k, -1)
    S, *_ = np.linalg.lstsq(A, flat, rcond=None)
    return S.reshape((3,) + imgs.shape[1:])


def stokes_from_four(i0, i45, i90, i135) -> np.ndarray:
    """Closed form for the standard 0/45/90/135 set (e.g. a Sony IMX250MZR/MYR sensor)."""
    s0 = 0.5 * (i0 + i45 + i90 + i135)
    s1 = i0 - i90
    s2 = i45 - i135
    return np.stack([s0, s1, s2])


def dolp(S: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Degree of linear polarization in [0, 1]."""
    return np.clip(np.sqrt(S[1] ** 2 + S[2] ** 2) / (S[0] + eps), 0.0, 1.0)


def aolp(S: np.ndarray) -> np.ndarray:
    """Angle of linear polarization in [0, pi)."""
    return np.mod(0.5 * np.arctan2(S[2], S[1]), np.pi)


def malus(s0, rho, phi, theta) -> np.ndarray:
    """Synthesize the intensity seen through a polarizer at angle theta."""
    return 0.5 * s0 * (1.0 + rho * np.cos(2.0 * (theta - phi)))


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Undo sRGB gamma. Phone/DSLR JPEGs must be linearized before fitting Stokes."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def collapse_channels(S: np.ndarray, mode: str = "mean") -> np.ndarray:
    """Reduce an RGB Stokes stack (3, H, W, 3) to grayscale (3, H, W).

    'mean' averages Stokes vectors across channels (better SNR than averaging AoLP).
    'green' uses G only (highest SNR on Bayer sensors).
    """
    if S.ndim == 3:
        return S
    if mode == "mean":
        return S.mean(axis=-1)
    if mode == "green":
        return S[..., 1]
    raise ValueError(mode)
