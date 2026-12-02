"""Shape from polarization (SfP): AoLP/DoLP -> surface normals -> depth.

Normals are in the OpenCV camera frame (x right, y down, z into the scene) and
point toward the camera, so n_z < 0. Under orthographic projection a surface
Z(u, v) has normal proportional to (dZ/du, dZ/dv, -1).

Physics (Atkinson & Hancock 2006):
  * Diffuse reflection:  AoLP = normal azimuth (mod pi), DoLP is a monotone
    function of zenith angle, so it can be inverted for zenith.
  * Specular reflection: AoLP = normal azimuth + pi/2 (mod pi).
Either way azimuth is only known up to pi (the "pi ambiguity"), which needs a
prior to resolve: a convexity prior, a coarse depth, or the NeRF from pipeline A.
"""
from __future__ import annotations

import numpy as np


def diffuse_dolp(zenith: np.ndarray, n: float = 1.5) -> np.ndarray:
    """DoLP of diffusely reflected light at a given zenith angle, refractive index n."""
    s2 = np.sin(zenith) ** 2
    num = (n - 1.0 / n) ** 2 * s2
    den = 2 + 2 * n**2 - (n + 1.0 / n) ** 2 * s2 + 4 * np.cos(zenith) * np.sqrt(n**2 - s2)
    return num / den


def specular_dolp(zenith: np.ndarray, n: float = 1.5) -> np.ndarray:
    """DoLP of specularly reflected light (not monotone; peaks at Brewster's angle)."""
    s = np.sin(zenith)
    c = np.cos(zenith)
    num = 2 * s**2 * c * np.sqrt(n**2 - s**2)
    den = n**2 - s**2 - n**2 * s**2 + 2 * s**4
    return num / den


def zenith_from_diffuse_dolp(rho: np.ndarray, n: float = 1.5, lut_size: int = 4096) -> np.ndarray:
    """Invert diffuse_dolp with a lookup table (it is monotone on [0, pi/2))."""
    z = np.linspace(0.0, np.pi / 2 - 1e-4, lut_size)
    r = diffuse_dolp(z, n)
    return np.interp(np.clip(rho, 0.0, r[-1]), r, z)


def normals_from_angles(azimuth: np.ndarray, zenith: np.ndarray) -> np.ndarray:
    """(H, W) azimuth and zenith -> (H, W, 3) unit normals facing the camera."""
    sz = np.sin(zenith)
    return np.stack([sz * np.cos(azimuth), sz * np.sin(azimuth), -np.cos(zenith)], axis=-1)


def azimuth_candidates(phi: np.ndarray, reflection: str = "diffuse") -> tuple[np.ndarray, np.ndarray]:
    """Both azimuths consistent with an AoLP measurement."""
    base = phi if reflection == "diffuse" else phi + np.pi / 2
    return np.mod(base, 2 * np.pi), np.mod(base + np.pi, 2 * np.pi)


def disambiguate_convex(phi: np.ndarray, mask: np.ndarray, reflection: str = "diffuse") -> np.ndarray:
    """Pick the azimuth pointing away from the mask centroid (good for blob-like convex objects)."""
    a0, a1 = azimuth_candidates(phi, reflection)
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    H, W = phi.shape
    yy, xx = np.mgrid[0:H, 0:W]
    dx, dy = xx - cx, yy - cy
    score0 = np.cos(a0) * dx + np.sin(a0) * dy
    return np.where(score0 >= 0, a0, a1)


def disambiguate_with_reference(phi: np.ndarray, ref_normals: np.ndarray, reflection: str = "diffuse") -> np.ndarray:
    """Pick the azimuth closest to a reference normal map (e.g. rendered from the NeRF)."""
    a0, a1 = azimuth_candidates(phi, reflection)
    ref = np.arctan2(ref_normals[..., 1], ref_normals[..., 0])
    d0 = np.abs(np.angle(np.exp(1j * (a0 - ref))))
    d1 = np.abs(np.angle(np.exp(1j * (a1 - ref))))
    return np.where(d0 <= d1, a0, a1)


def frankot_chellappa(normals: np.ndarray, mask: np.ndarray | None = None, pad: int = 32) -> np.ndarray:
    """Integrate a normal map to relative depth (orthographic) with a least-squares FFT solve."""
    nz = np.where(np.abs(normals[..., 2]) < 1e-3, -1e-3, normals[..., 2])
    p = -normals[..., 0] / nz
    q = -normals[..., 1] / nz
    if mask is not None:
        p = np.where(mask, p, 0.0)
        q = np.where(mask, q, 0.0)
    p = np.pad(p, pad)
    q = np.pad(q, pad)
    H, W = p.shape
    wx = 2 * np.pi * np.fft.fftfreq(W)[None, :]
    wy = 2 * np.pi * np.fft.fftfreq(H)[:, None]
    denom = wx**2 + wy**2
    denom[0, 0] = 1.0
    Z = (-1j * wx * np.fft.fft2(p) - 1j * wy * np.fft.fft2(q)) / denom
    Z[0, 0] = 0.0
    z = np.real(np.fft.ifft2(Z))[pad:-pad, pad:-pad]
    if mask is not None:
        z = z - z[mask].mean()
        z = np.where(mask, z, np.nan)
    return z


def run_sfp(S: np.ndarray, mask: np.ndarray, ior: float = 1.5, reflection: str = "diffuse",
            ref_normals: np.ndarray | None = None) -> dict:
    """Grayscale Stokes (3, H, W) -> dict(aolp, dolp, azimuth, normals, depth)."""
    from .polarization import aolp, dolp

    phi, rho = aolp(S), dolp(S)
    if ref_normals is not None:
        az = disambiguate_with_reference(phi, ref_normals, reflection)
    else:
        az = disambiguate_convex(phi, mask, reflection)
    if reflection == "diffuse":
        zen = zenith_from_diffuse_dolp(rho, ior)
    else:
        # specular DoLP is not invertible without extra info; fixed guess, refine with NeRF/VGGT
        zen = np.full_like(rho, np.radians(45.0))
    n = normals_from_angles(az, zen)
    n[~mask] = 0.0
    return {"aolp": phi, "dolp": rho, "azimuth": az, "normals": n, "depth": frankot_chellappa(n, mask)}


def angular_error_deg(n_pred: np.ndarray, n_gt: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean angular error between two normal maps, in degrees."""
    cos = np.clip(np.sum(n_pred * n_gt, axis=-1), -1.0, 1.0)
    err = np.degrees(np.arccos(cos))
    return float(err[mask].mean() if mask is not None else err.mean())


# ---------------------------------------------------------------- Q2: fuse AoLP with a reference (VGGT)

def _wrap(a: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * a))


def fuse_azimuth(phi: np.ndarray, rho: np.ndarray, ref_normals: np.ndarray, model: str = "specular",
                 rho_lo: float | None = None, rho_hi: float | None = None) -> np.ndarray:
    """Replace the reference normals' azimuth with the AoLP azimuth; keep the reference zenith.

    model: "diffuse"  azimuth = AoLP (+ pi)
           "specular" azimuth = AoLP + pi/2 (+ pi)
           "either"   any of the 4 (glass mixes reflected and transmitted light, whose AoLPs
                      differ by 90 deg); the reference picks per pixel. Corrects at most 45 deg.
    The candidate closest to the reference azimuth wins. With rho_lo/rho_hi, the correction
    is weighted by DoLP: none below rho_lo, full above rho_hi (AoLP is noise when DoLP ~ 0).
    """
    ref_az = np.arctan2(ref_normals[..., 1], ref_normals[..., 0])
    ref_zen = np.arccos(np.clip(-ref_normals[..., 2], -1, 1))
    step, offset = {"diffuse": (np.pi, 0.0), "specular": (np.pi, np.pi / 2), "either": (np.pi / 2, 0.0)}[model]
    d = _wrap(phi + offset - ref_az)
    d = d - step * np.round(d / step)  # nearest candidate, as a signed correction
    if rho_lo is not None:
        d = d * np.clip((rho - rho_lo) / max(rho_hi - rho_lo, 1e-6), 0, 1)
    return normals_from_angles(ref_az + d, ref_zen)
