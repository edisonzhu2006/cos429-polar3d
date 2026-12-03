"""Q1 input variants: different polarization-derived images to feed VGGT.

Every variant is an (H, W, 3) image in [0, 1], ready for VGGT. Physical images
(S0, single angle, glare-reduced, glare-only) are linear and get exposure-normalized
and sRGB-encoded so they look like ordinary photos. False-color encodings are
used as-is.

For a reflecting surface, per pixel:
  I_max = (S0 + |S12|) / 2   brightest polarizer angle
  I_min = (S0 - |S12|) / 2   darkest polarizer angle: removes most surface reflection
  I_max - I_min = |S12|      polarized part only: mostly the reflection off the glass
where |S12| = sqrt(S1^2 + S2^2).
"""
from __future__ import annotations

import numpy as np

from .io import aolp_to_rgb
from .polarization import aolp, collapse_channels, dolp


def _to_srgb(x: np.ndarray, pct: float = 99.5) -> np.ndarray:
    x = np.clip(x / max(np.percentile(x, pct), 1e-6), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def intensity_aolp_rgb(S_rgb: np.ndarray, mode: str = "hsv_dolp") -> np.ndarray:
    """Encode intensity + AoLP (+ DoLP) of an RGB Stokes stack (3, H, W, 3) as one RGB image.

    hsv       hue = AoLP, value = intensity, full saturation
    hsv_dolp  hue = AoLP, value = intensity, saturation = DoLP: unpolarized areas look like a
              gray photo, polarized areas are tinted by their angle
    cos_sin   R = intensity, G/B = 0.5 + 0.5 * DoLP * cos/sin(2 AoLP): no hue wrap at 0/180 deg
    """
    Sg = collapse_channels(S_rgb)
    phi, rho = aolp(Sg), dolp(Sg)
    v = _to_srgb(S_rgb[0].mean(-1))  # intensity, exposure-normalized and gamma-encoded
    rho_n = np.clip(rho / max(np.percentile(rho, 99), 1e-6), 0, 1)
    if mode == "cos_sin":
        return np.stack([v, 0.5 + 0.5 * rho_n * np.cos(2 * phi), 0.5 + 0.5 * rho_n * np.sin(2 * phi)], -1)  # rho_n ~ 0 -> neutral
    hue = aolp_to_rgb(phi)  # fully saturated color for each angle
    # AoLP is undefined where light is unpolarized (it reads as 0 deg = red): fade color out there
    gate = np.clip((rho - 0.01) / 0.04, 0, 1)
    sat = gate if mode == "hsv" else rho_n * gate
    return v[..., None] * ((1 - sat[..., None]) + sat[..., None] * hue)


def make_input_variants(S_rgb: np.ndarray, imgs: np.ndarray, angles_rad: np.ndarray) -> dict[str, np.ndarray]:
    """S_rgb: (3, H, W, 3) Stokes per color channel; imgs: (K, H, W, 3) linear captures."""
    s0 = S_rgb[0]
    lin = np.sqrt(S_rgb[1] ** 2 + S_rgb[2] ** 2)
    Sg = collapse_channels(S_rgb)
    phi, rho = aolp(Sg), dolp(Sg)
    k0 = int(np.argmin(np.abs(np.angle(np.exp(2j * angles_rad)))))  # shot closest to 0 deg

    return {
        "rgb_s0": _to_srgb(s0),                              # baseline: plain photo
        "single_angle": _to_srgb(imgs[k0]),                  # one polarizer-filtered shot
        "glare_reduced": _to_srgb(np.clip(0.5 * (s0 - lin), 0, None)),
        "glare_only": _to_srgb(lin),
        "aolp_dolp_hsv": aolp_to_rgb(phi, rho),              # hue = AoLP, brightness = DoLP
        "s0_dolp_aolp": np.stack([_to_srgb(Sg[0]), np.clip(rho / max(np.percentile(rho, 99.5), 1e-6), 0, 1),
                                  phi / np.pi], axis=-1),   # channels hijacked: [intensity, DoLP, AoLP]
        "int_aolp_hsv": intensity_aolp_rgb(S_rgb, "hsv"),         # hue = AoLP, value = intensity
        "int_aolp_hsv_dolp": intensity_aolp_rgb(S_rgb, "hsv_dolp"),  # + saturation = DoLP
        "int_aolp_cos_sin": intensity_aolp_rgb(S_rgb, "cos_sin"),  # R = I, G/B = cos/sin 2 AoLP
    }
