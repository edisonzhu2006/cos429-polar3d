# Written by hand; checked with GenAI.
from __future__ import annotations

import numpy as np

from .io import aolp_to_rgb
from .polarization import aolp, collapse_channels, dolp


def _to_srgb(x: np.ndarray, pct: float = 99.5) -> np.ndarray:
    x = np.clip(x / max(np.percentile(x, pct), 1e-6), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# hue = AoLP, value = intensity, saturation = DoLP gate
def intensity_aolp_rgb(S_rgb: np.ndarray, mode: str = "hsv_dolp") -> np.ndarray:
    Sg = collapse_channels(S_rgb)
    phi, rho = aolp(Sg), dolp(Sg)
    v = _to_srgb(S_rgb[0].mean(-1))
    rho_n = np.clip(rho / max(np.percentile(rho, 99), 1e-6), 0, 1)
    if mode == "cos_sin":
        return np.stack([v, 0.5 + 0.5 * rho_n * np.cos(2 * phi), 0.5 + 0.5 * rho_n * np.sin(2 * phi)], -1)
    hue = aolp_to_rgb(phi)
    gate = np.clip((rho - 0.01) / 0.04, 0, 1)
    sat = gate if mode == "hsv" else rho_n * gate
    return v[..., None] * ((1 - sat[..., None]) + sat[..., None] * hue)


def make_input_variants(S_rgb: np.ndarray, imgs: np.ndarray, angles_rad: np.ndarray) -> dict[str, np.ndarray]:
    s0 = S_rgb[0]
    lin = np.sqrt(S_rgb[1] ** 2 + S_rgb[2] ** 2)
    Sg = collapse_channels(S_rgb)
    phi, rho = aolp(Sg), dolp(Sg)
    k0 = int(np.argmin(np.abs(np.angle(np.exp(2j * angles_rad)))))

    return {
        "rgb_s0": _to_srgb(s0),
        "single_angle": _to_srgb(imgs[k0]),
        "glare_reduced": _to_srgb(np.clip(0.5 * (s0 - lin), 0, None)),
        "glare_only": _to_srgb(lin),
        "aolp_dolp_hsv": aolp_to_rgb(phi, rho),
        "s0_dolp_aolp": np.stack([_to_srgb(Sg[0]), np.clip(rho / max(np.percentile(rho, 99.5), 1e-6), 0, 1),
                                  phi / np.pi], axis=-1),
        "int_aolp_hsv": intensity_aolp_rgb(S_rgb, "hsv"),
        "int_aolp_hsv_dolp": intensity_aolp_rgb(S_rgb, "hsv_dolp"),
        "int_aolp_cos_sin": intensity_aolp_rgb(S_rgb, "cos_sin"),
    }
