# Written by hand; checked with GenAI.
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

from .polarization import srgb_to_linear

_ANGLE_RE = re.compile(r"(\d+(?:\.\d+)?)$")


def load_image(path: Path, linearize: bool = True, max_side: int | None = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if max_side and max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float64) / 255.0
    return srgb_to_linear(x) if linearize else x


def load_angle_stack(folder: str | Path, linearize: bool = True, max_side: int | None = None):
    folder = Path(folder)
    items = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            continue
        m = _ANGLE_RE.search(p.stem)
        if m:
            items.append((float(m.group(1)), p))
    if len(items) < 3:
        raise FileNotFoundError(f"need >= 3 images named *_<angle>.png in {folder}")
    items.sort()
    imgs = np.stack([load_image(p, linearize, max_side) for _, p in items])
    angles = np.radians([a for a, _ in items])
    return imgs, angles


def save_image(path: str | Path, x: np.ndarray) -> None:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).save(path)


def aolp_to_rgb(phi: np.ndarray, rho: np.ndarray | None = None) -> np.ndarray:
    h = np.nan_to_num(phi / np.pi) * 6.0
    v = np.ones_like(h) if rho is None else np.clip(rho / max(float(np.nanmax(rho)), 1e-6), 0, 1)
    k = np.stack([(5 + h) % 6, (3 + h) % 6, (1 + h) % 6], axis=-1)
    rgb = 1.0 - np.clip(np.minimum(k, 4 - k), 0, 1)
    return rgb * v[..., None]


def normals_to_rgb(n: np.ndarray) -> np.ndarray:
    return 0.5 * (n + 1.0)
