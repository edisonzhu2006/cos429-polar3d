# GenAI: written by GenAI under our direction.
"""Generate a toy analytic polarization dataset: a diffuse sphere seen through a rotating polarizer.

Writes one sRGB PNG per polarizer angle (pol_000.png, pol_045.png, ...) plus gt.npz with
GT normals, depth and mask, in the same layout rgb_sfp.py / vggt_*.py read from --captures.

Usage:
    python scripts/make_synthetic.py --out data/synthetic_sphere --size 256 --angles 0 45 90 135
"""
import argparse
from pathlib import Path

import numpy as np

from polar3d.io import save_image
from polar3d.synthetic import render_polarized, sphere


def linear_to_srgb(x):
    """Standard sRGB transfer curve, so the PNGs look like ordinary camera output (loaders re-linearize)."""
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_sphere")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--angles", type=float, nargs="+", default=[0, 45, 90, 135])
    ap.add_argument("--noise", type=float, default=0.005)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n, depth, mask = sphere(args.size, args.size)
    imgs = render_polarized(n, mask, np.radians(args.angles), noise_std=args.noise)
    for a, im in zip(args.angles, imgs):
        save_image(out / f"pol_{int(round(a)):03d}.png", linear_to_srgb(im))
    np.savez_compressed(out / "gt.npz", normals=n, depth=depth, mask=mask)
    print(f"wrote {len(imgs)} images + gt.npz to {out}")


if __name__ == "__main__":
    main()
