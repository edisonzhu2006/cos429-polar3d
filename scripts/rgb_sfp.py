"""Pipeline B: RGB camera + rotating linear polarizer -> AoLP/DoLP -> normals -> depth.

    python scripts/rgb_sfp.py --captures data/synthetic_sphere --out outputs/sphere_sfp

Input folder: >= 3 images named *_<angle_deg>.png (e.g. pol_000.png ... pol_135.png),
same camera pose, only the polarizer rotated. Optional mask.png (white = object)
and gt.npz (from make_synthetic.py) for evaluation.
"""
import argparse
from pathlib import Path

import numpy as np

from polar3d.io import aolp_to_rgb, load_angle_stack, load_image, normals_to_rgb, save_image
from polar3d.polarization import aolp, collapse_channels, dolp, fit_stokes
from polar3d.sfp import (angular_error_deg, disambiguate_convex, disambiguate_with_reference,
                         frankot_chellappa, normals_from_angles, zenith_from_diffuse_dolp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--out", default="outputs/sfp")
    ap.add_argument("--ior", type=float, default=1.5, help="refractive index (1.4-1.6 for most plastics)")
    ap.add_argument("--reflection", choices=["diffuse", "specular"], default="diffuse")
    ap.add_argument("--channel", choices=["mean", "green"], default="mean")
    ap.add_argument("--ref-normals", help=".npy (H,W,3) OpenCV-frame normals to resolve the pi ambiguity, e.g. from the NeRF")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--no-linearize", action="store_true", help="inputs are already linear (raw/TIFF)")
    args = ap.parse_args()

    cap = Path(args.captures)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    imgs, angles = load_angle_stack(cap, linearize=not args.no_linearize, max_side=args.max_side)
    S = collapse_channels(fit_stokes(imgs, angles), args.channel)
    phi, rho = aolp(S), dolp(S)

    if (cap / "mask.png").exists():
        mask = load_image(cap / "mask.png", linearize=False, max_side=args.max_side)[..., 0] > 0.5
    else:
        mask = S[0] > 0.05 * S[0].max()

    if args.ref_normals:
        az = disambiguate_with_reference(phi, np.load(args.ref_normals), args.reflection)
    else:
        az = disambiguate_convex(phi, mask, args.reflection)
    if args.reflection == "diffuse":
        zen = zenith_from_diffuse_dolp(rho, args.ior)
    else:
        # specular DoLP is not invertible without extra info; use a fixed guess and let the NeRF fix it
        zen = np.full_like(rho, np.radians(45.0))
    n = normals_from_angles(az, zen)
    n[~mask] = 0.0
    z = frankot_chellappa(n, mask)

    save_image(out / "s0.png", S[0] / max(S[0].max(), 1e-6))
    save_image(out / "dolp.png", rho / max(rho[mask].max(), 1e-6))
    save_image(out / "aolp.png", aolp_to_rgb(phi, rho))
    save_image(out / "normals.png", np.where(mask[..., None], normals_to_rgb(n), 0))
    zn = (z - np.nanmin(z)) / max(np.nanmax(z) - np.nanmin(z), 1e-6)
    save_image(out / "depth.png", 1.0 - zn)  # brighter = closer
    np.savez_compressed(out / "result.npz", S=S, aolp=phi, dolp=rho, normals=n, depth=z, mask=mask)

    gt = cap / "gt.npz"
    if gt.exists():
        g = np.load(gt)
        m = mask & g["mask"]
        err = angular_error_deg(n, g["normals"], m)
        print(f"mean normal angular error: {err:.2f} deg")
    print(f"outputs written to {out}")


if __name__ == "__main__":
    main()
