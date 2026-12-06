# GenAI: written by GenAI under our direction.
"""Classical shape-from-polarization on a stack of polarizer-angle photos.

Loads pol_<deg>.png images from --captures, fits per-pixel Stokes (S0, S1, S2), and runs
polar3d.sfp.run_sfp: AoLP gives the normal azimuth (up to the pi ambiguity, resolved by a
convexity prior or by --ref-normals such as VGGT's), DoLP gives the zenith via the Fresnel
model at --ior, and normals are integrated to depth.

Writes s0/dolp/aolp/normals/depth PNGs and result.npz to --out. If the capture directory
has gt.npz, prints the mean normal angular error on the overlap of both masks.

Usage:
    python scripts/rgb_sfp.py --captures data/synthetic_sphere --out outputs/sfp --ior 1.5
"""
import argparse
from pathlib import Path

import numpy as np

from polar3d.io import aolp_to_rgb, load_angle_stack, load_image, normals_to_rgb, save_image
from polar3d.polarization import collapse_channels, fit_stokes
from polar3d.sfp import angular_error_deg, run_sfp


def load_mask(cap: Path, S0: np.ndarray, max_side: int | None) -> np.ndarray:
    """Object mask from mask.png if present, else a 5%-of-max intensity threshold on S0."""
    if (cap / "mask.png").exists():
        return load_image(cap / "mask.png", linearize=False, max_side=max_side)[..., 0] > 0.5
    return S0 > 0.05 * S0.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--out", default="outputs/sfp")
    ap.add_argument("--ior", type=float, default=1.5, help="refractive index (1.4-1.6 for most plastics)")
    ap.add_argument("--reflection", choices=["diffuse", "specular"], default="diffuse")
    ap.add_argument("--channel", choices=["mean", "green"], default="mean")
    ap.add_argument("--ref-normals", help=".npy (H,W,3) OpenCV-frame normals to resolve the pi ambiguity, e.g. from VGGT")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--no-linearize", action="store_true", help="inputs are already linear (raw/TIFF)")
    args = ap.parse_args()

    cap = Path(args.captures)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    imgs, angles = load_angle_stack(cap, linearize=not args.no_linearize, max_side=args.max_side)
    S = collapse_channels(fit_stokes(imgs, angles), args.channel)
    mask = load_mask(cap, S[0], args.max_side)
    ref = np.load(args.ref_normals) if args.ref_normals else None
    r = run_sfp(S, mask, args.ior, args.reflection, ref)
    n, z, phi, rho = r["normals"], r["depth"], r["aolp"], r["dolp"]

    save_image(out / "s0.png", S[0] / max(S[0].max(), 1e-6))
    save_image(out / "dolp.png", rho / max(rho[mask].max(), 1e-6))
    save_image(out / "aolp.png", aolp_to_rgb(phi, rho))
    save_image(out / "normals.png", np.where(mask[..., None], normals_to_rgb(n), 0))
    zn = (z - np.nanmin(z)) / max(np.nanmax(z) - np.nanmin(z), 1e-6)
    # inverted so nearer surfaces render brighter
    save_image(out / "depth.png", 1.0 - zn)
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
