# GenAI: written by GenAI under our direction.
"""Compare classical SfP, VGGT, and SfP disambiguated by VGGT on one polarization capture.

Methods:
    sfp_convex   run_sfp with the convexity prior for the AoLP pi ambiguity
    vggt         VGGT-1B normals/depth from the sRGB-encoded S0 (unpolarized) image
    sfp_vggt     run_sfp using VGGT normals as the reference to pick azimuth vs azimuth+pi

Scores normals (and depth if available) against gt.npz; without GT, scores the SfP
methods against VGGT instead. Writes comparison.png, metrics.json, normals_*.png and
the raw VGGT outputs (vggt.npz, vggt_normals.npy, reusable as rgb_sfp.py --ref-normals).

Usage (scripts/ must be importable for `from rgb_sfp import ...`):
    PYTHONPATH=.:scripts python scripts/vggt_compare.py --captures data/synthetic_sphere
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polar3d.eval import angular_error_map, depth_metrics, normal_metrics
from polar3d.io import load_angle_stack, normals_to_rgb, save_image
from polar3d.polarization import collapse_channels, fit_stokes
from polar3d.sfp import run_sfp
from polar3d.vggt_runner import linear_to_srgb, run_vggt

from rgb_sfp import load_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--out", default="outputs/vggt_compare")
    ap.add_argument("--ior", type=float, default=1.5)
    ap.add_argument("--reflection", choices=["diffuse", "specular"], default="diffuse")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--no-linearize", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cap, out = Path(args.captures), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    imgs, angles = load_angle_stack(cap, linearize=not args.no_linearize, max_side=args.max_side)
    S_rgb = fit_stokes(imgs, angles)
    S = collapse_channels(S_rgb)
    mask = load_mask(cap, S[0], args.max_side)

    # exposure-normalize S0 to its 99.5th percentile and sRGB-encode it: VGGT expects photo-like input
    s0_rgb = S_rgb[0] / max(np.percentile(S_rgb[0], 99.5), 1e-6)
    s0_srgb = linear_to_srgb(s0_rgb)
    print("running VGGT-1B (first run downloads ~5 GB of weights)...")
    v = run_vggt(s0_srgb, device=args.device)

    methods = {
        "sfp_convex": run_sfp(S, mask, args.ior, args.reflection),
        "vggt": {"normals": np.where(mask[..., None], v["normals"], 0), "depth": np.where(mask, v["depth"], np.nan)},
        "sfp_vggt": run_sfp(S, mask, args.ior, args.reflection, ref_normals=v["normals"]),
    }

    gt_path = cap / "gt.npz"
    g = np.load(gt_path) if gt_path.exists() else None
    m = mask & g["mask"] if g is not None else mask

    results = {}
    for name, r in methods.items():
        if g is not None:
            res = normal_metrics(r["normals"], g["normals"], m)
            if "depth" in g.files:
                res.update(depth_metrics(r["depth"], g["depth"], m))
        else:
            # no GT: VGGT becomes the reference, so it gets no score of its own
            res = normal_metrics(r["normals"], methods["vggt"]["normals"], m) if name != "vggt" else {}
        results[name] = res
        save_image(out / f"normals_{name}.png", np.where(mask[..., None], normals_to_rgb(r["normals"]), 0))
    np.save(out / "vggt_normals.npy", v["normals"])
    np.savez_compressed(out / "vggt.npz", **v)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))

    ref = "GT" if g is not None else "VGGT (no GT found)"
    cols = sorted({k for r in results.values() for k in r})
    print(f"\nscored against {ref}, {int(m.sum())} pixels")
    print(f"{'method':<12}" + "".join(f"{c:>22}" for c in cols))
    for name, r in results.items():
        print(f"{name:<12}" + "".join(f"{r[c]:>22.2f}" if c in r else f"{'-':>22}" for c in cols))

    # figure: column 0 = input and reference normals; then per method, predicted normals over error map
    ref_n = g["normals"] if g is not None else v["normals"]
    names = list(methods)
    fig, ax = plt.subplots(2, len(names) + 1, figsize=(3.2 * (len(names) + 1), 6.4))
    ax[0, 0].imshow(np.clip(s0_srgb, 0, 1))
    ax[0, 0].set_title("input (S0)")
    ax[1, 0].imshow(np.where(m[..., None], normals_to_rgb(ref_n), 0))
    ax[1, 0].set_title(f"reference: {ref.split()[0]}")
    for i, name in enumerate(names, start=1):
        n = methods[name]["normals"]
        ax[0, i].imshow(np.where(mask[..., None], normals_to_rgb(n), 0))
        ax[0, i].set_title(name)
        im = ax[1, i].imshow(angular_error_map(n, ref_n, m), cmap="magma", vmin=0, vmax=45)
        ax[1, i].set_title(f"err, mean {results[name].get('normal_mean_deg', float('nan')):.1f} deg")
    for a in ax.ravel():
        a.axis("off")
    fig.colorbar(im, ax=ax[1, :].tolist(), shrink=0.8, label="angular error (deg)")
    fig.savefig(out / "comparison.png", dpi=120, bbox_inches="tight")
    print(f"\nwrote {out}/comparison.png, metrics.json, normals_*.png, vggt.npz")


if __name__ == "__main__":
    main()
