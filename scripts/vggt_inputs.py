"""Q1: does feeding VGGT polarization-derived images improve 3D accuracy?

    cd scripts && python vggt_inputs.py --captures ../data/glass_cup_v0 --out ../outputs/q1_glass_cup_v0

Runs VGGT-1B once per input variant (polar3d/inputs.py) on the same view and,
if gt.npz (normals, depth, mask) exists, scores each against it. Run the same
command on the opaque twin capture for the control.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polar3d.eval import angular_error_map, depth_metrics, normal_metrics
from polar3d.inputs import make_input_variants
from polar3d.io import load_angle_stack, normals_to_rgb, save_image
from polar3d.polarization import fit_stokes
from polar3d.vggt_runner import run_vggt

from rgb_sfp import load_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--out", default="outputs/q1")
    ap.add_argument("--variants", nargs="*", help="subset of variant names (default: all)")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--no-linearize", action="store_true", help="inputs are raw/linear (e.g. polarization camera)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cap, out = Path(args.captures), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs, angles = load_angle_stack(cap, linearize=not args.no_linearize, max_side=args.max_side)
    S_rgb = fit_stokes(imgs, angles)
    variants = make_input_variants(S_rgb, imgs, angles)
    if args.variants:
        variants = {k: variants[k] for k in args.variants}
    mask = load_mask(cap, S_rgb[0].mean(-1), args.max_side)
    g = np.load(cap / "gt.npz") if (cap / "gt.npz").exists() else None
    m = mask & g["mask"] if g is not None else mask

    results, preds = {}, {}
    for name, img in variants.items():
        print(f"VGGT on {name}...")
        v = run_vggt(img, device=args.device)
        preds[name] = v
        save_image(out / f"input_{name}.png", img)
        save_image(out / f"normals_{name}.png", np.where(mask[..., None], normals_to_rgb(v["normals"]), 0))
        np.savez_compressed(out / f"vggt_{name}.npz", **v)
        if g is not None:
            r = normal_metrics(v["normals"], g["normals"], m)
            if "depth" in g.files:
                r.update(depth_metrics(v["depth"], g["depth"], m))
            results[name] = r
    (out / "metrics.json").write_text(json.dumps(results, indent=2))

    if results:
        cols = ["normal_mean_deg", "normal_median_deg", "pct_lt_11.25", "depth_rmse_pct_range", "depth_pearson_r"]
        cols = [c for c in cols if c in next(iter(results.values()))]
        print(f"\n{'input':<16}" + "".join(f"{c:>22}" for c in cols))
        for name, r in results.items():
            print(f"{name:<16}" + "".join(f"{r[c]:>22.2f}" for c in cols))

    # figure: input / predicted normals / error (if GT)
    rows = 3 if g is not None else 2
    names = list(variants)
    fig, ax = plt.subplots(rows, len(names), figsize=(3 * len(names), 3 * rows), squeeze=False)
    for i, name in enumerate(names):
        ax[0, i].imshow(variants[name])
        ax[0, i].set_title(name, fontsize=9)
        ax[1, i].imshow(np.where(mask[..., None], normals_to_rgb(preds[name]["normals"]), 0))
        if g is not None:
            im = ax[2, i].imshow(angular_error_map(preds[name]["normals"], g["normals"], m), cmap="magma", vmin=0, vmax=45)
            ax[2, i].set_title(f"{results[name]['normal_mean_deg']:.1f} deg", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    if g is not None:
        fig.colorbar(im, ax=ax[2, :].tolist(), shrink=0.8, label="normal error (deg)")
    fig.savefig(out / "q1_inputs.png", dpi=110, bbox_inches="tight")
    print(f"\nwrote {out}/q1_inputs.png and metrics.json")


if __name__ == "__main__":
    main()
