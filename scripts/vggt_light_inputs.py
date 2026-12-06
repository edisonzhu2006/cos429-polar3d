# GenAI: co-written with GenAI; we designed the experiment and iterated on the code with it.
"""Q1 under active lighting: VGGT input variants built from the monitor (lighting B) captures.

Extends vggt_inputs.py with encodings that need several polarized-light renders
(Lnone + L000/L045/L090/L135 per capture, see light_angles.py):

    rgb, glare_only, int_aolp_*   passive encodings of the unpolarized (Lnone) capture
    crossed / parallel            synthetic cross- and co-polarized images: the
                                  analyzer-orthogonal / -parallel component averaged
                                  over the four light angles
    diattenuation                 Mueller diattenuation axis psi as hue, |D| as saturation

Each variant is run through VGGT and scored against Lnone/gt.npz (depth Pearson r,
depth RMSE, normal error). Writes per-capture figure and input PNGs, metrics.json, and
summary tables grouped by material and camera perspective.

Usage (run from scripts/; defaults are relative to it):
    cd scripts && PYTHONPATH=..:. python vggt_light_inputs.py --root ../data/mitsuba --out ../outputs/q1_monitor
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polar3d.eval import depth_metrics, normal_metrics
from polar3d.inputs import _to_srgb, intensity_aolp_rgb
from polar3d.io import aolp_to_rgb, normals_to_rgb, save_image
from polar3d.vggt_runner import run_vggt

from light_angles import LIGHTS, calibrate_light_angles, fit_mueller

VARIANTS = ["rgb", "glare_only", "int_aolp_hsv", "int_aolp_hsv_dolp", "int_aolp_cos_sin",
            "crossed", "parallel", "diattenuation"]


def make_variants(cap: Path, mask: np.ndarray) -> dict:
    """Build every VARIANTS image (H, W, 3, in [0, 1]) for one monitor capture."""
    S = {L: np.load(cap / L / "stokes.npz")["S"].astype(np.float64) for L in ["Lnone"] + LIGHTS}
    theta = calibrate_light_angles(cap, mask)
    s_none = S["Lnone"]
    # intensity through an ideal analyzer at theta+90 (crossed) or theta (parallel):
    # 0.5 * (S0 -/+ S1 cos 2t -/+ S2 sin 2t), averaged over the four light settings
    crossed =np.mean([0.5 * (S[L][0] - S[L][1] * np.cos(2 * t) - S[L][2] * np.sin(2 * t))
                       for L, t in zip(LIGHTS, theta)], axis=0)
    parallel = np.mean([0.5 * (S[L][0] + S[L][1] * np.cos(2 * t) + S[L][2] * np.sin(2 * t))
                        for L, t in zip(LIGHTS, theta)], axis=0)
    M = fit_mueller(cap, theta)
    m00 = np.maximum(M[..., 0, 0], 1e-9)
    D = np.clip(np.hypot(M[..., 0, 1], M[..., 0, 2]) / m00, 0, 1)
    # zero out |D| where almost no monitor light arrives, since the fit is noise there
    D = np.where(m00 > 0.01 * np.percentile(m00, 99), D, 0)
    psi = np.mod(0.5 * np.arctan2(M[..., 0, 2], M[..., 0, 1]), np.pi)
    return {
        "rgb": _to_srgb(s_none[0]),
        "glare_only": _to_srgb(np.sqrt(s_none[1] ** 2 + s_none[2] ** 2)),
        "int_aolp_hsv": intensity_aolp_rgb(s_none, "hsv"),
        "int_aolp_hsv_dolp": intensity_aolp_rgb(s_none, "hsv_dolp"),
        "int_aolp_cos_sin": intensity_aolp_rgb(s_none, "cos_sin"),
        "crossed": _to_srgb(np.clip(crossed, 0, None)),
        "parallel": _to_srgb(np.clip(parallel, 0, None)),
        "diattenuation": aolp_to_rgb(psi, D),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="../data/mitsuba")
    ap.add_argument("--out", default="../outputs/q1_monitor")
    ap.add_argument("--perspectives", nargs="+", default=["", "_az+0_el15", "_az+0_el50"],
                    help="capture-name suffixes; '' = default view (az 0, el 30)")
    ap.add_argument("--materials", nargs="+", default=["glass", "black"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    rows = {}
    for scene in sorted(Path(args.root).glob("*_monitor")):
        for mat in args.materials:
            for p in args.perspectives:
                cap = scene / f"{mat}_v000{p}"
                # skip captures that lack the full multi-light set
                if not (cap / "L135" / "stokes.npz").exists():
                    continue
                g = np.load(cap / "Lnone" / "gt.npz")
                m = g["mask"]
                imgs = make_variants(cap, m)
                key = f"{scene.name.replace('_monitor', '')}/{cap.name}"
                rows[key], preds = {}, {}
                for name, img in imgs.items():
                    v = run_vggt(np.clip(img, 0, 1), device=args.device)
                    preds[name] = v
                    r = normal_metrics(v["normals"], g["normals"], m)
                    r.update(depth_metrics(v["depth"], g["depth"], m))
                    rows[key][name] = r
                print(key, "  ".join(f"{n}: r={rows[key][n]['depth_pearson_r']:.2f}" for n in imgs), flush=True)

                fig, ax = plt.subplots(2, len(imgs) + 1, figsize=(3 * (len(imgs) + 1), 6))
                ax[0, 0].axis("off")
                ax[1, 0].imshow(np.where(m[..., None], normals_to_rgb(g["normals"]), 0)); ax[1, 0].set_title("GT normals")
                for i, (name, img) in enumerate(imgs.items(), start=1):
                    ax[0, i].imshow(np.clip(img, 0, 1)); ax[0, i].set_title(name)
                    ax[1, i].imshow(np.where(m[..., None], normals_to_rgb(preds[name]["normals"]), 0))
                    r = rows[key][name]
                    ax[1, i].set_title(f"r={r['depth_pearson_r']:.2f}, n={r['normal_mean_deg']:.0f}deg", fontsize=9)
                for a in ax.ravel():
                    a.axis("off")
                fig.tight_layout(); fig.savefig(out / f"{key.replace('/', '__')}.png", dpi=60); plt.close(fig)
                for name, img in imgs.items():
                    save_image(out / f"{key.replace('/', '__')}__{name}.png", img)

    (out / "metrics.json").write_text(json.dumps(rows, indent=2))
    for metric, lab in [("depth_pearson_r", "depth Pearson r (higher = better)"),
                        ("depth_rmse_pct_range", "depth RMSE, % of depth range (lower = better)"),
                        ("normal_mean_deg", "normal error, deg (lower = better)")]:
        print(f"\n== {lab}")
        print(f"{'':26}" + "".join(f"{v[:13]:>14}" for v in VARIANTS))
        # rows per "<material> <perspective>" plus a "<material> ALL" aggregate
        groups = defaultdict(list)
        for k, r in rows.items():
            mat = k.split("/")[1].split("_")[0]
            persp = k.split("_v000")[1] or "_az+0_el30"
            groups[f"{mat} {persp[1:]}"].append(r)
            groups[f"{mat} ALL"].append(r)
        for gname in sorted(groups):
            print(f"{gname:26}" + "".join(f"{np.mean([r[v][metric] for r in groups[gname]]):>14.2f}" for v in VARIANTS))


if __name__ == "__main__":
    main()
