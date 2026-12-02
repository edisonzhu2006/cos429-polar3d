"""Q2: correct VGGT normals with measured AoLP, scored against GT.

Reuses VGGT predictions saved by vggt_inputs.py, so VGGT does not run again:

    python scripts/q2_fusion.py --captures data/mitsuba --q1 outputs/mitsuba_q1 --variant rgb_s0

Methods (all keep VGGT's zenith; only the azimuth comes from polarization):
  vggt            VGGT alone
  az_spec         AoLP azimuth, specular model (AoLP + 90), VGGT resolves the 180 deg flip
  az_diff         AoLP azimuth, diffuse model
  az_either       4 candidates (reflected vs transmitted light), VGGT picks per pixel
  az_either_conf  az_either weighted by DoLP (no correction where DoLP is low)
  oracle_*        same model, but GT picks the candidate and supplies zenith: how much
                  information AoLP carries at all (an upper bound, not a method)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from polar3d.eval import normal_metrics
from polar3d.io import load_angle_stack
from polar3d.polarization import aolp, collapse_channels, dolp, fit_stokes
from polar3d.sfp import fuse_azimuth


def methods(phi, rho, vn, gn):
    return {
        "vggt": vn,
        "az_spec": fuse_azimuth(phi, rho, vn, "specular"),
        "az_diff": fuse_azimuth(phi, rho, vn, "diffuse"),
        "az_either": fuse_azimuth(phi, rho, vn, "either"),
        "az_either_conf": fuse_azimuth(phi, rho, vn, "either", rho_lo=0.02, rho_hi=0.15),
        "oracle_spec": fuse_azimuth(phi, rho, gn, "specular"),
        "oracle_either": fuse_azimuth(phi, rho, gn, "either"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", default="data/mitsuba", help="root holding <scene>/<capture>/ folders")
    ap.add_argument("--q1", default="outputs/mitsuba_q1", help="vggt_inputs.py outputs, same layout")
    ap.add_argument("--variant", default="rgb_s0", help="which Q1 input VGGT saw")
    ap.add_argument("--out", default="outputs/mitsuba_q2")
    args = ap.parse_args()

    rows = {}
    for vg in sorted(Path(args.q1).glob(f"*/*/vggt_{args.variant}.npz")):
        scene, cap_name = vg.parent.parent.name, vg.parent.name
        cap = Path(args.captures) / scene / cap_name
        imgs, angles = load_angle_stack(cap)
        S = collapse_channels(fit_stokes(imgs, angles))
        phi, rho = aolp(S), dolp(S)
        g = np.load(cap / "gt.npz")
        m = g["mask"] & (rho >= 0)
        vn = np.load(vg)["normals"]
        rows[f"{scene}/{cap_name}"] = {k: normal_metrics(n, g["normals"], m)["normal_mean_deg"]
                                       for k, n in methods(phi, rho, vn, g["normals"]).items()}

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"metrics_{args.variant}.json").write_text(json.dumps(rows, indent=2))
    names = list(next(iter(rows.values())))
    print(f"mean normal error (deg), VGGT input = {args.variant}\n")
    print(f"{'capture':<34}" + "".join(f"{n:>15}" for n in names))
    for k, r in rows.items():
        print(f"{k:<34}" + "".join(f"{r[n]:>15.1f}" for n in names))
    for mat in ("glass", "twin", "black"):
        sel = [r for k, r in rows.items() if f"/{mat}_" in k]
        if sel:
            print(f"{'MEAN ' + mat:<34}" + "".join(f"{np.mean([r[n] for r in sel]):>15.1f}" for n in names))


if __name__ == "__main__":
    main()
