# GenAI: written by GenAI under our direction.
"""E7 multi-view evaluation: does the polarization input improve full 3D reconstruction?

Groups single captures into view sets (an azimuth arc at one elevation), encodes every view with
the same input encoding (reusing ``paper_eval.encode``), runs VGGT jointly on the set, and scores
  * 3D point error: predicted world points are Sim3-aligned (Umeyama) to the GT points on the
    object mask; error is reported as % of the GT bounding-box diagonal (mean, median, % < 2%);
  * camera rotation error: mean angle between predicted and GT rotations of views 1..N
    relative to view 0.
One JSON row per (set, encoding) is appended to ``<out>/multiview.jsonl`` (resumable). For lab sets
at elevation 35 a 40k-point subsample of aligned prediction, GT and error is saved under
``<out>/multiview/`` for the point-cloud figures.

Usage:
    python scripts/paper_multiview.py --root data/paper --out outputs/paper [--encodings rgb hsv_tint]
(run from the repo root with ``scripts`` on PYTHONPATH so ``paper_eval`` imports.)
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from paper_eval import MAIN, VIS, encode
from polar3d.eval import unproject_depth
from polar3d.mitsuba_render import SceneConfig, camera_frame, softbox_view_blocked

# lab orbit grid: monitor/dark sets use all 5 azimuths at each elevation
AZ = (-60, -30, 0, 30, 60)
EL = (10, 20, 35, 50, 65)


def gt_world(gt: dict, meta: dict):
    """GT points of one capture in world coordinates, plus its world-to-camera rotation.

    The camera frame is rebuilt from the scene config stored in meta.json; the rows of ``R`` are the
    camera right/down/forward axes in world coordinates, so ``Pc @ R + o`` maps camera to world.
    """
    cfg = SceneConfig(**{k: v for k, v in meta.items() if k in SceneConfig.__dataclass_fields__})
    o, r, d, f = camera_frame(cfg)
    Pc = unproject_depth(gt["depth"], gt["K"])
    R = np.stack([r, d, f])
    return Pc @ R + o, R


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Least-squares similarity transform (scale s, rotation R, translation t) with dst ~ s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    # reflection fix: force det(R) = +1
    Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sg[2, 2] = -1
    R = U @ Sg @ Vt
    s = np.trace(np.diag(D) @ Sg) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def rot_deg(Ra, Rb):
    """Geodesic angle in degrees between two rotation matrices."""
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def discover_sets(root: Path, kinds=("_monitor", "_dark", "_textured", "_kitchen")):
    """List (set name, [capture dirs]) view sets for E7.

    Lab scenes: one 5-view azimuth arc per elevation (textured scenes only have a 3x3 grid, so 3-view
    arcs). Kitchen scenes: captures grouped by (glass_<hdri>_s<clutter seed>, elevation); only groups
    with all 5 azimuths rendered are kept.
    """
    import re
    sets = []
    for scene in sorted(list(root.glob("main/*")) + list(root.glob("kitchen/*"))):
        if not scene.name.endswith(kinds):
            continue
        if scene.name.endswith("_kitchen"):
            groups = {}
            for c in scene.glob("glass_*_az*_el*"):
                m = re.match(r"(glass_.+_s\d+)_az([-+]\d+)_el(\d+)$", c.name)
                if m:
                    groups.setdefault((m.group(1), int(m.group(3))), {})[int(m.group(2))] = c
            for (stem, el), by_az in sorted(groups.items()):
                caps = [by_az[a] for a in sorted(by_az)]
                if len(caps) == 5 and all((c / "meta.json").exists() for c in caps):
                    sets.append((f"{scene.name}/{stem}_el{el}", caps))
            continue
        az, els = ((-30, 0, 30), (20, 35, 50)) if scene.name.endswith("_textured") else (AZ, EL)
        for el in els:
            if not scene.name.endswith("_monitor") and any(softbox_view_blocked(a, el) for a in az):
                continue
            caps = [scene / f"glass_v000_az{a:+d}_el{el}" for a in az]
            if all((c / "stokes.npz").exists() for c in caps):
                sets.append((f"{scene.name}/glass_el{el}", caps))
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/paper")
    ap.add_argument("--out", default="outputs/paper")
    ap.add_argument("--encodings", nargs="+", default=MAIN + VIS)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    from polar3d.vggt_runner import run_vggt_multi

    root, out = Path(args.root), Path(args.out)
    (out / "multiview").mkdir(parents=True, exist_ok=True)
    res = out / "multiview.jsonl"
    # (set, encoding) pairs already in the results file are skipped
    done = {(r["set"], r["encoding"]) for r in map(json.loads, res.read_text().splitlines())} if res.exists() else set()

    sets = discover_sets(root)
    print(f"== E7: {len(sets)} sets x {len(args.encodings)} encodings", flush=True)

    t0, n = time.time(), 0
    for name, caps in sets:
        if all((name, e) in done for e in args.encodings):
            continue
        S = [np.load(c / "stokes.npz")["S"].astype(np.float64) for c in caps]
        gts = []
        for c in caps:
            g = dict(np.load(c / "gt.npz")); g["mask"] = g["mask"].astype(bool); gts.append(g)
        metas = [json.loads((c / "meta.json").read_text()) for c in caps]
        Pw, Rgt = zip(*[gt_world(g, m) for g, m in zip(gts, metas)])
        M = np.stack([g["mask"] for g in gts])
        P_gt = np.stack(Pw)[M]
        diag = float(np.linalg.norm(np.ptp(P_gt, axis=0)))
        for enc in args.encodings:
            if (name, enc) in done:
                continue
            # one rng per (set, encoding); reproducible shuffles across resumes
            rng = np.random.default_rng(zlib.crc32(f"{name}|{enc}".encode()))
            imgs = [np.clip(np.nan_to_num(encode(enc, s, g, rng)), 0, 1) for s, g in zip(S, gts)]
            pred = run_vggt_multi(imgs, device=args.device)
            P_pr = pred["points"][M]
            # masked points from all views, in VGGT's arbitrary world frame, aligned to GT by Sim3
            ok = np.isfinite(P_pr).all(1)
            s, R, t = umeyama(P_pr[ok], P_gt[ok])
            err = np.linalg.norm((s * P_pr[ok] @ R.T + t) - P_gt[ok], axis=1) / diag * 100
            Rp = pred["extrinsics"][:, :3, :3]
            # relative rotations to view 0, so the arbitrary world frame of each side cancels
            rot = [rot_deg(Rp[i] @ Rp[0].T, Rgt[i] @ Rgt[0].T) for i in range(1, len(caps))]
            meta = metas[0]
            row = {"exp": "E7", "set": name, "shape": meta["shape"],
                   "background": meta["background"] if meta["light"] == "softbox" else "monitor",
                   "env": Path(meta.get("hdri") or "").stem.replace("_2k", ""),
                   "el": meta["elevation_deg"], "encoding": enc,
                   "pt_err_mean": float(err.mean()), "pt_err_median": float(np.median(err)),
                   "pt_acc_2pct": float((err < 2).mean() * 100), "rot_err_deg": float(np.mean(rot))}
            with res.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n += 1
            if meta["elevation_deg"] == 35 and len(caps) == 5 and "kitchen" not in name:
                k = np.random.default_rng(0).choice(ok.sum(), size=min(40000, ok.sum()), replace=False)
                np.savez_compressed(out / "multiview" / f"{name.replace('/', '__')}__{enc}.npz",
                                    pred=(s * P_pr[ok][k] @ R.T + t).astype(np.float32),
                                    gt=P_gt[ok][k].astype(np.float32), err=err[k].astype(np.float32))
            print(f"E7 {name} {enc}: err {row['pt_err_mean']:.2f}%  acc {row['pt_acc_2pct']:.0f}%  "
                  f"rot {row['rot_err_deg']:.1f}deg  ({(time.time() - t0) / n:.1f}s/set)", flush=True)
    print("== E7 done", flush=True)


if __name__ == "__main__":
    main()
