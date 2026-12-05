"""E7: multi-view 3D reconstruction. VGGT gets 5 views on a 120-deg arc (az -60..60) at one
elevation; its fused point cloud is compared with GT after a similarity (Sim3) alignment.

Pixel correspondences are known (same pixels in pred and GT), so the error is per point,
not a nearest-neighbor Chamfer distance, which would forgive points sliding along the surface.

Metrics, per set:
  pt_err_mean / pt_err_median   point error after Sim3, % of GT object bounding-box diagonal
  pt_acc_2pct                   % of object points within 2% of the diagonal
  rot_err_deg                   mean relative camera rotation error vs GT (views 1..4 to view 0)

    python scripts/paper_multiview.py --root data/paper --out outputs/paper
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from paper_eval import MAIN, VIS, encode
from polar3d.eval import unproject_depth
from polar3d.mitsuba_render import SceneConfig, camera_frame

AZ = (-60, -30, 0, 30, 60)
EL = (10, 20, 35, 50, 65)


def gt_world(gt: dict, meta: dict):
    cfg = SceneConfig(**{k: v for k, v in meta.items() if k in SceneConfig.__dataclass_fields__})
    o, r, d, f = camera_frame(cfg)
    Pc = unproject_depth(gt["depth"], gt["K"])
    R = np.stack([r, d, f])  # world -> OpenCV camera rows
    return Pc @ R + o, R


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity transform (s, R, t) minimizing ||s R src + t - dst||^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sg[2, 2] = -1
    R = U @ Sg @ Vt
    s = np.trace(np.diag(D) @ Sg) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def discover_sets(root: Path, kinds=("_monitor", "_dark", "_textured", "_kitchen")):
    """Multi-view sets: lab scenes use fixed az arcs per elevation; kitchen scenes group views by
    (environment, clutter seed, elevation) over az -40..40 in 20-deg steps."""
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
                if len(caps) == 5 and all((c / "meta.json").exists() for c in caps):  # meta is written last
                    sets.append((f"{scene.name}/{stem}_el{el}", caps))
            continue
        az, els = ((-30, 0, 30), (20, 35, 50)) if scene.name.endswith("_textured") else (AZ, EL)
        for el in els:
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
            rng = np.random.default_rng(zlib.crc32(f"{name}|{enc}".encode()))
            imgs = [np.clip(np.nan_to_num(encode(enc, s, g, rng)), 0, 1) for s, g in zip(S, gts)]
            pred = run_vggt_multi(imgs, device=args.device)
            P_pr = pred["points"][M]
            ok = np.isfinite(P_pr).all(1)
            s, R, t = umeyama(P_pr[ok], P_gt[ok])
            err = np.linalg.norm((s * P_pr[ok] @ R.T + t) - P_gt[ok], axis=1) / diag * 100
            Rp = pred["extrinsics"][:, :3, :3]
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
            if meta["elevation_deg"] == 35 and len(caps) == 5 and "kitchen" not in name:  # point clouds for figures
                k = np.random.default_rng(0).choice(ok.sum(), size=min(40000, ok.sum()), replace=False)
                np.savez_compressed(out / "multiview" / f"{name.replace('/', '__')}__{enc}.npz",
                                    pred=(s * P_pr[ok][k] @ R.T + t).astype(np.float32),
                                    gt=P_gt[ok][k].astype(np.float32), err=err[k].astype(np.float32))
            print(f"E7 {name} {enc}: err {row['pt_err_mean']:.2f}%  acc {row['pt_acc_2pct']:.0f}%  "
                  f"rot {row['rot_err_deg']:.1f}deg  ({(time.time() - t0) / n:.1f}s/set)", flush=True)
    print("== E7 done", flush=True)


if __name__ == "__main__":
    main()
