"""Late and joint fusion of VGGT runs on different polarization inputs (no GT used for fusion).

F1, single view (per capture). VGGT is run separately on each source input; depths are
scale/shift-aligned to a reference run (hsv_tint) on the polarized region G (DoLP gate > 0.5,
a GT-free proxy for "where the glass is"), then combined:
  single:<a>          one source, re-scored through the same depth -> normals path (baseline)
  mean:<a>+<b>        average of aligned depths
  conf:<a>+<b>        average weighted by VGGT depth confidence (each normalized by its median on G)
  argmax:<a>+<b>      per pixel, the source with the higher normalized confidence
  region:<a>+<b>      <a> inside G, <b> outside
  joint:<a>+<b>@<k>   both images as two frames of ONE VGGT pass; depth of frame k (or conf-merged @conf)
Normals are recomputed from the fused depth with the reference intrinsics for every row, so all
F1 rows are comparable with each other (not with E1 rows, which use VGGT-resolution normals).

F7, multi-view (per 5-view set, as E7):
  single:<a>                  multi-view run on one input (re-scored, = E7)
  pose:<a>|geo:<b>            cameras from the run on <a>, per-view depths from the run on <b>
                              (aligned per view to <a>'s depth on G), unprojected with <a>'s cameras
  joint2N:<a>+<b>@<k>         all 2N images in one pass; points of the <k> frames (or conf-merged)

    python scripts/paper_fusion.py --root data/paper --out outputs/paper
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from paper_eval import _gate, capture_info, encode, find, score
from paper_multiview import discover_sets, gt_world, rot_deg, umeyama
from polar3d.eval import normals_from_points, unproject_depth
from polar3d.polarization import collapse_channels, dolp

SRC = ["rgb", "glare_only", "hsv_tint", "int_aolp_hsv"]
REF = "hsv_tint"
PAIRS = [("glare_only", "hsv_tint"), ("glare_only", "rgb"), ("int_aolp_hsv", "hsv_tint")]
F1_GLOBS = ["main/*_monitor/glass_*", "main/*_dark/glass_*", "main/*_textured/glass_*", "kitchen/*_kitchen/glass_*"]


def align(z, z_ref, m):
    """Scale + shift of z onto z_ref over mask m, with the scale kept POSITIVE. Plain least squares
    returns a negative scale when the two runs disagree, which turns the depth map upside down
    (this silently flipped ~2% of rows in the first F1 run). Fallback: match mean and spread."""
    A = np.stack([z[m], np.ones(m.sum())], 1)
    (s, t), *_ = np.linalg.lstsq(A, z_ref[m], rcond=None)
    if not s > 0:
        s = np.std(z_ref[m]) / max(np.std(z[m]), 1e-12)
        t = np.mean(z_ref[m]) - s * np.mean(z[m])
    return s * z + t


def depth_to_pred(z, K):
    return {"depth": z, "normals": normals_from_points(unproject_depth(z, K))}


def region_of(S):
    return _gate(dolp(collapse_channels(S))) > 0.5


def fuse_all(runs: dict, G: np.ndarray) -> dict:
    """runs[name] = {'depth', 'conf'} already aligned to the reference. Returns name -> depth."""
    out = {f"single:{a}": runs[a]["depth"] for a in SRC}
    for a, b in PAIRS:
        za, zb = runs[a]["depth"], runs[b]["depth"]
        ca = runs[a]["conf"] / max(np.median(runs[a]["conf"][G]), 1e-6)
        cb = runs[b]["conf"] / max(np.median(runs[b]["conf"][G]), 1e-6)
        out[f"mean:{a}+{b}"] = 0.5 * (za + zb)
        out[f"conf:{a}+{b}"] = (ca * za + cb * zb) / np.maximum(ca + cb, 1e-9)
        out[f"argmax:{a}+{b}"] = np.where(ca >= cb, za, zb)
        out[f"region:{a}+{b}"] = np.where(G, za, zb)
    return out


def run_f1(args, root, out, done, run_vggt, run_vggt_multi):
    res = out / "results.jsonl"
    caps = sorted({c for g in F1_GLOBS for c in root.glob(g) if find(c, "meta.json").exists()})
    print(f"== F1b: {len(caps)} captures", flush=True)
    t0, n = time.time(), 0
    for cap in caps:
        info = capture_info(cap, root)
        if (("F1b", info["capture"], "conf:glare_only+hsv_tint", 0.0)) in done:
            continue
        S = np.load(find(cap, "stokes.npz"))["S"].astype(np.float64)
        g = dict(np.load(find(cap, "gt.npz"))); g["mask"] = g["mask"].astype(bool)
        G = region_of(S)
        if G.sum() < 50:  # no polarized region: align on everything
            G = np.ones_like(G)
        rng = np.random.default_rng(zlib.crc32(info["capture"].encode()))
        imgs = {a: np.clip(np.nan_to_num(encode(a, S, g, rng)), 0, 1) for a in SRC}
        raw = {a: run_vggt(imgs[a], device=args.device) for a in SRC}
        K = raw[REF]["K"]
        runs = {a: {"depth": align(raw[a]["depth"], raw[REF]["depth"], G), "conf": raw[a]["depth_conf"]} for a in SRC}
        fused = fuse_all(runs, G)
        for a, b in PAIRS[:2]:  # joint: two frames of the same view in one pass
            j = run_vggt_multi([imgs[a], imgs[b]], device=args.device)
            za = align(j["depth"][0], raw[REF]["depth"], G)
            zb = align(j["depth"][1], raw[REF]["depth"], G)
            ca, cb = j["conf"][0], j["conf"][1]
            fused[f"joint:{a}+{b}@{a}"] = za
            fused[f"joint:{a}+{b}@{b}"] = zb
            fused[f"joint:{a}+{b}@conf"] = (ca * za + cb * zb) / np.maximum(ca + cb, 1e-9)
        with res.open("a") as f:
            for name, z in fused.items():
                row = {"exp": "F1b", **info, "encoding": name, "noise": 0.0, **score(depth_to_pred(z, K), g)}
                f.write(json.dumps(row) + "\n")
        n += 1
        print(f"F1 {info['capture']}  ({(time.time() - t0) / n:.1f}s/capture)", flush=True)
    print("== F1 done", flush=True)


def mv_score(P_pr, P_gt, M, diag, Rp, Rgt):
    P_pr = P_pr[M]
    ok = np.isfinite(P_pr).all(1)
    s, R, t = umeyama(P_pr[ok], P_gt[ok])
    err = np.linalg.norm((s * P_pr[ok] @ R.T + t) - P_gt[ok], axis=1) / diag * 100
    rot = [rot_deg(Rp[i] @ Rp[0].T, Rgt[i] @ Rgt[0].T) for i in range(1, len(Rgt))]
    return {"pt_err_mean": float(err.mean()), "pt_err_median": float(np.median(err)),
            "pt_acc_2pct": float((err < 2).mean() * 100), "rot_err_deg": float(np.mean(rot))}


def world_points(depth, E, K):
    """Unproject per-view depth (V, H, W) with cam-from-world extrinsics E (V, 3, 4)."""
    P = []
    for z, e, k in zip(depth, E, K):
        Pc = unproject_depth(z, k)
        R, t = e[:, :3], e[:, 3]
        P.append((Pc - t) @ R)  # x_w = R^T (x_c - t)
    return np.stack(P)


def run_f7(args, root, out, run_vggt_multi):
    res = out / "fusion_multiview_v2.jsonl"  # v1 had the negative-scale alignment bug
    done = {(r["set"], r["encoding"]) for r in map(json.loads, res.read_text().splitlines())} if res.exists() else set()
    sets = discover_sets(root, ("_monitor", "_textured", "_kitchen"))
    print(f"== F7: {len(sets)} sets", flush=True)
    t0, n = time.time(), 0
    for name, caps in sets:
        if (name, "joint2N:glare_only+hsv_tint@conf") in done:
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
        G = np.stack([region_of(s) for s in S])
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        imgs = {a: [np.clip(np.nan_to_num(encode(a, s, g, rng)), 0, 1) for s, g in zip(S, gts)]
                for a in ("rgb", "glare_only", "hsv_tint")}
        runs = {a: run_vggt_multi(imgs[a], device=args.device) for a in imgs}
        rows = {}
        for a in imgs:
            rows[f"single:{a}"] = mv_score(runs[a]["points"], P_gt, M, diag, runs[a]["extrinsics"][:, :3, :3], Rgt)
        for pa, geo in (("hsv_tint", "glare_only"), ("rgb", "glare_only")):
            ra, rb = runs[pa], runs[geo]
            z = np.stack([align(rb["depth"][i], ra["depth"][i], G[i] if G[i].sum() > 50 else np.ones_like(G[i]))
                          for i in range(len(caps))])
            P = world_points(z, ra["extrinsics"], ra["intrinsics"])
            rows[f"pose:{pa}|geo:{geo}"] = mv_score(P, P_gt, M, diag, ra["extrinsics"][:, :3, :3], Rgt)
        V = len(caps)
        j = run_vggt_multi(imgs["glare_only"] + imgs["hsv_tint"], device=args.device)
        Pa, Pb = j["points"][:V], j["points"][V:]
        ca, cb = j["conf"][:V, ..., None], j["conf"][V:, ..., None]
        Rj = j["extrinsics"][:, :3, :3]
        rows["joint2N:glare_only+hsv_tint@glare_only"] = mv_score(Pa, P_gt, M, diag, Rj[:V], Rgt)
        rows["joint2N:glare_only+hsv_tint@hsv_tint"] = mv_score(Pb, P_gt, M, diag, Rj[V:], Rgt)
        rows["joint2N:glare_only+hsv_tint@conf"] = mv_score((ca * Pa + cb * Pb) / np.maximum(ca + cb, 1e-9),
                                                            P_gt, M, diag, Rj[V:], Rgt)
        meta = metas[0]
        with res.open("a") as f:
            for enc, r in rows.items():
                f.write(json.dumps({"exp": "F7", "set": name, "shape": meta["shape"],
                                    "background": meta["background"] if meta["light"] == "softbox" else "monitor",
                                    "el": meta["elevation_deg"], "encoding": enc, **r}) + "\n")
        n += 1
        best = min(rows, key=lambda k: rows[k]["pt_err_mean"])
        print(f"F7 {name}: best {best} {rows[best]['pt_err_mean']:.1f}%  ({(time.time() - t0) / n:.1f}s/set)", flush=True)
    print("== F7 done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/paper")
    ap.add_argument("--out", default="outputs/paper")
    ap.add_argument("--only", nargs="+", default=["F1", "F7"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    from polar3d.vggt_runner import run_vggt, run_vggt_multi

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = set()
    if res.exists():
        for line in res.read_text().splitlines():
            r = json.loads(line)
            done.add((r["exp"], r["capture"], r["encoding"], r["noise"]))
    if "F1" in args.only:
        run_f1(args, root, out, done, run_vggt, run_vggt_multi)
    if "F7" in args.only:
        run_f7(args, root, out, run_vggt_multi)


if __name__ == "__main__":
    main()
