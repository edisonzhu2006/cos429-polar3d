# GenAI: co-written with GenAI; we designed the experiment and iterated on the code with it.
"""VGGT point tracking on transparent glass vs. matched opaque twins.

Asks whether VGGT's tracking head follows the glass *surface* across views, or
gets pulled toward the refracted background seen through it, and whether its
confidence outputs flag the failure ("confident and wrong").

Data layout (from scripts/render_mitsuba.py, under --root):
    main/<scene>/<material>_v000_az<+az>_el<el>/{stokes.npz, gt.npz, meta.json}
where <scene> ends in one of LIGHTS, material is glass / black / twin, the
reference view is az 0 and the target views are az -30 and +30, at elevations
20/35/50. A "set" is one (scene, elevation); it is the unit of statistics.

Stages (--stage, comma-separated, each resumable):
    vggt     sample query pixels on the glass mask in the ref view, compute GT
             first-surface reprojections into the target views, run VGGT tracks
             for every input encoding, append to per_query.csv.
    trace    (glass only) Whitted-style trace of each query ray through the glass
             to the background, then locate that background point in each target
             view; writes trace.csv for the "stretch" analysis.
    analyze  per-set metrics (per_set.csv), paired glass - opaque statistics with
             bootstrap CIs and sign-flip p-values, Spearman error/confidence
             correlations, stretch analysis -> summary.json and summary.md.
    figs     qualitative track overlays and summary plots into <out>/figs.

Usage (see scripts/run_glass_tracks.sh):
    python scripts/glass_tracks.py --root data/paper --out outputs/glass_tracks \
        --inputs rgb,int_aolp_hsv --stage vggt
    python scripts/glass_tracks.py ... --materials glass --stage trace
    python scripts/glass_tracks.py ... --stage analyze,figs
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

# lets `from paper_eval import encode` work when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent))

# camera azimuths (deg): queries live in the az 0 view, tracked into -30 and +30
AZ_REF, AZ_TGT = 0, (-30, 30)
ELS = (20, 35, 50)
# scene-name suffixes; only "monitor" scenes have black/twin opaque counterparts
LIGHTS = ("monitor", "dark", "textured")
# N_QUERY queries per set, sampled at least ERODE_PX inside the mask so they are
# not on silhouette pixels; queries within RIM_PX of the boundary are tagged "rim"
N_QUERY, ERODE_PX, RIM_PX = 256, 3, 6
# occlusion test (world units): a reprojected point counts as visible in the
# target view if its camera z matches the target GT depth to within this
DEPTH_TOL = 0.015
# despite the name, these are the *flat-faceted* shapes; everything else is
# grouped as "curved" (see load_rows)
CURVED_EXCLUDE = ("cube", "prism", "gem")
# per_query.csv columns: one row per (set, material, input, target view, query)
FIELDS =["set", "scene", "shape", "light", "el", "material", "input", "view_az", "qid", "tag", "qx", "qy",
          "gt_x", "gt_y", "gt_vis", "gt_dz", "pred_x", "pred_y", "err_px", "vis", "conf", "depth_conf"]


def cap_dir(root: Path, scene: str, material: str, az: int, el: int) -> Path:
    """Directory of one rendered capture (variant v000 only)."""
    return root / "main" / scene / f"{material}_v000_az{az:+d}_el{el}"


def discover(root: Path, materials, log):
    """Find every (set, material) whose ref + both target captures are complete.

    Returns a list of (set_name "<scene>/el<el>", scene, el, material,
    [ref_dir, tgt_dir_-30, tgt_dir_+30]). Incomplete ones are described in `log`.
    """
    out = []
    for scene_dir in sorted((root / "main").glob("*")):
        scene = scene_dir.name
        if not scene.endswith(tuple("_" + l for l in LIGHTS)):
            continue
        for el in ELS:
            for mat in materials:
                caps = [cap_dir(root, scene, mat, a, el) for a in (AZ_REF, *AZ_TGT)]
                miss = [c for c in caps for f in ("stokes.npz", "gt.npz", "meta.json") if not (c / f).exists()]
                if miss:
                    log.append(f"skip {scene}/el{el}/{mat}: missing {len(miss)} files, e.g. {miss[0].relative_to(root)}")
                    continue
                out.append((f"{scene}/el{el}", scene, el, mat, caps))
    return out


def load_cap(c: Path):
    """Load a capture's GT (depth, mask, normals, K) and rebuild its SceneConfig.

    Returns (gt dict, raw meta dict, SceneConfig). meta.json may hold extra keys,
    so only SceneConfig's own fields are passed through.
    """
    from polar3d.mitsuba_render import SceneConfig
    g = dict(np.load(c / "gt.npz"))
    g["mask"] = g["mask"].astype(bool)
    meta = json.loads((c / "meta.json").read_text())
    cfg = SceneConfig(**{k: v for k, v in meta.items() if k in SceneConfig.__dataclass_fields__})
    return g, meta, cfg


def queries(mask: np.ndarray, set_name: str):
    """Sample up to N_QUERY query pixels inside the (H, W) object mask.

    Returns integer pixel coords xs, ys and a "rim"/"interior" tag per query.
    """
    from scipy.ndimage import distance_transform_edt
    # pad so the image border counts as background and mask pixels touching it get small distance
    dist = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    ys, xs = np.nonzero(dist > ERODE_PX)
    # seeded from the set name, so glass / black / twin of one set get identical queries
    rng = np.random.default_rng(zlib.crc32(set_name.encode()))
    k = np.sort(rng.choice(len(xs), size=min(N_QUERY, len(xs)), replace=False))
    xs, ys = xs[k], ys[k]
    tags = np.where(dist[ys, xs] <= RIM_PX, "rim", "interior")
    return xs, ys, tags


def world_from_pixels(xs, ys, depth, K, cfg):
    """Unproject integer pixels using the (H, W) z-depth map; returns (N, 3) world points.

    Camera basis is (right, down, forward) from camera_frame, origin o, and depth
    is distance along forward (z-depth, not ray length).
    """
    from polar3d.mitsuba_render import camera_frame
    o, r, d, f = camera_frame(cfg)
    z = depth[ys, xs]
    Pc = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], -1)
    # rows of [r, d, f] are the camera axes in world coords, so Pc @ R maps camera -> world
    return Pc @ np.stack([r, d, f]) + o


def project(Pw, K, cfg):
    """Project (N, 3) world points into a view; returns pixel u, v and camera z."""
    from polar3d.mitsuba_render import camera_frame
    o, r, d, f = camera_frame(cfg)
    Pc = (Pw - o) @ np.stack([r, d, f]).T
    return K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2], K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2], Pc[:, 2]


def gt_depth_at(u, v, g):
    """GT z-depth at sub-pixel locations (u, v); NaN if out of image or off the object.

    Bilinear when all 4 neighbours are on the mask; near the silhouette it falls back
    to the nearest on-mask neighbour so background depth never gets blended in.
    """
    H, W = g["mask"].shape
    out = np.full(len(u), np.nan)
    ok = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    for i in np.flatnonzero(ok):
        if not g["mask"][int(round(v[i])), int(round(u[i]))]:
            continue
        x0, y0 = min(int(np.floor(u[i])), W - 2), min(int(np.floor(v[i])), H - 2)
        ax, ay = u[i] - x0, v[i] - y0
        nb = [(y0, x0, (1 - ax) * (1 - ay)), (y0, x0 + 1, ax * (1 - ay)), (y0 + 1, x0, (1 - ax) * ay), (y0 + 1, x0 + 1, ax * ay)]
        if all(g["mask"][y, x] for y, x, _ in nb):
            out[i] = sum(w * g["depth"][y, x] for y, x, w in nb)
        else:
            y, x, _ = min((t for t in nb if g["mask"][t[0], t[1]]), key=lambda t: (t[0] - v[i]) ** 2 + (t[1] - u[i]) ** 2)
            out[i] = g["depth"][y, x]
    return out


def gt_tracks(caps_gt, xs, ys, tol=DEPTH_TOL):
    """Ground-truth tracks of the first (front) surface point under each query.

    caps_gt is [ref, tgt...] from load_cap. Returns the (N, 3) world points and, per
    target view, (u, v, visible, dz) where dz = projected z - target GT depth;
    visible is False when that surface point is occluded or off the object there.
    """
    (g0, _, c0), tg = caps_gt[0], caps_gt[1:]
    Pw = world_from_pixels(xs, ys, g0["depth"], g0["K"], c0)
    res = []
    for g, _, c in tg:
        u, v, z = project(Pw, g["K"], c)
        dz = z - gt_depth_at(u, v, g)
        res.append((u, v, np.isfinite(dz) & (np.abs(dz) < tol), dz))
    return Pw, res


def run_tracks(images, xs, ys, device=None, bf16=None):
    """Run VGGT on [ref, tgt...] images (each (H, W, 3) in [0, 1]) with query points in view 0.

    Returns, in original-resolution pixels: track (S, N, 2), vis and conf (S, N),
    and the ref-view depth confidence sampled at the queries (N,). bf16=None means
    auto (bf16 on Ampere+ GPUs).
    """
    import torch
    import torch.nn.functional as F
    from polar3d.vggt_runner import _device, load_vggt
    dev = device or _device()
    model = load_vggt(dev)
    H, W = images[0].shape[:2]
    # VGGT's native input: width 518, height rounded to a multiple of the 14-px ViT patch
    width = 518
    h = max(14, int(round(H * width / W / 14)) * 14)
    sx, sy = width / W, h / H
    x = torch.stack([torch.from_numpy(np.ascontiguousarray(im)).float().permute(2, 0, 1) for im in images])
    x = F.interpolate(x, size=(h, width), mode="bilinear", align_corners=False).clamp(0, 1).to(dev)
    # pixel-centre-aligned rescale (matches align_corners=False); inverted on the way out below
    q = torch.from_numpy(np.stack([(xs + 0.5) * sx - 0.5, (ys + 0.5) * sy - 0.5], -1)).float().to(dev)
    use_bf16 = dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8 if bf16 is None else bf16
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        pred = model(x, query_points=q)
    tr = pred["track"][0].float().cpu().numpy()
    tr = np.stack([(tr[..., 0] + 0.5) / sx - 0.5, (tr[..., 1] + 0.5) / sy - 0.5], -1)
    # reference-view (frame 0) depth confidence, upsampled back to (H, W)
    dc = pred["depth_conf"][0, 0].float()[None, None]
    dc = F.interpolate(dc, size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return {"track": tr, "vis": pred["vis"][0].float().cpu().numpy(), "conf": pred["conf"][0].float().cpu().numpy(),
            "depth_conf_q": dc[ys, xs], "track_dtype": str(pred["track"].dtype)}


def stage_vggt(args, sets, out):
    """Track queries with VGGT for each (set, material, input) and append rows to per_query.csv.

    Already-written (set, material, input) combos are skipped, so the stage resumes.
    Prints one sanity line per run: GT-visible fraction, error stats, how far the
    ref-view track drifts from the query (ref_dev, should be ~0), and the GT
    round-trip error (gt_cycle_max, should be ~0).
    """
    from paper_eval import encode
    csv_path = out / "per_query.csv"
    done = set()
    if csv_path.exists():
        with csv_path.open() as f:
            done = {(r["set"], r["material"], r["input"]) for r in csv.DictReader(f)}
    new = not csv_path.exists()
    fh = csv_path.open("a", newline="")
    w = csv.DictWriter(fh, FIELDS)
    if new:
        w.writeheader()
    checks = []
    t0, n = time.time(), 0
    for name, scene, el, mat, caps in sets:
        todo = [i for i in args.inputs if (name, mat, i) not in done]
        if not todo:
            continue
        cg = [load_cap(c) for c in caps]
        # queries always come from the glass mask so every material of a set is tracked at the same pixels
        g_glass = dict(np.load(cap_dir(Path(args.root), scene, "glass", AZ_REF, el) / "gt.npz"))
        xs, ys, tags = queries(g_glass["mask"].astype(bool), name)
        Pw, gt = gt_tracks(cg, xs, ys)
        # GT self-check: reproject into each target, unproject with target depth, compare to the original 3D point
        cyc = []
        for (g, _, c), (u, v, vis, _) in zip(cg[1:], gt):
            if vis.any():
                z = gt_depth_at(u[vis], v[vis], g)
                Pj = world_from_pixels_f(u[vis], v[vis], z, g["K"], c)
                cyc.append(np.linalg.norm(Pj - Pw[vis], axis=1))
        cyc = np.concatenate(cyc) if cyc else np.array([np.nan])
        S = [np.load(c / "stokes.npz")["S"].astype(np.float64) for c in caps]
        meta = cg[0][1]
        for inp in todo:
            # deterministic per (set, material, input) in case the encoding is stochastic
            rng = np.random.default_rng(zlib.crc32(f"{name}|{mat}|{inp}".encode()))
            imgs = [np.clip(np.nan_to_num(encode(inp, s, g, rng)), 0, 1) for s, (g, _, _) in zip(S, cg)]
            p = run_tracks(imgs, xs, ys, device=args.device)
            ref_err = float(np.abs(p["track"][0] - np.stack([xs, ys], -1)).max())
            rows = []
            # track index j = 0 is the reference view itself, so targets start at 1
            for j, az in enumerate(AZ_TGT, start=1):
                u, v, vis, dz = gt[j - 1]
                px, py = p["track"][j, :, 0], p["track"][j, :, 1]
                err = np.hypot(px - u, py - v)
                for k in range(len(xs)):
                    # non-monitor scenes are labelled by background ("dark" / "textured") rather than light type
                    rows.append({"set": name, "scene": scene, "shape": meta["shape"], "light": meta["light"] if meta["light"] == "monitor" else meta["background"],
                                 "el": el, "material": mat, "input": inp, "view_az": az, "qid": k, "tag": tags[k],
                                 "qx": int(xs[k]), "qy": int(ys[k]), "gt_x": f"{u[k]:.3f}", "gt_y": f"{v[k]:.3f}",
                                 "gt_vis": int(vis[k]), "gt_dz": f"{dz[k]:.5f}", "pred_x": f"{px[k]:.3f}", "pred_y": f"{py[k]:.3f}",
                                 "err_px": f"{err[k]:.3f}", "vis": f"{p['vis'][j, k]:.4f}", "conf": f"{p['conf'][j, k]:.4f}",
                                 "depth_conf": f"{p['depth_conf_q'][k]:.4f}"})
            w.writerows(rows); fh.flush()
            e = np.array([float(r["err_px"]) for r in rows]); m = np.array([r["gt_vis"] for r in rows], bool)
            n += 1
            msg = (f"{name} {mat:5s} {inp:13s} N={len(xs)} gtvis={m.mean():.2f} err mean {e[m].mean():.2f} "
                   f"med {np.median(e[m]):.2f} <2px {np.mean(e[m] < 2) * 100:.0f}%  ref_dev {ref_err:.2e} "
                   f"gt_cycle_max {np.nanmax(cyc):.1e}  track {p['track_dtype']}  ({(time.time() - t0) / n:.1f}s/run)")
            print(msg, flush=True)
            checks.append(msg)
            # one-off: rerun the first set in fp32 to bound how much bf16 autocast moves the tracks
            if args.fp32_check and n == 1:
                p32 = run_tracks(imgs, xs, ys, device=args.device, bf16=False)
                d = np.hypot(*(p32["track"][1:] - p["track"][1:]).transpose(2, 0, 1))
                e32 = np.hypot(p32["track"][1:, :, 0] - np.stack([g[0] for g in gt]), p32["track"][1:, :, 1] - np.stack([g[1] for g in gt]))
                vv = np.stack([g[2] for g in gt])
                print(f"  fp32 check: |bf16 - fp32| track median {np.median(d):.3f} px, max {d.max():.2f} px; "
                      f"fp32 err mean {e32[vv].mean():.2f} vs bf16 {e[m].mean():.2f}", flush=True)
    fh.close()
    return checks


def world_from_pixels_f(u, v, z, K, cfg):
    """Like world_from_pixels but for sub-pixel (u, v) with depths z given directly."""
    from polar3d.mitsuba_render import camera_frame
    o, r, d, f = camera_frame(cfg)
    Pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    return Pc @ np.stack([r, d, f]) + o


def _v3(a):
    """Mitsuba/Dr.Jit 3-vector -> (N, 3) float64 numpy array."""
    return np.stack([np.array(a.x), np.array(a.y), np.array(a.z)], -1).astype(np.float64)


# follows rays through glass to the background
def trace_background(mi, scene_obj, scene_bg, o, d, ior, max_bounce=16):
    """Trace rays (o, d: (N, 3)) through the glass until they hit the background.

    scene_obj holds only the glass object, scene_bg only the background. At each
    glass hit the ray refracts by Snell's law (total internal reflection when
    refraction is impossible); Fresnel-reflected branches are ignored, so this
    follows the single dominant transmitted path. Returns background hit points
    (N, 3) (NaN if the ray escapes or exceeds max_bounce) and the number of glass
    interfaces crossed per ray.
    """
    N = len(d)
    o, d = o.astype(np.float64).copy(), d / np.linalg.norm(d, axis=1, keepdims=True)
    P = np.full((N, 3), np.nan); nb = np.zeros(N, int)
    alive = np.ones(N, bool)
    for _ in range(max_bounce + 1):
        idx = np.flatnonzero(alive)
        if not len(idx):
            break
        ray = mi.Ray3f(o=mi.Point3f(*o[idx].T.astype(np.float32)), d=mi.Vector3f(*d[idx].T.astype(np.float32)))
        so, sb = scene_obj.ray_intersect(ray), scene_bg.ray_intersect(ray)
        vo, vb = np.array(so.is_valid()), np.array(sb.is_valid())
        to, tb = np.where(vo, np.array(so.t), np.inf), np.where(vb, np.array(sb.t), np.inf)
        # background is reached if it is hit before any glass surface
        bg = vb & (tb < to)
        P[idx[bg]] = _v3(sb.p)[bg]
        gl = vo & ~bg
        alive[idx[~gl]] = False
        if not gl.any():
            break
        ii = idx[gl]
        p, n, dd = _v3(so.p)[gl], _v3(so.sh_frame.n)[gl], d[ii]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        cosi = -(dd * n).sum(1)
        # cosi < 0: ray is leaving the glass, so flip the normal to face the incoming ray
        inside = cosi < 0
        n[inside] *= -1; cosi[inside] *= -1
        # eta = n_incident / n_transmitted
        eta = np.where(inside, ior, 1.0 / ior)
        # k = cos^2 of the refraction angle; k < 0 means total internal reflection
        k = 1 - eta ** 2 * (1 - cosi ** 2)
        refr = eta[:, None] * dd + (eta * cosi - np.sqrt(np.clip(k, 0, None)))[:, None] * n
        refl = dd + 2 * cosi[:, None] * n
        dn = np.where((k < 0)[:, None], refl, refr)
        d[ii] = dn / np.linalg.norm(dn, axis=1, keepdims=True)
        # small offset so the next intersection does not re-hit the same surface
        o[ii] = p + 1e-4 * d[ii]
        nb[ii] += 1
    return P, nb


def pixel_rays(cfg, K, xs, ys):
    """Primary camera rays for pixels (xs, ys): origins (N, 3), unnormalized directions (N, 3)."""
    from polar3d.mitsuba_render import camera_frame
    o, r, dn, f = camera_frame(cfg)
    d = ((xs - K[0, 2]) / K[0, 0])[:, None] * r + ((ys - K[1, 2]) / K[1, 1])[:, None] * dn + f
    return np.repeat(o[None], len(xs), 0), d


def stage_trace(args, sets, out):
    """For glass sets, find where each query's refracted background point lands in the target views.

    Per query and target view, writes to trace.csv: the 3D background point seen
    through the glass from the ref view (bg_X/Y/Z), the target pixel whose own
    refracted ray lands nearest to it (bg_x/y, with bg_match_dist in world units),
    whether that pixel is on the glass (bg_through_glass), and the direct
    projection of the background point ignoring the glass (bg_direct_x/y).
    """
    import polar3d.mitsuba_render as mr
    from scipy.spatial import cKDTree
    mi = mr.init_mitsuba()
    print(f"mitsuba variant {mi.variant()}", flush=True)
    path = out / "trace.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {r["set"] for r in csv.DictReader(f)}
    new = not path.exists()
    fh = path.open("a", newline="")
    w = csv.DictWriter(fh, ["set", "view_az", "qid", "n_glass_hits", "bg_X", "bg_Y", "bg_Z", "bg_x", "bg_y",
                            "bg_match_dist", "bg_through_glass", "bg_direct_x", "bg_direct_y"])
    if new:
        w.writeheader()
    real_obj = mr.object_shapes
    for name, scene, el, mat, caps in sets:
        if mat != "glass" or name in done:
            continue
        cg = [load_cap(c) for c in caps]
        g0, _, c0 = cg[0]
        xs, ys, _ = queries(g0["mask"], name)

        def scenes(cfg):
            """(glass-only scene, background-only scene) for one camera config."""
            so = mr.build_scene(mi, cfg, object_only=True)
            # build_scene has no background-only option, so temporarily stub out the object
            mr.object_shapes = lambda *a, **k: {}
            try:
                sb = mr.build_scene(mi, cfg)
            finally:
                mr.object_shapes = real_obj
            return so, sb

        so, sb = scenes(c0)
        o, d = pixel_rays(c0, g0["K"], xs.astype(float), ys.astype(float))
        ray = mi.Ray3f(o=mi.Point3f(*o.T.astype(np.float32)), d=mi.Vector3f(*(d / np.linalg.norm(d, axis=1, keepdims=True)).T.astype(np.float32)))
        # sanity check: first glass hit along the query ray should reproduce the GT depth map
        si = so.ray_intersect(ray)
        zf = (_v3(si.p) - o) @ mr.camera_frame(c0)[3]
        chk = np.nanmax(np.abs(zf - g0["depth"][ys, xs]))
        Pb, nb = trace_background(mi, so, sb, o, d, c0.ior)
        rows = []
        for j, ((g, _, c), az) in enumerate(zip(cg[1:], AZ_TGT)):
            # trace every target pixel to the background, then find which pixel sees Pb (nearest 3D hit)
            H, W = g["mask"].shape
            vy, vx = np.mgrid[0:H, 0:W]
            vx, vy = vx.ravel().astype(float), vy.ravel().astype(float)
            soj, sbj = scenes(c)
            oj, dj = pixel_rays(c, g["K"], vx, vy)
            Bj, _ = trace_background(mi, soj, sbj, oj, dj, c.ior)
            ok = np.isfinite(Bj).all(1)
            tree = cKDTree(Bj[ok])
            good = np.isfinite(Pb).all(1)
            dist = np.full(len(xs), np.nan); bx = np.full(len(xs), np.nan); by = bx.copy(); thr = np.zeros(len(xs), int)
            if good.any():
                dd, ii = tree.query(Pb[good])
                pix = np.flatnonzero(ok)[ii]
                dist[good], bx[good], by[good] = dd, vx[pix], vy[pix]
                thr[good] = g["mask"].ravel()[pix]
            # where the background point would appear with no glass at all
            ux, uy, _ = project(np.nan_to_num(Pb), g["K"], c)
            for k in range(len(xs)):
                rows.append({"set": name, "view_az": az, "qid": k, "n_glass_hits": int(nb[k]),
                             "bg_X": f"{Pb[k, 0]:.4f}", "bg_Y": f"{Pb[k, 1]:.4f}", "bg_Z": f"{Pb[k, 2]:.4f}",
                             "bg_x": f"{bx[k]:.1f}", "bg_y": f"{by[k]:.1f}", "bg_match_dist": f"{dist[k]:.4f}",
                             "bg_through_glass": int(thr[k]),
                             "bg_direct_x": f"{ux[k]:.2f}" if good[k] else "nan", "bg_direct_y": f"{uy[k]:.2f}" if good[k] else "nan"})
        w.writerows(rows); fh.flush()
        md = np.array([float(r["bg_match_dist"]) for r in rows])
        print(f"trace {name}: first-hit vs GT depth max {chk:.1e}; bg found {np.isfinite(Pb).all(1).mean():.2f}; "
              f"glass hits median {np.median(nb):.0f}; match dist median {np.nanmedian(md):.4f}", flush=True)
    fh.close()


STR_COLS = {"set", "scene", "shape", "light", "material", "input", "tag", "group"}


def read_table(path: Path) -> dict:
    """Read a CSV into {column: np.array}; STR_COLS stay as object arrays, the rest become float (NaN for blanks)."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        if k in STR_COLS:
            cols[k] = np.array(vals, dtype=object)
        else:
            cols[k] = np.array([float(v) if v not in ("", "nan") else np.nan for v in vals])
    return cols


def sub(t: dict, m) -> dict:
    """Row-subset of a column table by boolean mask or index array."""
    return {k: v[m] for k, v in t.items()}


def load_rows(out: Path) -> dict:
    """Load per_query.csv and add a flat/curved shape "group" column."""
    t = read_table(out / "per_query.csv")
    t["group"] = np.where(np.isin(t["shape"], CURVED_EXCLUDE), "flat", "curved").astype(object)
    from polar3d.mitsuba_render import softbox_view_blocked
    hidden = {(a, e) for a in set(t["view_az"].tolist()) for e in set(t["el"].tolist()) if softbox_view_blocked(a, e)}
    keep = np.array([l == "monitor" or (a, e) not in hidden for l, a, e in zip(t["light"], t["view_az"].tolist(), t["el"].tolist())])
    return sub(t, keep)


def boot_ci(x, n=10000, seed=0):
    """Percentile 95% bootstrap CI of the mean of x (NaNs dropped)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def signflip_p(x, n=10000, seed=0):
    """Two-sided Monte Carlo sign-flip (paired permutation) p-value for mean(x) == 0."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    null = np.abs((rng.choice([-1, 1], (n, len(x))) * x).mean(1))
    # +1 in numerator and denominator counts the observed statistic, so p is never 0; 1e-12 absorbs float ties
    return float((np.sum(null >= obs - 1e-12) + 1) / (n + 1))


# average ranks, like scipy rankdata
def _rank(a):
    o = np.argsort(a, kind="mergesort")
    s = a[o]
    r = np.empty(len(a))
    edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for lo, hi in zip(edges[:-1], edges[1:]):
        r[o[lo:hi]] = 0.5 * (lo + hi - 1)
    return r


def spearman(a, b):
    """Spearman rank correlation on finite pairs; NaN with < 4 pairs or a constant input."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return float("nan")
    ra, rb = _rank(a[ok]), _rank(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _mean(x):
    """nanmean that returns NaN (without a warning) when nothing is finite."""
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def per_set(t: dict) -> list:
    """Aggregate per-query rows into one metrics row per (set, material, input, tag).

    Error, track conf and vis use only GT-visible (query, target view) pairs; both
    target views are pooled. depth_conf is a ref-view quantity, so it is taken once
    per query over all queries. rho_* are within-set Spearman correlations of error
    with confidence (negative = confidence is informative).
    """
    out = []
    keys = sorted(set(zip(t["set"], t["material"], t["input"])))
    for s, mat, inp in keys:
        g0 = sub(t, (t["set"] == s) & (t["material"] == mat) & (t["input"] == inp))
        for tag in ("all", "interior", "rim"):
            g = g0 if tag == "all" else sub(g0, g0["tag"] == tag)
            if not len(g["qid"]):
                continue
            v = sub(g, g["gt_vis"] == 1)
            # each query appears once per target view; dedupe so depth_conf counts each query once
            _, first = np.unique(g["qid"], return_index=True)
            dc = g["depth_conf"][first]
            e = v["err_px"]
            out.append({"set": s, "material": mat, "input": inp, "tag": tag, "scene": g["scene"][0], "shape": g["shape"][0],
                        "group": g["group"][0], "light": g["light"][0], "el": int(g["el"][0]),
                        "n_pairs": int(len(e)), "gt_vis_frac": _mean(g["gt_vis"]),
                        "err_mean": _mean(e), "err_median": float(np.median(e)) if len(e) else float("nan"),
                        "pct_lt2": _mean(e < 2) * 100 if len(e) else float("nan"),
                        "pct_lt5": _mean(e < 5) * 100 if len(e) else float("nan"),
                        "vis": _mean(v["vis"]), "conf": _mean(v["conf"]), "depth_conf": _mean(dc),
                        "log_depth_conf": _mean(np.log(dc)),
                        "rho_err_depthconf": spearman(e, v["depth_conf"]), "rho_err_trackconf": spearman(e, v["conf"])})
    return out


METRICS = ["err_mean", "err_median", "pct_lt2", "pct_lt5", "vis", "conf", "depth_conf", "log_depth_conf",
           "rho_err_depthconf", "rho_err_trackconf"]


def paired(ps, inp, tag, opaque="black", sel=lambda r: True):
    """Paired glass - opaque comparison over sets that have both materials.

    For each metric: mean glass, mean opaque, mean per-set difference with
    bootstrap CI and sign-flip p. `sel` filters per-set rows (e.g. by shape or el).
    """
    gl ={r["set"]: r for r in ps if r["input"] == inp and r["tag"] == tag and r["material"] == "glass" and sel(r)}
    op = {r["set"]: r for r in ps if r["input"] == inp and r["tag"] == tag and r["material"] == opaque and sel(r)}
    common = sorted(set(gl) & set(op))
    res = {"n_sets": len(common), "sets": common}
    for m in METRICS:
        a, b = np.array([gl[s][m] for s in common], float), np.array([op[s][m] for s in common], float)
        diff = a - b
        res[m] = {"glass": _mean(a), opaque: _mean(b), "diff": _mean(diff), "ci95": boot_ci(diff), "p": signflip_p(diff)}
    return res


def stage_analyze(args, out):
    """Build per_set.csv, summary.json and summary.md from per_query.csv (and trace.csv if present).

    summary.json sections: conventions, set_counts, paired (glass vs each opaque,
    overall / by tag / group / shape / el), glass_only (unpaired breakdowns across
    all lightings), pooled_spearman (query-level), stretch (refraction analysis).
    """
    t = load_rows(out)
    ps = per_set(t)
    with (out / "per_set.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(ps[0])); w.writeheader(); w.writerows(ps)
    # rgb first, then the polarization encodings alphabetically
    inputs = sorted(set(t["input"]), key=lambda s: (s != "rgb", s))
    opaques = [m for m in ("black", "twin") if m in set(t["material"])]
    counts = {}
    for r in ps:
        if r["tag"] == "all":
            k = f"{r['material']}|{r['light']}|{r['input']}"
            counts[k] = counts.get(k, 0) + 1
    S = {"conventions": {"depth_tol_world": DEPTH_TOL, "n_query": N_QUERY, "erode_px": ERODE_PX, "rim_px": RIM_PX,
                         "flat_shapes": list(CURVED_EXCLUDE), "views": {"ref_az": AZ_REF, "target_az": list(AZ_TGT)},
                         "gt_visible_frac": {m: _mean(t["gt_vis"][t["material"] == m]) for m in sorted(set(t["material"]))}},
         "set_counts": counts}
    shapes = sorted(set(r["shape"] for r in ps))
    P = {}
    for op in opaques:
        for inp in inputs:
            for tag in ("all", "interior", "rim"):
                P[f"{op}|{inp}|{tag}|overall"] = paired(ps, inp, tag, op)
            # default-arg binding (g=grp etc.) freezes the loop variable inside each lambda
            for grp in ("flat", "curved"):
                P[f"{op}|{inp}|all|group={grp}"] = paired(ps, inp, "all", op, lambda r, g=grp: r["group"] == g)
            for shp in shapes:
                P[f"{op}|{inp}|all|shape={shp}"] = paired(ps, inp, "all", op, lambda r, s=shp: r["shape"] == s)
            for el in ELS:
                P[f"{op}|{inp}|all|el={el}"] = paired(ps, inp, "all", op, lambda r, e=el: r["el"] == e)
    S["paired"] = {k: v for k, v in P.items() if v["n_sets"] > 0}
    G = {}
    GM = ("err_mean", "err_median", "pct_lt2", "pct_lt5", "vis", "conf", "depth_conf", "rho_err_depthconf", "rho_err_trackconf")
    for inp in inputs:
        gl = [r for r in ps if r["material"] == "glass" and r["input"] == inp]
        for by in ("light", "group", "el", "tag", "shape", "light+group"):
            rows = gl if by == "tag" else [r for r in gl if r["tag"] == "all"]
            keyf = (lambda r: f"{r['light']}/{r['group']}") if by == "light+group" else (lambda r, b=by: r[b])
            for key in sorted(set(map(keyf, rows)), key=str):
                g = [r for r in rows if keyf(r) == key]
                G[f"{inp}|{by}={key}"] = {"n_sets": len(g), **{m: {"mean": _mean([r[m] for r in g]), "ci95": boot_ci([r[m] for r in g])} for m in GM}}
    S["glass_only"] = G
    R = {}
    v = sub(t, t["gt_vis"] == 1)
    for key in sorted(set(zip(v["material"], v["input"], v["group"], v["light"]))):
        m = (v["material"] == key[0]) & (v["input"] == key[1]) & (v["group"] == key[2]) & (v["light"] == key[3])
        R["|".join(key)] = {"n": int(m.sum()), "rho_err_depthconf": spearman(v["err_px"][m], v["depth_conf"][m]),
                            "rho_err_trackconf": spearman(v["err_px"][m], v["conf"][m]), "rho_err_vis": spearman(v["err_px"][m], v["vis"][m])}
    S["pooled_spearman"] = R
    if (out / "trace.csv").exists():
        S["stretch"] = stretch_analysis(t, out)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    write_md(S, inputs, opaques, shapes, out)
    print((out / "summary.md").read_text())


def stretch_analysis(t, out, sep_px=5.0, match_tol=0.03):
    """Test whether glass tracks follow the refracted background instead of the surface.

    Joins per-query glass rows with trace.csv and computes the track endpoint's
    distance to: the GT surface reprojection (d_surf), the matched refracted
    background pixel (d_bg), the background point projected ignoring glass
    (d_bgdirect), and the unmoved query pixel (d_static). Only pairs where the
    background match is reliable (< match_tol world units) and the surface and
    background predictions are > sep_px apart (so they are distinguishable) are
    kept. Returns per (input, light) set-level percentages with bootstrap CIs, and
    writes stretch_per_query.csv.
    """
    tr = read_table(out / "trace.csv")
    key = {(s, int(a), int(q)): i for i, (s, a, q) in enumerate(zip(tr["set"], tr["view_az"], tr["qid"]))}
    g = sub(t, (t["material"] == "glass") & (t["gt_vis"] == 1))
    idx = np.array([key.get((s, int(a), int(q)), -1) for s, a, q in zip(g["set"], g["view_az"], g["qid"])])
    g = sub(g, idx >= 0); idx = idx[idx >= 0]
    for k in ("bg_x", "bg_y", "bg_match_dist", "bg_through_glass", "n_glass_hits", "bg_direct_x", "bg_direct_y"):
        g[k] = tr[k][idx]
    g["d_surf"] = g["err_px"]
    g["d_bg"] = np.hypot(g["pred_x"] - g["bg_x"], g["pred_y"] - g["bg_y"])
    g["d_bgdirect"] = np.hypot(g["pred_x"] - g["bg_direct_x"], g["pred_y"] - g["bg_direct_y"])
    g["d_static"] = np.hypot(g["pred_x"] - g["qx"], g["pred_y"] - g["qy"])
    g["sep"] = np.hypot(g["gt_x"] - g["bg_x"], g["gt_y"] - g["bg_y"])
    n_all = len(g["qid"])
    g = sub(g, (g["bg_match_dist"] < match_tol) & (g["sep"] > sep_px))
    with (out / "stretch_per_query.csv").open("w", newline="") as f:
        w = csv.writer(f); ks = list(g); w.writerow(ks)
        w.writerows(zip(*[g[k] for k in ks]))
    res = {"sep_px_min": sep_px, "bg_match_tol_world": match_tol, "n_glass_visible_pairs_with_trace": n_all,
           "note": "glass, GT-visible pairs whose refracted background point is found in the target view (3D match "
                   "< tol) and lies > sep_px from the glass-surface reprojection"}
    for inp in sorted(set(g["input"])):
        for light in sorted(set(g["light"])):
            h = sub(g, (g["input"] == inp) & (g["light"] == light))
            if not len(h["qid"]):
                continue
            per = []
            for s in sorted(set(h["set"])):
                x = sub(h, h["set"] == s)
                per.append(((x["d_bg"] < x["d_surf"]).mean() * 100,
                            ((x["d_static"] < x["d_surf"]) & (x["d_static"] < x["d_bg"])).mean() * 100,
                            (x["d_bg"] < 5).mean() * 100, (x["d_surf"] < 5).mean() * 100,
                            (x["d_bgdirect"] < x["d_surf"]).mean() * 100))
            per = np.array(per)
            res[f"{inp}|{light}"] = {"n_sets": len(per), "n_pairs": int(len(h["qid"])),
                                     "pct_closer_to_bg": {"mean": float(per[:, 0].mean()), "ci95": boot_ci(per[:, 0])},
                                     "pct_closest_to_static": {"mean": float(per[:, 1].mean()), "ci95": boot_ci(per[:, 1])},
                                     "pct_within5_bg": {"mean": float(per[:, 2].mean()), "ci95": boot_ci(per[:, 2])},
                                     "pct_within5_surf": {"mean": float(per[:, 3].mean()), "ci95": boot_ci(per[:, 3])},
                                     "pct_closer_to_bg_noglass_projection": {"mean": float(per[:, 4].mean()), "ci95": boot_ci(per[:, 4])},
                                     "median_d_surf": float(np.median(h["d_surf"])), "median_d_bg": float(np.median(h["d_bg"])),
                                     "median_sep": float(np.median(h["sep"])), "frac_bg_seen_through_glass": _mean(h["bg_through_glass"])}
    return res


def _f(x, nd=2):
    """Format a float to nd decimals, "nan" for missing/non-finite."""
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _ci(d, nd=2):
    """"diff [lo, hi]" for a paired-metric dict."""
    return f"{_f(d['diff'], nd)} [{_f(d['ci95'][0], nd)}, {_f(d['ci95'][1], nd)}]"


def _mci(d, nd=2):
    """"mean [lo, hi]" for a mean/ci95 dict."""
    return f"{_f(d['mean'], nd)} [{_f(d['ci95'][0], nd)}, {_f(d['ci95'][1], nd)}]"


def write_md(S, inputs, opaques, shapes, out):
    """Render the summary dict S as markdown tables into summary.md."""
    L =["# VGGT point tracks on glass vs opaque twin", "",
         f"Ref view az 0, targets az -30/+30; up to {N_QUERY} queries per set in the GT mask eroded by {ERODE_PX} px "
         f"(rim = within {RIM_PX} px of the boundary). Error = track endpoint vs GT first-surface reprojection, in "
         f"384-px pixels, on GT-visible pairs only (occlusion test |z_proj - z_gt| < {DEPTH_TOL} world units; "
         f"GT-visible fraction: {', '.join(f'{k} {v:.2f}' for k, v in S['conventions']['gt_visible_frac'].items())}). "
         "A set (scene, elevation) is the unit; diff = glass - opaque, mean over sets, 95% bootstrap CI (10k), "
         "two-sided sign-flip p. Track conf / vis are VGGT's sigmoid outputs in the target views; depth_conf is the "
         "reference-view depth confidence at the query pixels.", ""]
    for op in opaques:
        L += [f"## Glass vs {op} (monitor lighting, paired)", "",
              f"| input | tag | sets | err mean glass / {op} | err diff [CI] | p | % <2px glass / {op} | % <5px diff [CI] | track conf glass / {op} | conf diff [CI] | vis diff [CI] | depth_conf glass / {op} | log depth_conf diff [CI] | p |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for inp in inputs:
            for tag in ("all", "interior", "rim"):
                r = S["paired"].get(f"{op}|{inp}|{tag}|overall")
                if not r:
                    continue
                L.append(f"| {inp} | {tag} | {r['n_sets']} | {_f(r['err_mean']['glass'])} / {_f(r['err_mean'][op])} | {_ci(r['err_mean'])} | "
                         f"{_f(r['err_mean']['p'], 4)} | {_f(r['pct_lt2']['glass'], 0)} / {_f(r['pct_lt2'][op], 0)} | {_ci(r['pct_lt5'], 1)} | "
                         f"{_f(r['conf']['glass'], 3)} / {_f(r['conf'][op], 3)} | {_ci(r['conf'], 3)} | {_ci(r['vis'], 3)} | "
                         f"{_f(r['depth_conf']['glass'])} / {_f(r['depth_conf'][op])} | {_ci(r['log_depth_conf'])} | {_f(r['log_depth_conf']['p'], 4)} |")
        L.append("")
        for by, keys in (("group", ["flat", "curved"]), ("shape", shapes), ("el", list(ELS))):
            L += [f"### by {by} (glass - {op}, tag=all)", "",
                  f"| input | {by} | sets | err glass / {op} | err diff [CI] | track conf glass / {op} | conf diff [CI] | vis diff [CI] | depth_conf glass / {op} | log depth_conf diff [CI] |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for inp in inputs:
                for k in keys:
                    r = S["paired"].get(f"{op}|{inp}|all|{by}={k}")
                    if not r:
                        continue
                    L.append(f"| {inp} | {k} | {r['n_sets']} | {_f(r['err_mean']['glass'])} / {_f(r['err_mean'][op])} | {_ci(r['err_mean'])} | "
                             f"{_f(r['conf']['glass'], 3)} / {_f(r['conf'][op], 3)} | {_ci(r['conf'], 3)} | {_ci(r['vis'], 3)} | "
                             f"{_f(r['depth_conf']['glass'])} / {_f(r['depth_conf'][op])} | {_ci(r['log_depth_conf'])} |")
            L.append("")
        L += [f"### Spearman(track error, confidence) within set, glass vs {op} (mean over sets)", "",
              f"| input | sets | rho(err, depth_conf) glass / {op} | diff [CI] | rho(err, track conf) glass / {op} | diff [CI] |", "|---|---|---|---|---|---|"]
        for inp in inputs:
            r = S["paired"].get(f"{op}|{inp}|all|overall")
            if r:
                L.append(f"| {inp} | {r['n_sets']} | {_f(r['rho_err_depthconf']['glass'])} / {_f(r['rho_err_depthconf'][op])} | {_ci(r['rho_err_depthconf'])} | "
                         f"{_f(r['rho_err_trackconf']['glass'])} / {_f(r['rho_err_trackconf'][op])} | {_ci(r['rho_err_trackconf'])} |")
        L.append("")
    L += ["## Glass only, all lightings (unpaired: no opaque twin outside monitor)", "",
          "Mean over sets [95% bootstrap CI]. flat = " + ", ".join(CURVED_EXCLUDE) + ".", "",
          "| input | breakdown | sets | err mean [CI] | err median | % <2px | % <5px | track conf [CI] | vis | depth_conf [CI] | rho(err, depth_conf) | rho(err, track conf) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in S["glass_only"].items():
        inp, by = k.split("|")
        L.append(f"| {inp} | {by} | {r['n_sets']} | {_mci(r['err_mean'])} | {_f(r['err_median']['mean'])} | {_f(r['pct_lt2']['mean'], 0)} | "
                 f"{_f(r['pct_lt5']['mean'], 0)} | {_mci(r['conf'], 3)} | {_f(r['vis']['mean'], 3)} | {_mci(r['depth_conf'])} | "
                 f"{_f(r['rho_err_depthconf']['mean'])} | {_f(r['rho_err_trackconf']['mean'])} |")
    L += ["", "## Pooled query-level Spearman (GT-visible pairs)", "",
          "| material | input | group | light | n | rho(err, depth_conf) | rho(err, track conf) | rho(err, vis) |", "|---|---|---|---|---|---|---|---|"]
    for k, r in S["pooled_spearman"].items():
        L.append("| " + " | ".join(k.split("|")) + f" | {r['n']} | {_f(r['rho_err_depthconf'])} | {_f(r['rho_err_trackconf'])} | {_f(r['rho_err_vis'])} |")
    if "stretch" in S:
        st = S["stretch"]
        L += ["", "## Stretch: does the glass track follow the refracted background?", "",
              st["note"] + f" (sep > {st['sep_px_min']} px, 3D match < {st['bg_match_tol_world']} world units). "
              "Per-set percentages, mean over sets [95% bootstrap CI].", "",
              "| input | light | sets | pairs | % closer to bg than surface | % closer to no-glass bg projection than surface | % within 5px of bg | % within 5px of surface | % closest to 'no motion' | median d_surf | median d_bg | median sep | bg seen through glass |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in st.items():
            if "|" not in k:
                continue
            L.append(f"| {k.replace('|', ' | ')} | {r['n_sets']} | {r['n_pairs']} | {_mci(r['pct_closer_to_bg'], 0)} | {_mci(r['pct_closer_to_bg_noglass_projection'], 0)} | {_mci(r['pct_within5_bg'], 0)} | "
                     f"{_mci(r['pct_within5_surf'], 0)} | {_mci(r['pct_closest_to_static'], 0)} | {_f(r['median_d_surf'])} | {_f(r['median_d_bg'])} | "
                     f"{_f(r['median_sep'])} | {_f(r['frac_bg_seen_through_glass'])} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")


def stage_figs(args, out):
    """Write figures to <out>/figs.

    - tracks_{large,small}_*.png: glass vs black track overlays for the sets with the
      largest and smallest glass - black error gap (rgb, monitor, el 35, az +30).
    - paired_error_by_shape.png: per-set mean error, black vs glass, by shape.
    - confidence_vs_error.png: per-set track conf / vis / log depth_conf vs error.
    - stretch_surface_vs_background.png: d_surf vs d_bg (needs the trace stage).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from paper_eval import encode
    root = Path(args.root)
    t = load_rows(out)
    ps = [{k: (v if k in STR_COLS else float(v)) for k, v in r.items()} for r in csv.DictReader((out / "per_set.csv").open())]
    fd = out / "figs"; fd.mkdir(exist_ok=True)
    GL, BL = "#2a7fd4", "#222222"
    inp = "rgb"
    rec = {(r["set"], r["material"]): r for r in ps if r["input"] == inp and r["tag"] == "all" and r["light"] == "monitor" and r["el"] == 35}
    diff = sorted((rec[(s, "glass")]["err_mean"] - rec[(s, "black")]["err_mean"], s) for s, m in rec if m == "glass" and (s, "black") in rec)
    # extreme examples: largest and smallest glass - black error gap
    picks =[("large", diff[-1]), ("small", diff[0])] if diff else []
    for label, (dv, s) in picks:
        scene, el = s.split("/"); el = int(el[2:])
        fig, ax = plt.subplots(2, 2, figsize=(10, 10.4))
        for r, mat in enumerate(("glass", "black")):
            d = sub(t, (t["set"] == s) & (t["material"] == mat) & (t["input"] == inp) & (t["view_az"] == 30))
            ims = []
            for az in (0, 30):
                c = cap_dir(root, scene, mat, az, el)
                g = dict(np.load(c / "gt.npz")); g["mask"] = g["mask"].astype(bool)
                ims.append(np.clip(np.nan_to_num(encode(inp, np.load(c / "stokes.npz")["S"].astype(np.float64), g, np.random.default_rng(0))), 0, 1))
            a0, a1 = ax[r, 0], ax[r, 1]
            a0.imshow(ims[0]); a1.imshow(ims[1])
            for tag, col in (("interior", "#33a3ff"), ("rim", "#ffa31a")):
                q = sub(d, d["tag"] == tag)
                a0.scatter(q["qx"], q["qy"], s=7, c=col, label=tag, edgecolors="none")
            a0.legend(loc="lower left", fontsize=8, markerscale=2)
            v = sub(d, d["gt_vis"] == 1)
            # one line per query from GT reprojection to VGGT endpoint, coloured by error on a log scale
            segs =np.stack([np.stack([v["gt_x"], v["gt_y"]], -1), np.stack([v["pred_x"], v["pred_y"]], -1)], 1)
            lc = LineCollection(segs, cmap="plasma", norm=matplotlib.colors.LogNorm(0.5, 50), linewidths=1.0)
            lc.set_array(np.clip(v["err_px"], 0.5, 50)); a1.add_collection(lc)
            a1.scatter(v["gt_x"], v["gt_y"], s=6, c="white", edgecolors="k", linewidths=0.3, label="GT reprojection", zorder=3)
            a1.scatter(v["pred_x"], v["pred_y"], s=6, c="#00e5ff", edgecolors="none", label="VGGT track", zorder=3)
            a1.legend(loc="lower left", fontsize=8, markerscale=2)
            a0.set_title(f"{mat}: reference az 0, {len(set(d['qid']))} queries", fontsize=10)
            a1.set_title(f"{mat}: az +30, err mean {np.mean(v['err_px']):.1f} px, median {np.median(v['err_px']):.1f} px", fontsize=10)
            for x in (a0, a1):
                x.set_xticks([]); x.set_yticks([])
            fig.colorbar(lc, ax=a1, fraction=0.046, label="endpoint error (px, log scale)")
        fig.suptitle(f"{s}, input {inp}: {label} glass - black gap ({dv:+.1f} px mean error)", fontsize=12)
        fig.tight_layout(); fig.savefig(fd / f"tracks_{label}_{s.replace('/', '_')}.png", dpi=130); plt.close(fig)
    inputs = sorted(set(t["input"]), key=lambda s: (s != "rgb", s))
    fig, axs = plt.subplots(1, len(inputs), figsize=(5.2 * len(inputs), 4.6), squeeze=False, sharey=True)
    for ax, inp_ in zip(axs[0], inputs):
        R = {(r["set"], r["material"]): r for r in ps if r["input"] == inp_ and r["tag"] == "all" and r["light"] == "monitor"}
        common = sorted(s for s, m in R if m == "glass" and (s, "black") in R)
        shapes = sorted(set(R[(s, "glass")]["shape"] for s in common))
        # per shape: black at x - 0.15, glass at x + 0.15, grey line joins the two materials of each set
        for i, shp in enumerate(shapes):
            ss =[s for s in common if R[(s, "glass")]["shape"] == shp]
            b = [R[(s, "black")]["err_mean"] for s in ss]; g = [R[(s, "glass")]["err_mean"] for s in ss]
            for bb, gg in zip(b, g):
                ax.plot([i - 0.15, i + 0.15], [bb, gg], color="0.7", lw=0.8, zorder=1)
            ax.scatter([i - 0.15] * len(ss), b, c=BL, s=16, label="black (opaque)" if i == 0 else None, zorder=3)
            ax.scatter([i + 0.15] * len(ss), g, c=GL, s=16, label="glass" if i == 0 else None, zorder=3)
        ax.set_xticks(range(len(shapes))); ax.set_xticklabels(shapes, rotation=40, ha="right")
        ax.set_yscale("log"); ax.set_title(f"input {inp_}", fontsize=10)
        ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].set_ylabel("mean track endpoint error (px), per set"); axs[0, 0].legend(fontsize=8)
    fig.suptitle("Monitor lighting, paired sets (el 20/35/50): glass vs opaque twin")
    fig.tight_layout(); fig.savefig(fd / "paired_error_by_shape.png", dpi=130); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    a = [r for r in ps if r["input"] == "rgb" and r["tag"] == "all" and r["light"] == "monitor" and r["material"] in ("glass", "black")]
    for ax, ycol, yl in ((axs[0], "conf", "mean track conf (target views)"), (axs[1], "vis", "mean track vis (target views)"),
                         (axs[2], "log_depth_conf", "mean log depth_conf at queries (ref view)")):
        for mat in ("black", "glass"):
            for grp in ("curved", "flat"):
                g = [r for r in a if r["material"] == mat and r["group"] == grp]
                # note: the legend calls the whole "flat" group "cube", though it also contains prism and gem
                if g:
                    ax.scatter([r["err_mean"] for r in g], [r[ycol] for r in g], s=46 if grp == "flat" else 20,
                               marker="s" if grp == "flat" else "o", c=GL if mat == "glass" else BL,
                               alpha=0.9 if grp == "flat" else 0.55, label=f"{mat}, {'cube' if grp == 'flat' else 'curved'}")
        ax.set_xscale("log"); ax.set_xlabel("mean track endpoint error (px)"); ax.set_ylabel(yl)
        ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=8)
    fig.suptitle("Input rgb, monitor lighting: one point per set. 'Confident and wrong' = right of the black cloud at the same height")
    fig.tight_layout(); fig.savefig(fd / "confidence_vs_error.png", dpi=130); plt.close(fig)
    if (out / "stretch_per_query.csv").exists():
        st = read_table(out / "stretch_per_query.csv")
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
        bins = np.linspace(-60, 60, 61)
        for light, col in (("textured", "#d1495b"), ("monitor", "#2a7fd4"), ("dark", "0.45")):
            m = (st["input"] == "rgb") & (st["light"] == light)
            if m.any():
                x = np.clip(st["d_surf"][m] - st["d_bg"][m], -60, 60)
                axs[0].hist(x, bins=bins, histtype="step", lw=1.6, color=col, density=True, label=f"{light} (n={m.sum()})")
                axs[1].scatter(st["d_surf"][m], st["d_bg"][m], s=3, alpha=0.25, c=col, label=light, edgecolors="none")
        axs[0].axvline(0, color="k", lw=0.8)
        axs[0].set_xlabel("d(track, glass surface) - d(track, refracted background)  [px]\n> 0: track is closer to the background point")
        axs[0].set_ylabel("density"); axs[0].legend(fontsize=8); axs[0].set_title("glass, rgb input")
        lim = [0.3, 300]
        axs[1].plot(lim, lim, "k", lw=0.8); axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlim(lim); axs[1].set_ylim(lim)
        axs[1].set_xlabel("distance to glass-surface reprojection (px)"); axs[1].set_ylabel("distance to refracted-background location (px)")
        axs[1].legend(fontsize=8, markerscale=4); axs[1].set_title("below the diagonal: follows background")
        for x in axs:
            x.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(fd / "stretch_surface_vs_background.png", dpi=130); plt.close(fig)
    print("figs:", sorted(p.name for p in fd.glob("*.png")))


def main():
    """Parse args, discover complete sets, and run the requested stages in order."""
    ap =argparse.ArgumentParser(description="VGGT point tracks on glass vs opaque twins")
    ap.add_argument("--root", default="data/paper")
    ap.add_argument("--out", default="outputs/glass_tracks")
    ap.add_argument("--inputs", default="rgb,int_aolp_hsv")
    ap.add_argument("--materials", default="glass,black,twin")
    ap.add_argument("--limit", type=int, default=0, help="only the first N (scene, el) sets that have every material")
    ap.add_argument("--scenes", default="", help="comma-separated scene names to restrict to")
    ap.add_argument("--stage", default="vggt,analyze")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fp32-check", action="store_true", help="also run the first set in fp32 and report the bf16 effect")
    args = ap.parse_args()
    args.inputs = args.inputs.split(",")
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    sets = discover(root, args.materials.split(","), log)
    if args.scenes:
        sets = [s for s in sets if s[1] in args.scenes.split(",")]
    if args.limit:
        # keep only sets present for every requested material, so --limit runs stay paired
        mats = args.materials.split(",")
        full = [n for n in dict.fromkeys(s[0] for s in sets) if all(any(t[0] == n and t[3] == m for t in sets) for m in mats)]
        keep = set(full[:args.limit])
        sets = [s for s in sets if s[0] in keep]
    (out / "skipped.txt").write_text("\n".join(log) + "\n")
    print(f"{len(sets)} (set, material) runs; {len(log)} skipped (see skipped.txt)", flush=True)
    stages = args.stage.split(",")
    if "vggt" in stages:
        stage_vggt(args, sets, out)
    if "trace" in stages:
        stage_trace(args, sets, out)
    if "analyze" in stages:
        stage_analyze(args, out)
    if "figs" in stages:
        stage_figs(args, out)


if __name__ == "__main__":
    main()
