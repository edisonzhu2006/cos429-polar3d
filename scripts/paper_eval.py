"""Paper experiments: single-view VGGT on polarization-encoded RGB inputs, scored against GT.

Experiments are defined in EXPERIMENTS below (see docs/experiments.md). Results are appended
to <out>/results.jsonl, one row per (experiment, capture, encoding, noise), so a run can be
stopped and restarted and only missing rows are computed.

    python scripts/paper_eval.py --exp E1 E3 E2 E6 E5 E4 --root data/paper --out outputs/paper
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from polar3d.eval import align_scale_shift, depth_metrics, normal_metrics
from polar3d.inputs import _to_srgb
from polar3d.io import aolp_to_rgb, save_image
from polar3d.polarization import aolp, collapse_channels, dolp, stokes_from_four

# ---------------------------------------------------------------- encodings


def _hsv(v, phi, sat):
    return v[..., None] * ((1 - sat[..., None]) + sat[..., None] * aolp_to_rgb(np.mod(phi, np.pi)))


def _gate(rho, lo=0.01, width=0.04):  # AoLP is undefined where light is unpolarized
    return np.clip((rho - lo) / width, 0, 1)


def blur_polarized(S: np.ndarray, sigma_px: float) -> np.ndarray:
    """Denoise the polarized part: Gaussian-blur S1, S2 (S0 untouched). Separable, reflect padding."""
    r = int(np.ceil(3 * sigma_px))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_px) ** 2); k /= k.sum()
    out = S.copy()
    for i in (1, 2):
        x = np.pad(S[i], ((r, r), (r, r), (0, 0)), mode="reflect")
        x = sum(k[j] * x[j:j + S.shape[1]] for j in range(2 * r + 1))
        out[i] = sum(k[j] * x[:, j:j + S.shape[2]] for j in range(2 * r + 1))
    return out


def encode(name: str, S: np.ndarray, gt: dict, rng) -> np.ndarray:
    """S: linear RGB Stokes (3, H, W, 3), repo AoLP convention. Returns (H, W, 3) in [0, 1].
    A suffix '+blur<px>' denoises S1/S2 first (E9)."""
    if "+blur" in name:
        name, px = name.split("+blur")
        S = blur_polarized(S, float(px))
    Sg = collapse_channels(S)
    phi, rho = aolp(Sg), dolp(Sg)
    v = _to_srgb(S[0].mean(-1))
    g = _gate(rho)
    rho_n = np.clip(rho / max(np.percentile(rho, 99), 1e-6), 0, 1)
    if name == "rgb":
        return _to_srgb(S[0])
    if name == "glare_only":
        return _to_srgb(np.sqrt(S[1] ** 2 + S[2] ** 2))
    if name == "int_aolp_hsv":
        return _hsv(v, phi, g)
    if name == "int_aolp_hsv_dolp":
        return _hsv(v, phi, rho_n * g)
    if name == "int_aolp_cos_sin":
        return np.stack([v, 0.5 + 0.5 * rho_n * np.cos(2 * phi), 0.5 + 0.5 * rho_n * np.sin(2 * phi)], -1)
    if name == "aolp_only":  # no intensity at all
        return aolp_to_rgb(phi) * g[..., None]
    # --- controls: what in the AoLP image does VGGT use?
    if name.startswith("hsv_rot"):  # hue offset: is any one color mapping special?
        return _hsv(v, phi + np.radians(float(name[7:])), g)
    if name == "hsv_shuffle":  # same colored pixels and hue histogram, spatial structure destroyed
        idx = np.flatnonzero(g > 0)
        p = phi.copy().ravel()
        p[idx] = p[rng.permutation(idx)]
        return _hsv(v, p.reshape(phi.shape), g)
    if name == "hsv_tint":  # same colored pixels, one constant hue: visibility cue only
        z = np.exp(2j * phi)[g > 0].mean() if (g > 0).any() else 1.0
        return _hsv(v, np.full_like(phi, 0.5 * np.angle(z)), g)
    if name == "hsv_oracle":  # AoLP replaced by GT normal azimuth on the GT mask: upper bound
        n, m = gt["normals"], gt["mask"]
        return _hsv(v, np.arctan2(n[..., 1], n[..., 0]), np.where(m, 1.0, g))
    # --- E8: visibility upper bounds (use GT, not achievable in practice)
    if name == "gt_mask_tint":  # perfect segmentation, constant hue, no polarization
        return _hsv(v, np.full_like(phi, np.pi / 2), gt["mask"].astype(float))
    if name == "gt_mask_bg_black":  # plain photo with the background removed
        return _to_srgb(S[0]) * gt["mask"][..., None]
    if name == "gt_normals_rgb":  # the GT normal map itself as the image: can VGGT read a color geometry code?
        n = gt["normals"] * np.array([1, -1, -1])  # OpenCV -> usual normal-map colors (x right, y up, z to camera)
        return np.where(gt["mask"][..., None], 0.5 * (1 + n), 0)
    if name == "hsv_oracle_dgate":  # GT orientation hue on exactly the pixels hsv_tint colors
        n = gt["normals"]
        return _hsv(v, np.arctan2(n[..., 1], n[..., 0]), g)
    if name.startswith("hsv_gate"):  # DoLP gate threshold sensitivity
        lo = float(name[8:])
        return _hsv(v, phi, _gate(rho, lo, max(lo * 4, 1e-3)))
    raise ValueError(name)


def add_sensor_noise(S: np.ndarray, sigma: float, rng, bits: int = 12) -> np.ndarray:
    """Simulate a 4-direction polarization sensor: render I_0/45/90/135, add shot + read noise
    (std sigma at full scale, read std sigma / 2), quantize, and re-estimate Stokes."""
    a = np.radians([0, 45, 90, 135])
    I = np.stack([0.5 * (S[0] + S[1] * np.cos(2 * t) + S[2] * np.sin(2 * t)) for t in a])
    e = 1.0 / max(float(np.percentile(I.max(0), 99.5)), 1e-9)
    I = I * e
    if sigma > 0:
        I = I + rng.normal(0, 1, I.shape) * np.sqrt((sigma / 2) ** 2 + sigma ** 2 * np.clip(I, 0, None))
    q = 2 ** bits - 1
    I = np.round(np.clip(I, 0, 1) * q) / q
    return stokes_from_four(*I) / e


# ---------------------------------------------------------------- experiments

MAIN = ["rgb", "glare_only", "int_aolp_hsv", "int_aolp_hsv_dolp", "int_aolp_cos_sin", "aolp_only"]
VIS = ["hsv_tint", "hsv_shuffle", "hsv_oracle"]  # visibility-vs-orientation controls (E3), carried to all axes
CORE = ["rgb", "glare_only", "int_aolp_hsv", "int_aolp_cos_sin"]
EXPERIMENTS = {
    # name: (capture globs relative to root, encodings, noise levels)
    "E1": (["main/*_monitor/glass_*", "main/*_dark/glass_*"], MAIN, [0.0]),
    "E2": (["main/*_monitor/black_*", "main/*_monitor/twin_*"], MAIN + VIS, [0.0]),
    "E3": (["main/*_monitor/glass_*", "main/*_dark/glass_*"], ["hsv_rot45", "hsv_rot90", "hsv_shuffle", "hsv_tint", "hsv_oracle",
                                        "hsv_gate0.003", "hsv_gate0.03", "hsv_oracle_dgate"], [0.0]),
    "E4": ([f"main/*_monitor/glass_*_az[-+][03]*_el{e}" for e in (20, 35, 50)], MAIN + VIS, [0.005, 0.01, 0.02, 0.04]),
    "E5": (["ior*/*_monitor/glass_*"], MAIN + VIS, [0.0]),
    "E6": (["main/*_textured/glass_*"], MAIN + VIS + ["hsv_oracle_dgate"], [0.0]),
    "E8": (["main/*_monitor/glass_*", "main/*_dark/glass_*", "main/*_textured/glass_*"], ["gt_mask_tint", "gt_mask_bg_black", "gt_normals_rgb"], [0.0]),
}
EXPERIMENTS["E11"] = (["main/*_monitor/tinted_*", "main/*_monitor/frosted_*"], MAIN + VIS, [0.0])
# kitchen scenes (HDRI interiors, glossy counter, clutter): the realistic setting
EXPERIMENTS["K1"] = (["kitchen/*_kitchen/glass_*"], MAIN + VIS + ["hsv_oracle_dgate", "gt_mask_tint", "gt_normals_rgb"], [0.0])
EXPERIMENTS["K4"] = ([f"kitchen/*_kitchen/glass_*_az{a}_el35" for a in ("-20", "+0", "+20")],
                     ["rgb", "glare_only", "int_aolp_hsv", "hsv_tint", "hsv_oracle"], [0.005, 0.01, 0.02])
# cross-model (M*): same inputs through other frozen models (run with --model da2 / moge2 / vggt)
ORIG9 = ("sphere", "cube", "cup", "cylinder", "bottle", "bowl", "vase", "flask", "wineglass")
XM = ["rgb", "glare_only", "int_aolp_hsv", "int_aolp_cos_sin", "aolp_only", "hsv_tint"]
EXPERIMENTS["M1"] = ([f"main/{s}_{b}/glass_*" for s in ORIG9 for b in ("monitor", "dark")], XM, [0.0])
EXPERIMENTS["M2"] = (["kitchen/*_kitchen/glass_*"], XM, [0.0])
EXPERIMENTS["M3"] = ([f"main/{s}_monitor/black_*" for s in ORIG9], ["rgb", "glare_only"], [0.0])
# liquids (W*): same kitchen layouts and views as K1 (seed 0), vessels filled with water or wine
EXPERIMENTS["W1"] = (["kitchen/*_kitchen/water_*", "kitchen/*_kitchen/wine_*"], MAIN + VIS + ["gt_mask_tint"], [0.0])
EXPERIMENTS["MW"] = (["kitchen/*_kitchen/water_*", "kitchen/*_kitchen/wine_*"], XM, [0.0])
EXPERIMENTS["E9"] = (EXPERIMENTS["E4"][0], [f"{e}+blur{px}" for e in ("glare_only", "int_aolp_hsv", "hsv_tint")
                                          for px in (1.5, 3)], [0.005, 0.01, 0.02])
FIG_VIEWS = ("_az+0_el35", "_az-30_el20")  # save images + predictions for these views


def find(cap: Path, f: str) -> Path:
    return cap / f if (cap / f).exists() else cap / "Lnone" / f


def capture_info(cap: Path, root: Path) -> dict:
    meta = json.loads(find(cap, "meta.json").read_text())
    return {"capture": str(cap.relative_to(root)), "shape": meta["shape"], "material": meta["material"],
            "light": meta["light"], "background": meta["background"] if meta["light"] == "softbox" else "monitor",
            "ior": meta["ior"], "az": meta["camera_azimuth_deg"], "el": meta["elevation_deg"],
            "env": Path(meta.get("hdri") or "").stem.replace("_2k", ""), "clutter_seed": meta.get("clutter_seed", 0)}


def score(pred: dict, gt: dict) -> dict:
    m = gt["mask"]
    r = normal_metrics(pred["normals"], gt["normals"], m)
    r.update(depth_metrics(pred["depth"], gt["depth"], m))
    za = align_scale_shift(pred["depth"], gt["depth"], m)
    r["depth_absrel"] = float(np.mean(np.abs(za[m] - gt["depth"][m]) / gt["depth"][m]) * 100)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=list(EXPERIMENTS))
    ap.add_argument("--root", default="data/paper")
    ap.add_argument("--out", default="outputs/paper")
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", default="vggt", choices=["vggt", "da2", "moge2"])
    args = ap.parse_args()
    from polar3d.models import run_model, score_any

    root, out = Path(args.root), Path(args.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    res = out / ("results.jsonl" if args.model == "vggt" else f"results_{args.model}.jsonl")
    done = set()
    if res.exists():
        for line in res.read_text().splitlines():
            r = json.loads(line)
            done.add((r["exp"], r["capture"], r["encoding"], r["noise"]))

    for exp in args.exp:
        globs, encs, noises = EXPERIMENTS[exp]
        caps = sorted({c for g in globs for c in root.glob(g) if find(c, "meta.json").exists()})
        print(f"== {exp}: {len(caps)} captures x {len(encs)} encodings x {len(noises)} noise", flush=True)
        t0, n_new = time.time(), 0
        for cap in caps:
            info = capture_info(cap, root)
            todo = [(e, s) for s in noises for e in encs if (exp, info["capture"], e, s) not in done]
            if not todo:
                continue
            S0 = np.load(find(cap, "stokes.npz"))["S"].astype(np.float64)
            g = dict(np.load(find(cap, "gt.npz")))
            g["mask"] = g["mask"].astype(bool)
            fig = exp in ("E1", "E2", "E6") and cap.name.endswith(FIG_VIEWS)
            with res.open("a") as f:
                for enc, sigma in todo:
                    rng = np.random.default_rng(zlib.crc32(f"{info['capture']}|{enc}|{sigma}".encode()))
                    S = add_sensor_noise(S0, sigma, rng) if sigma > 0 else S0
                    img = np.clip(np.nan_to_num(encode(enc, S, g, rng)), 0, 1)
                    pred = run_model(args.model, img, device=args.device)
                    sc = score(pred, g) if args.model == "vggt" else score_any(pred, g)
                    row = {"exp": exp, **info, "encoding": enc, "noise": sigma, "model": args.model, **sc}
                    f.write(json.dumps(row) + "\n"); f.flush()
                    done.add((exp, info["capture"], enc, sigma)); n_new += 1
                    if fig and args.model == "vggt":
                        stem = f"{info['capture'].replace('/', '__')}__{enc}"
                        save_image(out / "figs" / f"{stem}.png", img)
                        np.savez_compressed(out / "figs" / f"{stem}.npz", depth=pred["depth"].astype(np.float16),
                                            normals=pred["normals"].astype(np.float16))
            el = time.time() - t0
            print(f"{exp} {info['capture']}: {n_new} rows, {el / max(n_new, 1):.2f}s/row", flush=True)
        print(f"== {exp} done", flush=True)


if __name__ == "__main__":
    main()
