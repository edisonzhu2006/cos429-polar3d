# GenAI: written by GenAI under our direction.
"""Single-view evaluation driver for the paper experiments (E1-E11, K*, M*, W1, MW).

For every capture matched by an experiment's globs, this builds each input encoding
(rgb, glare_only, int_aolp_hsv, controls, GT upper bounds, ...) from the rendered Stokes
image, optionally after simulated sensor noise, runs one depth/normal model on it
(VGGT by default, or Depth Anything V2 / MoGe-2 via ``--model``), scores it against
the Mitsuba GT on the object mask, and appends one JSON row per
(experiment, capture, encoding, noise) to ``<out>/results.jsonl``
(``results_<model>.jsonl`` for non-VGGT models). Rows already present are skipped,
so the script is resumable after a crash.

Inputs:  ``<root>/<group>/<shape>_<light>/<material>_az.._el../`` capture folders with
         ``stokes.npz`` (S, shape 3xHxWx3), ``gt.npz`` (depth, normals, mask) and
         ``meta.json``, as written by ``scripts/render_mitsuba.py``. Some captures keep
         these files in an ``Lnone/`` subfolder.
Outputs: results JSONL consumed by ``scripts/paper_tables.py`` and
         ``scripts/make_figures.py``; for E1/E2/E6 at the two ``FIG_VIEWS`` views,
         also the input image and the predicted depth/normals under ``<out>/figs/``.

Usage:
    python scripts/paper_eval.py --exp E1 E3 --root data/paper --out outputs/paper
    python scripts/paper_eval.py --model moge2 --exp M1 M2

Experiment IDs (see docs/experiments.md):
    E1 main glass, E2 opaque, E3 controls, E4 sensor noise, E5 IOR, E6 textured backdrop,
    E8 GT visibility upper bounds, E9 noise + S1/S2 denoising, E11 tinted/frosted glass,
    K1 kitchen scenes, K4 kitchen noise, M1-M3 cross-model (lab glass, kitchen, opaque),
    W1 liquids (VGGT), MW liquids cross-model.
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
from polar3d.mitsuba_render import row_blocked
from polar3d.polarization import aolp, collapse_channels, dolp, stokes_from_four


def _hsv(v, phi, sat):
    """HSV-style composite: value = intensity ``v``, hue = angle ``phi`` (mod pi), saturation = ``sat``.

    Where ``sat`` is 0 the pixel stays gray (plain intensity); where it is 1 it takes the full hue color.
    """
    return v[..., None] * ((1 - sat[..., None]) + sat[..., None] * aolp_to_rgb(np.mod(phi, np.pi)))


def _gate(rho, lo=0.01, width=0.04):
    """DoLP saturation gate: linear ramp from 0 at DoLP ``lo`` (1%) to 1 at ``lo + width`` (5%)."""
    return np.clip((rho - lo) / width, 0, 1)


def blur_polarized(S: np.ndarray, sigma_px: float) -> np.ndarray:
    """Separable Gaussian blur of the polarized components S1, S2 only (S0 is left sharp). Used by E9."""
    # kernel truncated at 3 sigma, reflect-padded so the image size is unchanged
    r = int(np.ceil(3 * sigma_px))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_px) ** 2); k /= k.sum()
    out = S.copy()
    for i in (1, 2):
        x = np.pad(S[i], ((r, r), (r, r), (0, 0)), mode="reflect")
        x = sum(k[j] * x[j:j + S.shape[1]] for j in range(2 * r + 1))
        out[i] = sum(k[j] * x[:, j:j + S.shape[2]] for j in range(2 * r + 1))
    return out


# '+blur<px>' suffix denoises S1/S2 first
def encode(name: str, S: np.ndarray, gt: dict, rng) -> np.ndarray:
    """Build the RGB input image called ``name`` from Stokes ``S`` (3xHxWx3).

    ``gt`` is only read by the oracle / GT-based encodings (hsv_oracle*, gt_*); ``rng`` drives
    the random permutation in hsv_shuffle. Returns an HxWx3 float image, roughly in [0, 1].
    """
    if "+blur" in name:
        name, px = name.split("+blur")
        S = blur_polarized(S, float(px))
    Sg = collapse_channels(S)
    phi, rho = aolp(Sg), dolp(Sg)
    v = _to_srgb(S[0].mean(-1))
    g = _gate(rho)
    # DoLP normalized by its 99th percentile so the strongest polarization saturates at 1
    rho_n = np.clip(rho / max(np.percentile(rho, 99), 1e-6), 0, 1)
    if name == "rgb":
        return _to_srgb(S[0])
    if name == "glare_only":
        return _to_srgb(np.sqrt(S[1] ** 2 + S[2] ** 2))
    if name == "int_aolp_hsv":
        return _hsv(v, phi, g)
    if name == "int_aolp_hsv_dolp":
        return _hsv(v, phi, rho_n * g)
    # cos/sin of 2*AoLP: continuous encoding with no hue wrap at 0/180 deg
    if name == "int_aolp_cos_sin":
        return np.stack([v, 0.5 + 0.5 * rho_n * np.cos(2 * phi), 0.5 + 0.5 * rho_n * np.sin(2 * phi)], -1)
    if name == "aolp_only":
        return aolp_to_rgb(phi) * g[..., None]
    if name.startswith("hsv_rot"):
        return _hsv(v, phi + np.radians(float(name[7:])), g)
    # permutes AoLP among the gated pixels: same colors/histogram, no spatial structure
    if name == "hsv_shuffle":
        idx = np.flatnonzero(g > 0)
        p = phi.copy().ravel()
        p[idx] = p[rng.permutation(idx)]
        return _hsv(v, p.reshape(phi.shape), g)
    # single constant hue = circular mean of 2*AoLP over gated pixels; a pure visibility cue
    if name == "hsv_tint":
        z = np.exp(2j * phi)[g > 0].mean() if (g > 0).any() else 1.0
        return _hsv(v, np.full_like(phi, 0.5 * np.angle(z)), g)
    # hue from the GT normal azimuth, fully saturated on the whole GT mask (perfect AoLP signal)
    if name == "hsv_oracle":
        n, m = gt["normals"], gt["mask"]
        return _hsv(v, np.arctan2(n[..., 1], n[..., 0]), np.where(m, 1.0, g))
    if name == "gt_mask_tint":
        return _hsv(v, np.full_like(phi, np.pi / 2), gt["mask"].astype(float))
    if name == "gt_mask_bg_black":
        return _to_srgb(S[0]) * gt["mask"][..., None]
    # GT normal map as an image; y and z are flipped so it shows in standard normal-map colors
    if name == "gt_normals_rgb":
        n = gt["normals"] * np.array([1, -1, -1])
        return np.where(gt["mask"][..., None], 0.5 * (1 + n), 0)
    # GT azimuth hue but only on the DoLP-gated pixels, i.e. exactly the pixels hsv_tint colors
    if name == "hsv_oracle_dgate":
        n = gt["normals"]
        return _hsv(v, np.arctan2(n[..., 1], n[..., 0]), g)
    # gate threshold sweep: ramp from lo to 5*lo
    if name.startswith("hsv_gate"):
        lo = float(name[8:])
        return _hsv(v, phi, _gate(rho, lo, max(lo * 4, 1e-3)))
    raise ValueError(name)


# simulates a 0/45/90/135 polarization sensor
def add_sensor_noise(S: np.ndarray, sigma: float, rng, bits: int = 12) -> np.ndarray:
    """E4/E9/K4 noise model: render the four polarizer-angle intensities, add noise, quantize, refit Stokes.

    Intensities are exposure-normalized so the 99.5th percentile is full scale (1.0). Noise std is
    sqrt((sigma/2)^2 + sigma^2 * I): a read-noise floor of sigma/2 plus a shot-noise term that grows with
    signal, with ``sigma`` given as a fraction of full scale. The result is returned in the original units.
    """
    a = np.radians([0, 45, 90, 135])
    # Malus's law intensity behind a linear polarizer at angle t
    I = np.stack([0.5 * (S[0] + S[1] * np.cos(2 * t) + S[2] * np.sin(2 * t)) for t in a])
    e = 1.0 / max(float(np.percentile(I.max(0), 99.5)), 1e-9)
    I = I * e
    if sigma > 0:
        I = I + rng.normal(0, 1, I.shape) * np.sqrt((sigma / 2) ** 2 + sigma ** 2 * np.clip(I, 0, None))
    q = 2 ** bits - 1
    I = np.round(np.clip(I, 0, 1) * q) / q
    return stokes_from_four(*I) / e


# name -> (capture globs under --root, encodings, noise sigmas)
MAIN = ["rgb", "glare_only", "int_aolp_hsv", "int_aolp_hsv_dolp", "int_aolp_cos_sin", "aolp_only"]
VIS = ["hsv_tint", "hsv_shuffle", "hsv_oracle"]
CORE = ["rgb", "glare_only", "int_aolp_hsv", "int_aolp_cos_sin"]
EXPERIMENTS = {
    "E1": (["main/*_monitor/glass_*", "main/*_dark/glass_*"], MAIN, [0.0]),
    "E2": (["main/*_monitor/black_*", "main/*_monitor/twin_*"], MAIN + VIS, [0.0]),
    "E3": (["main/*_monitor/glass_*", "main/*_dark/glass_*"], ["hsv_rot45", "hsv_rot90", "hsv_shuffle", "hsv_tint", "hsv_oracle",
                                        "hsv_gate0.003", "hsv_gate0.03", "hsv_oracle_dgate"], [0.0]),
    # E4 subset: azimuths -30/0/+30 x elevations 20/35/50 = 9 views per shape
    "E4": ([f"main/*_monitor/glass_*_az[-+][03]*_el{e}" for e in (20, 35, 50)], MAIN + VIS, [0.005, 0.01, 0.02, 0.04]),
    "E5": (["ior*/*_monitor/glass_*"], MAIN + VIS, [0.0]),
    "E6": (["main/*_textured/glass_*"], MAIN + VIS + ["hsv_oracle_dgate"], [0.0]),
    "E8": (["main/*_monitor/glass_*", "main/*_dark/glass_*", "main/*_textured/glass_*"], ["gt_mask_tint", "gt_mask_bg_black", "gt_normals_rgb"], [0.0]),
}
EXPERIMENTS["E11"] = (["main/*_monitor/tinted_*", "main/*_monitor/frosted_*"], MAIN + VIS, [0.0])
EXPERIMENTS["K1"] = (["kitchen/*_kitchen/glass_*"], MAIN + VIS + ["hsv_oracle_dgate", "gt_mask_tint", "gt_normals_rgb"], [0.0])
EXPERIMENTS["K4"] = ([f"kitchen/*_kitchen/glass_*_az{a}_el35" for a in ("-20", "+0", "+20")],
                     ["rgb", "glare_only", "int_aolp_hsv", "hsv_tint", "hsv_oracle"], [0.005, 0.01, 0.02])
# the original 9 lab shapes; the cross-model runs M1/M3 skip the shapes added later
ORIG9 = ("sphere", "cube", "cup", "cylinder", "bottle", "bowl", "vase", "flask", "wineglass")
# reduced encoding set for the cross-model runs
XM = ["rgb", "glare_only", "int_aolp_hsv", "int_aolp_cos_sin", "aolp_only", "hsv_tint"]
EXPERIMENTS["M1"] = ([f"main/{s}_{b}/glass_*" for s in ORIG9 for b in ("monitor", "dark")], XM, [0.0])
EXPERIMENTS["M2"] = (["kitchen/*_kitchen/glass_*"], XM, [0.0])
EXPERIMENTS["M3"] = ([f"main/{s}_monitor/black_*" for s in ORIG9], ["rgb", "glare_only"], [0.0])
EXPERIMENTS["W1"] = (["kitchen/*_kitchen/water_*", "kitchen/*_kitchen/wine_*"], MAIN + VIS + ["gt_mask_tint"], [0.0])
EXPERIMENTS["MW"] = (["kitchen/*_kitchen/water_*", "kitchen/*_kitchen/wine_*"], XM, [0.0])
EXPERIMENTS["E9"] = (EXPERIMENTS["E4"][0], [f"{e}+blur{px}" for e in ("glare_only", "int_aolp_hsv", "hsv_tint")
                                          for px in (1.5, 3)], [0.005, 0.01, 0.02])
# views whose images and predictions are saved for figures
FIG_VIEWS = ("_az+0_el35", "_az-30_el20")


def find(cap: Path, f: str) -> Path:
    """Path of file ``f`` in a capture, falling back to the ``Lnone/`` (no polarized light) subfolder."""
    return cap / f if (cap / f).exists() else cap / "Lnone" / f


def capture_info(cap: Path, root: Path) -> dict:
    """Per-capture metadata columns for the results row; ``background`` is "monitor" for monitor-lit captures."""
    meta = json.loads(find(cap, "meta.json").read_text())
    return {"capture": str(cap.relative_to(root)), "shape": meta["shape"], "material": meta["material"],
            "light": meta["light"], "background": meta["background"] if meta["light"] == "softbox" else "monitor",
            "ior": meta["ior"], "az": meta["camera_azimuth_deg"], "el": meta["elevation_deg"],
            "env": Path(meta.get("hdri") or "").stem.replace("_2k", ""), "clutter_seed": meta.get("clutter_seed", 0)}


def score(pred: dict, gt: dict) -> dict:
    """VGGT metrics on the GT mask: normal angular error, depth r / RMSE, plus AbsRel (%) after scale+shift alignment."""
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
    # existing rows are loaded so finished (exp, capture, encoding, noise) combos are skipped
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
            if row_blocked(info):
                continue
            todo = [(e, s) for s in noises for e in encs if (exp, info["capture"], e, s) not in done]
            if not todo:
                continue
            S0 = np.load(find(cap, "stokes.npz"))["S"].astype(np.float64)
            g = dict(np.load(find(cap, "gt.npz")))
            g["mask"] = g["mask"].astype(bool)
            fig = exp in ("E1", "E2", "E6") and cap.name.endswith(FIG_VIEWS)
            with res.open("a") as f:
                for enc, sigma in todo:
                    # seeded per (capture, encoding, noise) so noise and shuffles are reproducible across resumes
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
