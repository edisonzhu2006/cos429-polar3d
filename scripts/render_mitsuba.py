"""Render synthetic polarized captures of glass objects + opaque twins with Mitsuba 3.

Each view is written in the pipeline-B capture format, so scripts/rgb_sfp.py,
vggt_inputs.py, and vggt_compare.py run on it unchanged:

    <out>/<shape>_<background>/<material>_v<turntable deg>/
        pol_000.png pol_045.png pol_090.png pol_135.png   sRGB, auto-exposed per capture
        mask.png                                          GT object mask
        gt.npz      normals (OpenCV frame), depth (z), mask, K
        stokes.npz  linear float S (3, H, W, 3), skips 8-bit quantization
        meta.json

    uv pip install -e ".[sim]"
    python scripts/render_mitsuba.py --shapes sphere cup bottle --backgrounds dark textured --views 0 90 180
"""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from polar3d.io import save_image
from polar3d.mitsuba_render import SHAPES, SceneConfig, init_mitsuba, polarizer_images, render_gt, render_stokes


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)


def write_capture(out: Path, S, gt, angles_deg, cfg, noise, seed):
    out.mkdir(parents=True, exist_ok=True)
    imgs = polarizer_images(S, np.radians(angles_deg))
    exposure = 0.9 / max(float(np.percentile(imgs.max(0), 99.5)), 1e-6)  # like locking exposure per view
    rng = np.random.default_rng(seed)
    for a, im in zip(angles_deg, imgs):
        im = im * exposure
        if noise > 0:
            im = im + rng.normal(0, noise, im.shape)
        save_image(out / f"pol_{int(round(a)):03d}.png", linear_to_srgb(np.clip(im, 0, 1)))
    save_image(out / "mask.png", np.repeat(gt["mask"][..., None].astype(float), 3, -1))
    np.savez_compressed(out / "gt.npz", **gt)
    np.savez_compressed(out / "stokes.npz", S=S.astype(np.float32))
    (out / "meta.json").write_text(json.dumps({**asdict(cfg), "angles_deg": list(angles_deg),
                                               "exposure": exposure, "noise": noise}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mitsuba")
    ap.add_argument("--shapes", nargs="+", default=["sphere", "cup"], choices=SHAPES)
    ap.add_argument("--mesh", help="render this .obj/.ply instead of --shapes (scaled to ~1 unit)")
    ap.add_argument("--materials", nargs="+", default=["glass", "twin"], choices=["glass", "tinted", "frosted", "twin", "black"])
    ap.add_argument("--backgrounds", nargs="+", default=["dark"], choices=["dark", "textured"])
    ap.add_argument("--views", type=float, nargs="+", default=[0], help="turntable angles in degrees")
    ap.add_argument("--angles", type=float, nargs="+", default=[0, 45, 90, 135], help="polarizer angles")
    ap.add_argument("--ior", type=float, default=1.5)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian sensor noise std, linear units after exposure")
    ap.add_argument("--light", choices=["softbox", "monitor"], default="softbox",
                    help="softbox = lighting A; monitor = lighting B, a white monitor behind the object")
    ap.add_argument("--light-angles", nargs="+", default=None,
                    help="monitor polarizer angles in deg, or 'none' for unpolarized (one capture each)")
    ap.add_argument("--cam-az", type=float, nargs="+", default=[0], help="camera orbit azimuths in deg")
    ap.add_argument("--cam-el", type=float, nargs="+", default=[30], help="camera elevations in deg")
    ap.add_argument("--scene", choices=["lab", "kitchen"], default="lab")
    ap.add_argument("--kitchen-dir", default="data/kitchen", help="hdri/*.hdr and tex/*.jpg (Poly Haven, CC0)")
    ap.add_argument("--hdris", nargs="+", default=None, help="kitchen: HDRI names (default: all in kitchen-dir/hdri)")
    ap.add_argument("--clutter-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--fill", type=float, default=0.0, help="kitchen: liquid level, fraction of the cavity height")
    ap.add_argument("--liquid", choices=["water", "wine"], default="water")
    ap.add_argument("--variant", help="Mitsuba variant (default: fastest *_spectral_polarized available)")
    args = ap.parse_args()

    mi = init_mitsuba(args.variant)
    print(f"mitsuba {mi.__version__}, variant {mi.variant()}")
    if args.scene == "kitchen":
        return render_kitchen(args, mi)
    shapes = [Path(args.mesh).stem] if args.mesh else args.shapes
    lights = [None if a == "none" else float(a) for a in (args.light_angles or ["none"])]
    for shape in shapes:
        for bg in args.backgrounds:
            scene_dir = f"{shape}_{bg}" if args.light == "softbox" else f"{shape}_monitor"
            for view in args.views:
                for az in args.cam_az:
                    for el in args.cam_el:
                        for i, mat in enumerate(args.materials):
                            for L in lights:
                                cfg = SceneConfig(shape=shape, mesh_path=args.mesh, material=mat, ior=args.ior,
                                                  background=bg, rotation_deg=view, size=args.size, spp=args.spp,
                                                  camera_azimuth_deg=az, elevation_deg=el,
                                                  light=args.light, light_pol_deg=L)
                                t0 = time.time()
                                S = render_stokes(mi, cfg, seed=i)
                                gt = render_gt(mi, cfg)
                                name = f"{mat}_v{int(round(view)):03d}"
                                if (az, el) != (0, 30):
                                    name += f"_az{int(az):+d}_el{int(el)}"
                                out = Path(args.out) / scene_dir / name
                                if args.light_angles:
                                    out = out / ("Lnone" if L is None else f"L{int(round(L)):03d}")
                                write_capture(out, S, gt, args.angles, cfg, args.noise, seed=i)
                                print(f"{out}  ({time.time() - t0:.1f}s)", flush=True)
            if args.light == "monitor":
                break  # background setting does not apply to the monitor setup


def render_kitchen(args, mi):
    """<out>/<shape>_kitchen/<mat>_<hdri>_s<seed>_az<az>_el<el>/ ; one counter texture and HDRI
    rotation per (hdri, seed), so all views of a layout share the same scene (multi-view sets)."""
    kd = Path(args.kitchen_dir)
    hdris = args.hdris or sorted(p.name.replace("_2k.hdr", "") for p in (kd / "hdri").glob("*_2k.hdr"))
    texs = sorted((kd / "tex").glob("*.jpg"))
    for shape in args.shapes:
        for hi, h in enumerate(hdris):
            for seed in args.clutter_seeds:
                rng = np.random.default_rng(1000 * hi + seed)
                tex, rot = texs[(hi + seed) % len(texs)], float(rng.uniform(0, 360))
                for az in args.cam_az:
                    for el in args.cam_el:
                        for i, mat in enumerate(args.materials):
                            tag = args.liquid if args.fill > 0 else mat  # glass_* = empty, water_* / wine_* = filled
                            out = Path(args.out) / f"{shape}_kitchen" / f"{tag}_{h}_s{seed}_az{int(az):+d}_el{int(el)}"
                            if (out / "meta.json").exists():  # resume after a crash: meta.json is written last
                                continue
                            cfg = SceneConfig(shape=shape, material=mat, ior=args.ior, background="kitchen",
                                              size=args.size, spp=args.spp, camera_azimuth_deg=az, elevation_deg=el,
                                              scene="kitchen", hdri=str(kd / "hdri" / f"{h}_2k.hdr"), hdri_rot_deg=rot,
                                              counter_tex=str(tex), clutter_seed=1000 * hi + seed,
                                              fill=args.fill, liquid=args.liquid)
                            t0 = time.time()
                            S = render_stokes(mi, cfg, seed=i)
                            gt = render_gt(mi, cfg)
                            write_capture(out, S, gt, args.angles, cfg, args.noise, seed=i)
                            print(f"{out}  ({time.time() - t0:.1f}s, visible {gt['mask'].mean() * 100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
