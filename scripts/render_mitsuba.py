# GenAI: written by GenAI under our direction.
"""Render the synthetic polarization dataset with Mitsuba 3.

For every combination of shape, material, background, turntable angle, camera
azimuth/elevation and (optionally) light polarizer angle, renders Stokes images
plus first-surface ground truth and writes one capture directory:

    pol_XXX.png   sRGB image behind a linear polarizer at XXX degrees (one per --angles)
    mask.png      object mask
    gt.npz        normals (camera frame), depth, mask, K  (see mitsuba_render.render_gt)
    stokes.npz    S, float32 (3, H, W, 3): linear [S0, S1, S2] x RGB before exposure
    meta.json     the SceneConfig plus angles, exposure and noise

Lab layout:     <out>/<shape>_<background|monitor>/<material>_vNNN[_az+A_elE][/L<pol>]
Kitchen layout: <out>/<shape>_kitchen/<material|liquid>_<hdri>_s<seed>_az+A_elE

Examples:
    python scripts/render_mitsuba.py --shapes sphere cup --materials glass twin
    python scripts/render_mitsuba.py --scene kitchen --kitchen-dir data/kitchen \
        --shapes cup wineglass --cam-az -20 0 20 --cam-el 20 35 --size 384 --spp 768
"""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from polar3d.io import save_image
from polar3d.mitsuba_render import (SHAPES, SceneConfig, init_mitsuba, polarizer_images, render_gt, render_stokes,
                                    softbox_blocked_fraction)


def linear_to_srgb(x):
    """Standard sRGB transfer curve (linear -> display-encoded)."""
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)


def write_capture(out: Path, S, gt, angles_deg, cfg, noise, seed):
    """Write one capture directory from Stokes S (3, H, W, 3) and the GT dict.

    All polarizer images share one exposure so their relative intensities (and thus
    the Stokes fit downstream) are preserved. Noise is added after exposure, before
    clipping and sRGB encoding, like sensor read noise.
    """
    out.mkdir(parents=True, exist_ok=True)
    imgs = polarizer_images(S, np.radians(angles_deg))
    # Scale so the 99.5th percentile of the brightest polarizer image lands at 0.9,
    # leaving a few specular highlights to clip.
    exposure = 0.9 / max(float(np.percentile(imgs.max(0), 99.5)), 1e-6)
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
    # A custom --mesh is named after its file and rendered instead of --shapes.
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
                                blocked = softbox_blocked_fraction(cfg)
                                if blocked > 0:
                                    print(f"skip {scene_dir} {mat} az{az:+g} el{el:g}: softbox hides {blocked:.0%} of the view", flush=True)
                                    continue
                                t0 = time.time()
                                # Render and noise seed is the material index.
                                S = render_stokes(mi, cfg, seed=i)
                                gt = render_gt(mi, cfg)
                                name = f"{mat}_v{int(round(view)):03d}"
                                # The default camera keeps the short legacy name.
                                if (az, el) != (0, 30):
                                    name += f"_az{int(az):+d}_el{int(el)}"
                                out = Path(args.out) / scene_dir / name
                                if args.light_angles:
                                    out = out / ("Lnone" if L is None else f"L{int(round(L)):03d}")
                                write_capture(out, S, gt, args.angles, cfg, args.noise, seed=i)
                                print(f"{out}  ({time.time() - t0:.1f}s)", flush=True)
            # The monitor setup has no ground/backdrop texture, so --backgrounds is
            # irrelevant; render it once.
            if args.light == "monitor":
                break


def render_kitchen(args, mi):
    """Render kitchen captures for every shape x HDRI x clutter seed x camera x material.

    Resumable: captures whose meta.json already exists are skipped, which is what the
    retry loops in scripts/run_*.sh rely on after a renderer crash.
    """
    kd = Path(args.kitchen_dir)
    hdris = args.hdris or sorted(p.name.replace("_2k.hdr", "") for p in (kd / "hdri").glob("*_2k.hdr"))
    texs = sorted((kd / "tex").glob("*.jpg"))
    for shape in args.shapes:
        for hi, h in enumerate(hdris):
            for seed in args.clutter_seeds:
                # Per (HDRI, seed) pair: a deterministic counter texture, HDRI rotation and
                # clutter layout, shared by all cameras and materials so they are comparable.
                rng = np.random.default_rng(1000 * hi + seed)
                tex, rot = texs[(hi + seed) % len(texs)], float(rng.uniform(0, 360))
                for az in args.cam_az:
                    for el in args.cam_el:
                        for i, mat in enumerate(args.materials):
                            # With liquid, the directory is named by liquid (water/wine) not material.
                            tag = args.liquid if args.fill > 0 else mat
                            out = Path(args.out) / f"{shape}_kitchen" / f"{tag}_{h}_s{seed}_az{int(az):+d}_el{int(el)}"
                            if (out / "meta.json").exists():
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
