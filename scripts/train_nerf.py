"""Pipeline A: NeRF with polarization (AoLP) supervision on density normals.

    python scripts/train_nerf.py --scene data/my_scene --lambda-pol 0.1 --iters 20000
    python scripts/train_nerf.py --scene data/my_scene --lambda-pol 0     # RGB-only baseline

Compare the two runs: polarization should mostly help geometry (normals, depth),
especially on textureless or shiny surfaces where photometric consistency is weak.
"""
import argparse
import time
from pathlib import Path

import torch

from polar3d.nerf import PolarNeRF, aolp_loss, psnr, render_rays, rgb_loss, world_normals_to_image_azimuth
from polar3d.nerf.data import load_polar_scene


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", default="outputs/nerf")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lambda-pol", type=float, default=0.1)
    ap.add_argument("--pol-warmup", type=int, default=2000, help="RGB-only iterations before the AoLP loss turns on")
    ap.add_argument("--reflection", choices=["diffuse", "specular"], default="diffuse")
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--white-bkgd", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    args = ap.parse_args()

    dev = pick_device()
    data = load_polar_scene(args.scene, downscale=args.downscale)
    print(f"{data['n_views']} views, {data['H']}x{data['W']}, {data['rgb'].shape[0]} rays, device={dev}")
    keys = ["rays_o", "rays_d", "c2w_rot", "rgb", "aolp", "dolp"]
    D = {k: data[k] for k in keys}

    model = PolarNeRF().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1 / max(args.iters, 1)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for it in range(1, args.iters + 1):
        idx = torch.randint(0, D["rgb"].shape[0], (args.batch,))
        b = {k: v[idx].to(dev) for k, v in D.items()}
        use_pol = args.lambda_pol > 0 and it > args.pol_warmup
        r = render_rays(model, b["rays_o"], b["rays_d"], data["near"], data["far"], n_samples=args.samples,
                        white_bkgd=args.white_bkgd, with_normals=use_pol)
        l_rgb = rgb_loss(r["rgb"], b["rgb"])
        loss = l_rgb
        l_pol = torch.zeros((), device=dev)
        if use_pol:
            az = world_normals_to_image_azimuth(r["normal"], b["c2w_rot"])
            l_pol = aolp_loss(az, b["aolp"], b["dolp"], args.reflection, mask=(r["acc"] > 0.5).float())
            loss = loss + args.lambda_pol * l_pol
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if it % args.log_every == 0:
            print(f"it {it:6d}  rgb {l_rgb.item():.5f}  psnr {psnr(l_rgb).item():5.2f}  "
                  f"pol {l_pol.item():.4f}  {time.time() - t0:6.1f}s")
        if it % args.ckpt_every == 0 or it == args.iters:
            torch.save({"model": model.state_dict(), "args": vars(args), "it": it}, out / "ckpt.pt")


if __name__ == "__main__":
    main()
