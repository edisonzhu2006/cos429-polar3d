"""Polarized-monitor lighting at several angles: does it resolve reflection vs transmission?

Input: renders from
    python scripts/render_mitsuba.py --light monitor --light-angles none 0 45 90 135 \
        --cam-az -40 0 40 --cam-el 15 30 50 --materials glass black ...
i.e. <root>/<shape>_monitor/<capture>/L{none,000,045,090,135}/ (stokes.npz + gt.npz).

Per pixel, the 4 polarized light angles give the linear 3x3 Mueller matrix M (S_out = M S_in).
Its first row is the diattenuation: how the output intensity depends on the input
polarization. Reflection near Brewster's angle is strongly diattenuating (max for light
polarized perpendicular to the plane of incidence -> axis = azimuth + 90); transmission
through glass is weakly diattenuating (max parallel -> axis = azimuth). So:

    reflection-dominated  if |D| > tau   -> azimuth = D axis - 90
    transmission-dominated otherwise      -> azimuth = D axis

Scored as azimuth error modulo 180 deg (the front/back flip is left to VGGT, as before),
against the passive unpolarized-light baselines.

    python scripts/light_angles.py --root data/mitsuba --out outputs/light_angles
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polar3d.io import aolp_to_rgb
from polar3d.polarization import aolp, dolp

LIGHTS = ["L000", "L045", "L090", "L135"]


def d180(a, b):  # angle difference modulo 180 deg, in deg
    return np.degrees(np.abs(np.angle(np.exp(2j * (a - b))))) / 2


def load(cap: Path, L: str):
    S = np.load(cap / L / "stokes.npz")["S"].astype(np.float64).mean(-1)  # (3, H, W), RGB averaged
    return S


def calibrate_light_angles(cap: Path, mask: np.ndarray) -> np.ndarray:
    """Effective monitor polarization angle per light setting, from pixels seeing the monitor directly."""
    out = []
    for L in LIGHTS:
        S = load(cap, L)
        bg = (~mask) & (dolp(S) > 0.95) & (S[0] > 0.5 * np.percentile(S[0], 99))
        # circular mean of the doubled angle (AoLP is 180-deg periodic); nominal angle as fallback
        z = np.exp(2j * aolp(S)[bg]).mean() if bg.sum() > 50 else np.exp(2j * np.radians(int(L[1:])))
        out.append(np.mod(0.5 * np.angle(z), np.pi))
    return np.array(out)


def fit_mueller(cap: Path, theta_in: np.ndarray) -> np.ndarray:
    """Least-squares 3x3 linear Mueller matrix per pixel. Returns (H, W, 3, 3)."""
    Sin = np.stack([np.ones_like(theta_in), np.cos(2 * theta_in), np.sin(2 * theta_in)])  # (3, K)
    Sout = np.stack([load(cap, L) for L in LIGHTS], axis=-1)                              # (3, H, W, K)
    pinv = np.linalg.pinv(Sin)                                                            # (K, 3)
    return np.einsum("ihwk,kj->hwij", Sout, pinv)


def analyze(cap: Path, tau: float):
    g = np.load(cap / "L000" / "gt.npz")
    m, n = g["mask"], g["normals"]
    az = np.arctan2(n[..., 1], n[..., 0])
    theta = calibrate_light_angles(cap, m)
    M = fit_mueller(cap, theta)
    m00 = np.maximum(M[..., 0, 0], 1e-9)
    D = np.hypot(M[..., 0, 1], M[..., 0, 2]) / m00
    psi = 0.5 * np.arctan2(M[..., 0, 2], M[..., 0, 1])
    S_un = load(cap, "Lnone")
    phi, rho = aolp(S_un), dolp(S_un)

    lit = m & (m00 > 0.02 * np.percentile(m00[m], 99))  # pixels where the monitor contributes at all
    refl = D > tau
    az_mueller = np.where(refl, psi - np.pi / 2, psi)
    # ground-truth rule per pixel: which mechanism the measured diattenuation axis actually follows
    true_refl = d180(psi, az + np.pi / 2) < d180(psi, az)
    e = {
        "passive_refl_rule": d180(phi, az + np.pi / 2),       # fixed specular rule, unpolarized light
        "passive_either_oracle": np.minimum(d180(phi, az), d180(phi, az + np.pi / 2)),
        "mueller_D_rule": d180(az_mueller, az),               # no oracle
        "mueller_either_oracle": np.minimum(d180(psi, az), d180(psi, az + np.pi / 2)),
        # |D| is frame-independent, the D axis is not (input rays leave the monitor in other
        # directions than the calibration rays). So: classify with |D|, take the angle from
        # the unpolarized-light AoLP, which is already in the camera frame.
        "hybrid": d180(np.where(refl, phi - np.pi / 2, phi), az),
    }
    res = {k: float(np.median(v[lit])) for k, v in e.items()}
    res.update({
        "frac_lit": float(lit.sum() / max(m.sum(), 1)),
        "frac_reflection": float(true_refl[lit].mean()),
        "rule_accuracy": float((refl == true_refl)[lit].mean()),
        "median_D": float(np.median(D[lit])),
    })
    maps = {"theta": theta, "D": np.where(m, D, np.nan), "psi": psi, "lit": lit, "mask": m,
            "err_mueller": np.where(lit, e["mueller_D_rule"], np.nan),
            "err_passive": np.where(lit, e["passive_refl_rule"], np.nan),
            "err_hybrid": np.where(lit, e["hybrid"], np.nan)}
    return res, maps


def perspective(name: str) -> str:
    parts = name.split("_")[2:]
    return "_".join(parts) if parts else "az+0_el30"


def figure(cap: Path, maps: dict, out_png: Path):
    fig, ax = plt.subplots(2, 5, figsize=(16, 6.6))
    for i, L in enumerate(["Lnone"] + LIGHTS):
        S = load(cap, L)
        ax[0, i].imshow(aolp_to_rgb(aolp(S), dolp(S)) * maps["mask"][..., None])
        t = "unpolarized" if L == "Lnone" else f"light {int(L[1:])} deg (meas. {np.degrees(maps['theta'][i - 1]):.0f})"
        ax[0, i].set_title(f"AoLP x DoLP, {t}", fontsize=8)
    ax[1, 0].imshow(maps["D"], vmin=0, vmax=1, cmap="viridis"); ax[1, 0].set_title("diattenuation |D|", fontsize=8)
    ax[1, 1].imshow(aolp_to_rgb(np.mod(maps["psi"], np.pi)) * maps["mask"][..., None]); ax[1, 1].set_title("D axis", fontsize=8)
    ax[1, 2].imshow(maps["lit"], cmap="gray"); ax[1, 2].set_title("lit by monitor", fontsize=8)
    ax[1, 3].imshow(maps["err_passive"], vmin=0, vmax=90, cmap="magma")
    ax[1, 3].set_title(f"azimuth err, passive refl rule ({np.nanmedian(maps['err_passive']):.0f} med)", fontsize=8)
    ax[1, 4].imshow(maps["err_hybrid"], vmin=0, vmax=90, cmap="magma")
    ax[1, 4].set_title(f"azimuth err, hybrid ({np.nanmedian(maps['err_hybrid']):.0f} med)", fontsize=8)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout(); fig.savefig(out_png, dpi=70); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/mitsuba")
    ap.add_argument("--out", default="outputs/light_angles")
    ap.add_argument("--tau", type=float, default=0.3, help="|D| above this = reflection-dominated")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    rows = {}
    for cap in sorted(Path(args.root).glob("*_monitor/*")):
        if not (cap / "L135" / "stokes.npz").exists():
            continue
        res, maps = analyze(cap, args.tau)
        key = f"{cap.parent.name.replace('_monitor', '')}/{cap.name}"
        rows[key] = res
        if perspective(cap.name) == "az+0_el30" or cap.parent.name.startswith("cup"):
            figure(cap, maps, out / f"{key.replace('/', '__')}.png")
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))

    cols = ["frac_lit", "frac_reflection", "rule_accuracy", "median_D",
            "passive_refl_rule", "mueller_D_rule", "hybrid", "passive_either_oracle"]
    short = ["lit", "refl", "rule_acc", "|D|", "pass_refl", "mueller", "HYBRID", "oracle"]

    def table(title, groups):
        print(f"\n== {title}   (azimuth errors: median deg, mod 180, monitor-lit object pixels)")
        print(f"{'':22}" + "".join(f"{c:>11}" for c in short))
        for gname, rs in groups.items():
            print(f"{gname:22}" + "".join(f"{np.mean([r[c] for r in rs]):>11.2f}" for c in cols))

    for mat in ("glass", "black"):
        by_shape, by_persp = defaultdict(list), defaultdict(list)
        for k, r in rows.items():
            shape, cap = k.split("/")
            if cap.startswith(mat):
                by_shape[shape].append(r)
                by_persp[perspective(cap)].append(r)
        table(f"{mat}: by shape (mean over 9 perspectives)", dict(sorted(by_shape.items())))
        table(f"{mat}: by camera perspective (mean over shapes)", dict(sorted(by_persp.items())))
    print(f"\nfigures + metrics.json in {out}")


if __name__ == "__main__":
    main()
