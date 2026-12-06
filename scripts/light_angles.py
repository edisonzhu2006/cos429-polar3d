# GenAI: co-written with GenAI; we designed the experiment and iterated on the code with it.
"""Active-polarization analysis for the "monitor" (lighting B) Mitsuba captures.

Each monitor capture directory holds one Stokes render per monitor-polarizer setting:
Lnone (unpolarized backlight) and L000/L045/L090/L135 (linearly polarized at that angle).
From the four polarized renders we fit a per-pixel 3x3 Mueller matrix, read off the
diattenuation |D| and its axis psi, and compare three ways of recovering the surface
normal azimuth (mod 180 deg) against GT:

  passive_refl_rule     AoLP of the unpolarized capture, assuming reflection everywhere
  mueller_D_rule        Mueller axis psi, flipped 90 deg where |D| > tau (reflection-dominated)
  hybrid                passive AoLP, flipped 90 deg where |D| > tau
  *_either_oracle       best of {phi, phi+90} per pixel (lower bound for any 90-deg rule)

Input:  <root>/*_monitor/<capture>/{Lnone,L000,...}/stokes.npz (+ L000/gt.npz)
Output: <out>/metrics.json, per-capture diagnostic PNGs, and summary tables on stdout.

Usage:
    python scripts/light_angles.py --root data/mitsuba --out outputs/light_angles --tau 0.3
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


def d180(a, b):
    """Angular difference in degrees between axial angles a, b (radians), wrapped to [0, 90]."""
    return np.degrees(np.abs(np.angle(np.exp(2j * (a - b))))) / 2


def load(cap: Path, L: str):
    """Stokes stack (3, H, W) for light setting L, averaged over color channels."""
    S =np.load(cap / L / "stokes.npz")["S"].astype(np.float64).mean(-1)
    return S


def calibrate_light_angles(cap: Path, mask: np.ndarray) -> np.ndarray:
    """Measure the actual polarizer angle of each light setting from the background.

    Background pixels that see the monitor directly are almost fully polarized, so their
    AoLP is the light's angle. Averaging is done on exp(2i*phi) because AoLP is axial
    (period pi). Falls back to the nominal angle if too few such pixels are visible.
    """
    out = []
    for L in LIGHTS:
        S = load(cap, L)
        # off-object, near-fully polarized, and bright: direct view of the monitor
        bg =(~mask) & (dolp(S) > 0.95) & (S[0] > 0.5 * np.percentile(S[0], 99))
        z = np.exp(2j * aolp(S)[bg]).mean() if bg.sum() > 50 else np.exp(2j * np.radians(int(L[1:])))
        out.append(np.mod(0.5 * np.angle(z), np.pi))
    return np.array(out)


def fit_mueller(cap: Path, theta_in: np.ndarray) -> np.ndarray:
    """Least-squares per-pixel 3x3 (linear-only) Mueller matrix, shape (H, W, 3, 3).

    Input Stokes for a unit-intensity linear polarizer at theta is [1, cos 2t, sin 2t];
    with four lights and three unknowns per row, M = S_out @ pinv(S_in).
    """
    Sin =np.stack([np.ones_like(theta_in), np.cos(2 * theta_in), np.sin(2 * theta_in)])
    Sout = np.stack([load(cap, L) for L in LIGHTS], axis=-1)
    pinv = np.linalg.pinv(Sin)
    return np.einsum("ihwk,kj->hwij", Sout, pinv)


def analyze(cap: Path, tau: float):
    """Score azimuth-recovery rules on one capture; returns (metrics dict, maps for figure)."""
    g = np.load(cap / "L000" / "gt.npz")
    m, n = g["mask"], g["normals"]
    az = np.arctan2(n[..., 1], n[..., 0])
    theta = calibrate_light_angles(cap, m)
    M = fit_mueller(cap, theta)
    m00 = np.maximum(M[..., 0, 0], 1e-9)
    # diattenuation magnitude and axis from the first Mueller row
    D = np.hypot(M[..., 0, 1], M[..., 0, 2]) / m00
    psi = 0.5 * np.arctan2(M[..., 0, 2], M[..., 0, 1])
    S_un = load(cap, "Lnone")
    phi, rho = aolp(S_un), dolp(S_un)

    # only score object pixels that actually receive monitor light
    lit = m & (m00 > 0.02 * np.percentile(m00[m], 99))
    refl = D > tau
    az_mueller = np.where(refl, psi - np.pi / 2, psi)
    # "true" regime label: whichever of psi / psi+90 lies closer to the GT azimuth
    true_refl = d180(psi, az + np.pi / 2) < d180(psi, az)
    e = {
        "passive_refl_rule": d180(phi, az + np.pi / 2),
        "passive_either_oracle": np.minimum(d180(phi, az), d180(phi, az + np.pi / 2)),
        "mueller_D_rule": d180(az_mueller, az),
        "mueller_either_oracle": np.minimum(d180(psi, az), d180(psi, az + np.pi / 2)),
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
    """Camera-view suffix of a capture name, e.g. 'glass_v000_az+30_el15' -> 'az+30_el15'.

    Captures without a suffix were rendered at the default view (az 0, el 30).
    """
    parts = name.split("_")[2:]
    return "_".join(parts) if parts else "az+0_el30"


def figure(cap: Path, maps: dict, out_png: Path):
    """2x5 panel: AoLP for each light setting (top), |D|, D axis, lit mask, error maps (bottom)."""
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
        # skip captures that lack the full multi-light set (L135 is the last setting listed)
        if not (cap / "L135" / "stokes.npz").exists():
            continue
        res, maps = analyze(cap, args.tau)
        key = f"{cap.parent.name.replace('_monitor', '')}/{cap.name}"
        rows[key] = res
        # figures only for the default view, plus every view of the cup
        if perspective(cap.name) == "az+0_el30" or cap.parent.name.startswith("cup"):
            figure(cap, maps, out / f"{key.replace('/', '__')}.png")
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))

    cols = ["frac_lit", "frac_reflection", "rule_accuracy", "median_D",
            "passive_refl_rule", "mueller_D_rule", "hybrid", "passive_either_oracle"]
    short = ["lit", "refl", "rule_acc", "|D|", "pass_refl", "mueller", "HYBRID", "oracle"]

    def table(title, groups):
        """Print one row per group with each column averaged over the group's captures."""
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
