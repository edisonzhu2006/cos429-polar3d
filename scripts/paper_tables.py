# GenAI: written by GenAI under our direction.
"""Turn the evaluation JSONL files into the paper's markdown tables and summary plots.

Reads ``<out>/results.jsonl`` (paper_eval.py and the F1b rows of paper_fusion.py),
``<out>/multiview.jsonl`` (paper_multiview.py, E7) and ``<out>/fusion_multiview_v2.jsonl``
(paper_fusion.py, F7). Writes ``<out>/tables.md`` (also printed) and the quick-look plots
``fig_E4_noise.png``, ``fig_E1_by_el.png`` and ``fig_E1_by_shape.png``. The polished paper figures
come from ``scripts/make_figures.py``.

Every table compares each input to ``rgb`` on the same captures (or view sets): mean metric, mean
paired difference with a 95% bootstrap CI (bold when the CI excludes 0 in the better direction),
and a two-sided sign-flip permutation p-value.

Usage:
    python scripts/paper_tables.py --out outputs/paper
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polar3d.mitsuba_render import row_blocked

# (key, label, sign): sign is +1 when higher is better, -1 when lower is better
METRICS = [("depth_pearson_r", "depth r", +1), ("depth_rmse_pct_range", "depth RMSE %", -1),
           ("normal_mean_deg", "normal err °", -1)]
MV_METRICS = [("pt_err_mean", "3D err % diag", -1), ("pt_acc_2pct", "% pts < 2%", +1), ("rot_err_deg", "cam rot err °", -1)]
COLOR = {"rgb": "#8a8a86", "int_aolp_hsv": "#2a78d6", "glare_only": "#eb6834", "int_aolp_hsv_dolp": "#1baf7a",
         "int_aolp_cos_sin": "#eda100", "aolp_only": "#e87ba4",
         "hsv_tint": "#008300", "hsv_shuffle": "#5c5c58", "hsv_oracle": "#1c5cab"}
# row order for all tables
ORDER = ["rgb", "glare_only", "int_aolp_hsv", "int_aolp_hsv_dolp", "int_aolp_cos_sin", "aolp_only",
         "hsv_rot45", "hsv_rot90", "hsv_shuffle", "hsv_tint", "hsv_oracle", "hsv_gate0.003", "hsv_gate0.03",
         "hsv_oracle_dgate", "gt_mask_tint", "gt_mask_bg_black", "gt_normals_rgb"]


def boot_ci(d, n=10000, seed=0):
    """95% percentile-bootstrap CI of the mean of paired differences ``d``."""
    rng = np.random.default_rng(seed)
    m = rng.choice(d, size=(n, len(d))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def perm_p(d, n=10000, seed=0):
    """Two-sided sign-flip permutation p-value for mean(d) = 0 (the +1s make it never exactly 0)."""
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice([-1, 1], size=(n, len(d)))
    return float(((np.abs((flips * d).mean(1)) >= obs - 1e-12).sum() + 1) / (n + 1))


def load(path):
    """Rows of a JSONL file ([] if it does not exist yet), without views that the softbox panel hides."""
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()] if Path(path).exists() else []
    return [r for r in rows if not row_blocked(r)]


def paired_table(rows, base_lookup, encs, metrics, title, key="capture", noise=None):
    """Markdown table of each encoding vs its baseline, paired on ``(row[key], noise)``.

    ``base_lookup`` maps the same pairing key to the baseline row (rgb, or single:rgb for fusion).
    Only keys present for both are used, so n can differ between rows. ``noise`` is unused.
    """
    by = defaultdict(dict)
    for r in rows:
        by[r["encoding"]][(r[key], r.get("noise", 0))] = r
    lines = [f"\n### {title}\n", "| input | n | " + " | ".join(f"{lab} | Δ vs rgb [95% CI] | p" for _, lab, _ in metrics) + " |",
             "|---|---|" + "---|---|---|" * len(metrics)]
    # fusion tables pass their own names (not in ORDER) and keep that order; otherwise ORDER sets it
    for e in [e for e in (encs if encs and encs[0] not in ORDER else ORDER) if e in by and e in encs]:
        ks = [k for k in by[e] if k in base_lookup]
        cells = []
        for m, _, sign in metrics:
            a = np.array([by[e][k][m] for k in ks]); b = np.array([base_lookup[k][m] for k in ks])
            ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]
            d = a - b
            if e in ("rgb", "single:rgb") or len(d) < 2:
                cells.append(f"{a.mean():.3f} | – | –")
            else:
                lo, hi = boot_ci(d)
                better = "**" if sign * lo > 0 and sign * hi > 0 else ""
                cells.append(f"{a.mean():.3f} | {better}{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{better} | {perm_p(d):.3g}")
        lines.append(f"| {e.replace('|', ' → ')} | {len(ks)} | " + " | ".join(cells) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/paper")
    args = ap.parse_args()
    out = Path(args.out)
    R = load(out / "results.jsonl")
    # rgb baseline per (capture, noise); noisy inputs pair with noisy rgb at the same sigma
    base = {(r["capture"], r["noise"]): r for r in R if r["encoding"] == "rgb"}
    # noise-free rows from the main experiments, reused as reference rows in E3/E8 and as the sigma=0 point of E4
    ref = {(r["capture"], r["encoding"]): r for r in R if r["exp"] in ("E1", "E2", "E3", "E6") and r["noise"] == 0}
    md = ["# Paper results (auto-generated by scripts/paper_tables.py)",
          "Bold Δ: 95% CI excludes 0 in the better direction. p: paired sign-flip permutation test.",
          "Softbox-lit views in which the light panel hides the object are excluded (see softbox_view_blocked)."]

    ORIG9 = {"sphere", "cube", "cup", "cylinder", "bottle", "bowl", "vase", "flask", "wineglass"}
    # rows grouped by experiment; lab captures of shapes added after the original 9 go to E_added
    E, E_added = defaultdict(list), defaultdict(list)
    for r in R:
        name = r["capture"].split("/")[-1]
        r["liquid"] = name.split("_")[0] if name.split("_")[0] in ("water", "wine") else "none"
        if r["capture"].startswith("main/") and r["shape"] not in ORIG9:
            E_added[r["exp"]].append(r)
        else:
            E[r["exp"]].append(r)

    if E["E1"]:
        md.append("\n## E1: glass, main grid")
        for bg in ("monitor", "dark"):
            md += paired_table([r for r in E["E1"] if r["background"] == bg], base, ORDER, METRICS,
                               f"E1, {bg} lighting, 9 original shapes")
    if E["E2"]:
        md.append("\n## E2: opaque objects")
        for mat in ("black", "twin"):
            md += paired_table([r for r in E["E2"] if r["material"] == mat], base, ORDER, METRICS, f"E2, {mat}")
    if E["E3"] or E["E8"]:
        for ex, title in (("E3", "E3: controls"), ("E8", "E8: visibility upper bounds (use GT)")):
            if not E[ex]:
                continue
            md.append(f"\n## {title} (rgb, glare_only, int_aolp_hsv rows from E1, same captures)")
            for bg in ("monitor", "dark", "textured"):
                rows = [r for r in E[ex] if r["background"] == bg]
                if not rows:
                    continue
                caps = {r["capture"] for r in rows}
                # these baseline inputs are only run in E1/E6, so borrow their rows for the same captures
                rows += [ref[(c, e)] for c in caps for e in ("rgb", "glare_only", "int_aolp_hsv") if (c, e) in ref and ref[(c, e)]["exp"] != ex]
                if ex == "E8":
                    rows += [r for r in E["E3"] + E["E6"] if r["capture"] in caps and r["encoding"] in ("hsv_tint", "hsv_oracle", "hsv_oracle_dgate")]
                md += paired_table(rows, base, ORDER, METRICS, f"{ex}, {bg} lighting")
    if E["E5"]:
        md.append("\n## E5: index of refraction")
        for ior in sorted({r["ior"] for r in E["E5"]}):
            md += paired_table([r for r in E["E5"] if r["ior"] == ior], base, ORDER, METRICS, f"E5, IOR {ior}")
    if E["E6"]:
        md.append("\n## E6: textured background")
        md += paired_table(E["E6"], base, ORDER, METRICS, "E6, textured backdrop")
    if E["E4"]:
        md.append("\n## E4: sensor noise (depth r, mean over captures)")
        sig = sorted({r["noise"] for r in E["E4"]})
        caps = {r["capture"] for r in E["E4"]}
        encs = [e for e in ORDER if any(r["encoding"] == e for r in E["E4"])]
        md.append("| input | σ=0 | " + " | ".join(f"σ={s}" for s in sig) + " |")
        md.append("|---|---|" + "---|" * len(sig))
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        for e in encs:
            # first point is the noise-free result on the same captures
            ys = [np.mean([ref[(c, e)]["depth_pearson_r"] for c in caps if (c, e) in ref])]
            ys += [np.mean([r["depth_pearson_r"] for r in E["E4"] if r["encoding"] == e and r["noise"] == s]) for s in sig]
            md.append(f"| {e} | " + " | ".join(f"{y:.3f}" for y in ys) + " |")
            ax.plot([0] + [100 * s for s in sig], ys, "-o", lw=2, ms=5, color=COLOR.get(e, "#555"), label=e)
        ax.set_xlabel("sensor noise σ (% of full scale)"); ax.set_ylabel("depth Pearson r (glass)")
        ax.grid(alpha=0.25); ax.legend(fontsize=7, frameon=False); fig.tight_layout()
        fig.savefig(out / "fig_E4_noise.png", dpi=150); plt.close(fig)

    if E["E9"]:
        md.append("\n## E9: denoising the polarized part (Gaussian blur of S1, S2) under sensor noise")
        md.append("depth r / normal error °, mean over the E4 captures. 'raw' = no denoising (from E4).")
        sig = sorted({r["noise"] for r in E["E9"]})
        md.append("| input | " + " | ".join(f"σ={s} raw | +blur1.5 | +blur3" for s in sig) + " |")
        md.append("|---|" + "---|---|---|" * len(sig))
        for e in ("glare_only", "int_aolp_hsv", "hsv_tint"):
            cells = []
            for s_ in sig:
                for src, name in ((E["E4"], e), (E["E9"], f"{e}+blur1.5"), (E["E9"], f"{e}+blur3")):
                    rs = [r for r in src if r["encoding"] == name and r["noise"] == s_]
                    cells.append(f"{np.mean([r['depth_pearson_r'] for r in rs]):.3f} / {np.mean([r['normal_mean_deg'] for r in rs]):.1f}")
            rgb = [np.mean([r["depth_pearson_r"] for r in E["E4"] if r["encoding"] == "rgb" and r["noise"] == s_]) for s_ in sig]
            md.append(f"| {e} | " + " | ".join(cells) + " |")
        md.append("| rgb (reference) | " + " | ".join(f"{y:.3f} | | " for y in rgb) + " |")

    if E["E1"]:
        for facet, lab in (("el", "camera elevation (deg)"), ("shape", "shape")):
            md.append(f"\n### E1 depth r by {facet} (glass, both lightings)")
            vals = sorted({r[facet] for r in E["E1"]})
            encs = [e for e in ORDER if e in COLOR and any(r["encoding"] == e for r in E["E1"])]
            md.append(f"| input | " + " | ".join(str(v) for v in vals) + " |")
            md.append("|---|" + "---|" * len(vals))
            fig, ax = plt.subplots(figsize=(5.5 if facet == "shape" else 4.2, 3.0))
            w = 0.8 / len(encs)
            for i, e in enumerate(encs):
                ys = [np.mean([r["depth_pearson_r"] for r in E["E1"] if r["encoding"] == e and r[facet] == v]) for v in vals]
                md.append(f"| {e} | " + " | ".join(f"{y:.2f}" for y in ys) + " |")
                if facet == "el":
                    ax.plot(vals, ys, "-o", lw=2, ms=5, color=COLOR[e], label=e)
                else:
                    ax.bar(np.arange(len(vals)) + (i - len(encs) / 2 + 0.5) * w, ys, w * 0.9, color=COLOR[e], label=e)
            if facet == "shape":
                ax.set_xticks(range(len(vals))); ax.set_xticklabels(vals, rotation=30, fontsize=8)
            ax.set_xlabel(lab); ax.set_ylabel("depth Pearson r (glass)"); ax.grid(alpha=0.25, axis="y")
            ax.legend(fontsize=6, frameon=False, ncol=2); fig.tight_layout()
            fig.savefig(out / f"fig_E1_by_{facet}.png", dpi=150); plt.close(fig)

    MV = load(out / "multiview.jsonl")
    if MV:
        md.append("\n## E7: multi-view 3D (5 views, 120° arc)")
        # multiview rows have no noise field; it is set to 0 so paired_table's (key, noise) pairing works
        mv_base = {(r["set"], 0): r for r in MV if r["encoding"] == "rgb"}
        for r in MV:
            r["noise"] = 0
        for bg in ("monitor", "dark", "textured", "kitchen"):
            n_v = {"textured": "3 views, 60° arc", "kitchen": "5 views, 80° arc"}.get(bg, "5 views, 120° arc")
            md += paired_table([r for r in MV if r["background"] == bg], mv_base, ORDER, MV_METRICS,
                               f"E7, {bg} lighting ({n_v})", key="set")

    NEW = {"torus", "knot", "ellipsoid", "fluted", "gem", "prism", "lens", "mug", "bunny"}
    if E_added["E1"]:
        md.append("\n## E1 on the 9 added objects (torus, knot, ellipsoid, fluted, gem, prism, lens, mug, bunny)")
        for bg in ("monitor", "dark"):
            md += paired_table([r for r in E_added["E1"] + E_added["E3"] if r["background"] == bg],
                               base, ORDER, METRICS, f"E1 added objects, {bg} lighting")
        md.append("\n## E1 on the original 9 objects")
        for bg in ("monitor", "dark"):
            md += paired_table([r for r in E["E1"] + E["E3"] if r["background"] == bg and r["shape"] not in NEW],
                               base, ORDER, METRICS, f"E1 original objects, {bg} lighting")
    if E["E11"]:
        md.append("\n## E11: glass types (monitor lighting, 18 objects × 9 views)")
        for mat in ("tinted", "frosted"):
            md += paired_table([r for r in E["E11"] if r["material"] == mat], base, ORDER, METRICS, f"E11, {mat} glass")

    if E["K1"]:
        md.append("\n## K1: kitchen scenes (8 glassware objects × 8 HDRI interiors × 2 clutter layouts × 10 views)")
        md += paired_table(E["K1"], base, ORDER, METRICS, "K1, all kitchen captures")
        envs = sorted({r["env"] for r in E["K1"]})
        for facet, vals in (("env", envs), ("shape", sorted({r["shape"] for r in E["K1"]}))):
            md.append(f"\n### K1 depth r by {facet}")
            encs = [e for e in ORDER if any(r["encoding"] == e for r in E["K1"])]
            md.append("| input | " + " | ".join(vals) + " |")
            md.append("|---|" + "---|" * len(vals))
            for e in encs:
                md.append(f"| {e} | " + " | ".join(
                    f"{np.mean([r['depth_pearson_r'] for r in E['K1'] if r['encoding'] == e and r[facet] == v]):.2f}" for v in vals) + " |")
    if E["W1"]:
        md.append("\n## W1: filled vessels in kitchens (same layouts and views as the empty seed-0 captures)")
        # each filled capture maps to the empty-glass K1 capture by swapping the material tag in its name
        k1 = {(r["capture"], r["encoding"]): r for r in E["K1"]}
        for liq in ("water", "wine"):
            rows = [r for r in E["W1"] if r["liquid"] == liq]
            if not rows:
                continue
            md += paired_table(rows, base, ORDER, METRICS, f"W1, {liq}")
            md.append(f"\n{liq} vs the same empty glass (depth r, paired by scene and view):")
            md.append("| input | empty | filled | n |")
            md.append("|---|---|---|---|")
            for e in [e for e in ORDER if any(r["encoding"] == e for r in rows)]:
                pairs = [(k1[(r["capture"].replace(f"/{liq}_", "/glass_"), e)]["depth_pearson_r"], r["depth_pearson_r"])
                         for r in rows if r["encoding"] == e and (r["capture"].replace(f"/{liq}_", "/glass_"), e) in k1]
                if pairs:
                    a = np.array(pairs)
                    md.append(f"| {e} | {a[:, 0].mean():.3f} | {a[:, 1].mean():.3f} | {len(a)} |")
    if E["K4"]:
        md.append("\n## K4: sensor noise in kitchens (depth r)")
        sig = sorted({r["noise"] for r in E["K4"]})
        caps = {r["capture"] for r in E["K4"]}
        k1 = {(r["capture"], r["encoding"]): r for r in E["K1"]}
        md.append("| input | σ=0 | " + " | ".join(f"σ={x}" for x in sig) + " |")
        md.append("|---|---|" + "---|" * len(sig))
        for e in [e for e in ORDER if any(r["encoding"] == e for r in E["K4"])]:
            ys = [np.mean([k1[(c, e)]["depth_pearson_r"] for c in caps if (c, e) in k1])]
            ys += [np.mean([r["depth_pearson_r"] for r in E["K4"] if r["encoding"] == e and r["noise"] == x]) for x in sig]
            md.append(f"| {e} | " + " | ".join(f"{y:.3f}" for y in ys) + " |")

    if E["F1b"]:
        md.append("\n## F1: single-view fusion (all rows re-scored through the same depth -> normals path)")
        # fusion rows are compared to single:rgb, which went through the same depth -> normals path
        fb = {(r["capture"], 0.0): r for r in E["F1b"] if r["encoding"] == "single:rgb"}
        names = list(dict.fromkeys(r["encoding"] for r in E["F1b"]))
        for bg in ("monitor", "dark", "textured", "kitchen"):
            rows = [r for r in E["F1b"] if r["background"] == bg]
            if rows:
                md += paired_table(rows, fb, names, METRICS, f"F1, {bg} lighting (Δ vs single:rgb)")
    FV = load(out / "fusion_multiview_v2.jsonl")
    if FV:
        md.append("\n## F7: multi-view fusion (Δ vs single:rgb)")
        for r in FV:
            r["noise"] = 0
        fb = {(r["set"], 0): r for r in FV if r["encoding"] == "single:rgb"}
        names = list(dict.fromkeys(r["encoding"] for r in FV))
        for bg in ("monitor", "textured", "kitchen"):
            rows = [r for r in FV if r["background"] == bg]
            if rows:
                md += paired_table(rows, fb, names, MV_METRICS, f"F7, {bg}", key="set")

    (out / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
