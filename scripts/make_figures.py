# GenAI: written by GenAI under our direction.
"""Build the paper figures (PNG + PDF) from the evaluation results.

Reads ``<results>/results.jsonl`` (VGGT), ``results_da2.jsonl`` / ``results_moge2.jsonl``
(cross-model), ``multiview.jsonl`` (E7), ``fusion_multiview_v2.jsonl`` (F7) and the saved
point-cloud samples in ``<results>/multiview/``; the input gallery also re-encodes two captures
from ``--data``. Writes ``fig01``-``fig14`` into ``--out`` plus a ``README.md`` index that lists
which figures were built and which were skipped because their results do not exist yet.

Error bars are 95% bootstrap CIs of the mean over captures (unpaired, unlike the tables in
``paper_tables.py``). Lab rows of shapes outside the original nine are left out everywhere so the
figures match the main grid.

Usage:
    python scripts/make_figures.py --results outputs/paper --data data/paper --out figures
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

ORIG9 = ["sphere", "cube", "cup", "cylinder", "bottle", "bowl", "vase", "flask", "wineglass"]
COLOR = {"rgb": "#8a8a86", "glare_only": "#eb6834", "int_aolp_hsv": "#2a78d6", "hsv_tint": "#008300",
         "int_aolp_cos_sin": "#eda100", "aolp_only": "#e87ba4", "int_aolp_hsv_dolp": "#1baf7a"}
LABEL = {"rgb": "photo", "glare_only": "glare_only", "int_aolp_hsv": "AoLP hue", "hsv_tint": "tint",
         "int_aolp_cos_sin": "AoLP cos/sin", "aolp_only": "AoLP only", "int_aolp_hsv_dolp": "AoLP hue×DoLP",
         "hsv_shuffle": "AoLP shuffled", "hsv_oracle_dgate": "perfect AoLP", "gt_mask_tint": "tint on GT mask",
         "gt_mask_bg_black": "GT background removed", "gt_normals_rgb": "GT normal map", "hsv_rot90": "hue rotated 90°"}
MAIN = ["rgb", "glare_only", "int_aolp_hsv", "hsv_tint", "int_aolp_cos_sin", "aolp_only"]
CORE = ["rgb", "glare_only", "int_aolp_hsv", "hsv_tint"]
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e4e3de"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False,
                     "savefig.bbox": "tight", "figure.dpi": 100})


def load(p):
    """Rows of a JSONL file, or [] if it does not exist yet."""
    p = Path(p)
    rows = [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    return [r for r in rows if not row_blocked(r)]


def tag(rows):
    """Add a ``liquid`` field (water / wine / none) from the capture folder's material prefix."""
    for r in rows:
        if "capture" in r:
            n = r["capture"].split("/")[-1].split("_")[0]
            r["liquid"] = n if n in ("water", "wine") else "none"
    return rows


def ci(v, n=4000, seed=0):
    """(mean, 2.5%, 97.5%) bootstrap CI of the mean of ``v``, ignoring non-finite values; NaNs if < 2 values."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    m = np.random.default_rng(seed).choice(v, size=(n, len(v))).mean(1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])


def save(fig, out, name, made):
    """Save ``fig`` as PNG and PDF, close it, and record its name for the README index."""
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    made.append(name)


def bars(ax, groups, encs, metric, rows_of, ylabel, colors=None, labels=None):
    """Grouped bar chart with CI error bars: one group per ``(label, rows)`` in ``groups``, one bar per encoding."""
    w = 0.8 / len(encs)
    for i, e in enumerate(encs):
        stats = [ci([r[metric] for r in rows_of(g) if r["encoding"] == e]) for _, g in groups]
        m = np.array([s[0] for s in stats]); lo = np.array([s[1] for s in stats]); hi = np.array([s[2] for s in stats])
        x = np.arange(len(groups)) + (i - (len(encs) - 1) / 2) * w
        ax.bar(x, m, w * 0.88, color=(colors or COLOR).get(e, MUTED), label=(labels or LABEL).get(e, e))
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g for g, _ in groups])
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/paper")
    ap.add_argument("--data", default="data/paper")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    R = tag(load(res / "results.jsonl"))
    RM = {"VGGT": R, "Depth Anything V2": tag(load(res / "results_da2.jsonl")), "MoGe-2": tag(load(res / "results_moge2.jsonl"))}
    MV = load(res / "multiview.jsonl")
    FV = load(res / "fusion_multiview_v2.jsonl")
    # VGGT rows by experiment, lab captures restricted to the original 9 shapes
    E = defaultdict(list)
    for r in R:
        lab = r["capture"].startswith("main/")
        if not lab or r["shape"] in ORIG9:
            E[r["exp"]].append(r)
    made, skipped = [], []

    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from paper_eval import encode
        # fixed example captures: a backlit lab bottle and a kitchen wine glass
        caps = [Path(args.data) / "main/bottle_monitor/glass_v000_az+0_el35"]
        caps += sorted((Path(args.data) / "kitchen/wineglass_kitchen").glob("glass_warm_bar_s0_az+0_el20"))[:1]
        caps = [c for c in caps if (c / "stokes.npz").exists()]
        if caps:
            encs = ["rgb", "glare_only", "int_aolp_hsv", "hsv_tint", "int_aolp_cos_sin", "aolp_only"]
            fig, axs = plt.subplots(len(caps), len(encs), figsize=(1.6 * len(encs), 1.7 * len(caps)), squeeze=False)
            for i, c in enumerate(caps):
                S = np.load(c / "stokes.npz")["S"].astype(float)
                g = dict(np.load(c / "gt.npz")); g["mask"] = g["mask"].astype(bool)
                for j, e in enumerate(encs):
                    axs[i, j].imshow(np.clip(encode(e, S, g, np.random.default_rng(0)), 0, 1))
                    axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
                    if i == 0:
                        axs[i, j].set_title(LABEL[e], fontsize=8)
                axs[i, 0].set_ylabel(["lab (backlit)", "kitchen (bar)"][i] if len(caps) == 2 else "", fontsize=8)
            fig.tight_layout(pad=0.3)
            save(fig, out, "fig01_inputs_gallery", made)
        else:
            skipped.append("fig01_inputs_gallery (no captures)")
    except Exception as ex:
        skipped.append(f"fig01_inputs_gallery ({ex})")

    if E["E1"]:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
        groups = [("backlit monitor", "monitor"), ("front softbox", "dark")]
        # E1 has no hsv_tint runs; the tint rows on the same captures come from E3
        e1 = E["E1"] + [r for r in E["E3"] if r["encoding"] == "hsv_tint"]
        g = [(lab, [r for r in e1 if r["background"] == bg]) for lab, bg in groups]
        bars(axs[0], g, MAIN, "depth_pearson_r", lambda x: x, "depth Pearson r  (higher = better)")
        bars(axs[1], g, MAIN, "normal_mean_deg", lambda x: x, "normal error, deg  (lower = better)")
        axs[0].set_ylim(0, 1); axs[0].legend(ncol=3, fontsize=7, loc="upper right", bbox_to_anchor=(2.2, 1.25))
        fig.suptitle("E1  Glass, 9 objects, 25 views backlit and 19 softbox (VGGT)", y=1.12, fontsize=9, fontweight="bold")
        save(fig, out, "fig02_E1_main", made)
        fig, ax = plt.subplots(figsize=(3.6, 2.4))
        els = sorted({r["el"] for r in E["E1"]})
        for e in MAIN:
            ax.plot(els, [np.mean([r["depth_pearson_r"] for r in e1 if r["encoding"] == e and r["el"] == v]) for v in els],
                    "-o", lw=2, ms=4, color=COLOR[e], label=LABEL[e])
        ax.set_xlabel("camera elevation (deg)"); ax.set_ylabel("depth Pearson r"); ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.legend(fontsize=6, ncol=2); ax.set_title("E1 by camera elevation")
        save(fig, out, "fig03_E1_by_elevation", made)
        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        bars(ax, [(s, [r for r in e1 if r["shape"] == s]) for s in ORIG9], CORE, "depth_pearson_r", lambda x: x, "depth Pearson r")
        ax.legend(ncol=4, fontsize=7); ax.set_title("E1 by object (both lightings)")
        save(fig, out, "fig04_E1_by_object", made)
    else:
        skipped.append("fig02-04 E1")

    ctrl = [r for r in E["E3"] + E["E8"] + E["E1"] if r["background"] == "monitor"]
    if E["E3"] and E["E8"]:
        order = ["rgb", "int_aolp_hsv", "hsv_shuffle", "hsv_rot90", "hsv_tint", "hsv_oracle_dgate", "gt_mask_tint",
                 "glare_only", "gt_mask_bg_black", "gt_normals_rgb"]
        order = [e for e in order if any(r["encoding"] == e for r in ctrl)]
        # blue = AoLP-colored variants, green = tint, orange = background removal
        col = {e: "#2a78d6" for e in ("int_aolp_hsv", "hsv_shuffle", "hsv_rot90", "hsv_oracle_dgate")}
        col.update({"rgb": COLOR["rgb"], "hsv_tint": COLOR["hsv_tint"], "gt_mask_tint": "#7fbf7f",
                    "glare_only": COLOR["glare_only"], "gt_mask_bg_black": "#f2a27f", "gt_normals_rgb": "#3d3d3a"})
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
        for ax, (m, lab) in zip(axs, [("depth_pearson_r", "depth Pearson r ↑"), ("normal_mean_deg", "normal error, deg ↓")]):
            st = [ci([r[m] for r in ctrl if r["encoding"] == e]) for e in order]
            y = np.arange(len(order))[::-1]
            ax.barh(y, [s[0] for s in st], 0.7, color=[col.get(e, MUTED) for e in order])
            ax.errorbar([s[0] for s in st], y, xerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]],
                        fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
            ax.set_yticks(y); ax.set_yticklabels([LABEL.get(e, e) for e in order] if ax is axs[0] else [])
            ax.set_xlabel(lab); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        fig.suptitle("Why it works: AoLP colors (blue) ≈ shuffled ≈ perfect; removing transparency (orange) wins",
                     fontsize=8.5, fontweight="bold", y=1.02)
        save(fig, out, "fig05_controls_E3_E8", made)
    else:
        skipped.append("fig05 controls")

    if E["E2"] or E["E5"] or E["E6"]:
        groups = []
        for mat in ("black", "twin"):
            groups.append((f"opaque {'black' if mat == 'black' else 'white'}", [r for r in E["E2"] if r["material"] == mat]))
        for ior in (1.33, 1.7):
            groups.append((f"IOR {ior}", [r for r in E["E5"] if abs(r["ior"] - ior) < 1e-6]))
        groups.append(("textured\nbackdrop", E["E6"]))
        groups = [g for g in groups if g[1]]
        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        bars(ax, groups, CORE, "depth_pearson_r", lambda x: x, "depth Pearson r")
        ax.set_ylim(0, 1.05); ax.legend(ncol=4, fontsize=7, loc="lower right"); ax.set_title("Robustness (VGGT)")
        save(fig, out, "fig06_robustness", made)

    for exp, ref_exps, name, title in (("E4", ("E1", "E3"), "fig07_noise_lab", "Sensor noise, lab glass"),
                                       ("K4", ("K1",), "fig07b_noise_kitchen", "Sensor noise, kitchens")):
        if not E[exp]:
            skipped.append(name); continue
        caps = {r["capture"] for r in E[exp]}
        sig = sorted({r["noise"] for r in E[exp]})
        # sigma = 0 point taken from the noise-free runs on the same captures
        ref = {(r["capture"], r["encoding"]): r for x in ref_exps for r in E[x]}
        fig, ax = plt.subplots(figsize=(3.6, 2.5))
        for e in ["rgb", "glare_only", "int_aolp_hsv", "hsv_tint"]:
            ys = [np.mean([ref[(c, e)]["depth_pearson_r"] for c in caps if (c, e) in ref])]
            ys += [np.mean([r["depth_pearson_r"] for r in E[exp] if r["encoding"] == e and r["noise"] == s]) for s in sig]
            ax.plot([0] + [100 * s for s in sig], ys, "-o", lw=2, ms=4, color=COLOR[e], label=LABEL[e])
        ax.set_xlabel("sensor noise σ (% of full scale)"); ax.set_ylabel("depth Pearson r")
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.legend(fontsize=7); ax.set_title(title)
        save(fig, out, name, made)

    if E["K1"]:
        k = [r for r in E["K1"] if r["liquid"] == "none"]
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1, 3]})
        bars(axs[0], [("all kitchens", k)], MAIN, "depth_pearson_r", lambda x: x, "depth Pearson r")
        envs = sorted({r["env"] for r in k})
        bars(axs[1], [(e.replace("_", "\n"), [r for r in k if r["env"] == e]) for e in envs], CORE, "depth_pearson_r",
             lambda x: x, "")
        axs[1].tick_params(axis="x", labelsize=6); axs[0].set_ylim(0, 1); axs[1].set_ylim(0, 1)
        axs[0].legend(ncol=6, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.22)); fig.suptitle("Kitchen scenes: 8 interiors × 8 glassware × clutter (VGGT)",
                                                        fontsize=9, fontweight="bold", y=1.04)
        save(fig, out, "fig08_kitchens", made)
    else:
        skipped.append("fig08 kitchens")

    W = [r for r in E["W1"]]
    if W and E["K1"]:
        k1 = {(r["capture"], r["encoding"]): r for r in E["K1"]}
        fig, ax = plt.subplots(figsize=(4.8, 2.4))
        groups = []
        for cond in ("empty", "water", "wine"):
            if cond == "empty":
                # the empty vessel in the same scene and view as each filled capture
                caps = {r["capture"].replace("/water_", "/glass_").replace("/wine_", "/glass_") for r in W}
                groups.append(("empty", [k1[(c, e)] for c in caps for e in CORE if (c, e) in k1]))
            else:
                groups.append((cond, [r for r in W if r["liquid"] == cond]))
        bars(ax, [g for g in groups if g[1]], CORE, "depth_pearson_r", lambda x: x, "depth Pearson r")
        ax.set_ylim(0, 1); ax.legend(ncol=4, fontsize=7); ax.set_title("Filled vs empty glassware (same scenes, same views)")
        save(fig, out, "fig09_liquids", made)
    else:
        skipped.append("fig09 liquids")

    have = {m: rows for m, rows in RM.items() if rows}
    if len(have) > 1:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
        for ax, (title, sel) in zip(axs, [
            ("lab glass (monitor)", lambda rows: [r for r in rows if r["capture"].startswith("main/") and r["shape"] in ORIG9
                                                  and r["material"] == "glass" and r["background"] == "monitor"
                                                  and r["exp"] in ("E1", "E3", "M1")]),
            ("kitchens", lambda rows: [r for r in rows if r["capture"].startswith("kitchen/") and r["liquid"] == "none"
                                       and r["exp"] in ("K1", "M2")])]):
            g = [(m, sel(rows)) for m, rows in have.items()]
            g = [x for x in g if x[1]]
            if g:
                bars(ax, g, CORE, "depth_pearson_r", lambda x: x, "depth Pearson r")
            ax.set_title(title); ax.set_ylim(0, 1)
        axs[0].legend(ncol=4, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.32))
        save(fig, out, "fig10_cross_model", made)
        # black-twin test: glare_only on glass vs the photo of an opaque black copy of the same object and view,
        # i.e. how close removing transparency gets to the opaque case, per model
        fig, ax = plt.subplots(figsize=(4.4, 2.4))
        labs = ["glass, photo", "glass, glare_only", "black twin, photo"]
        cols = [COLOR["rgb"], COLOR["glare_only"], "#3d3d3a"]
        for mi, (m, rows) in enumerate(have.items()):
            gl = {r["capture"]: r for r in rows if r["material"] == "glass" and r["background"] == "monitor"
                  and r["capture"].startswith("main/") and r["shape"] in ORIG9 and r["exp"] in ("E1", "M1")}
            b = {r["capture"].replace("/black_", "/glass_"): r for r in rows if r["material"] == "black" and r["encoding"] == "rgb"}
            ks = [c for c in b if c in gl]
            if not ks:
                continue
            ph = {r["capture"]: r for r in gl.values()}
            vals = [[r["depth_pearson_r"] for r in rows if r["capture"] in ks and r["encoding"] == "rgb" and r["material"] == "glass" and r["exp"] in ("E1", "M1")],
                    [r["depth_pearson_r"] for r in rows if r["capture"] in ks and r["encoding"] == "glare_only" and r["exp"] in ("E1", "M1")],
                    [b[c]["depth_pearson_r"] for c in ks]]
            for j, v in enumerate(vals):
                m_, lo, hi = ci(v)
                ax.bar(mi + (j - 1) * 0.27, m_, 0.24, color=cols[j], label=labs[j] if mi == 0 else None)
                ax.errorbar(mi + (j - 1) * 0.27, m_, yerr=[[m_ - lo], [hi - m_]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
        ax.set_xticks(range(len(have))); ax.set_xticklabels(list(have)); ax.set_ylim(0, 1.05)
        ax.set_ylabel("depth Pearson r"); ax.legend(fontsize=7, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.2))
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        save(fig, out, "fig11_black_twin_test", made)
    else:
        skipped.append("fig10-11 cross-model")

    if MV:
        enc = ["rgb", "glare_only", "int_aolp_hsv", "hsv_tint"]
        # lab sets of the original 9 shapes plus the kitchen vessels that have full 5-view sets
        rows = [r for r in MV if r.get("shape") in ORIG9 + ["jar", "carafe", "mug"]]
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
        groups = [(b, [r for r in rows if r["background"] == b]) for b in ("monitor", "kitchen") if any(r["background"] == b for r in rows)]
        bars(axs[0], groups, enc, "pt_acc_2pct", lambda x: x, "% of 3D points within 2% ↑")
        bars(axs[1], groups, enc, "rot_err_deg", lambda x: x, "camera rotation error, deg ↓")
        axs[0].legend(ncol=4, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.25))
        save(fig, out, "fig12_multiview", made)
        pc = sorted((res / "multiview").glob("bottle_monitor__glass_el35__*.npz"))
        if pc:
            sel = [p for e in enc for p in pc if p.stem.endswith("__" + e)]
            fig = plt.figure(figsize=(1.9 * (len(sel) + 1), 2.2))
            d0 = np.load(sel[0])
            for i, p in enumerate([None] + sel):
                ax = fig.add_subplot(1, len(sel) + 1, i + 1, projection="3d")
                d = d0 if p is None else np.load(p)
                P = d["gt"] if p is None else d["pred"]
                # per-point error colored on a 0-10% of bbox diagonal scale; every 8th point drawn
                c = "#3d3d3a" if p is None else plt.cm.magma(np.clip(d["err"] / 10, 0, 1))
                # world y is up, so it goes on the plot's z axis; all panels share the GT bounds
                ax.scatter(P[::8, 0], P[::8, 2], P[::8, 1], s=0.2, c=c if p is None else c[::8])
                ax.set_title("GT" if p is None else LABEL[p.stem.split("__")[-1]], fontsize=8)
                G = d0["gt"]; c0, h = G.mean(0), 0.6 * np.ptp(G, axis=0).max()
                ax.set_xlim(c0[0] - h, c0[0] + h); ax.set_ylim(c0[2] - h, c0[2] + h); ax.set_zlim(c0[1] - h, c0[1] + h)
                ax.set_box_aspect((1, 1, 1))
                ax.set_axis_off(); ax.view_init(elev=15, azim=-80)
            save(fig, out, "fig13_pointclouds", made)

    F = [r for r in E["F1b"] if not (r["capture"].startswith("main/") and r["shape"] not in ORIG9)]
    if F:
        names = ["single:rgb", "single:glare_only", "single:hsv_tint", "mean:glare_only+hsv_tint",
                 "joint:glare_only+hsv_tint@conf", "joint:glare_only+rgb@conf"]
        lab = {"single:rgb": "photo", "single:glare_only": "glare_only", "single:hsv_tint": "tint",
               "mean:glare_only+hsv_tint": "average(glare, tint)", "joint:glare_only+hsv_tint@conf": "joint pass (glare+tint)",
               "joint:glare_only+rgb@conf": "joint pass (glare+photo)"}
        col = {"single:rgb": COLOR["rgb"], "single:glare_only": COLOR["glare_only"], "single:hsv_tint": COLOR["hsv_tint"],
               "mean:glare_only+hsv_tint": "#b08ad9", "joint:glare_only+hsv_tint@conf": "#6a3fb0", "joint:glare_only+rgb@conf": "#d9a441"}
        bgs = [b for b in ("monitor", "dark", "textured", "kitchen") if any(r["background"] == b for r in F)]
        fig, ax = plt.subplots(figsize=(7.2, 2.5))
        bars(ax, [(b, [r for r in F if r["background"] == b]) for b in bgs], names, "depth_pearson_r", lambda x: x,
             "depth Pearson r", colors=col, labels=lab)
        ax.set_ylim(0, 1); ax.legend(ncol=3, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.3))
        save(fig, out, "fig14_fusion", made)
    else:
        skipped.append("fig14 fusion (F1b not run yet)")

    idx = ["# Figures", "", "Generated by `python scripts/make_figures.py` from `outputs/paper/*.jsonl`. "
           "Re-run after new results arrive. Each figure is saved as PNG and PDF.", "",
           "| Figure | Shows |", "|---|---|"]
    desc = {"fig01_inputs_gallery": "What VGGT sees for each input (lab + kitchen)",
            "fig02_E1_main": "Main result: depth r and normal error per input, two lightings (E1)",
            "fig03_E1_by_elevation": "E1 vs camera elevation",
            "fig04_E1_by_object": "E1 per object",
            "fig05_controls_E3_E8": "Controls: AoLP vs shuffled vs perfect AoLP vs tint vs GT bounds",
            "fig06_robustness": "Opaque objects, IOR 1.33/1.7, textured backdrop",
            "fig07_noise_lab": "Depth r vs sensor noise, lab", "fig07b_noise_kitchen": "Depth r vs sensor noise, kitchens",
            "fig08_kitchens": "Kitchen scenes, overall and per interior",
            "fig09_liquids": "Water/wine vs the same empty glass",
            "fig10_cross_model": "VGGT vs Depth Anything V2 vs MoGe-2",
            "fig11_black_twin_test": "glare_only glass vs the black twin's photo",
            "fig12_multiview": "Multi-view: 3D accuracy and camera rotation error",
            "fig13_pointclouds": "Multi-view point clouds of a glass bottle (monitor, el 35), colored by 3D error: dark = accurate, bright = >10% of size",
            "fig14_fusion": "Single-view late and joint fusion"}
    idx += [f"| [{m}]({m}.png) | {desc.get(m, '')} |" for m in made]
    if skipped:
        idx += ["", "Not built yet (data missing): " + "; ".join(skipped)]
    (out / "README.md").write_text("\n".join(idx) + "\n")
    print("made:", made)
    print("skipped:", skipped)


if __name__ == "__main__":
    main()
