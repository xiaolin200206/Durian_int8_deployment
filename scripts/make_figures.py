"""
make_figures.py - draw the manuscript figures from results/paper/*.csv.

  python scripts/paper_tables.py && python scripts/make_figures.py

Writes figures/fig1..fig5 as PNG (300 dpi) and PDF.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

P = "results/paper"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "axes.labelcolor": "#191919", "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})
COL = {"yolo11n": "#257de0", "yolo11s": "#f47230", "yolo11m": "#00b894"}
LAB = {"yolo11n": "YOLO11n", "yolo11s": "YOLO11s", "yolo11m": "YOLO11m"}
MK = {"fp32": "o", "fp16": "s", "dyn": "D", "spt": "^", "spc": "v", "spch": "P"}
FL = {"fp32": "FP32", "fp16": "FP16", "dyn": "Dynamic INT8", "spt": "Static INT8, per-tensor (SPT)",
      "spc": "Static INT8, per-channel (SPC)", "spch": "SPC, head in FP32 (SPCH)"}
SITE = {"test": "Peninsula test", "sabah": "Sabah", "bentong": "Bentong"}
MODELS = ["yolo11n", "yolo11s", "yolo11m"]
GREY = "#9a9a9a"


def done(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1 design
fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")


def box(x, y, w, h, title, lines, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#e9f2fc" if accent else "white",
                                ec="#257de0" if accent else "#888888", lw=1.2 if accent else 0.9))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.6, fontweight="bold")
    ax.text(x + w / 2, y + h - 6.6, "\n".join(lines), ha="center", va="top", fontsize=6.3,
            color="#333333", linespacing=1.35)


def arrow(x0, y0, x1, y1, style="-|>"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=style, color="#777777", lw=0.9,
                                                        shrinkA=0, shrinkB=0))


Y, H = 25, 20
box(0.5, Y, 17.5, H, "Peninsula data", ["1,033 images", "6 lesion classes", "191 capture groups", "720 / 152 / 161"])
box(20.5, Y, 17.5, H, "Training", ["YOLO11 n, s, m", "3 seeds each", "150 epochs,", "fixed recipe;", "final-epoch weights"])
box(40.5, Y, 18.5, H, "ONNX formats", ["FP32, FP16", "dynamic INT8", "static INT8:", "SPT, SPC, SPCH", "(200 training images", "for calibration)"])
box(61.5, Y, 17.5, H, "Accuracy", ["mAP50 loss vs FP32", "of the same seed;", "image recall at 0.25;", "cluster bootstrap"], accent=True)
box(81.5, Y, 18, H, "Raspberry Pi 5", ["ORT 1.32, 4 threads;", "latency, 3 trials;", "battery-side energy,", "60 s blocks"], accent=True)
box(0.5, 1, 17.5, 19, "External sites", ["Sabah:", "281 images, 13 trees", "Bentong:", "169 images, 8 trees"])
box(28, 1, 43, 15, "Mechanism tests", ["content shrunk to 0.5x;  in-box contrast in",
                                         "quantisation steps;  simulated per-channel",
                                         "activations;  operator exclusion"])
box(81.5, 1, 18, 15, "Decision", ["admissible format", "per model", "and tolerance"], accent=True)
for x0, x1 in [(18.4, 20.1), (38.4, 40.1), (59.4, 61.1), (79.4, 81.1)]:
    arrow(x0, Y + H / 2, x1, Y + H / 2)
ax.plot([18.4, 22.5, 22.5, 66], [10.5, 10.5, 22.3, 22.3], color="#777777", lw=0.9)
arrow(66, 22.3, 66, 24.6)
ax.text(23.3, 21.2, "external test", fontsize=6, color="#555555")
arrow(49.75, 24.6, 49.75, 16.3)
arrow(74.5, 24.6, 81.1, 14)
arrow(90.5, 24.6, 90.5, 16.3)
done(fig, "fig1_design")

# ---------------------------------------------------------------- Fig 2 speed vs accuracy, energy
hw = pd.read_csv(os.path.join(P, "T_pi5.csv"))
dm = pd.read_csv(os.path.join(P, "T_damage_ci.csv"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axs[0]
ax.axhspan(-0.004, 0.02, color="#f2f2f2", zorder=0)
ax.axhline(0, color="#888888", lw=0.8)
ax.axhline(0.02, color="#888888", lw=0.8, ls="--")
ax.text(1580, 0.0205, "mAP50 tolerance 0.02", fontsize=6.8, color="#555555", ha="right", va="bottom")
for m in MODELS:
    h = hw[hw.model == m].set_index("format")
    ax.plot(h.loc["fp32", "latency_ms"], 0, MK["fp32"], color=COL[m], ms=6, mec="white", mew=0.6)
    for f in ["fp16", "dyn", "spt", "spc", "spch"]:
        d = dm[(dm.model == m) & (dm.format == f) & (dm.set == "test")].iloc[0]
        x = h.loc[f, "latency_ms"] * {"spt": 0.95, "spc": 1.05}.get(f, 1.0)  # spt and spc overlap
        ax.errorbar(x, d.point_damage, yerr=[[d.point_damage - d.ci_low], [d.ci_high - d.point_damage]],
                    fmt=MK[f], color=COL[m], ms=5.5, mec="white", mew=0.6, elinewidth=0.8, capsize=0)
ax.set_xscale("log")
ax.set_xticks([60, 100, 200, 400, 1000]); ax.set_xticklabels(["60", "100", "200", "400", "1000"])
ax.set_xlim(50, 1600); ax.set_ylim(-0.02, 0.058)
ax.set_xlabel("Median latency per image on Raspberry Pi 5 (ms, log scale)")
ax.set_ylabel("mAP50 loss vs FP32, Peninsula test")
ax.set_title("a  Speed against accuracy loss")
ax = axs[1]
fmts = ["fp32", "fp16", "dyn", "spt", "spc", "spch"]
w = 0.26
for i, m in enumerate(MODELS):
    h = hw[hw.model == m].set_index("format").loc[fmts]
    rel = h.e_abs / h.loc["fp32", "e_abs"]
    ax.bar(np.arange(len(fmts)) + (i - 1) * w, rel, w * 0.92, color=COL[m], label=LAB[m])
ax.axhline(1, color="#888888", lw=0.8, ls="--")
ax.set_xticks(np.arange(len(fmts))); ax.set_xticklabels(["FP32", "FP16", "Dyn", "SPT", "SPC", "SPCH"])
ax.set_ylabel("Energy per inference / FP32")
ax.set_ylim(0, 1.2)
ax.set_title("b  Energy per inference")
ax.legend(loc="upper right", fontsize=6.8, ncol=1)
hs = [plt.Line2D([], [], marker=MK[f], ls="", color="#555555", ms=5, label=FL[f]) for f in fmts]
fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
done(fig, "fig2_speed_energy")

# ---------------------------------------------------------------- Fig 3 forest plot
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.4), sharey=True)
fl = ["fp16", "dyn", "spt", "spc", "spch"]
for j, st in enumerate(["test", "sabah", "bentong"]):
    ax = axs[j]
    ax.axvline(0, color="#888888", lw=0.8)
    ax.axvline(0.02, color="#bbbbbb", lw=0.8, ls="--")
    for i, f in enumerate(fl):
        for k, m in enumerate(MODELS):
            d = dm[(dm.model == m) & (dm.format == f) & (dm.set == st)].iloc[0]
            y = i + (1 - k) * 0.22
            solid = d.excludes_0
            ax.plot([d.ci_low, d.ci_high], [y, y], color=COL[m], lw=1.1)
            ax.plot(d.point_damage, y, "o", ms=4.2, mfc=COL[m] if solid else "white", mec=COL[m], mew=1.0)
    n = int(dm[dm.set == st].n_clusters.iloc[0])
    ax.set_title(f"{SITE[st]} ({n} clusters)")
    ax.set_xlim(-0.03, 0.06)
    ax.set_xlabel("mAP50 loss vs FP32")
axs[0].set_yticks(range(len(fl))); axs[0].set_yticklabels(["FP16", "Dynamic", "SPT", "SPC", "SPCH"])
axs[0].invert_yaxis()
hs = [plt.Line2D([], [], marker="o", color=COL[m], label=LAB[m], ms=4) for m in MODELS]
hs += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", label="95% interval includes 0"),
       plt.Line2D([], [], marker="o", ls="", color="#555555", label="excludes 0")]
fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
done(fig, "fig3_damage_ci")

# ---------------------------------------------------------------- Fig 4 mechanism
ct = pd.read_csv(os.path.join(P, "T_contrast.csv"))
sh = pd.read_csv(os.path.join(P, "T_shrink.csv"))
ox = pd.read_csv(os.path.join(P, "T_op_exclusion.csv"))
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0))
ax = axs[0]
c3 = ct[ct.level == "P3"]
xs = np.arange(3)
for m in MODELS:
    d = c3[c3.model == m].set_index("size_bin").loc[["small", "medium", "large"]]
    ax.plot(xs, d.contrast_pt, "-o", color=COL[m], ms=3.5, lw=1.4, label=LAB[m])
    ax.plot(xs, d.contrast_pc, "--o", color=COL[m], ms=3.5, lw=1.0, mfc="white")
ax.set_yscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["small", "medium", "large"])
ax.set_xlabel("Box-area tercile (within site)")
ax.set_ylabel("In-box contrast, P3 (quantisation steps)")
ax.set_title("a  Contrast by lesion size")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks([2, 5, 10, 20, 50])
ax.text(0.98, 0.04, "solid: per-tensor\ndashed: per-channel", transform=ax.transAxes, fontsize=6.3, color="#555555", ha="right")
ax.legend(fontsize=6.5, loc="upper left")
ax = axs[1]
q = sh[sh.format.isin(["spt", "spc", "spch"])]
for m in MODELS:
    d = q[q.model == m]
    ax.plot(d.rel_damage_full * 100, d.rel_damage_s050 * 100, "o", color=COL[m], ms=4, mec="white", mew=0.5)
lim = [-3, 23]
ax.plot(lim, lim, color="#888888", lw=0.8, ls="--")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Relative loss, original size (%)")
ax.set_ylabel("Relative loss, content at 0.5x (%)")
ax.set_title("b  Lesions shrunk to 0.5x")
ax.text(7.5, 21.5, "16 of 27 INT8 cells\nabove the diagonal", fontsize=6.3, color="#555555", va="top")
ax = axs[2]
var = ["spch", "x_nostem", "x_nohead", "x_noconcat", "x_noattn", "x_nosilu", "x_convonly"]
lab = ["SPCH", "stem FP32", "head FP32", "Concat/Split/\nResize FP32", "attention FP32", "SiLU FP32", "Conv only"]
for k, (m, st) in enumerate([("yolo11n", "test"), ("yolo11s", "test")]):
    d = ox[(ox.model == m) & (ox.set == st)].set_index("format").loc[var]
    ax.barh(np.arange(len(var)) + (k - 0.5) * 0.38, d.recovered_share_of_spt_loss * 100, 0.36,
            color=COL[m], label=f"{LAB[m]}, test")
ax.axvline(0, color="#888888", lw=0.8)
ax.set_yticks(np.arange(len(var))); ax.set_yticklabels(lab, fontsize=6.6); ax.invert_yaxis()
ax.set_xlabel("Share of SPT loss recovered (%)")
ax.set_title("c  Kept in FP32 (vs SPT)")
ax.legend(fontsize=6.3, loc="lower right", bbox_to_anchor=(1.0, 0.18))
fig.tight_layout()
done(fig, "fig4_mechanism")
print("figures written to", OUT)
