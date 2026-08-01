#!/usr/bin/env python3
# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.
"""
ISCAS 图生成。产出两个 PDF，尺寸按 IEEE 双栏调好。

    python3 make_figs.py

fig_axes.pdf   —— 双栏宽（figure*），精度 vs 激活位宽 | 时延对数轴
fig_size.pdf   —— 单栏宽（figure），七类损伤 vs 目标尺寸

如果 4 页塞不下两张图，优先保留 fig_axes（它是 Finding 3 的主图）；
fig_size 的内容已经由 Table II 承载，可以删。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
})

MODELS = ["YOLO11n", "YOLOv8n", "Durian-s", "Durian-P2"]
FMTS   = ["FP32", "w8a32", "w8a16", "INT8"]
COL    = {"FP32": "#4C4C4C", "w8a32": "#1f77b4", "w8a16": "#ff7f0e", "INT8": "#d62728"}

# Psyllid AP50
AP50 = {
    "FP32":  [.245, .267, .259, .291],
    "w8a32": [.243, .268, .253, .275],
    "w8a16": [.240, .266, .247, .286],
    "INT8":  [.096, .112, .081, .096],
}
# latency ms
LAT = {
    "FP32":  [114.9, 118.9, 128.6, 247.9],
    "w8a32": [111.1,  96.0, 127.3, 243.2],
    "w8a16": [2383.9, 2760.7, 3020.0, 5150.5],
    "INT8":  [40.0,  29.8,  30.6,  62.1],
}


def fig_axes(path="fig_axes.pdf"):
    """两个正交的轴：精度跟激活位宽走，可部署性跟 kernel 支持走。"""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.3))
    x = np.arange(len(MODELS))
    w = 0.2

    for k, f in enumerate(FMTS):
        a1.bar(x + (k - 1.5) * w, AP50[f], w, label=f,
               color=COL[f], edgecolor="black", linewidth=0.3)
    a1.axhline(0.15, ls="--", c="red", lw=0.9)
    a1.text(len(MODELS) - 0.55, 0.163, "bound 0.15", color="red",
            fontsize=6.5, ha="right")
    a1.set_xticks(x); a1.set_xticklabels(MODELS)
    a1.set_ylabel("Psyllid AP50")
    a1.set_ylim(0, 0.34)
    a1.set_title("(a) Accuracy tracks activation width", fontsize=8)
    a1.legend(ncol=4, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.30), columnspacing=1.0, handlelength=1.2)
    a1.spines[["top", "right"]].set_visible(False)

    for k, f in enumerate(FMTS):
        a2.bar(x + (k - 1.5) * w, LAT[f], w, label=f,
               color=COL[f], edgecolor="black", linewidth=0.3)
    a2.set_yscale("log")
    a2.set_xticks(x); a2.set_xticklabels(MODELS)
    a2.set_ylabel("Latency (ms, log)")
    a2.set_ylim(10, 20000)
    a2.set_title("(b) Deployability tracks kernel support", fontsize=8)
    a2.annotate("no INT16 kernel\n$\\rightarrow$ scalar fallback",
                xy=(1.1, 2760), xytext=(1.55, 9000), fontsize=6.5,
                ha="center", color="#cc6600",
                arrowprops=dict(arrowstyle="->", color="#cc6600", lw=0.7))
    a2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.subplots_adjust(top=0.80)
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


def fig_size(path="fig_size.pdf"):
    """尺寸不预测损伤：最小的类受损最轻。"""
    cls  = ["leafhopper", "Psyllid", "Algal", "Pink dis.",
            "Leaf rot", "Phomopsis", "Root dis."]
    px2  = np.array([38, 45, 255, 631, 3815, 6080, 54005])
    drop = {
        "YOLO11n":  [29.6, 61.0, 50.1, 12.9, 13.0, 36.3, 12.2],
        "YOLOv8n":  [22.7, 57.9, 45.4, -7.1, 18.5, 31.8, 31.2],
        "Durian-s": [23.0, 68.6, 52.8, 17.9, 16.0, 53.9, 28.4],
        "Durian-P2":[15.5, 66.9, 59.4, 29.6, 37.6, 50.4, 30.0],
    }
    mk = {"YOLO11n": "o", "YOLOv8n": "s", "Durian-s": "^", "Durian-P2": "D"}

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m in MODELS:
        ax.scatter(px2, drop[m], s=18, marker=mk[m], label=m,
                   alpha=0.8, edgecolors="black", linewidths=0.3)
    ax.set_xscale("log")
    ax.set_xlabel("median target area (px$^2$, log)")
    ax.set_ylabel("INT8 AP50 drop (%)")
    ax.axhline(0, c="gray", lw=0.5)

    # 标注两个最小的类
    ax.annotate("Psyllid\n(fails everywhere)", xy=(45, 63), xytext=(150, 74),
                fontsize=6.5, color="#b00000",
                arrowprops=dict(arrowstyle="->", color="#b00000", lw=0.7))
    ax.annotate("leafhopper\n(smallest, least damaged)",
                xy=(38, 22), xytext=(210, 6),
                fontsize=6.5, color="#005500",
                arrowprops=dict(arrowstyle="->", color="#005500", lw=0.7))
    ax.set_ylim(-15, 88)
    ax.legend(frameon=False, fontsize=6, loc="lower right", handletextpad=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


if __name__ == "__main__":
    fig_axes()
    fig_size()
