# -*- coding: UTF-8 -*-
"""Generate report figures from experimental results."""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
C_BLUE = "#2F6BFF"
C_TEAL = "#0E9F9A"
C_ORANGE = "#F08C2E"
C_PURPLE = "#7C5CE5"
C_GREY = "#667085"


def box(ax, x, y, w, h, text, fc="#F4F7FF", ec="#3B5BDB", fs=10.5, weight="normal"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.035,rounding_size=0.10",
                       linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color="#1D2939", zorder=3, fontweight=weight, linespacing=1.35)


def arrow(ax, xy1, xy2, color="#344054", style="-|>", lw=1.6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle=style, mutation_scale=12,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1,
                                 shrinkA=2, shrinkB=2))


def architecture():
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
    ax.text(6.5, 5.98, "CollectiveKV layer adapted to ReChorus SASRec",
            ha="center", fontsize=15, fontweight="bold", color="#101828")
    ax.text(6.5, 5.73, "d_model = 64, h = 1, d_u = 1 (1.56% of head dim), d_g = 63, pool m = 1024",
            ha="center", fontsize=10.5, color=C_GREY)

    box(ax, 4.65, 0.32, 3.7, 0.72,
        "Sequence embeddings $S$  (B × n × 64)\nitem embedding + reversed position embedding",
        fc="#F2F4F7", ec=C_GREY)
    box(ax, 0.45, 1.62, 3.25, 0.74,
        "User-specific KV  (cached, low dimension)\n$K_u=S W_k+b_k,\\ V_u=S W_v+b_v\\in\\mathbb{R}^{n×1}$",
        fc="#EAF7F6", ec=C_TEAL)
    box(ax, 4.10, 1.62, 4.15, 0.74,
        "Top-1 router for K and for V\n$M=S W_r+b_r\\in\\mathbb{R}^{n×1024}$,  $I_i=\\arg\\max_j M_{ij}$",
        fc="#FFF6E8", ec=C_ORANGE)
    box(ax, 8.68, 1.62, 3.95, 0.74,
        "Learnable global KV pools  (shared)\n$P_k,P_v\\in\\mathbb{R}^{1024×63}$, one row per index",
        fc="#F1EDFF", ec=C_PURPLE)
    box(ax, 8.68, 2.88, 3.95, 0.70,
        "Gather collective KV\nTraining: $\\sigma(M_{i,I_i})\\cdot P[I_i]$;  inference: $P[I_i]$",
        fc="#FBF3FF", ec=C_PURPLE)
    box(ax, 1.65, 4.12, 9.7, 0.74,
        "Per-position final KV:  concat[ user-specific 1-dim | collective 63-dim ] → 64-dim\n"
        "Q = S W_q; causal self-attention → residual + LayerNorm + FFN (unchanged)",
        fc="#EEF4FF", ec=C_BLUE, fs=11.0, weight="bold")
    box(ax, 8.68, 0.30, 3.95, 0.90,
        "Router regularization (training only)\nPeak: $-\\log\\sigma(M_{i,I_i})$  (λ=0.01)\n"
        "Load-balance KL vs uniform  (λ=1.0)",
        fc="#FFF1F0", ec="#D92D20", fs=9.9)

    # arrows
    arrow(ax, (5.25, 1.06), (2.10, 1.60), color=C_TEAL)
    arrow(ax, (6.05, 1.06), (6.10, 1.60), color=C_ORANGE)
    arrow(ax, (6.10, 0.76), (10.0, 0.98), color="#D92D20", ls="--", lw=1.2, rad=-0.1)
    arrow(ax, (8.25, 1.99), (8.66, 1.99), color=C_ORANGE)
    ax.text(8.46, 2.10, "I", ha="center", va="bottom", fontsize=10, color=C_ORANGE, fontweight="bold")
    arrow(ax, (10.65, 2.36), (10.65, 2.86), color=C_PURPLE)
    arrow(ax, (8.67, 3.23), (5.20, 4.10), color=C_PURPLE)
    arrow(ax, (3.65, 2.36), (4.55, 4.10), color=C_TEAL)
    ax.text(3.25, 3.45, "low-rank\nuser KV", ha="center", fontsize=9.2, color=C_TEAL)
    ax.text(6.05, 3.25, "high-dim collective KV\n(98% of KV cache is not stored per user)",
            ha="center", fontsize=9.1, color=C_PURPLE)
    plt.tight_layout()
    fig.savefig(FIG / "fig1_architecture.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cache_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5))
    labels = ["Original\nSASRec KV", "CollectiveKV\n(bit-packed)", "CollectiveKV\n(uint16 indices)"]
    user, idx, free = [0, 64, 64], [0, 20, 32], [4096 - (64 + 20), 0, 0]
    x = np.arange(3)
    b1 = axes[0].bar(x, user, color=C_TEAL, label="user-specific floats")
    b2 = axes[0].bar(x, idx, bottom=user, color=C_ORANGE, label="router indices")
    b3 = axes[0].bar(x, free, bottom=np.array(user) + np.array(idx), color="#D0D5DD", label="not stored per user")
    axes[0].set_xticks(x, labels, fontsize=9)
    axes[0].set_ylabel("bits per position per layer")
    axes[0].set_title("(a) KV cache bits (K and V together)", fontsize=11)
    axes[0].legend(fontsize=7.8, frameon=False, loc="upper right")
    for rect, val in zip(b2, idx):
        if val:
            axes[0].text(rect.get_x() + rect.get_width() / 2, 64 + val / 2, f"{val}", ha="center", va="center", fontsize=8)
    axes[0].text(0, 2048, "4096", ha="center", va="center", color="#344054", fontweight="bold")
    rates = [100, 84 / 4096 * 100, 96 / 4096 * 100]
    bars = axes[1].bar(x, rates, color=[C_GREY, C_BLUE, C_PURPLE], width=0.55)
    axes[1].set_xticks(x, labels, fontsize=9)
    axes[1].set_ylabel("cache size relative to baseline (%)")
    axes[1].set_title("(b) Relative KV cache size (lower is better)", fontsize=11)
    axes[1].set_ylim(0, 112)
    for r, v in zip(bars, rates):
        axes[1].text(r.get_x() + r.get_width() / 2, v + 2.5, f"{v:.2f}%", ha="center", fontsize=9.5, fontweight="bold")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG / "fig2_cache_accounting.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _records():
    p = ROOT / "results" / "results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def results_figure(df):
    models = ["SASRec", "GRU4Rec", "NARM", "CollectiveKV"]
    models = [m for m in models if m in set(df.model)]
    datasets = [d for d in ["Grocery_and_Gourmet_Food", "MovieLens_1M_seq"] if d in set(df.dataset)]
    # Normalise each dataset/model pair to one row; prefer tag main.
    colors = {"SASRec": C_BLUE, "GRU4Rec": C_TEAL, "NARM": C_ORANGE, "CollectiveKV": C_PURPLE}
    labels = {"SASRec": "SASRec", "GRU4Rec": "GRU4Rec", "NARM": "NARM", "CollectiveKV": "CollectiveKV (ours)"}
    fig, axes = plt.subplots(2, len(datasets), figsize=(6.2 * len(datasets), 6.7), squeeze=False)
    for j, ds in enumerate(datasets):
        sub = df[df.dataset == ds].set_index("model")
        models_ds = [m for m in models if m in sub.index]
        for i, metric in enumerate(["HR@10", "NDCG@10"]):
            ax = axes[i, j]
            vals = [sub.loc[m, metric] for m in models_ds]
            bars = ax.bar(range(len(models_ds)), vals, color=[colors[m] for m in models_ds], width=0.62)
            ax.set_xticks(range(len(models_ds)), [labels[m] for m in models_ds], rotation=12, ha="right", fontsize=9)
            ax.set_title(f"{ds.replace('_', ' ')}  |  {metric}", fontsize=11.5)
            ax.set_ylabel(metric)
            lo = np.nanmin(vals); hi = np.nanmax(vals)
            pad = max((hi - lo) * 0.5, 0.01)
            ax.set_ylim(max(0, lo - pad), hi + pad * 1.25)
            ax.spines[["top", "right"]].set_visible(False)
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + (hi - lo) * 0.04, f"{v:.4f}", ha="center", fontsize=8.7)
            if i == 0:
                ax.set_ylim(0, 1.12 * max(vals))
                for b, v in zip(bars, vals):
                    ax.texts[list(bars).index(b)].set_y(v / 2)
                    ax.texts[list(bars).index(b)].set_color("white")
                    ax.texts[list(bars).index(b)].set_fontweight("bold")
            else:
                # zoomed axis makes relative differences visible
                ax.set_ylim(max(0, lo - pad), hi + pad)
    plt.tight_layout()
    fig.savefig(FIG / "fig3_test_comparison.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training_curve(records):
    datasets = [d for d in ["Grocery_and_Gourmet_Food", "MovieLens_1M_seq"] if any(r["dataset"] == d for r in records)]
    if not datasets:
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.4 * len(datasets), 4.0), squeeze=False)
    colors = {"SASRec": C_BLUE, "GRU4Rec": C_TEAL, "NARM": C_ORANGE, "CollectiveKV": C_PURPLE}
    for j, ds in enumerate(datasets):
        ax = axes[0, j]
        for r in records:
            if r["dataset"] != ds or r.get("tag") != "main" or r.get("best_dev") is None:
                continue
            hist = r.get("epoch_history", [])
            if not hist:
                continue
            xs = [e["epoch"] for e in hist]
            ys = [e["dev"].get("NDCG@5", np.nan) for e in hist]
            ax.plot(xs, ys, marker="o", ms=3.2, lw=1.7, label=r["model"], color=colors.get(r["model"], C_GREY))
            ax.axvline(r["best_epoch"], color=colors.get(r["model"], C_GREY), ls=":", lw=1.1, alpha=0.55)
        ax.set_title(ds.replace("_", " "), fontsize=12)
        ax.set_xlabel("epoch")
        ax.set_ylabel("dev NDCG@5")
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(FIG / "fig4_training_curves.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    architecture()
    cache_figure()
    csv = ROOT / "results" / "leaderboard.csv"
    records = _records()
    if csv.exists():
        try:
            df = pd.read_csv(csv)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        if not df.empty and set(["HR@10", "NDCG@10"]).issubset(df.columns):
            results_figure(df)
    training_curve(records)
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
