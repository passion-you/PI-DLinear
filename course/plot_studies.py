"""Render the multiweek and budget comparisons from their saved JSON records."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from plot_results import COLORS, FONT, GRID, INK, MUTED, plt, tr


def setup(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=MUTED, labelsize=11)
    ax.set_axisbelow(True)


def plot_weeks(study, dest):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    fig.subplots_adjust(left=.09, right=.98, bottom=.15, top=.74)
    fig.text(.045, .89, tr("相同预测窗口，三个不同时间段", "Three weeks, same forecast window"),
             weight="bold", fontsize=18, color=INK)
    fig.text(.96, .90, tr("MIT1    /    240 → 20 分钟", "MIT1    /    240 → 20 minutes"),
             ha="right", color=MUTED)
    records = study["weeks"]
    groups = np.arange(len(records))
    setup(ax)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_ylabel("MAE (W)", color=MUTED)
    def stamp(x):
        return datetime.strptime(x, "%d/%m/%Y %H:%M").strftime("%m-%d")
    ax.set_xticks(groups, [f"{stamp(w['start'])} – {stamp(w['end'])}" for w in records])
    labels = [tr("持续性预测", "Persistence"), "DLinear", "PI-DLinear (60 s)"]
    for i, (tag, label, color) in enumerate(zip(
            ("Persistence", "DLinear", "PI-60s"), labels,
            (COLORS["Persistence"], COLORS["DLinear"], COLORS["PI-DLinear"]), strict=True)):
        y = [w["models"][tag]["mae_w"] for w in records]
        bars = ax.bar(groups + (i-1)*.245, y, width=.21, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:,.1f}" for v in y], padding=4, fontsize=10, color=INK)
    ax.set_ylim(0, ax.get_ylim()[1]*1.09)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-.015, 1.0),
              columnspacing=2.3, fontsize=11)
    fig.savefig(dest / "weekly-mae.png", dpi=160)
    plt.close(fig)


def plot_budget(summary, dest):
    stats = summary["injected_after_warmup"]
    models = [stats["methods"][k] for k in ("nominal", "shared", "guarded_single", "protected", "freeze")]
    names = [tr("单一读数", "Single state"), tr("多假设", "State set"),
             tr("单一读数 + 误差余量", "Single + reserve"),
             tr("多假设 + 误差余量", "Set + reserve"), tr("全部冻结", "Freeze all")]
    colors = ["#576F8A", "#576F8A", "#576F8A", "#00786C", "#9DAFBD"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.75))
    fig.subplots_adjust(left=.225, right=.975, bottom=.125, top=.74, wspace=.18)
    fig.text(.048, .89, tr("模拟增配功率与超配次数", "Simulated power grants and excess allocations"),
             weight="bold", fontsize=18, color=INK)
    n = stats["trials"]
    fig.text(.96, .90, tr(f"预热后    /    {n} 次注入回放", f"{n} post-warmup trials"),
             ha="right", color=MUTED)
    y = np.arange(len(models))
    for i, ax in enumerate(axes):
        setup(ax)
        ax.grid(axis="x", color=GRID, linewidth=.75)
        ax.set_yticks(y, names if i == 0 else [""] * len(y))
        ax.invert_yaxis()
        values = ([m["mean_grant_w"]/1000 for m in models] if not i else
                  [m["over_budget"] for m in models])
        bars = ax.barh(y, values, height=.54, color=colors)
        ax.bar_label(bars, fmt="%.2f" if not i else "%.0f", color=INK, padding=6, fontsize=11)
        ax.set_xlim(0, max(values)*1.19)
        ax.set_title([tr("平均新增功率（kW）", "Mean additional power (kW)"),
                      tr("超过事后上限的次数", "Grants above retrospective limit")][i],
                     loc="left", color=INK, fontsize=12, pad=12)
    fig.savefig(dest / "budget-comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("evidence"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with plt.rc_context({"font.family": FONT or "DejaVu Sans", "font.size": 11,
                         "axes.unicode_minus": False, "text.color": INK}):
        plot_weeks(json.loads((args.source / "weeks.json").read_text(encoding="utf8")), args.output)
        plot_budget(json.loads((args.source / "forecast-budget.json").read_text(encoding="utf8")), args.output)
