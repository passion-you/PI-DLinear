"""Publication figures for analyze_results.py. Only NumPy and Matplotlib required."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
import numpy as np


INK, MUTED, GRID = "#152C40", "#466077", "#D8E3EB"
COLORS = {"DLinear": "#B34D12", "PI-DLinear": "#03796F", "Persistence": "#506789"}
STYLES = {"DLinear": ("-", "o"), "PI-DLinear": ("-", "s"), "Persistence": ("--", "^")}
FONTS = ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei")
FONT = next((font for font in FONTS if font in font_manager.get_font_names()), None)


def tr(zh, en):
    return zh if FONT else en


def label(name):
    return tr("持续性预测", "Persistence") if name == "Persistence" else name


def frame(title, detail, dims):
    fig = plt.figure(figsize=(12, 5.8), facecolor="white")
    fig.text(.067, .91, title, size=20, weight="bold", color=INK)
    fig.text(.95, .915, detail, size=11, color=MUTED, ha="right")
    ax = fig.add_axes(dims)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.9)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#9DB1C1")
    ax.tick_params(length=0, pad=8, labelsize=11, colors=MUTED)
    return fig, ax


def leads(metrics, out):
    n = metrics["windows"]
    fig, ax = frame(tr("不同预测提前量的平均绝对误差", "Mean absolute error by forecast lead"),
                    tr(f"MIT1   /   每个提前量 {n} 个测试窗口", f"MIT1   /   {n} windows per lead"),
                    [.095, .16, .855, .59])
    x = np.array(metrics["lead_minutes"])
    methods = metrics["models"]
    values = np.array([s["mae_by_lead_w"] for s in methods.values()])
    for (name, _), y in zip(methods.items(), values, strict=True):
        style, mark = STYLES[name]
        ax.plot(x, y, color=COLORS[name], lw=2.25, ls=style, marker=mark, ms=5.8,
                markeredgecolor="white", markeredgewidth=.65, label=label(name))
    ax.set_xlim(.65, x[-1] + .35)
    ax.set_xticks(x)
    ax.set_xlabel(tr("预测提前量（分钟）", "Forecast lead (minutes)"), labelpad=11, color=INK)
    ax.set_ylabel("MAE (W)", labelpad=9, color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.03), ncol=3,
              borderaxespad=0, frameon=False, fontsize=12, handlelength=2.7, columnspacing=2.1)
    # Mark a switch only if the recomputed ranking has exactly one change point.
    winners = values.argmin(axis=0)
    breaks = np.flatnonzero(np.diff(winners)) + 1
    if len(breaks) == 1 and np.all(np.diff(np.sort(values, axis=0), axis=0)[0] > 0):
        b = breaks[0]
        boundary = (x[b - 1] + x[b]) / 2
        ax.axvspan(.65, boundary, color="#F0F5F9", zorder=-2)
        ax.axvline(boundary, color="#879EB2", lw=1.05, ls=":")
        for lo, hi in ((0, b - 1), (b, len(x) - 1)):
            name = list(methods)[winners[lo]]
            if hi - lo < 3:
                continue
            note = tr(f"{label(name)} 误差最低", f"{label(name)} lowest")
            ax.text((x[lo]+x[hi])/2, .915 if lo == 0 else .14, note, ha="center",
                    va="center", transform=ax.get_xaxis_transform(), fontsize=11,
                    color=COLORS[name], weight="bold", bbox=dict(fc="white", ec="none", alpha=.88, pad=3))
    fig.savefig(out / "lead-mae.png", dpi=175)
    plt.close(fig)


def distribution(metrics, errors, out):
    n = metrics["forecast_pairs"]
    fig, ax = frame(tr("绝对误差的累计分布", "Cumulative absolute error distribution"),
                    tr(f"MIT1   /   每种方法 {n:,} 个预测值", f"MIT1   /   {n:,} forecasts per method"),
                    [.083, .16, .455, .59])
    for name, e in errors.items():
        x = np.sort(e.ravel())
        ax.step(x, np.arange(1, len(x)+1) / len(x), where="post", label=label(name),
                color=COLORS[name], ls=STYLES[name][0], lw=2.1)
    ax.set_xlim(0, int(np.ceil(max(e.max() for e in errors.values()) / 1000)) * 1000)
    ax.set_ylim(0, 1.025)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1000))
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
    ax.axvline(1000, lw=1.1, ls=":", color=MUTED)
    ax.set_xlabel(tr("绝对误差上限（W）", "Absolute error threshold (W)"), labelpad=11, color=INK)
    ax.text(0, 1.085, tr("误差不超过横轴数值的预测占比", "Share at or below the threshold"),
            transform=ax.transAxes, fontsize=11, color=MUTED)
    xs = [.608, .798, .884, .967]
    for i, header in enumerate((tr("方法", "Method"), "P50", "P95", "≤ 1 kW")):
        fig.text(xs[i], .705, header, ha="left" if not i else "right",
                 size=11, color=MUTED, weight="bold")
    for row, (name, m) in enumerate(metrics["models"].items()):
        y = .59 - .122 * row
        fig.add_artist(plt.Line2D([.607, .966], [y+.078]*2, transform=fig.transFigure,
                                 lw=.85, color=GRID))
        for i, txt in enumerate((label(name), f"{m['p50_w']:,.0f}",
                                 f"{m['p95_w']:,.0f}", f"{m['share_at_most_1kw']:.1%}")):
            fig.text(xs[i], y, txt, ha="left" if not i else "right", color=INK if i else COLORS[name],
                     size=11.5, weight="normal" if i else "bold")
    fig.text(xs[0], .202, tr("P50、P95 分别为绝对误差的第 50、95 百分位数。",
                             "P50 and P95 are percentiles of absolute error."), size=10, color=MUTED)
    fig.text(xs[0], .143, tr("百分位数单位为 W，末列为误差不超过 1 kW 的比例。",
                             "Percentiles in W. Last column: share within 1 kW."), size=10, color=MUTED)
    fig.savefig(out / "error-distribution.png", dpi=175)
    plt.close(fig)


def draw(metrics, errors, out):
    with plt.rc_context({"font.family": FONT or "DejaVu Sans", "font.size": 12,
                         "text.color": INK, "axes.unicode_minus": False}):
        leads(metrics, out)
        distribution(metrics, errors, out)
