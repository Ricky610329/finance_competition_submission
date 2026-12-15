"""報告用的靜態圖（PNG）。配色用 dataviz 參考調色盤：類別色依固定順序，文字用墨色、不用系列色。"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # 已用 validate_palette.js 檢查（light）
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
    return plt


def _style(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)


def _titles(fig, title: str, subtitle: str, top: float) -> None:
    fig.text(0.04, top, title, fontsize=13, color=INK, weight="bold")
    fig.text(0.04, top - 0.035 * (5.0 / fig.get_figheight()), subtitle, fontsize=8.5, color=INK_2)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    fig.clf()


def curve_chart(path: Path, xs: Sequence[float], curves: Mapping[str, Sequence[tuple[float, float, float]]], title: str,
                subtitle: str, xlabel: str) -> None:
    """折線＋95% 區間色帶（數值為 0–1 的比例），尾端直接標籤會自動推開避免重疊。"""
    plt = _plt()
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200, facecolor=SURFACE)
    _style(ax)
    ymax = min(100, 100 * max(hi for s in curves.values() for _, _, hi in s) * 1.15)
    ends = sorted((100 * s[-1][0], label) for label, s in curves.items())
    label_y, last = {}, -1e9
    for value, label in ends:
        last = label_y[label] = max(value, last + ymax * 0.06)
    for color, (label, s) in zip(SERIES, curves.items()):
        mean = [100 * m for m, _, _ in s]
        ax.fill_between(xs, [100 * lo for _, lo, _ in s], [100 * hi for _, _, hi in s], color=color, alpha=0.14, linewidth=0)
        ax.plot(xs, mean, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=2,
                label=label, zorder=3)
        ax.annotate(f"{label} {mean[-1]:.0f}%", (xs[-1], label_y[label]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    span = xs[-1] - xs[0]
    ax.set_ylim(0, ymax)
    ax.set_xlim(xs[0] - span * 0.03, xs[-1] + span * 0.22)
    ax.set_xticks(list(xs), [f"{x:,}" for x in xs])
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    _titles(fig, title, subtitle, 0.95)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.13)
    _save(fig, path)


def paired_bars(path: Path, panels: Sequence[tuple[str, Sequence[str], Sequence[float], Sequence[float]]], title: str,
                subtitle: str, labels: tuple[str, str] = ("真實", "模擬")) -> None:
    """每題一個小圖：各選項的真實 vs 模擬（%），水平並排長條。panels：(題目標題, 選項, 真實, 模擬)。"""
    plt = _plt()
    from matplotlib.ticker import PercentFormatter

    cols = 1 if len(panels) == 1 else 2
    rows = math.ceil(len(panels) / cols)
    heights = [max(len(p[1]), 2) * 0.36 + 0.55 for p in panels]
    row_h = [max(heights[r * cols:(r + 1) * cols]) for r in range(rows)]
    fig_h = sum(row_h) + 2.05
    fig, axes = plt.subplots(rows, cols, figsize=(7.6 if cols == 2 else 6.2, fig_h), dpi=200, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": row_h}, squeeze=False)
    xmax = max(max(max(r), max(s)) for _, _, r, s in panels)
    for k, ax in enumerate(axes.flat):
        if k >= len(panels):
            ax.set_visible(False)
            continue
        name, options, real, sim = panels[k]
        _style(ax, grid_axis="x")
        ys = range(len(options))
        h = 0.36
        ax.barh([y - h / 2 - 0.02 for y in ys], real, height=h, color=SERIES[0], label=labels[0], edgecolor=SURFACE, linewidth=1)
        ax.barh([y + h / 2 + 0.02 for y in ys], sim, height=h, color=SERIES[1], label=labels[1], edgecolor=SURFACE, linewidth=1)
        ax.set_yticks(list(ys), options, fontsize=8.5, color=INK_2)
        ax.invert_yaxis()
        ax.set_xlim(0, min(100, xmax * 1.12))
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(AXIS)
        ax.set_title(name, fontsize=9.5, color=INK, loc="left")
    # 標題、副標、圖例各佔一行，避免互相重疊
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.text(0.035, 1 - 0.22 / fig_h, title, fontsize=12.5, color=INK, weight="bold", va="top")
    fig.text(0.035, 1 - 0.55 / fig_h, subtitle, fontsize=8.5, color=INK_2, va="top")
    fig.legend(handles, names, loc="upper left", frameon=False, fontsize=9, labelcolor=INK, ncols=2,
               bbox_to_anchor=(0.025, 1 - 0.78 / fig_h))
    fig.subplots_adjust(left=0.2 if cols == 1 else 0.13, right=0.97, top=1 - 1.75 / fig_h, bottom=0.3 / fig_h,
                        wspace=0.5, hspace=0.62)
    _save(fig, path)


def ratio_dots(path: Path, names: Sequence[str], ratio: Sequence[float], lo: Sequence[float], hi: Sequence[float], title: str,
               subtitle: str) -> None:
    """每列一個效果：模擬 ÷ 真實的倍數與 95% 區間；1 = 和真實一樣、0 = 沒有效果、負值 = 方向相反。"""
    plt = _plt()

    order = sorted(range(len(names)), key=lambda i: ratio[i])
    fig_h = 0.34 * len(names) + 1.6
    fig, ax = plt.subplots(figsize=(7.2, fig_h), dpi=200, facecolor=SURFACE)
    _style(ax, grid_axis="x")
    ys = range(len(order))
    left = min(-0.5, min(lo) - 0.1)
    right = max(1.6, max(hi) + 0.1)
    ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
    ax.axvline(1, color=INK_2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("人類效果", (1, len(order) - 0.4), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK_2)
    ax.annotate("沒有效果", (0, len(order) - 0.4), xytext=(4, 0), textcoords="offset points", fontsize=8, color=MUTED)
    ax.hlines(list(ys), [lo[i] for i in order], [hi[i] for i in order], color=SERIES[0], linewidth=2, zorder=2)
    ax.scatter([ratio[i] for i in order], list(ys), s=40, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3)
    for y, i in zip(ys, order):
        ax.annotate(f"{ratio[i]:.1f}×", (hi[i], y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK)
    ax.set_yticks(list(ys), [names[i] for i in order], fontsize=8.5, color=INK_2)
    ax.set_ylim(-0.7, len(order) - 0.1)
    ax.set_xlim(left, right + 0.25)
    ax.set_xlabel("模擬效果 ÷ 人類效果", color=INK_2, fontsize=9)
    fig.text(0.03, 1 - 0.22 / fig_h, title, fontsize=12.5, color=INK, weight="bold", va="top")
    fig.text(0.03, 1 - 0.55 / fig_h, subtitle, fontsize=8.5, color=INK_2, va="top")
    fig.subplots_adjust(left=0.3, right=0.97, top=1 - 1.0 / fig_h, bottom=0.55 / fig_h)
    _save(fig, path)


MARKERS = ["o", "s", "^", "D"]  # 類別的第二種編碼（顏色之外），色弱或黑白列印也分得出來


def calibration_scatter(path: Path, real: Sequence[float], sim: Sequence[float], labels: Sequence[str], title: str,
                        subtitle: str, annotate: int = 6, groups: Sequence[str] | None = None,
                        group_order: Sequence[str] = ()) -> None:
    """所有選項的真實 vs 模擬（%）散點與 y = x 對角線；標出差距最大的幾點。groups 依固定順序上色並換標記形狀。"""
    plt = _plt()

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=200, facecolor=SURFACE)
    _style(ax, grid_axis="both")
    top = max(max(real), max(sim)) * 1.08
    ax.plot([0, top], [0, top], color=AXIS, linewidth=1.2, zorder=1)
    ax.annotate("完全吻合（y = x）", (top * 0.93, top * 0.93), xytext=(-4, 6), textcoords="offset points", ha="right",
                va="bottom", fontsize=8, color=MUTED, rotation=45, rotation_mode="anchor")
    if groups is None:
        ax.scatter(real, sim, s=34, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3)
    else:
        order = list(group_order) or sorted(set(groups))
        for k, name in enumerate(order):
            idx = [i for i, g in enumerate(groups) if g == name]
            if idx:
                ax.scatter([real[i] for i in idx], [sim[i] for i in idx], s=34, color=SERIES[k], marker=MARKERS[k],
                           edgecolor=SURFACE, linewidth=1.5, zorder=3, label=f"{name}（{len(idx)}）")
        ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)
    # 標出差距最大的點；估計每個標籤的範圍（資料座標），和已放的標籤或圖例重疊就跳過
    char_w, half_h = top / 50, top * 0.018
    boxes = [(0, top * 0.8, top * 0.42, top)]  # 左上角的圖例
    count = 0
    for i in sorted(range(len(real)), key=lambda i: -abs(sim[i] - real[i])):
        if count >= annotate:
            break
        right_side = real[i] > top * 0.6
        width = len(labels[i]) * char_w
        x0, x1 = (real[i] - width - top * 0.012, real[i]) if right_side else (real[i], real[i] + width + top * 0.012)
        box = (x0, sim[i] - half_h, x1, sim[i] + half_h)
        if x0 < 0 or x1 > top or any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in boxes):
            continue
        boxes.append(box)
        count += 1
        ax.annotate(labels[i], (real[i], sim[i]), xytext=(-7 if right_side else 7, -3), textcoords="offset points",
                    ha="right" if right_side else "left", fontsize=7.5, color=INK_2)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("真實調查 %", color=INK_2, fontsize=9)
    ax.set_ylabel("模擬 %", color=INK_2, fontsize=9)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    _titles(fig, title, subtitle, 0.955)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.86, bottom=0.09)
    _save(fig, path)
