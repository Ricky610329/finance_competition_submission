"""重現研究圖表（SVG + 可選高解析 PNG）。

只讀已進 git 的實驗結果檔（docs/experiments/*.json）、結論登錄表（docs/experiments/claims/*.yaml）與
多日模擬損益軌跡數據（figures/appendix_e_pnl_source.json），不呼叫 API、不讀 outputs/。

輸出：figures/*.svg（共 10 張）與 figures/data.json；加 --png-dir 可同步輸出 300 DPI PNG。

用法：
    uv run python scripts/paper_figures.py [--png-dir <資料夾>] [--dpi 300]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

EXP = ROOT / "docs" / "experiments"
CLAIMS = EXP / "claims"
OUT = ROOT / "figures"

# 克制的機構研究配色（色盲友善且黑白列印仍可依形狀／線型辨識）
NAVY = "#1B365D"
NAVY_SOFT = "#EBF1F6"
BRICK = "#B83A2D"
BRICK_SOFT = "#F8ECEA"
TEAL = "#2A6F68"
TEAL_SOFT = "#E5F2F0"
CREAM = "#FBF6EE"
OCHRE = "#A6631B"
OCHRE_SOFT = "#FAF2E6"
PLUM = "#6B5B8E"
SLATE = "#5A6577"
SLATE_LIGHT = "#94A3B8"
SAND = "#EFECE6"
GRID = "#E5E7EB"
INK = "#1E293B"
INK2 = "#475569"

_FONTS = {x.name for x in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "svg.fonttype": "none",
    "font.family": [f for f in ["Times New Roman", "DFKai-SB", "BiauKai", "KaiTi"] if f in _FONTS] + ["serif"],
    "font.size": 10,
    "axes.labelsize": 9.6,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.8,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.hashsalt": "paper-figures-v7",
})

W = 6.3
DATA: dict = {}
PNG_DIR: Path | None = None
PNG_DPI: int = 300


def finish(fig, name: str, source: list[str], data: dict, notes: str = "") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", format="svg", bbox_inches="tight", pad_inches=0.08, metadata={"Date": None})
    if PNG_DIR is not None:
        PNG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_DIR / f"{name}.png", format="png", dpi=PNG_DPI, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    DATA[name] = {"source": source, "notes": notes, "data": data}
    print(f"寫入 {name}.svg")


def jload(name: str):
    return json.loads((EXP / name).read_text(encoding="utf-8"))


def r(x, k=4):
    return None if x is None else round(float(x), k)


def sgn(x: float, d: int = 3) -> str:
    return ("+" if x >= 0 else "−") + f"{abs(x):.{d}f}"


def ci_str(lo: float, hi: float, d: int = 3) -> list[str]:
    return [sgn(lo, d).replace("−", "-"), sgn(hi, d).replace("−", "-")]


# ---------------------------------------------------------------- 結論登錄表核對
_CLAIMS: dict | None = None


def claims() -> dict:
    global _CLAIMS
    if _CLAIMS is None:
        _CLAIMS = {}
        for f in sorted(glob.glob(str(CLAIMS / "*.yaml"))):
            if f.endswith("_rules.yaml"):
                continue
            for c in (yaml.safe_load(Path(f).read_text(encoding="utf-8")) or {}).get("claims", []):
                _CLAIMS[c["id"]] = c
    return _CLAIMS


def claim_value(cid: str, show: str) -> dict:
    c = claims().get(cid)
    if c is None:
        raise SystemExit(f"登錄表沒有 {cid}")
    if c.get("status") == "已被取代":
        raise SystemExit(f"{cid} 已被取代，圖不能再用")
    for v in c.get("values") or []:
        if str(v.get("show")) == show:
            return v
    raise SystemExit(f"{cid} 沒有 show = {show!r}（現有：{[v.get('show') for v in c.get('values') or []]}）")


def verdict_of(cid: str) -> str:
    return claims()[cid].get("verdict") or "描述"


# ---------------------------------------------------------------- 流程圖共用元件
FLOW_FS = 8.0
EDGE_FS = 7.1
NODE_H = 0.39
SKEW = 0.056

NODE_STYLE = {
    "real": (CREAM, TEAL, 1.35, INK, False),
    "data": ("#FFFFFF", SLATE_LIGHT, 0.9, INK, False),
    "proc": ("#F8FAFC", SLATE, 0.95, INK, False),
    "llm": (NAVY_SOFT, NAVY, 1.2, NAVY, True),
    "gate": (OCHRE_SOFT, OCHRE, 1.1, INK, False),
}


def _tw(s: str, fs: float) -> float:
    return max(sum(1.02 if ord(c) > 0x2E7F else 0.54 for c in line) for line in s.split("\n")) * fs / 72


def _node_w(label: str, kind: str, fs: float = FLOW_FS) -> float:
    return _tw(label, fs) + 0.20 + (SKEW if kind in ("data", "real") else 0)


def _draw_node(ax, x: float, y: float, w: float, h: float, label: str, kind: str,
               dashed: bool = False, fs: float = FLOW_FS) -> tuple[float, float, float, float]:
    fc, ec, lw, tc, bold = NODE_STYLE[kind]
    ls = (0, (3.8, 2.2)) if dashed else "-"
    if kind in ("data", "real"):
        pts = [(x + SKEW, y), (x + w, y), (x + w - SKEW, y + h), (x, y + h)]
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=2))
    else:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=0.05",
            fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=2,
        ))
    ax.text(
        x + w / 2, y + h / 2, label,
        ha="center", va="center", fontsize=fs, color=tc,
        fontweight="bold" if bold else "normal", linespacing=1.18, zorder=3,
    )
    return x, y, w, h


def _draw_arrow(ax, x0: float, y0: float, x1: float, y1: float, label: str = "",
                style: str = "->", label_dy: float = 0.036, col_override: str | None = None) -> None:
    is_both = style == "<->"
    is_dashed = style in ("<->", "-->")
    col = col_override or (TEAL if is_both else SLATE)
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="<|-|>" if is_both else "-|>",
        mutation_scale=7.0, color=col, lw=0.88,
        linestyle=(0, (3.5, 2.2)) if is_dashed else "-",
        shrinkA=0, shrinkB=0, zorder=2,
    ))
    if label:
        if abs(y1 - y0) < 1e-6:
            ax.text((x0 + x1) / 2, y0 + label_dy, label, ha="center", va="bottom",
                    fontsize=EDGE_FS, color=TEAL if is_both else INK2, linespacing=1.1, zorder=3)
        else:
            ax.text(x0 + 0.055, (y0 + y1) / 2, label, ha="left", va="center",
                    fontsize=EDGE_FS, color=TEAL if is_both else INK2, linespacing=1.1, zorder=3)


def _flow_canvas(height: float):
    fig = plt.figure(figsize=(W, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _lane(ax, y: float, items: list, width: float, x0: float = 0.0, h: float = NODE_H) -> list[tuple[float, float]]:
    nodes = [it for it in items if it[0] == "node"]
    edges = [it for it in items if it[0] == "edge"]
    widths = [_node_w(n[1], n[2]) for n in nodes]
    mins = [max(0.20, _tw(e[1], EDGE_FS) + 0.08) if e[1] else 0.20 for e in edges]
    spare = width - x0 - sum(widths) - sum(mins)
    if spare < 0:
        raise SystemExit(f"流程圖超出 {-spare:.2f} 吋（{nodes[0][1]!r}）")
    gaps = [m + spare / len(edges) for m in mins]
    x, out = x0, []
    for k, n in enumerate(nodes):
        w = widths[k]
        _draw_node(ax, x, y, w, h, n[1], n[2], dashed=(len(n) > 3 and n[3] == "dashed"))
        out.append((x, w))
        if k < len(edges):
            a = x + w - (SKEW / 2 if n[2] in ("data", "real") else 0)
            b = x + w + gaps[k] + (SKEW / 2 if nodes[k + 1][2] in ("data", "real") else 0)
            _draw_arrow(ax, a, y + h / 2, b, y + h / 2, edges[k][1],
                        edges[k][2] if len(edges[k]) > 2 else "->")
            x += w + gaps[k]
    return out


def _draw_flow_legend(ax, y: float, items: list[tuple[str, str, bool]]) -> None:
    sw, sh, gap = 0.18, 0.12, 0.18
    total_w = sum(sw + 0.05 + _tw(lab, 7.6) for lab, _, _ in items) + gap * (len(items) - 1)
    x = max(0.0, (W - total_w) / 2)
    for lab, kind, dashed in items:
        fc, ec, lw, _, _ = NODE_STYLE[kind]
        ls = (0, (3, 1.8)) if dashed else "-"
        if kind in ("data", "real"):
            pts = [(x + 0.022, y), (x + sw, y), (x + sw - 0.022, y + sh), (x, y + sh)]
            ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, linestyle=ls))
        else:
            ax.add_patch(FancyBboxPatch((x, y), sw, sh, boxstyle="round,pad=0,rounding_size=0.024",
                                        fc=fc, ec=ec, lw=lw, linestyle=ls))
        ax.text(x + sw + 0.05, y + sh / 2, lab, ha="left", va="center", fontsize=7.6, color=INK2)
        x += sw + 0.05 + _tw(lab, 7.6) + gap


# ---------------------------------------------------------------- 圖 1：三套對照系統與代理人架構（v7 整合升級版）
def fig1_system_agents():
    H = 3.88
    fig, ax = _flow_canvas(H)

    # ── 軌道一：問卷代理人（分層資料掛載＋機率分布作答） ──
    y1t = 3.65
    ax.plot([0.02, 0.02], [y1t, y1t + 0.145], color=NAVY, lw=2.3, solid_capstyle="butt")
    ax.text(0.09, y1t, "一、問卷代理人：凍結人格外掛領域資料層與機率分布作答",
            ha="left", va="bottom", fontsize=8.7, fontweight="bold", color=NAVY)

    sh = 0.30
    sw = 1.62
    sy = [3.26, 2.89, 2.52]
    xa, wa = 2.34, 0.78
    for yy, (lab, kind, dashed, elab, edashed) in zip(sy, [
        ("凍結 1,000 位台灣分層人格", "data", False, "取前 300 位", False),
        ("外加層：生活知識／持有狀態", "data", True, "依領域掛載", True),
        ("記憶池、新聞事件與題目原文", "real", True, "含月份選用", True),
    ]):
        _draw_node(ax, 0.02, yy, sw, sh, lab, kind, dashed=dashed, fs=7.4)
        _draw_arrow(ax, 0.02 + sw - SKEW / 2, yy + sh / 2, xa, yy + sh / 2, elab,
                    style="-->" if edashed else "->", label_dy=0.025)

    _draw_node(ax, xa, sy[-1], wa, sy[0] + sh - sy[-1], "領域路由\n組裝提示\n不提目的", "proc", fs=7.4)
    ym1 = (sy[0] + sh + sy[-1]) / 2 - NODE_H / 2
    xl, wl = xa + wa + 0.16, 0.88
    _draw_arrow(ax, xa + wa, ym1 + NODE_H / 2, xl, ym1 + NODE_H / 2)
    _draw_node(ax, xl, ym1, wl, NODE_H, "語言模型\n扮演人格", "llm", fs=7.7)

    xo1, wo1 = xl + wl + 0.16, 0.88
    _draw_arrow(ax, xl + wl, ym1 + NODE_H / 2, xo1 + SKEW / 2, ym1 + NODE_H / 2)
    _draw_node(ax, xo1, ym1, wo1, NODE_H, "各選項機率\n客群平均", "data", fs=7.5)

    xo2, wo2 = xo1 + wo1 + 0.24, W - (xo1 + wo1 + 0.24) - 0.02
    _draw_arrow(ax, xo1 + wo1 - SKEW / 2, ym1 + NODE_H / 2, xo2 + SKEW / 2, ym1 + NODE_H / 2, "對照", style="<->")
    _draw_node(ax, xo2, ym1, wo2, NODE_H, "26 組台灣\n公開調查", "real", fs=7.5)

    ax.plot([0.02, W - 0.02], [2.40, 2.40], color=GRID, lw=0.8, zorder=0)

    # ── 軌道二：多日投資代理人（單日合規閉環與跨日記憶回授） ──
    y2t = 2.15
    ax.plot([0.02, 0.02], [y2t, y2t + 0.145], color=NAVY, lw=2.3, solid_capstyle="butt")
    ax.text(0.09, y2t, "二、多日投資代理人：5 客群遮蔽行情、九條合規檢查與三種跨日記憶",
            ha="left", va="bottom", fontsize=8.7, fontweight="bold", color=NAVY)

    by = [1.76, 1.38]
    for yy, (lab, kind, dashed, elab, edashed) in zip(by, [
        ("5 客群 20 位人格＋遮蔽行情", "data", False, "標的 A/B/C", False),
        ("帳本與跨日記憶（三種對照）", "data", True, "依記憶設計", True),
    ]):
        _draw_node(ax, 0.02, yy, sw, sh, lab, kind, dashed=dashed, fs=7.4)
        _draw_arrow(ax, 0.02 + sw - SKEW / 2, yy + sh / 2, xa, yy + sh / 2, elab,
                    style="-->" if edashed else "->", label_dy=0.025)

    _draw_node(ax, xa, by[-1], wa, by[0] + sh - by[-1], "組裝當日\n決策提示", "proc", fs=7.4)
    ym2 = (by[0] + sh + by[-1]) / 2 - NODE_H / 2
    _draw_arrow(ax, xa + wa, ym2 + NODE_H / 2, xl, ym2 + NODE_H / 2)
    _draw_node(ax, xl, ym2, wl, NODE_H, "語言模型\n買賣與理由", "llm", fs=7.7)

    _draw_arrow(ax, xl + wl, ym2 + NODE_H / 2, xo1, ym2 + NODE_H / 2)
    _draw_node(ax, xo1, ym2, wo1, NODE_H, "九條合規與\n精算帳本", "gate", fs=7.5)

    _draw_arrow(ax, xo1 + wo1, ym2 + NODE_H / 2, xo2 + SKEW / 2, ym2 + NODE_H / 2, "對照", style="<->")
    _draw_node(ax, xo2, ym2, wo2, NODE_H, "希臘明細、\n證交所統計", "real", fs=7.4)

    # 跨日記憶回授條
    yr, hr = 0.96, 0.30
    xr, wr = 2.06, 3.12
    _draw_node(ax, xr, yr, wr, hr,
               "寫入帳本與交易事件；完整記憶每 10 日反思並稽核帳本一致性",
               "proc", fs=7.25)
    x_drop = xo1 + wo1 / 2
    _draw_arrow(ax, x_drop, ym2, x_drop, yr + hr)
    ax.text(x_drop + 0.06, (ym2 + yr + hr) / 2, "次日", ha="left", va="center", fontsize=7.0, color=INK2)
    x_up = 0.44
    ax.plot([xr, x_up], [yr + hr / 2, yr + hr / 2], color=SLATE, lw=0.88, solid_capstyle="butt", zorder=2)
    _draw_arrow(ax, x_up, yr + hr / 2, x_up, by[-1])
    ax.text((xr + x_up) / 2, yr + hr / 2 + 0.03, "無記憶／只給帳本／完整記憶",
            ha="center", va="bottom", fontsize=7.0, color=INK2)

    ax.plot([0.02, W - 0.02], [0.86, 0.86], color=GRID, lw=0.8, zorder=0)

    # ── 軌道三：交易紀錄統計模型（對照組） ──
    y3t = 0.64
    ax.plot([0.02, 0.02], [y3t, y3t + 0.145], color=NAVY, lw=2.3, solid_capstyle="butt")
    ax.text(0.09, y3t, "三、交易紀錄統計模型：歷史交易監督學習與選用有界微調",
            ha="left", va="bottom", fontsize=8.7, fontweight="bold", color=NAVY)

    _lane(ax, 0.21, [
        ("node", "29,090 位客戶\n真實交易明細", "real"), ("edge", "每週彙整"),
        ("node", "梯度提升樹", "proc"), ("edge", ""),
        ("node", "下週買賣\n預測機率", "data"), ("edge", "選用", "-->"),
        ("node", "語言模型\n有界微調", "llm", "dashed"), ("edge", "對照", "<->"),
        ("node", "2022 實際買賣\n與簡易基準", "real"),
    ], W - 0.02, x0=0.02, h=0.38)

    _draw_flow_legend(ax, 0.01, [
        ("真實資料（基準）", "real", False),
        ("虛擬人格與中間資料", "data", False),
        ("依設定選用模組", "data", True),
        ("語言模型步驟", "llm", False),
        ("程式／統計步驟", "proc", False),
        ("合規檢核", "gate", False),
    ])
    finish(fig, "fig1_system_agents", ["研究架構 2.1–2.2 節、附錄 A"],
           {"tracks": ["問卷代理人（凍結人格＋外加資料層＋機率輸出）",
                       "多日投資代理人（5 客群遮蔽行情＋九條合規＋跨日記憶閉環）",
                       "交易紀錄統計模型（梯度提升樹＋選用有界微調）"]},
           "三套對照系統與代理人架構整合圖：同步呈現研究對照流程與兩套代理人的內部模組設計。")


# ---------------------------------------------------------------- 圖 2：26 組調查逐組誤差
SURVEY_NAMES = {
    "cci_2026_08": "消費者信心 8 月", "cci_2026_09": "消費者信心 9 月", "cci_2026_10": "消費者信心 10 月",
    "labor_retirement_age_2025": "勞工：已規劃退休年齡", "labor_retirement_plan_2025": "勞工：已規劃退休生活費",
    "mohw_elderly_family_support_2022": "老人：經濟支援家人", "mohw_elderly_income_source_2022": "老人：生活費主要來源",
    "mohw_elderly_insurance_2022": "老人：參加商業保險", "mohw_elderly_living_cost_2022": "老人：生活費是否足夠",
    "mohw_elderly_savings_2022": "老人：有儲蓄或財產", "tfls_financial_literacy_2024": "金融生活：了解金融商品",
    "tfls_insurance_2024": "金融生活：商業保險", "tfls_savings_2024": "金融生活：緊急籌款能力",
    "twnic_crypto_holding_2025": "網路：持有加密貨幣", "twnic_scam_victim_2025": "網路：遇到詐騙而受騙",
    "digital_internet_2025": "數位近用：上網", "gender_attitudes_2026": "性別平等觀念",
    "labor_job_satisfaction_2025": "勞工：工作滿意度", "nhis_health_2021": "國民健康：自覺健康",
    "sports_exercise_freq_2024": "運動：每週運動次數", "sports_life_happiness_2024": "運動：生活快樂程度",
    "transport_commute_mode_2024": "運具：通勤主要運具", "twnic_mobile_payment_2025": "網路：使用行動支付",
    "twnic_online_shopping_2025": "網路：網路購物", "party_id_2025": "政黨偏好", "tongdu_2025": "統獨立場",
}
ROLE_SHORT = {"開發集（調參用）": "選設定", "保留集（驗證過）": "驗證", "全新（未調參）": "未調設定"}


def fig2_survey_items():
    d = jload("survey_baselines.json")
    items = d["items"]
    assert len(items) == 26 and sum(it["n_options"] for it in items) == 239
    sim_all = sum(it["abs_err_sum_pp"] for it in items) / 239
    uni_all = sum(it["uniform_abs_err_sum_pp"] for it in items) / 239
    assert f"{sim_all:.1f}" == claim_value("survey-accuracy-overall", "6.4")["show"]
    assert f"{uni_all:.1f}" == claim_value("survey-accuracy-uniform-baseline", "15.5")["show"]
    for sid, show in (("gender_attitudes_2026", "-0.070"), ("mohw_elderly_income_source_2022", "-0.087"),
                      ("twnic_online_shopping_2025", "-0.299")):
        it = next(x for x in items if x["id"] == sid)
        assert f"{it['skill']:.3f}" == claim_value("survey-baselines-items-vs-uniform", show)["show"].replace("−", "-")

    panels = [["金融"], ["生活與社會", "政治"]]
    fig = plt.figure(figsize=(W + 0.15, 3.45))
    axes = [fig.add_axes([0.225, 0.145, 0.195, 0.75]), fig.add_axes([0.745, 0.145, 0.195, 0.75])]
    nrows = max(sum(1 + sum(it["group"] == g for it in items) for g in gs) for gs in panels)
    out = []
    for ax, gs in zip(axes, panels):
        y, ticks, labels, bad_rows = 0, [], [], []
        ax.text(1.04, -0.78, "題組角色", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=7.7, fontweight="bold", color=INK2)
        for g in gs:
            y -= 1
            ax.plot([-1.07, -1.07], [y - 0.30, y + 0.30], transform=ax.get_yaxis_transform(),
                    color=NAVY, lw=2.0, solid_capstyle="butt", clip_on=False)
            ax.text(-1.01, y, g, transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=9.4, fontweight="bold", color=NAVY)
            ax.axhline(y - 0.45, color=GRID, lw=0.6, zorder=0)
            sub = sorted((it for it in items if it["group"] == g), key=lambda it: it["abs_err_sum_pp"] / it["n_options"])
            for it in sub:
                y -= 1
                sim = it["abs_err_sum_pp"] / it["n_options"]
                uni = it["uniform_abs_err_sum_pp"] / it["n_options"]
                worse = it["skill"] < 0
                if worse:
                    ax.axhspan(y - 0.44, y + 0.44, color=BRICK_SOFT, lw=0, zorder=0)
                    bad_rows.append(y)
                stem_col = BRICK if worse else SLATE_LIGHT
                dot_col = BRICK if worse else NAVY
                ax.plot([min(sim, uni), max(sim, uni)], [y, y], color=stem_col, lw=1.15 if worse else 0.9, zorder=1)
                ax.scatter(uni, y, s=20, facecolor="white", edgecolor=SLATE, linewidth=0.9, zorder=2)
                ax.scatter(sim, y, s=24, color=dot_col, marker="D" if worse else "o", zorder=3)
                ticks.append(y)
                labels.append(("† " if worse else "") + SURVEY_NAMES[it["id"]])
                role_txt = ROLE_SHORT[it["role"]]
                ax.text(1.04, y, role_txt, transform=ax.get_yaxis_transform(), ha="left", va="center",
                        fontsize=7.8, color=OCHRE if role_txt == "未調設定" else SLATE)
                out.append({"id": it["id"], "group": it["group"], "role": it["role"], "n_options": it["n_options"],
                            "sim_mae_pp": r(sim, 2), "uniform_mae_pp": r(uni, 2), "skill": r(it["skill"], 3)})
        ax.grid(axis="x", color=GRID, linewidth=0.55)
        ax.set_axisbelow(True)
        ax.axvline(sim_all, color=TEAL, lw=0.95, ls="--", zorder=1)
        ax.set_yticks(ticks, labels, fontsize=8.5)
        for tick_lbl, yy in zip(ax.get_yticklabels(), ticks):
            if yy in bad_rows:
                tick_lbl.set_color(BRICK)
                tick_lbl.set_fontweight("bold")
            else:
                tick_lbl.set_color(INK)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-nrows - 0.7, -0.3)
        ax.set_xlim(0, 50)
        ax.set_xticks([0, 20, 40])
    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=5.0, color=NAVY, label="模擬優於基準"),
        plt.Line2D([], [], ls="", marker="D", ms=4.8, color=BRICK, label="模擬落後基準（題名標 †）"),
        plt.Line2D([], [], ls="", marker="o", ms=4.8, mfc="white", mec=SLATE, mew=0.95, label="等機率基準（均分）"),
        plt.Line2D([], [], ls="--", lw=1.0, color=TEAL, label=f"全體平均 {sim_all:.1f} 個百分點"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.995),
               ncol=4, frameon=False, fontsize=8.0, handletextpad=0.35, columnspacing=0.95)
    fig.text(0.55, 0.032, "各選項與真實民調分布的平均絕對差（單位：個百分點）", ha="center", fontsize=9.1, color=INK)
    finish(fig, "fig2_survey_items",
           ["docs/experiments/survey_baselines.json",
            "docs/experiments/claims/survey-accuracy.yaml、survey-baselines.yaml"],
           {"sim_mae_pp_all": r(sim_all, 2), "uniform_mae_pp_all": r(uni_all, 2), "rows": out},
           "26 組台灣公開調查逐組平均絕對差，加標「題組角色」並對齊磚紅菱形與 † 標記。")


# ---------------------------------------------------------------- 圖 3：變化對變化檢驗
CHANGE_ROUNDS = [
    ("anchored_cci_events.json", "sim_change", "survey-events-round1-recent-news", "-0.12",
     "(a) 近期新聞\n2026 年 8–10 月", "2 期 × 9 題＝18 點"),
    ("anchored_series_events.json", "sim_change", "survey-events-round2-series", "-0.02",
     "(b) 連續七個月\n2026 年 4–10 月", "6 期 × 9 題＝54 點"),
    ("event_study.json", "sim_change_with_event", "survey-events-round3-shocks", "0.28",
     "(c) 四次歷史事件\n2020–2025 年", "4 事件共 35 題次"),
]


def fig3_change_scatter():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.38), sharex=True, sharey=True, gridspec_kw={"wspace": 0.10})
    lo, hi = -20, 30
    out = []
    for ax, (fname, key, cid, show, title, sub_note) in zip(axes, CHANGE_ROUNDS):
        rows = jload(fname)["rows"]
        x = np.array([q["real_change"] for q in rows])
        y = np.array([q[key] for q in rows])
        corr = float(np.corrcoef(x, y)[0, 1])
        assert f"{corr:.2f}" == claim_value(cid, show)["show"], (cid, corr)
        assert verdict_of(cid) == "未達門檻", cid
        assert lo < min(x.min(), y.min()) and max(x.max(), y.max()) < hi

        ax.fill_between([0, hi], 0, hi, color=TEAL_SOFT, alpha=0.45, lw=0, zorder=0)
        ax.fill_between([lo, 0], lo, 0, color=TEAL_SOFT, alpha=0.45, lw=0, zorder=0)
        ax.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.axhline(0, color=SLATE_LIGHT, lw=0.75, zorder=1)
        ax.axvline(0, color=SLATE_LIGHT, lw=0.75, zorder=1)
        ax.plot([lo, hi], [lo, hi], color=TEAL, lw=0.95, ls="--", zorder=1)

        same_dir = (x * y) > 0
        ax.scatter(x[same_dir], y[same_dir], s=19, facecolor=NAVY, edgecolor="white", linewidth=0.45, alpha=0.88, zorder=3)
        ax.scatter(x[~same_dir], y[~same_dir], s=21, facecolor=BRICK, edgecolor="white", linewidth=0.45, alpha=0.88,
                   marker="D", zorder=3)

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xticks([-20, -10, 0, 10, 20], ["−20", "−10", "0", "10", "20"])
        ax.set_yticks([-20, -10, 0, 10, 20, 30], ["−20", "−10", "0", "10", "20", "30"])
        ax.set_title(title, loc="left", fontsize=8.4, fontweight="bold", color=NAVY, pad=5, linespacing=1.18)
        corr_txt = sgn(corr, 2) if corr < 0 else f"{corr:.2f}"
        ax.text(0.95, 0.06, f"{sub_note}\n相關 {corr_txt}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color=INK, linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.93))
        out.append({"round": title.replace("\n", " "), "file": fname, "pairs": len(rows), "corr": r(corr, 3), "claim": cid,
                    "points": [[r(a, 2), r(b, 2)] for a, b in zip(x, y)]})
    axes[0].set_ylabel("模擬變化（CCI 指數點）")
    axes[1].set_xlabel("真實變化（CCI 指數點）")
    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=4.8, color=NAVY, label="變動方向與真實一致"),
        plt.Line2D([], [], ls="", marker="D", ms=4.6, color=BRICK, label="變動方向相反或無變化"),
        plt.Line2D([], [], ls="--", lw=1.0, color=TEAL, label="模擬＝真實參考線"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 1.09),
               ncol=3, frameon=False, fontsize=8.3, handletextpad=0.35, columnspacing=1.2)
    finish(fig, "fig3_change_scatter",
           ["docs/experiments/anchored_cci_events.json、anchored_series_events.json、event_study.json",
            "docs/experiments/claims/survey-events.yaml"],
           {"threshold_corr": 0.4, "rounds": out},
           "消費者信心分項變化對變化散布圖，清楚標示三輪實驗期間與點數來源。")


# ---------------------------------------------------------------- 圖 4：處分效果
DISP_RUNS = [
    ("synthetic_cycle_dall_llm-emedium_mem-full_rf10-k3", "合成行情 120 日：主實驗（完整記憶）", "預設人格卡"),
    ("synthetic_cycle_dall_x2_llm-emedium_mem-full_rf10-k3_rep", "合成行情 120 日：主實驗另 2 次重複", "預設人格卡"),
    ("synthetic_cycle_dall_llm-emedium_mem-ledger", "合成行情 120 日：只給帳本", "預設人格卡"),
    ("synthetic_cycle_dall_llm-elow_mem-ledger", "合成行情 120 日：只給帳本、推理 low", "預設人格卡"),
    ("synthetic_cycle_dall_llm-emedium_mem-none", "合成行情 120 日：無記憶", "預設人格卡"),
    ("taiex_replay_dall_x2_llm-ehigh_mem-ledger_c0", "2020 台股重播：只給帳本", "預設人格卡"),
    ("taiex_replay_dall_llm-emedium_mem-full_rf10-k3", "2020 台股重播：完整記憶", "預設人格卡"),
    ("taiex_replay_dall_segments_calibrated_x2_llm-ehigh_mem-ledger_tend_c1", "可控性測試：明寫處分傾向（第 1 次）", "寫入傾向"),
    ("taiex_replay_dall_segments_calibrated_q_x2_llm-ehigh_mem-ledger_tend_c2", "可控性測試：明寫處分傾向（第 2 次）", "寫入傾向"),
]


def fig4_disposition():
    g = jload("numeric_checks.json")["g2b"]
    per, pairs = g["per_run"], g["pairs"]
    real = pairs["A1_vs_W_FULL"]["real"]["diff"]
    a1, a3 = pairs["A1_vs_W_FULL"], pairs["A3_vs_W_FULL"]
    assert claim_value("numeric-checks-g2b-p1", "+0.044")["ci"] == ci_str(real["lo"], real["hi"])
    assert claim_value("numeric-checks-g2b-p1", "-0.245")["ci"] == ci_str(a1["agents"]["diff"]["lo"], a1["agents"]["diff"]["hi"])
    assert a1["verdict"]["label"] == verdict_of("numeric-checks-g2b-p1") == "較差"
    assert sorted(a3["runs"]) == sorted(rid for rid, _, grp in DISP_RUNS if grp == "預設人格卡")

    rows = []
    for rid, label, grp in DISP_RUNS:
        p = per[rid]
        assert p["complete"], rid
        rows.append({"run": rid, "label": label, "group": grp, "computable": p["computable"],
                     "value": p["diff"]["value"], "lo": p["diff"]["lo"], "hi": p["diff"]["hi"],
                     "counts": p["counts"], "verdict": None})
    rows[0]["verdict"] = a1["verdict"]["label"]
    pooled = {"run": "A3（上面 7 個合併）", "label": "預設人格卡 7 輪合併", "group": "合併", "computable": True,
              "value": a3["agents"]["diff"]["value"], "lo": a3["agents"]["diff"]["lo"], "hi": a3["agents"]["diff"]["hi"],
              "verdict": a3["verdict"]["label"]}
    order = rows[:7] + [pooled] + rows[7:]

    fig, ax = plt.subplots(figsize=(W, 3.05))
    n = len(order)
    ys = []
    y = n + 0.7
    for k, q in enumerate(order):
        y -= 1 + (0.50 if k in (7, 8) else 0)
        ys.append(y)

    ax.axhline((ys[6] + ys[7]) / 2, color=GRID, lw=0.8, zorder=0)
    ax.axhline((ys[7] + ys[8]) / 2, color=GRID, lw=0.8, zorder=0)
    ax.axhspan(ys[7] - 0.44, ys[7] + 0.44, color=BRICK_SOFT, alpha=0.75, lw=0, zorder=0)

    ax.axvspan(real["lo"], real["hi"], color=TEAL_SOFT, lw=0, zorder=0)
    ax.axvline(real["value"], color=TEAL, lw=1.2, zorder=1)
    ax.axvline(0, color=SLATE_LIGHT, lw=0.75, ls=":", zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)

    for yy, q in zip(ys, order):
        if not q["computable"]:
            ax.plot([q["lo"], q["hi"]], [yy, yy], color=SLATE_LIGHT, lw=0.95, ls="--", zorder=2)
            ax.scatter(q["value"], yy, s=24, facecolor="white", edgecolor=SLATE, linewidth=0.95, zorder=3)
            ax.text(0.84, yy, "賣出過少，不單獨計算", va="center", ha="right", fontsize=8.0, color=SLATE)
        elif q["group"] == "合併":
            ax.plot([q["lo"], q["hi"]], [yy, yy], color=BRICK, lw=1.6, zorder=2)
            ax.scatter(q["value"], yy, s=40, color=BRICK, marker="D", zorder=4)
            ax.text(q["lo"] - 0.03, yy, sgn(q["value"]), va="center", ha="right",
                    fontsize=8.4, fontweight="bold", color=BRICK)
        elif q["group"] == "寫入傾向":
            ax.plot([q["lo"], q["hi"]], [yy, yy], color=OCHRE, lw=1.15, zorder=2)
            ax.scatter(q["value"], yy, s=28, facecolor=OCHRE_SOFT, edgecolor=OCHRE, linewidth=1.1, marker="s", zorder=3)
            ax.text(q["hi"] + 0.025, yy, sgn(q["value"]), va="center", ha="left", fontsize=8.2, color=OCHRE)
        else:
            ax.plot([q["lo"], q["hi"]], [yy, yy], color=NAVY, lw=1.05, zorder=2)
            ax.scatter(q["value"], yy, s=24, color=NAVY, zorder=3)

    ax.set_yticks(ys, [q["label"] for q in order], fontsize=8.5)
    for lbl, q in zip(ax.get_yticklabels(), order):
        if q["group"] == "合併":
            lbl.set_color(BRICK)
            lbl.set_fontweight("bold")
        elif q["group"] == "寫入傾向":
            lbl.set_color(OCHRE)
        else:
            lbl.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.82, 0.86)
    ax.set_ylim(min(ys) - 1.05, n + 1.12)
    ticks = [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8]
    ax.set_xticks(ticks)
    ax.set_xticklabels([("−" if t < 0 else "+" if t > 0 else "0") + (f"{abs(t):.1f}" if t != 0 else "") for t in ticks])
    ax.text(real["hi"] + 0.025, n + 0.62, f"希臘銀行真實客戶 {sgn(real['value'])}（95% 區間）",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color=TEAL)
    ax.set_xlabel("處分效果（PGR − PLR：已實現獲利賣出比例減虧損賣出比例）", labelpad=4)
    ax.text(-0.04, min(ys) - 0.76, "← 偏向賣出虧損部位", ha="right", va="center", fontsize=7.9, color=SLATE)
    ax.text(0.085, min(ys) - 0.76, "偏向賣出獲利部位（典型處分效果）→", ha="left", va="center", fontsize=7.9, color=TEAL)

    finish(fig, "fig4_disposition",
           ["docs/experiments/numeric_checks.json", "docs/experiments/claims/numeric-checks.yaml"],
           {"real_W_FULL": {"value": r(real["value"]), "lo": r(real["lo"]), "hi": r(real["hi"])},
            "rows": [{k: (r(v) if isinstance(v, float) else v) for k, v in q.items()} for q in order]},
           "處分效果森林圖：清楚區分合成行情、2020 台股重播、7 輪合併與可控性測試，對照希臘銀行真實客戶。")


# ---------------------------------------------------------------- 圖 5：資訊梯子
LADDER = [
    (0, "僅給行情與選項"),
    (1, "＋銀行標籤"),
    (2, "＋持股細節"),
    (3, "＋交易習慣摘要"),
    (4, "＋逐筆交易紀錄"),
    (5, "＋統計模型機率"),
]


def _load_info_ladder() -> dict:
    d = json.loads((EXP / "info_ladder.json").read_text(encoding="utf-8"))
    assert not d.get("mock"), "結果檔是假資料"
    ex = d["score_exam"]
    arms = ex["arms"]

    def vs(name: str, ref: str = "vs_rule") -> dict:
        x = arms[name][ref]["cal"]["total"]
        return {"p": x["point"], "lo": x["lo"], "hi": x["hi"]}

    out = {
        "rule": arms["rule"]["cal"]["total"]["point"],
        "model": arms["model"]["cal"]["total"]["point"],
        "haiku": {k: {**vs(f"haiku:rung{k}"), "score": arms[f"haiku:rung{k}"]["cal"]["total"]["point"]} for k in range(6)},
        "sonnet": {k: {**vs(f"sonnet:rung{k}"), "score": arms[f"sonnet:rung{k}"]["cal"]["total"]["point"]} for k in (0, 4)},
        "n_points": ex["n_points"],
        "n_customers": ex["n_customers"],
    }
    out["model_gain"] = out["rule"] - out["model"]
    return out


def fig5_info_ladder():
    D = _load_info_ladder()
    assert claim_value("info-ladder-sonnet-r4-vs-rule", "+0.102")["ci"] == ci_str(D["sonnet"][4]["lo"], D["sonnet"][4]["hi"])

    fig, ax = plt.subplots(figsize=(W, 2.68))
    ys = {k: 5 - k for k, _ in LADDER}

    ax.axvspan(-0.42, 0, color=BRICK_SOFT, alpha=0.32, lw=0, zorder=0)
    ax.axvspan(0, 0.27, color=TEAL_SOFT, alpha=0.38, lw=0, zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.55, zorder=0)
    ax.axvline(0, color=SLATE, lw=1.0, zorder=1)
    ax.axvline(D["model_gain"], color=TEAL, lw=1.15, ls="--", zorder=1)

    ax.axhline(2.5, color=NAVY, lw=0.8, ls=":", alpha=0.65, zorder=1)
    ax.text(-0.405, 2.57, "以下納入歷史交易紀錄", ha="left", va="bottom", fontsize=7.9, color=NAVY, fontweight="bold")

    rows = []
    for k, _ in LADDER:
        has_s = k in D["sonnet"]
        for series, col, mk, off in (("haiku", NAVY, "o", 0.14 if has_s else 0), ("sonnet", BRICK, "s", -0.14)):
            if series == "sonnet" and not has_s:
                continue
            v = D[series][k]
            yy = ys[k] + off
            ax.plot([v["lo"], v["hi"]], [yy, yy], color=col, lw=1.2, zorder=2)
            ax.scatter(v["p"], yy, s=28, marker=mk, zorder=3, linewidth=0.95,
                       facecolor=col if series == "haiku" else "white", edgecolor=col)
            rows.append({"rung": k, "model": series, "vs_rule": r(v["p"]), "lo": r(v["lo"]), "hi": r(v["hi"]), "score": r(v["score"])})

    s4 = D["sonnet"][4]
    ax.text(s4["hi"] + 0.01, ys[4] - 0.14, f"Sonnet {sgn(s4['p'])}", va="center", fontsize=8.4, color=BRICK, fontweight="bold")

    ax.set_yticks([ys[k] for k, _ in LADDER], [f"第 {k} 階　{n}" for k, n in LADDER], fontsize=8.8)
    ax.set_xlim(-0.42, 0.27)
    ax.set_ylim(-0.62, 6.08)
    ax.set_xticks([-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2], ["−0.4", "−0.3", "−0.2", "−0.1", "0", "+0.1", "+0.2"])
    ax.text(-0.015, 5.70, "← 劣於規則", ha="right", va="center", fontsize=8.2, color=BRICK)
    ax.text(0.012, 5.70, "優於規則 →", ha="left", va="center", fontsize=8.2, color=TEAL)
    ax.text(D["model_gain"] + 0.010, 5.42, f"同範圍統計模型\n{sgn(D['model_gain'])}", ha="left", va="center",
            fontsize=8.0, color=TEAL, fontweight="bold", linespacing=1.15)

    handles = [
        plt.Line2D([], [], ls="-", lw=1.2, marker="o", ms=5.0, color=NAVY, label="Haiku"),
        plt.Line2D([], [], ls="-", lw=1.2, marker="s", ms=5.0, color=BRICK, mfc="white", mec=BRICK, label="Sonnet（僅測第 0、4 階）"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
              framealpha=0.92, fontsize=8.2)
    ax.set_xlabel("相對於近 13 週頻率規則之負對數似然改善量（正數表示較準）")
    ax.tick_params(axis="y", length=0)

    finish(fig, "fig5_info_ladder",
           ["docs/experiments/info_ladder.json", "docs/experiments/claims/info-ladder.yaml"],
           {"rule_score": r(D["rule"]), "model_score": r(D["model"]), "model_gain_vs_rule": r(D["model_gain"]),
            "n_customers": D["n_customers"], "n_points": D["n_points"], "rows": rows},
           "資訊梯子：清楚標示第 0 階至第 5 階及同範圍統計模型參考線。")


# ---------------------------------------------------------------- 圖 6：年金月給付反應
def fig6_dose_response():
    d = jload("dose_response.json")
    h, s, hs = d["haiku"], d["sonnet"], d["sonnet"]["haiku_same_subset"]
    assert f"{h['arms']['plain']['share_pct'][0]:.1f}" == claim_value("dose-response-haiku-shape", "18.3")["show"]
    assert f"{h['arms']['plain']['share_pct'][-1]:.1f}" == claim_value("dose-response-haiku-shape", "21.4")["show"]
    assert f"{s['arms']['plain']['share_pct'][0]:.1f}" == claim_value("dose-response-sonnet-shape", "15.2")["show"]
    assert f"{s['arms']['plain']['share_pct'][-1]:.1f}" == claim_value("dose-response-sonnet-shape", "26.4")["show"]
    assert hs["n_personas"] == s["n_personas"] and hs["levels"] == s["levels"]
    extra = s["arms"]["random"]["delta_pp"] - s["arms"]["plain"]["delta_pp"]
    assert f"{extra:+.1f}" == claim_value("dose-response-sonnet-disclosure", "+12.9")["show"], extra

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.15), sharey=True, gridspec_kw={"wspace": 0.10})
    out = {}

    def line(ax, block, col, mk, mfc, arm, shift):
        lv = np.array(block["levels"], float)
        a = block["arms"][arm]
        m = np.array(a["share_pct"])
        ci = np.array(a["share_ci_pct"])
        x = lv * shift
        ax.errorbar(x, m, yerr=[m - ci[:, 0], ci[:, 1] - m], fmt="none", ecolor=col, alpha=0.42, elinewidth=0.85, zorder=1)
        ax.plot(x, m, color=col, lw=1.35, ls="-" if arm == "plain" else (0, (4, 2.4)),
                marker=mk, ms=4.5, mfc=mfc, mec=col, mew=1.0, zorder=3)
        return {"levels": [int(v) for v in lv], "share_pct": [r(v, 2) for v in m],
                "ci_pct": [[r(v, 2) for v in c] for c in ci], "delta_pp": r(a["delta_pp"], 2),
                "delta_ci": [r(v, 2) for v in a["delta_ci"]], "shape": a["label_zh"]}

    out["haiku_235"] = {"n": h["n_personas"],
                        "plain": line(a1, h, NAVY, "o", NAVY, "plain", 0.985),
                        "random": line(a1, h, NAVY, "o", "white", "random", 1.015)}
    out["haiku_118"] = {"n": hs["n_personas"],
                        "plain": line(a2, hs, NAVY, "o", NAVY, "plain", 0.97),
                        "random": line(a2, hs, NAVY, "o", "white", "random", 0.99)}
    out["sonnet_118"] = {"n": s["n_personas"],
                         "plain": line(a2, s, BRICK, "s", BRICK, "plain", 1.01),
                         "random": line(a2, s, BRICK, "s", "white", "random", 1.03)}

    for ax, title in ((a1, f"(a) Haiku（{h['n_personas']} 位未退休人格，7 級）"),
                      (a2, f"(b) 抽樣 {s['n_personas']} 位：Haiku 對 Sonnet（4 級）")):
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1500, 3000, 6000, 12000], ["1,500", "3,000", "6,000", "12,000"])
        ax.minorticks_off()
        ax.set_xlim(1280, 14500)
        ax.set_xlabel("年金每月給付（元，對數軸）")
        ax.set_title(title, loc="left", fontsize=8.4, fontweight="bold", color=NAVY, pad=5)

    a1.set_ylabel("選擇年金保險比例（%）")
    a1.set_ylim(10, 52)
    a1.plot([], [], color=NAVY, lw=1.35, ls="-", marker="o", ms=4.4, mfc=NAVY, label="未加說明")
    a1.plot([], [], color=NAVY, lw=1.35, ls=(0, (4, 2.4)), marker="o", ms=4.4, mfc="white", mec=NAVY,
            label="加註「給付為隨機指派」")
    a1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92, fontsize=8.0, handlelength=2.0)

    a2.plot([], [], color=NAVY, lw=1.35, marker="o", ms=4.4, mfc=NAVY, label="Haiku")
    a2.plot([], [], color=BRICK, lw=1.35, marker="s", ms=4.4, mfc=BRICK, label="Sonnet")
    a2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92, fontsize=8.1, handlelength=1.8)
    a2.text(0.03, 0.70, "實線：原題\n虛線：加註說明", transform=a2.transAxes, ha="left", va="top",
            fontsize=7.8, color=INK2, linespacing=1.22)

    finish(fig, "fig6_dose_response",
           ["docs/experiments/dose_response.json", "docs/experiments/claims/dose-response.yaml"],
           out, "深藍為 Haiku、磚紅為 Sonnet；實線為原題、虛線為加註隨機指派說明。")


# ---------------------------------------------------------------- 圖 B-1：等效真人樣本數
SHORT = {
    "cci_2026_08": "消費者信心 2026-08", "cci_2026_09": "消費者信心 2026-09", "cci_2026_10": "消費者信心 2026-10",
    "digital_internet_2025": "個人上網率", "gender_attitudes_2026": "性別角色與同婚態度", "labor_job_satisfaction_2025": "勞工整體工作滿意度",
    "labor_retirement_age_2025": "已規劃退休年齡", "labor_retirement_plan_2025": "已規劃退休生活費",
    "mohw_elderly_family_support_2022": "55 歲以上提供家人經濟支援", "mohw_elderly_income_source_2022": "55 歲以上生活費主要來源",
    "mohw_elderly_insurance_2022": "55 歲以上商業保險", "mohw_elderly_living_cost_2022": "55 歲以上生活費是否足夠",
    "mohw_elderly_savings_2022": "55 歲以上儲蓄或財產", "nhis_health_2021": "自覺健康狀況", "party_id_2025": "政黨偏好",
    "sports_exercise_freq_2024": "每週運動次數", "sports_life_happiness_2024": "自覺生活快樂程度",
    "tfls_financial_literacy_2024": "金融商品了解與使用自信", "tfls_insurance_2024": "商業保險持有與保障", "tfls_savings_2024": "緊急籌款與支出負擔",
    "tongdu_2025": "統獨立場", "transport_commute_mode_2024": "通勤主要運具", "twnic_crypto_holding_2025": "持有加密貨幣",
    "twnic_mobile_payment_2025": "行動支付", "twnic_online_shopping_2025": "網路購物", "twnic_scam_victim_2025": "詐騙受害",
}
GROUP_STYLE = {
    "金融": (NAVY, "o"),
    "生活與社會": (TEAL, "s"),
    "政治": (OCHRE, "D"),
}


def figB1_equivalent_n():
    d = jload("survey_baselines.json")
    x3 = d["x3"]
    med = x3["overall"]["median_ci"]
    v = claim_value("survey-baselines-x3-equivalent-n", "24.5")
    assert f"{med['point']:.1f}" == "24.5" and v["ci"] == [f"{med['lo']:.1f}", f"{med['hi']:.1f}"], (med, v)
    groups = {it["id"]: it["group"] for it in d["items"]}
    rows = sorted(({"id": k, "label": SHORT[k], "n_star": p["n_star"], "censored": p["censored"], "group": groups[k],
                    "tvd_sim": p["tvd_sim"]} for k, p in x3["per_item"].items()), key=lambda q: (q["n_star"], q["label"]))
    assert len(rows) == 26

    fig, ax = plt.subplots(figsize=(W, 5.0))
    y = np.arange(len(rows))
    ax.grid(axis="x", color=GRID, lw=0.55, zorder=0)
    ax.axvspan(med["lo"], med["hi"], color=BRICK_SOFT, lw=0, zorder=0)
    ax.axvline(med["point"], color=BRICK, lw=1.2, zorder=1)
    ax.axvline(x3["threshold"], color=NAVY, lw=1.1, ls="--", zorder=1)

    for yy, q in zip(y, rows):
        col, mk = GROUP_STYLE[q["group"]]
        ax.plot([1, q["n_star"]], [yy, yy], color=SLATE_LIGHT, lw=0.75, zorder=1)
        ax.scatter(q["n_star"], yy, s=26, marker=mk, facecolor=col, edgecolor="white", linewidth=0.45, zorder=3)
        if q["censored"] == "lower":
            ax.text(q["n_star"] * 1.28, yy, "不到 1 位（截於 1）", va="center", fontsize=8.2, color=BRICK)

    ax.set_yticks(y, [q["label"] for q in rows], fontsize=8.9)
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1500)
    ax.set_ylim(-0.8, len(rows) + 1.35)
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("等效真人隨機抽樣樣本數（單位：位，對數軸）")
    top = len(rows) - 0.15
    ax.text(med["point"] * 0.90, top, f"中位數 {med['point']:.1f} 位", ha="right", va="bottom",
            fontsize=8.9, fontweight="bold", color=BRICK)
    ax.text(x3["threshold"] * 1.09, top, "模擬人數 300 位", ha="left", va="bottom",
            fontsize=8.9, fontweight="bold", color=NAVY)
    for g, (col, mk) in GROUP_STYLE.items():
        ax.scatter([], [], s=28, marker=mk, facecolor=col, edgecolor="white", linewidth=0.45,
                   label=f"{g}（{sum(q['group'] == g for q in rows)} 組）")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92,
              fontsize=8.6, handletextpad=0.35)
    finish(fig, "figB1_equivalent_n",
           ["docs/experiments/survey_baselines.json", "docs/experiments/claims/survey-baselines.yaml"],
           {"median": r(med["point"], 1), "median_ci": [r(med["lo"], 1), r(med["hi"], 1)], "threshold": x3["threshold"],
            "rows": [{**q, "tvd_sim": r(q["tvd_sim"])} for q in rows]},
           "26 組調查之等效真人樣本數，以領域分色並標示中位數 24.5 位與模擬上限 300 位之落差。")


# ---------------------------------------------------------------- 圖 B-2：模擬參數對交易頻率的影響
KNOB_ROWS = [
    (1, "未改設定的兩組對照", None),
    (2, "推理強度：high → medium", "extra:effort_medium"),
    (3, "推理強度：high → low", "extra:effort_low"),
    (4, "記憶：只給帳本 → 無記憶", "memory_none"),
    (5, "記憶：只給帳本 → 完整記憶", "memory_full"),
    (6, "提示加註「跟著直覺」", "extra:style_intuitive"),
    (7, "關閉社群討論區", "forum_off"),
    (8, "討論區開放全體 5 客群", "extra:forum_all"),
]


def figB2_knobs():
    d = jload("sim_knobs.json")
    rows_in, cells, extra = d["main"]["rows"], d["stage_b"]["cells"], d["stage_b_extra"]["cells"]
    thr = rows_in[1]["metrics"]["m1_pre"]["thr"] * 100
    base = rows_in[2]["metrics"]["m1_pre"]["base"] * 100

    def pp(m):
        return {"value": m["effect"] * 100, "lo": m["lo"] * 100, "hi": m["hi"] * 100}

    def chk(cid, show, v):
        c = claim_value(cid, show)
        assert f"{v['value']:+.1f}".replace("+0.0", "0.0") == c["show"] and c["ci"] == [f"{v['lo']:+.1f}", f"{v['hi']:+.1f}"], (cid, v, c)

    rows = []
    for k, label, cell in KNOB_ROWS:
        q = {"label": label, "first": pp(rows_in[k]["metrics"]["m1_pre"]), "second": None, "source": rows_in[k]["label"]}
        if cell:
            src = extra[cell[6:]] if cell.startswith("extra:") else cells[cell]
            q["second"] = pp(src["stage_b"]["m1_pre"])
            q["second_registered"] = not cell.startswith("extra:")
        rows.append(q)

    assert f"{thr:.0f}" == claim_value("invest-sim-knob-noise-row", "7")["show"]
    assert f"{base:.1f}" == claim_value("invest-sim-level-vs-real", "27.5")["show"]
    chk("invest-sim-knob-noise-row", "+6.4", rows[0]["first"])
    chk("invest-sim-knob-stage-a-candidates", "-8.9", rows[2]["first"])
    chk("invest-sim-knob-stage-a-candidates", "+11.8", rows[5]["first"])
    chk("invest-sim-knob-stage-a-candidates", "0.0", rows[7]["first"])
    chk("invest-sim-knob-memory-none", "+18.9", rows[3]["second"])
    chk("invest-sim-knob-memory-full", "-17.1", rows[4]["second"])
    chk("invest-sim-knob-forum-off-draw2", "+6.1", rows[6]["second"])

    fig, ax = plt.subplots(figsize=(W, 3.05))
    n = len(rows)
    ax.grid(axis="x", color=GRID, lw=0.55, zorder=0)
    ys = []
    for k, q in enumerate(rows):
        yy = n - 1 - k - (0.35 if k else 0)
        ys.append(yy)
        if k in (3, 4):
            ax.axhspan(yy - 0.44, yy + 0.44, color=NAVY_SOFT, alpha=0.88, lw=0, zorder=0)
            ax.plot([-32, -32], [yy - 0.36, yy + 0.36], color=NAVY, lw=2.6, solid_capstyle="butt", zorder=2, clip_on=False)
    ax.axvspan(-thr, thr, color=SAND, alpha=0.82, lw=0, zorder=0.5)
    ax.axvline(0, color=SLATE, lw=0.9, zorder=1)

    for k, (yy, q) in enumerate(zip(ys, rows)):
        for v, off, col, mk, fc in (
            (q["first"], 0.16 if q["second"] else 0, NAVY, "o", NAVY),
            (q["second"], -0.16, BRICK, "s", "white"),
        ):
            if v is None:
                continue
            ax.plot([v["lo"], v["hi"]], [yy + off, yy + off], color=col, lw=1.15, zorder=2)
            ax.scatter(v["value"], yy + off, s=26, facecolor=fc, edgecolor=col, marker=mk, linewidth=1.0, zorder=3)

    ax.axhline((ys[0] + ys[1]) / 2, color=GRID, lw=0.8, zorder=0)
    ax.set_yticks(ys, [q["label"] for q in rows], fontsize=9.1)
    for k, lbl in enumerate(ax.get_yticklabels()):
        if k in (3, 4):
            lbl.set_color(NAVY)
            lbl.set_fontweight("bold")
        else:
            lbl.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-32, 40)
    ax.set_ylim(min(ys) - 0.75, n + 0.18)
    ax.set_xticks([-30, -20, -10, 0, 10, 20, 30, 40], ["−30", "−20", "−10", "0", "+10", "+20", "+30", "+40"])
    ax.text(0, n - 0.02, "±7 個百分點雜訊門檻", ha="center", va="top", fontsize=8.2, color=OCHRE)
    ax.set_xlabel("崩盤前每週交易率相對於對照設定（27.5%）之差值（個百分點）")

    handles = [
        plt.Line2D([], [], ls="-", lw=1.15, marker="o", ms=5.0, color=NAVY, label="第一批 20 位人格"),
        plt.Line2D([], [], ls="-", lw=1.15, marker="s", ms=5.0, color=BRICK, mfc="white", mec=BRICK, label="換批 20 位人格"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
              framealpha=0.92, fontsize=8.6)
    finish(fig, "figB2_knobs",
           ["docs/experiments/sim_knobs.json", "docs/experiments/claims/invest-sim.yaml"],
           {"threshold_pp": r(thr, 1), "baseline_rate_pct": r(base, 1),
            "rows": [{"label": q["label"], "source": q["source"],
                      "first": {k: r(v, 2) for k, v in q["first"].items()},
                      "second": None if q["second"] is None else {k: r(v, 2) for k, v in q["second"].items()},
                      "second_in_preregistered_family": q.get("second_registered")} for q in rows]},
           "多日模擬參數消融森林圖：突顯兩組記憶設定於兩批不重疊人格均穩定跨出 ±7 個百分點門檻。")


# ---------------------------------------------------------------- 圖 D-1：建議混合系統架構
ADVICE_LANES = [
    ("路徑一：預測下週活躍與交易名單（主體先行導入）", [
        ("node", "每日持股、下單\n與同期行情", "real"), ("edge", ""),
        ("node", "統計模型\n每季重新校準", "proc"), ("edge", ""),
        ("node", "下週買賣\n預測機率", "data"), ("edge", ""),
        ("node", "語言模型\n有界微調", "llm"), ("edge", ""),
        ("node", "高潛力交易\n客戶名單", "data"),
    ]),
    ("路徑二：新方案與文案方向初篩（輔助小規模試跑）", [
        ("node", "新方案與文案\n態度題", "data"), ("edge", ""),
        ("node", "語言模型比較\n方案方向", "llm"), ("edge", ""),
        ("node", "少量真人\n樣本校正", "proc", "dashed"), ("edge", ""),
        ("node", "方案方向\n初步排序", "data"), ("edge", ""),
        ("node", "真人小樣本\n最終驗證", "proc"),
    ]),
]
ADVICE_STEPS = [
    [(0, "步驟 1"), (1, "步驟 2"), (3, "步驟 3（非盲測）")],
    [(1, "步驟 4"), (2, "步驟 5（未實測）")],
]
ADVICE_SIDE = "按客群類型詢問"
ADVICE_GATE = "步驟 7　上線與更換模型前把關：通過 4.3 節檢核與表 D-2 門檻；未過即退回調整"


def figD1_recommended():
    H = 3.05
    fig, ax = _flow_canvas(H)
    ys = [2.22, 1.15]
    lanes = []
    for (title, items), y, steps in zip(ADVICE_LANES, ys, ADVICE_STEPS):
        ax.plot([0.02, 0.02], [y + NODE_H + 0.22, y + NODE_H + 0.37], color=NAVY, lw=2.4, solid_capstyle="butt")
        ax.text(0.10, y + NODE_H + 0.22, title, ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=NAVY)
        pos = _lane(ax, y, items, W - 0.22)
        for k, lab in steps:
            ax.text(pos[k][0] + pos[k][1] / 2, y + NODE_H + 0.04, lab, ha="center", va="bottom",
                    fontsize=EDGE_FS, color=SLATE)
        lanes.append(pos)

    x4, w4 = lanes[1][1]
    w6 = _node_w(ADVICE_SIDE, "proc")
    y6 = ys[1] - 0.16 - 0.28
    _draw_node(ax, x4 + w4 / 2 - w6 / 2, y6, w6, 0.28, ADVICE_SIDE, "proc", dashed=True)
    ax.plot([x4 + w4 / 2] * 2, [y6 + 0.28, ys[1]], color=SLATE, lw=0.85, linestyle=(0, (3.5, 2.2)))
    ax.text(x4 + w4 / 2 + w6 / 2 + 0.08, y6 + 0.14, "步驟 6（文獻做法，未實測）", ha="left", va="center",
            fontsize=EDGE_FS, color=SLATE)

    gy, gh = 0.26, 0.31
    _draw_node(ax, 0, gy, W, gh, ADVICE_GATE, "gate")

    x_out = lanes[0][-1][0] + lanes[0][-1][1] - SKEW / 2
    x_side = W - 0.07
    y_mid = ys[0] + NODE_H / 2
    ax.plot([x_out, x_side, x_side], [y_mid, y_mid, gy + gh + 0.1], color=OCHRE, lw=0.95, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch((x_side, gy + gh + 0.12), (x_side, gy + gh), arrowstyle="-|>",
                                 mutation_scale=7.3, color=OCHRE, lw=0.95, shrinkA=0, shrinkB=0))
    xr = lanes[1][-1][0] + lanes[1][-1][1] / 2
    ax.add_patch(FancyArrowPatch((xr, ys[1]), (xr, gy + gh), arrowstyle="-|>",
                                 mutation_scale=7.3, color=OCHRE, lw=0.95, shrinkA=0, shrinkB=0))

    _draw_flow_legend(ax, 0.01, [
        ("真實行內資料", "real", False),
        ("語言模型步驟", "llm", False),
        ("統計或檢核步驟", "proc", False),
        ("文獻強化（未實測）", "proc", True),
        ("上線把關", "gate", False),
    ])
    finish(fig, "figD1_recommended", ["研究架構 4.2 節、表 D-1"],
           {"lanes": [{"title": t, "nodes": [i[1].replace("\n", "") for i in items if i[0] == "node"]} for t, items in ADVICE_LANES],
            "steps": ADVICE_STEPS, "side": ADVICE_SIDE, "gate": ADVICE_GATE},
           "建議銀行採行之雙路徑混合系統架構。")


# ---------------------------------------------------------------- 圖 C-1：多日投資 20 位代理人損益軌跡
E1_SOURCE_JSON = ROOT / "figures" / "appendix_e_pnl_source.json"
E1_SEGMENTS = [
    ("#2563eb", "年輕積極成長股", NAVY, "P0116"),
    ("#d97706", "中年穩健配息", OCHRE, "P0543"),
    ("#0f766e", "接近退休保守", TEAL, "P0152"),
    ("#7c3aed", "薪資族定期定額", PLUM, "P0109"),
    ("#be185d", "依賴社群的短線族", BRICK, "P0020"),
]


def _load_e1_series(json_path: Path) -> tuple[list[dict], list[float]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    curves, price_a = payload["curves"], payload["price_a"]
    assert len(curves) == 20 and sum(c["bold"] for c in curves) == 5 and len(price_a) == 120
    return curves, price_a


def figC1_pnl():
    curves, price_a = _load_e1_series(E1_SOURCE_JSON)
    seg_by_orig = {orig: (name, col, rep) for orig, name, col, rep in E1_SEGMENTS}
    bold_end = {seg_by_orig[c["orig_color"]][2]: c["values"][-1] for c in curves if c["bold"]}
    assert abs(bold_end["P0109"] - 1.64) < 0.02, bold_end["P0109"]
    assert abs(bold_end["P0152"] - (-0.65)) < 0.02, bold_end["P0152"]
    assert abs(bold_end["P0020"] - 3.04) < 0.02, bold_end["P0020"]
    assert abs(price_a[-1] - 98.85) < 0.05, price_a[-1]

    days = np.arange(1, 121)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(W * 0.92, 5.45), sharex=True,
        gridspec_kw={"height_ratios": [3.05, 1.0], "hspace": 0.12},
    )

    ax1.grid(axis="y", color=GRID, lw=0.55, zorder=0)
    ax1.axhline(0, color=SLATE, lw=0.8, zorder=1)
    ax1.axvline(61, color=INK, lw=1.0, ls="--", zorder=2)

    for c in curves:
        if not c["bold"]:
            _, col, _ = seg_by_orig[c["orig_color"]]
            ax1.plot(days, c["values"], color=col, lw=0.78, alpha=0.42, zorder=2)

    reps_for_label = []
    for c in curves:
        if c["bold"]:
            name, col, rep = seg_by_orig[c["orig_color"]]
            ax1.plot(days, c["values"], color=col, lw=2.0, alpha=0.96, zorder=4)
            reps_for_label.append((c["values"][-1], rep, col, name))

    reps_for_label.sort(key=lambda t: t[0])
    placed: list[tuple[float, str, str]] = []
    min_gap = 1.88
    for y_val, rep, col, _ in reps_for_label:
        y_pos = y_val
        if placed and y_pos - placed[-1][0] < min_gap:
            y_pos = placed[-1][0] + min_gap
        placed.append((y_pos, rep, col))
    for y_pos, rep, col in placed:
        ax1.text(121.6, y_pos, rep, va="center", ha="left", fontsize=8.4, fontweight="bold", color=col)

    ax1.set_ylim(-22.5, 19.5)
    ax1.set_yticks([-20, -15, -10, -5, 0, 5, 10, 15], ["−20", "−15", "−10", "−5", "0", "5", "10", "15"])
    ax1.set_ylabel("累計損益（占起始資產 %）")
    ax1.tick_params(axis="x", labelbottom=False)

    phases = [("多頭", 1, 35, True), ("盤整", 36, 60, False), ("急跌", 61, 75, True), ("反彈", 76, 120, False)]
    for pname, d0, d1, shaded in phases:
        if shaded:
            ax2.axvspan(d0, d1, color=SAND, alpha=0.72, lw=0, zorder=0)
        ax2.text((d0 + d1) / 2, 120.5, pname, ha="center", va="bottom", fontsize=8.3, color=INK2)
    ax2.grid(axis="y", color=GRID, lw=0.55, zorder=0)
    ax2.axvline(61, color=INK, lw=1.0, ls="--", zorder=2)
    ax2.plot(days, price_a, color=INK, lw=1.25, zorder=3)
    ax2.set_xlim(1, 132)
    ax2.set_xticks([1, 20, 40, 60, 80, 100, 120])
    ax2.set_ylim(80, 120)
    ax2.set_yticks([90, 100, 110])
    ax2.set_ylabel("標的 A 收盤價")
    ax2.set_xlabel("交易日（第 n 天）")

    handles = [plt.Line2D([], [], color=col, lw=2.0, label=name) for _, name, col, _ in E1_SEGMENTS]
    handles += [
        plt.Line2D([], [], color=INK, lw=2.0, label="粗線＝選出的 5 位"),
        plt.Line2D([], [], color=INK, lw=1.0, ls="--", label="虛線＝第 61 天（標的 A 單日跌幅最大）"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.995),
               ncol=3, frameon=False, fontsize=8.2, handlelength=1.8, handletextpad=0.45, columnspacing=1.0)
    fig.subplots_adjust(top=0.875, bottom=0.095, left=0.115, right=0.975)

    finish(fig, "figC1_pnl",
           ["figures/appendix_e_pnl_source.json（自主實驗紀錄生成）"],
           {"n_agents": len(curves), "n_days": 120, "worst_day": 61,
            "representatives_day120_pct": {rep: r(val, 2) for rep, val in sorted(bold_end.items())},
            "asset_a_day120": r(price_a[-1], 2)},
           "多日投資主實驗 20 位代理人累計損益與標的 A 收盤價。")


def main(argv: list[str] | None = None) -> int:
    global PNG_DIR, PNG_DPI
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--png-dir", default=None, help="同步輸出高解析 PNG 之資料夾（供預覽或 Word 內嵌）")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)
    PNG_DIR = Path(args.png_dir) if args.png_dir else None
    PNG_DPI = args.dpi

    fig1_system_agents()
    fig2_survey_items()
    fig3_change_scatter()
    fig4_disposition()
    fig5_info_ladder()
    fig6_dose_response()
    figB1_equivalent_n()
    figB2_knobs()
    figC1_pnl()
    figD1_recommended()

    (OUT / "data.json").write_text(json.dumps({"figures": DATA}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("寫入 data.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
