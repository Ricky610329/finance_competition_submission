"""FAR-Trans 探索：節慶與重點日期的事件研究（探索性，不是事先登錄的檢定）。
文件：docs/far-calendar.md。只 import 既有的 far_*.py，不修改它們；不呼叫 LLM、不連網。

    uv run --with pyarrow python scripts/experiments/far_calendar.py --part A                 # A：原始事件研究（不需要模型），約數分鐘
    uv run --with lightgbm --with scikit-learn --with pyarrow --with psutil python scripts/experiments/far_calendar.py --part B [--quick]   # B：模型有沒有漏掉日曆
    uv run python scripts/experiments/far_calendar.py --part svg                              # 只讀 docs/experiments/far_calendar.json 重畫主圖

單位是「週」（目標週，週一到週日），不是客戶：每個節慶在 2018–2021 只出現約 4 次，客戶 bootstrap 會得到很窄但沒意義的區間。
估計式：每個事件週 e 的 log( 結果(e) ÷ 鄰近對照週的平均 )；鄰近對照週 = 前後各 4 週內、乾淨（開市 5 天、不屬於任何節慶類、也不是節慶前後一週）且不屬於該類別的週。
推論：週的置換（從同一個乾淨週池抽同樣數量的假事件週，5,000 次）；多重比較：Benjamini–Hochberg，FDR 10%。
硬性範圍：目標週結束日 ≤ 2021-12-31；不含 DH 客戶；不含 2018-01-02 期初載入所在的第 0 週（目標週編號從 1 起）。所有彙總都經 assert_scope。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_horizon as fh  # noqa: E402
import far_joint as fj  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_calendar.json"
OUT_DIR = ROOT / "outputs" / "far_calendar"
FIG_DIR = ROOT / "docs" / "far-calendar"
START = fp.Config().start  # 2018-01-01（週一）= 第 0 週的週一
CUTOFF = pd.Timestamp("2021-12-31")  # 目標週結束日（週日）不得晚於這一天
COVID = (pd.Timestamp("2020-02-24"), pd.Timestamp("2020-04-30"))  # 敏感度：與這段重疊的週整週拿掉
WINDOW = 4  # 鄰近對照週：前後各 4 週
MIN_CONTROLS = 2  # 事件週至少要有這麼多個對照週，否則這週丟掉並計數（不放寬視窗）
MIN_WEEKS = 4  # 類別的週數 < 4 → 「週數太少」，不判定、不進 BH
MIN_BASE = 30  # A：條件型結果每週至少這麼多列（有交易／有買進／有賣出）才算
B_MIN_BASE = 20  # B：每週每個階段至少這麼多列
REPS = 5000
SEED = 20261121
FDR = 0.10
CAND_WINDOW = 13  # S3 候選集的回看週數（far_joint.N_BACK）；目標週 ≤ 13 時視窗不完整，OTHER 比例不算
EXTRA_CLOSE_RATIO, EXTRA_CLOSE_HALF, EXTRA_CLOSE_MIN_MEDIAN = 0.10, 10, 20.0  # 資料推定休市日的規則（文件第 4 節）

# 結果（欄）：代號、短標籤、估計型態（ratio：log(e ÷ 對照平均)；diff：e − 對照平均，用於本身已是 log 的量）
OUTCOMES: list[tuple[str, str, str]] = [
    ("trade_rate", "交易率", "ratio"), ("per_day", "每日交易率", "ratio"),
    ("only_buy", "只買", "ratio"), ("only_sell", "只賣", "ratio"), ("both", "都有", "ratio"),
    ("net_buy", "買進占比", "ratio"), ("med_log_buy", "買進金額", "diff"),
    ("cat_stock", "買股票", "ratio"), ("cat_fund", "買基金", "ratio"), ("cat_bond", "買債券", "ratio"),
    ("sell_all", "全部賣出", "ratio"), ("other_share", "OTHER", "ratio"),
]
OUT_CODES = [o[0] for o in OUTCOMES]
OUT_KINDS = np.array([o[2] for o in OUTCOMES])

FESTIVALS = ("聖週", "復活節後一週", "聖誕到新年", "8/15 週", "清潔星期一週", "國慶週", "5/1 週")
CAT_GROUPS: list[tuple[str, list[str]]] = [
    ("開市日數", ["開市 4 天", "開市 ≤3 天"]),
    ("節慶週", [*FESTIVALS, "任一節慶週"]),
    ("節慶前後", ["節慶前一週", "節慶後一週"]),
    ("日期位置", ["月初第一週", "月底週", "季底週", "12 月最後兩週", "1 月前兩週", "8 月"]),
]
REFERENCE_CAT = "開市 5 天"  # 只列週數，不估計（對照週本來就是 5 天）
CATS = [c for _, cs in CAT_GROUPS for c in cs]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 範圍防護：所有彙總都過這一關
# ---------------------------------------------------------------------------------------------


def last_target_week(cutoff: pd.Timestamp = CUTOFF) -> int:
    """目標週結束日（週日）≤ cutoff 的最後一週編號（2021-12-31 → 207，即 2021-12-20 起的那一週）。"""
    return int(fp.last_full_week(cutoff, START))


def scope_mask(is_dh: np.ndarray, tw: np.ndarray, cutoff: pd.Timestamp = CUTOFF) -> np.ndarray:
    """可以用的列：不是 DH、目標週 ≥ 1（第 0 週含 2018-01-02 期初載入）、目標週結束日 ≤ cutoff。"""
    tw = np.asarray(tw, np.int64)
    return (~np.asarray(is_dh, bool)) & (tw >= 1) & (tw <= last_target_week(cutoff))


def assert_scope(is_dh: np.ndarray, tw: np.ndarray, what: str = "", cutoff: pd.Timestamp = CUTOFF) -> None:
    """彙總前的斷言：不得含 DH、期初載入週（第 0 週）、目標週結束日晚於 cutoff（2022 年）的列。"""
    is_dh, tw = np.asarray(is_dh, bool), np.asarray(tw, np.int64)
    if len(tw) == 0:
        return
    if is_dh.any():
        raise AssertionError(f"範圍錯誤：{what} 含 DH 客戶的列")
    if tw.min() < 1:
        raise AssertionError(f"範圍錯誤：{what} 含 2018-01-02 期初載入所在的第 0 週")
    if tw.max() > last_target_week(cutoff):
        raise AssertionError(f"範圍錯誤：{what} 含目標週結束日晚於 {cutoff.date()} 的列（2022 年不得碰）")


# ---------------------------------------------------------------------------------------------
# 日曆：休市日、開市日數、節慶與日期位置的週分類（依目標週，可重疊）
# ---------------------------------------------------------------------------------------------


def week_of_date(d: date | pd.Timestamp) -> int:
    return int((pd.Timestamp(d) - START).days // 7)


def week_monday(w: int) -> pd.Timestamp:
    return START + pd.Timedelta(days=7 * int(w))


def calendar_closed(years) -> set[date]:
    """far_horizon.greek_holidays（近似的國定假日）落在平日的日子。重用，不重寫。"""
    return {d for d in fh.greek_holidays(years) if d.weekday() < 5}


def infer_extra_closures(day_counts: pd.Series, cal_closed: set[date], half: int = EXTRA_CLOSE_HALF, ratio: float = EXTRA_CLOSE_RATIO,
                         min_median: float = EXTRA_CLOSE_MIN_MEDIAN) -> list[date]:
    """資料推定休市日：日曆沒列為休市、但當天（非 DH）交易筆數 ≤ ratio × 前後各 half 個「日曆開市平日」的中位數，且中位數 ≥ min_median。
    day_counts：index = 平日的 Timestamp，值 = 筆數（沒有交易的日子要補 0）。"""
    idx = [d for d in day_counts.index if d.date() not in cal_closed]
    vals = day_counts.reindex(idx).to_numpy(float)
    out = []
    for i, d in enumerate(idx):
        nb = np.r_[vals[max(0, i - half):i], vals[i + 1:i + 1 + half]]
        if len(nb) == 0:
            continue
        med = float(np.median(nb))
        if med >= min_median and vals[i] <= ratio * med:
            out.append(d.date())
    return out


def open_days_per_week(n_weeks: int, closed: set[date]) -> np.ndarray:
    """每週（編號 0..n_weeks−1）週一到週五的開市日數 = 5 − 該週休市的平日數。"""
    out = np.full(n_weeks, 5, np.int64)
    for d in closed:
        w = week_of_date(d)
        if 0 <= w < n_weeks and pd.Timestamp(d).weekday() < 5:
            out[w] -= 1
    return out


def festival_week_sets(years) -> dict[str, set[int]]:
    """節慶類別 → 週編號集合（含該日的那一週，週一到週日；固定日期不論落在週幾）。"""
    from dateutil.easter import EASTER_ORTHODOX, easter

    s: dict[str, set[int]] = {k: set() for k in FESTIVALS}
    for y in years:
        e = easter(y, EASTER_ORTHODOX)
        s["聖週"].add(week_of_date(e - timedelta(days=2)))  # 耶穌受難日
        s["復活節後一週"].add(week_of_date(e + timedelta(days=1)))  # 復活節星期一
        s["清潔星期一週"].add(week_of_date(e - timedelta(days=48)))
        s["聖誕到新年"].update({week_of_date(date(y, 12, 25)), week_of_date(date(y, 1, 1))})
        s["8/15 週"].add(week_of_date(date(y, 8, 15)))
        s["國慶週"].update({week_of_date(date(y, 3, 25)), week_of_date(date(y, 10, 28))})
        s["5/1 週"].add(week_of_date(date(y, 5, 1)))
    return s


@dataclass
class Calendar:
    n_weeks: int
    open_days: np.ndarray  # (n_weeks,)
    masks: dict[str, np.ndarray]  # 類別 → 布林 (n_weeks,)；含 REFERENCE_CAT
    festival_any: np.ndarray
    pre: np.ndarray
    post: np.ndarray
    base_clean: np.ndarray  # 開市 5 天、不屬於任何節慶類（對照週的底池；各類別另外再扣掉自己的週）。節慶前後一週在這裡「可以」當對照（依字面）
    base_strict: np.ndarray  # 敏感度：再扣掉節慶前後一週


def build_calendar(n_weeks: int, closed: set[date], years=range(2017, 2024)) -> Calendar:
    """n_weeks：週編號 0..n_weeks−1 的長度。closed：休市的平日（日曆 + 資料推定）。"""
    w = np.arange(n_weeks)
    od = open_days_per_week(n_weeks, closed)
    fest = festival_week_sets(years)
    masks: dict[str, np.ndarray] = {}

    def from_set(s: set[int]) -> np.ndarray:
        m = np.zeros(n_weeks, bool)
        for x in s:
            if 0 <= x < n_weeks:
                m[x] = True
        return m

    for k in FESTIVALS:
        masks[k] = from_set(fest[k])
    any_f = np.zeros(n_weeks, bool)
    for k in FESTIVALS:
        any_f |= masks[k]
    masks["任一節慶週"] = any_f.copy()
    pre = np.r_[any_f[1:], False] & ~any_f  # 下一週是節慶週
    post = np.r_[False, any_f[:-1]] & ~any_f  # 上一週是節慶週
    masks["節慶前一週"], masks["節慶後一週"] = pre, post
    masks["開市 4 天"], masks["開市 ≤3 天"], masks[REFERENCE_CAT] = od == 4, od <= 3, od == 5
    mon = [week_monday(int(x)) for x in w]
    masks["月初第一週"] = np.array([m.day <= 7 for m in mon])
    me, qe, d12, j12 = set(), set(), set(), set()
    for y in years:
        for mth in range(1, 13):
            last = (pd.Timestamp(y, mth, 1) + pd.offsets.MonthEnd(0)).date()
            me.add(week_of_date(last))
            if mth in (3, 6, 9, 12):
                qe.add(week_of_date(last))
        wd = week_of_date(date(y, 12, 31))
        d12.update({wd - 1, wd})
        wj = week_of_date(date(y, 1, 1))
        j12.update({wj, wj + 1})
    masks["月底週"], masks["季底週"], masks["12 月最後兩週"], masks["1 月前兩週"] = from_set(me), from_set(qe), from_set(d12), from_set(j12)
    masks["8 月"] = np.array([(m + pd.Timedelta(days=3)).month == 8 for m in mon])  # 週四所在的月（與 far_horizon.calendar_table 同一個規則）
    base_clean = (od == 5) & ~any_f
    return Calendar(n_weeks, od, masks, any_f, pre, post, base_clean, base_clean & ~pre & ~post)


def covid_weeks(n_weeks: int) -> np.ndarray:
    """與 COVID 區間有任何一天重疊的週（週一到週日）。"""
    out = np.zeros(n_weeks, bool)
    for wk in range(n_weeks):
        a = week_monday(wk)
        out[wk] = (a <= COVID[1]) and (a + pd.Timedelta(days=6) >= COVID[0])
    return out


# ---------------------------------------------------------------------------------------------
# 估計式：事件週 vs 鄰近對照週；週置換；BH
# ---------------------------------------------------------------------------------------------


def neighbor_mean(Y: np.ndarray, ctrl: np.ndarray, group: np.ndarray | None = None, k: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """每一週前後各 k 週（不含自己）內、ctrl 為真且 Y 有限的週的平均與個數。Y (W, K)；group (W,)：只用同一組的週（B：同一折）。"""
    W = Y.shape[0]
    num = np.zeros_like(Y, dtype=float)
    cnt = np.zeros(Y.shape, dtype=np.int64)
    good = np.isfinite(Y) & ctrl[:, None]
    Yz = np.where(good, Y, 0.0)
    for d in list(range(-k, 0)) + list(range(1, k + 1)):
        src = np.arange(W) + d
        ok = (src >= 0) & (src < W)
        src_c = np.clip(src, 0, W - 1)
        g = good[src_c] & ok[:, None]
        if group is not None:
            g &= (group[src_c] == group)[:, None]
        num += np.where(g, Yz[src_c], 0.0)
        cnt += g
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    return mean, cnt


def log_ratios(Y: np.ndarray, kinds: np.ndarray, ctrl: np.ndarray, group: np.ndarray | None = None, k: int = WINDOW, min_controls: int = MIN_CONTROLS) -> np.ndarray:
    """(W, K) 每週的效果量：ratio → log(Y ÷ 對照平均)，diff → Y − 對照平均。無法定義（對照太少、Y 或對照平均 ≤ 0 的 ratio）→ NaN（丟掉並計數，不截尾）。"""
    m, c = neighbor_mean(Y, ctrl, group, k)
    ok = np.isfinite(Y) & (c >= min_controls)
    ratio = (kinds == "ratio")[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.where(ratio, np.log(Y / m), Y - m)
    lr = np.where(ok & np.where(ratio, (Y > 0) & (m > 0), True), lr, np.nan)
    return lr


def effect_pct(mean_log: float) -> float:
    return float(math.expm1(mean_log) * 100.0)


def runs_of(weeks: np.ndarray) -> list[tuple[int, int]]:
    """遞增的週編號 → 連續的段 (起點, 長度)。"""
    weeks = np.asarray(weeks, np.int64)
    if len(weeks) == 0:
        return []
    cut = np.flatnonzero(np.diff(weeks) != 1) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(weeks)]
    return [(int(weeks[a]), int(b - a)) for a, b in zip(starts, ends)]


def block_null(lr: np.ndarray, ev_weeks: np.ndarray, usable: np.ndarray, reps: int, rng: np.random.Generator, max_redraw: int = 20) -> np.ndarray | None:
    """保留連續段結構的虛無：事件週在 ev_weeks 裡分成幾段（例如 8 月每年一段 4–5 週），假事件週也抽「同樣長度的連續段」，起點隨機、段與段不重疊，
    每一週都必須是 usable（乾淨、有限值）。單週的類別等於簡單抽樣。回傳 reps 個平均；某個長度的可用起點不夠就回傳 None。"""
    runs = runs_of(ev_weeks)
    W = len(lr)
    cs = np.r_[0, np.cumsum(usable.astype(int))]
    lens = sorted({l for _, l in runs})
    starts = {}
    for l in lens:
        st = np.flatnonzero(cs[l:] - cs[:-l] == l) if l <= W else np.zeros(0, int)
        starts[l] = st[st + l <= W]
    picks: list[np.ndarray] = []
    wk_cols: list[np.ndarray] = []
    for l in lens:
        r = sum(1 for _, x in runs if x == l)
        if len(starts[l]) < r:
            return None
        pk = np.argsort(rng.random((reps, len(starts[l]))), axis=1)[:, :r]
        picks.append(starts[l][pk])
        wk_cols.extend(starts[l][pk][:, i:i + 1] + np.arange(l)[None, :] for i in range(r))
    wk = np.concatenate(wk_cols, axis=1)  # (reps, 事件週總數)
    for _ in range(max_redraw):  # 段與段重疊的重抽（極少）
        sw = np.sort(wk, axis=1)
        bad = (np.diff(sw, axis=1) == 0).any(axis=1)
        if not bad.any():
            break
        nb = int(bad.sum())
        cols = []
        for l in lens:
            r = sum(1 for _, x in runs if x == l)
            pk = np.argsort(rng.random((nb, len(starts[l]))), axis=1)[:, :r]
            cols.extend(starts[l][pk][:, i:i + 1] + np.arange(l)[None, :] for i in range(r))
        wk[bad] = np.concatenate(cols, axis=1)
    sw = np.sort(wk, axis=1)
    ok = ~(np.diff(sw, axis=1) == 0).any(axis=1)
    return lr[wk[ok]].mean(axis=1)


def perm_test(lr: np.ndarray, ev: np.ndarray, pool: np.ndarray, reps: int, rng: np.random.Generator) -> dict[str, Any]:
    """lr：一個結果的每週效果量 (W,)；ev：事件週；pool：假事件週池（乾淨、不屬於該類別）。
    統計量 = 事件週效果量的平均。兩種虛無：
    （1）週置換（登錄的做法）：從池中隨機抽同樣數量（有限值）的週；（2）區塊置換：保留事件週的連續段長度（見 block_null）。
    雙尾 p = (1 + #{|虛無| ≥ |觀測|}) ÷ (1 + 有效重複數)。"""
    fin = np.isfinite(lr)
    e = lr[ev & fin]
    pv = lr[pool & fin]
    out: dict[str, Any] = {"n_valid": int(len(e)), "pool": int(len(pv))}
    if len(e) < 2 or len(pv) < len(e) + 1:
        return {**out, "status": "undefined"}
    stat = float(e.mean())
    k = len(e)
    draws = np.argsort(rng.random((reps, len(pv))), axis=1)[:, :k]
    null = pv[draws].mean(axis=1)
    p = (1 + int((np.abs(null) >= abs(stat) - 1e-12).sum())) / (1 + reps)
    lo, hi = np.percentile(null, [2.5, 97.5])
    res = {**out, "status": "ok", "effect_pct": effect_pct(stat), "band_lo_pct": effect_pct(float(lo)), "band_hi_pct": effect_pct(float(hi)), "p": float(p), "mean_log": stat, "n_runs": len(runs_of(np.flatnonzero(ev & fin)))}
    nb = block_null(lr, np.flatnonzero(ev & fin), pool & fin, reps, rng)
    if nb is None or len(nb) < reps // 2:
        res.update(p_block=None, block_lo_pct=None, block_hi_pct=None)
    else:
        lo2, hi2 = np.percentile(nb, [2.5, 97.5])
        res.update(p_block=float((1 + int((np.abs(nb) >= abs(stat) - 1e-12).sum())) / (1 + len(nb))), block_lo_pct=effect_pct(float(lo2)), block_hi_pct=effect_pct(float(hi2)))
    return res


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg 調整後的 q 值（單調）。"""
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p.copy()
    o = np.argsort(p)
    q = p[o] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


def bh_pass(p: np.ndarray, fdr: float = FDR) -> np.ndarray:
    return bh_adjust(p) <= fdr


def run_matrix(Y: np.ndarray, kinds: np.ndarray, cal: Calendar, eligible: np.ndarray, group: np.ndarray | None = None, reps: int = REPS, seed: int = SEED, tag: int = 0,
               cats: list[str] | None = None, min_weeks: int = MIN_WEEKS, fdr: float = FDR, base: np.ndarray | None = None) -> dict[str, dict[int, dict[str, Any]]]:
    """類別 × 結果的全部格子。eligible：可用的週（範圍內、資料存在）。回傳 cells[類別][結果欄號]，BH 在所有可判定的格子上做一次。"""
    cats = cats if cats is not None else CATS
    base = cal.base_clean if base is None else base
    W, K = Y.shape
    Yz = np.where(eligible[:, None], Y, np.nan)
    cells: dict[str, dict[int, dict[str, Any]]] = {}
    for ci, c in enumerate(cats):
        m = cal.masks[c] & eligible
        n_weeks = int(m.sum())
        ctrl = base & ~cal.masks[c] & eligible
        lr = log_ratios(Yz, kinds, ctrl, group)
        cells[c] = {}
        for j in range(K):
            cell: dict[str, Any] = {"n_weeks": n_weeks}
            if n_weeks < min_weeks:  # 週數太少：不判定（沒有 p、q、FDR），但仍給效果與有效事件週，只看方向
                e = lr[m, j]
                e = e[np.isfinite(e)]
                cell.update(status="too_few", n_valid=int(len(e)))
                if len(e):
                    cell["effect_pct"] = effect_pct(float(e.mean()))
            else:
                rng = np.random.default_rng([seed, tag, ci, j])
                cell.update(perm_test(lr[:, j], m, ctrl, reps, rng))
                cell["n_dropped"] = int(n_weeks - cell["n_valid"])
            cells[c][j] = cell
    judged = [(c, j) for c in cats for j in range(K) if cells[c][j]["status"] == "ok"]
    if judged:
        p = np.array([cells[c][j]["p"] for c, j in judged])
        q = bh_adjust(p)
        pb = np.array([cells[c][j]["p"] if cells[c][j].get("p_block") is None else cells[c][j]["p_block"] for c, j in judged])  # 區塊置換不可用的格子沿用週置換的 p
        qb = bh_adjust(pb)
        for (c, j), qq, qq2, pp2 in zip(judged, q, qb, pb):
            cell = cells[c][j]
            cell["q"], cell["q_block"] = float(qq), float(qq2)
            cell["fdr_pass"], cell["fdr_pass_block"] = bool(qq <= fdr), bool(qq2 <= fdr)
            cell["fdr_both"] = bool(qq <= fdr and qq2 <= fdr)
            cell["p_block_used"] = float(pp2)
    for c in cats:
        for j in range(K):
            cells[c][j].setdefault("fdr_pass", False)
            cells[c][j].setdefault("fdr_pass_block", False)
            cells[c][j].setdefault("fdr_both", False)
    return cells


def sens_label(main: dict[str, Any], sens: dict[str, Any]) -> str:
    """敏感度的結論有沒有變：兩邊都可判定時，符號與 FDR 通過與否都相同才算「沒變」。"""
    if main.get("status") != "ok" or sens.get("status") != "ok":
        return "不可比"
    same = (np.sign(main["effect_pct"]) == np.sign(sens["effect_pct"])) and (main["fdr_both"] == sens["fdr_both"])
    return "沒變" if same else "變了"


# ---------------------------------------------------------------------------------------------
# 每週的結果（A：原始交易；單位 = 目標週）
# ---------------------------------------------------------------------------------------------


def weekly_outcomes(rows: dict[str, np.ndarray], open_days: np.ndarray, n_weeks: int, min_base: int = MIN_BASE) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """rows（面板列，已排除 DH 與範圍外）→ Y (n_weeks, 12) 與各週的分母。
    必要的鍵：is_dh、tw（目標週）、y_trade、y_class（−1 = 沒交易、0 只買、1 只賣、2 都有）、buy_amt、sell_amt、buy_cat（−1 沒買進，0 股票 1 基金 2 債券）、
    buy_other（−1 不適用／無法定義，0 在候選集，1 OTHER）、s6（−1 不適用，0/1/2；2 = 全部賣出）。條件型的結果在分母 < min_base 時為 NaN。"""
    tw = np.asarray(rows["tw"], np.int64)
    assert_scope(rows["is_dh"], tw, "weekly_outcomes 的輸入")
    bc = lambda m: np.bincount(tw[m], minlength=n_weeks).astype(float)[:n_weeks]  # noqa: E731
    allr = np.ones(len(tw), bool)
    N, T = bc(allr), bc(rows["y_trade"] == 1)
    yc = rows["y_class"]
    n_b, n_s, n_both = bc(yc == 0), bc(yc == 1), bc(yc == 2)
    has_buy = rows["buy_cat"] >= 0
    Bn = bc(has_buy)
    amt_b = np.bincount(tw, weights=np.nan_to_num(rows["buy_amt"]), minlength=n_weeks)[:n_weeks]
    amt_s = np.bincount(tw, weights=np.nan_to_num(rows["sell_amt"]), minlength=n_weeks)[:n_weeks]
    S6n = bc(rows["s6"] >= 0)
    S6all = bc(rows["s6"] == 2)
    oth_ok = rows["buy_other"] >= 0
    On = bc(oth_ok)
    Oth = bc(rows["buy_other"] == 1)
    med = np.full(n_weeks, np.nan)
    if has_buy.any():
        d = pd.DataFrame({"w": tw[has_buy], "l": np.log(rows["buy_amt"][has_buy])})
        g = d.groupby("w")["l"].median()
        med[g.index.to_numpy()] = g.to_numpy()
    cat_n = [bc(rows["buy_cat"] == c) for c in range(3)]
    Y = np.full((n_weeks, len(OUTCOMES)), np.nan)

    def div(a: np.ndarray, b: np.ndarray, ok: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ok, a / np.where(b > 0, b, np.nan), np.nan)

    pr = div(T, N, N >= 1)
    Y[:, 0] = pr
    Y[:, 1] = div(pr, open_days.astype(float), open_days >= 1)
    okT = T >= min_base
    Y[:, 2], Y[:, 3], Y[:, 4] = div(n_b, T, okT), div(n_s, T, okT), div(n_both, T, okT)
    Y[:, 5] = div(amt_b, amt_b + amt_s, okT & (amt_b + amt_s > 0))
    okB = Bn >= min_base
    Y[:, 6] = np.where(okB, med, np.nan)
    for c in range(3):
        Y[:, 7 + c] = div(cat_n[c], Bn, okB)
    Y[:, 10] = div(S6all, S6n, S6n >= min_base)
    Y[:, 11] = div(Oth, On, On >= min_base)
    Y[0, :] = np.nan  # 第 0 週永遠不是目標週
    counts = {"N": N, "T": T, "buy_rows": Bn, "s6_rows": S6n, "other_rows": On}
    return Y, counts


# ---------------------------------------------------------------------------------------------
# A：資料載入（輕量；不建 JointData）
# ---------------------------------------------------------------------------------------------


def load_panel_slim(pdir: Path) -> pd.DataFrame:
    """面板的必要欄位；列順序與 far_horizon.load_panel 完全相同（BASE 快取的 rows 才對得上）。"""
    panel = pd.read_parquet(pdir / "panel.parquet", columns=["cid", "week", "cluster", "y_trade", "y_class"])
    if not (panel["cid"].is_monotonic_increasing and (panel.groupby("cid")["week"].diff().dropna() == 1).all()):
        panel = panel.sort_values(["cid", "week"]).reset_index(drop=True)
    return panel


def side_totals(tx: pd.DataFrame, customers: pd.DataFrame, cfg: fp.Config, p_cid: np.ndarray, p_week: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    """與面板列對齊的目標週買進總金額、賣出總金額（totalValue 加總；不含期初載入）。"""
    t = tx[tx["customerID"].isin(customers["customerID"])].copy()
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    t = t[t["date"] != cfg.open_date]
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    cid = cmap[t["customerID"]].to_numpy().astype(np.int64)
    wk = fp.week_of(t["date"], cfg.start).astype(np.int64)
    side = (t["transactionType"] == "Buy").to_numpy()
    val = t["totalValue"].to_numpy(np.float64)
    rowkey = cid * W + (wk - 1)
    pkey = p_cid.astype(np.int64) * W + p_week.astype(np.int64)
    n = len(pkey)
    out = []
    for is_buy in (True, False):
        m = side == is_buy
        s = pd.Series(val[m]).groupby(rowkey[m]).sum()
        uk, tot = s.index.to_numpy(np.int64), s.to_numpy()
        pos = np.minimum(np.searchsorted(pkey, uk), n - 1)
        hit = pkey[pos] == uk
        a = np.zeros(n)
        a[pos[hit]] = tot[hit]
        out.append(a)
    return out[0], out[1]


def day_counts_nondh(tx: pd.DataFrame, customers: pd.DataFrame, is_dh_by_cid: np.ndarray, cfg: fp.Config, last_day: pd.Timestamp = CUTOFF) -> pd.Series:
    """平日（第 1 週週一起到 last_day）的交易筆數，只算非 DH 客戶、不含期初載入。沒有交易的平日補 0。"""
    t = tx[tx["customerID"].isin(customers["customerID"])]
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    cid = cmap[t["customerID"]].to_numpy().astype(np.int64)
    d = pd.to_datetime(t["date"]).dt.normalize()
    keep = (~is_dh_by_cid[cid]) & (d != cfg.open_date) & (d <= last_day) & (d >= week_monday(1))
    s = d[keep.to_numpy()].value_counts()
    days = pd.date_range(week_monday(1), last_day, freq="B")
    return s.reindex(days).fillna(0).astype(int)


def price_missing_weekdays(cp: pd.DataFrame, days: pd.DatetimeIndex) -> set[date]:
    """close_prices（load_raw 後日期欄叫 date）裡整天沒有任何收盤價的平日。"""
    have = set(pd.to_datetime(cp["date"]).dt.normalize())
    return {d.date() for d in days if d not in have}


def price_carry_forward_share(cp: pd.DataFrame, days: pd.DatetimeIndex, holidays: set[date]) -> dict[str, float]:
    """逐平日：收盤價等於前一平日的資產占比。假日若是沿用前一天的價格，這個占比會接近 1；實際上假日與一般日差不多（價格檔不分休市日）。"""
    d = cp.assign(d=pd.to_datetime(cp["date"]).dt.normalize())
    d = d[(d["d"] >= days[0] - pd.Timedelta(days=7)) & (d["d"] <= days[-1])]
    pv = d.pivot_table(index="d", columns="ISIN", values="closePrice")
    same = (pv.diff().abs() < 1e-12).sum(axis=1) / pv.diff().notna().sum(axis=1)
    same = same[same.index.isin(days)]
    ish = np.array([x.date() in holidays for x in same.index])
    return {"holiday_mean": float(same[ish].mean()), "normal_mean": float(same[~ish].mean()), "holiday_max": float(same[ish].max()), "normal_max": float(same[~ish].max()), "n_holiday": int(ish.sum())}


def closure_report(days: pd.DatetimeIndex, cal_closed: set[date], px_missing: set[date], extra: list[date], counts: pd.Series, carry: dict[str, float]) -> dict[str, Any]:
    ds = [d.date() for d in days]
    cal = np.array([d in cal_closed for d in ds])
    px = np.array([d in px_missing for d in ds])
    final = np.array([(d in cal_closed) or (d in set(extra)) for d in ds])
    zero = np.array([counts.get(pd.Timestamp(d), 0) == 0 for d in ds])

    def agree(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        return {"both_closed": int((a & b).sum()), "only_first": int((a & ~b).sum()), "only_second": int((~a & b).sum()), "neither": int((~a & ~b).sum()), "agree_rate": float((a == b).mean())}

    return {
        "weekdays": len(ds), "calendar_closed": int(cal.sum()), "price_missing": int(px.sum()), "data_inferred_extra": [str(d) for d in extra], "final_closed": int(final.sum()),
        "price_vs_calendar": agree(px, cal), "zero_trade_vs_calendar": agree(zero, cal), "final_vs_calendar": agree(final, cal),
        "price_carry_forward_share": carry,
        "zero_trade_weekdays_not_in_calendar": [str(d) for d, z, c in zip(ds, zero, cal) if z and not c],
        "calendar_closed_with_trades": [{"date": str(d), "n": int(counts.get(pd.Timestamp(d), 0))} for d, c in zip(ds, cal) if c and counts.get(pd.Timestamp(d), 0) > 0],
    }


@dataclass
class RowsA:
    rows: dict[str, np.ndarray]  # 已過範圍篩選
    closed: set[date]
    closure: dict[str, Any]
    n_rows_total: int
    check: dict[str, Any]


def build_rows_a(pdir: Path, raw_dir: Path = fp.RAW_DIR) -> RowsA:
    cfg = fp.Config()
    t0 = time.time()
    panel = load_panel_slim(pdir)
    customers = pd.read_parquet(pdir / "customers.parquet")
    pos = pd.read_parquet(pdir / "positions.parquet")
    tx, _ci, ai, cp = fp.load_raw(raw_dir)
    ctx = fn.make_ctx(panel, customers, pos, tx, ai, cp, cfg)  # 只用到 isins、cat_of、價格、DH、事件
    cid, week = panel["cid"].to_numpy().astype(np.int64), panel["week"].to_numpy().astype(np.int64)
    tw = week + 1
    is_dh = ctx.is_dh[cid]
    out = fj.build_outcomes(tx, customers, ctx.isins, ctx.cat_of, cfg, cid, week)
    cls = np.where(out.has_buy & ~out.has_sell, 0, np.where(~out.has_buy & out.has_sell, 1, np.where(out.has_buy & out.has_sell, 2, -1)))
    if not (np.array_equal(cls, panel["y_class"].to_numpy().astype(int)) and np.array_equal(out.has_buy | out.has_sell, panel["y_trade"].to_numpy() == 1)):
        raise AssertionError("抽出的買賣旗標與面板的 y_trade／y_class 不一致")
    buy_amt, sell_amt = side_totals(tx, customers, cfg, cid, week, ctx.W)
    if not np.allclose(buy_amt, out.buy_amt, rtol=1e-9, atol=1e-6):
        raise AssertionError("自己彙總的買進金額與 build_outcomes 不一致")
    H = fj.Holdings(pos, ctx.W, ctx.n_assets)
    prim_pos = np.full(len(cid), -1, np.int64)
    sr = np.flatnonzero(out.has_sell)
    prim_pos[sr] = H.find(cid[sr], week[sr], out.sell_prim[sr])
    s6 = np.full(len(cid), -1, np.int8)
    ok = prim_pos >= 0
    s6[ok] = fj.fraction_bin(out.sell_units[ok], H.units[prim_pos[ok]])
    # 候選集：非 DH 事件的 AssetTables（與 P1 同一個做法）
    ev = ctx.ev
    tabs = fn.AssetTables(ev[~ctx.is_dh[ev["cid"].to_numpy()]], ctx.n_assets, ctx.W)
    cm = tabs.candidate_matrix(fj.N_BACK, ctx.price)
    buy_cat = np.where(out.has_buy, ctx.cat_of[np.maximum(out.buy_prim, 0)], -1).astype(np.int8)
    in_cand = np.zeros(len(cid), bool)
    in_cand[out.has_buy] = cm[out.buy_prim[out.has_buy], week[out.has_buy]]
    buy_other = np.where(out.has_buy & (tw >= CAND_WINDOW + 1), (~in_cand).astype(np.int8), -1).astype(np.int8)
    check = {"in_cand_vs_cache": cache_in_cand_check(in_cand, out.has_buy)}
    # 休市日（市場層級的事實；只用非 DH、≤ cutoff 的交易筆數）
    days = pd.date_range(week_monday(1), CUTOFF, freq="B")
    counts = day_counts_nondh(tx, customers, ctx.is_dh, cfg)
    years = range(2017, 2024)
    cal_closed = calendar_closed(years)
    extra = infer_extra_closures(counts, cal_closed)
    carry = price_carry_forward_share(cp, days, cal_closed)
    closure = closure_report(days, {d for d in cal_closed if week_monday(1).date() <= d <= CUTOFF.date()}, price_missing_weekdays(cp, days), extra, counts, carry)
    closed = cal_closed | set(extra)
    keep = scope_mask(is_dh, tw)
    rows = {"is_dh": is_dh[keep], "tw": tw[keep], "y_trade": panel["y_trade"].to_numpy()[keep], "y_class": cls[keep], "buy_amt": buy_amt[keep], "sell_amt": sell_amt[keep],
            "buy_cat": buy_cat[keep], "buy_other": buy_other[keep], "s6": s6[keep]}
    assert_scope(rows["is_dh"], rows["tw"], "build_rows_a")
    log(f"A 資料就緒：範圍內（非 DH、目標週 1–{last_target_week()}）{int(keep.sum()):,} 列；{time.time() - t0:.0f} 秒")
    return RowsA(rows, closed, closure, len(cid), check)


def cache_in_cand_check(in_cand: np.ndarray, has_buy: np.ndarray) -> dict[str, Any]:
    """自己算的「主要買進的資產在不在候選集」對照 outputs/far_train/cache/<折>/BASE.npz 的 in_cand（只有該折評估列、有買進的列；快取不在就略過）。"""
    res: dict[str, Any] = {"folds": {}}
    for d in sorted((ROOT / "outputs" / "far_train" / "cache").glob("20*Q?")):
        p = d / "BASE.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            rows, ic = z["rows"], z["in_cand"] > 0.5
        m = has_buy[rows]
        if rows.max() >= len(in_cand):
            continue
        res["folds"][d.name] = {"n_buy_rows": int(m.sum()), "mismatch": int((in_cand[rows][m] != ic[m]).sum())}
    res["all_match"] = all(v["mismatch"] == 0 for v in res["folds"].values()) if res["folds"] else None
    return res


# ---------------------------------------------------------------------------------------------
# A：執行與彙總
# ---------------------------------------------------------------------------------------------


def n_weeks_dense() -> int:
    return last_target_week() + 1


def week_count_table(cal: Calendar, eligible: np.ndarray, eligible_sens: np.ndarray) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for c in [REFERENCE_CAT, *CATS]:
        m = cal.masks[c]
        years = pd.Series([week_monday(int(w)).year for w in np.flatnonzero(m & eligible)]).value_counts().sort_index()
        out[c] = {"n_weeks": int((m & eligible).sum()), "n_weeks_sens": int((m & eligible_sens).sum()), "by_year": {int(k): int(v) for k, v in years.items()}}
    return out


PLACEBO_CATS = [*FESTIVALS, "節慶前一週", "節慶後一週", "月初第一週", "月底週", "季底週", "12 月最後兩週", "1 月前兩週", "8 月"]
PLACEBO_SHIFTS = (-39, -35, -31, -29, -25, -23, -19, -17, -11, -9, -7, -5, 5, 7, 9, 11, 17, 19, 23, 25, 29, 31, 35, 39)  # 週；避開 13、26、52 的倍數（季與年的節奏）
PLACEBO_VALID = ("國慶週", "節慶前一週", "節慶後一週", "季底週")  # 單週、沒有月或年週期的類別：平移後的事件週沒有真實結構，p < 0.05 的比例應接近 5%
# 月初、月底（月週期）、8 月與年底年初（年週期）平移後會落在別的月相或季節，那裡本來就有真實差異，所以平移檢查對它們不是有效的虛無；只報告，不當校準證據


def shift_mask(m: np.ndarray, s: int) -> np.ndarray:
    out = np.zeros_like(m)
    if s > 0:
        out[s:] = m[:-s]
    else:
        out[:s] = m[-s:]
    return out


def run_placebo(Y: np.ndarray, kinds: np.ndarray, cal: Calendar, eligible: np.ndarray, reps: int = 1000, shifts: tuple[int, ...] = PLACEBO_SHIFTS) -> dict[str, Any]:
    """校準檢查：把每個類別整體平移 s 週，事件週只留在乾淨週，其餘照原流程。對 PLACEBO_VALID 的類別，估計式與週置換校準得好時，未校正 p < 0.05 的比例應接近 5%。"""
    by_cat: dict[str, list[int]] = {c: [0, 0, 0] for c in PLACEBO_CATS}
    for si, s in enumerate(shifts):
        masks = {**cal.masks, **{c: shift_mask(cal.masks[c], s) & cal.base_clean for c in PLACEBO_CATS}}
        cells = run_matrix(Y, kinds, dataclasses.replace(cal, masks=masks), eligible, None, reps, SEED, 100 + si, cats=PLACEBO_CATS)
        for c, cj in cells.items():
            for v in cj.values():
                if v.get("status") == "ok":
                    r = by_cat[c]
                    r[0] += 1
                    r[1] += int(v["p"] < 0.05)
                    r[2] += int(v["p_block_used"] < 0.05)
    table = {c: {"n_cells": r[0], "share_p_lt_0.05": (r[1] / r[0] if r[0] else None), "share_p_block_lt_0.05": (r[2] / r[0] if r[0] else None)} for c, r in by_cat.items()}
    nv = sum(by_cat[c][0] for c in PLACEBO_VALID)
    return {"shifts": list(shifts), "reps": reps, "by_category": table, "valid_categories": list(PLACEBO_VALID), "valid_n_cells": nv,
            "valid_share_p_lt_0.05": sum(by_cat[c][1] for c in PLACEBO_VALID) / max(nv, 1), "valid_share_p_block_lt_0.05": sum(by_cat[c][2] for c in PLACEBO_VALID) / max(nv, 1)}


def cells_to_json(cells: dict[str, dict[int, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {c: {OUT_CODES[j]: {k: (v if not isinstance(v, (np.floating, np.integer, np.bool_)) else v.item()) for k, v in cell.items()} for j, cell in cj.items()} for c, cj in cells.items()}


def run_part_a(pdir: Path, reps: int = REPS) -> dict[str, Any]:
    ra = build_rows_a(pdir)
    W = n_weeks_dense()
    cal = build_calendar(W, ra.closed)
    elig = np.zeros(W, bool)
    elig[1:] = True
    elig_s = elig & ~covid_weeks(W)
    Y, counts = weekly_outcomes(ra.rows, cal.open_days, W)
    weeks_table = week_count_table(cal, elig, elig_s)
    log(f"A：{int(elig.sum())} 個目標週；開市日數分布 {dict(zip(*np.unique(cal.open_days[1:], return_counts=True)))}")
    t0 = time.time()
    main = run_matrix(Y, OUT_KINDS, cal, elig, None, reps, SEED, 0)
    sens = run_matrix(Y, OUT_KINDS, cal, elig_s, None, reps, SEED, 1)
    strict = run_matrix(Y, OUT_KINDS, cal, elig, None, reps, SEED, 2, base=cal.base_strict)
    cal_c = build_calendar(W, calendar_closed(range(2017, 2024)))  # 敏感度：只用日曆休市日（不含資料推定的 12 天）
    Yc, _ = weekly_outcomes(ra.rows, cal_c.open_days, W)
    calonly = run_matrix(Yc, OUT_KINDS, cal_c, elig, None, reps, SEED, 3)
    log(f"A：置換完成（{time.time() - t0:.0f} 秒）")
    plc = run_placebo(Y, OUT_KINDS, cal, elig, min(reps, 1000))
    log(f"A：平移日曆的校準檢查（有效類別 {plc['valid_n_cells']} 格）：週置換 p < 0.05 的比例 {plc['valid_share_p_lt_0.05']:.3f}、區塊置換 {plc['valid_share_p_block_lt_0.05']:.3f}（期望約 0.05）")
    cells_json = cells_to_json(main)
    sens_json, strict_json, calonly_json = cells_to_json(sens), cells_to_json(strict), cells_to_json(calonly)
    for c in CATS:
        for oc in OUT_CODES:
            cells_json[c][oc]["sens"] = sens_json[c][oc]
            cells_json[c][oc]["sens_label"] = sens_label(cells_json[c][oc], sens_json[c][oc])
            cells_json[c][oc]["strict_ctrl"] = strict_json[c][oc]
            cells_json[c][oc]["strict_label"] = sens_label(cells_json[c][oc], strict_json[c][oc])
            cells_json[c][oc]["cal_only"] = calonly_json[c][oc]
            cells_json[c][oc]["cal_only_label"] = sens_label(cells_json[c][oc], calonly_json[c][oc])
    passed = sorted([(c, oc, v["effect_pct"], v["n_weeks"], v["q"], v["sens_label"]) for c, cj in cells_json.items() for oc, v in cj.items() if v.get("fdr_both")], key=lambda x: -abs(x[2]))
    top = sorted([(c, oc, v["effect_pct"], v["n_weeks"], v["p"], v.get("q"), v["fdr_both"]) for c, cj in cells_json.items() for oc, v in cj.items() if v.get("status") == "ok"], key=lambda x: -abs(x[2]))[:15]
    n_ok = sum(1 for cj in cells_json.values() for v in cj.values() if v.get("status") == "ok")
    n_p05 = sum(1 for cj in cells_json.values() for v in cj.values() if v.get("status") == "ok" and v["p"] < 0.05)
    n_p05b = sum(1 for cj in cells_json.values() for v in cj.values() if v.get("status") == "ok" and v["p_block_used"] < 0.05)
    n_week_only = sum(1 for cj in cells_json.values() for v in cj.values() if v.get("fdr_pass") and not v.get("fdr_both"))
    res = {
        "meta": {
            "status": "探索（不是事先登錄的檢定）", "unit": "目標週（週一到週日）", "scope": {"cutoff_target_week_end": str(CUTOFF.date()), "first_target_week": 1, "last_target_week": last_target_week(), "excluded": "DH 客戶、2018-01-02 期初載入所在的第 0 週、2022 年"},
            "window": WINDOW, "min_controls": MIN_CONTROLS, "min_weeks": MIN_WEEKS, "min_base_rows": MIN_BASE, "reps": reps, "seed": SEED, "fdr": FDR, "covid_sensitivity": [str(COVID[0].date()), str(COVID[1].date())],
            "rows_in_scope": int(len(ra.rows["tw"])), "weekly_trade_rows_median": float(np.median(counts["T"][1:])), "weekly_panel_rows_median": float(np.median(counts["N"][1:])),
            "closure": ra.closure, "closed_days_used": sorted(str(d) for d in ra.closed if week_monday(1).date() <= d <= CUTOFF.date()), "in_cand_check": ra.check,
            "placebo_shift": plc, "outcomes": [{"code": o[0], "label": o[1], "kind": o[2]} for o in OUTCOMES], "open_days_by_week": {str(k): int(v) for k, v in zip(*np.unique(cal.open_days[1:], return_counts=True))},
        },
        "week_table": weeks_table, "week_table_calendar_only": week_count_table(cal_c, elig, elig_s), "open_days_calendar_only": {str(k): int(v) for k, v in zip(*np.unique(cal_c.open_days[1:], return_counts=True))}, "cells": cells_json, "n_testable_cells": n_ok, "n_cells_p_lt_0.05": n_p05, "n_cells_p_block_lt_0.05": n_p05b, "n_fdr_week_only": n_week_only, "n_fdr_week": sum(1 for cj in cells_json.values() for v in cj.values() if v.get("fdr_pass")),
        "n_fdr_block": sum(1 for cj in cells_json.values() for v in cj.values() if v.get("fdr_pass_block")), "expected_false_positives_at_0.05": round(0.05 * n_ok, 1),
        "fdr_passed": [{"category": c, "outcome": oc, "effect_pct": e, "n_weeks": n, "q": q, "covid_sensitivity": s, "strict_controls": cells_json[c][oc]["strict_label"], "calendar_only_closures": cells_json[c][oc]["cal_only_label"]} for c, oc, e, n, q, s in passed],
        "largest": [{"category": c, "outcome": oc, "effect_pct": e, "n_weeks": n, "p": p, "q": q, "fdr_pass": f} for c, oc, e, n, p, q, f in top],
        "weekly": {"target_week": list(range(1, W)), "monday": [str(week_monday(w).date()) for w in range(1, W)], "open_days": [int(x) for x in cal.open_days[1:]], **{oc: [None if not np.isfinite(v) else float(v) for v in Y[1:, j]] for j, oc in enumerate(OUT_CODES)},
                   "N": [int(x) for x in counts["N"][1:]], "T": [int(x) for x in counts["T"][1:]]},
    }
    return res


# ---------------------------------------------------------------------------------------------
# B：模型有沒有漏掉日曆（需要模型的預測；八個滾動折的測試季）
# ---------------------------------------------------------------------------------------------

B_STAGES = ("S2", "S3", "S4", "S5", "S6")
B_METRICS = [*[f"nll_{s}" for s in B_STAGES], "nll_joint", "s2_sell_ae", "s1_ae_model", "s1_ae_rule"]
B_LABELS = {"nll_S2": "S2 買或賣", "nll_S3": "S3 買哪檔", "nll_S4": "S4 買多少", "nll_S5": "S5 賣哪檔", "nll_S6": "S6 賣幾成", "nll_joint": "聯合 NLL",
            "s2_sell_ae": "S2 只賣 實際÷預期", "s1_ae_model": "S1 交易人數 實際÷預期", "s1_ae_rule": "S1 規則 實際÷預期"}


def s1_mask_check(per: fj.Period, jd: Any) -> None:
    """fold_s1 的遮罩檢查：訓練、校準、評估都不含 DH、測試期（split 2）、目標週結束日晚於 2021-12-31 的列。"""
    for nm in ("train", "cal", "ev"):
        m = getattr(per, nm)
        if np.any(jd.is_dh[m]):
            raise AssertionError(f"S1 遮罩含 DH（{per.name}.{nm}）")
        if np.any(jd.split1[m] == 2):
            raise AssertionError(f"S1 遮罩含測試期（{per.name}.{nm}）")
        if np.any(jd.t_end[m] > CUTOFF):
            raise AssertionError(f"S1 遮罩含目標週結束日晚於 {CUTOFF.date()} 的列（{per.name}.{nm}）")
        if np.any(jd.week[m] + 1 < 1):
            raise AssertionError(f"S1 遮罩含第 0 週（{per.name}.{nm}）")


def fold_s1(jd: Any, per: fj.Period, cache_path: Path | None = None, force: bool = False) -> dict[str, np.ndarray]:
    """滾動折的 S1（下週有沒有交易）：包 fj.s1_stage（GBM + 校準期等滲；規則 act_wk_13w + 0.5 × 自己的歷史率 + 等滲），
    給測試季（per.ev，非 DH、全部列）的機率。per 來自 far_joint_tune.period_fold_tune（訓練 = 目標週結束日早於前一季開始、校準 = 前一季、評估 = 測試季）。
    回傳並（給 cache_path 時）存 npz：rows（面板列）、p_model、p_rule、y，另加 p_roll（階段 3 的滾動重校）、week（原點週）。
    之後別的研究也可以 import：fc = fold_s1(jd, per, OUT_DIR / 's1' / f'{q}.npz')。"""
    import far_joint_tune as ft  # 延後 import：它在 import 時把執行緒壓到 3

    ft.assert_step1(per, jd)
    s1_mask_check(per, jd)
    rows = np.flatnonzero(per.ev)
    if cache_path is not None and Path(cache_path).exists() and not force:
        with np.load(cache_path, allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
        if not np.array_equal(got["rows"], rows):
            raise AssertionError("S1 快取的評估列與目前的折不一致（面板變了？請刪掉快取）")
        return got
    res = fj.s1_stage(jd, per, fl.Stage("val"))
    P = res["P"]
    out = {"rows": rows.astype(np.int64), "p_model": P["model"][rows].astype(np.float64), "p_rule": P["L1"][rows].astype(np.float64), "y": jd.y_trade[rows].astype(np.int8),
           "p_roll": P["model_rolling"][rows].astype(np.float64), "week": jd.week[rows].astype(np.int64)}
    for k in ("p_model", "p_rule"):
        if not np.isfinite(out[k]).all() or out[k].min() < 0 or out[k].max() > 1:
            raise AssertionError(f"S1 的 {k} 不是有限的機率")
    s1_mask_check(per, jd)
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + ".part")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **out, info_json=np.array(json.dumps({"fold": per.name, **{k: v for k, v in res["info"].items()}}, default=str)))
        os.replace(tmp, cache_path)
    return out


def weekly_mean(tw: np.ndarray, v: np.ndarray, n_weeks: int, min_base: int = B_MIN_BASE) -> np.ndarray:
    """每週的平均（只算有限值；列數 < min_base → NaN）。"""
    ok = np.isfinite(v)
    n = np.bincount(tw[ok], minlength=n_weeks)[:n_weeks].astype(float)
    s = np.bincount(tw[ok], weights=v[ok], minlength=n_weeks)[:n_weeks]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= min_base, s / np.maximum(n, 1), np.nan)


def weekly_ratio(tw: np.ndarray, actual: np.ndarray, expected: np.ndarray, n_weeks: int, min_base: int = B_MIN_BASE) -> np.ndarray:
    """每週 Σ 實際 ÷ Σ 預期（列數 < min_base → NaN）。"""
    n = np.bincount(tw, minlength=n_weeks)[:n_weeks].astype(float)
    a = np.bincount(tw, weights=actual.astype(float), minlength=n_weeks)[:n_weeks]
    e = np.bincount(tw, weights=expected.astype(float), minlength=n_weeks)[:n_weeks]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n >= min_base) & (e > 0), a / e, np.nan)


def b_expected_weeks(folds: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """B 會用到的週（純日期算術）：每折「完全落在測試季內」的目標週（與 period_fold_tune 的評估遮罩相同：週一 ≥ 季初且週日 ≤ 季末）。回傳（存在遮罩, 折編號）。"""
    present = np.zeros(n_weeks_dense(), bool)
    group = np.full(n_weeks_dense(), -1, np.int64)
    for fi, q in enumerate(folds):
        qs, qe = fj.quarter_bounds(q)
        for w in range(1, last_target_week() + 1):
            a = week_monday(w)
            if a >= qs and a + pd.Timedelta(days=6) <= qe:
                present[w], group[w] = True, fi
    return present, group


def b_week_table(cal: Calendar, present: np.ndarray) -> dict[str, int]:
    return {c: int((cal.masks[c] & present).sum()) for c in [REFERENCE_CAT, *CATS]}


def run_part_b(quick: bool, folds: tuple[str, ...] | None, reps: int, recipe: list[str] | None, fill_recipe: bool = False) -> dict[str, Any]:
    """需要模型：載入完整（或 10%）面板，讀 far_train 的快取（BASE 與配方），並訓練 S1。
    配方快取只有 2021 四折（階段 B 的 recipe 只跑確認折）；fill_recipe = True 才會用 far_train.get_stage 補 2020 四折的配方（會訓練，約每折 2–3 分鐘；有快取就讀）。"""
    import far_joint_tune as ft
    import far_train as tr  # 會把執行緒設為 5

    t0 = time.time()
    jd, p1 = ft.load_data(quick)
    paths = tr.Paths(quick)
    out_dir = OUT_DIR / ("quick" if quick else "")
    s1_dir = out_dir / "s1"
    folds = folds or tr.FOLDS
    dev = tr.read_json(tr.dev_path(paths))
    rec_codes = recipe if recipe is not None else (dev.get("recipe", {}).get("recipe") or dev.get("confirm", {}).get("adopted") or [])
    rec_spec = tr.spec_of(rec_codes) if rec_codes else None
    W = n_weeks_dense()
    cl_path = OUT_DIR / "closure.json"
    if cl_path.exists():
        closed = {date.fromisoformat(s) for s in json.loads(cl_path.read_text(encoding="utf-8"))["closed_days"]}
    else:  # 沒跑過 A：從原始交易算（只用非 DH）
        tx, _ci, _ai, _cp = fp.load_raw()
        cust = jd.ctx.customers
        counts = day_counts_nondh(tx, cust, jd.ctx.is_dh, jd.cfg)
        cc = calendar_closed(range(2017, 2024))
        closed = cc | set(infer_extra_closures(counts, cc))
        del tx
    cal = build_calendar(W, closed)
    metrics: dict[str, np.ndarray] = {}
    arms = ["base", "recipe"] if rec_spec is not None else ["base"]
    for a in arms:
        for m in B_METRICS:
            if a == "recipe" and m.startswith(("s2_", "s1_")):
                continue
            metrics[f"{a}:{m}"] = np.full(W, np.nan)
    group = np.full(W, -1, np.int64)
    present = np.zeros(W, bool)
    info: dict[str, Any] = {"folds": {}, "recipe_codes": rec_codes, "recipe_folds_missing": []}
    for fi, q in enumerate(folds):
        if not tr.base_path(paths, q).exists():
            log(f"B：{q} 沒有 BASE 快取，略過")
            info["folds"][q] = {"skipped": "no BASE cache"}
            continue
        base, binfo = tr.run_base(jd, p1, q, paths)
        fc = tr.make_fold(jd, q, tr.selected_models(binfo["selected"]))
        rows = fc.rows
        tw = jd.week[rows] + 1
        assert_scope(jd.is_dh[rows], tw, f"B 折 {q} 的評估列")
        lps = {s: base[f"lp_{s}_model"] for s in B_STAGES}
        for s in B_STAGES:
            metrics[f"base:nll_{s}"][:] = np.where(np.isnan(metrics[f"base:nll_{s}"]), weekly_mean(tw, -lps[s], W), metrics[f"base:nll_{s}"])
        metrics["base:nll_joint"][:] = np.where(np.isnan(metrics["base:nll_joint"]), weekly_mean(tw, tr.joint_nll(lps), W), metrics["base:nll_joint"])
        wk_here = np.unique(tw)
        # S2 實際 ÷ 預期（基準臂；重算 S2 並核對快取）
        per = ft.period_fold_tune(jd, q)
        y2 = jd.y_class.astype(np.int64)
        x2 = lambda r: np.hstack([jd.beh[r], jd.own[r]])  # noqa: E731
        pr2 = np.flatnonzero(per.ev)
        pr2 = pr2[y2[pr2] >= 0]
        r2 = fj.tab_stage("S2", jd, per, x2, [*fm_names()], y2, y2 >= 0, jd.own[:, 2:5], 3, pr2, None)
        if not np.array_equal(pr2, rows):
            raise AssertionError("S2 重算的列與快取的評估列不同")
        lp_re = fj.stage_lp(r2["P"]["model"], y2[pr2])
        dmax = float(np.nanmax(np.abs(lp_re - lps["S2"])))
        if dmax > 1e-6:
            raise AssertionError(f"S2 重算與快取的 lp_S2_model 不一致（最大差 {dmax:.2e}）")
        metrics["base:s2_sell_ae"][:] = np.where(np.isnan(metrics["base:s2_sell_ae"]), weekly_ratio(tw, (y2[pr2] == 1).astype(float), r2["P"]["model"][:, 1], W), metrics["base:s2_sell_ae"])
        # S1：每個折自己訓練（快取）；測試季全部列（非 DH）
        s1 = fold_s1(jd, per, s1_dir / f"{q}.npz")
        tw1 = jd.week[s1["rows"]] + 1
        assert_scope(jd.is_dh[s1["rows"]], tw1, f"B 折 {q} 的 S1 列")
        metrics["base:s1_ae_model"][:] = np.where(np.isnan(metrics["base:s1_ae_model"]), weekly_ratio(tw1, s1["y"], s1["p_model"], W, 1000), metrics["base:s1_ae_model"])
        metrics["base:s1_ae_rule"][:] = np.where(np.isnan(metrics["base:s1_ae_rule"]), weekly_ratio(tw1, s1["y"], s1["p_rule"], W, 1000), metrics["base:s1_ae_rule"])
        # 配方
        rec_ok = False
        if rec_spec is not None:
            if fill_recipe:
                env = tr.Env(jd, p1, tr.FeatureStore(jd, p1), paths, 0)
                for st_ in tr.STAGES:
                    tr.get_stage(jd, p1, fc, env.fs, paths, st_, rec_spec)
            try:
                lps_r = tr.load_arm_lps(paths, q, rec_spec, base)
                for s in B_STAGES:
                    metrics[f"recipe:nll_{s}"][:] = np.where(np.isnan(metrics[f"recipe:nll_{s}"]), weekly_mean(tw, -lps_r[s], W), metrics[f"recipe:nll_{s}"])
                metrics["recipe:nll_joint"][:] = np.where(np.isnan(metrics["recipe:nll_joint"]), weekly_mean(tw, tr.joint_nll(lps_r), W), metrics["recipe:nll_joint"])
                rec_ok = True
            except FileNotFoundError:
                info["recipe_folds_missing"].append(q)
        group[wk_here] = fi
        present[wk_here] = True
        info["folds"][q] = {"n_rows": int(len(rows)), "n_weeks": int(len(wk_here)), "recipe": rec_ok, "s2_recompute_max_abs_diff": dmax, "s1_rows": int(len(s1["rows"]))}
        log(f"B：{q} 完成（{len(rows):,} 列、{len(wk_here)} 週；配方 {rec_ok}）")
    # 每一臂、每一組指標各自做事件研究
    elig = present & (np.arange(W) >= 1) & (np.arange(W) <= last_target_week())
    res_arms: dict[str, Any] = {}
    for a in arms:
        names = [m for m in B_METRICS if f"{a}:{m}" in metrics]
        Y = np.stack([metrics[f"{a}:{m}"] for m in names], axis=1)
        kinds = np.array(["ratio"] * len(names))
        Ya = np.where(np.isfinite(Y), Y, np.nan)
        # 配方臂只有有配方快取的折：以該臂自己的資料有無決定可用週
        elig_a = elig & np.isfinite(Ya).any(axis=1)
        cells = run_matrix(Ya, kinds, cal, elig_a, group, reps, SEED, 10 + len(res_arms))
        res_arms[a] = {"metrics": names, "week_table": b_week_table(cal, elig_a), "n_weeks": int(elig_a.sum()),
                       "cells": {c: {names[j]: {k: (v.item() if isinstance(v, (np.floating, np.integer, np.bool_)) else v) for k, v in cell.items()} for j, cell in cj.items()} for c, cj in cells.items()}}
    exp_all = b_week_table(cal, b_expected_weeks(tuple(folds))[0])
    res = {"quick": quick, "folds": info, "arms": res_arms, "week_table_expected_all_folds": exp_all, "reps": reps, "seed": SEED, "note": "只看方向：約 104 週（配方約 52 週），每個節慶只有 2 次（配方 1 次）；對照週限同一折",
           "n_weeks_present": int(elig.sum()), "seconds": round(time.time() - t0), "peak_memory_gb": fj.peak_memory_gb()}
    return res


def fm_names() -> list[str]:
    import far_models as fm

    return [*fm.BEH, *fp.OWN_HISTORY]


CAT_DEF = {
    "開市 5 天": "參考，不估計（對照週本來就是 5 天）", "開市 4 天": "", "開市 ≤3 天": "", "聖週": "含耶穌受難日（復活節 −2）的週", "復活節後一週": "含復活節星期一（+1）的週",
    "聖誕到新年": "含 12/25 或 1/1 的週（固定日期落在週末也算）", "8/15 週": "", "清潔星期一週": "復活節 −48", "國慶週": "含 3/25 或 10/28 的週", "5/1 週": "",
    "任一節慶週": "上面七類的聯集（彙總列）", "節慶前一週": "節慶週的前一週，扣掉本身是節慶週的", "節慶後一週": "節慶週的後一週，扣掉本身是節慶週的",
    "月初第一週": "週一的日期 ≤ 7 日", "月底週": "含該月最後一天的週", "季底週": "含 3/31、6/30、9/30、12/31 的週", "12 月最後兩週": "含 12/31 的週與前一週",
    "1 月前兩週": "含 1/1 的週與後一週", "8 月": "週四落在 8 月的週",
}


def tables_md(a: dict[str, Any]) -> dict[str, str]:
    """A 的 JSON → 文件用的 markdown 表（週數表、過 FDR 的格子、每日交易率的休市規則敏感度）。文件的表由這裡產生，不手打。"""
    lab = {o["code"]: o["label"] for o in a["meta"]["outcomes"]}
    wt, wc = a["week_table"], a["week_table_calendar_only"]
    r = ["| 類別 | 定義 | 週數 | 2018 / 2019 / 2020 / 2021 | 扣掉疫情後 | 只用日曆休市日 |", "|---|---|---|---|---|---|"]
    for c in [REFERENCE_CAT, *CATS]:
        v = wt[c]
        by = v["by_year"]
        yrs = " / ".join(str(by.get(str(y), by.get(y, 0))) for y in (2018, 2019, 2020, 2021))
        r.append(f"| {c} | {CAT_DEF.get(c, '')} | {v['n_weeks']} | {yrs} | {v['n_weeks_sens']} | {wc[c]['n_weeks']} |")
    weeks = "\n".join(r)
    r = ["| 類別 | 結果 | 事件週 | 效果 | 週置換帶 | 區塊置換帶 | p | q | 疫情 | 嚴格對照 | 只用日曆休市日 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in sorted(a["fdr_passed"], key=lambda x: -abs(x["effect_pct"])):
        v = a["cells"][x["category"]][x["outcome"]]
        bl, bh = (v["block_lo_pct"], v["block_hi_pct"]) if v.get("block_lo_pct") is not None else (v["band_lo_pct"], v["band_hi_pct"])
        r.append(f"| {x['category']} | {lab[x['outcome']]} | {v['n_valid']}/{v['n_weeks']} | {v['effect_pct']:+.0f}% | [{v['band_lo_pct']:+.0f}, {v['band_hi_pct']:+.0f}] | [{bl:+.0f}, {bh:+.0f}] | {v['p']:.4f} | {v['q']:.3f} | "
                 f"{x['covid_sensitivity']} | {x['strict_controls']} | {x['calendar_only_closures']} |")
    passed = "\n".join(r)
    r = ["| 類別 | 週數（主／只用日曆） | 交易率（主） | 每日交易率（主） | 交易率（只用日曆） | 每日交易率（只用日曆） |", "|---|---|---|---|---|---|"]

    def f(v: dict[str, Any]) -> str:
        if v.get("effect_pct") is None:
            return "—"
        if "p" not in v:
            return f"{v['effect_pct']:+.0f}%（週數太少，只看方向）"
        return f"{v['effect_pct']:+.0f}%（p = {v['p']:.3f}" + (f"，q = {v['q']:.2f}）" if v.get("q") is not None else "）")

    for c in ("任一節慶週", "聖週", "復活節後一週", "聖誕到新年", "8 月", "開市 4 天", "開市 ≤3 天"):
        cj = a["cells"][c]
        r.append(f"| {c} | {wt[c]['n_weeks']}／{wc[c]['n_weeks']} | {f(cj['trade_rate'])} | {f(cj['per_day'])} | {f(cj['trade_rate']['cal_only'])} | {f(cj['per_day']['cal_only'])} |")
    perday = "\n".join(r)
    import re

    fix = lambda t: re.sub(r"(?<![\w\]])-(?=\d)", "−", t).replace("[-", "[−").replace(", -", ", −")  # noqa: E731  負號用 U+2212
    return {"weeks": fix(weeks), "passed": fix(passed), "perday": fix(perday)}


def _fix_minus(t: str) -> str:
    import re

    return re.sub(r"(?<![\w\]])-(?=\d)", "−", t)


def b_tables_md(b: dict[str, Any]) -> dict[str, str]:
    """B 的 JSON → 文件用的 markdown 表。格子 = 事件週相對鄰近週的偏離（%）；* = 週置換與區塊置換都過 FDR；† = 週置換未校正 p < 0.05 但沒過 FDR；斜體 = 週數 < 4，不判定，只看方向。"""
    out: dict[str, str] = {}
    cats = [c for c in CATS]

    def cell(v: dict[str, Any]) -> str:
        if v.get("effect_pct") is None:
            return "—"
        t = f"{v['effect_pct']:+.1f}"
        if v["status"] == "ok":
            return t + ("\\*" if v.get("fdr_both") else "†" if v["p"] < 0.05 else "")
        return f"*{t}*"

    for arm, v in b["arms"].items():
        ms = v["metrics"]
        nll = [m for m in ms if m.startswith("nll_")]
        ae = [m for m in ms if not m.startswith("nll_")]
        r = [f"| 類別 | 週數 | " + " | ".join(B_LABELS[m] for m in nll) + " |", "|---|---|" + "---|" * len(nll)]
        for c in cats:
            w = v["week_table"][c]
            if w == 0:
                continue
            r.append(f"| {c} | {w} | " + " | ".join(cell(v["cells"][c][m]) for m in nll) + " |")
        out[f"b_nll_{arm}"] = _fix_minus("\n".join(r))
        if ae:
            r = [f"| 類別 | 週數 | " + " | ".join(B_LABELS[m] for m in ae) + " |", "|---|---|" + "---|" * len(ae)]
            for c in cats:
                w = v["week_table"][c]
                if w == 0:
                    continue
                r.append(f"| {c} | {w} | " + " | ".join(cell(v["cells"][c][m]) for m in ae) + " |")
            out[f"b_ae_{arm}"] = _fix_minus("\n".join(r))
    return out


C_LABEL = {"base": "基準（fm.BEH）", "cal": "日曆臂（+ 6 個日曆特徵）", "mult": "事後乘數（不用模型）", "multrel": "診斷：相對乘數（÷ 5 天週的乘數）"}


def c_tables_md(c: dict[str, Any]) -> dict[str, str]:
    """C 的 JSON → markdown 表：指標與判定、實際 ÷ 預期（依週的類別）、各折 log loss 的相對改善。"""

    def f(e: dict[str, float], pct: bool = True) -> str:
        return f"{e['value'] * 100:+.2f}% [{e['lo'] * 100:+.2f}, {e['hi'] * 100:+.2f}]" if pct else f"{e['value']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]"

    r = ["| 臂 | log loss | log loss 相對改善 [95%] | 每週交易人數 WAPE | WAPE 相對改善 [95%] | 判定 |", "|---|---|---|---|---|---|",
         f"| {C_LABEL['base']} | {c['log_loss']['base']:.5f} | — | {c['wape']['base']:.4f} | — | — |"]
    for k in C_ARMS[1:]:
        a = c["arms"][k]
        r.append(f"| {C_LABEL[k]} | {c['log_loss'][k]:.5f} | {f(a['log_loss_rel_improvement'])} | {c['wape'][k]:.4f} | {f(a['wape_rel_improvement'])} | {a['verdict']} |")
    t1 = "\n".join(r)
    groups = ["all", *C_GROUPS]
    r = ["| 臂 | " + " | ".join(("全部 " if g == "all" else g + " ") + f"（{c['arms']['base']['actual_over_expected'][g]['n_weeks']} 週）" for g in groups) + " |", "|---|" + "---|" * len(groups)]
    for k in C_ARMS:
        ae = c["arms"][k]["actual_over_expected"]
        r.append(f"| {C_LABEL[k]} | " + " | ".join(f(ae[g], False) for g in groups) + " |")
    t2 = "\n".join(r)
    r = ["| 折 | " + " | ".join(C_LABEL[k] for k in C_ARMS[1:]) + " |", "|---|" + "---|" * (len(C_ARMS) - 1)]
    for q, v in c["per_fold_log_loss_rel"].items():
        r.append(f"| {q} | " + " | ".join(f"{v[k] * 100:+.2f}%" for k in C_ARMS[1:]) + " |")
    t3 = "\n".join(r)
    return {"c_main": _fix_minus(t1), "c_ae": t2, "c_fold": _fix_minus(t3)}


def b_expected_md(closed: set[date], base_folds: tuple[str, ...], recipe_folds: tuple[str, ...]) -> str:
    """B 的週數表（純日期算術；與 period_fold_tune 的評估遮罩相同）：基準臂（八折）與配方臂（只有 2021 四折）各類別的週數。< 4 的標「太少」。"""
    cal = build_calendar(n_weeks_dense(), closed)
    pb, pr = b_expected_weeks(base_folds)[0], b_expected_weeks(recipe_folds)[0]
    r = [f"| 類別 | 基準臂（{len(base_folds)} 折，共 {int(pb.sum())} 週） | 配方臂（{len(recipe_folds)} 折，共 {int(pr.sum())} 週） |", "|---|---|---|"]
    for c in [REFERENCE_CAT, *CATS]:
        a_, b_ = int((cal.masks[c] & pb).sum()), int((cal.masks[c] & pr).sum())
        r.append(f"| {c} | {a_}{'（太少）' if a_ < MIN_WEEKS and c != REFERENCE_CAT else ''} | {b_}{'（太少）' if b_ < MIN_WEEKS and c != REFERENCE_CAT else ''} |")
    return "\n".join(r)


# ---------------------------------------------------------------------------------------------
# C：S1 加日曆特徵有沒有用（兩個模型臂 + 一個不用模型的事後乘數臂；八折合併）
# ---------------------------------------------------------------------------------------------

CAL_FEATURES = ["c_open_days", "c_festival", "c_aug", "c_month_end", "c_month_first", "c_xmas_ny"]
C_ARMS = ("base", "cal", "mult", "multrel")
C_HIST_WEEKS = 52  # 事後乘數：用校準季結束前最近 52 個目標週（含校準季）的已實現結果
C_MIN_MULT_WEEKS = 3  # 某個開市日數在可用資料裡少於這麼多週就不調整
C_BLOCK = 4
C_GROUPS = ("任一節慶週", "8 月", "開市 ≤4 天")


def rule_closed_days(years) -> set[date]:
    """純日期規則的休市日（不用任何交易資料）：希臘國定假日（far_horizon.greek_holidays 的平日）+ 12/24 + 西方復活節的星期五與星期一
    + 勞動節（5/1）遇週末時順延到之後第一個非休市的平日。後三項是由 A 部分「資料推定的 12 天」歸納出來的規律，**未連網核對證交所假日表**；
    已知與資料推定的 12 天只差一天：2018-03-30（西方受難日）依規則休市，但資料裡那天有 67 筆交易（非 DH）。"""
    from dateutil.easter import easter

    closed = calendar_closed(years)
    for y in years:
        e = easter(y)  # 西方復活節（預設 WESTERN）
        for d in (e - timedelta(days=2), e + timedelta(days=1)):
            if d.weekday() < 5:
                closed.add(d)
        if date(y, 12, 24).weekday() < 5:
            closed.add(date(y, 12, 24))
        may1 = date(y, 5, 1)
        if may1.weekday() >= 5:
            d = may1 + timedelta(days=1)
            while d.weekday() >= 5 or d in closed:
                d += timedelta(days=1)
            closed.add(d)
    return closed


def rule_calendar(n_weeks: int) -> Calendar:
    return build_calendar(n_weeks, rule_closed_days(range(2017, 2024)))


def cal_feature_table(n_weeks: int) -> np.ndarray:
    """(目標週, 6) 的日曆特徵：開市日數、是否任一節慶週、是否 8 月、是否月底週、是否月初第一週、是否聖誕到新年。只用日期算術（純日曆規則版的休市日）。"""
    cal = rule_calendar(n_weeks)
    m = cal.masks
    return np.stack([cal.open_days, m["任一節慶週"], m["8 月"], m["月底週"], m["月初第一週"], m["聖誕到新年"]], axis=1).astype(np.float32)


def weekly_multipliers(week: np.ndarray, y: np.ndarray, p: np.ndarray, open_days: np.ndarray, min_weeks: int = C_MIN_MULT_WEEKS) -> dict[int, float]:
    """事後乘數：每個開市日數 d 的 實際 ÷ 預期 = Σ 實際交易人數 ÷ Σ 預期交易人數（Σp），只用傳進來的（已實現）週；d 的週數 < min_weeks → 1（不調整）。"""
    uw, inv = np.unique(week, return_inverse=True)
    A = np.bincount(inv, weights=np.asarray(y, float))
    E = np.bincount(inv, weights=np.asarray(p, float))
    od = open_days[uw]
    out: dict[int, float] = {}
    for d in np.unique(od):
        m = od == d
        out[int(d)] = float(A[m].sum() / E[m].sum()) if m.sum() >= min_weeks and E[m].sum() > 0 else 1.0
    return out


def _fit_arm(jd: Any, tr: np.ndarray, va: np.ndarray, names: list[str], xfn: Any) -> tuple[Any, int]:
    import far_models as fm

    return fm.fit_gbm(xfn(tr), jd.y_trade[tr], xfn(va), jd.y_trade[va], names)


def fold_s1_c(jd: Any, per: fj.Period, cache_path: Path | None = None, force: bool = False) -> dict[str, np.ndarray]:
    """C 的一個折：基準臂（fm.BEH）與日曆臂（fm.BEH + 目標週的日曆特徵），做法與 fj.s1_stage 的 L3 完全相同（GBM 訓練列訓練、校準季早停、校準季等滲，float32 的原始分數），
    唯一差別是特徵。另算不用模型的「事後乘數」臂 mult（與診斷臂 multrel = 乘數 ÷ 5 天週的乘數，只留開市日數之間的相對差）：基準機率 × 開市日數別的 實際 ÷ 預期（只用校準季結束前最近 52 個目標週、非 DH；少於 3 週的開市日數不調整）。
    存 npz：rows、week（原點週）、y、cluster、p_base、p_cal、p_mult；評估列 = per.ev（非 DH、全部列）。"""
    import far_joint_tune as ft
    import far_models as fm

    ft.assert_step1(per, jd)
    s1_mask_check(per, jd)
    rows = np.flatnonzero(per.ev)
    if cache_path is not None and Path(cache_path).exists() and not force:
        with np.load(cache_path, allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
        if not np.array_equal(got["rows"], rows):
            raise AssertionError("C 的快取評估列與目前的折不一致（面板變了？請刪掉快取）")
        return got
    fj.feature_names_ok([*fm.BEH, *CAL_FEATURES])
    tr_i, va_i = np.flatnonzero(per.train), np.flatnonzero(per.cal)
    n_w = n_weeks_dense()
    last_tw = int(jd.week[np.r_[tr_i, va_i, rows]].max()) + 1
    assert_scope(np.zeros(1, bool), np.array([last_tw]), "C 的目標週")
    tab = cal_feature_table(n_w)
    od = tab[:, 0].astype(np.int64)
    y = jd.y_trade
    base_x = lambda r: jd.beh[r]  # noqa: E731
    cal_x = lambda r: np.hstack([jd.beh[r], tab[jd.week[r] + 1]])  # noqa: E731

    def run_arm(xfn: Any, names: list[str], extra_rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, int]:
        bst, it = _fit_arm(jd, tr_i, va_i, names, xfn)
        pred = lambda r: fl.chunked_predict(lambda ix: bst.predict(xfn(ix), num_iteration=it), r)  # noqa: E731  float32，與 s1_stage 相同
        iso = fm.iso_fit(pred(va_i).astype(np.float64), y[va_i])
        p_ev = iso.predict(pred(rows).astype(np.float64))
        p_x = iso.predict(pred(extra_rows).astype(np.float64)) if extra_rows is not None else None
        return p_ev, p_x, int(it)

    # 乘數臂要用的歷史列：校準季結束前最近 52 個目標週（訓練 ∪ 校準，非 DH）；訓練期的列對 GBM 是樣本內，文件已說明
    cal_last = int(jd.week[va_i].max()) + 1
    hist_mask = (per.train | per.cal) & (jd.week + 1 > cal_last - C_HIST_WEEKS) & (jd.week + 1 <= cal_last)
    hist = np.flatnonzero(hist_mask)
    if jd.t_end[hist].max() > jd.t_end[va_i].max():
        raise AssertionError("事後乘數用到校準季之後的週")
    p_base, p_hist, it_b = run_arm(base_x, list(fm.BEH), hist)
    p_cal, _, it_c = run_arm(cal_x, [*fm.BEH, *CAL_FEATURES])
    mult = weekly_multipliers(jd.week[hist] + 1, y[hist], p_hist, od)
    m_ev = np.array([mult.get(int(d), 1.0) for d in od[jd.week[rows] + 1]])
    p_mult = np.clip(p_base * m_ev, fj.EPS_FLOOR, 1 - fj.EPS_FLOOR)
    m5 = mult.get(5, 1.0)  # 診斷臂 multrel：乘數除以 5 天週的乘數，只留「開市日數之間的相對差」，不含整體重校
    p_multrel = np.clip(p_base * m_ev / m5, fj.EPS_FLOOR, 1 - fj.EPS_FLOOR)
    out = {"rows": rows.astype(np.int64), "week": jd.week[rows].astype(np.int64), "y": y[rows].astype(np.int8), "cluster": jd.cluster[rows].astype(np.int64),
           "p_base": p_base, "p_cal": p_cal, "p_mult": p_mult, "p_multrel": p_multrel}
    for k in C_ARMS:
        a = out[f"p_{k}"]
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise AssertionError(f"C 的 p_{k} 不是有限的機率")
    s1_mask_check(per, jd)
    info = {"fold": per.name, "rounds_base": it_b, "rounds_cal": it_c, "multipliers": {str(k): round(v, 4) for k, v in mult.items()}, "hist_rows": int(len(hist)), "hist_last_target_week": cal_last}
    out["info_json"] = np.array(json.dumps(info))
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + ".part")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **out)
        os.replace(tmp, cache_path)
    return out


def c_verdict(ll_lo: float | None, wape_lo: float | None) -> str:
    """事先寫定的判定：log loss 相對改善下界 > 0 且每週交易人數 WAPE 改善下界 > 0 → 有用（只看方向）；只有 WAPE 過 → 對彙總預測有用、對個人排序沒有；都沒過 → 沒有用。
    （log loss 過、WAPE 沒過的情形規則沒寫：標「只有個人排序過」，不是三種判定之一。）"""
    ll, wp = ll_lo is not None and ll_lo > 0, wape_lo is not None and wape_lo > 0
    if ll and wp:
        return "有用（只看方向）"
    if wp:
        return "對彙總預測有用、對個人排序沒有"
    if ll:
        return "只有個人排序過（規則沒寫的情形）"
    return "沒有用"


def _ci(e: Any) -> dict[str, float]:
    d = e.draws[np.isfinite(e.draws)]
    return {"value": float(e.point), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def c_metrics(a: dict[str, np.ndarray], week_groups: dict[str, np.ndarray], reps: int = 2000) -> dict[str, Any]:
    """a：八折評估列串起來的 rows 陣列（week＝原點週、y、cluster、p_base、p_cal、p_mult）。week_groups：群組名 → 以「目標週編號」索引的布林遮罩（節慶週、8 月、開市 ≤4 天）。
    (a) S1 log loss 相對基準的改善，配對群 bootstrap；(b) 每週交易人數的 WAPE 與各類週的 實際 ÷ 預期，4 週區塊的週區塊 bootstrap。"""
    import far_models as fm

    y = a["y"].astype(float)
    tw = a["week"] + 1
    assert_scope(np.zeros(len(tw), bool), tw, "C 指標的列")
    boot = fm.Boot(a["cluster"], reps)
    loss = {k: -(y * np.log(np.clip(a[f"p_{k}"], fj.EPS_FLOOR, 1 - fj.EPS_FLOOR)) + (1 - y) * np.log1p(-np.clip(a[f"p_{k}"], fj.EPS_FLOOR, 1 - fj.EPS_FLOOR))) for k in C_ARMS}
    n = boot.sums(np.ones(len(y)))
    est = {k: boot.ratio(boot.sums(loss[k]), n) for k in C_ARMS}
    uw, inv = np.unique(tw, return_inverse=True)
    A = np.bincount(inv, weights=y)
    E = {k: np.bincount(inv, weights=a[f"p_{k}"]) for k in C_ARMS}
    bb = fl.BlockBoot(uw, C_BLOCK, reps)
    wape = {k: bb.ratio(bb.sums(np.abs(A - E[k])), bb.sums(A)) for k in C_ARMS}
    res: dict[str, Any] = {"n_rows": int(len(y)), "n_weeks": int(len(uw)), "clusters": int(len(np.unique(a["cluster"]))), "reps": reps, "block": C_BLOCK,
                           "log_loss": {k: float(est[k].point) for k in C_ARMS}, "wape": {k: float(wape[k].point) for k in C_ARMS}, "arms": {}}
    gm = {g: week_groups[g][uw] for g in week_groups}
    for k in C_ARMS:
        ae = {"all": _ci(bb.ratio(bb.sums(A), bb.sums(E[k])))}
        for g, m in gm.items():
            ae[g] = {**_ci(bb.ratio(bb.sums(A * m), bb.sums(E[k] * m))), "n_weeks": int(m.sum())}
        ae["all"]["n_weeks"] = int(len(uw))
        res["arms"][k] = {"actual_over_expected": ae}
    for k in C_ARMS[1:]:
        ll_rel = fl.rel_est(est["base"], est[k])
        wp_rel = fl.rel_est(wape["base"], wape[k])
        grp_wape = {}
        for g, m in gm.items():
            if m.sum() >= 2:
                wb = bb.ratio(bb.sums(np.abs(A - E["base"]) * m), bb.sums(A * m))
                wk = bb.ratio(bb.sums(np.abs(A - E[k]) * m), bb.sums(A * m))
                grp_wape[g] = {"base": float(wb.point), "arm": float(wk.point), "rel_improvement": _ci(fl.rel_est(wb, wk)), "n_weeks": int(m.sum())}
        ll_ci, wp_ci = _ci(ll_rel), _ci(wp_rel)
        res["arms"][k].update({"log_loss_rel_improvement": ll_ci, "wape_rel_improvement": wp_ci, "wape_by_group": grp_wape, "verdict": c_verdict(ll_ci["lo"], wp_ci["lo"])})
    return res


def run_part_c(quick: bool, folds: tuple[str, ...] | None, reps: int) -> dict[str, Any]:
    import far_joint_tune as ft
    import far_train as tr  # 把執行緒設為 5

    t0 = time.time()
    jd, _p1 = ft.load_data(quick)
    out_dir = OUT_DIR / ("quick" if quick else "")
    folds = folds or tr.FOLDS
    for q in folds:
        if q not in tr.FOLDS:
            raise AssertionError(f"C 只能用 2020Q1–2021Q4 的折：{q}")
    parts, info = [], {}
    for q in folds:
        per = ft.period_fold_tune(jd, q)
        a = fold_s1_c(jd, per, out_dir / "c" / f"{q}.npz")
        inf = json.loads(str(a["info_json"])) if "info_json" in a else {}
        # 基準臂必須與 B 的 fold_s1（fj.s1_stage）逐列相同
        s1p = out_dir / "s1" / f"{q}.npz"
        if s1p.exists():
            with np.load(s1p, allow_pickle=False) as z:
                same = np.array_equal(z["rows"], a["rows"])
                inf["base_vs_s1_cache_max_abs_diff"] = float(np.abs(z["p_model"] - a["p_base"]).max()) if same else None
                if not same:
                    raise AssertionError("C 的評估列與 S1 快取不同")
        info[q] = inf
        pr = {k: a[k] for k in ("week", "y", "cluster", "p_base", "p_cal", "p_mult", "p_multrel")}
        assert_scope(jd.is_dh[a["rows"]], a["week"] + 1, f"C 折 {q} 的評估列")
        parts.append(pr)
        log(f"C：{q} 完成（{len(a['rows']):,} 列）")
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rc = rule_calendar(n_weeks_dense())
    groups = {"任一節慶週": rc.masks["任一節慶週"], "8 月": rc.masks["8 月"], "開市 ≤4 天": rc.open_days <= 4}
    res = c_metrics(cat, groups, reps)
    res["per_fold_log_loss_rel"] = {}
    for q, p in zip(folds, parts):
        n = len(p["y"])
        yy = p["y"].astype(float)
        ll = lambda pp: float((-(yy * np.log(np.clip(pp, fj.EPS_FLOOR, 1 - fj.EPS_FLOOR)) + (1 - yy) * np.log1p(-np.clip(pp, fj.EPS_FLOOR, 1 - fj.EPS_FLOOR)))).mean())  # noqa: E731
        res["per_fold_log_loss_rel"][q] = {k: (ll(p["p_base"]) - ll(p[f"p_{k}"])) / ll(p["p_base"]) for k in C_ARMS[1:]}
    res.update({"quick": quick, "folds": info, "features": CAL_FEATURES, "seconds": round(time.time() - t0), "peak_memory_gb": fj.peak_memory_gb(),
                "rule_closed_days_in_range": sorted(str(d) for d in rule_closed_days(range(2017, 2024)) if week_monday(1).date() <= d <= CUTOFF.date())})
    return res


# ---------------------------------------------------------------------------------------------
# 主圖（自包含 SVG）：列 = 日曆分類（附週數）、欄 = 結果、顏色 = 相對鄰近週的偏離
# ---------------------------------------------------------------------------------------------

INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d3"
NEUTRAL, NEG_END, POS_END = (247, 246, 242), (36, 104, 181), (201, 100, 24)
SVG_W = 940
CLIP_LOG = 0.5  # 顏色飽和：log 比 ±0.5（約 −39%、+65%）


def svg_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cell_color(effect_pct: float) -> tuple[str, str]:
    """發散色階，0 置中（以 log 比對稱）；回傳（填色, 文字色）。"""
    v = math.log1p(effect_pct / 100.0) if effect_pct > -100 else -CLIP_LOG
    t = min(abs(v) / CLIP_LOG, 1.0)
    end = POS_END if v > 0 else NEG_END
    rgb = tuple(round(a + (b - a) * t) for a, b in zip(NEUTRAL, end))
    lum = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255
    return "#%02x%02x%02x" % rgb, (INK if lum > 0.55 else "#ffffff")


def fmt_pct(x: float) -> str:
    return f"{x:+.1f}" if abs(x) < 10 else f"{x:+.0f}"


def heatmap_svg(cells: dict[str, dict[str, dict[str, Any]]], week_table: dict[str, dict[str, Any]], outcomes: list[dict[str, str]], title: str, subtitle: str) -> str:
    """cells[類別][結果代號] = A 部分的格子（status、effect_pct、p、fdr_pass、n_weeks）。"""
    lw, cw, ch, x0, y0 = 214, 58, 24, 16, 104
    ncol = len(outcomes)
    gap = 10
    n_rows = sum(len(cs) for _, cs in CAT_GROUPS)
    H = y0 + n_rows * ch + gap * (len(CAT_GROUPS) - 1) + 104
    W = max(SVG_W, x0 + lw + cw * ncol + 14)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{svg_escape(title)}" font-family="system-ui, -apple-system, \'Noto Sans TC\', \'Microsoft JhengHei\', sans-serif" font-size="12">',
         f'<defs><pattern id="few" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ecebe6"/><line x1="0" y1="0" x2="0" y2="6" stroke="#bdbcb5" stroke-width="2"/></pattern></defs>',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
         f'<text x="{x0}" y="24" font-size="15" font-weight="600" fill="{INK}">{svg_escape(title)}</text>',
         f'<text x="{x0}" y="44" font-size="11" fill="{INK2}">{svg_escape(subtitle)}</text>']
    for j, oc in enumerate(outcomes):
        o.append(f'<text x="{x0 + lw + cw * j + cw / 2}" y="{y0 - 10}" text-anchor="middle" fill="{INK2}" font-size="11">{svg_escape(oc["label"])}</text>')
    y = y0
    for gname, cs in CAT_GROUPS:
        o.append(f'<text x="{x0}" y="{y - 4}" font-size="10" fill="{INK2}">{svg_escape(gname)}</text>')
        for c in cs:
            n = week_table.get(c, {}).get("n_weeks", 0)
            o.append(f'<text x="{x0 + lw - 8}" y="{y + ch / 2 + 4}" text-anchor="end" fill="{INK}" font-size="11">{svg_escape(c)}（{n} 週）</text>')
            for j, oc in enumerate(outcomes):
                v = (cells.get(c, {}).get(oc["code"]) or {})
                x = x0 + lw + cw * j
                st = v.get("status")
                tip = f"{c}／{oc['label']}"
                if st == "ok":
                    fill, tx = cell_color(v["effect_pct"])
                    p, q = v["p"], v.get("q", 1.0)
                    pb, qb = v.get("p_block_used", p), v.get("q_block", q)
                    lo_b, hi_b = (v.get("block_lo_pct"), v.get("block_hi_pct")) if v.get("block_lo_pct") is not None else (v["band_lo_pct"], v["band_hi_pct"])
                    tip += (f"：{v['effect_pct']:+.1f}%（週置換帶 {v['band_lo_pct']:+.1f} 到 {v['band_hi_pct']:+.1f}；區塊置換帶 {lo_b:+.1f} 到 {hi_b:+.1f}）；"
                            f"p = {p:.3f}（區塊 {pb:.3f}）、q = {q:.3f}（區塊 {qb:.3f}）；有效事件週 {v['n_valid']}／{v['n_weeks']}")
                    stroke = f'stroke="{INK}" stroke-width="2.2"' if v.get("fdr_both") else (f'stroke="{INK2}" stroke-width="0.8" stroke-dasharray="2 2"' if max(p, pb) < 0.05 else 'stroke="none"')
                    fw = "700" if v.get("fdr_both") else "400"
                    o.append(f'<g><title>{svg_escape(tip)}</title><rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{fill}" {stroke}/>'
                             f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" fill="{tx}" font-size="11" font-weight="{fw}">{fmt_pct(v["effect_pct"])}</text></g>')
                elif st == "too_few":
                    num = f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" fill="{INK2}" font-size="10">{fmt_pct(v["effect_pct"])}</text>' if v.get("effect_pct") is not None else ""
                    o.append(f'<g><title>{svg_escape(tip)}：週數太少（{v.get("n_weeks")} &lt; {MIN_WEEKS}），不判定；只看方向</title><rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="url(#few)"/>{num}</g>')
                else:
                    o.append(f'<g><title>{svg_escape(tip)}：無法定義（有效事件週不足，或結果在對照期為 0／缺值）</title><rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="none" stroke="{GRID}"/></g>')
            y += ch
        y += gap
    # 圖例
    ly = y0 + n_rows * ch + gap * (len(CAT_GROUPS) - 1) + 8
    o.append(f'<text x="{x0}" y="{ly + 12}" font-size="11" fill="{INK2}">顏色 = 相對鄰近對照週的偏離（%，0 置中）：</text>')
    for i, v in enumerate((-40, -20, 0, 20, 40, 80)):
        fill, tx = cell_color(v)
        xx = x0 + 250 + i * 56
        o.append(f'<rect x="{xx}" y="{ly}" width="54" height="18" rx="2" fill="{fill}"/><text x="{xx + 27}" y="{ly + 13}" text-anchor="middle" font-size="10" fill="{tx}">{v:+d}%</text>' if v else
                 f'<rect x="{xx}" y="{ly}" width="54" height="18" rx="2" fill="{fill}"/><text x="{xx + 27}" y="{ly + 13}" text-anchor="middle" font-size="10" fill="{tx}">0</text>')
    ly2 = ly + 30
    o.append(f'<rect x="{x0}" y="{ly2}" width="34" height="16" rx="2" fill="#ecebe6" stroke="{INK}" stroke-width="2.2"/><text x="{x0 + 42}" y="{ly2 + 12}" font-size="10" fill="{INK2}">粗框加粗字 = 週置換與區塊置換都過 FDR 10%（BH）</text>')
    o.append(f'<rect x="{x0 + 290}" y="{ly2}" width="34" height="16" rx="2" fill="#ecebe6" stroke="{INK2}" stroke-width="0.8" stroke-dasharray="2 2"/><text x="{x0 + 332}" y="{ly2 + 12}" font-size="10" fill="{INK2}">虛線框 = 兩種 p 都 &lt; 0.05（沒過 FDR）</text>')
    o.append(f'<rect x="{x0 + 580}" y="{ly2}" width="34" height="16" rx="2" fill="url(#few)"/><text x="{x0 + 622}" y="{ly2 + 12}" font-size="10" fill="{INK2}">斜線 = 週數 &lt; {MIN_WEEKS}，不判定（數字只看方向）</text>')
    o.append(f'<text x="{x0}" y="{ly2 + 36}" font-size="10" fill="{INK2}">空框 = 有效事件週不足或結果缺值。探索性結果；週數小、類別重疊，數字只看方向與大小，不是已驗證的結論。</text>')
    o.append("</svg>")
    return "\n".join(o)


def svg_text_boxes(svg: str) -> list[tuple[float, float, float, float]]:
    """（測試用）每個 <text> 的粗估外框 (x_min, y_min, x_max, y_max)；寬度：全形字 = 字級、其他 = 0.6 × 字級。"""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg)
    out = []
    for t in root.iter("{http://www.w3.org/2000/svg}text"):
        txt = "".join(t.itertext())
        size = float(t.get("font-size", root.get("font-size", "12")))
        w = sum(size if ord(ch) > 0x2E80 else 0.6 * size for ch in txt)
        x, y = float(t.get("x")), float(t.get("y"))
        anchor = t.get("text-anchor", "start")
        x0 = x - (w if anchor == "end" else w / 2 if anchor == "middle" else 0)
        out.append((x0, y - size, x0 + w, y))
    return out


# ---------------------------------------------------------------------------------------------
# 輸出與 CLI
# ---------------------------------------------------------------------------------------------


def write_json_key(path: Path, key: str, value: Any) -> None:
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cur[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    os.replace(tmp, path)


def make_figure(a: dict[str, Any], out_path: Path) -> None:
    svg = heatmap_svg(a["cells"], a["week_table"], a["meta"]["outcomes"], "節慶與重點日期：相對鄰近週的偏離（探索）",
                      f"FAR-Trans 非 DH 客戶，目標週 2018-01-08 到 2021-12-26（{a['meta']['scope']['last_target_week']} 週）；鄰近 = 前後各 4 週的乾淨週；格子 = 事件週 log 比的平均，換成 %。")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FAR-Trans 探索：節慶與重點日期的事件研究（docs/far-calendar.md）")
    ap.add_argument("--part", required=True, choices=("A", "B", "C", "svg", "tables"))
    ap.add_argument("--quick", action="store_true", help="10%% 面板；輸出只放 outputs/far_calendar/quick/，不寫 docs/experiments/far_calendar.json")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--folds", default=None, help="B：逗號分隔的測試季（只能在 2020Q1–2021Q4）")
    ap.add_argument("--recipe", default=None, help="B：配方的槓桿代號（預設讀 far_train_dev.json 的 recipe.recipe）")
    ap.add_argument("--fill-recipe", action="store_true", help="B：配方快取缺的折（2020 四折）用 far_train.get_stage 補訓練（有快取就讀）；預設不補，只用已有的")
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    args = build_parser().parse_args(argv)
    reps = args.reps or (500 if args.quick else REPS)
    t0 = time.time()
    qdir = OUT_DIR / "quick"
    if args.part == "svg":
        a = json.loads(OUT_JSON.read_text(encoding="utf-8"))["A"]
        make_figure(a, FIG_DIR / "heatmap.svg")
        log(f"已寫 {FIG_DIR / 'heatmap.svg'}")
        return 0
    if args.part == "tables":
        for k, v in tables_md(json.loads(OUT_JSON.read_text(encoding="utf-8"))["A"]).items():
            print(f"<!-- {k} -->\n{v}\n")
        closed = {date.fromisoformat(x) for x in json.loads((OUT_DIR / "closure.json").read_text(encoding="utf-8"))["closed_days"]} | calendar_closed(range(2017, 2024))
        folds8 = tuple(f"{y}Q{q}" for y in (2020, 2021) for q in (1, 2, 3, 4))
        print(f"<!-- bweeks -->\n{b_expected_md(closed, folds8, folds8[4:])}\n")
        full = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for part, fn_ in (("B", b_tables_md), ("C", c_tables_md)):
            if part in full:
                for k, v in fn_(full[part]).items():
                    print(f"<!-- {k} -->\n{v}\n")
        return 0
    if args.part == "A":
        pdir = fp.OUT_DIR / ("quick" if args.quick else "")
        a = run_part_a(pdir, reps)
        a["meta"]["quick"] = bool(args.quick)
        a["meta"]["seconds"] = round(time.time() - t0)
        if args.quick:
            write_json_key(qdir / "far_calendar_quick.json", "A", a)
            make_figure(a, qdir / "heatmap.svg")
        else:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            (OUT_DIR / "closure.json").write_text(json.dumps({"closed_days": a["meta"]["closed_days_used"]}, ensure_ascii=False), encoding="utf-8")
            write_json_key(OUT_JSON, "A", a)
            make_figure(a, FIG_DIR / "heatmap.svg")
        log(f"A 完成（{time.time() - t0:.0f} 秒）：過 FDR 的格子 {len(a['fdr_passed'])} 個")
        return 0
    folds = tuple(f for f in args.folds.split(",") if f) if args.folds else None
    if args.part == "C":
        c = run_part_c(args.quick, folds, args.reps or (200 if args.quick else 2000))
        if args.quick:
            write_json_key(qdir / "far_calendar_quick.json", "C", c)
        else:
            write_json_key(OUT_JSON, "C", c)
        log(f"C 完成（{time.time() - t0:.0f} 秒）")
        return 0
    recipe = [c for c in args.recipe.split(",") if c] if args.recipe else None
    b = run_part_b(args.quick, folds, reps, recipe, args.fill_recipe)
    if args.quick:
        write_json_key(qdir / "far_calendar_quick.json", "B", b)
    else:
        write_json_key(OUT_JSON, "B", b)
    log(f"B 完成（{time.time() - t0:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
