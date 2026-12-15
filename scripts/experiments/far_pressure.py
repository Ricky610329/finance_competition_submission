"""FAR-Trans 探索（事先登錄）：部位壓力。客戶手上的部位，能不能預測他下週會不會賣？假設空間由緊到鬆逐層擬合，看哪一層在沒看過的時期預測得最好。
設計與事先登錄的規則：docs/far-pressure.md。只 import 既有的 far_*.py，不修改它們；不呼叫 LLM、不連網、不碰 ollama。

前置：面板要先建好。`uv run --with pyarrow python scripts/experiments/far_panel.py`（原始資料在 data/raw/glasgow_far_trans/x/FAR-Trans/，不進 git）
會寫出 data/curated/far_trans/{panel,customers,positions}.parquet；沒有這三個檔，A、B、B2 都無法載入資料（svg、auc 不需要面板）。

各部分（--part）：
    A    原始反應（不需要模型，數分鐘）
    B    假設空間 H0–H4 與 HG（要 torch；用 GPU 約 80 分鐘）
    B2   事後診斷：H2′ 的 EM 跑到收斂（要先有 B 的結果）
    auc  事後描述：每折內的 AUC（只讀 B 的折快取，不載入資料）
    svg  只讀 docs/experiments/far_pressure.json 重畫三張圖

    uv run --with pyarrow python scripts/experiments/far_pressure.py --part A [--quick]
    # B：CUDA 版（固定 torch 2.14.1+cu130）
    uv run --offline --with "torch==2.14.1+cu130" --with scikit-learn --with lightgbm --with pyarrow --with psutil \\
        --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \\
        python scripts/experiments/far_pressure.py --part B [--quick]
    # B：CPU 版（不固定 CUDA；數字可能和 GPU 版有微小差異，快取也因此視為不同設定）
    uv run --with torch --with scikit-learn --with lightgbm --with pyarrow --with psutil python scripts/experiments/far_pressure.py --part B --device cpu [--quick]
    uv run python scripts/experiments/far_pressure.py --part svg

寫檔規則：已發表的 docs/experiments/far_pressure.json 只在「完整的一次」才更新（B／B2／auc：八折全部、結果恰為 Y1 與 Y2；B 另外要 GBM 與線性階梯都開）。
部分執行（--folds 子集、--outcomes 只有 Y1、--no-gbm、--no-linear）只寫 outputs/far_pressure/ 的暫存檔，並在日誌說明沒有更新的原因（is_complete_run）。
折的快取（fold_*.npz 等）內嵌設定指紋（with_gbm、linear、裝置、是否做 split_half、CACHE_VERSION）：指紋不同就重算；沒有指紋的舊快取照用但會警告；--force 一律重算。

給別的程式用的介面（只需要 numpy，不需要 torch）：
    store = PressureStore(jd, raw_dir)                  # jd = far_joint.JointData；嚴格因果：第 t 週的特徵只用到第 t 週週日為止的價格與交易
    names, arr = store.components(rows)                 # rows = 面板列位置（整數陣列或布林遮罩）；arr 形狀 (len(rows), len(names))；沒有持倉價格的列 = NaN
    p = store.index(rows, theta)                        # theta = Theta(rho, h, lam, alpha) 或四元組；回傳壓力指數 P（市值加權的價值函數平均）

硬性範圍：目標週結束日 ≤ 2021-12-31（最後一個原點週 = 第 206 週）；不碰 2022 年；排除 DH 客戶；研究的進入點（A、B 的每個遮罩）都寫斷言。
PressureStore 本身是通用的（範圍由參數決定），本研究呼叫時傳 last_origin = 206、exclude_dh = True。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_train as tr  # noqa: E402  （必須在 import numpy 之前：它先設好 BLAS 執行緒上限 5）

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import far_calendar as fc  # noqa: E402
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402

tr.apply_threads()

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_pressure.json"
OUT_DIR = ROOT / "outputs" / "far_pressure"
FIG_DIR = ROOT / "docs" / "far-pressure"
CUTOFF = fc.CUTOFF  # 目標週結束日不得晚於 2021-12-31
LAST_ORIGIN = fc.last_target_week(CUTOFF) - 1  # 最後一個原點週 = 206（目標週 207 = 2021-12-20 到 12-26）；第 206 週的週日是 2021-12-19
SEED = 20261122
REPS, QUICK_REPS = 2000, 200

# ---- 事先登錄的設定（docs/far-pressure.md）-----------------------------------------------------
RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)  # 參考點 = (1 − ρ)·成本 + ρ·EMA
HALF_LIVES = (4, 13, 26, 52)  # EMA 的半衰期（週）
LAM_BOUNDS = (0.1, 10.0)  # 2026-11-21 在 B 完整資料之前放寬（原 0.2–5）；仍撞界就照實標記，不再放寬
ALPHA_BOUNDS = (0.05, 2.0)  # 原 0.3–1.5
X_CLIP_HI = 3.0  # x = 現價 ÷ 參考價 − 1 夾在 [−1, 3]（x > −1 本來就成立）；彙總用的各種報酬同樣夾在 [−1, 3]
RET_CLIP = (-1.0, 3.0)
RECENT_WEEKS = 13  # 「近況」視窗（含第 t 週在內的 13 週）
CTRL_NAMES = ["act_wk_4w", "act_wk_13w", "act_wk_52w", "weeks_since_last", "n_tx_13w", "n_pos", "hold_value_log", "buy_share_13w", "tenure_wk",
              "idx_ret_1w", "idx_ret_4w", "idx_vol_4w"]  # 控制變數 X：所有層共用，不含任何壓力成分（fm.Prep 對次數類取 log1p）
Y_NAMES = ("Y1", "Y2", "Y3", "Y4", "Y5")
Y_LABELS = {"Y1": "有賣出", "Y2": "有交易", "Y3": "有買進", "Y4": "有整檔賣光", "Y5": "有認賠賣出"}
COMPONENT_NAMES = [
    "r_cost_wmean", "r_cost_worst", "r_cost_largest", "r_peak_wmean", "r_peak_worst", "r_peak_largest", "r_ema13_wmean", "r_ema13_worst", "r_ema13_largest",
    "r_ema4_wmean", "r_ema26_wmean", "r_ema52_wmean", "d_unreal_1w", "d_unreal_4w", "drawdown", "stuck_weeks", "age_wmean", "streak_wmean", "streak_max",
    "max_share", "hhi", "loss_sale_13w", "avgdown_13w",
]
COMPONENT_LABELS = {
    "r_cost_wmean": "現價 ÷ 成本 − 1（市值加權）", "r_cost_worst": "現價 ÷ 成本 − 1（最差一檔）", "r_cost_largest": "現價 ÷ 成本 − 1（最大一檔）",
    "r_peak_wmean": "現價 ÷ 持有期間高點 − 1（市值加權）", "r_peak_worst": "現價 ÷ 持有期間高點 − 1（最差一檔）", "r_peak_largest": "現價 ÷ 持有期間高點 − 1（最大一檔）",
    "r_ema13_wmean": "現價 ÷ EMA(13 週) − 1（市值加權）", "r_ema13_worst": "現價 ÷ EMA(13 週) − 1（最差一檔）", "r_ema13_largest": "現價 ÷ EMA(13 週) − 1（最大一檔）",
    "r_ema4_wmean": "現價 ÷ EMA(4 週) − 1（市值加權）", "r_ema26_wmean": "現價 ÷ EMA(26 週) − 1（市值加權）", "r_ema52_wmean": "現價 ÷ EMA(52 週) − 1（市值加權）",
    "d_unreal_1w": "整體未實現損益率 近 1 週變化", "d_unreal_4w": "整體未實現損益率 近 4 週變化", "drawdown": "持股報酬指數相對自己歷史高點的回落", "stuck_weeks": "套牢時間（整體未實現損益 < 0 的連續週數）",
    "age_wmean": "持有週數（市值加權）", "streak_wmean": "連續虧損週數（市值加權）", "streak_max": "連續虧損週數（最久的一檔）", "max_share": "最大一檔市值占比", "hhi": "集中度 HHI",
    "loss_sale_13w": "近 13 週有認賠賣出", "avgdown_13w": "近 13 週在虧損時加碼",
}
BINARY_COMPONENTS = ("loss_sale_13w", "avgdown_13w")
STALL_BINS = (0, 1, 5, 14, 27)  # 套牢時間的固定分組下界：0、1–4、5–13、14–26、≥ 27 週


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 價值函數、參考價、壓力指數（純函式；手算驗證見 tests/test_far_pressure.py）
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Theta:
    """壓力指數的參數：參考價 R = (1 − rho)·成本 + rho·EMA_h；價值函數 v(x) = x^alpha（x ≥ 0）、−lam·(−x)^alpha（x < 0）。agg = wmean（市值加權平均）或 worst（最差一檔）。"""

    rho: float
    h: int
    lam: float
    alpha: float
    agg: str = "wmean"


def as_theta(theta: Any) -> Theta:
    return theta if isinstance(theta, Theta) else Theta(*theta)


def value_fn(x: np.ndarray, lam: float, alpha: float) -> np.ndarray:
    """v(x)：x ≥ 0 → x^α；x < 0 → −λ·(−x)^α。"""
    x = np.asarray(x, np.float64)
    return np.where(x >= 0, np.power(np.maximum(x, 0.0), alpha), -lam * np.power(np.maximum(-x, 0.0), alpha))


def reference_price(cost: np.ndarray, ema: np.ndarray, rho: float) -> np.ndarray:
    """R = (1 − ρ)·成本 + ρ·EMA。"""
    return (1.0 - rho) * np.asarray(cost, np.float64) + rho * np.asarray(ema, np.float64)


def x_from_q(q_c: np.ndarray, q_e: np.ndarray, rho: float) -> np.ndarray:
    """x = 現價 ÷ R − 1，用 q = 參考 ÷ 現價（q_c = 成本 ÷ 現價、q_e = EMA ÷ 現價）表示：R ÷ 現價 = (1 − ρ)·q_c + ρ·q_e。夾在 [−1, X_CLIP_HI]。"""
    r_over_p = (1.0 - rho) * np.asarray(q_c, np.float64) + rho * np.asarray(q_e, np.float64)
    return np.clip(1.0 / r_over_p - 1.0, -1.0, X_CLIP_HI)


def week_quantile_groups(week: np.ndarray, v: np.ndarray, n_groups: int = 10, min_rows: int = 50) -> np.ndarray:
    """分位在同一週內切：每週內把 v 依「平均名次」切成 n_groups 組（組 = floor(n_groups × (名次 − 0.5) ÷ 該週人數)）。
    平手（質量點，例如 r_peak = 0、單一持股占比 = 1）拿同一個平均名次，因此落在同一組、組的大小不均（事先寫定的平手規則；各組實際大小另報）。
    v 缺值或該週人數 < min_rows → −1。"""
    week = np.asarray(week, np.int64)
    v = np.asarray(v, np.float64)
    out = np.full(len(v), -1, np.int16)
    ok = np.isfinite(v)
    if not ok.any():
        return out
    df = pd.DataFrame({"w": week[ok], "v": v[ok]})
    rk = df.groupby("w")["v"].rank(method="average").to_numpy()
    n = df.groupby("w")["v"].transform("size").to_numpy()
    g = np.minimum((n_groups * (rk - 0.5) / n).astype(np.int64), n_groups - 1)
    g = np.where(n >= min_rows, g, -1)
    out[ok] = g.astype(np.int16)
    return out


def run_length(flag: np.ndarray) -> np.ndarray:
    """(C, W) 布林 → 每個位置「到這一週為止連續 True 的週數」（沿第 1 軸）。"""
    flag = np.asarray(flag, bool)
    c = np.cumsum(flag, axis=1)
    reset = np.maximum.accumulate(np.where(~flag, c, 0), axis=1)
    return (c - reset).astype(np.int32)


# ---------------------------------------------------------------------------------------------
# 持倉列（每檔持股、每個週末）的成分：持有期間高點、EMA、連續虧損週數
# ---------------------------------------------------------------------------------------------


def ema_tables(price: np.ndarray, half_lives: tuple[int, ...] = HALF_LIVES) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """每檔資產、每個半衰期的前綴和：Sn[a, k] = Σ_{j<k} v_j·p_j·u^j、Sd[a, k] = Σ_{j<k} v_j·u^j（u = 2^(1/h)，v = 這週有沒有價格）。
    第 j 週到第 t−1 週（含）的指數加權平均 = (Sn[t] − Sn[j]) ÷ (Sd[t] − Sd[j])：權重 0.5^((t−1−k)/h)，u 的次方在比值中消掉；缺價的週權重 0；只用到 t−1 週為止。"""
    A, W = price.shape
    valid = np.isfinite(price) & (price > 0)
    pz = np.where(valid, price, 0.0)
    j = np.arange(W, dtype=np.float64)
    out = {}
    for h in half_lives:
        u = np.power(2.0, j / float(h))[None, :]
        sd = np.zeros((A, W + 1))
        sn = np.zeros((A, W + 1))
        np.cumsum(valid * u, axis=1, out=sd[:, 1:])
        np.cumsum(pz * u, axis=1, out=sn[:, 1:])
        out[h] = (sn, sd)
    return out


@dataclass
class Pairs:
    """持有中、有價格的 (客戶, 週, 持股) 列，依 (客戶, 週, ISIN) 排序。所有欄位只用到該列週數（含）以前的價格與交易。"""

    W: int
    rk: np.ndarray  # 客戶 × W + 週
    cid: np.ndarray
    week: np.ndarray
    isin: np.ndarray
    units: np.ndarray
    cost: np.ndarray
    price: np.ndarray
    value: np.ndarray  # 單位數 × 現價
    r_cost: np.ndarray
    r_peak: np.ndarray
    r_ema: dict[int, np.ndarray]
    q_c: np.ndarray  # 成本 ÷ 現價
    q_e: dict[int, np.ndarray]  # EMA ÷ 現價（持有第一週沒有過去價格：退回成本）
    age: np.ndarray  # 持有週數（週 − 開始持有的週）
    streak: np.ndarray  # 連續幾週現價 < 成本（含本週）
    cost_open: np.ndarray

    def __len__(self) -> int:
        return len(self.rk)


def build_pairs(pos: pd.DataFrame, price: np.ndarray, W: int, last_origin: int, keep_cid: np.ndarray | None = None, exclude_open_cost: bool = False,
                half_lives: tuple[int, ...] = HALF_LIVES) -> Pairs:
    """持倉表（fp.build_panel 的 positions：cid、isin、week、units、avg_cost、open_week、cost_open）→ Pairs。
    只用週 ≤ last_origin 的列與價格欄（price[:, :last_origin + 1]）；keep_cid 給定時只留這些客戶；exclude_open_cost = True 時排除期初載入（成本是 2018-01-02 價）的持倉。
    一段持有（episode）= 同一 (客戶, ISIN, open_week) 的連續週；高點、EMA、連續虧損週數都只在這段持有期間內算。"""
    cid = pos["cid"].to_numpy(np.int64)
    week = pos["week"].to_numpy(np.int64)
    m = (week <= last_origin) & (pos["units"].to_numpy() > 0)
    if keep_cid is not None:
        m &= np.asarray(keep_cid, bool)[cid]
    if exclude_open_cost:
        m &= pos["cost_open"].to_numpy() == 0
    sub = pos[m]
    cid, week, isin = sub["cid"].to_numpy(np.int64), sub["week"].to_numpy(np.int64), sub["isin"].to_numpy(np.int64)
    ow, units, cost = sub["open_week"].to_numpy(np.int64), sub["units"].to_numpy(np.float64), sub["avg_cost"].to_numpy(np.float64)
    cost_open = sub["cost_open"].to_numpy() != 0
    o = np.lexsort((week, isin, cid))
    cid, week, isin, ow, units, cost, cost_open = cid[o], week[o], isin[o], ow[o], units[o], cost[o], cost_open[o]
    pm = np.asarray(price[:, : last_origin + 1], np.float64)  # 價格只到 last_origin 週為止
    n = len(cid)
    pr = pm[isin, week] if n else np.zeros(0)
    start = np.ones(n, bool)
    if n > 1:
        start[1:] = (cid[1:] != cid[:-1]) | (isin[1:] != isin[:-1]) | (ow[1:] != ow[:-1]) | (week[1:] != week[:-1] + 1)
    ep = np.cumsum(start) - 1
    ok = np.isfinite(pr) & (pr > 0) & (cost > 0)
    peak = pd.Series(pr).groupby(ep).cummax().to_numpy() if n else np.zeros(0)
    flag = ok & (pr < cost)
    c = np.cumsum(flag)
    reset = np.maximum.accumulate(np.where(~flag, c, np.where(start, c - 1, 0))) if n else np.zeros(0, np.int64)
    streak = (c - reset).astype(np.float64)
    tabs = ema_tables(pm, half_lives)
    q_c = np.where(ok, cost / np.where(ok, pr, 1.0), np.nan)
    q_e: dict[int, np.ndarray] = {}
    r_ema: dict[int, np.ndarray] = {}
    for h in half_lives:
        sn, sd = tabs[h]
        num = sn[isin, week] - sn[isin, ow]
        den = sd[isin, week] - sd[isin, ow]
        ema = np.where(den > 0.5, num / np.where(den > 0.5, den, 1.0), np.nan)
        q = np.where(np.isfinite(ema), ema / np.where(ok, pr, 1.0), q_c)  # 持有第一週（或過去全缺價）沒有 EMA：退回成本
        q_e[h] = q
    clip = lambda r: np.clip(r, RET_CLIP[0], RET_CLIP[1])  # noqa: E731
    k = ok
    sel = lambda a: a[k]  # noqa: E731
    out_cost = clip(1.0 / q_c[k] - 1.0)
    out_peak = np.clip(pr[k] / peak[k] - 1.0, RET_CLIP[0], 0.0)
    out_ema = {h: clip(1.0 / q_e[h][k] - 1.0) for h in half_lives}
    o2 = np.lexsort((isin[k], week[k], cid[k]))
    take = lambda a: a[o2]  # noqa: E731
    rk = cid[k] * W + week[k]
    pr_k = pr[k]
    return Pairs(W=W, rk=take(rk), cid=take(cid[k]), week=take(week[k]), isin=take(isin[k]), units=take(units[k]), cost=take(cost[k]), price=take(pr_k), value=take(units[k] * pr_k),
                 r_cost=take(out_cost), r_peak=take(out_peak), r_ema={h: take(v) for h, v in out_ema.items()}, q_c=take(q_c[k]), q_e={h: take(q_e[h][k]) for h in half_lives},
                 age=take((week[k] - ow[k]).astype(np.float64)), streak=take(sel(streak)), cost_open=take(cost_open[k]))


# ---------------------------------------------------------------------------------------------
# 客戶 × 週的矩陣：未實現損益率、套牢時間、報酬指數與回落、近況旗標
# ---------------------------------------------------------------------------------------------


@dataclass
class ClientWeek:
    unreal: np.ndarray  # (C, W) 整體未實現損益率（成本加權）；沒有有價格的持倉 = NaN
    d1: np.ndarray
    d4: np.ndarray
    stuck: np.ndarray  # 整體未實現損益 < 0 的連續週數
    drawdown: np.ndarray  # (報酬指數 ÷ 歷史最高) − 1 ≤ 0
    loss_sale: np.ndarray  # 近 13 週有認賠賣出
    avgdown: np.ndarray  # 近 13 週在虧損時加碼


def client_week_matrices(pairs: Pairs, price: np.ndarray, C: int, W: int, last_origin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(unreal, d1, d4, stuck)：整體未實現損益率（Σ單位數×(現價−成本) ÷ Σ單位數×成本）、近 1 週與 4 週的變化、整體損益 < 0 的連續週數。回落另見 drawdown_matrix。"""
    flat = pairs.cid * W + pairs.week
    pnl = np.bincount(flat, weights=pairs.units * (pairs.price - pairs.cost), minlength=C * W).reshape(C, W)
    cst = np.bincount(flat, weights=pairs.units * pairs.cost, minlength=C * W).reshape(C, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        unreal = np.where(cst > 0, pnl / cst, np.nan)
    d1 = np.full_like(unreal, np.nan)
    d4 = np.full_like(unreal, np.nan)
    d1[:, 1:] = unreal[:, 1:] - unreal[:, :-1]
    d4[:, 4:] = unreal[:, 4:] - unreal[:, :-4]
    stuck = run_length(np.where(np.isfinite(unreal), unreal < 0, False))
    return unreal, d1, d4, stuck


def drawdown_matrix(pairs: Pairs, price: np.ndarray, C: int, W: int, last_origin: int) -> np.ndarray:
    """「以期初單位數計的報酬指數」：第 w 週的報酬 = Σ 第 w−1 週的單位數 × (P_w − P_{w−1}) ÷ Σ 單位數 × P_{w−1}（只算兩週都有價格的持股；買賣造成的市值變動不算報酬）；
    指數 = 各週 (1 + 報酬) 連乘（沒有持股的週報酬 0）；回落 = 指數 ÷ 自己到第 t 週為止的歷史最高 − 1。第 t 週的值只用到第 t 週為止的價格與單位數。"""
    m = pairs.week + 1 <= last_origin
    cid, wk, isin = pairs.cid[m], pairs.week[m], pairs.isin[m]
    nxt = np.asarray(price, np.float64)[isin, wk + 1]
    good = np.isfinite(nxt) & (nxt > 0)
    cid, wk, nxt = cid[good], wk[good], nxt[good]
    u, p0 = pairs.units[m][good], pairs.price[m][good]
    flat = cid * W + wk + 1
    num = np.bincount(flat, weights=u * (nxt - p0), minlength=C * W).reshape(C, W)
    den = np.bincount(flat, weights=u * p0, minlength=C * W).reshape(C, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, num / den, 0.0)
    r = np.maximum(r, -0.99)
    lg = np.cumsum(np.log1p(r), axis=1)
    return np.exp(lg - np.maximum.accumulate(lg, axis=1)) - 1.0


def recent_flags(pairs: Pairs, ev: pd.DataFrame, A: int, C: int, W: int, last_origin: int, keep_cid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """近況旗標（C, W）：第 t 週往回 13 週（含第 t 週）有沒有 (a) 認賠賣出：賣出的持股在賣出前一週（w − 1）的現價 < 成本；(b) 虧損時加碼：買進的持股在 w − 1 週持有且現價 < 成本。
    期初載入（2018-01-02）不算交易。只用週 ≤ t 的交易，持股狀態用 w − 1 週的（與目標 Y5 同一個慣例：原點週 = 賣出週 − 1）。"""
    e_cid, e_isin, e_week = ev["cid"].to_numpy(np.int64), ev["isin"].to_numpy(np.int64), ev["week"].to_numpy(np.int64)
    side, is_open = ev["side"].to_numpy(), ev["is_open"].to_numpy().astype(bool)
    m = (~is_open) & (e_week >= 1) & (e_week <= last_origin)
    if keep_cid is not None:
        m &= np.asarray(keep_cid, bool)[e_cid]
    e_cid, e_isin, e_week, side = e_cid[m], e_isin[m], e_week[m], side[m]
    pkey = pairs.rk * A + pairs.isin
    q = (e_cid * W + (e_week - 1)) * A + e_isin
    i = np.minimum(np.searchsorted(pkey, q), max(len(pkey) - 1, 0))
    found = (pkey[i] == q) if len(pkey) else np.zeros(len(q), bool)
    neg = found & (pairs.r_cost[i] < 0) if len(pkey) else np.zeros(len(q), bool)
    out = []
    for s in (0, 1):  # 0 賣、1 買
        sel = neg & (side == s)
        cnt = np.bincount(e_cid[sel] * W + e_week[sel], minlength=C * W).reshape(C, W)
        cs = np.zeros((C, W + 1), np.int32)
        np.cumsum(cnt, axis=1, out=cs[:, 1:])
        t = np.arange(W)
        out.append((cs[:, t + 1] - cs[:, np.maximum(t - (RECENT_WEEKS - 1), 0)]) > 0)
    return out[0], out[1]


# ---------------------------------------------------------------------------------------------
# 客戶層級的彙總（每個 (客戶, 週) 一列）
# ---------------------------------------------------------------------------------------------


def group_spans(rk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """依 rk（已排序）切群：回傳（每群起點、每個元素的群編號、群數）。"""
    first = np.ones(len(rk), bool)
    first[1:] = rk[1:] != rk[:-1]
    starts = np.flatnonzero(first)
    return starts, np.cumsum(first) - 1, len(starts)


def aggregate_components(pairs: Pairs, cw: ClientWeek, dd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs → (群的 rk, 成分矩陣 (群數, K))。市值加權 = 單位數 × 現價占該列總市值（只算有價格的持股）；最差 = 最小；最大一檔 = 市值最大（平手取 ISIN 編號小的）。"""
    G = len(pairs)
    if G == 0:
        return np.zeros(0, np.int64), np.zeros((0, len(COMPONENT_NAMES)), np.float32)
    starts, gid, n_grp = group_spans(pairs.rk)
    tot = np.add.reduceat(pairs.value, starts)
    w = pairs.value / tot[gid]
    vmax = np.maximum.reduceat(pairs.value, starts)
    cand = np.flatnonzero(pairs.value == vmax[gid])
    _, fi = np.unique(gid[cand], return_index=True)
    big = cand[fi]  # 每群市值最大的那一檔（排序是 ISIN 遞增，所以取到的是平手裡 ISIN 最小的）
    wmean = lambda x: np.add.reduceat(w * x, starts)  # noqa: E731
    worst = lambda x: np.minimum.reduceat(x, starts)  # noqa: E731
    largest = lambda x: x[big]  # noqa: E731
    cid_g, week_g = pairs.cid[starts], pairs.week[starts]
    cols = {
        "r_cost_wmean": wmean(pairs.r_cost), "r_cost_worst": worst(pairs.r_cost), "r_cost_largest": largest(pairs.r_cost),
        "r_peak_wmean": wmean(pairs.r_peak), "r_peak_worst": worst(pairs.r_peak), "r_peak_largest": largest(pairs.r_peak),
        "r_ema13_wmean": wmean(pairs.r_ema[13]), "r_ema13_worst": worst(pairs.r_ema[13]), "r_ema13_largest": largest(pairs.r_ema[13]),
        "r_ema4_wmean": wmean(pairs.r_ema[4]), "r_ema26_wmean": wmean(pairs.r_ema[26]), "r_ema52_wmean": wmean(pairs.r_ema[52]),
        "d_unreal_1w": cw.d1[cid_g, week_g], "d_unreal_4w": cw.d4[cid_g, week_g], "drawdown": dd[cid_g, week_g], "stuck_weeks": cw.stuck[cid_g, week_g].astype(np.float64),
        "age_wmean": wmean(pairs.age), "streak_wmean": wmean(pairs.streak), "streak_max": np.maximum.reduceat(pairs.streak, starts),
        "max_share": vmax / tot, "hhi": np.add.reduceat(w * w, starts),
        "loss_sale_13w": cw.loss_sale[cid_g, week_g].astype(np.float64), "avgdown_13w": cw.avgdown[cid_g, week_g].astype(np.float64),
    }
    return pairs.rk[starts], np.column_stack([cols[k] for k in COMPONENT_NAMES]).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# 目標（Y1 到 Y5）：Y1、Y2、Y3 來自 jd；Y4、Y5 要看「任一持股」，從原始交易自己彙總
# ---------------------------------------------------------------------------------------------


def any_holding_outcomes(tx: pd.DataFrame, customers: pd.DataFrame, cfg: fp.Config, H: Any, pkey: np.ndarray, W: int, isins: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Y4：目標週 t+1 有「整檔賣光」（任一持股賣出量 ÷ 第 t 週持有量 ≥ 1 − 1e-4，定義照 fj.fraction_bin）；Y5：目標週賣出的任一持股，第 t 週報酬 < 0（持倉表的 ret）。
    tx = fp.load_raw 格式；排除期初載入；賣出量先依 (客戶, 週, ISIN) 加總。回傳與面板列（pkey = 客戶 × W + 週，遞增）對齊的兩個布林陣列。"""
    t = tx[tx["customerID"].isin(customers["customerID"]) & (tx["transactionType"] == "Sell")].copy()
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    t = t[t["date"] != cfg.open_date]
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    imap = pd.Series(np.arange(len(isins)), index=isins)
    df = pd.DataFrame({"cid": cmap[t["customerID"]].to_numpy().astype(np.int64), "w": fp.week_of(t["date"], cfg.start).astype(np.int64),
                       "isin": imap[t["ISIN"]].to_numpy().astype(np.int64), "u": t["units"].to_numpy(np.float64)})
    df = df.groupby(["cid", "w", "isin"], sort=True)["u"].sum().reset_index()
    orig = df["w"].to_numpy() - 1
    df = df[orig >= 0]
    orig = orig[orig >= 0]
    cid, isin, sold = df["cid"].to_numpy(), df["isin"].to_numpy(), df["u"].to_numpy()
    at = H.find(cid, orig, isin)
    held = np.where(at >= 0, H.units[np.maximum(at, 0)], 0.0)
    ret = np.where(at >= 0, H.ret[np.maximum(at, 0)], np.nan)
    full = fj.fraction_bin(sold, held) == 2
    loss = np.isfinite(ret) & (ret < 0)
    key = cid * W + orig
    pos = np.minimum(np.searchsorted(pkey, key), len(pkey) - 1)
    hit = pkey[pos] == key
    y4, y5 = np.zeros(len(pkey), bool), np.zeros(len(pkey), bool)
    y4[pos[hit & full]] = True
    y5[pos[hit & loss]] = True
    return y4, y5


# ---------------------------------------------------------------------------------------------
# 別的程式可以 import 的介面
# ---------------------------------------------------------------------------------------------


@dataclass
class PairView:
    """一批面板列的持倉列（numpy）：u = 列在這批裡的位置，q_c、q_e（半衰期 → 陣列）、share = 市值占比。"""

    n_rows: int
    u: np.ndarray
    q_c: np.ndarray
    q_e: dict[int, np.ndarray]
    share: np.ndarray
    has: np.ndarray  # 這批的每一列有沒有持倉


def pressure_P(view: PairView, theta: Theta) -> np.ndarray:
    """壓力指數 P = Σ 占比 × v(x)（wmean）或 v(最差一檔的 x)（worst）；沒有持倉的列 = NaN。"""
    th = as_theta(theta)
    x = x_from_q(view.q_c, view.q_e[th.h], th.rho)
    out = np.full(view.n_rows, np.nan)
    if th.agg == "worst":
        xm = np.full(view.n_rows, np.inf)
        np.minimum.at(xm, view.u, x)
        out[view.has] = value_fn(xm[view.has], th.lam, th.alpha)
        return out
    v = value_fn(x, th.lam, th.alpha)
    p = np.bincount(view.u, weights=view.share * v, minlength=view.n_rows)
    out[view.has] = p[view.has]
    return out


class PressureStore:
    """面板列的部位壓力成分與壓力指數。建構時一次算好全部列（嚴格因果）。

    jd：far_joint.JointData；raw_dir：原始資料夾（算 Y4、Y5 時才讀交易）；last_origin：最後一個原點週（None = 全部）；exclude_dh：True = DH 客戶的持倉與交易不進任何成分；
    exclude_open_cost：True = 期初載入（成本是 2018-01-02 價）的部位整檔排除（敏感度）。"""

    names = COMPONENT_NAMES

    def __init__(self, jd: Any, raw_dir: Path | str = fp.RAW_DIR, *, last_origin: int | None = None, exclude_dh: bool = False, exclude_open_cost: bool = False, tx: pd.DataFrame | None = None):
        t0 = time.time()
        self.jd, self.raw_dir, self._tx = jd, Path(raw_dir), tx
        self.W, self.A = int(jd.W), int(jd.A)
        self.last_origin = int(self.W - 2 if last_origin is None else last_origin)
        self.exclude_dh, self.exclude_open_cost = exclude_dh, exclude_open_cost
        keep = ~np.asarray(jd.ctx.is_dh, bool) if exclude_dh else None
        C = len(jd.ctx.customers)
        price = np.asarray(jd.ctx.price)[:, : self.last_origin + 1]
        self.pairs = build_pairs(jd.ctx.pos, price, self.W, self.last_origin, keep, exclude_open_cost)
        unreal, d1, d4, stuck = client_week_matrices(self.pairs, price, C, self.W, self.last_origin)
        dd = drawdown_matrix(self.pairs, price, C, self.W, self.last_origin)
        ls, ad = recent_flags(self.pairs, jd.ctx.ev, self.A, C, self.W, self.last_origin, keep)
        cw = ClientWeek(unreal, d1, d4, stuck, dd, ls, ad)
        grp_rk, comp = aggregate_components(self.pairs, cw, dd)
        pkey = jd.cid.astype(np.int64) * self.W + jd.week.astype(np.int64)
        self.pkey = pkey
        row = np.searchsorted(pkey, grp_rk)
        if len(grp_rk) and (row.max() >= len(pkey) or not np.array_equal(pkey[row], grp_rk)):
            raise AssertionError("有持倉的 (客戶, 週) 不在面板裡")
        self._comp = np.full((jd.n, len(COMPONENT_NAMES)), np.nan, np.float32)
        self._comp[row] = comp
        self.has_pairs = np.zeros(jd.n, bool)
        self.has_pairs[row] = True
        self.pair_row = np.searchsorted(pkey, self.pairs.rk)
        starts, gid, _ = group_spans(self.pairs.rk)
        tot = np.add.reduceat(self.pairs.value, starts) if len(self.pairs) else np.zeros(0)
        self.share = self.pairs.value / tot[gid] if len(self.pairs) else np.zeros(0)
        self.cw = cw
        log(f"PressureStore：{len(self.pairs):,} 個持倉列、{int(self.has_pairs.sum()):,} 個有持倉價格的面板列（共 {jd.n:,} 列；last_origin = {self.last_origin}；DH 排除 = {exclude_dh}；"
            f"期初成本排除 = {exclude_open_cost}）；{time.time() - t0:.0f} 秒")

    # ---- 介面 ----
    def _rows(self, rows: Any) -> np.ndarray:
        r = np.asarray(rows)
        return np.flatnonzero(r) if r.dtype == bool else r.astype(np.int64)

    def components(self, rows: Any) -> tuple[list[str], np.ndarray]:
        return list(COMPONENT_NAMES), self._comp[self._rows(rows)]

    def view(self, rows: Any) -> PairView:
        r = self._rows(rows)
        lo = np.searchsorted(self.pair_row, r, "left")
        hi = np.searchsorted(self.pair_row, r, "right")
        n = hi - lo
        u = np.repeat(np.arange(len(r)), n)
        idx = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
        return PairView(len(r), u, self.pairs.q_c[idx], {h: v[idx] for h, v in self.pairs.q_e.items()}, self.share[idx], n > 0)

    def index(self, rows: Any, theta: Any) -> np.ndarray:
        return pressure_P(self.view(rows), as_theta(theta))

    def outcomes(self) -> dict[str, np.ndarray]:
        """Y1 到 Y5（與面板列對齊的 0/1 陣列）。Y1 = has_sell、Y2 = y_trade、Y3 = has_buy；Y4、Y5 從原始交易彙總（任一持股）。"""
        if getattr(self, "_y", None) is None:
            jd = self.jd
            tx = self._tx if self._tx is not None else fp.load_raw(self.raw_dir)[0]
            y4, y5 = any_holding_outcomes(tx, jd.ctx.customers, jd.cfg, jd.H, self.pkey, self.W, jd.ctx.isins)
            self._y = {"Y1": jd.out.has_sell.astype(np.int8), "Y2": jd.y_trade.astype(np.int8), "Y3": jd.out.has_buy.astype(np.int8), "Y4": y4.astype(np.int8), "Y5": y5.astype(np.int8)}
        return self._y


# ---------------------------------------------------------------------------------------------
# 範圍與母體（研究的進入點：A、B 的每個遮罩都要過這裡）
# ---------------------------------------------------------------------------------------------


def assert_study_mask(jd: Any, mask: np.ndarray, name: str) -> None:
    """列遮罩的範圍斷言：不得含 DH、期初載入週當目標（目標週 ≥ 1）、目標週結束日晚於 2021-12-31（2022 年）的列。"""
    m = np.asarray(mask, bool)
    fc.assert_scope(jd.is_dh[m], jd.week[m] + 1, name, CUTOFF)
    if np.any(jd.split1[m] == 2):
        raise AssertionError(f"{name}：不得含測試期（split 2 = 2022 年）的列")


def study_population(jd: Any, store: PressureStore) -> np.ndarray:
    """母體 = 第 t 週週日持有至少一檔有價格的部位、非 DH、目標週在 2021-12-31 以前的面板列。"""
    scope = fc.scope_mask(jd.is_dh, jd.week + 1, CUTOFF)
    pop = store.has_pairs & scope
    assert_study_mask(jd, pop, "母體")
    return pop


def build_store(jd: Any, raw_dir: Path | str = fp.RAW_DIR, exclude_open_cost: bool = False) -> PressureStore:
    """本研究用的 store：last_origin = 206、DH 的持倉與交易不進任何成分。"""
    return PressureStore(jd, raw_dir, last_origin=LAST_ORIGIN, exclude_dh=True, exclude_open_cost=exclude_open_cost)


def y_matrix(store: PressureStore) -> np.ndarray:
    y = store.outcomes()
    return np.column_stack([y[k] for k in Y_NAMES]).astype(np.int8)


# ---------------------------------------------------------------------------------------------
# A：原始反應（不需要模型）。壓力成分分組 → Y1 到 Y5 的比率
# ---------------------------------------------------------------------------------------------

STALL_LABELS = ["0 週", "1–4 週", "5–13 週", "14–26 週", "≥ 27 週"]
MIN_GROUP_N = 30  # 組的列數 < 30 不當對照的兩端


def stall_groups(v: np.ndarray) -> np.ndarray:
    """套牢時間（週）→ 固定分組 0、1–4、5–13、14–26、≥ 27 週（質量點在 0，不用分位）。缺值 → −1。"""
    v = np.asarray(v, np.float64)
    g = np.searchsorted(np.asarray(STALL_BINS), v, side="right") - 1
    return np.where(np.isfinite(v), g, -1).astype(np.int16)


def component_groups(name: str, v: np.ndarray, week: np.ndarray, n_groups: int = 10) -> tuple[np.ndarray, int, list[str], str]:
    """一個成分的分組（組別陣列、組數、標籤、種類）。二元成分 = 0/1 兩組；套牢時間 = 固定 5 組；其餘 = 同週十分位。"""
    if name in BINARY_COMPONENTS:
        return np.where(np.isfinite(v), v > 0.5, -1).astype(np.int16), 2, ["沒有", "有"], "binary"
    if name == "stuck_weeks":
        return stall_groups(v), len(STALL_LABELS), STALL_LABELS, "category"
    return week_quantile_groups(week, v, n_groups), n_groups, [f"D{j + 1}" for j in range(n_groups)], "decile"


def group_sums(g: np.ndarray, ymat: np.ndarray, n_groups: int, unit: np.ndarray, n_units: int) -> np.ndarray:
    """(單位數, 組數, 1 + Y 個數)：每個單位（群或週）在每一組的 [列數, Y1 和, …]。"""
    ok = g >= 0
    flat = unit[ok].astype(np.int64) * n_groups + g[ok].astype(np.int64)
    out = np.empty((n_units, n_groups, 1 + ymat.shape[1]))
    out[..., 0] = np.bincount(flat, minlength=n_units * n_groups).reshape(n_units, n_groups)
    for j in range(ymat.shape[1]):
        out[..., 1 + j] = np.bincount(flat, weights=ymat[ok, j].astype(np.float64), minlength=n_units * n_groups).reshape(n_units, n_groups)
    return out


def boot_draws(boot: Any, S: np.ndarray) -> np.ndarray:
    """(單位, 組, 欄) 的單位總和 → bootstrap 抽樣值 (reps, 組, 欄)。"""
    K = S.shape[0]
    return (boot.W32 @ S.reshape(K, -1).astype(np.float32)).astype(np.float64).reshape(boot.reps, S.shape[1], S.shape[2])


def contrast_defs(n_groups: int, kind: str, n_pt: np.ndarray) -> dict[str, tuple[list[int], list[int]]]:
    """摘要對照（保留）：top_vs_bottom = 最高與最低的非空組（列數 ≥ MIN_GROUP_N）。主要的相對差是每組對參照組（ref_groups），見 rel_ref_entries。"""
    ok = np.flatnonzero(n_pt >= MIN_GROUP_N)
    out: dict[str, tuple[list[int], list[int]]] = {}
    if len(ok) >= 2:
        out["top_vs_bottom"] = ([int(ok[-1])], [int(ok[0])])
    return out


def ref_groups(n_groups: int, kind: str, n_pt: np.ndarray) -> list[int]:
    """主要相對差的參照組：十分位 = 第 5、6 組合併（中間組）；二元 = 「沒有」；固定分組（套牢時間、持股檔數）= 列數最多的組。"""
    if kind == "decile":
        return [4, 5]
    if kind == "binary":
        return [0]
    return [int(np.argmax(n_pt))]


def rel_ref_entries(pt: np.ndarray, cdr: np.ndarray | None, wdr: np.ndarray | None, ref: list[int]) -> list[dict[str, Any] | None]:
    """每一組的比率 ÷ 參照組的比率 − 1（Y1 到 Y5 的點估計；Y1 另帶客戶群與週區塊 bootstrap 95% 區間）。列數 < MIN_GROUP_N 的組與參照組本身 = None。"""
    out: list[dict[str, Any] | None] = []
    for j in range(pt.shape[0]):
        if pt[j, 0] < MIN_GROUP_N or j in ref:
            out.append(None)
            continue
        pv = contrast_values(pt, [j], ref)
        e: dict[str, Any] = {"rel": {Y_NAMES[k]: (float(pv[k]) if np.isfinite(pv[k]) else None) for k in range(len(Y_NAMES))}}
        if cdr is not None:
            e["ci_cluster_Y1"] = ci_of(contrast_values(cdr, [j], ref)[:, 0])
        if wdr is not None:
            e["ci_week_block_Y1"] = ci_of(contrast_values(wdr, [j], ref)[:, 0])
        out.append(e)
    return out


def contrast_values(S: np.ndarray, num: list[int], den: list[int]) -> np.ndarray:
    """相對差 = 分子組的比率 ÷ 分母組的比率 − 1，每個 Y 一個。S：(…, 組, 1 + Y)。"""
    a, b = S[..., num, :].sum(axis=-2), S[..., den, :].sum(axis=-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        ra = np.where(a[..., 0:1] > 0, a[..., 1:] / a[..., 0:1], np.nan)
        rb = np.where(b[..., 0:1] > 0, b[..., 1:] / b[..., 0:1], np.nan)
        return np.where(rb > 0, ra / rb - 1.0, np.nan)


def ci_of(d: np.ndarray) -> list[float | None]:
    d = d[np.isfinite(d)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) >= 20 else [None, None]


def perm_pvalue(week_S: np.ndarray, top: list[int], bot: list[int], reps: int, rng: np.random.Generator, y_col: int = 0) -> dict[str, Any]:
    """週內置換：每週內把 Y1 的正例隨機分到各組（保留該週各組人數與該週正例總數，所以整週共同的行情衝擊不影響虛無），統計量 = 對照兩端的比率差；雙尾 p。
    （同一位客戶在許多週重複出現，這個虛無對客戶內的相關是反保守的；主要推論看客戶群 bootstrap 與週區塊 bootstrap。）"""
    Wn, G, _ = week_S.shape
    n = week_S[..., 0].astype(np.int64)
    y = week_S[..., 1 + y_col].round().astype(np.int64)
    null = np.zeros((reps, G))
    for w in range(Wn):
        yw = int(y[w].sum())
        if n[w].sum() == 0 or yw == 0:
            continue
        if yw >= n[w].sum():
            null += n[w][None, :]
            continue
        null += rng.multivariate_hypergeometric(n[w], yw, size=reps)
    nt, nb = week_S[:, top, 0].sum(), week_S[:, bot, 0].sum()
    stat = week_S[:, top, 1 + y_col].sum() / nt - week_S[:, bot, 1 + y_col].sum() / nb
    dn = null[:, top].sum(1) / nt - null[:, bot].sum(1) / nb
    p = (1 + int((np.abs(dn) >= abs(stat) - 1e-15).sum())) / (1 + reps)
    return {"stat_rate_diff": float(stat), "p": float(p), "null_95": [float(np.percentile(dn, 2.5)), float(np.percentile(dn, 97.5))]}


@dataclass
class ABoots:
    """A 共用的重抽權重：客戶群（單位 = 群）與週區塊（單位 = 目標週，4 週一塊）。cl_code、wk_code 與「母體列」對齊（rows_pop）。"""

    cluster: Any
    week: Any
    cl_code: np.ndarray
    wk_code: np.ndarray


def make_boots(jd: Any, rows: np.ndarray, reps: int) -> ABoots:
    """rows = 母體列位置（整數）。"""
    cb = fm.Boot(jd.cluster[rows], reps, seed=SEED)
    wb = fl.BlockBoot(jd.week[rows] + 1, 4, reps, seed=SEED + 1)
    return ABoots(cb, wb, cb.code, wb.code)


def analyze_groups(g: np.ndarray, kind: str, n_groups: int, labels: list[str], y: np.ndarray, bt: ABoots, sub: np.ndarray, do_perm: bool, rng: np.random.Generator, perm_reps: int,
                   with_ci: bool = True) -> dict[str, Any]:
    """g：與子集 sub（母體列內的位置）對齊的組別（−1 = 不入組）；y：與 sub 對齊的 (n, 5) 結果。
    回傳各組列數與 Y1–Y5 比率，以及相對差（客戶群 bootstrap 與週區塊 bootstrap 的 95% 區間、週內置換 p）。"""
    S_cl = group_sums(g, y, n_groups, bt.cl_code[sub], bt.cluster.K)
    pt = S_cl.sum(0)
    n_pt = pt[:, 0]
    groups = [{"g": j, "label": labels[j], "n": int(n_pt[j]), "rate": {Y_NAMES[k]: (float(pt[j, 1 + k] / n_pt[j]) if n_pt[j] > 0 else None) for k in range(len(Y_NAMES))}} for j in range(n_groups)]
    res: dict[str, Any] = {"kind": kind, "groups": groups, "n_in_groups": int(n_pt.sum()), "n_dropped": int((g < 0).sum())}
    defs = contrast_defs(n_groups, kind, n_pt)
    ref = ref_groups(n_groups, kind, n_pt)
    res["ref_groups"] = ref
    res["contrast"] = {}
    cdr = boot_draws(bt.cluster, S_cl) if with_ci else None
    S_wk = group_sums(g, y, n_groups, bt.wk_code[sub], bt.week.K)
    wdr = boot_draws(bt.week, S_wk) if with_ci else None
    for grp, e in zip(groups, rel_ref_entries(pt, cdr, wdr, ref)):
        grp["rel_ref"] = e
    for cname, (num, den) in defs.items():
        point = contrast_values(pt, num, den)
        e: dict[str, Any] = {"num": num, "den": den, "rel": {Y_NAMES[k]: (float(point[k]) if np.isfinite(point[k]) else None) for k in range(len(Y_NAMES))}}
        if with_ci:
            cd, wd = contrast_values(cdr, num, den), contrast_values(wdr, num, den)
            e["ci_cluster"] = {Y_NAMES[k]: ci_of(cd[:, k]) for k in range(len(Y_NAMES))}
            e["ci_week_block"] = {Y_NAMES[k]: ci_of(wd[:, k]) for k in range(len(Y_NAMES))}
        if with_ci and do_perm and cname == "top_vs_bottom":
            e["perm_y1"] = perm_pvalue(S_wk, num, den, perm_reps, rng)
        res["contrast"][cname] = e
    return res


def grid2d(depth_g: np.ndarray, stall_g: np.ndarray, y: np.ndarray, bt: ABoots, sub: np.ndarray, n_depth: int = 5) -> dict[str, Any]:
    """深度（r_cost 市值加權，同週 5 分位）× 套牢時間（固定 5 組）→ Y1–Y5 比率與 Y1 的客戶群 bootstrap 區間。"""
    ns = len(STALL_LABELS)
    g = np.where((depth_g >= 0) & (stall_g >= 0), depth_g.astype(np.int64) * ns + stall_g, -1).astype(np.int16)
    S = group_sums(g, y, n_depth * ns, bt.cl_code[sub], bt.cluster.K)
    pt = S.sum(0)
    dr = boot_draws(bt.cluster, S)
    cells = []
    for d in range(n_depth):
        for s in range(ns):
            j = d * ns + s
            n = pt[j, 0]
            r1 = dr[:, j, 1] / np.where(dr[:, j, 0] > 0, dr[:, j, 0], np.nan)
            cells.append({"depth": d, "stall": s, "n": int(n), "rate": {Y_NAMES[k]: (float(pt[j, 1 + k] / n) if n > 0 else None) for k in range(len(Y_NAMES))}, "y1_ci": ci_of(r1)})
    return {"depth_label": "現價 ÷ 成本 − 1（市值加權）的同週 5 分位（1 = 最虧）", "stall_labels": STALL_LABELS, "cells": cells}


def table_all(jd: Any, comp: np.ndarray, rows_pop: np.ndarray, y: np.ndarray, bt: ABoots, mask: np.ndarray | None, regroup_mask: np.ndarray | None, rng: np.random.Generator,
              perm_reps: int, do_perm: bool, with_ci: bool = True, groups_cache: dict[str, tuple] | None = None) -> dict[str, Any]:
    """所有成分的表。comp：母體列 × 成分；mask：母體列內要用的列（None = 全部）；regroup_mask：不為 None 時，只用這些列重新切同週分位（活躍度分層）。
    groups_cache 給定時沿用主要分組（去掉疫情期間等只挑週的分層，不需要重新切分位）。"""
    week = jd.week[rows_pop]
    out: dict[str, Any] = {}
    for j, name in enumerate(COMPONENT_NAMES):
        if regroup_mask is not None:
            sel = np.flatnonzero(regroup_mask)
            g = np.full(len(rows_pop), -1, np.int16)
            gs, n_groups, labels, kind = component_groups(name, comp[sel, j], week[sel])
            g[sel] = gs
        elif groups_cache is not None and name in groups_cache:
            g, n_groups, labels, kind = groups_cache[name]
        else:
            g, n_groups, labels, kind = component_groups(name, comp[:, j], week)
            if groups_cache is not None:
                groups_cache[name] = (g, n_groups, labels, kind)
        if mask is not None:
            g = np.where(mask, g, -1).astype(np.int16)
        sub = np.arange(len(rows_pop))
        out[name] = analyze_groups(g, kind, n_groups, labels, y, bt, sub, do_perm, rng, perm_reps, with_ci)
    return out


def crash_table(jd: Any, store: PressureStore, pop: np.ndarray, ymat: np.ndarray, reps: int) -> dict[str, Any]:
    """疫情急跌（2020-02-24 到 2020-04-30）：急跌前一週（原點週 t0）持有部位的客戶，依 t0 的壓力成分分組（t0 當週橫斷面的十分位），
    看急跌期間（目標週與窗口重疊的各週）有沒有（任一週）賣出、交易、買進、整檔賣光、認賠賣出。"""
    W = jd.W
    cw = fc.covid_weeks(W)
    tw = np.flatnonzero(cw)
    if len(tw) == 0 or tw[0] < 1:
        return {"status": "no_window"}
    origins = tw - 1
    t0 = int(origins[0])
    rows0 = np.flatnonzero(pop & (jd.week == t0))
    if len(rows0) < 100:
        return {"status": "too_few", "n": int(len(rows0))}
    pkey = jd.cid.astype(np.int64) * W + jd.week
    flags = np.zeros((len(rows0), ymat.shape[1]), np.int8)
    for t in origins:
        q = jd.cid[rows0].astype(np.int64) * W + t
        i = np.minimum(np.searchsorted(pkey, q), len(pkey) - 1)
        hit = pkey[i] == q
        flags[hit] = np.maximum(flags[hit], ymat[i[hit]])
    _, comp = store.components(rows0)
    cb = fm.Boot(jd.cluster[rows0], reps, seed=SEED + 2)
    out: dict[str, Any] = {"status": "ok", "origin_week": t0, "origin_sunday": str(fp.week_end(t0, fp.Config().start)[0].date()), "n_clients": int(len(rows0)),
                           "target_weeks": [int(tw[0]), int(tw[-1])], "base_rate": {Y_NAMES[k]: float(flags[:, k].mean()) for k in range(len(Y_NAMES))}, "components": {}}
    rng = np.random.default_rng(SEED)
    for j, name in enumerate(COMPONENT_NAMES):
        g, n_groups, labels, kind = component_groups(name, comp[:, j], np.zeros(len(rows0), np.int64))
        S = group_sums(g, flags, n_groups, cb.code, cb.K)
        pt = S.sum(0)
        n_pt = pt[:, 0]
        res = {"kind": kind, "groups": [{"g": k, "label": labels[k], "n": int(n_pt[k]), "rate": {Y_NAMES[m]: (float(pt[k, 1 + m] / n_pt[k]) if n_pt[k] > 0 else None) for m in range(len(Y_NAMES))}}
                                      for k in range(n_groups)], "contrast": {}}
        defs = contrast_defs(n_groups, kind, n_pt)
        ref = ref_groups(n_groups, kind, n_pt)
        dr_all = boot_draws(cb, S)
        res["ref_groups"] = ref
        for grp, e in zip(res["groups"], rel_ref_entries(pt, dr_all, None, ref)):
            grp["rel_ref"] = e
        if defs:
            dr = dr_all
            for cname, (num, den) in defs.items():
                point = contrast_values(pt, num, den)
                cd = contrast_values(dr, num, den)
                res["contrast"][cname] = {"num": num, "den": den, "rel": {Y_NAMES[k]: (float(point[k]) if np.isfinite(point[k]) else None) for k in range(len(Y_NAMES))},
                                          "ci_cluster": {Y_NAMES[k]: ci_of(cd[:, k]) for k in range(len(Y_NAMES))}}
        out["components"][name] = res
    return out


def fold_sizes(jd: Any, pop: np.ndarray, ymat: np.ndarray) -> dict[str, Any]:
    """八折的擬合列、評估列與 Y1、Y2 的正例數（與 prep_fold 同一套遮罩；只算列數，不擬合任何東西）。"""
    out: dict[str, Any] = {}
    for q in FOLDS:
        per = ft.period_fold_tune(jd, q)
        fit, ev = (per.train | per.cal) & pop, per.ev & pop
        wmax = int(jd.week[per.train].max())
        out[q] = {"fit_rows": int(fit.sum()), "ev_rows": int(ev.sum()), "fit_pos_Y1": int(ymat[fit, 0].sum()), "ev_pos_Y1": int(ymat[ev, 0].sum()), "ev_pos_Y2": int(ymat[ev, 1].sum()),
                  "ev_clients": int(len(np.unique(jd.cid[ev]))), "inner_val_weeks": [wmax - INNER_VAL_WEEKS + 1, wmax]}
    return out


def run_part_a(jd: Any, store: PressureStore, raw_dir: Path | str, reps: int, perm_reps: int, quick: bool, store_open: PressureStore | None = None) -> dict[str, Any]:
    t0 = time.time()
    pop = study_population(jd, store)
    rows_pop = np.flatnonzero(pop)
    ymat_all = y_matrix(store)
    y = ymat_all[rows_pop]
    _, comp = store.components(rows_pop)
    bt = make_boots(jd, rows_pop, reps)
    rng = np.random.default_rng(SEED)
    week = jd.week[rows_pop]
    cov = fc.covid_weeks(jd.W)
    covid_target = cov[week + 1]
    covid_origin = cov[week]
    active = jd.panel["n_tx_13w"].to_numpy()[rows_pop] > 0
    res: dict[str, Any] = {"config": {"reps": reps, "perm_reps": perm_reps, "quick": quick, "last_origin": LAST_ORIGIN, "min_week_rows": 50, "deciles": 10,
                                      "covid_window": [str(fc.COVID[0].date()), str(fc.COVID[1].date())], "tie_rule": "平均名次；平手同組；各組實際列數另報"}}
    res["scope"] = {"pop_rows": int(len(rows_pop)), "pop_clients": int(len(np.unique(jd.cid[rows_pop]))), "pop_clusters": int(bt.cluster.K), "weeks": [int(week.min()), int(week.max())],
                    "rows_per_week_median": float(np.median(np.bincount(week)[np.bincount(week) > 0])), "base_rate": {Y_NAMES[k]: float(y[:, k].mean()) for k in range(len(Y_NAMES))},
                    "positives": {Y_NAMES[k]: int(y[:, k].sum()) for k in range(len(Y_NAMES))}, "active13_share": float(active.mean()), "covid_target_share": float(covid_target.mean())}
    cache: dict[str, tuple] = {}
    log("A：主要表（全部母體列）")
    res["main"] = table_all(jd, comp, rows_pop, y, bt, None, None, rng, perm_reps, True, True, cache)
    j_cost, j_stuck = COMPONENT_NAMES.index("r_cost_wmean"), COMPONENT_NAMES.index("stuck_weeks")
    d5 = week_quantile_groups(week, comp[:, j_cost], 5)
    res["grid2d"] = grid2d(d5, stall_groups(comp[:, j_stuck]), y, bt, np.arange(len(rows_pop)))
    strata: dict[str, Any] = {}
    log("A：敏感度（去掉疫情、只看疫情、活躍度分層）")
    strata["excl_covid"] = table_all(jd, comp, rows_pop, y, bt, ~(covid_target | covid_origin), None, rng, perm_reps, False, True, cache)
    strata["covid_only"] = table_all(jd, comp, rows_pop, y, bt, covid_target, None, rng, perm_reps, False, True, cache)
    strata["active13"] = table_all(jd, comp, rows_pop, y, bt, active, active, rng, perm_reps, False, True)
    strata["inactive13"] = table_all(jd, comp, rows_pop, y, bt, ~active, ~active, rng, perm_reps, False, True)
    res["strata"] = strata
    n_hold = np.bincount(store.pair_row, minlength=jd.n)[rows_pop]
    sub = np.arange(len(rows_pop))
    g_n = (np.minimum(n_hold, 5) - 1).astype(np.int16)
    ex_n = analyze_groups(g_n, "category", 5, ["1 檔", "2 檔", "3 檔", "4 檔", "≥ 5 檔"], y, bt, sub, False, rng, perm_reps, True)
    for g in ex_n["groups"]:
        g["active_share"] = float(active[g_n == g["g"]].mean()) if g["n"] > 0 else None
    g_sa = ((n_hold > 1).astype(np.int16) * 2 + active.astype(np.int16)).astype(np.int16)
    ex_sa = analyze_groups(g_sa, "category", 4, ["一檔・近 13 週沒交易", "一檔・近 13 週有交易", "多檔・沒交易", "多檔・有交易"], y, bt, sub, False, rng, perm_reps, True)
    res["extra"] = {"n_holdings": ex_n, "single_by_activity": ex_sa,
                    "note": "事後加入（看過 A 的主要表之後）：持股檔數本身是強訊號，且 max_share、HHI、持有週數的質量點在同週十分位裡落點隨週變動，這幾個成分的最高 ÷ 最低不是同週可比的數字"}
    res["fold_sizes"] = fold_sizes(jd, pop, ymat_all)
    res["grid2d_by_activity"] = {}
    for nm, m in (("active13", active), ("inactive13", ~active)):
        gd = np.full(len(rows_pop), -1, np.int16)
        gd[m] = week_quantile_groups(week[m], comp[m, j_cost], 5)
        res["grid2d_by_activity"][nm] = grid2d(gd, stall_groups(comp[:, j_stuck]), y, bt, np.arange(len(rows_pop)))
    log("A：疫情急跌前一週的壓力分組 × 急跌期間的行為")
    res["precrash"] = crash_table(jd, store, pop, ymat_all, reps)
    if store_open is not None:
        log("A：敏感度：排除期初載入的部位")
        pop2 = study_population(jd, store_open)
        rows2 = np.flatnonzero(pop2)
        _, comp2 = store_open.components(rows2)
        bt2 = make_boots(jd, rows2, reps)
        res["excl_open_cost"] = {"pop_rows": int(len(rows2)), "main": table_all(jd, comp2, rows2, ymat_all[rows2], bt2, None, None, rng, perm_reps, False, True)}
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ---------------------------------------------------------------------------------------------
# B：假設空間（H0 到 H4，另有對照 HG）。引擎（torch；沒有 torch 時只有 A 與特徵介面能用）
# ---------------------------------------------------------------------------------------------

FOLDS = tr.FOLDS  # 2020Q1–2021Q4 八折（= far_joint_tune.TUNE_FOLDS）
QUICK_FOLDS = ("2020Q4", "2021Q4")
INNER_VAL_WEEKS = 13  # 內部驗證 = 訓練遮罩最後 13 個原點週
SEEDS = (11, 22, 33)  # H3、H4 的三個固定種子（機率平均）
NET_HIDDEN = (16, 8)
NET_WD = 1e-3  # MLP 權重的 L2（Adam 的 weight_decay，作用在權重矩陣、不含偏差與線性部分）
NET_EMB_DIM = 8
NET_EMB_L2 = 1e-2  # 每位客戶向量的 L2：1e-2 × 擬合客戶向量平方範數的平均（加在平均負對數似然上）
NET_LR, NET_LR_LIN, NET_BATCH, NET_MAX_EPOCHS, NET_PATIENCE = 5e-3, 1e-3, 65536, 60, 5  # 線性部分（a、β，從 H0 暖啟動）用較小的學習率，免得最佳化的雜訊把暖啟動沖掉
TAU2_MAX = 25.0  # H2 的個人斜率變異數上限（單位：P 標準差的平方）
ALPHA_ITERS = 14  # α 的黃金分割搜尋次數（區間放寬後多 2 次）
OFFSET_FOLDS = 3  # 彈性控制 offset 的交叉擬合份數（依客戶群切）
OFFSET_SEED = SEED + 11
MODELS = ("H0p", "H1p", "H1wp", "H1xp", "H1bp", "H2p", "H3p", "H4p", "H0", "H1", "H1w", "H1b", "H2", "H3", "H4", "HG", "HG0")
LADDER_P = (("H1p", "H0p"), ("H1bp", "H1p"), ("H2p", "H1bp"), ("H3p", "H1bp"), ("H4p", "H3p"))  # 主要：每層對前一層（疊在彈性控制 offset 之上；事先寫定）
LADDER = (("H1", "H0"), ("H1b", "H1"), ("H2", "H1b"), ("H3", "H1b"), ("H4", "H3"))  # 次要：線性控制
EXTRA_PAIRS = (("H1xp", "H1p"), ("H1wp", "H1p"), ("H4p", "H2p"), ("HG", "H0p"), ("HG", "H4p"), ("HG", "H2p"), ("HG", "HG0"), ("HG0", "H0"), ("H0p", "H0"),
               ("H1w", "H1"), ("H4", "H2"), ("HG", "H0"))
H1_GATE_PAIRS = (("H1p", "H0p"), ("H1", "H0"))
H1_GATE = 0.005  # H1 對 H0 的相對改善門檻 0.5%
MAX_BAD_FOLDS = 1


def _torch() -> Any:
    import torch

    return torch


def pick_device(arg: str = "auto") -> str:
    torch = _torch()
    if arg != "auto":
        return arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def newton_logit(Z: Any, y: Any, beta0: Any | None = None, offset: Any | None = None, ridge: float = 1e-8, max_iter: int = 40, tol: float = 1e-9) -> tuple[Any, float]:
    """邏輯迴歸（負對數似然總和）的阻尼牛頓法。Z (n, k) 含截距欄；回傳 (係數, 負對數似然)。所有層（H0 到 H2）共用這個引擎。
    ridge × n 加在海森矩陣對角（只為了數值穩定，1e-8 量級可忽略）。收斂：牛頓減量 < tol × |nll|。"""
    torch = _torch()
    n, k = Z.shape
    b = torch.zeros(k, dtype=Z.dtype, device=Z.device) if beta0 is None else beta0.clone()
    off = 0.0 if offset is None else offset
    eye = torch.eye(k, dtype=Z.dtype, device=Z.device) * (ridge * n)

    def nll_of(bb: Any) -> Any:
        eta = Z @ bb + off
        return (torch.logaddexp(torch.zeros_like(eta), eta) - y * eta).sum()

    cur = nll_of(b)
    for _ in range(max_iter):
        eta = Z @ b + off
        p = torch.sigmoid(eta)
        g = Z.T @ (p - y)
        w = p * (1.0 - p)
        Hm = (Z * w[:, None]).T @ Z + eye
        step = torch.linalg.solve(Hm, g)
        dec = float((g * step).sum())
        if dec < tol * max(abs(float(cur)), 1.0):
            break
        t = 1.0
        while True:
            nb = b - t * step
            new = nll_of(nb)
            if float(new) <= float(cur) - 1e-4 * t * dec or t < 1e-6:
                break
            t *= 0.5
        b, cur = nb, new
    return b, float(cur)


class H1Engine:
    """H1 的擬合引擎。給定 (ρ, h, α)，b·P = b·G − (bλ)·L 對 (G, L) 是線性的，內層是凸的邏輯迴歸；λ = −(L 的係數) ÷ (G 的係數)，必須落在 LAM_BOUNDS，
    否則在邊界（λ = 0.2 或 5）上重擬合並標記「撞邊界」。α 用黃金分割在 ALPHA_BOUNDS 上一維搜尋。（x = 0 時 0^α = 0，這裡不需要對 α 的梯度，沒有 NaN 的問題。）"""

    def __init__(self, view: PairView, Zb: Any, y: Any, dev: str, agg: str = "wmean"):
        torch = _torch()
        f64 = torch.float64
        self.dev, self.agg, self.n = dev, agg, view.n_rows
        t = lambda a, dt=f64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
        self.u = t(view.u, torch.int64)
        self.q_c = t(view.q_c)
        self.q_e = {h: t(v) for h, v in view.q_e.items()}
        self.share = t(view.share)
        self.Zb, self.y = Zb, y
        self.base0: Any | None = None

    def _x(self, rho: float, h: int) -> Any:
        r_over_p = (1.0 - rho) * self.q_c + rho * self.q_e[h]
        return (1.0 / r_over_p - 1.0).clamp(-1.0, X_CLIP_HI)

    def gl(self, x: Any, alpha: float) -> tuple[Any, Any]:
        torch = _torch()
        if self.agg == "worst":
            xm = torch.full((self.n,), float("inf"), dtype=x.dtype, device=x.device).scatter_reduce(0, self.u, x, "amin", include_self=True)
            return xm.clamp(min=0.0).pow(alpha), (-xm).clamp(min=0.0).pow(alpha)
        G = torch.zeros(self.n, dtype=x.dtype, device=x.device).index_add_(0, self.u, self.share * x.clamp(min=0.0).pow(alpha))
        L = torch.zeros(self.n, dtype=x.dtype, device=x.device).index_add_(0, self.u, self.share * (-x).clamp(min=0.0).pow(alpha))
        return G, L

    def solve(self, G: Any, L: Any, init: Any | None) -> dict[str, Any]:
        torch = _torch()
        Zb = self.Zb
        k0 = Zb.shape[1]
        b0 = torch.zeros(k0, dtype=Zb.dtype, device=Zb.device) if init is None else init
        Z = torch.cat([Zb, G[:, None], L[:, None]], 1)
        beta, nll = newton_logit(Z, self.y, torch.cat([b0, torch.zeros(2, dtype=Zb.dtype, device=Zb.device)]))
        b, c = float(beta[-2]), float(beta[-1])
        lam = -c / b if b != 0 else float("nan")
        unc = {"b_unc": b, "lam_unc": lam}
        if b > 0 and LAM_BOUNDS[0] <= lam <= LAM_BOUNDS[1]:
            return {"nll": nll, "base": beta[:k0], "b": b, "lam": lam, "bound": "interior", **unc}
        best = None
        for lam_b, tag in zip(LAM_BOUNDS, ("lam_low", "lam_high")):
            Z1 = torch.cat([Zb, (G - lam_b * L)[:, None]], 1)
            bt, nl = newton_logit(Z1, self.y, torch.cat([b0, torch.zeros(1, dtype=Zb.dtype, device=Zb.device)]))
            if best is None or nl < best["nll"]:
                best = {"nll": nl, "base": bt[:k0], "b": float(bt[-1]), "lam": lam_b, "bound": tag, **unc}
        if b <= 0:  # 沒受限的 b 不是正的（符號和假設相反）：不是「λ 撞邊界」，另標；仍用邊界上的重擬合當估計
            best["bound"] = "b_nonpositive"
        return best

    def fit_cell(self, rho: float, h: int, init: Any | None = None, alpha_iters: int = ALPHA_ITERS) -> dict[str, Any]:
        x = self._x(rho, h)
        cache: dict[float, dict[str, Any]] = {}

        def f(a: float) -> float:
            G, L = self.gl(x, a)
            r = self.solve(G, L, init)
            cache[a] = r
            return r["nll"]

        lo, hi = ALPHA_BOUNDS
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
        fc_, fd_ = f(c), f(d)
        for _ in range(alpha_iters):
            if fc_ < fd_:
                hi, d, fd_ = d, c, fc_
                c = hi - gr * (hi - lo)
                fc_ = f(c)
            else:
                lo, c, fc_ = c, d, fd_
                d = lo + gr * (hi - lo)
                fd_ = f(d)
        a_best = c if fc_ < fd_ else d
        r = cache[a_best]
        r = dict(r)
        r["alpha"] = a_best
        tol_a = 0.01 * (ALPHA_BOUNDS[1] - ALPHA_BOUNDS[0])
        r["alpha_bound"] = "alpha_low" if a_best - ALPHA_BOUNDS[0] < tol_a else ("alpha_high" if ALPHA_BOUNDS[1] - a_best < tol_a else "interior")
        return r

    def fit_grid(self, init: Any | None = None, rhos: tuple[float, ...] = RHOS, hs: tuple[int, ...] = HALF_LIVES, alpha_iters: int = ALPHA_ITERS) -> dict[str, Any]:
        """ρ × h 的 20 格（ρ = 0 時 h 不起作用，4 格相同：只算一次再複製）。選擇 = 擬合期對數概似最大的格；平手（相對差 < 1e-9）取較小的 ρ、較小的 h。"""
        cells: dict[tuple[float, int], dict[str, Any]] = {}
        for rho in rhos:
            for h in hs:
                if rho == 0.0 and h != hs[0]:
                    cells[(rho, h)] = cells[(rho, hs[0])]
                    continue
                cells[(rho, h)] = self.fit_cell(rho, h, init, alpha_iters)
        best_key, best_nll = None, None
        for key, r in cells.items():
            if best_nll is None or r["nll"] < best_nll - 1e-9 * abs(best_nll):
                best_key, best_nll = key, r["nll"]
        return {"cells": cells, "best": best_key}


def fit_slopes(Zfix: Any, y: Any, Pcol: Any, cl: Any, m: int, beta0: Any, u0: Any | None = None, tau2: float = 1.0, em_rounds: int = 12, sweeps: int = 5, fix_beta: bool = False) -> dict[str, Any]:
    """H2：每位客戶自己的斜率 b_c = b + u_c，u_c ~ N(0, τ²)。經驗貝氏的兩步近似：
    給定 τ²，交替做 (1) 固定效果（含 b）的牛頓步（u_c·P 當偏移）、(2) 每位客戶 u_c 的牛頓步（懲罰 u_c²/2τ²；海森對角 = Σ p(1−p)P² + 1/τ²）；
    (3) EM 更新 τ² = 平均(u_c² + 事後變異數)，事後變異數 ≈ 1/海森對角。資料少的客戶，海森對角小、先驗主導，u_c → 0。fix_beta = True：只估 u 與 τ²（時段對半的穩定性用）。"""
    torch = _torch()
    dt, dv = Zfix.dtype, Zfix.device
    u = torch.zeros(m, dtype=dt, device=dv) if u0 is None else u0.clone()
    beta = beta0.clone()
    hist = []
    for _ in range(em_rounds):
        for _s in range(sweeps):
            if not fix_beta:
                beta, _ = newton_logit(Zfix, y, beta, offset=u[cl] * Pcol, max_iter=2)
            eta = Zfix @ beta + u[cl] * Pcol
            p = torch.sigmoid(eta)
            g = torch.zeros(m, dtype=dt, device=dv).index_add_(0, cl, (p - y) * Pcol) + u / tau2
            hh = torch.zeros(m, dtype=dt, device=dv).index_add_(0, cl, p * (1 - p) * Pcol * Pcol) + 1.0 / tau2
            u = u - (g / hh).clamp(-3.0, 3.0)
        eta = Zfix @ beta + u[cl] * Pcol
        p = torch.sigmoid(eta)
        hh = torch.zeros(m, dtype=dt, device=dv).index_add_(0, cl, p * (1 - p) * Pcol * Pcol) + 1.0 / tau2
        new = min(float((u * u + 1.0 / hh).mean()), TAU2_MAX)  # τ² 設上限，避免完全分離的客戶讓 EM 發散
        hist.append(new)
        done = abs(new - tau2) < 1e-3 * tau2
        tau2 = new
        if done:
            break
    eta = Zfix @ beta + u[cl] * Pcol
    nll = float((torch.logaddexp(torch.zeros_like(eta), eta) - y * eta).sum())
    return {"beta": beta, "u": u, "tau2": tau2, "tau2_hist": hist, "nll": nll}


class CompPrep:
    """壓力成分給神經網路用的前處理：週數類取 log1p、缺值補擬合列中位數並附缺值旗標、標準化、夾在 ±6 個標準差。"""

    LOG1P = ("stuck_weeks", "age_wmean", "streak_wmean", "streak_max")

    def __init__(self, names: list[str]):
        self.names = list(names)

    def _t(self, M: np.ndarray) -> np.ndarray:
        M = np.asarray(M, np.float64).copy()
        for j, c in enumerate(self.names):
            if c in self.LOG1P:
                M[:, j] = np.log1p(np.maximum(M[:, j], 0.0))
        return M

    def fit(self, M: np.ndarray) -> "CompPrep":
        T = self._t(M)
        self.med = np.nanmedian(T, axis=0)
        self.nan_cols = [j for j in range(T.shape[1]) if np.isnan(T[:, j]).any()]
        F = self._fill(T)
        self.mu, self.sd = F.mean(0), F.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def _fill(self, T: np.ndarray) -> np.ndarray:
        ind = np.isnan(T[:, self.nan_cols]).astype(np.float64) if self.nan_cols else np.empty((len(T), 0))
        return np.hstack([np.where(np.isnan(T), self.med, T), ind])

    def transform(self, M: np.ndarray) -> np.ndarray:
        F = self._fill(self._t(M))
        return np.clip((F - self.mu) / self.sd, -6.0, 6.0).astype(np.float32)


def client_index(fit_cid: np.ndarray, cid: np.ndarray) -> tuple[np.ndarray, int]:
    """客戶 → 在擬合客戶清單裡的序號（0 到 m−1）；沒出現在擬合列的客戶 → m（零向量／零斜率的位置）。回傳 (序號, m)。"""
    u = np.unique(fit_cid)
    i = np.minimum(np.searchsorted(u, cid), len(u) - 1)
    ok = (u[i] == cid) if len(u) else np.zeros(len(cid), bool)
    return np.where(ok, i, len(u)).astype(np.int64), len(u)


def _make_net(kx: int, kc: int, hidden: tuple[int, ...], emb_dim: int, n_emb: int, a0: float, beta0: np.ndarray, seed: int, zero_out: bool = False) -> Any:
    torch = _torch()
    nn = torch.nn

    class PressureNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(kx, 1)  # a + Zx·β（不屬於神經網路的權重衰減）
            self.emb = nn.Embedding(n_emb + 1, emb_dim) if emb_dim else None
            layers: list[Any] = []
            d = kc + emb_dim
            for hdim in hidden:
                layers += [nn.Linear(d, hdim), nn.ReLU()]
                d = hdim
            self.head = nn.Linear(d, 1)
            self.body = nn.Sequential(*layers)

        def forward(self, zx: Any, c: Any, ci: Any) -> Any:
            inp = c if self.emb is None else torch.cat([c, self.emb(ci)], 1)
            return self.lin(zx)[:, 0] + self.head(self.body(inp))[:, 0]

    torch.manual_seed(seed)
    net = PressureNet()
    with torch.no_grad():
        net.lin.weight.copy_(torch.as_tensor(beta0, dtype=torch.float32)[None, :])
        net.lin.bias.fill_(float(a0))
        if net.emb is not None:
            net.emb.weight.zero_()  # 零初始化：沒出現在擬合列的客戶（最後一列）永遠是零向量
        if zero_out:
            net.head.weight.zero_()
        else:
            net.head.weight.mul_(0.05)
        net.head.bias.zero_()
    return net


def _net_predict(net: Any, zx: Any, c: Any, ci: Any, batch: int = 262144) -> np.ndarray:
    torch = _torch()
    out = []
    with torch.no_grad():
        for i in range(0, len(zx), batch):
            out.append(torch.sigmoid(net(zx[i:i + batch], c[i:i + batch], ci[i:i + batch]).double()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_net(fit: dict[str, Any], val: dict[str, Any] | None, kx: int, kc: int, emb: bool, n_emb: int, a0: float, beta0: np.ndarray, seed: int, epochs: int | None, dev: str) -> tuple[Any, int, list[float]]:
    """H3（emb = False）與 H4（emb = True）的訓練。fit、val：{zx, c, ci, y}（torch 張量，已在 dev）。val 給定 = 早停（耐心 NET_PATIENCE，最多 NET_MAX_EPOCHS，取驗證 NLL 最低的 epoch 的權重）；
    epochs 給定 = 不早停、跑固定 epoch 數（重訓用）。回傳 (模型, 最佳 epoch 數, 驗證 NLL 歷史)。損失 = 平均負對數似然 + 客戶向量 L2（H4）；Adam、固定種子。"""
    torch = _torch()
    net = _make_net(kx, kc, NET_HIDDEN, NET_EMB_DIM if emb else 0, n_emb, a0, beta0, seed).to(dev)
    w_params = [p for n_, p in net.named_parameters() if n_.startswith(("body", "head")) and n_.endswith("weight")]
    b_params = [p for n_, p in net.named_parameters() if n_.startswith(("body", "head")) and n_.endswith("bias")]
    groups = [{"params": [net.lin.weight, net.lin.bias], "weight_decay": 0.0, "lr": NET_LR_LIN}, {"params": b_params, "weight_decay": 0.0}, {"params": w_params, "weight_decay": NET_WD}]
    if net.emb is not None:
        groups.append({"params": [net.emb.weight], "weight_decay": 0.0})
    opt = torch.optim.Adam(groups, lr=NET_LR)
    n = len(fit["y"])
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    best, best_ep, bad, hist = float("inf"), 0, 0, []
    best_state = None
    max_ep = epochs if epochs is not None else NET_MAX_EPOCHS

    def val_nll() -> float:
        p = _net_predict(net, val["zx"], val["c"], val["ci"])
        yv = val["y"].double().cpu().numpy()
        return float(np.mean(-(yv * np.log(np.clip(p, 1e-12, 1)) + (1 - yv) * np.log(np.clip(1 - p, 1e-12, 1)))))

    if val is not None and epochs is None:  # 第 0 個 epoch = 暖啟動的起點（≈ H0）；早停可以選「不訓練」，所以 H3、H4 在驗證列上不會比起點差
        best = val_nll()
        hist.append(best)
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    for ep in range(1, max_ep + 1):
        perm = torch.randperm(n, generator=gen, device=dev)
        net.train()
        for i in range(0, n, NET_BATCH):
            idx = perm[i:i + NET_BATCH]
            eta = net(fit["zx"][idx], fit["c"][idx], fit["ci"][idx])
            loss = bce(eta, fit["y"][idx])
            if net.emb is not None:
                loss = loss + NET_EMB_L2 * net.emb.weight[:-1].pow(2).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if net.emb is not None:
                with torch.no_grad():
                    net.emb.weight[-1].zero_()
        if val is not None and epochs is None:
            nll = val_nll()
            hist.append(nll)
            if nll < best - 1e-7:
                best, best_ep, bad = nll, ep, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= NET_PATIENCE:
                    break
    if epochs is None:
        if best_state is not None:
            net.load_state_dict(best_state)
        return net, best_ep, hist
    return net, epochs, hist


# ---------------------------------------------------------------------------------------------
# B：一折（一個結果）的擬合與評估
# ---------------------------------------------------------------------------------------------


def p_and_speed(store: PressureStore, jd: Any, pop_idx: np.ndarray, theta: Theta, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """rows（面板列）的壓力指數 P 與「速度」= P(第 t 週) − P(第 t−4 週)（同一客戶的前 4 週；缺 → 0）。全部用同一個 θ；P(t−4) 只用到第 t−4 週為止的資料。"""
    Pp = store.index(pop_idx, theta)
    Pfull = np.full(jd.n, np.nan)
    Pfull[pop_idx] = Pp
    P = Pfull[rows]
    prev = rows - 4
    prevc = np.maximum(prev, 0)
    ok = (prev >= 0) & (jd.cid[prevc] == jd.cid[rows]) & (jd.week[prevc] == jd.week[rows] - 4)
    P4 = np.where(ok, Pfull[prevc], np.nan)
    return P, np.where(np.isfinite(P4), P - P4, 0.0)


def row_nll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def assert_probs(p: np.ndarray, name: str) -> None:
    if not (np.isfinite(p).all() and (p > 0).all() and (p < 1).all()):
        raise AssertionError(f"{name}：機率不合法（有 NaN、≤ 0 或 ≥ 1）")


@dataclass
class FoldData:
    q: str
    fit_g: np.ndarray  # 擬合列（面板列位置）
    ev_g: np.ndarray
    val_in_fit: np.ndarray  # 擬合列內：內部驗證（訓練遮罩最後 13 個原點週）
    Zfit: np.ndarray  # fm.Prep 的輸出（float32，不含截距）
    Zev: np.ndarray
    Cfit: np.ndarray
    Cev: np.ndarray
    comp_fit: np.ndarray  # 未標準化的成分（HG 用）
    comp_ev: np.ndarray
    x_fit: np.ndarray
    x_ev: np.ndarray
    val_weeks: tuple[int, int]


def prep_fold(jd: Any, store: PressureStore, pop: np.ndarray, q: str, xall: np.ndarray, comp_all: np.ndarray) -> FoldData:
    """一折的遮罩、斷言、前處理。擬合列 = (訓練遮罩 ∪ 校準遮罩) ∩ 母體；評估列 = 測試季 ∩ 母體；內部驗證 = 訓練遮罩最後 13 個原點週（時間上在校準遮罩之前）。"""
    per = ft.period_fold_tune(jd, q)
    fit_m = (per.train | per.cal) & pop
    ev_m = per.ev & pop
    assert_study_mask(jd, fit_m, f"{q} 擬合列")
    assert_study_mask(jd, ev_m, f"{q} 評估列")
    if np.any(jd.is_dh[fit_m]) or np.any(jd.is_dh[ev_m]):
        raise AssertionError(f"{q}：擬合或評估列含 DH")
    fit_g, ev_g = np.flatnonzero(fit_m), np.flatnonzero(ev_m)
    if len(fit_g) == 0 or len(ev_g) == 0:
        raise AssertionError(f"{q}：沒有擬合列或評估列")
    if jd.t_end[fit_g].max() >= jd.t_start[ev_g].min():
        raise AssertionError(f"{q}：擬合列的目標週與評估列重疊")
    wmax = int(jd.week[per.train].max())
    val = per.train[fit_g] & (jd.week[fit_g] > wmax - INNER_VAL_WEEKS)
    if val.sum() == 0 or val.all():
        raise AssertionError(f"{q}：內部驗證列為空或佔全部")
    x_fit, x_ev = xall[fit_g], xall[ev_g]
    prep = fm.Prep(CTRL_NAMES).fit(x_fit)
    cp = CompPrep(COMPONENT_NAMES).fit(comp_all[fit_g])
    return FoldData(q, fit_g, ev_g, val, prep.transform(x_fit), prep.transform(x_ev), cp.transform(comp_all[fit_g]), cp.transform(comp_all[ev_g]), comp_all[fit_g], comp_all[ev_g],
                    x_fit, x_ev, (wmax - INNER_VAL_WEEKS + 1, wmax))


def logit_of(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def crossfit_logits(Xf: np.ndarray, y: np.ndarray, cluster: np.ndarray, rounds: int, feats: list[str], k: int = OFFSET_FOLDS, seed: int = OFFSET_SEED) -> tuple[np.ndarray, np.ndarray]:
    """交叉擬合的 LightGBM logit（只吃 X）：擬合列依客戶群（cluster）用固定種子切成 k 份，每份的 logit 由「另外 k−1 份」訓練的模型給（棵數 = rounds，不另外早停），
    所以擬合列的 offset 不是樣本內的（把某一份的標籤全部改掉，那一份的 offset 不變）。回傳 (每列的 logit, 每列所在的份)。feats 不得含任何壓力成分。"""
    import lightgbm as lgb

    bad = set(feats) & set(COMPONENT_NAMES)
    if bad:
        raise AssertionError(f"offset 只能吃控制變數 X，不得含壓力成分：{sorted(bad)}")
    uc = np.unique(cluster)
    perm = np.random.default_rng(seed).permutation(len(uc))
    part_of = np.empty(len(uc), np.int64)
    part_of[perm] = np.arange(len(uc)) % k
    part = part_of[np.searchsorted(uc, cluster)]
    params = {**fm.GBM_PARAMS, "objective": "binary", "metric": "binary_logloss", "deterministic": True, "force_row_wise": True}
    off = np.zeros(len(y))
    for j in range(k):
        tr = part != j
        bst = lgb.train(params, lgb.Dataset(Xf[tr], y[tr], feature_name=feats, free_raw_data=True), max(int(rounds), 1))
        off[~tr] = bst.predict(Xf[~tr], raw_score=True)
    return off, part


def fit_split_slope(Zb: Any, y: Any, P: Any, act: Any, init_base: Any, init_b: float) -> tuple[Any, float]:
    """H1x：斜率依「近 13 週有沒有交易」分兩個（P 的係數 b_active、b_inactive）；θ（也就是 P）固定。回傳 (係數 [基底…, b_active, b_inactive], NLL 總和)。"""
    torch = _torch()
    Z = torch.cat([Zb, (P * act)[:, None], (P * (1.0 - act))[:, None]], 1)
    b0 = torch.cat([init_base, torch.as_tensor([init_b, init_b], dtype=Zb.dtype, device=Zb.device)])
    return newton_logit(Z, y, b0)


def split_half_u(jd: Any, g: np.ndarray, Zfix: Any, yt: Any, Pcol: Any, beta: Any, dev: str) -> dict[str, Any]:
    """探索：擬合列依時間切成不重疊的兩段（目標週結束日 ≤ 2020-12-31；目標週開始日 ≥ 2021-01-01），固定 H1b′ 的固定效果係數、各自估個人斜率 u（同樣的 EB 收縮），
    比較同一位客戶在兩段的 u 的相關。相鄰折的相關是上界（擬合期大部分重疊）；這個版本的兩段資料完全不重疊。"""
    torch = _torch()
    y = yt.cpu().numpy()
    first = jd.t_end[g] <= pd.Timestamp("2020-12-31")
    second = jd.t_start[g] >= pd.Timestamp("2021-01-01")
    res: dict[str, Any] = {"first_rows": int(first.sum()), "second_rows": int(second.sum())}
    us = []
    for nm, m_ in (("first", first), ("second", second)):
        cid = jd.cid[g][m_]
        ci, m = client_index(cid, cid)
        mt = torch.as_tensor(m_, device=dev)
        fs = fit_slopes(Zfix[mt], yt[mt], Pcol[mt], torch.as_tensor(ci, dtype=torch.int64, device=dev), m, beta, fix_beta=True)
        us.append((np.unique(cid), fs["u"].cpu().numpy(), np.bincount(ci, weights=y[m_], minlength=m)))
        res[f"tau2_{nm}"] = fs["tau2"]
    common, ia, ib = np.intersect1d(us[0][0], us[1][0], return_indices=True)
    res["n_common"] = int(len(common))
    if len(common) > 10:
        x, z = us[0][1][ia], us[1][1][ib]
        rank = lambda v: pd.Series(v).rank().to_numpy()  # noqa: E731
        res["all"] = {"pearson": float(np.corrcoef(x, z)[0, 1]), "spearman": float(np.corrcoef(rank(x), rank(z))[0, 1])}
        both = (us[0][2][ia] >= 2) & (us[1][2][ib] >= 2)
        res["events_ge2_both"] = {"n": int(both.sum())}
        if both.sum() > 10:
            res["events_ge2_both"].update({"pearson": float(np.corrcoef(x[both], z[both])[0, 1]), "spearman": float(np.corrcoef(rank(x[both]), rank(z[both]))[0, 1])})
    return res


def run_fold_outcome(jd: Any, store: PressureStore, pop_idx: np.ndarray, fd: FoldData, y_all: np.ndarray, yname: str, dev: str, quick: bool, seeds: tuple[int, ...] = SEEDS,
                     with_gbm: bool = True, light: bool = False, linear: bool = True, split_half: bool = False) -> dict[str, Any]:
    """一折、一個結果。
    主要（′）：先用 HG0（LightGBM 只吃 X）給擬合列「交叉擬合」的 logit（offset），H0′ = a + s·offset；H1′、H1b′、H2′ = H0′ 再加對應的 g(壓力)；H3′、H4′ 的線性部分 = a + s·offset（暖啟動自 H0′）；H1x′ = H1′ 的斜率依近 13 週有沒有交易分兩個。
    次要（線性控制）：H0 到 H4，用 X 當線性控制。另有 HG、HG0。light = True：只做線性的 H0 與 H1（「排除期初載入部位」的敏感度用）。linear = False：不做次要的線性版（省時間）。"""
    torch = _torch()
    f64, f32 = torch.float64, torch.float32
    t_start = time.time()
    y_fit = y_all[fd.fit_g].astype(np.float64)
    y_ev = y_all[fd.ev_g].astype(np.float64)
    nf = len(y_fit)
    tt = lambda a, dt=f64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
    yt = tt(y_fit)
    out: dict[str, Any] = {"nll": {}, "fit_nll": {}, "diag": {}}
    tm: dict[str, float] = {}
    proper = ~fd.val_in_fit
    cid_fit = jd.cid[fd.fit_g]
    view_fit = store.view(fd.fit_g)
    j_stuck = COMPONENT_NAMES.index("stuck_weeks")
    j_act = CTRL_NAMES.index("n_tx_13w")
    for sfx in ("", "p"):
        out[f"h2{sfx}_cid"], out[f"h2{sfx}_u"] = np.zeros(0, np.int64), np.zeros(0, np.float32)

    def finish() -> dict[str, Any]:
        out["ev_g"] = fd.ev_g.astype(np.int64)
        out["y_ev"] = y_ev.astype(np.int8)
        out["cluster_ev"] = jd.cluster[fd.ev_g].astype(np.int64)
        out["week_ev"] = jd.week[fd.ev_g].astype(np.int32)
        out["diag"]["sizes"] = {"fit": int(nf), "val_inner": int((~proper).sum()), "ev": int(len(y_ev)), "fit_pos": int(y_fit.sum()), "ev_pos": int(y_ev.sum()),
                                "fit_pos_rate": float(y_fit.mean()), "ev_pos_rate": float(y_ev.mean()), "val_weeks": list(fd.val_weeks)}
        out["diag"]["seconds"] = {k: round(v, 1) for k, v in tm.items()}
        out["diag"]["seconds"]["total"] = round(time.time() - t_start, 1)
        return out

    def ev_nll(name: str, eta: np.ndarray) -> None:
        p = 1.0 / (1.0 + np.exp(-eta))
        assert_probs(p, f"{yname}/{fd.q}/{name}（logit 範圍 {np.nanmin(eta):.1f} 到 {np.nanmax(eta):.1f}）")
        out["nll"][name] = row_nll(y_ev, p).astype(np.float32)

    # ---- HG0（只吃 X）：評估列的預測 + 擬合列的交叉擬合 offset；HG（X + 全部壓力成分）----
    off_fit = off_ev = None
    t0 = time.time()
    if with_gbm and not light:
        for gname, use_comp in (("HG", True), ("HG0", False)):
            feats = [*CTRL_NAMES, *(COMPONENT_NAMES if use_comp else [])]
            Xf = np.hstack([fd.x_fit, fd.comp_fit] if use_comp else [fd.x_fit]).astype(np.float32)
            Xe = np.hstack([fd.x_ev, fd.comp_ev] if use_comp else [fd.x_ev]).astype(np.float32)
            pg, best_it, top = fit_gbm_es(Xf, y_fit, proper, Xe, feats)
            assert_probs(pg, f"{yname}/{fd.q}/{gname}")
            out["nll"][gname] = row_nll(y_ev, pg).astype(np.float32)
            out["diag"][gname.lower()] = {"best_iteration": best_it, "top_gain": top}
            if gname == "HG0":
                off_ev = logit_of(pg)  # 評估列：用全部擬合列訓練的 HG0
                off_fit, part = crossfit_logits(Xf, y_fit, jd.cluster[fd.fit_g], best_it, feats)
                out["diag"]["offset"] = {"rounds": best_it, "folds": OFFSET_FOLDS, "fit_logit_mean": float(off_fit.mean()), "ev_logit_mean": float(off_ev.mean()),
                                         "fit_logit_sd": float(off_fit.std()), "ev_logit_sd": float(off_ev.std()), "part_sizes": [int((part == j).sum()) for j in range(OFFSET_FOLDS)]}
    tm["HG"] = time.time() - t0

    def run_chain(sfx: str, Zfit_np: np.ndarray, Zev_np: np.ndarray, is_light: bool = False, do_split: bool = False) -> None:
        """一條假設階梯。sfx = "" 是線性控制（H0 到 H4）；"p" 是疊在 HG0 的交叉擬合 offset 之上（H0′ 到 H4′，加 H1x′）。"""
        nm = lambda m: m + sfx  # noqa: E731
        dk = lambda m: (m + sfx).lower()  # noqa: E731
        kx = Zfit_np.shape[1]
        Zb = tt(np.hstack([np.ones((nf, 1)), Zfit_np]))
        Zev = tt(np.hstack([np.ones((len(y_ev), 1)), Zev_np]))
        # H0
        t0 = time.time()
        b0, nll0 = newton_logit(Zb, yt)
        out["fit_nll"][nm("H0")] = nll0 / nf
        ev_nll(nm("H0"), (Zev @ b0).cpu().numpy())
        tm[nm("H0")] = time.time() - t0
        # H1：θ 的格點與連續參數
        t0 = time.time()
        eng = H1Engine(view_fit, Zb, yt, dev, "wmean")
        grid = eng.fit_grid(init=b0)
        key = grid["best"]
        r1 = grid["cells"][key]
        th1 = Theta(key[0], key[1], r1["lam"], r1["alpha"], "wmean")
        out["fit_nll"][nm("H1")] = r1["nll"] / nf
        P_ev, _ = p_and_speed(store, jd, pop_idx, th1, fd.ev_g)
        ev_nll(nm("H1"), (Zev @ r1["base"]).cpu().numpy() + r1["b"] * P_ev)
        G, L = eng.gl(eng._x(th1.rho, th1.h), th1.alpha)
        P_fit_t = G - th1.lam * L
        P_fit_np = store.index(fd.fit_g[: min(2000, nf)], th1)
        if not np.allclose(P_fit_t[: len(P_fit_np)].cpu().numpy(), P_fit_np, atol=1e-9):
            raise AssertionError("torch 與 numpy 算出的壓力指數不一致")
        cells = {f"{k[0]}|{k[1]}": {"ll": -v["nll"] / nf, "alpha": v["alpha"], "lam": v["lam"], "b": v["b"], "bound": v["bound"], "alpha_bound": v["alpha_bound"]} for k, v in grid["cells"].items()}
        out["diag"][dk("H1")] = {"theta": {"rho": th1.rho, "h": th1.h, "lam": th1.lam, "alpha": th1.alpha, "b": r1["b"], "lam_bound": r1["bound"], "alpha_bound": r1["alpha_bound"],
                                           "b_unc": r1["b_unc"], "lam_unc": r1["lam_unc"]}, "cells": cells}
        tm[nm("H1")] = time.time() - t0
        if is_light:
            return
        # H1w：最差一檔的彙總（次要；沿用 H1 選到的 ρ、h，重配 λ、α、b）
        t0 = time.time()
        engw = H1Engine(view_fit, Zb, yt, dev, "worst")
        rw = engw.fit_cell(th1.rho, th1.h, init=b0)
        thw = Theta(th1.rho, th1.h, rw["lam"], rw["alpha"], "worst")
        Pw_ev, _ = p_and_speed(store, jd, pop_idx, thw, fd.ev_g)
        out["fit_nll"][nm("H1w")] = rw["nll"] / nf
        ev_nll(nm("H1w"), (Zev @ rw["base"]).cpu().numpy() + rw["b"] * Pw_ev)
        out["diag"][dk("H1w")] = {"lam": rw["lam"], "alpha": rw["alpha"], "b": rw["b"], "lam_bound": rw["bound"]}
        del engw, eng
        tm[nm("H1w")] = time.time() - t0
        # H1b：+ 速度、套牢時間
        t0 = time.time()
        P_fit, sp_fit = p_and_speed(store, jd, pop_idx, th1, fd.fit_g)
        P_ev, sp_ev = p_and_speed(store, jd, pop_idx, th1, fd.ev_g)
        if not (np.isfinite(P_fit).all() and np.isfinite(P_ev).all()):
            raise AssertionError("母體列的壓力指數有缺值")
        st_fit, st_ev = np.log1p(np.maximum(fd.comp_fit[:, j_stuck].astype(np.float64), 0.0)), np.log1p(np.maximum(fd.comp_ev[:, j_stuck].astype(np.float64), 0.0))
        Zfix = torch.cat([Zb, tt(np.column_stack([P_fit, sp_fit, st_fit]))], 1)
        Zfix_ev = torch.cat([Zev, tt(np.column_stack([P_ev, sp_ev, st_ev]))], 1)
        bb, nllb = newton_logit(Zfix, yt, torch.cat([r1["base"], tt([r1["b"], 0.0, 0.0])]))
        out["fit_nll"][nm("H1b")] = nllb / nf
        ev_nll(nm("H1b"), (Zfix_ev @ bb).cpu().numpy())
        k0 = Zb.shape[1]
        out["diag"][dk("H1b")] = {"b": float(bb[k0]), "gamma_speed": float(bb[k0 + 1]), "gamma_stall": float(bb[k0 + 2]), "speed_missing_share": float(np.mean(sp_fit == 0.0))}
        tm[nm("H1b")] = time.time() - t0
        # H1x（只在 ′ 的階梯）：斜率依近 13 週有沒有交易分兩個，θ 固定為 H1′ 選到的
        if sfx == "p":
            t0 = time.time()
            a_fit, a_ev = (fd.x_fit[:, j_act] > 0).astype(np.float64), (fd.x_ev[:, j_act] > 0).astype(np.float64)
            bx, nllx = fit_split_slope(Zb, yt, tt(P_fit), tt(a_fit), r1["base"], r1["b"])
            out["fit_nll"]["H1xp"] = nllx / nf
            eta_x = (Zev @ bx[:k0]).cpu().numpy() + float(bx[k0]) * P_ev * a_ev + float(bx[k0 + 1]) * P_ev * (1 - a_ev)
            ev_nll("H1xp", eta_x)
            out["diag"]["h1xp"] = {"b_active": float(bx[k0]), "b_inactive": float(bx[k0 + 1]), "b_shared_h1p": r1["b"], "active_share_fit": float(a_fit.mean()), "active_share_ev": float(a_ev.mean())}
            tm["H1xp"] = time.time() - t0
        # H2：每位客戶自己的斜率（經驗貝氏收縮）
        t0 = time.time()
        cl_fit, m = client_index(cid_fit, cid_fit)
        cl_t = torch.as_tensor(cl_fit, dtype=torch.int64, device=dev)
        p_sd = max(float(np.std(P_fit)), 1e-6)  # 個人斜率的單位 = 每個 P 的標準差（H1 的 λ、α 放寬後 P 的尺度可以很大；不標準化時 EM 會讓少數客戶的 u 跑掉）
        Pcol = tt(P_fit / p_sd)
        fs = fit_slopes(Zfix, yt, Pcol, cl_t, m, bb)
        cl_ev, _ = client_index(cid_fit, jd.cid[fd.ev_g])
        u_pad = np.r_[fs["u"].cpu().numpy(), 0.0]
        out["fit_nll"][nm("H2")] = fs["nll"] / nf
        ev_nll(nm("H2"), (Zfix_ev @ fs["beta"]).cpu().numpy() + u_pad[cl_ev] * P_ev / p_sd)
        uu = fs["u"].cpu().numpy()
        n_rows_c = np.bincount(cl_fit, minlength=m)
        out["diag"][dk("H2")] = {"tau2": fs["tau2"], "tau2_hist": fs["tau2_hist"], "n_clients": int(m), "u_sd": float(uu.std()), "u_abs_median": float(np.median(np.abs(uu))),
                                 "u_quantiles": [float(v) for v in np.percentile(uu, [1, 5, 25, 50, 75, 95, 99])], "b": float(fs["beta"][k0]),
                                 "p_sd": p_sd, "rows_per_client_median": float(np.median(n_rows_c)), "corr_u_vs_log_rows": float(np.corrcoef(np.abs(uu), np.log(n_rows_c))[0, 1]) if m > 2 else None}
        out[f"h2{sfx}_cid"] = np.unique(cid_fit).astype(np.int64)
        out[f"h2{sfx}_u"] = uu.astype(np.float32)
        if do_split:
            out["diag"][dk("H2")]["split_half"] = split_half_u(jd, fd.fit_g, Zfix, yt, Pcol, bb, dev)
        tm[nm("H2")] = time.time() - t0
        # H3、H4：小型 MLP（內部驗證早停 → 擬合列全部重訓）。線性部分 = a + β·Zx（暖啟動自 H0；′ 的階梯 Zx = offset 一欄）
        t0 = time.time()
        kc = fd.Cfit.shape[1]

        def tens(Z: np.ndarray, C: np.ndarray, ci: np.ndarray, y: np.ndarray) -> dict[str, Any]:
            return {"zx": tt(Z, f32), "c": tt(C, f32), "ci": torch.as_tensor(ci, dtype=torch.int64, device=dev), "y": tt(y, f32)}

        pm_ = torch.as_tensor(proper, device=dev)
        b0_proper, _ = newton_logit(Zb[pm_], yt[pm_])  # ES 階段用「不含內部驗證列」的 H0，避免驗證列的標籤進到初始值
        bp, ball = b0_proper.cpu().numpy(), b0.cpu().numpy()
        seeds_out = {}
        for net_name, use_emb in (("H3", False), ("H4", True)):
            probs, eps_list = [], []
            for sd in seeds:
                ci_p, m_p = client_index(cid_fit[proper], cid_fit[proper]) if use_emb else (np.zeros(int(proper.sum()), np.int64), 0)
                ci_v = client_index(cid_fit[proper], cid_fit[~proper])[0] if use_emb else np.zeros(int((~proper).sum()), np.int64)
                fit_p = tens(Zfit_np[proper], fd.Cfit[proper], ci_p, y_fit[proper])
                val_p = tens(Zfit_np[~proper], fd.Cfit[~proper], ci_v, y_fit[~proper])
                net, best_ep, hist = train_net(fit_p, val_p, kx, kc, use_emb, m_p, float(bp[0]), bp[1:], sd, None, dev)
                del fit_p, val_p, net
                ci_a, m_a = client_index(cid_fit, cid_fit) if use_emb else (np.zeros(nf, np.int64), 0)
                ci_e = client_index(cid_fit, jd.cid[fd.ev_g])[0] if use_emb else np.zeros(len(y_ev), np.int64)
                fit_a = tens(Zfit_np, fd.Cfit, ci_a, y_fit)
                net, _, _ = train_net(fit_a, None, kx, kc, use_emb, m_a, float(ball[0]), ball[1:], sd, best_ep, dev)
                ev_t = tens(Zev_np, fd.Cev, ci_e, y_ev)
                probs.append(_net_predict(net, ev_t["zx"], ev_t["c"], ev_t["ci"]))
                eps_list.append(best_ep)
                del fit_a, ev_t, net
                if dev == "cuda":
                    torch.cuda.empty_cache()
            pm = np.mean(probs, axis=0)
            assert_probs(pm, f"{yname}/{fd.q}/{nm(net_name)}")
            out["nll"][nm(net_name)] = row_nll(y_ev, pm).astype(np.float32)
            out["nll"][f"{nm(net_name)}_seeds"] = np.stack([row_nll(y_ev, p) for p in probs]).astype(np.float32)
            seeds_out[net_name] = {"best_epochs": eps_list, "seed_mean_nll": [float(row_nll(y_ev, p).mean()) for p in probs]}
        out["diag"][dk("nets")] = seeds_out
        tm[nm("H3H4")] = time.time() - t0

    if linear:
        run_chain("", fd.Zfit, fd.Zev, is_light=light)
    if light:
        return finish()
    if off_fit is not None:
        run_chain("p", off_fit[:, None].astype(np.float32), off_ev[:, None].astype(np.float32), do_split=split_half)
    return finish()


def fit_gbm_es(Xf: np.ndarray, y: np.ndarray, proper: np.ndarray, Xe: np.ndarray, feats: list[str]) -> tuple[np.ndarray, int, list[list[Any]]]:
    """LightGBM（fm.GBM_PARAMS）：在「擬合列去掉內部驗證列」上訓練、內部驗證列早停，再用同樣的棵數在全部擬合列重訓；回傳評估列的機率、棵數、前 8 名特徵的 gain 占比。"""
    import lightgbm as lgb

    params = {**fm.GBM_PARAMS, "objective": "binary", "metric": "binary_logloss"}
    dtr = lgb.Dataset(Xf[proper], y[proper], feature_name=feats, free_raw_data=True)
    dva = lgb.Dataset(Xf[~proper], y[~proper], reference=dtr)
    bst = lgb.train(params, dtr, fm.GBM_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(fm.GBM_PATIENCE, verbose=False)])
    best_it = max(int(bst.best_iteration), 1)
    bst2 = lgb.train(params, lgb.Dataset(Xf, y, feature_name=feats, free_raw_data=True), best_it)
    gain = bst2.feature_importance("gain")
    top = np.argsort(-gain)[:8]
    return bst2.predict(Xe), best_it, [[feats[i], float(gain[i] / max(gain.sum(), 1e-12))] for i in top]


def check_fit_monotone(fit_nll: dict[str, float], tol: float = 1e-6) -> None:
    """擬合期負對數似然（每列）：H0 ≥ H1 ≥ H1b、H0′ ≥ H1′ ≥ H1b′（巢狀）；H1x′ ≤ H1′（同一個 θ，多一個斜率）。H1w 不要求（不巢狀）。"""
    for a, b, c in (("H0", "H1", "H1b"), ("H0p", "H1p", "H1bp")):
        if a in fit_nll and b in fit_nll and not fit_nll[a] >= fit_nll[b] - tol:
            raise AssertionError(f"擬合期 NLL 不單調：{a} < {b}：{fit_nll}")
        if b in fit_nll and c in fit_nll and not fit_nll[b] >= fit_nll[c] - tol:
            raise AssertionError(f"擬合期 NLL 不單調：{b} < {c}：{fit_nll}")
    if "H1xp" in fit_nll and not fit_nll["H1p"] >= fit_nll["H1xp"] - tol:
        raise AssertionError(f"擬合期 NLL：H1x′ 比 H1′ 差：{fit_nll}")


CACHE_VERSION = 1  # 折快取的格式版本；快取內容的算法改了就加一（舊版快取會被視為設定不同而重算）
SETTINGS_KEY = "__settings__"


def cache_settings(kind: str, dev: str, **extra: Any) -> dict[str, Any]:
    """快取的設定指紋：會改變快取內容的設定。裝置只取類型（cuda／cpu）。kind = fold／sens_open／h2conv。"""
    return {"cache_version": CACHE_VERSION, "kind": kind, "device": str(dev).split(":")[0], **extra}


def is_complete_run(part: str, folds: tuple[str, ...] | list[str], outcomes: tuple[str, ...] | list[str], with_gbm: bool = True, linear: bool = True) -> tuple[bool, str]:
    """這次執行是不是「完整的一次」，才可以更新已發表的 docs/experiments/far_pressure.json。
    B／B2／auc：八折全部（FOLDS）、結果恰為 Y1 與 Y2；B 另外要 GBM 與線性階梯都開。A 不分部分。回傳（是否完整, 原因；完整時為空字串）。"""
    if part == "A":
        return True, ""
    if part not in ("B", "B2", "auc"):
        raise ValueError(f"不認得的部分：{part}")
    why: list[str] = []
    if set(folds) != set(FOLDS):
        why.append(f"折只有 {len(set(folds))} 個（要全部 {len(FOLDS)} 折）")
    if set(outcomes) != {"Y1", "Y2"}:
        why.append(f"結果是 {sorted(set(outcomes))}（要恰為 Y1 與 Y2）")
    if part == "B":
        if not with_gbm:
            why.append("沒有 GBM（--no-gbm）")
        if not linear:
            why.append("沒有線性階梯（--no-linear）")
    return (not why), "；".join(why)


def log_not_published(part: str, why: str) -> None:
    log(f"{part}：這是部分執行（{why}），沒有更新 {OUT_JSON.name}；結果只寫在 {OUT_DIR} 的暫存檔")


def read_cache_settings(path: Path) -> dict[str, Any] | None:
    """讀快取內嵌的設定指紋；沒有（舊快取）回傳 None。"""
    with np.load(path, allow_pickle=False) as z:
        if SETTINGS_KEY not in z.files:
            return None
        return json.loads(bytes(z[SETTINGS_KEY].tobytes()).decode("utf-8"))


def load_cached_fold(path: Path, settings: dict[str, Any], force: bool = False) -> dict[str, Any] | None:
    """能用的快取就讀回；否則回傳 None（呼叫端重算）。--force、檔案不存在、指紋和這次的設定不同 → None；沒有指紋的舊快取 → 照用但警告（不刪）。"""
    if force or not path.exists():
        return None
    want = json.loads(json.dumps(settings))
    got = read_cache_settings(path)
    if got is None:
        log(f"  警告：{path.name} 是沒有設定指紋的舊快取，照用；若建它時的設定（GBM、線性、裝置）和這次不同，請加 --force")
        return load_fold(path)
    if got != want:
        diff = {k: (got.get(k), want.get(k)) for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)}
        log(f"  {path.name}：快取的設定和這次不同（快取, 這次）{diff}，重算")
        return None
    return load_fold(path)


def save_fold(path: Path, res: dict[str, Any], settings: dict[str, Any] | None = None) -> None:
    """寫折快取。先寫同資料夾的暫存檔再 os.replace，中斷時不會留下寫到一半的 .npz。settings = 設定指紋（cache_settings），內嵌在 __settings__。"""
    arrays: dict[str, Any] = {"ev_g": res["ev_g"], "y_ev": res["y_ev"], "cluster_ev": res["cluster_ev"], "week_ev": res["week_ev"], "h2_cid": res["h2_cid"], "h2_u": res["h2_u"],
                              "h2p_cid": res["h2p_cid"], "h2p_u": res["h2p_u"]}
    for k, v in res["nll"].items():
        arrays[f"nll_{k}"] = v
    arrays["meta"] = np.frombuffer(json.dumps({"fit_nll": res["fit_nll"], "diag": res["diag"]}, ensure_ascii=False, default=float).encode("utf-8"), dtype=np.uint8)
    if settings is not None:
        arrays[SETTINGS_KEY] = np.frombuffer(json.dumps(settings, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with open(tmp, "wb") as f:  # 用檔案物件寫：np.savez 不會替沒有 .npz 結尾的名字另加副檔名
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)  # 寫到一半失敗：只清掉自己的暫存檔，原檔不動
        raise


def load_fold(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:  # 用完就關檔（Windows 上開著的檔不能被 os.replace 蓋掉）
        meta = json.loads(bytes(z["meta"].tobytes()).decode("utf-8"))
        nll = {k[4:]: z[k] for k in z.files if k.startswith("nll_")}
        return {"ev_g": z["ev_g"], "y_ev": z["y_ev"], "cluster_ev": z["cluster_ev"], "week_ev": z["week_ev"], "h2_cid": z["h2_cid"], "h2_u": z["h2_u"],
                "h2p_cid": z["h2p_cid"] if "h2p_cid" in z.files else np.zeros(0, np.int64), "h2p_u": z["h2p_u"] if "h2p_u" in z.files else np.zeros(0, np.float32), "nll": nll, **meta}


# ---------------------------------------------------------------------------------------------
# B：判定、彙總、統計
# ---------------------------------------------------------------------------------------------


def verdict(lo: float | None, hi: float | None, rel: float | None, n_bad_folds: int, gate: float | None = None) -> str:
    """事先寫定的判定詞（只用：成功、未達門檻、無法判定、較差）。
    - 八折合併相對改善的 95% 區間完全在 0 以下 → 較差。
    - 下界 > 0：變差的折（單折區間完全在 0 以下）≤ 1 → 有門檻（H1 對 H0：相對改善 ≥ 0.5%）時，達到 = 成功、沒達到 = 未達門檻；沒有門檻 = 成功；
      變差的折 > 1 → 無法判定（折間不一致）。
    - 區間含 0（或缺值）→ 無法判定（不寫輸贏）。"""
    if lo is None or hi is None or rel is None or not all(np.isfinite([lo, hi, rel])):
        return "無法判定"
    if hi < 0:
        return "較差"
    if lo > 0:
        if n_bad_folds > MAX_BAD_FOLDS:
            return "無法判定"
        if gate is None:
            return "成功"
        return "成功" if rel >= gate else "未達門檻"
    return "無法判定"


def rel_pair(boot: Any, nll_simple: np.ndarray, nll_complex: np.ndarray) -> fm.Est:
    n = boot.sums(np.ones(len(nll_simple)))
    a = boot.ratio(boot.sums(nll_simple), n)
    b = boot.ratio(boot.sums(nll_complex), n)
    return fl.rel_est(a, b)


def compare_models(folds: dict[str, dict[str, Any]], a: str, b: str, reps: int, gate: float | None = None, cache: dict[Any, Any] | None = None) -> dict[str, Any]:
    """b 相對 a 的相對改善 = (NLL_a − NLL_b) ÷ NLL_a（正 = b 較好）。八折合併（配對群 bootstrap）與逐折。
    cache：同一個結果的各個比較共用重抽權重（同一組列、同一個種子，權重本來就相同；省下重建的時間）。"""
    cache = {} if cache is None else cache
    qs = [q for q in folds if a in folds[q]["nll"] and b in folds[q]["nll"]]
    cl = np.concatenate([folds[q]["cluster_ev"] for q in qs])
    kb = ("pooled", tuple(qs))
    if kb not in cache:
        cache[kb] = fm.Boot(cl, reps, seed=SEED + 3)
    boot = cache[kb]
    na = np.concatenate([folds[q]["nll"][a] for q in qs]).astype(np.float64)
    nb = np.concatenate([folds[q]["nll"][b] for q in qs]).astype(np.float64)
    pooled = rel_pair(boot, na, nb)
    per = []
    for q in qs:
        if ("fold", q) not in cache:
            cache[("fold", q)] = fm.Boot(folds[q]["cluster_ev"], reps, seed=SEED + 5)
        bt = cache[("fold", q)]
        e = rel_pair(bt, folds[q]["nll"][a].astype(np.float64), folds[q]["nll"][b].astype(np.float64))
        d = e.to_dict()
        per.append({"fold": q, **d})
    bad = sum(1 for p in per if p["hi"] is not None and np.isfinite(p["hi"]) and p["hi"] < 0)
    d = pooled.to_dict()
    return {"a": a, "b": b, "rel": d, "n_bad_folds": int(bad), "per_fold": per, "mean_nll_a": float(na.mean()), "mean_nll_b": float(nb.mean()), "n_rows": int(len(na)),
            "verdict": verdict(d["lo"], d["hi"], d["value"], bad, gate)}


def seed_range(folds: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    """H3、H4 的種子間範圍：每個種子單獨的（八折合併）平均 NLL 與相對 H0 的改善。"""
    qs = list(folds)
    h0 = np.concatenate([folds[q]["nll"]["H0p" if name.endswith("p") else "H0"] for q in qs]).astype(np.float64)
    seeds = np.concatenate([folds[q]["nll"][f"{name}_seeds"] for q in qs], axis=1).astype(np.float64)
    rels = [float(1 - s.mean() / h0.mean()) for s in seeds]
    return {"seed_mean_nll": [float(s.mean()) for s in seeds], "rel_vs_h0": rels, "range": [min(rels), max(rels)], "avg_prob_nll": float(np.concatenate([folds[q]["nll"][name] for q in qs]).mean())}


def surface_report(folds: dict[str, dict[str, Any]], key_: str = "h1") -> dict[str, Any]:
    """H1 的 (ρ, h) 概似曲面：每折的擬合期平均對數概似減去該折最佳格，再對八折取平均；另列每折選到哪一格、λ、α、b 的逐折值與撞邊界的折數。"""
    qs = list(folds)
    keys = [f"{r}|{h}" for r in RHOS for h in HALF_LIVES]
    ll = np.array([[folds[q]["diag"][key_]["cells"][k]["ll"] for k in keys] for q in qs])
    rel = ll - ll.max(axis=1, keepdims=True)
    mean_rel = rel.mean(axis=0).reshape(len(RHOS), len(HALF_LIVES))
    chosen = [{"fold": q, **folds[q]["diag"][key_]["theta"]} for q in qs]
    bound = {k: sum(1 for c in chosen if c[k] == v) for k, v in (("lam_bound", "lam_low"), ("lam_bound", "lam_high"), ("alpha_bound", "alpha_low"), ("alpha_bound", "alpha_high"))}
    out = {"rhos": list(RHOS), "half_lives": list(HALF_LIVES), "mean_ll_diff_vs_best": mean_rel.tolist(), "per_fold_ll_diff": {q: rel[i].reshape(len(RHOS), len(HALF_LIVES)).tolist() for i, q in enumerate(qs)},
           "chosen": chosen, "note_rho0": "ρ = 0 時 EMA 不起作用，4 個半衰期的格子相同（只算一次）；選擇的平手規則：取較小的 ρ、較小的 h"}
    cnt = {}
    for c in chosen:
        k = f"rho={c['rho']},h={c['h']}"
        cnt[k] = cnt.get(k, 0) + 1
    out["chosen_counts"] = cnt
    out["boundary_counts"] = {"lam_low": sum(c["lam_bound"] == "lam_low" for c in chosen), "lam_high": sum(c["lam_bound"] == "lam_high" for c in chosen), "b_nonpositive": sum(c["lam_bound"] == "b_nonpositive" for c in chosen),
                              "alpha_low": sum(c["alpha_bound"] == "alpha_low" for c in chosen), "alpha_high": sum(c["alpha_bound"] == "alpha_high" for c in chosen), "n_folds": len(chosen)}
    out["param_ranges"] = {k: [float(min(c[k] for c in chosen)), float(max(c[k] for c in chosen))] for k in ("lam", "alpha", "b")}
    return out


def stability_report(folds: dict[str, dict[str, Any]], order: list[str], key_: str = "h2") -> dict[str, Any]:
    """H2 的個人斜率 u_c 在相鄰兩折的相關（同一位客戶都在兩折的擬合列裡）。相鄰折的擬合期是擴張視窗、大部分重疊，所以這個相關被機械性抬高（上界）；不重疊時段的版本另見 split_half。"""
    res = []
    for a, b in zip(order[:-1], order[1:]):
        if a not in folds or b not in folds:
            continue
        ca, ua, cb, ub = folds[a][f"{key_}_cid"], folds[a][f"{key_}_u"], folds[b][f"{key_}_cid"], folds[b][f"{key_}_u"]
        common, ia, ib = np.intersect1d(ca, cb, return_indices=True)
        if len(common) < 10:
            continue
        x, y = ua[ia].astype(np.float64), ub[ib].astype(np.float64)
        rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
        res.append({"pair": f"{a}→{b}", "n_common": int(len(common)), "pearson": float(np.corrcoef(x, y)[0, 1]), "spearman": float(np.corrcoef(rx, ry)[0, 1])})
    return {"adjacent": res, "caveat": "相鄰折的擬合期是擴張視窗（後一折包含前一折的全部擬合列），相關被機械性抬高；解讀成上界。"}


def ladder_report(folds: dict[str, dict[str, Any]], reps: int) -> dict[str, Any]:
    """一個結果（Y）的完整報告：各模型平均 NLL、每層對前一層與對 H0、額外對照、種子範圍。"""
    models = [m for m in MODELS if all(m in folds[q]["nll"] for q in folds)]
    pooled = {m: float(np.concatenate([folds[q]["nll"][m] for q in folds]).astype(np.float64).mean()) for m in models}
    out: dict[str, Any] = {"folds": list(folds), "pooled_mean_nll": pooled, "n_ev_rows": int(sum(len(folds[q]["y_ev"]) for q in folds)), "ev_pos_rate": float(np.mean(np.concatenate([folds[q]["y_ev"] for q in folds])))}
    comp: dict[str, Any] = {}
    cache: dict[Any, Any] = {}

    def add(b_: str, a_: str, chain: str) -> None:
        if a_ in models and b_ in models and f"{b_}_vs_{a_}" not in comp:
            c = compare_models(folds, a_, b_, reps, H1_GATE if (b_, a_) in H1_GATE_PAIRS else None, cache)
            c["chain"] = chain
            comp[f"{b_}_vs_{a_}"] = c

    for b_, a_ in LADDER_P:
        add(b_, a_, "primary")
    for b_, a_ in LADDER:
        add(b_, a_, "secondary")
    for b_ in ("H1p", "H1bp", "H2p", "H3p", "H4p", "H1xp", "H1wp"):
        add(b_, "H0p", "primary_vs_base")
    for b_ in ("H1", "H1b", "H2", "H3", "H4"):
        add(b_, "H0", "secondary_vs_base")
    for b_, a_ in EXTRA_PAIRS:
        add(b_, a_, "extra")
    out["comparisons"] = comp
    out["per_fold_mean_nll"] = {q: {m: float(folds[q]["nll"][m].astype(np.float64).mean()) for m in models} for q in folds}
    out["seed_range"] = {nm: seed_range(folds, nm) for nm in ("H3p", "H4p", "H3", "H4") if nm in models}
    return out


# ---------------------------------------------------------------------------------------------
# B：H2 個人斜率的「不重疊時段」穩定性（探索）、整個 B 的組裝
# ---------------------------------------------------------------------------------------------


def activity_report(folds: dict[str, dict[str, Any]], act: dict[str, np.ndarray], reps: int, base: str = "H0p", targets: tuple[str, ...] = ("H1p", "H1xp", "H2p", "HG"),
                    extra: tuple[tuple[str, str], ...] = (("H1xp", "H1p"),)) -> dict[str, Any]:
    """依「近 13 週有／沒有交易」分兩層，各自的相對改善（描述，不判定）：主要層（對 H0′）與 H1x′ 對 H1′。act[q] = 該折評估列的活躍旗標。"""
    out: dict[str, Any] = {}
    for name, flag in (("active13", True), ("inactive13", False)):
        sel = {q: act[q] == flag for q in folds}
        cl = np.concatenate([folds[q]["cluster_ev"][sel[q]] for q in folds])
        y = np.concatenate([folds[q]["y_ev"][sel[q]] for q in folds])
        entry: dict[str, Any] = {"rows": int(len(y)), "positives": int(y.sum()), "pos_rate": float(y.mean()) if len(y) else None, "mean_nll": {}, "rel_vs_base": {}, "rel_extra": {}}
        if len(y) < 100:
            out[name] = {**entry, "status": "too_few"}
            continue
        boot = fm.Boot(cl, reps, seed=SEED + 7)
        get = lambda m: np.concatenate([folds[q]["nll"][m][sel[q]] for q in folds]).astype(np.float64)  # noqa: E731
        if not all(base in folds[q]["nll"] for q in folds):
            out[name] = {**entry, "status": "no_base"}
            continue
        nb = get(base)
        entry["mean_nll"][base] = float(nb.mean())
        for m in targets:
            if all(m in folds[q]["nll"] for q in folds):
                nm_ = get(m)
                entry["mean_nll"][m] = float(nm_.mean())
                entry["rel_vs_base"][m] = rel_pair(boot, nb, nm_).to_dict()
        for b_, a_ in extra:
            if all(b_ in folds[q]["nll"] and a_ in folds[q]["nll"] for q in folds):
                entry["rel_extra"][f"{b_}_vs_{a_}"] = rel_pair(boot, get(a_), get(b_)).to_dict()
        out[name] = entry
    out["note"] = "描述，不判定；相對改善 = (NLL_H0′ − NLL_模型) ÷ NLL_H0′，客戶群 bootstrap 95% 區間"
    return out


def run_part_b(jd: Any, store: PressureStore, folds: tuple[str, ...], outcomes: tuple[str, ...], reps: int, dev: str, quick: bool, tag: str, force: bool = False, with_gbm: bool = True,
               linear: bool = True) -> dict[str, Any]:
    t0 = time.time()
    pop = study_population(jd, store)
    pop_idx = np.flatnonzero(pop)
    ymat = y_matrix(store)
    xall = jd.panel[CTRL_NAMES].to_numpy(np.float32)
    comp_all = store._comp
    out: dict[str, Any] = {"config": {"folds": list(folds), "outcomes": list(outcomes), "reps": reps, "quick": quick, "device": dev, "seeds": list(SEEDS), "models": list(MODELS), "rhos": list(RHOS),
                                      "half_lives": list(HALF_LIVES), "lam_bounds": list(LAM_BOUNDS), "alpha_bounds": list(ALPHA_BOUNDS), "x_clip_hi": X_CLIP_HI, "inner_val_weeks": INNER_VAL_WEEKS,
                                      "with_gbm": with_gbm, "linear": linear, "offset_folds": OFFSET_FOLDS,
                                      "net": {"hidden": list(NET_HIDDEN), "wd": NET_WD, "emb_dim": NET_EMB_DIM, "emb_l2": NET_EMB_L2, "lr": NET_LR, "lr_linear_part": NET_LR_LIN, "batch": NET_BATCH,
                                              "max_epochs": NET_MAX_EPOCHS, "patience": NET_PATIENCE}, "h1_gate": H1_GATE, "max_bad_folds": MAX_BAD_FOLDS}}
    out["scope"] = {"pop_rows": int(len(pop_idx)), "pop_clients": int(len(np.unique(jd.cid[pop_idx])))}
    tdir = OUT_DIR / tag
    fold_res: dict[str, dict[str, dict[str, Any]]] = {y: {} for y in outcomes}
    timing: dict[str, Any] = {}
    for q in folds:
        t1 = time.time()
        fd = prep_fold(jd, store, pop, q, xall, comp_all)
        log(f"折 {q}：擬合列 {len(fd.fit_g):,}、評估列 {len(fd.ev_g):,}、內部驗證週 {fd.val_weeks[0]}–{fd.val_weeks[1]}")
        for yname in outcomes:
            path = tdir / f"fold_{q}_{yname}.npz"
            do_split = bool(q == folds[-1] and yname == "Y1")  # split_half 只在「這次要求的最後一折」的 Y1 做：快取的內容取決於這次的折清單
            cfg = cache_settings("fold", dev, with_gbm=with_gbm, linear=linear, quick=quick, split_half=do_split)
            res = load_cached_fold(path, cfg, force)
            if res is not None:
                log(f"  {yname}：沿用快取 {path.name}")
            else:
                yv = ymat[:, Y_NAMES.index(yname)]
                r = run_fold_outcome(jd, store, pop_idx, fd, yv, yname, dev, quick, with_gbm=with_gbm, linear=linear, split_half=do_split)
                check_fit_monotone(r["fit_nll"])
                save_fold(path, r, cfg)
                res = load_fold(path)
                log(f"  {yname}：{r['diag']['seconds']['total']} 秒；擬合期 NLL {({k: round(v, 5) for k, v in r['fit_nll'].items()})}")
            fold_res[yname][q] = res
        timing[q] = round(time.time() - t1, 1)
    n_tx13 = jd.panel["n_tx_13w"].to_numpy()
    for yname in outcomes:
        fr = fold_res[yname]
        main = "p" if all("h1p" in fr[q]["diag"] for q in fr) else ""  # 主要 = ′ 的階梯；沒有 lightgbm 時退回線性版
        has_lin = all("h1" in fr[q]["diag"] for q in fr)
        d = lambda k: {q: fr[q]["diag"].get(k) for q in fr}  # noqa: E731
        o = {"main_chain": "primary（′，疊在彈性控制 offset 之上）" if main else "linear（沒有 lightgbm，退回線性控制）", "ladder": ladder_report(fr, reps), "surface": surface_report(fr, f"h1{main}"),
             "stability": stability_report(fr, list(folds), f"h2{main}"), "h2": d(f"h2{main}"), "h1b": d(f"h1b{main}"), "h1w": d(f"h1w{main}"), "nets": d(f"nets{main}"),
             "hg": d("hg"), "hg0": d("hg0"), "offset": d("offset"), "h1x": d("h1xp"), "sizes": {q: fr[q]["diag"]["sizes"] for q in fr}, "seconds": {q: fr[q]["diag"]["seconds"] for q in fr}}
        if main and has_lin:
            o["surface_linear"], o["stability_linear"] = surface_report(fr, "h1"), stability_report(fr, list(folds), "h2")
            o["h2_linear"], o["h1b_linear"], o["h1w_linear"], o["nets_linear"] = d("h2"), d("h1b"), d("h1w"), d("nets")
        if main:
            act = {q: n_tx13[fr[q]["ev_g"]] > 0 for q in fr}
            o["by_activity"] = activity_report(fr, act, reps)
            last = fr[folds[-1]]["diag"].get("h2p", {})
            if "split_half" in last:
                o["stability"]["split_half"] = last["split_half"]
        out[yname] = o
    out["timing"] = {"per_fold_seconds": timing, "total_seconds": round(time.time() - t0, 1), "peak_rss_gb": peak_rss_gb()}
    try:
        torch = _torch()
        if dev == "cuda":
            out["timing"]["gpu"] = torch.cuda.get_device_name(0)
            out["timing"]["gpu_peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception:  # noqa: BLE001
        pass
    return out


def run_part_b_sens_open(jd: Any, raw_dir: Path | str, folds: tuple[str, ...], reps: int, dev: str, tag: str, force: bool = False) -> dict[str, Any]:
    """敏感度：排除期初載入（成本是 2018-01-02 價）的部位。母體 = 至少一檔有價格、且不是期初載入的部位；這些部位整檔不進任何成分。只做 Y1 的 H0 與 H1（同樣的折、同樣的格點）。"""
    store = build_store(jd, raw_dir, exclude_open_cost=True)
    pop = study_population(jd, store)
    pop_idx = np.flatnonzero(pop)
    ymat = y_matrix(store)
    xall = jd.panel[CTRL_NAMES].to_numpy(np.float32)
    fr: dict[str, dict[str, Any]] = {}
    for q in folds:
        path = OUT_DIR / tag / f"sens_open_fold_{q}_Y1.npz"
        cfg = cache_settings("sens_open", dev, light=True)
        cached = load_cached_fold(path, cfg, force)
        if cached is not None:
            fr[q] = cached
            continue
        fd = prep_fold(jd, store, pop, q, xall, store._comp)
        r = run_fold_outcome(jd, store, pop_idx, fd, ymat[:, 0], "Y1", dev, False, light=True)
        check_fit_monotone(r["fit_nll"])
        save_fold(path, r, cfg)
        fr[q] = load_fold(path)
        log(f"  敏感度（排除期初載入）{q}：擬合列 {len(fd.fit_g):,}、評估列 {len(fd.ev_g):,}；{r['diag']['seconds']['total']} 秒")
    rep = ladder_report(fr, reps)
    return {"pop_rows": int(len(pop_idx)), "ladder": rep, "surface": surface_report(fr), "sizes": {q: fr[q]["diag"]["sizes"] for q in fr}}


H2CONV_MAX_ROUNDS = 500  # 事後診斷：H2′ 的 EM 最多跑幾輪（收斂條件同 fit_slopes：τ² 的相對變動 < 0.1%）


def em_status(hist: list[float], rounds: int) -> dict[str, Any]:
    """EM 的收斂狀態：用了幾輪、最後一輪 τ² 的相對變動、有沒有在上限之前停（= 收斂）。"""
    last = (hist[-1] - hist[-2]) / hist[-2] if len(hist) > 1 and hist[-2] > 0 else None
    return {"rounds": len(hist), "max_rounds": rounds, "last_rel_change": last, "converged": bool(len(hist) < rounds or (last is not None and abs(last) < 1e-3))}


def run_part_b2(jd: Any, store: PressureStore, b: dict[str, Any], folds: tuple[str, ...], outcomes: tuple[str, ...], reps: int, dev: str, tag: str,
                force: bool = False, max_rounds: int = H2CONV_MAX_ROUNDS) -> dict[str, Any]:
    """事後診斷（看過 B 之後加的；探索，不判定）。B 的 H2′ 在 EM 上限 12 輪時 τ² 每輪還在降 4% 到 9%：沒收斂 → τ² 偏大 → 收縮不足，對 H2′ 不利。
    每折、每個結果：用 B 選到的 θ（不重新搜尋格點）、同樣的方法重建 HG0 的交叉擬合 offset，重做 H0′ 與 H1b′；H2′ 的 EM 照原設定跑 12 輪（重現檢查，應與 B 的快取一致）
    與跑到收斂（最多 max_rounds 輪）；評估列與 bootstrap 和 B 相同。結果另存 `B2_h2conv`，不改 B 的任何數字。"""
    torch = _torch()
    f64 = torch.float64
    pop = study_population(jd, store)
    pop_idx = np.flatnonzero(pop)
    ymat = y_matrix(store)
    xall = jd.panel[CTRL_NAMES].to_numpy(np.float32)
    j_stuck = COMPONENT_NAMES.index("stuck_weeks")
    feats = list(CTRL_NAMES)
    fold_res: dict[str, dict[str, dict[str, Any]]] = {y: {} for y in outcomes}
    t_all = time.time()
    for q in folds:
        fd = prep_fold(jd, store, pop, q, xall, store._comp)
        for yname in outcomes:
            path = OUT_DIR / tag / f"h2conv_{q}_{yname}.npz"
            ch = next(c for c in b[yname]["surface"]["chosen"] if c["fold"] == q)  # B 選到的 θ（也是快取指紋的一部分：B 換了，B2 的快取就不能用）
            cfg = cache_settings("h2conv", dev, max_rounds=max_rounds, theta=[ch["rho"], ch["h"], ch["lam"], ch["alpha"]])
            cached = load_cached_fold(path, cfg, force)
            if cached is not None:
                fold_res[yname][q] = cached
                log(f"  B2 {q} {yname}：沿用快取 {path.name}")
                continue
            t0 = time.time()
            y_all = ymat[:, Y_NAMES.index(yname)]
            y_fit, y_ev = y_all[fd.fit_g].astype(np.float64), y_all[fd.ev_g].astype(np.float64)
            nf = len(y_fit)
            tt = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=f64, device=dev)  # noqa: E731
            yt = tt(y_fit)
            nll: dict[str, np.ndarray] = {}

            def ev(name: str, eta: np.ndarray) -> None:
                p = 1.0 / (1.0 + np.exp(-eta))
                assert_probs(p, f"B2/{yname}/{q}/{name}")
                nll[name] = row_nll(y_ev, p).astype(np.float32)

            Xf, Xe = fd.x_fit.astype(np.float32), fd.x_ev.astype(np.float32)
            pg, best_it, _ = fit_gbm_es(Xf, y_fit, ~fd.val_in_fit, Xe, feats)
            off_ev = logit_of(pg)
            off_fit, _ = crossfit_logits(Xf, y_fit, jd.cluster[fd.fit_g], best_it, feats)
            Zb = tt(np.column_stack([np.ones(nf), off_fit]))
            Zev = tt(np.column_stack([np.ones(len(y_ev)), off_ev]))
            b0, _ = newton_logit(Zb, yt)
            ev("H0p", (Zev @ b0).cpu().numpy())
            th = Theta(ch["rho"], ch["h"], ch["lam"], ch["alpha"], "wmean")
            P_fit, sp_fit = p_and_speed(store, jd, pop_idx, th, fd.fit_g)
            P_ev, sp_ev = p_and_speed(store, jd, pop_idx, th, fd.ev_g)
            st_fit = np.log1p(np.maximum(fd.comp_fit[:, j_stuck].astype(np.float64), 0.0))
            st_ev = np.log1p(np.maximum(fd.comp_ev[:, j_stuck].astype(np.float64), 0.0))
            Zfix = torch.cat([Zb, tt(np.column_stack([P_fit, sp_fit, st_fit]))], 1)
            Zfix_ev = torch.cat([Zev, tt(np.column_stack([P_ev, sp_ev, st_ev]))], 1)
            bb, _ = newton_logit(Zfix, yt, torch.cat([b0, tt([ch["b"], 0.0, 0.0])]))
            ev("H1bp", (Zfix_ev @ bb).cpu().numpy())
            cid_fit = jd.cid[fd.fit_g]
            cl_fit, m = client_index(cid_fit, cid_fit)
            cl_t = torch.as_tensor(cl_fit, dtype=torch.int64, device=dev)
            cl_ev, _ = client_index(cid_fit, jd.cid[fd.ev_g])
            p_sd = max(float(np.std(P_fit)), 1e-6)
            Pcol = tt(P_fit / p_sd)
            dq: dict[str, Any] = {"offset_rounds": int(best_it), "theta": {k: ch[k] for k in ("rho", "h", "lam", "alpha")}, "p_sd": p_sd, "n_clients": int(m)}
            for name, rounds in (("H2p12", 12), ("H2pconv", max_rounds)):
                fs = fit_slopes(Zfix, yt, Pcol, cl_t, m, bb, em_rounds=rounds)
                u = fs["u"].cpu().numpy()
                ev(name, (Zfix_ev @ fs["beta"]).cpu().numpy() + np.r_[u, 0.0][cl_ev] * P_ev / p_sd)
                h = fs["tau2_hist"]
                dq[name] = {"tau2": fs["tau2"], **em_status(h, rounds), "u_sd": float(u.std()), "fit_nll": fs["nll"] / nf, "tau2_hist_every10": [float(v) for v in h[::10]]}
            dq["seconds"] = round(time.time() - t0, 1)
            z0 = np.zeros(0, np.int64)
            save_fold(path, {"ev_g": fd.ev_g.astype(np.int64), "y_ev": y_ev.astype(np.int8), "cluster_ev": jd.cluster[fd.ev_g].astype(np.int64), "week_ev": jd.week[fd.ev_g].astype(np.int32),
                             "h2_cid": z0, "h2_u": z0.astype(np.float32), "h2p_cid": z0, "h2p_u": z0.astype(np.float32), "nll": nll, "fit_nll": {}, "diag": dq}, cfg)
            fold_res[yname][q] = load_fold(path)
            c = dq["H2pconv"]
            log(f"  B2 {q} {yname}：{dq['seconds']} 秒；12 輪 tau2 {dq['H2p12']['tau2']:.4f} → 收斂版 tau2 {c['tau2']:.4f}（{c['rounds']} 輪、收斂 = {c['converged']}）")
    out: dict[str, Any] = {"note": "事後診斷（看過 B 之後加的；探索，不判定）：B 的 H2′ 的 EM 在 12 輪上限時沒收斂；這裡用 B 選到的 θ，把 EM 跑到收斂，和同樣重建的 H1b′、H0′ 比較",
                           "max_rounds": max_rounds, "folds": list(folds), "seconds": round(time.time() - t_all, 1)}
    for yname in outcomes:
        fr = fold_res[yname]
        repro: dict[str, Any] = {}
        for q in fr:
            bpath = OUT_DIR / tag / f"fold_{q}_{yname}.npz"
            if not bpath.exists():
                continue
            bz = load_fold(bpath)
            if not np.array_equal(bz["ev_g"], fr[q]["ev_g"]):
                repro[q] = {"status": "評估列不同"}
                continue
            repro[q] = {mine: {"mean_abs_row_diff": float(np.mean(np.abs(bz["nll"][theirs].astype(np.float64) - fr[q]["nll"][mine].astype(np.float64)))),
                               "mean_nll_b": float(bz["nll"][theirs].astype(np.float64).mean()), "mean_nll_b2": float(fr[q]["nll"][mine].astype(np.float64).mean())}
                        for mine, theirs in (("H0p", "H0p"), ("H1bp", "H1bp"), ("H2p12", "H2p")) if theirs in bz["nll"]}
        cache: dict[Any, Any] = {}
        comps = {f"{b_}_vs_{a_}": compare_models(fr, a_, b_, reps, None, cache) for b_, a_ in (("H2pconv", "H1bp"), ("H2p12", "H1bp"), ("H2pconv", "H2p12"), ("H2pconv", "H0p"))}
        out[yname] = {"comparisons": comps, "per_fold": {q: fr[q]["diag"] for q in fr}, "reproduction": repro,
                      "pooled_mean_nll": {k: float(np.concatenate([fr[q]["nll"][k] for q in fr]).astype(np.float64).mean()) for k in ("H0p", "H1bp", "H2p12", "H2pconv")}}
    return out


AUC_MODELS = ("H0p", "H1p", "H1bp", "H1xp", "H2p", "H3p", "H4p", "HG0", "HG", "H0", "H1")
AUC_PAIRS = (("H1p", "H0p"), ("H1bp", "H1p"), ("H1xp", "H1p"), ("H2p", "H1bp"), ("H3p", "H1bp"), ("H4p", "H3p"), ("HG", "HG0"), ("H1", "H0"))


def prob_from_row_nll(y: np.ndarray, nll: np.ndarray) -> np.ndarray:
    """由逐列負對數似然與標籤還原機率：y = 1 時 p = e^(−nll)，y = 0 時 p = 1 − e^(−nll)。"""
    nll = np.asarray(nll, np.float64)
    return np.where(np.asarray(y) == 1, np.exp(-nll), -np.expm1(-nll))


def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC（Mann–Whitney；平手取平均名次）。"""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(np.asarray(s, np.float64)).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_report(tag: str, folds: tuple[str, ...], outcomes: tuple[str, ...]) -> dict[str, Any]:
    """事後（看過 B 之後加的；描述，不判定）：每折內的 AUC（只看排序：誰比較會賣），和 NLL（同時含排序與整體水準）分開看。
    只讀 B 的折快取（逐列 NLL 與標籤），不重新擬合。"""
    out: dict[str, Any] = {"note": "事後（看過 B 之後加的；描述，不判定）：每折內的 AUC 只看排序，不受整季的水準偏移影響；機率由逐列 NLL 與標籤還原", "models": list(AUC_MODELS)}
    for yname in outcomes:
        per: dict[str, dict[str, float]] = {}
        for q in folds:
            r = load_fold(OUT_DIR / tag / f"fold_{q}_{yname}.npz")
            per[q] = {m: auc_score(r["y_ev"], prob_from_row_nll(r["y_ev"], r["nll"][m])) for m in AUC_MODELS if m in r["nll"]}
        diffs = {}
        for a_, b_ in AUC_PAIRS:
            d = np.array([per[q][a_] - per[q][b_] for q in folds if a_ in per[q] and b_ in per[q]])
            if len(d):
                diffs[f"{a_}_minus_{b_}"] = {"mean": float(d.mean()), "n_pos": int((d > 0).sum()), "n_folds": int(len(d)), "min": float(d.min()), "max": float(d.max())}
        out[yname] = {"per_fold": per, "mean": {m: float(np.mean([per[q][m] for q in folds if m in per[q]])) for m in AUC_MODELS}, "diffs": diffs}
    return out


def smoke_checks(b: dict[str, Any]) -> list[str]:
    """冒煙檢查（--quick）：每一層都走過、機率合法（逐模型逐折已斷言）、沒有空轉。回傳通過的項目；任何一項失敗丟 AssertionError。"""
    passed: list[str] = []
    cfg = b["config"]
    gbm, lin = cfg.get("with_gbm", True), cfg.get("linear", True)
    expected = [m for m in MODELS if not ((m.startswith("HG") or m.endswith("p")) and not gbm) and not (not (m.endswith("p") or m.startswith("HG")) and not lin)]
    for y in cfg["outcomes"]:
        d = b[y]
        pooled = d["ladder"]["pooled_mean_nll"]
        miss = [m for m in expected if m not in pooled]
        if miss:
            raise AssertionError(f"{y}：{miss} 沒有評估結果（沒走過）")
        if not all(np.isfinite(v) and v > 0 for v in pooled.values()):
            raise AssertionError(f"{y}：平均 NLL 不合法 {pooled}")
        arr = np.array(d["surface"]["mean_ll_diff_vs_best"], float)
        if not np.ptp(arr) > 0:
            raise AssertionError(f"{y}：H1 的 20 格概似完全相同（沒有擬合）")
        ep = [e for q in d["nets"].values() for nm in q.values() for e in nm["best_epochs"]]
        if not any(e > 0 for e in ep):
            raise AssertionError(f"{y}：H3、H4 沒有訓練任何 epoch（空轉）")
        if gbm and any(v is None or v["best_iteration"] < 1 for v in d["hg"].values()):
            raise AssertionError(f"{y}：HG 沒有任何一棵樹")
        if not all(h["tau2"] > 0 and h["u_sd"] > 0 for h in d["h2"].values()):
            raise AssertionError(f"{y}：H2 的 τ² 或個人斜率全為 0（沒有擬合）")
        if gbm:
            if any(v is None or not (v["fit_logit_sd"] > 0 and v["ev_logit_sd"] > 0) for v in d["offset"].values()):
                raise AssertionError(f"{y}：交叉擬合的 offset 沒有變異（空轉）")
            if any(v is None or not (np.isfinite(v["b_active"]) and np.isfinite(v["b_inactive"])) for v in d["h1x"].values()):
                raise AssertionError(f"{y}：H1x′ 的兩個斜率不合法")
            if "by_activity" not in d or any(d["by_activity"][k].get("status") for k in ("active13", "inactive13")):
                raise AssertionError(f"{y}：依活躍度分層的報告缺失或列數不足")
        if y == "Y1" and "sens_open_cost" in b and "H1_vs_H0" not in b["sens_open_cost"]["ladder"]["comparisons"]:
            raise AssertionError("排除期初載入的敏感度沒有 H1 對 H0 的比較")
        passed.append(f"{y}：{len(pooled)} 個模型都有評估、機率合法、H1 的格子有差異、H3／H4 有訓練、HG 有樹、H2 的 τ² > 0、offset 有變異、H1x′ 與分層報告齊全")
    return passed


def peak_rss_gb() -> float | None:
    """主機記憶體峰值，單位 GB = 1e9 位元組（和 far_joint.py 同一個算法）。已發表的 JSON 裡 peak_rss_gb 是舊版除以 2**30（GiB）算的，沒有重產；差約 7%。"""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(float(getattr(mi, "peak_wset", mi.rss)) / 1e9, 2)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------
# 圖（純 SVG；只讀結果 JSON）
# ---------------------------------------------------------------------------------------------

INK, INK2, SURFACE, GRID = fc.INK, fc.INK2, fc.SURFACE, fc.GRID
BLUE, ORANGE, GREY = "#2a78d6", "#c96418", "#898781"
FONT = "system-ui, -apple-system, 'Noto Sans TC', 'Microsoft JhengHei', sans-serif"
esc = fc.svg_escape


def _open(W: int, H: int, title: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(title)}" font-family="{FONT}" font-size="12">',
            f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>']


def _pct(x: float | None, nd: int = 1, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{100 * x:+.{nd}f}%" if sign else f"{100 * x:.{nd}f}%"


RESP_PANELS = ["r_cost_wmean", "r_peak_wmean", "r_ema13_wmean", "drawdown", "d_unreal_4w", "stuck_weeks", "n_holdings", "loss_sale_13w"]
RESP_SHORT = {"r_cost_wmean": "現價 ÷ 成本 − 1", "r_peak_wmean": "現價 ÷ 持有高點 − 1", "r_ema13_wmean": "現價 ÷ EMA13 − 1", "drawdown": "持股報酬指數回落", "d_unreal_4w": "損益率 4 週變化",
              "stuck_weeks": "套牢時間", "n_holdings": "持股檔數（對照）", "loss_sale_13w": "近 13 週認賠賣出"}


def response_svg(a: dict[str, Any]) -> str:
    """A：反應曲線。上：8 個成分的 Y1（有賣出）比率（同週十分位或固定分組；虛線 = 母體平均）；下：深度 × 套牢時間的 Y1 熱力圖。"""
    W = 940
    pw, ph, x0, y0 = 208, 118, 44, 86
    n_row = 2
    base = a["scope"]["base_rate"]["Y1"]
    H = y0 + n_row * (ph + 102) + 300
    o = _open(W, H, "部位壓力與下週賣出：原始反應")
    o.append(f'<text x="16" y="24" font-size="16" font-weight="600" fill="{INK}">部位壓力與下週賣出（A：原始反應，探索）</text>')
    o.append(f'<text x="16" y="44" font-size="11" fill="{INK2}">FAR-Trans 非 DH 客戶，原點週 2018 到 2021-12-19、第 t 週週日持有至少一檔有價格的部位（{a["scope"]["pop_rows"]:,} 列）；分位在同一週內切。</text>')
    o.append(f'<text x="16" y="60" font-size="11" fill="{INK2}">縱軸 = 下週有賣出的比率（Y1）；虛線 = 參照組的比率（十分位 = 第 5、6 組合併；套牢時間、持股檔數 = 列數最多的組；近況 = 沒有）；母體平均 {_pct(base, 2)}。</text>')
    for i, name in enumerate(RESP_PANELS):
        r, c = divmod(i, 4)
        px, py = x0 + c * (pw + 12), y0 + r * (ph + 102)
        comp = a["main"][name] if name in a["main"] else a["extra"][name]
        gs = [g for g in comp["groups"] if g["n"] > 0 and g["rate"]["Y1"] is not None]
        ref = comp.get("ref_groups") or [0]
        ref_n = sum(comp["groups"][j]["n"] for j in ref)
        ref_rate = sum(comp["groups"][j]["n"] * (comp["groups"][j]["rate"]["Y1"] or 0.0) for j in ref) / ref_n if ref_n else base
        ymax = max([g["rate"]["Y1"] for g in gs] + [ref_rate]) * 1.18
        o.append(f'<text x="{px}" y="{py - 8}" font-size="12" font-weight="600" fill="{INK}">{esc(RESP_SHORT[name])}</text>')
        o.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="none" stroke="{GRID}"/>')
        yb = py + ph - ph * ref_rate / ymax
        o.append(f'<line x1="{px}" y1="{yb:.1f}" x2="{px + pw}" y2="{yb:.1f}" stroke="{INK2}" stroke-dasharray="3 3"/>')
        ng = len(comp["groups"])
        pts = []
        for g in comp["groups"]:
            if g["n"] <= 0 or g["rate"]["Y1"] is None:
                continue
            xx = px + 14 + (pw - 28) * (g["g"] / max(ng - 1, 1))
            yy = py + ph - ph * g["rate"]["Y1"] / ymax
            pts.append((xx, yy, g))
        if comp["kind"] != "binary":
            o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)}" fill="none" stroke="{BLUE}" stroke-width="1.6"/>')
        for xx, yy, g in pts:
            o.append(f'<g><title>{esc(RESP_SHORT[name])}　{esc(g["label"])}：{_pct(g["rate"]["Y1"], 2)}（{g["n"]:,} 列）</title><circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.4" fill="{BLUE}"/></g>')
        o.append(f'<text x="{px - 3}" y="{py + 9}" text-anchor="end" font-size="9" fill="{INK2}">{_pct(ymax / 1.18, 1)}</text>')
        o.append(f'<text x="{px - 3}" y="{py + ph}" text-anchor="end" font-size="9" fill="{INK2}">0</text>')
        lab_lo = comp["groups"][pts[0][2]["g"]]["label"] if pts else ""
        lab_hi = comp["groups"][pts[-1][2]["g"]]["label"] if pts else ""
        o.append(f'<text x="{px + 14}" y="{py + ph + 13}" text-anchor="middle" font-size="9" fill="{INK2}">{esc(lab_lo)}</text>')
        o.append(f'<text x="{px + pw - 14}" y="{py + ph + 13}" text-anchor="middle" font-size="9" fill="{INK2}">{esc(lab_hi)}</text>')
        tv = comp["contrast"].get("top_vs_bottom")
        if tv:
            lo, hi = tv["ci_cluster"]["Y1"]
            wb = tv["ci_week_block"]["Y1"]
            pp = tv.get("perm_y1", {}).get("p")
            ptxt = "" if pp is None else ("　置換 p ≤ 0.001" if pp <= 0.0011 else f"　置換 p = {pp:.3f}")
            o.append(f'<text x="{px}" y="{py + ph + 30}" font-size="10" fill="{INK}">最高 ÷ 最低 {_pct(tv["rel"]["Y1"], 0, True)} [{_pct(lo, 0, True)}, {_pct(hi, 0, True)}]</text>')
            o.append(f'<text x="{px}" y="{py + ph + 43}" font-size="10" fill="{INK2}">週區塊 [{_pct(wb[0], 0, True)}, {_pct(wb[1], 0, True)}]{ptxt}</text>')
        for k_, (tag, grp) in enumerate((("最低組", pts[0][2] if pts else None), ("最高組", pts[-1][2] if pts else None))):
            rr = (grp or {}).get("rel_ref")
            if rr:
                c_ = rr["ci_cluster_Y1"]
                o.append(f'<text x="{px}" y="{py + ph + 58 + 13 * k_}" font-size="10" fill="{INK2}">{tag} ÷ 參照 {_pct(rr["rel"]["Y1"], 0, True)} [{_pct(c_[0], 0, True)}, {_pct(c_[1], 0, True)}]</text>')
            else:
                o.append(f'<text x="{px}" y="{py + ph + 58 + 13 * k_}" font-size="10" fill="{INK2}">{tag} ÷ 參照：（本身是參照組）</text>')
    # 熱力圖
    gy = y0 + n_row * (ph + 102) + 22
    o.append(f'<text x="16" y="{gy}" font-size="13" font-weight="600" fill="{INK}">深度 × 套牢時間：下週有賣出的比率（Y1）</text>')
    o.append(f'<text x="16" y="{gy + 16}" font-size="11" fill="{INK2}">列 = 現價 ÷ 成本 − 1（市值加權）的同週 5 分位（1 = 最虧）；欄 = 整體未實現損益 &lt; 0 的連續週數。顏色 = 相對母體平均的偏離；格內小字 = 列數。</text>')
    cw, ch, hx, hy = 112, 38, 120, gy + 52
    for s, lab in enumerate(a["grid2d"]["stall_labels"]):
        o.append(f'<text x="{hx + s * cw + cw / 2}" y="{hy - 8}" text-anchor="middle" font-size="11" fill="{INK2}">{esc(lab)}</text>')
    cells = {(c["depth"], c["stall"]): c for c in a["grid2d"]["cells"]}
    for d in range(5):
        o.append(f'<text x="{hx - 8}" y="{hy + d * ch + ch / 2 + 4}" text-anchor="end" font-size="11" fill="{INK}">深度 {d + 1}{"（最虧）" if d == 0 else "（最賺）" if d == 4 else ""}</text>')
        for s in range(len(a["grid2d"]["stall_labels"])):
            cell = cells.get((d, s))
            x, y = hx + s * cw, hy + d * ch
            if not cell or cell["n"] < MIN_GROUP_N or cell["rate"]["Y1"] is None:
                o.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="none" stroke="{GRID}"/><text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" font-size="10" fill="{INK2}">n &lt; {MIN_GROUP_N}</text>')
                continue
            r = cell["rate"]["Y1"]
            fill, tx = fc.cell_color(100 * (r / base - 1))
            lo, hi = cell["y1_ci"]
            o.append(f'<g><title>深度 {d + 1}、{esc(a["grid2d"]["stall_labels"][s])}：{_pct(r, 2)}（95% 區間 {_pct(lo, 2)} 到 {_pct(hi, 2)}；{cell["n"]:,} 列）</title>'
                     f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{fill}"/>'
                     f'<text x="{x + cw / 2}" y="{y + ch / 2}" text-anchor="middle" font-size="12" font-weight="600" fill="{tx}">{_pct(r, 2)}</text>'
                     f'<text x="{x + cw / 2}" y="{y + ch / 2 + 13}" text-anchor="middle" font-size="9" fill="{tx}">{cell["n"]:,}</text></g>')
    ly = hy + 5 * ch + 22
    o.append(f'<text x="16" y="{ly}" font-size="10" fill="{INK2}">探索性結果：相關不是因果；壓力和活躍度混在一起（近 13 週有交易的客戶只占母體的少數），分層表見文件第 5 節。</text>')
    o.append("</svg>")
    return "\n".join(o)


def _seq_color(t: float) -> tuple[str, str]:
    """t ∈ [0, 1]：0 = 最差（淺）、1 = 最佳（深藍）。"""
    lo, hi = (247, 246, 242), (36, 104, 181)
    rgb = tuple(round(a_ + (b_ - a_) * t) for a_, b_ in zip(lo, hi))
    lum = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255
    return "#%02x%02x%02x" % rgb, (INK if lum > 0.55 else "#ffffff")



def quick_banner(b: dict[str, Any], y: int) -> str:
    """冒煙結果（--quick：10% 面板、兩折）畫的圖要標清楚：不是結果。"""
    if b.get("config", {}).get("quick"):
        return f'<text x="16" y="{y}" font-size="12" font-weight="700" fill="#b42318">冒煙：10% 面板、{len(b["config"].get("folds", []))} 折（{esc(",".join(b["config"].get("folds", [])))}），數字沒有意義，不是結果</text>'
    return ""


def surface_svg(b: dict[str, Any], yname: str = "Y1") -> str:
    """B：H1 的 (ρ, h) 概似曲面。格子 = 八折平均的擬合期對數概似，相對該折最佳格（每列，單位 1e-4 nats；0 = 最佳）；角落小字 = 有幾折選到這一格。"""
    s = b[yname]["surface"]
    W = 900
    cw, ch, hx, hy = 120, 52, 150, 128
    H = hy + len(s["rhos"]) * ch + 116
    o = _open(W, H, "H1 的 (ρ, h) 概似曲面")
    o.append(f'<text x="16" y="24" font-size="16" font-weight="600" fill="{INK}">H1：參考點與適應速度的概似曲面（{esc(yname)}，探索）</text>')
    o.append(f'<text x="16" y="44" font-size="11" fill="{INK2}">列 = ρ（0 = 參考點是成本；1 = 參考點跟著近期價格走）；欄 = EMA 半衰期 h（週，越小適應越快）。</text>')
    o.append(f'<text x="16" y="60" font-size="11" fill="{INK2}">格子 = 八折平均的擬合期對數概似，減去各折最佳格（每列，10⁻⁴ nats；0 = 最佳，越深越接近最佳）。是「這個式子裡最能解釋賣出的參數」，不是因果。</text>')
    o.append(quick_banner(b, 80))
    vals = np.array(s["mean_ll_diff_vs_best"], dtype=float) * 1e4
    vmin = float(vals.min()) if vals.size else -1.0
    for j, h in enumerate(s["half_lives"]):
        o.append(f'<text x="{hx + j * cw + cw / 2}" y="{hy - 10}" text-anchor="middle" font-size="12" fill="{INK}">h = {h}</text>')
    counts = s["chosen_counts"]
    for i, rho in enumerate(s["rhos"]):
        y = hy + i * ch
        o.append(f'<text x="{hx - 10}" y="{y + ch / 2 + 4}" text-anchor="end" font-size="12" fill="{INK}">ρ = {rho:g}</text>')
        if rho == 0.0:
            v = vals[i, 0]
            t = 1.0 - (v / vmin if vmin < 0 else 0.0)
            fill, tx = _seq_color(max(0.0, min(1.0, t)))
            n_sel = counts.get(f"rho=0.0,h={s['half_lives'][0]}", 0)
            o.append(f'<g><title>ρ = 0：EMA 不起作用（4 個半衰期的格子相同）；對數概似差 {v:.2f} × 10⁻⁴；{n_sel} 折選到</title><rect x="{hx + 1}" y="{y + 1}" width="{cw * len(s["half_lives"]) - 2}" height="{ch - 2}" rx="2" fill="{fill}"/>'
                     f'<text x="{hx + cw * len(s["half_lives"]) / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" font-size="12" font-weight="600" fill="{tx}">{v:.2f}（h 不適用）</text>'
                     f'<text x="{hx + cw * len(s["half_lives"]) - 8}" y="{y + 14}" text-anchor="end" font-size="10" fill="{tx}">{n_sel} 折選到</text></g>')
            continue
        for j, h in enumerate(s["half_lives"]):
            v = vals[i, j]
            t = 1.0 - (v / vmin if vmin < 0 else 0.0)
            fill, tx = _seq_color(max(0.0, min(1.0, t)))
            n_sel = counts.get(f"rho={rho},h={h}", 0)
            o.append(f'<g><title>ρ = {rho:g}、h = {h}：對數概似差 {v:.2f} × 10⁻⁴；{n_sel} 折選到</title><rect x="{hx + j * cw + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{fill}"/>'
                     f'<text x="{hx + j * cw + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" font-size="12" font-weight="600" fill="{tx}">{v:.2f}</text>'
                     + (f'<text x="{hx + j * cw + cw - 6}" y="{y + 14}" text-anchor="end" font-size="10" fill="{tx}">{n_sel} 折選到</text>' if n_sel else "") + "</g>")
    ly = hy + len(s["rhos"]) * ch + 24
    pr = s["param_ranges"]
    pr_lam_lo, pr_lam_hi = LAM_BOUNDS
    o.append(f'<text x="16" y="{ly}" font-size="11" fill="{INK2}">逐折選到的 λ 範圍 {pr["lam"][0]:.2f} 到 {pr["lam"][1]:.2f}（界線 {pr_lam_lo:g}、{pr_lam_hi:g}）；α 範圍 {pr["alpha"][0]:.2f} 到 {pr["alpha"][1]:.2f}（界線 {ALPHA_BOUNDS[0]:g}、{ALPHA_BOUNDS[1]:g}）；撞界的折數見表。</text>')
    bc = s["boundary_counts"]
    o.append(f'<text x="16" y="{ly + 16}" font-size="11" fill="{INK2}">撞邊界（共 {bc["n_folds"]} 折）：λ 下界 {bc["lam_low"]}、λ 上界 {bc["lam_high"]}、b ≤ 0 {bc.get("b_nonpositive", 0)}、α 下界 {bc["alpha_low"]}、α 上界 {bc["alpha_high"]}。撞邊界 = 式子不合，不能解讀成損失趨避。</text>')
    for k in range(6):
        t = k / 5.0
        fill, tx = _seq_color(t)
        o.append(f'<rect x="{16 + k * 50}" y="{ly + 30}" width="48" height="16" rx="2" fill="{fill}"/><text x="{16 + k * 50 + 24}" y="{ly + 42}" text-anchor="middle" font-size="9" fill="{tx}">{(1 - t) * vmin:.1f}</text>')
    o.append(f'<text x="{16 + 6 * 50 + 8}" y="{ly + 42}" font-size="10" fill="{INK2}">（10⁻⁴ nats／列；深 = 最佳格）</text>')
    o.append("</svg>")
    return "\n".join(o)


LADDER_LABEL = {"H1p": "H1′ 共用參數的價值函數", "H1bp": "H1b′ ＋ 速度與套牢時間", "H2p": "H2′ ＋ 個人斜率（收縮）", "H3p": "H3′ 小型 MLP", "H4p": "H4′ MLP ＋ 客戶向量", "HG": "HG LightGBM（手工特徵）",
                "H1xp": "H1x′ 斜率依活躍度分兩個"}


def disp(m: str) -> str:
    """模型代號 → 顯示名（H1p → H1′）。"""
    return m[:-1] + "′" if m.endswith("p") else m


def ladder_svg(b: dict[str, Any]) -> str:
    """B：五層假設的樣本外改善（點 = 八折合併的相對改善，線 = 配對群 bootstrap 95% 區間）。主要 = 疊在彈性控制 offset 之上的 ′ 階梯。左：每層對 H0′；右：每層對前一層（H1′ 對 H0′、H1b′ 對 H1′、H2′ 對 H1b′、H3′ 對 H1b′、H4′ 對 H3′）與判定，另有側邊層 H1x′ 對 H1′。Y1 實心、Y2 空心。"""
    W, H = 940, 470
    o = _open(W, H, "五層假設的樣本外改善")
    o.append(f'<text x="16" y="24" font-size="16" font-weight="600" fill="{INK}">假設空間由緊到鬆：在沒看過的時期預測得更好嗎？（探索）</text>')
    o.append(f'<text x="16" y="44" font-size="11" fill="{INK2}">相對改善 = (NLL_簡單 − NLL_複雜) ÷ NLL_簡單，正 = 複雜的較好；點 = 2020Q1–2021Q4 八折合併，線 = 配對群 bootstrap 95% 區間。</text>')
    o.append(f'<text x="16" y="60" font-size="11" fill="{INK2}">實心 = Y1 有賣出（主要）；空心 = Y2 有交易（次要）。HG 是「手工特徵丟進樹」的對照，不屬於假設階梯。</text>')
    o.append(quick_banner(b, 80))
    rows_left = [("H1p", "H0p"), ("H1bp", "H0p"), ("H2p", "H0p"), ("H3p", "H0p"), ("H4p", "H0p"), ("HG", "H0p")]
    rows_right = [("H1p", "H0p"), ("H1bp", "H1p"), ("H2p", "H1bp"), ("H3p", "H1bp"), ("H4p", "H3p"), ("H1xp", "H1p")]
    panels = [("每一層對 H0′（彈性控制）", rows_left, 232, 300), ("每一層對前一層（H1x′ 是側邊層）", rows_right, 650, 200)]
    ys = [y for y in ("Y1", "Y2") if y in b]

    def get(y: str, bm: str, am: str) -> dict[str, Any] | None:
        return b[y]["ladder"]["comparisons"].get(f"{bm}_vs_{am}")

    top = 118
    rh = 44
    for title, rows, x0, w in panels:
        lo_all, hi_all = 0.0, 0.0
        for y in ys:
            for bm, am in rows:
                c = get(y, bm, am)
                if c and c["rel"]["lo"] is not None and np.isfinite(c["rel"]["lo"]):
                    lo_all, hi_all = min(lo_all, c["rel"]["lo"]), max(hi_all, c["rel"]["hi"])
        span = (hi_all - lo_all) or 0.01
        lo_all, hi_all = lo_all - 0.08 * span, hi_all + 0.12 * span
        sx = lambda v, x0=x0, w=w, lo_all=lo_all, hi_all=hi_all: x0 + w * (v - lo_all) / (hi_all - lo_all)  # noqa: E731
        o.append(f'<text x="{x0}" y="{top - 22}" font-size="12" font-weight="600" fill="{INK}">{title}</text>')
        o.append(f'<line x1="{sx(0):.1f}" y1="{top - 8}" x2="{sx(0):.1f}" y2="{top + len(rows) * rh}" stroke="{INK}" stroke-width="1"/>')
        for k in range(5):
            v = lo_all + (hi_all - lo_all) * k / 4
            o.append(f'<line x1="{sx(v):.1f}" y1="{top + len(rows) * rh}" x2="{sx(v):.1f}" y2="{top + len(rows) * rh + 4}" stroke="{GREY}"/><text x="{sx(v):.1f}" y="{top + len(rows) * rh + 16}" text-anchor="middle" font-size="9" fill="{INK2}">{100 * v:.1f}%</text>')
        if rows is rows_right and 0 < H1_GATE < hi_all:
            o.append(f'<line x1="{sx(H1_GATE):.1f}" y1="{top - 8}" x2="{sx(H1_GATE):.1f}" y2="{top + rh}" stroke="{ORANGE}" stroke-dasharray="3 3"/>')
            o.append(f'<text x="{sx(H1_GATE) + 3:.1f}" y="{top - 11}" font-size="9" fill="{ORANGE}">H1′ 門檻 0.5%</text>')
        for i, (bm, am) in enumerate(rows):
            yc = top + i * rh + rh / 2
            if x0 < 300:
                o.append(f'<text x="16" y="{yc + 4}" font-size="11" fill="{INK}">{esc(LADDER_LABEL[bm])}</text>')
            for k, y in enumerate(ys):
                c = get(y, bm, am)
                if not c or c["rel"]["lo"] is None or not np.isfinite(c["rel"]["lo"]):
                    continue
                r = c["rel"]
                yy = yc + (k - (len(ys) - 1) / 2) * 12
                col = ORANGE if bm == "HG" else BLUE
                o.append(f'<g><title>{esc(disp(bm))} 對 {esc(disp(am))}（{y}）：{_pct(r["value"], 2, True)}（{_pct(r["lo"], 2, True)} 到 {_pct(r["hi"], 2, True)}）；變差的折 {c["n_bad_folds"]}；判定 {esc(c["verdict"])}</title>'
                         f'<line x1="{sx(r["lo"]):.1f}" y1="{yy:.1f}" x2="{sx(r["hi"]):.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="2"/>'
                         + (f'<circle cx="{sx(r["value"]):.1f}" cy="{yy:.1f}" r="4.5" fill="{col}"/>' if k == 0 else f'<circle cx="{sx(r["value"]):.1f}" cy="{yy:.1f}" r="4" fill="{SURFACE}" stroke="{col}" stroke-width="2"/>') + "</g>")
                if rows is rows_right and k == 0:
                    o.append(f'<text x="{x0 + w + 8}" y="{yc + 4}" font-size="11" font-weight="600" fill="{INK}">{esc(c["verdict"])}</text>')
            if rows is rows_right:
                o.append(f'<text x="{x0 - 6}" y="{yc + 4}" text-anchor="end" font-size="10" fill="{INK2}">{esc(disp(bm))} 對 {esc(disp(am))}</text>')
    o.append(f'<text x="16" y="{top + 6 * rh + 52}" font-size="10" fill="{INK2}">判定：成功（下界 &gt; 0 且變差的折 ≤ 1；H1′ 對 H0′ 另需 ≥ 0.5%）／未達門檻／無法判定（區間含 0 或折間不一致）／較差（區間在 0 以下）。</text>')
    o.append(f'<text x="16" y="{top + 6 * rh + 68}" font-size="10" fill="{INK2}">八折是看過的時期；結論上限「只看方向」。壓力只相對於客戶在這家銀行的部位（沒有現金、他行資產、收入、融資）。</text>')
    o.append("</svg>")
    return "\n".join(o)


def write_figures(src: Path, out_dir: Path, which: tuple[str, ...] = ("response", "surface", "ladder")) -> list[Path]:
    """只讀結果 JSON（鍵 A、B）→ 三張 SVG。"""
    res = json.loads(src.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    if "response" in which and "A" in res:
        p = out_dir / "response.svg"
        p.write_text(response_svg(res["A"]), encoding="utf-8")
        paths.append(p)
    if "surface" in which and "B" in res:
        p = out_dir / "surface.svg"
        p.write_text(surface_svg(res["B"]), encoding="utf-8")
        paths.append(p)
    if "ladder" in which and "B" in res:
        p = out_dir / "ladder.svg"
        p.write_text(ladder_svg(res["B"]), encoding="utf-8")
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FAR-Trans 探索（事先登錄）：部位壓力（docs/far-pressure.md）")
    ap.add_argument("--part", required=True, choices=("A", "B", "B2", "auc", "svg"),
                    help="B2 = 事後診斷：H2′ 的 EM 跑到收斂（要先有 B 的結果）；auc = 事後描述：每折內的 AUC（只讀 B 的折快取）")
    ap.add_argument("--quick", action="store_true", help="10%% 面板；B 只跑 2020Q4 與 2021Q4；輸出只放 outputs/far_pressure/quick/，不寫 docs/experiments/far_pressure.json")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--folds", default=None, help="B：逗號分隔的測試季（只能在 2020Q1–2021Q4）")
    ap.add_argument("--outcomes", default="Y1,Y2", help="B：要跑的結果（Y1 主要，Y2 次要）")
    ap.add_argument("--device", default="auto", help="auto／cuda／cpu")
    ap.add_argument("--force", action="store_true", help="B：忽略折的快取")
    ap.add_argument("--no-gbm", action="store_true", help="B：不跑 HG、HG0 與所有 ′ 的主要階梯（沒有 lightgbm 時；退回線性控制版）")
    ap.add_argument("--no-linear", action="store_true", help="B：不跑次要的線性控制版（H0 到 H4；省時間）")
    ap.add_argument("--svg-src", default=None, help="svg：結果 JSON 路徑（預設 docs/experiments/far_pressure.json）；--quick 時預設 outputs/far_pressure/quick/far_pressure_quick.json，圖寫到 outputs/far_pressure/quick/fig/")
    ap.add_argument("--raw-dir", default=str(fp.RAW_DIR))
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows 導向檔案時預設是 cp950，中文日誌會丟 UnicodeEncodeError
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    t0 = time.time()
    qdir = OUT_DIR / "quick"
    if args.part == "svg":
        src = Path(args.svg_src) if args.svg_src else (qdir / "far_pressure_quick.json" if args.quick else OUT_JSON)
        paths = write_figures(src, qdir / "fig" if args.quick else FIG_DIR)
        for p in paths:
            log(f"已寫 {p}")
        return 0
    reps = args.reps or (QUICK_REPS if args.quick else REPS)
    folds = tuple(f for f in args.folds.split(",") if f) if args.folds else (QUICK_FOLDS if args.quick else FOLDS)
    bad = [f for f in folds if f not in FOLDS]
    if args.part in ("B", "B2", "auc") and bad:
        raise AssertionError(f"折 {bad} 不在 2020Q1–2021Q4（2022 年不得碰）")  # 在載入資料之前就擋下來
    if args.part == "auc":  # 只讀 B 的折快取，不載入資料
        outs = tuple(y for y in args.outcomes.split(",") if y)
        au = auc_report("quick" if args.quick else "full", folds, outs)
        if args.quick:
            fc.write_json_key(qdir / "far_pressure_quick.json", "B_auc", au)
        else:
            ok, why = is_complete_run("auc", folds, outs)
            fc.write_json_key(OUT_DIR / ("far_pressure_auc.json" if ok else "far_pressure_auc_partial.json"), "B_auc", au)  # 先寫暫存；完整的一次才更新已發表的檔（部分執行另存，不蓋掉完整那份的暫存）
            if ok:
                fc.write_json_key(OUT_JSON, "B_auc", au)
            else:
                log_not_published("auc", why)
        for y in outs:
            log(f"auc {y}：" + "；".join(f"{k} 平均 {v['mean']:+.4f}（{v['n_pos']}/{v['n_folds']} 折為正）" for k, v in au[y]["diffs"].items()))
        return 0
    if args.part == "B2":
        bsrc = qdir / "far_pressure_quick.json" if args.quick else OUT_JSON
        bres = json.loads(bsrc.read_text(encoding="utf-8")).get("B") if bsrc.exists() else None
        if not bres or not all(y in bres for y in args.outcomes.split(",") if y):
            raise AssertionError(f"B2 需要先跑完 B（{bsrc} 沒有 B 的結果）")
    jd = fj.JointData.load(fp.OUT_DIR / ("quick" if args.quick else ""))  # 與 ft.load_data 相同的 jd，但不建 RowP1（這個研究用不到，完整資料很慢）
    store = build_store(jd, args.raw_dir)
    if args.part == "A":
        store_open = build_store(jd, args.raw_dir, exclude_open_cost=True)
        a = run_part_a(jd, store, args.raw_dir, reps, 200 if args.quick else 1000, args.quick, store_open)
        a["config"]["seconds"] = round(time.time() - t0)
        a["config"]["peak_rss_gb"] = peak_rss_gb()
        if args.quick:
            fc.write_json_key(qdir / "far_pressure_quick.json", "A", a)
        else:
            fc.write_json_key(OUT_DIR / "far_pressure_A.json", "A", a)  # 先寫暫存；整個 A 成功才搬到 docs/experiments/
            fc.write_json_key(OUT_JSON, "A", a)
        log(f"A 完成（{time.time() - t0:.0f} 秒）")
        return 0
    outcomes = tuple(y for y in args.outcomes.split(",") if y)
    dev = pick_device(args.device)
    log(f"B：裝置 {dev}；折 {list(folds)}；結果 {list(outcomes)}")
    tag = "quick" if args.quick else "full"
    if args.part == "B2":
        b2 = run_part_b2(jd, store, bres, folds, outcomes, reps, dev, tag, args.force)
        b2["peak_rss_gb"] = peak_rss_gb()
        if args.quick:
            fc.write_json_key(qdir / "far_pressure_quick.json", "B2_h2conv", b2)
        else:
            ok, why = is_complete_run("B2", folds, outcomes)
            fc.write_json_key(OUT_DIR / ("far_pressure_B2.json" if ok else "far_pressure_B2_partial.json"), "B2_h2conv", b2)  # 先寫暫存；完整的一次才更新已發表的檔
            if ok:
                fc.write_json_key(OUT_JSON, "B2_h2conv", b2)
            else:
                log_not_published("B2", why)
        log(f"B2 完成（{time.time() - t0:.0f} 秒）")
        return 0
    b = run_part_b(jd, store, folds, outcomes, reps, dev, args.quick, tag, args.force, not args.no_gbm, not args.no_linear)
    if "Y1" in outcomes:
        log("B：敏感度：排除期初載入的部位（Y1 的 H0 與 H1）")
        b["sens_open_cost"] = run_part_b_sens_open(jd, args.raw_dir, folds, reps, dev, tag, args.force)
    if args.quick:
        fc.write_json_key(qdir / "far_pressure_quick.json", "B", b)
        for line in smoke_checks(b):
            log("冒煙檢查通過：" + line)
    else:
        ok, why = is_complete_run("B", folds, outcomes, not args.no_gbm, not args.no_linear)
        fc.write_json_key(OUT_DIR / ("far_pressure_B.json" if ok else "far_pressure_B_partial.json"), "B", b)  # 先寫暫存；完整的一次才更新已發表的檔
        if ok:
            fc.write_json_key(OUT_JSON, "B", b)
        else:
            log_not_published("B", why)
    log(f"B 完成（{time.time() - t0:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
