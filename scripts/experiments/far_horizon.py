"""FAR-Trans 階段 3：多時間尺度（h 週內有沒有交易、下一次交易在第幾週）、個人節奏／日曆特徵、隨時間重校。
設計與事先登錄的規則：docs/far-trans-horizon.md。面板、切分、群、Boot、指標沿用階段 1（far_panel.py、far_models.py，import 重用，不複製）。

    uv run --with scikit-learn --with lightgbm --with pyarrow python scripts/experiments/far_horizon.py [--quick] [--parts direct,hazard,recal] [--reps 2000] --confirm-final
    uv run --with matplotlib python scripts/experiments/far_horizon.py --figure      # 只讀 docs/experiments/far_horizon.json 畫圖

- 不呼叫 LLM。GRU 部分（--parts gru）才需要 torch，其餘只需要 numpy、pandas、sklearn、lightgbm、pyarrow；重依賴都在函式內才 import，所以單元測試只需要 numpy、pandas。
- 雙重保留（DH）：新抽 20% 的群（種子 20261117，不含階段 1 的 holdout），階段 3 的所有擬合、校準、選擇都不碰它們。
- 非 --quick 的施測會評估 2022 測試期，需要 --confirm-final，否則在載入資料前拒絕；--quick 與 --figure 不需要。
- --quick：10% 的面板；**不計算任何測試期指標**（評估期改成驗證期，校準也在驗證期，只確認程式跑得通）。
- 結果（只有彙總，沒有客戶 ID）：docs/experiments/far_horizon.json；--quick 的結果放在面板資料夾（gitignored）。
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_horizon.json"
FIG_DIR = ROOT / "docs" / "far-trans-horizon"
SEED = fm.SEED
EPS = fm.EPS
HORIZONS = (1, 2, 4, 13, 26)
KMAX = 26
DH_SEED = 20261117
HAZ_TRAIN_ORIGINS, HAZ_VAL_ORIGINS = 500_000, 150_000
CARVE_WEEKS = 13
IBS_W = {1: 0.5, 2: 1.5, 4: 5.5, 13: 11.0, 26: 6.5}  # 梯形權重，總和 25
CINDEX_BINS = 128

RHY_COLS = [
    "gap_n", "gap_mean", "gap_med", "gap_cv", "gap_cur_ratio_med", "gap_cur_ratio_mean", "acf_4w", "acf_5w", "acf_13w",
    "wom_share", "wom_rate_ratio", "dom_match", "wd_mon", "wd_tue", "wd_wed", "wd_thu", "wd_fri", "wd_conc",
    "life_rate", "rate_52_norm", "rate_13_vs_life",
]
CAL_COLS = ["cal_month", "cal_wom", "cal_qtr_end", "cal_month_end", "cal_n_hol", "cal_n_hol_prev"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 日曆（只用日期算術；希臘國定假日近似）
# ---------------------------------------------------------------------------------------------


def greek_holidays(years) -> set[date]:
    """固定日期 + 東正教復活節相關（清潔星期一 −48、耶穌受難日 −2、復活節星期一 +1、聖靈降臨節星期一 +50）。近似：不含證交所的其他休市日。"""
    from dateutil.easter import EASTER_ORTHODOX, easter

    out: set[date] = set()
    for y in years:
        for m, d in ((1, 1), (1, 6), (3, 25), (5, 1), (8, 15), (10, 28), (12, 25), (12, 26)):
            out.add(date(y, m, d))
        e = easter(y, EASTER_ORTHODOX)
        for off in (-48, -2, 1, 50):
            out.add(e + timedelta(days=off))
    return out


def calendar_table(n_weeks: int, start: pd.Timestamp) -> dict[str, np.ndarray]:
    """每週（編號 0 起）的日曆：月（週四所在）、月內第幾週（週一的 (日−1)//7）、含季末、含月底、平日國定假日天數、日段（1–10、11–20、21–）天數比例；hol_cum = 假日天數前綴和。"""
    days = pd.date_range(start, periods=n_weeks * 7, freq="D")
    mon, thu = days[0::7], days[3::7]
    hol = greek_holidays(range(days[0].year, days[-1].year + 1))
    is_hol = np.array([(d.date() in hol) and d.weekday() < 5 for d in days]).reshape(n_weeks, 7)
    band = np.where(days.day <= 10, 0, np.where(days.day <= 20, 1, 2)).reshape(n_weeks, 7)
    n_hol = is_hol.sum(1).astype(np.float32)
    return {
        "month": thu.month.to_numpy().astype(np.float32), "wom": ((mon.day.to_numpy() - 1) // 7).astype(np.float32),
        "qtr_end": days.is_quarter_end.reshape(n_weeks, 7).any(1).astype(np.float32), "month_end": days.is_month_end.reshape(n_weeks, 7).any(1).astype(np.float32),
        "n_hol": n_hol, "hol_cum": np.concatenate([[0.0], np.cumsum(n_hol)]).astype(np.float32),
        "dom_frac": np.stack([(band == b).mean(1) for b in range(3)], axis=1).astype(np.float32),
    }


def cal_block(tab: dict[str, np.ndarray], target_week: np.ndarray) -> np.ndarray:
    """目標週（編號）的 6 欄日曆：月、月內第幾週、含季末、含月底、該週假日天數、前一週假日天數。"""
    w = np.asarray(target_week, np.int64)
    return np.stack([tab["month"][w], tab["wom"][w], tab["qtr_end"][w], tab["month_end"][w], tab["n_hol"][w], tab["n_hol"][np.maximum(w - 1, 0)]], axis=1).astype(np.float32)


def hol_window(tab: dict[str, np.ndarray], t: np.ndarray, h: int) -> np.ndarray:
    """第 t+1 到 t+h 週的假日天數。"""
    c = tab["hol_cum"]
    t = np.asarray(t, np.int64)
    return (c[t + h + 1] - c[t + 1]).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# 目標：h 週內有沒有交易、下一次交易的週數、刪失
# ---------------------------------------------------------------------------------------------


def horizon_targets(cid: np.ndarray, week: np.ndarray, y1: np.ndarray, cfg: fp.Config, last_full: int, hs=HORIZONS) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """面板列（依 cid、week 排序、同客戶的週連續）→ 每個 h 的 (y_h, ok, split_h)。
    y_h = 第 t+1 到 t+h 週有沒有任何行為交易；ok = 窗口在資料內（同客戶有 h 個連續的目標週）；split_h：窗口整段落在哪個切分（−1 = 跨界或 ok 為假）。"""
    n = len(cid)
    cs = np.concatenate([[0], np.cumsum(y1, dtype=np.int64)])
    idx = np.arange(n)
    out = {}
    uw = np.arange(int(week.max()) + 1)
    for h in hs:
        end = idx + h - 1
        endc = np.minimum(end, n - 1)
        ok = (end < n) & (cid[endc] == cid)
        yh = ((cs[np.minimum(end + 1, n)] - cs[idx]) > 0) & ok
        sp = np.where(ok, fp.window_split(uw + 1, uw + h, cfg, last_full)[week], -1).astype(np.int8)
        out[h] = (yh.astype(np.int8), ok, sp)
    return out


def next_event_week(cid: np.ndarray, y1: np.ndarray, kmax: int = KMAX) -> np.ndarray:
    """每列的 T：第 t+1 週起第一次有交易的是第 T 週（1 到 kmax）；kmax 週內沒有（或到客戶最後一列都沒有）= 0。"""
    pos = np.flatnonzero(y1 == 1)
    n = len(cid)
    if len(pos) == 0:
        return np.zeros(n, np.int16)
    idx = np.arange(n)
    j = np.searchsorted(pos, idx)
    p = pos[np.minimum(j, len(pos) - 1)]
    e = p - idx + 1
    ok = (j < len(pos)) & (cid[p] == cid) & (e <= kmax)
    return np.where(ok, e, 0).astype(np.int16)


def run_length_same_split(cid: np.ndarray, split1: np.ndarray) -> np.ndarray:
    """maxk：從這一列起，同客戶、同切分（split1 ≥ 0）的連續列數；split1 < 0 的列為 0。窗口 t+1 到 t+k（k ≤ maxk）一定整段落在同一切分。"""
    n = len(cid)
    brk = np.ones(n, bool)
    brk[1:] = (cid[1:] != cid[:-1]) | (split1[1:] != split1[:-1])
    seg = np.cumsum(brk) - 1
    seg_end = np.r_[np.flatnonzero(brk)[1:], n]
    run = seg_end[seg] - np.arange(n)
    return np.where(split1 >= 0, run, 0).astype(np.int16)


def expand_hazard(rows: np.ndarray, maxk: np.ndarray, e: np.ndarray, kmax: int = KMAX) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """原點列 → (原點, k) 的人 × 週列（離散時間風險的訓練資料）。每個原點的 k 從 1 到 min(kmax, maxk, 第一次交易的週)；事件只在 k = e（e ≤ min(kmax, maxk)）時為 1，否則刪失。"""
    cap = np.minimum(maxk[rows].astype(np.int64), kmax)
    ev = e[rows].astype(np.int64)
    has_ev = (ev > 0) & (ev <= cap)
    length = np.where(has_ev, ev, cap)
    rep = np.repeat(np.arange(len(rows)), length)
    k = np.arange(int(length.sum())) - np.repeat(np.cumsum(length) - length, length) + 1
    y = (has_ev[rep] & (k == ev[rep])).astype(np.int8)
    return rows[rep], k.astype(np.float32), y


def cumulative_from_hazard(haz: np.ndarray, h: int) -> np.ndarray:
    """F(h) = 1 − Π_{k ≤ h}(1 − h_k)；haz 的欄 0 是 k = 1。"""
    return 1.0 - np.prod(1.0 - np.clip(haz[:, :h], 0.0, 1.0), axis=1)


def pmf_from_hazard(haz: np.ndarray) -> np.ndarray:
    """(n, K) 的風險 → (n, K+1) 的 pmf：P(T = k) = h_k Π_{j<k}(1−h_j)，最後一欄 = P(T > K)。"""
    h = np.clip(haz, 0.0, 1.0)
    surv = np.cumprod(1.0 - h, axis=1)
    prev = np.concatenate([np.ones((len(h), 1)), surv[:, :-1]], axis=1)
    return np.concatenate([h * prev, surv[:, -1:]], axis=1)


def geometric(p: np.ndarray, h: int) -> np.ndarray:
    """幾何基準：1 − (1 − p)^h。"""
    p = np.clip(np.asarray(p, np.float64), 0.0, 1.0)
    return 1.0 - (1.0 - p) ** h


# ---------------------------------------------------------------------------------------------
# 個人節奏特徵（嚴格因果）
# ---------------------------------------------------------------------------------------------


def events_to_matrices(cid: np.ndarray, week: np.ndarray, weekday: np.ndarray, day: np.ndarray, n_cust: int, n_weeks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐筆行為交易 → (客戶, 週) 的筆數 N、週一到週五的筆數 WD (5, C, W)、日段（1–10、11–20、21–）的筆數 DOM (3, C, W)。週末的交易只算在 N。"""
    cw = n_cust * n_weeks
    flat = cid.astype(np.int64) * n_weeks + week
    N = np.bincount(flat, minlength=cw).reshape(n_cust, n_weeks).astype(np.float64)
    WD = np.stack([np.bincount(flat[weekday == j], minlength=cw).reshape(n_cust, n_weeks) for j in range(5)]).astype(np.float64)
    band = np.where(day <= 10, 0, np.where(day <= 20, 1, 2))
    DOM = np.stack([np.bincount(flat[band == b], minlength=cw).reshape(n_cust, n_weeks) for b in range(3)]).astype(np.float64)
    return N, WD, DOM


def _prefix(mat: np.ndarray) -> np.ndarray:
    """(..., W) → (..., W+1)，cs[..., k] = 第 0 到 k−1 週的和。"""
    out = np.zeros(mat.shape[:-1] + (mat.shape[-1] + 1,))
    np.cumsum(mat, axis=-1, out=out[..., 1:])
    return out


def gap_stats(N: np.ndarray) -> dict[str, np.ndarray]:
    """每個「有交易的週」之後的間隔統計（只含已經發生的間隔）：回傳 (C, W) 的 gap_n、gap_mean、gap_cv、gap_med（沒有交易的週取值無意義，由 last_active 取用）。"""
    C, W = N.shape
    c, w = np.nonzero(N > 0)
    n = len(c)
    out = {k: np.full((C, W), np.nan) for k in ("mean", "cv", "med")}
    out["n"] = np.zeros((C, W))
    if n == 0:
        return out
    first = np.ones(n, bool)
    first[1:] = c[1:] != c[:-1]
    gap = np.zeros(n)
    gap[1:] = (w[1:] - w[:-1]).astype(float)
    gap[first] = 0.0
    seg0 = np.maximum.accumulate(np.where(first, np.arange(n), 0))
    gn = (np.arange(n) - seg0).astype(float)
    cs, cs2 = np.cumsum(gap), np.cumsum(gap**2)
    s1, s2 = cs - cs[seg0], cs2 - cs2[seg0]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(gn > 0, s1 / gn, np.nan)
        var = np.maximum(s2 / gn - mean**2, 0.0)
        cv = np.where(gn >= 2, np.sqrt(var) / mean, np.nan)
    med = np.full(n, np.nan)
    cur: list[float] = []
    for i in range(n):
        if first[i]:
            cur = []
        else:
            bisect.insort(cur, gap[i])
            m = len(cur)
            med[i] = cur[m // 2] if m % 2 else 0.5 * (cur[m // 2 - 1] + cur[m // 2])
    out["n"][c, w], out["mean"][c, w], out["cv"][c, w], out["med"][c, w] = gn, mean, cv, med
    return out


def _acf(CA: np.ndarray, CAA: np.ndarray, cid: np.ndarray, t: np.ndarray, entry: np.ndarray, lag: int, min_pairs: int = 26) -> np.ndarray:
    """第 entry 週以來、到第 t 週為止的「每週有沒有交易」在落後 lag 週的皮爾森自相關（0/1 序列）。"""
    s0 = entry[cid] + lag
    n = t - s0 + 1
    ok = n >= min_pairs
    s0 = np.where(ok, s0, t)
    nn = np.maximum(n, 1).astype(np.float64)
    sx = CA[cid, t + 1] - CA[cid, s0]
    sy = CA[cid, np.maximum(t + 1 - lag, 0)] - CA[cid, np.maximum(s0 - lag, 0)]
    sxy = CAA[cid, t + 1] - CAA[cid, s0]
    mx, my = sx / nn, sy / nn
    vx, vy = mx * (1 - mx), my * (1 - my)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (sxy / nn - mx * my) / np.sqrt(vx * vy)
    return np.where(ok & (vx * vy > 1e-12), r, np.nan)


def build_rhythm(cid: np.ndarray, t: np.ndarray, entry: np.ndarray, N: np.ndarray, WD: np.ndarray, DOM: np.ndarray, tab: dict[str, np.ndarray]) -> pd.DataFrame:
    """面板列 (cid, t) 的個人節奏特徵（RHY_COLS）。只用第 t 週（含）以前的 N、WD、DOM；日曆只用日期算術。
    cid、t：(n,) 整數；entry：(C,) 每位客戶的進入週；N (C, W)、WD (5, C, W)、DOM (3, C, W)；t ≤ W−1。"""
    cid = np.asarray(cid, np.int64)
    t = np.asarray(t, np.int64)
    C, W = N.shape
    A = (N > 0).astype(np.float64)
    CA = _prefix(A)
    last_active = np.maximum.accumulate(np.where(A > 0, np.arange(W)[None, :], -1), axis=1)
    g = gap_stats(N)
    lw = last_active[cid, t]
    has = lw >= 0
    lwc = np.maximum(lw, 0)
    out: dict[str, np.ndarray] = {}
    out["gap_n"] = np.where(has, g["n"][cid, lwc], 0.0)
    out["gap_mean"], out["gap_med"], out["gap_cv"] = (np.where(has, g[k][cid, lwc], np.nan) for k in ("mean", "med", "cv"))
    cur = (t - lwc + 1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["gap_cur_ratio_med"] = np.where(has, cur / out["gap_med"], np.nan)
        out["gap_cur_ratio_mean"] = np.where(has, cur / out["gap_mean"], np.nan)
    for lag in (4, 5, 13):
        AA = np.zeros_like(A)
        AA[:, lag:] = A[:, lag:] * A[:, :-lag]
        out[f"acf_{lag}w"] = _acf(CA, _prefix(AA), cid, t, entry, lag)
    # 日曆規律：月內第幾週、日段
    wom_w = tab["wom"][:W].astype(np.int64)
    tgt = t + 1
    wom_t = tab["wom"][tgt].astype(np.int64)
    CAW = np.stack([_prefix(A * (wom_w == j)[None, :]) for j in range(5)])  # (5, C, W+1)
    P = np.stack([np.concatenate([[0.0], np.cumsum(wom_w == j)]) for j in range(5)])  # (5, W+1)
    tot = CA[cid, t + 1]
    cnt_j = CAW[wom_t, cid, t + 1]
    n_wom = P[wom_t, t + 1] - P[wom_t, entry[cid]]
    span = (t - entry[cid] + 1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["wom_share"] = np.where(tot > 0, cnt_j / tot, np.nan)
        own = tot / span
        out["wom_rate_ratio"] = np.where((n_wom >= 4) & (tot > 0), (cnt_j / n_wom) / own, np.nan)
    del CAW
    DC = _prefix(DOM)  # (3, C, W+1)
    dsum = DC[:, cid, t + 1]  # (3, n)
    dtot = dsum.sum(0)
    frac = tab["dom_frac"][tgt].astype(np.float64)  # (n, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["dom_match"] = np.where(dtot > 0, ((dsum / dtot).T * frac).sum(1), np.nan)
    del DC
    WC = _prefix(WD)
    wsum = WC[:, cid, t + 1]
    wtot = wsum.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = wsum / wtot
    for j, nm in enumerate(("mon", "tue", "wed", "thu", "fri")):
        out[f"wd_{nm}"] = np.where(wtot > 0, share[j], np.nan)
    out["wd_conc"] = np.where(wtot > 0, (share**2).sum(0), np.nan)
    # 年資標準化
    life = tot / span
    out["life_rate"] = life
    a52 = CA[cid, t + 1] - CA[cid, np.maximum(t + 1 - 52, 0)]
    a13 = CA[cid, t + 1] - CA[cid, np.maximum(t + 1 - 13, 0)]
    out["rate_52_norm"] = a52 / np.minimum(52.0, span)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["rate_13_vs_life"] = np.where(life > 0, (a13 / np.minimum(13.0, span)) / life, np.nan)
    return pd.DataFrame({k: np.asarray(out[k], np.float32) for k in RHY_COLS})


def load_events(pdir: Path, raw_dir: Path, cfg: fp.Config, last_full: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """原始交易 → N、WD、DOM；規則同 far_panel：去掉 2018-01-02 期初載入與不完整的最後一週，客戶編號用 customers.parquet 對應。"""
    tx = pd.read_csv(raw_dir / "transactions.csv", usecols=["customerID", "timestamp"], parse_dates=["timestamp"])
    cust = pd.read_parquet(pdir / "customers.parquet", columns=["customerID", "cid"])
    tx["date"] = tx["timestamp"].dt.normalize()
    tx = tx[tx["date"] != cfg.open_date]
    tx["week"] = fp.week_of(tx["date"], cfg.start)
    tx = tx[tx["week"] <= last_full]
    tx["cid"] = tx["customerID"].map(pd.Series(cust["cid"].to_numpy(), index=cust["customerID"]))
    tx = tx.dropna(subset=["cid"])
    return events_to_matrices(tx["cid"].to_numpy(np.int64), tx["week"].to_numpy(np.int64), tx["date"].dt.day_of_week.to_numpy(), tx["date"].dt.day.to_numpy(), int(cust["cid"].max()) + 1, last_full + 1)


def ensure_rhythm(pdir: Path, panel: pd.DataFrame, raw_dir: Path, cfg: fp.Config, last_full: int, tab: dict[str, np.ndarray]) -> pd.DataFrame:
    """節奏特徵（與面板同列順序）。存成 rhythm.parquet（不進 git，檔頭帶 cid、week 供對齊檢查）；對得上就讀，否則重建。"""
    path = pdir / "rhythm.parquet"
    cid, wk = panel["cid"].to_numpy(), panel["week"].to_numpy()
    if path.exists():
        r = pd.read_parquet(path)
        if len(r) == len(panel) and (r["cid"].to_numpy() == cid).all() and (r["week"].to_numpy() == wk).all() and list(r.columns[2:]) == RHY_COLS:
            log(f"節奏特徵：讀取 {path.name}")
            return r[RHY_COLS]
    log("節奏特徵：從原始交易建立")
    N, WD, DOM = load_events(pdir, raw_dir, cfg, last_full)
    if not np.array_equal(N[cid.astype(np.int64), wk.astype(np.int64)], panel["n_tx_1w"].to_numpy().astype(np.float64)):
        raise ValueError("原始交易建出的每週筆數與面板的 n_tx_1w 對不上")
    entry = np.zeros(N.shape[0], np.int64)
    first = np.r_[True, cid[1:] != cid[:-1]]
    entry[cid[first]] = wk[first]
    t0 = time.time()
    feat = build_rhythm(cid, wk.astype(np.int64), entry, N, WD, DOM, tab)
    log(f"  節奏特徵 {len(feat):,} 列 × {len(RHY_COLS)} 欄（{time.time() - t0:.0f} 秒）")
    out = pd.concat([pd.DataFrame({"cid": cid, "week": wk}), feat], axis=1)
    out.to_parquet(path, index=False)
    return feat


# ---------------------------------------------------------------------------------------------
# 特徵矩陣（直接模型與風險模型）
# ---------------------------------------------------------------------------------------------


class Features:
    def __init__(self, panel: pd.DataFrame, rhy: pd.DataFrame, tab: dict[str, np.ndarray]):
        self.beh = panel[fm.BEH].to_numpy(np.float32)
        self.cust = rhy[RHY_COLS].to_numpy(np.float32)
        self.week = panel["week"].to_numpy().astype(np.int64)
        self.tab = tab

    def direct(self, rows: np.ndarray, kind: str, h: int) -> tuple[np.ndarray, list[str]]:
        """kind：beh（A0）、cust（A1，+ 個人節奏）、rhy（A2，+ 日曆；日曆指向第 t+1 週，另有 h 週窗口內的假日天數）。"""
        parts, names = [self.beh[rows]], list(fm.BEH)
        if kind in ("cust", "rhy"):
            parts.append(self.cust[rows])
            names += RHY_COLS
        if kind == "rhy":
            t = self.week[rows]
            parts += [cal_block(self.tab, t + 1), hol_window(self.tab, t, h)[:, None]]
            names += [*CAL_COLS, "cal_n_hol_win"]
        return np.hstack(parts), names

    def hazard(self, rows: np.ndarray, k: np.ndarray, kind: str) -> tuple[np.ndarray, list[str]]:
        """風險模型的輸入：原點特徵 + （rhy）個人節奏與第 t+k 週的日曆 + k。"""
        parts, names = [self.beh[rows]], list(fm.BEH)
        if kind == "rhy":
            parts += [self.cust[rows], cal_block(self.tab, self.week[rows] + k.astype(np.int64))]
            names += [*RHY_COLS, *CAL_COLS]
        parts.append(k[:, None].astype(np.float32))
        names.append("k")
        return np.hstack(parts), names


def group_gain(names: list[str], gain: np.ndarray) -> dict[str, float]:
    tot = float(gain.sum()) or 1.0
    g = {"behaviour": 0.0, "rhythm": 0.0, "calendar": 0.0, "k": 0.0}
    for nm, v in zip(names, gain):
        key = "rhythm" if nm in RHY_COLS else ("calendar" if (nm in CAL_COLS or nm == "cal_n_hol_win") else ("k" if nm == "k" else "behaviour"))
        g[key] += float(v) / tot
    return g


# ---------------------------------------------------------------------------------------------
# 隨時間重校（嚴格無偷看）
# ---------------------------------------------------------------------------------------------


def fit_intercept(logit_p: np.ndarray, y: np.ndarray, iters: int = 30) -> float:
    """在 logit 上加一個截距 δ 的最大概似（牛頓法，步長夾在 ±1，δ 夾在 ±3）。"""
    d = 0.0
    for _ in range(iters):
        s = 1.0 / (1.0 + np.exp(-(logit_p + d)))
        hess = float((s * (1 - s)).sum())
        if hess < 1e-9:
            break
        step = float((y - s).sum()) / hess
        d += float(np.clip(step, -1.0, 1.0))
        if abs(step) < 1e-8:
            break
    return float(np.clip(d, -3.0, 3.0))


def rolling_recal(week: np.ndarray, y: np.ndarray, p_static: np.ndarray, raw: np.ndarray, usable: np.ndarray, eval_idx: np.ndarray, h: int, window: int, method: str,
                  min_rows: int = 2000) -> np.ndarray:
    """逐預測週重校。原點週 t 的預測只用原點週 s ∈ [t−h−window+1, t−h] 的已實現結果（標籤到第 s+h ≤ t 週結束才實現）。
    week、y、p_static、raw、usable：全部列（同長度）；eval_idx：要出預測的列號。method："int"（在靜態機率的 logit 上加截距）或 "iso"（在原始分數上重擬合等滲）。
    擬合列不足 min_rows 或沒有正例／反例時退回靜態機率。回傳 eval_idx 各列的機率。"""
    out = np.array(p_static[eval_idx], dtype=np.float64)
    order = np.argsort(week, kind="stable")
    ws = week[order]
    ew = week[eval_idx]
    for t in np.unique(ew):
        a, b = np.searchsorted(ws, t - h - window + 1, "left"), np.searchsorted(ws, t - h, "right")
        fit = order[a:b]
        fit = fit[usable[fit]]
        sel = np.flatnonzero(ew == t)
        if len(fit) < min_rows or y[fit].min() == y[fit].max():
            continue
        if method == "int":
            p = np.clip(p_static[fit].astype(np.float64), EPS, 1 - EPS)
            d = fit_intercept(np.log(p / (1 - p)), y[fit].astype(np.float64))
            q = np.clip(p_static[eval_idx[sel]].astype(np.float64), EPS, 1 - EPS)
            out[sel] = 1.0 / (1.0 + np.exp(-(np.log(q / (1 - q)) + d)))
        else:
            out[sel] = fm.iso_fit(raw[fit], y[fit]).predict(raw[eval_idx[sel]])
    return out


def fixed_bin_ratios(p_static: np.ndarray, y: np.ndarray, p_method: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """箱界 = 靜態模型預測的十分位（固定）；各箱：平均預測、平均實際、實際 ÷ 預測。"""
    edges = np.unique(np.quantile(p_static, np.linspace(0, 1, n_bins + 1)[1:-1]))
    b = np.searchsorted(edges, p_static, side="right")
    out = []
    for j in range(len(edges) + 1):
        m = b == j
        if m.any():
            mp, mo = float(p_method[m].mean()), float(y[m].mean())
            out.append({"mean_pred": mp, "mean_obs": mo, "n": int(m.sum()), "ratio": mo / mp if mp > 0 else float("nan")})
    return out


def bins_in_range(rel: list[dict[str, float]], lo: float = 0.8, hi: float = 1.25) -> int:
    return int(sum(1 for r in rel if np.isfinite(r["ratio"]) and lo <= r["ratio"] <= hi))


# ---------------------------------------------------------------------------------------------
# C 指數（Harrell；離散時間 × 分數分箱的直方圖，和 binary_metrics 的 AUC 同一套做法）
# ---------------------------------------------------------------------------------------------


def _bin_scores(score: np.ndarray, nb: int) -> np.ndarray:
    edges = np.unique(np.quantile(score, np.linspace(0, 1, nb + 1)[1:-1]))
    return np.searchsorted(edges, score, side="right")


def _c_from_hist(E: np.ndarray, U: np.ndarray) -> np.ndarray:
    """E、U：(..., K, nb)，K 為時間；E[k] = 事件發生在第 k 週（k 從 1）的列的分數直方圖；U[k] = 「確定第 k 週還沒有事件」（T > k）的列的直方圖
    （事件列放在 u = T−1，刪失列放在 u = 觀察到的週數）。事件列的分數高於對方 = 一致；同分算 0.5。"""
    S = np.flip(np.cumsum(np.flip(U, axis=-2), axis=-2), axis=-2)  # S[k] = Σ_{m ≥ k} U[m]
    below = np.cumsum(S, axis=-1) - S
    conc = (E * (below + 0.5 * S)).sum((-1, -2))
    denom = (E.sum(-1) * S.sum(-1)).sum(-1)
    return conc / denom


def cindex_hist(score: np.ndarray, e: np.ndarray, cens: np.ndarray, code: np.ndarray, n_groups: int, nb: int, kmax: int = KMAX) -> tuple[np.ndarray, np.ndarray]:
    """e：事件發生的週（1 到 kmax，沒有事件 = 0）；cens：沒有事件時，確定沒事件的週數（COMMON 列 = kmax）。回傳每群的 (E, U)，形狀 (n_groups, kmax, nb)。"""
    b = _bin_scores(score, nb)
    ev = e > 0
    u = np.where(ev, e - 1, cens)
    size = kmax * nb
    E = np.bincount(code[ev] * size + (e[ev] - 1) * nb + b[ev], minlength=n_groups * size).reshape(n_groups, kmax, nb)
    ku = u >= 1
    U = np.bincount(code[ku] * size + (u[ku] - 1) * nb + b[ku], minlength=n_groups * size).reshape(n_groups, kmax, nb)
    return E.astype(np.float32), U.astype(np.float32)


def cindex_with_ci(score: np.ndarray, e: np.ndarray, cens: np.ndarray, boot: "fm.Boot", nb: int, reps: int) -> fm.Est:
    """合併全部列的 C 指數 + 群 bootstrap（reps 次，用 boot 的前 reps 組權重，所以不同模型配對）。"""
    E, U = cindex_hist(score, e, cens, boot.code, boot.K, nb)
    point = float(_c_from_hist(E.sum(0).astype(np.float64), U.sum(0).astype(np.float64)))
    K = boot.K
    Ef, Uf = E.reshape(K, -1), U.reshape(K, -1)
    draws = []
    for i in range(0, reps, 50):
        w = boot.W32[i:min(i + 50, reps)]
        draws.append(_c_from_hist((w @ Ef).reshape(len(w), KMAX, nb).astype(np.float64), (w @ Uf).reshape(len(w), KMAX, nb).astype(np.float64)))
    return fm.Est(point, np.concatenate(draws))


def cindex_by_week(score: np.ndarray, e: np.ndarray, cens: np.ndarray, week: np.ndarray, nb: int) -> float:
    """逐原點週內計算再合併（可比較的配對只在同一原點週內）。只給點估計。"""
    conc = denom = 0.0
    for w in np.unique(week):
        m = week == w
        E, U = cindex_hist(score[m], e[m], cens[m], np.zeros(int(m.sum()), np.int64), 1, nb)
        E, U = E[0].astype(np.float64), U[0].astype(np.float64)
        S = np.flip(np.cumsum(np.flip(U, axis=0), axis=0), axis=0)
        below = np.cumsum(S, axis=-1) - S
        conc += float((E * (below + 0.5 * S)).sum())
        denom += float((E.sum(-1) * S.sum(-1)).sum())
    return conc / denom if denom > 0 else float("nan")


# ---------------------------------------------------------------------------------------------
# 資料與切分
# ---------------------------------------------------------------------------------------------


def load_panel(pdir: Path) -> pd.DataFrame:
    panel = pd.read_parquet(pdir / "panel.parquet")
    if not (panel["cid"].is_monotonic_increasing and (panel.groupby("cid")["week"].diff().dropna() == 1).all()):
        panel = panel.sort_values(["cid", "week"]).reset_index(drop=True)
    return panel


holdout_fingerprint = fp.holdout_fingerprint  # 放在 far_panel，far_models、far_seq 也用
check_holdout = fp.check_holdout


def phase1_holdout(clusters: np.ndarray) -> set[int]:
    """階段 1 的 holdout（種子 42、20% 的群；和 far_models.main 相同的抽法）。"""
    cl = np.unique(clusters)
    rng = np.random.default_rng(fm.SEED)
    out = set(rng.choice(cl, size=int(round(fm.HOLDOUT_FRAC * len(cl))), replace=False).tolist())
    fp.check_holdout("phase1_holdout", out, len(cl))
    return out


def double_holdout(clusters: np.ndarray, seed: int = DH_SEED) -> set[int]:
    """DH：從不在階段 1 holdout 的群中抽 round(0.2 × 全部群數) 個（新種子）。"""
    cl = np.unique(clusters)
    avail = np.array(sorted(set(cl.tolist()) - phase1_holdout(cl)))
    n = int(round(fm.HOLDOUT_FRAC * len(cl)))
    out = set(np.random.default_rng(seed).choice(avail, size=n, replace=False).tolist())
    if seed == DH_SEED:
        fp.check_holdout("dh", out, len(cl))
    return out


class Targets:
    def __init__(self, panel: pd.DataFrame, cfg: fp.Config, last_full: int):
        cid, week, y1 = panel["cid"].to_numpy(), panel["week"].to_numpy().astype(np.int64), panel["y_trade"].to_numpy()
        tg = horizon_targets(cid, week, y1, cfg, last_full)
        self.y = {h: tg[h][0] for h in HORIZONS}
        self.ok = {h: tg[h][1] for h in HORIZONS}
        self.sp = {h: tg[h][2] for h in HORIZONS}
        self.e = next_event_week(cid, y1)
        self.maxk = run_length_same_split(cid, panel["split1"].to_numpy())
        for h in HORIZONS:  # y_h = 1 ⇔ T ≤ h（在窗口完整的列）
            m = self.ok[h]
            if not np.array_equal(self.y[h][m], ((self.e[m] > 0) & (self.e[m] <= h)).astype(np.int8)):
                raise ValueError(f"h={h}：y_h 與下一次交易的週數 T 不一致")


# ---------------------------------------------------------------------------------------------
# 模型儲存與擬合
# ---------------------------------------------------------------------------------------------


class Store:
    """模型輸出。kind = "score"：對齊 score_rows；"eval1"：對齊 eval1（風險模型只對評估期原點列評分）。"""

    def __init__(self, n_rows: int, score_rows: np.ndarray, eval1_rows: np.ndarray):
        self.pos = {"score": np.full(n_rows, -1, np.int64), "eval1": np.full(n_rows, -1, np.int64)}
        self.pos["score"][score_rows] = np.arange(len(score_rows))
        self.pos["eval1"][eval1_rows] = np.arange(len(eval1_rows))
        self.m: dict[str, dict[str, Any]] = {}

    def put(self, name: str, kind: str, h: int, raw: np.ndarray, p: np.ndarray, calibrated: bool) -> None:
        d = self.m.setdefault(name, {"kind": kind, "raw": {}, "p": {}, "calibrated": {}})
        d["raw"][h], d["p"][h], d["calibrated"][h] = np.asarray(raw), np.asarray(p), calibrated

    def has(self, name: str, h: int) -> bool:
        return name in self.m and h in self.m[name]["p"]

    def get(self, name: str, h: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.m[name]
        pos = self.pos[d["kind"]][rows]
        if (pos < 0).any():
            raise ValueError(f"{name}：要取的列沒有被評分")
        return d["raw"][h][pos], d["p"][h][pos]

    def names(self) -> list[str]:
        return list(self.m)


def calibrate(raw_va: np.ndarray, y_va: np.ndarray, raw_all: np.ndarray, enabled: bool) -> np.ndarray:
    return fm.iso_fit(raw_va, y_va).predict(raw_all) if enabled else np.asarray(raw_all, np.float64)


def fit_direct(F: Features, T: Targets, kind: str, h: int, fit_ok: np.ndarray, score_rows: np.ndarray, week: np.ndarray, info: dict[str, Any], name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool]:
    """直接 GBM。回傳 (score_rows 的原始分數、驗證列的原始分數與列號 (va, raw_va)、是否可以校準)。h 的驗證列不存在（h = 26）時，從訓練列最後 13 個原點週切出早停集。"""
    sp = T.sp[h]
    tr = np.flatnonzero((sp == 0) & fit_ok)
    va = np.flatnonzero((sp == 1) & fit_ok)
    can_cal = len(va) > 0
    if not can_cal:
        wk = week[tr]
        carve = wk > wk.max() - CARVE_WEEKS
        tr, va = tr[~carve], tr[carve]
    Xtr, names = F.direct(tr, kind, h)
    Xva, _ = F.direct(va, kind, h)
    t0 = time.time()
    bst, bi = fm.fit_gbm(Xtr, T.y[h][tr], Xva, T.y[h][va], names)
    del Xtr
    raw_va = bst.predict(Xva, num_iteration=bi)
    Xs, _ = F.direct(score_rows, kind, h)
    raw = bst.predict(Xs, num_iteration=bi)
    gain = bst.feature_importance("gain")
    info.setdefault(name, {})[str(h)] = {"rounds": int(bi), "train_rows": int(len(tr)), "val_rows": int(len(va)), "val_is_carved_from_train": not can_cal, "seconds": round(time.time() - t0),
                                         "group_gain_share": group_gain(names, gain),
                                         "gain_share_top": {c: float(v / (gain.sum() or 1)) for c, v in sorted(zip(names, gain), key=lambda kv: -kv[1])[:10]}}
    log(f"  {name} h={h}: {bi} 棵、訓練 {len(tr):,} 列、驗證 {len(va):,} 列、{time.time() - t0:.0f} 秒" + ("（驗證列由訓練列切出，未校準）" if not can_cal else ""))
    return raw, va, raw_va, can_cal


def fit_hazard(F: Features, T: Targets, kind: str, fit_ok: np.ndarray, split1: np.ndarray, eval_rows: np.ndarray, rng_seed: int, info: dict[str, Any], name: str) -> dict[str, Any]:
    """離散時間風險 GBM。訓練 = 非 DH、split1 = 0 的 50 萬原點；驗證 = split1 = 1 的 15 萬原點（早停與校準）。
    回傳 haz_eval（eval_rows 的 (n, 26) 風險，k > maxk 為 NaN）、haz_val（驗證原點）與驗證原點列號。"""
    rng = np.random.default_rng(rng_seed)
    tr_pool = np.flatnonzero((split1 == 0) & fit_ok & (T.maxk > 0))
    va_pool = np.flatnonzero((split1 == 1) & fit_ok & (T.maxk > 0))
    tr_o = np.sort(rng.choice(tr_pool, size=min(HAZ_TRAIN_ORIGINS, len(tr_pool)), replace=False))
    va_o = np.sort(rng.choice(va_pool, size=min(HAZ_VAL_ORIGINS, len(va_pool)), replace=False))
    t0 = time.time()
    r_tr, k_tr, y_tr = expand_hazard(tr_o, T.maxk, T.e)
    r_va, k_va, y_va = expand_hazard(va_o, T.maxk, T.e)
    Xtr, names = F.hazard(r_tr, k_tr, kind)
    Xva, _ = F.hazard(r_va, k_va, kind)
    log(f"  {name}: 訓練 {len(tr_o):,} 原點 → {len(y_tr):,} 列、驗證 {len(va_o):,} → {len(y_va):,} 列（{time.time() - t0:.0f} 秒）")
    bst, bi = fm.fit_gbm(Xtr, y_tr, Xva, y_va, names)
    del Xtr, Xva
    gain = bst.feature_importance("gain")
    info.setdefault(name, {})["hazard"] = {"rounds": int(bi), "train_origins": int(len(tr_o)), "train_person_period_rows": int(len(y_tr)), "val_origins": int(len(va_o)),
                                           "val_person_period_rows": int(len(y_va)), "train_event_rate": float(y_tr.mean()), "seconds": round(time.time() - t0),
                                           "group_gain_share": group_gain(names, gain), "gain_share_top": {c: float(v / (gain.sum() or 1)) for c, v in sorted(zip(names, gain), key=lambda kv: -kv[1])[:10]}}
    log(f"  {name}: {bi} 棵、{time.time() - t0:.0f} 秒")

    def score(origins: np.ndarray) -> np.ndarray:
        haz = np.full((len(origins), KMAX), np.nan, np.float32)
        step = 100_000
        for a in range(0, len(origins), step):
            o = origins[a:a + step]
            cap = np.minimum(T.maxk[o].astype(np.int64), KMAX)
            rep = np.repeat(np.arange(len(o)), cap)
            k = (np.arange(int(cap.sum())) - np.repeat(np.cumsum(cap) - cap, cap) + 1).astype(np.float32)
            X, _ = F.hazard(o[rep], k, kind)
            haz[a + rep, k.astype(np.int64) - 1] = bst.predict(X, num_iteration=bi)
        return haz

    return {"haz_eval": score(eval_rows), "haz_val": score(va_o), "val_origins": va_o}


# ---------------------------------------------------------------------------------------------
# 評估
# ---------------------------------------------------------------------------------------------


def logloss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


PAIRS = [("G_own", "G_own_cal"), ("G_own_cal", "D_beh"), ("G_own_cal", "H_beh"), ("G_own_cal", "D_rhy"), ("G_own_cal", "H_rhy"), ("G_m4_cal", "D_beh"),
         ("D_beh", "D_cust"), ("D_cust", "D_rhy"), ("D_beh", "D_rhy"), ("H_beh", "H_rhy"), ("D_beh", "H_beh"), ("D_rhy", "H_rhy"),
         ("D_beh", "GRU"), ("G_own_cal", "GRU")]


def eval_flow(label: str, flow_mask: np.ndarray, ctx: dict[str, Any], reps: int, c_reps: int) -> dict[str, Any]:
    T, M, cluster, week, eval_split = ctx["T"], ctx["M"], ctx["cluster"], ctx["week"], ctx["eval_split"]
    out: dict[str, Any] = {"per_horizon": {}}
    for h in HORIZONS:
        te = np.flatnonzero((T.sp[h] == eval_split) & flow_mask)
        if len(te) == 0:
            continue
        if eval_split == 1 and h == 26:
            continue
        boot = fm.Boot(cluster[te], reps)
        y = T.y[h][te]
        mets = {}
        for nm in M.names():
            if M.has(nm, h):
                raw, p = M.get(nm, h, te)
                mets[nm] = fm.binary_metrics(boot, y, p, raw)
        ent: dict[str, Any] = {"rows": int(len(te)), "clusters": boot.K, "origin_weeks": int(np.unique(week[te]).size), "positive_rate": float(y.mean()),
                               "calibrated": {nm: bool(M.m[nm]["calibrated"][h]) for nm in mets},
                               "models": {nm: fm.summarize(m) for nm, m in mets.items()}}
        ent["comparisons"] = {f"{a}__{b}": fm.compare(mets[a], mets[b]) for a, b in PAIRS if a in mets and b in mets}
        out["per_horizon"][str(h)] = ent
        log(f"  [{label}] h={h}: {len(te):,} 列、{boot.K:,} 群")
    # ---- COMMON：窗口完整到 26 週的測試原點 ----
    co = np.flatnonzero((T.sp[26] == eval_split) & flow_mask)
    if len(co):
        out["common"] = common_report(co, ctx, reps, c_reps)
    # ---- 誰得益 ----
    out["who_gains"] = who_gains(flow_mask, ctx, reps)
    return out


def common_report(co: np.ndarray, ctx: dict[str, Any], reps: int, c_reps: int) -> dict[str, Any]:
    T, M, cluster, week = ctx["T"], ctx["M"], ctx["cluster"], ctx["week"]
    boot = fm.Boot(cluster[co], reps)
    names = [nm for nm in ("G_own", "G_own_cal", "G_m4_cal", "D_beh", "D_rhy", "H_beh", "H_rhy", "GRU") if all(M.has(nm, h) for h in HORIZONS)]
    Y = np.stack([T.y[h][co] for h in HORIZONS], axis=1).astype(np.float64)
    P = {nm: np.stack([M.get(nm, h, co)[1] for h in HORIZONS], axis=1).astype(np.float64) for nm in names}
    w = np.array([IBS_W[h] for h in HORIZONS]) / sum(IBS_W.values())
    out: dict[str, Any] = {"rows": int(len(co)), "clusters": boot.K, "origin_weeks": int(np.unique(week[co]).size)}
    ibs = {nm: boot.mean((((P[nm] - Y) ** 2) * w).sum(1)) for nm in names}
    out["ibs"] = {nm: e.to_dict() for nm, e in ibs.items()}
    out["ibs_comparisons"] = {f"{a}__{b}": (ibs[a] - ibs[b]).to_dict() for a, b in PAIRS if a in ibs and b in ibs}
    # 單調性（最終報告的機率）
    mono = {}
    for nm in names:
        p = P[nm]
        d = p[:, :-1] - p[:, 1:]
        viol = d > 1e-12
        fixed = np.maximum.accumulate(p, axis=1)
        mono[nm] = {"violation_rate_any": float(viol.any(1).mean()), "violation_rate_by_adjacent_pair": [float(x) for x in viol.mean(0)],
                    "mean_gap_given_violation": float(d[viol].mean()) if viol.any() else 0.0,
                    "mean_logloss_over_horizons": float(np.mean([logloss_rows(Y[:, i], p[:, i]).mean() for i in range(len(HORIZONS))])),
                    "mean_logloss_over_horizons_cummax_fixed": float(np.mean([logloss_rows(Y[:, i], fixed[:, i]).mean() for i in range(len(HORIZONS))]))}
    out["monotonicity"] = mono
    # C 指數：風險分數 = 各模型的 P(26 週內有交易)；COMMON 列沒有刪失（全部觀察滿 26 週）
    e = T.e[co].astype(np.int64)
    cens = np.full(len(co), KMAX, np.int64)
    ci = {nm: cindex_with_ci(P[nm][:, -1], e, cens, boot, CINDEX_BINS, c_reps) for nm in names}
    out["cindex"] = {nm: {**c.to_dict(), "by_origin_week_point": cindex_by_week(P[nm][:, -1], e, cens, week[co], CINDEX_BINS)} for nm, c in ci.items()}
    out["cindex_comparisons"] = {f"{a}__{b}": (ci[b] - ci[a]).to_dict() for a, b in PAIRS if a in ci and b in ci}
    out["cindex_note"] = f"風險分數 = P(26 週內有交易)；合併全部原點週；bootstrap {c_reps} 次；{CINDEX_BINS} 個分位箱；差值 = 較複雜 − 較簡單（正值 = 較複雜較好）"
    # T 的分布：風險模型與幾何基準的 pmf
    obs_bin = np.where(e > 0, e - 1, KMAX)
    pmfs: dict[str, np.ndarray] = {}
    for nm in ("H_beh", "H_rhy"):
        if nm in M.m:
            pmfs[nm] = pmf_from_hazard(M.m[nm]["raw"]["_haz"][M.pos["eval1"][co]].astype(np.float64))
    own_raw = M.get("G_own", 1, co)[0]
    pmfs["G_own"] = pmf_from_hazard(np.repeat(own_raw[:, None], KMAX, 1))
    m4_raw = M.get("D_beh", 1, co)[0]
    pmfs["G_m4"] = pmf_from_hazard(np.repeat(m4_raw[:, None], KMAX, 1))
    ls = {nm: boot.mean(-np.log(np.clip(pm[np.arange(len(co)), obs_bin], 1e-12, 1.0))) for nm, pm in pmfs.items()}
    out["time_to_next_trade"] = {"observed_pmf": [float((obs_bin == k).mean()) for k in range(KMAX + 1)], "note": "第 1 到 26 週與「> 26 週」；風險模型與幾何基準都用原始（未校準）機率",
                                 "mean_pred_pmf": {nm: [float(x) for x in pm.mean(0)] for nm, pm in pmfs.items()}, "log_score": {nm: e_.to_dict() for nm, e_ in ls.items()},
                                 "log_score_comparisons": {f"{a}__{b}": (ls[a] - ls[b]).to_dict() for a, b in (("G_own", "H_beh"), ("G_m4", "H_beh"), ("H_beh", "H_rhy"), ("G_own", "G_m4")) if a in ls and b in ls}}
    return out


def who_gains(flow_mask: np.ndarray, ctx: dict[str, Any], reps: int) -> dict[str, Any]:
    """h = 1、13：D_rhy 對 D_beh 的 log loss 差，依 gap_cv 的規律／突發／短歷史分組（切點 = 訓練列 gap_cv 的三分位）。"""
    T, M, cluster, rhy = ctx["T"], ctx["M"], ctx["cluster"], ctx["rhy"]
    out: dict[str, Any] = {"cutoffs_gap_cv_terciles": ctx["cv_cuts"]}
    lo, hi = ctx["cv_cuts"]
    if lo is None:
        return out
    for h in (1, 13):
        te = np.flatnonzero((T.sp[h] == ctx["eval_split"]) & flow_mask)
        if len(te) == 0 or not (M.has("D_beh", h) and M.has("D_rhy", h)):
            continue
        boot = fm.Boot(cluster[te], reps)
        y = T.y[h][te]
        d = logloss_rows(y, M.get("D_beh", h, te)[1]) - logloss_rows(y, M.get("D_rhy", h, te)[1])
        gn, cv = rhy["gap_n"].to_numpy()[te], rhy["gap_cv"].to_numpy()[te]
        groups = {"regular": (gn >= 5) & (cv <= lo), "bursty": (gn >= 5) & (cv >= hi), "short_history": gn < 5}
        res = {}
        for g, m in groups.items():
            if m.sum() == 0:
                continue
            res[g] = {"rows": int(m.sum()), "share": float(m.mean()), "positive_rate": float(y[m].mean()), "logloss_beh": float(logloss_rows(y, M.get("D_beh", h, te)[1])[m].mean()),
                      "logloss_gain_rhy_vs_beh": boot.ratio(boot.sums(d * m), boot.sums(m.astype(float))).to_dict()}
        out[str(h)] = res
    return out


def recal_section(ctx: dict[str, Any], model: str, h: int, reps: int) -> dict[str, Any]:
    """C：靜態 vs 四種滾動重校，在評估期的全部列上各算一次；回傳 flows 各自的指標。"""
    T, M, week, cluster, fit_ok, eval_split = ctx["T"], ctx["M"], ctx["week"], ctx["cluster"], ctx["fit_ok"], ctx["eval_split"]
    srows = ctx["score_rows"]
    pos = M.pos["score"]
    raw_s, p_s = M.m[model]["raw"][h], M.m[model]["p"][h]
    y_s = T.y[h][srows].astype(np.float64)
    wk_s = week[srows]
    usable = fit_ok[srows] & T.ok[h][srows]
    ev_rows = np.flatnonzero((T.sp[h] == eval_split))
    ev_pos = pos[ev_rows]
    methods = {"static": p_s[ev_pos].astype(np.float64)}
    for meth, win in (("R-int8", 8), ("R-int13", 13), ("R-iso8", 8), ("R-iso13", 13)):
        t0 = time.time()
        methods[meth] = rolling_recal(wk_s, y_s, p_s, raw_s, usable, ev_pos, h, win, "int" if meth.startswith("R-int") else "iso")
        log(f"  重校 {model} h={h} {meth}（{time.time() - t0:.0f} 秒）")
    out: dict[str, Any] = {"model": model, "h": h}
    for flow, fm_ in (("main", ~ctx["is_dh"]), ("dh", ctx["is_dh"])):
        sel = fm_[ev_rows]
        if not sel.any():
            continue
        rows = ev_rows[sel]
        y = T.y[h][rows]
        boot = fm.Boot(cluster[rows], reps)
        mets = {nm: fm.binary_metrics(boot, y, p[sel]) for nm, p in methods.items()}
        ent: dict[str, Any] = {"rows": int(len(rows)), "models": {nm: fm.summarize(m) for nm, m in mets.items()}, "fixed_bins": {}, "bins_in_0.8_1.25": {}}
        ent["logloss_gain_static_minus_method"] = {nm: (mets["static"]["logloss"] - mets[nm]["logloss"]).to_dict() for nm in methods if nm != "static"}
        ent["ece_gain_static_minus_method"] = {nm: (mets["static"]["ece"] - mets[nm]["ece"]).to_dict() for nm in methods if nm != "static"}
        for nm, p in methods.items():
            rel = fixed_bin_ratios(methods["static"][sel], y.astype(np.float64), p[sel])
            ent["fixed_bins"][nm] = rel
            ent["bins_in_0.8_1.25"][nm] = {"in_range": bins_in_range(rel), "bins": len(rel)}
        month = pd.Series(ctx["week_end"][rows].astype("datetime64[M]").astype(str))
        df = pd.DataFrame({"month": month.to_numpy(), "obs": y, **{nm: p[sel] for nm, p in methods.items()}}).groupby("month").mean()
        ent["monthly_mean"] = {m: {k: float(v) for k, v in r.items()} for m, r in df.iterrows()}
        out[flow] = ent
    return out


# ---------------------------------------------------------------------------------------------
# 成功標準（自動判定，寫在 JSON，文件再逐項解讀）
# ---------------------------------------------------------------------------------------------


def judge(flow: dict[str, Any], recal: dict[str, Any] | None, label: str) -> dict[str, Any]:
    ph = flow.get("per_horizon", {})

    def gain(h: int, pair: str) -> dict[str, float] | None:
        c = ph.get(str(h), {}).get("comparisons", {}).get(pair)
        return c["logloss_gain"] if c else None

    def lb_pos(g):
        return bool(g and g["lo"] > 0)

    res: dict[str, Any] = {}
    for sid, h in (("S13", 1), ("S14", 13)):
        g = gain(h, "D_beh__D_rhy")
        res[sid] = {"gain": g, "ci_excludes_zero": lb_pos(g), "practical_ge_0.0005": bool(g and g["value"] >= 0.0005)}
    for sid, fam in (("S15a", "D_beh"), ("S15b", "H_beh")):
        per = {str(h): gain(h, f"G_own_cal__{fam}") for h in HORIZONS}
        res[sid] = {"per_horizon": per, "holds_all_horizons": all(lb_pos(v) for v in per.values())}
    for h in (13, 26):
        g = gain(h, "D_beh__GRU")
        if g:
            res.setdefault("S16", {})[str(h)] = {"gain": g, "ci_excludes_zero": lb_pos(g)}
    if recal:
        r = recal.get("rec_D_beh_h1", {}).get(label) or {}
        if r:
            lg = r["logloss_gain_static_minus_method"]["R-iso13"]
            res["S17"] = {"bins_in_range": r["bins_in_0.8_1.25"]["R-iso13"], "static_bins_in_range": r["bins_in_0.8_1.25"]["static"], "logloss_gain_static_minus_R-iso13": lg,
                          "noninferior_lower_ge_-0.0005": bool(lg["lo"] >= -0.0005), "bins_ge_7": bool(r["bins_in_0.8_1.25"]["R-iso13"]["in_range"] >= 7)}
    return res


# ---------------------------------------------------------------------------------------------
# GRU 多時間尺度頭（探索；需要 torch）
# ---------------------------------------------------------------------------------------------


def run_gru(panel: pd.DataFrame, T: Targets, fit_ok: np.ndarray, score_rows: np.ndarray, M: Store, eval_split: int, device_arg: str, quick: bool, info: dict[str, Any]) -> None:
    """階段 2 的因果 GRU（h = 64、1 層、種子 42，不重新調參），輸出頭換成 5 個時間尺度。早停 = h ∈ {1, 2, 4, 13} 的驗證 log loss 平均；h ≤ 13 等滲校準、h = 26 原始。"""
    import copy

    import torch
    import torch.nn.functional as Fn
    from torch import nn

    import far_seq as fs

    device = fs.pick_device(device_arg)
    log(f"GRU 裝置：{device}")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    split1 = panel["split1"].to_numpy()
    tr1 = np.flatnonzero((split1 == 0) & fit_ok)
    prep = fm.Prep(fm.BEH).fit(panel[fm.BEH].to_numpy(np.float32)[tr1])
    X = fs.build_inputs(panel, prep)
    inv, r0, _ = fs.customer_index(panel["cid"].to_numpy())
    n = len(panel)
    Yh = np.stack([T.y[h] for h in HORIZONS], axis=1).astype(np.float32)
    trm = np.stack([(T.sp[h] == 0) & fit_ok for h in HORIZONS], axis=1)  # 各 h 的訓練列（h = 26 的窗口較短，所以訓練列較少）
    vam = np.stack([(T.sp[h] == 1) & fit_ok for h in HORIZONS], axis=1)  # h = 26 沒有驗證列
    Xt = torch.as_tensor(X, device=device)
    Yt = torch.as_tensor(Yh, device=device)
    TRt = torch.as_tensor(trm.astype(np.float32), device=device)
    VAt = torch.as_tensor(vam.astype(np.float32), device=device)
    ar = torch.arange(fs.WINDOW, device=device)

    class Net(nn.Module):
        def __init__(self, n_in, hidden=64):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(fs.DROPOUT))
            self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
            self.mid = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
            self.head = nn.Linear(hidden, len(HORIZONS))

        def forward(self, x):
            h, _ = self.gru(self.inp(x))
            return self.head(self.mid(h))

    def batch(s, e, ss):
        st, en, sst = (torch.as_tensor(a, device=device) for a in (s, e, ss))
        idx = st[:, None] + ar[None, :]
        valid = idx <= en[:, None]
        return torch.where(valid, idx, en[:, None]), valid & (idx >= sst[:, None])

    def span_blocks(mask: np.ndarray, rng: np.random.Generator | None = None):
        m = np.zeros(n, bool)
        m[mask] = True
        _, lo, hi, fl = fs.spans_for(inv, r0, m, contiguous=False)
        return fs.make_blocks(lo, hi, fl, rng.integers(1, fs.STRIDE + 1, size=len(lo)) if rng is not None else None)

    rng = np.random.default_rng(SEED)
    any_tr = trm[:, 0]  # split_h = 0 蘊含 split_1 = 0，所以 h = 1 的訓練列是聯集
    va_blocks = span_blocks(vam[:, 0])
    model = Net(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=fs.LR, weight_decay=fs.WEIGHT_DECAY)
    best, best_state, bad, lr = np.inf, None, 0, fs.LR
    max_ep = 3 if quick else fs.MAX_EPOCHS
    t0 = time.time()

    def val_loss() -> float:
        model.eval()
        s, e, ss = va_blocks
        tot, cnt = torch.zeros(4, device=device), torch.zeros(4, device=device)
        with torch.no_grad():
            for i in range(0, len(s), 512):
                idc, sc = batch(s[i:i + 512], e[i:i + 512], ss[i:i + 512])
                lg = model(Xt[idc])[..., :4]
                m = sc[..., None].float() * VAt[idc][..., :4]
                tot += (Fn.binary_cross_entropy_with_logits(lg, Yt[idc][..., :4], reduction="none") * m).sum((0, 1))
                cnt += m.sum((0, 1))
        return float((tot / cnt.clamp(min=1)).mean())

    for ep in range(max_ep):
        model.train()
        s, e, ss = span_blocks(any_tr, rng)
        perm = rng.permutation(len(s))
        for i in range(0, len(perm), fs.BATCH):
            b = perm[i:i + fs.BATCH]
            idc, sc = batch(s[b], e[b], ss[b])
            m = sc[..., None].float() * TRt[idc]
            l = Fn.binary_cross_entropy_with_logits(model(Xt[idc]), Yt[idc], reduction="none")
            loss = ((l * m).sum((0, 1)) / m.sum((0, 1)).clamp(min=1)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), fs.CLIP)
            opt.step()
        vl = val_loss()
        log(f"  GRU ep{ep:02d} val {vl:.5f} lr {lr:.1e}")
        if vl < best - 1e-7:
            best, bad, best_state = vl, 0, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            lr *= 0.5
            for g in opt.param_groups:
                g["lr"] = lr
            if bad >= fs.PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    m_sc = np.zeros(n, bool)
    m_sc[score_rows] = True
    _, lo, hi, fl = fs.spans_for(inv, r0, m_sc, contiguous=False)
    s, e, ss = fs.make_blocks(lo, hi, fl)
    probs = np.full((n, len(HORIZONS)), np.nan, np.float32)
    with torch.no_grad():
        for i in range(0, len(s), 512):
            idc, sc = batch(s[i:i + 512], e[i:i + 512], ss[i:i + 512])
            rows = idc[sc].cpu().numpy()
            probs[rows] = torch.sigmoid(model(Xt[idc]))[sc].cpu().numpy()
    for j, h in enumerate(HORIZONS):
        va = np.flatnonzero((T.sp[h] == 1) & fit_ok)
        raw = probs[score_rows, j].astype(np.float64)
        can = len(va) > 0
        p = calibrate(probs[va, j].astype(np.float64), T.y[h][va], raw, can)
        M.put("GRU", "score", h, raw, p, can)
    info["GRU"] = {"hidden": 64, "layers": 1, "epochs_run": ep + 1, "best_val_logloss_mean_h1_2_4_13": best, "seconds": round(time.time() - t0), "device": str(device)}
    if device.type == "cuda":
        info["GRU"]["gpu_memory"] = fs.mem_stats(device)
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 3：多時間尺度、節奏特徵、隨時間重校（docs/far-trans-horizon.md）")
    ap.add_argument("--quick", action="store_true", help="10%% 面板；評估期改成驗證期（不計算測試期指標），結果放在面板資料夾")
    ap.add_argument("--parts", default="direct,hazard,recal", help="direct、hazard、recal、gru（gru 需要 torch，另用 --with torch 執行）")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--c-reps", type=int, default=None)
    ap.add_argument("--panel-dir", default=None)
    ap.add_argument("--raw-dir", default=str(fp.RAW_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--figure", action="store_true", help="只畫圖（讀 docs/experiments/far_horizon.json）")
    ap.add_argument("--confirm-final", action="store_true", help="確認要評估 2022 測試期（非 --quick、非 --figure 時需要）")
    args = ap.parse_args()
    if not args.figure and not args.quick:
        fm.require_confirm_final(ap, args.confirm_final, "far_horizon.py（非 --quick）")
    if args.figure:
        return make_figure(Path(args.out) if args.out else OUT_JSON)
    cfg = fp.Config()
    pdir = Path(args.panel_dir) if args.panel_dir else fp.OUT_DIR / ("quick" if args.quick else "")
    reps = args.reps or (200 if args.quick else 2000)
    c_reps = args.c_reps or (50 if args.quick else 200)
    out_path = Path(args.out) if args.out else (pdir / "far_horizon_quick.json" if args.quick else OUT_JSON)
    parts = set(args.parts.split(","))
    eval_split = 1 if args.quick else 2
    t_start = time.time()
    panel = load_panel(pdir)
    last_full = int(panel["week"].max()) + 1
    n = len(panel)
    log(f"面板 {n:,} 列、{panel['cid'].nunique():,} 位客戶、群 {panel['cluster'].nunique():,}；reps={reps}；評估期 = {'驗證（--quick，不算測試期）' if args.quick else '測試'}")
    tab = calendar_table(last_full + 60, cfg.start)
    rhy = ensure_rhythm(pdir, panel, Path(args.raw_dir), cfg, last_full, tab)
    cluster = panel["cluster"].to_numpy()
    week = panel["week"].to_numpy().astype(np.int64)
    split1 = panel["split1"].to_numpy()
    dh = double_holdout(cluster)
    is_dh = np.isin(cluster, np.fromiter(dh, np.int64))
    fit_ok = ~is_dh
    T = Targets(panel, cfg, last_full)
    F = Features(panel, rhy, tab)
    log(f"DH：{len(dh):,} 個群（{int(is_dh.sum()):,} 列）；擬合群 {panel.loc[fit_ok, 'cluster'].nunique():,}")
    counts = {str(h): {fp.SPLIT_NAMES[s]: int((T.sp[h][fit_ok] == s).sum()) for s in (0, 1, 2, -1)} for h in HORIZONS}
    # 評估期的原點週：用於決定要對哪些列評分（重校需要往回 h + W 週）
    ev_weeks = week[split1 == eval_split]
    wmin = int(ev_weeks.min()) - 13 - 13 - 2
    score_rows = np.flatnonzero(week >= wmin)
    eval1_rows = np.flatnonzero(split1 == eval_split)
    M = Store(n, score_rows, eval1_rows)
    info: dict[str, Any] = {}
    results: dict[str, Any] = {"config": {"quick": args.quick, "eval_split": "validation (smoke only)" if args.quick else "test", "bootstrap_reps": reps, "c_index_reps": c_reps, "horizons": list(HORIZONS),
                                          "dh_seed": DH_SEED, "dh_clusters": len(dh), "dh_rows": int(is_dh.sum()), "fit_clusters": int(panel.loc[fit_ok, "cluster"].nunique()),
                                          "gbm_params": {k: v for k, v in fm.GBM_PARAMS.items() if k not in ("num_threads", "verbose")}, "rhythm_features": RHY_COLS, "calendar_features": CAL_COLS,
                                          "hazard_train_origins": HAZ_TRAIN_ORIGINS, "hazard_val_origins": HAZ_VAL_ORIGINS, "rows_by_horizon_split_fit_clusters": counts}}
    if args.quick:
        assert not (np.isin(np.flatnonzero(split1 == 2), eval1_rows)).any()

    # ---- 基準：自己的歷史率（Beta，a 在非 DH 的驗證列、h = 1 上選）----
    y1 = T.y[1]
    tr1 = np.flatnonzero((T.sp[1] == 0) & fit_ok)
    va1 = np.flatnonzero((T.sp[1] == 1) & fit_ok)
    p0 = float(y1[tr1].mean())
    k_, n_ = panel["own_k"].to_numpy(), panel["own_n"].to_numpy()
    a_beta, _ = fm.pick_beta(y1[va1], k_[va1], n_[va1], p0)
    p_own = (k_[score_rows] + a_beta * p0) / (n_[score_rows] + a_beta)
    results["config"]["beta_strength"] = a_beta
    for h in HORIZONS:
        va = np.flatnonzero((T.sp[h] == 1) & fit_ok)
        can = len(va) > 0
        g_raw = geometric(p_own, h)
        va_pos = M.pos["score"][va] if can else va
        M.put("G_own", "score", h, g_raw, g_raw, False)
        M.put("G_own_cal", "score", h, g_raw, calibrate(g_raw[va_pos] if can else None, T.y[h][va] if can else None, g_raw, can), can)

    # ---- 直接 GBM ----
    if "direct" in parts or "recal" in parts:
        log("直接 GBM")
        for name, kind, hs in (("D_beh", "beh", HORIZONS), ("D_rhy", "rhy", HORIZONS), ("D_cust", "cust", (1, 13))):
            for h in hs:
                raw, va, raw_va, can = fit_direct(F, T, kind, h, fit_ok, score_rows, week, info, name)
                M.put(name, "score", h, raw, calibrate(raw_va, T.y[h][va], raw, can), can)
        for h in HORIZONS:  # G_m4_cal：D_beh 的 h = 1 原始週機率 → 幾何 → 每個 h 各自重校
            raw1 = M.m["D_beh"]["raw"][1]
            g = geometric(raw1, h)
            va = np.flatnonzero((T.sp[h] == 1) & fit_ok)
            can = len(va) > 0
            M.put("G_m4_cal", "score", h, g, calibrate(g[M.pos["score"][va]] if can else None, T.y[h][va] if can else None, g, can), can)
        write(out_path, {**results, "gbm": info})

    # ---- 離散時間風險 ----
    if "hazard" in parts:
        log("離散時間風險 GBM")
        for name, kind in (("H_beh", "beh"), ("H_rhy", "rhy")):
            r = fit_hazard(F, T, kind, fit_ok, split1, eval1_rows, SEED, info, name)
            va_o = r["val_origins"]
            haz_e, haz_v = r["haz_eval"], r["haz_val"]
            for h in HORIZONS:
                ok_v = T.maxk[va_o] >= h
                f_va = cumulative_from_hazard(haz_v[ok_v], h)
                y_va = T.y[h][va_o][ok_v]
                can = bool(ok_v.any())
                f_e = np.full(len(eval1_rows), np.nan)
                ok_e = T.maxk[eval1_rows] >= h
                f_e[ok_e] = cumulative_from_hazard(haz_e[ok_e], h)
                p_e = np.full(len(eval1_rows), np.nan)
                p_e[ok_e] = calibrate(f_va, y_va, f_e[ok_e], can)
                M.put(name, "eval1", h, f_e, p_e, can)
            M.m[name]["raw"]["_haz"] = haz_e
        write(out_path, {**results, "gbm": info})

    # ---- GRU（探索）----
    if "gru" in parts:
        try:
            run_gru(panel, T, fit_ok, score_rows, M, eval_split, args.device, args.quick, info)
        except Exception as ex:  # GRU 是探索；失敗不應該丟掉前面花了很久的 GBM 結果
            log(f"GRU 失敗：{type(ex).__name__}: {ex}")
            info["GRU_error"] = f"{type(ex).__name__}: {ex}"
            M.m.pop("GRU", None)

    # ---- 評估 ----
    tr_cv = np.flatnonzero((split1 == 0) & fit_ok & (rhy["gap_n"].to_numpy() >= 5))
    cvs = rhy["gap_cv"].to_numpy()[tr_cv]
    cv_cuts = [float(np.nanquantile(cvs, 1 / 3)), float(np.nanquantile(cvs, 2 / 3))] if len(cvs) else [None, None]
    ctx = {"T": T, "M": M, "cluster": cluster, "week": week, "eval_split": eval_split, "rhy": rhy, "cv_cuts": cv_cuts, "score_rows": score_rows, "fit_ok": fit_ok, "is_dh": is_dh,
           "week_end": panel["week_end"].to_numpy() if "week_end" in panel else (cfg.start + pd.to_timedelta(week * 7 + 6, unit="D")).to_numpy()}
    results["gbm"] = info
    if M.names() and any(nm.startswith(("D_", "H_", "GRU")) for nm in M.names()):
        for label, fmask in (("main", ~is_dh), ("dh", is_dh)):
            log(f"評估：{label}")
            results[f"flow_{label}"] = eval_flow(label, fmask, ctx, reps, c_reps)
            write(out_path, results)
    if "recal" in parts:
        log("隨時間重校")
        rec: dict[str, Any] = {}
        for model, h in (("D_beh", 1), ("D_rhy", 1), ("D_beh", 13), ("D_rhy", 13)):
            if M.has(model, h):
                rec[f"rec_{model}_h{h}"] = recal_section(ctx, model, h, reps)
        results["recalibration"] = rec
        write(out_path, results)
    results["criteria_auto"] = {}
    for label in ("main", "dh"):
        fl = results.get(f"flow_{label}")
        if fl:
            results["criteria_auto"][label] = judge(fl, results.get("recalibration"), label)
    results["config"]["runtime_seconds"] = round(time.time() - t_start)
    write(out_path, results)
    log(f"完成：{out_path}（{time.time() - t_start:.0f} 秒）")
    return 0


def write(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fm.rj(results), ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# 圖
# ---------------------------------------------------------------------------------------------


def make_figure(json_path: Path) -> int:
    """一張 SVG（三個小圖）+ data.json：（a）各時間尺度相對 G_own_cal 的 log loss 改善；（b）靜態 vs 滾動重校的固定箱「實際 ÷ 預測」；（c）逐月平均預測 vs 實際。
    只讀彙總結果（docs/experiments/far_horizon.json），不含客戶 ID。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    res = json.loads(json_path.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"svg.fonttype": "none", "axes.unicode_minus": False,
                         "font.family": [f for f in ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC"] if f in have] + ["sans-serif"]})
    ink, mute, grid = "#0b0b0b", "#52514e", "#e3e2de"
    blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    data: dict[str, Any] = {"source": str(json_path.name), "panels": {}}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor="#fcfcfb")
    for ax in axes:
        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="y", color=grid, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(mute)
        ax.tick_params(colors=mute, labelsize=9)
    # (a)
    ax = axes[0]
    hs = [str(h) for h in HORIZONS]
    series = (("D_beh", "直接 GBM（行為）", blue, "-", "o"), ("D_rhy", "直接 GBM（+ 節奏、日曆）", orange, "-", "o"),
              ("H_beh", "風險模型（行為）", blue, "--", "s"), ("H_rhy", "風險模型（+ 節奏、日曆）", orange, "--", "s"))
    pa: dict[str, Any] = {}
    for flow, alpha in (("flow_main", 1.0), ("flow_dh", 0.0)):
        ph = res.get(flow, {}).get("per_horizon", {})
        for key, label, col, ls, mk in series:
            pts = []
            for h in hs:
                c = ph.get(h, {}).get("comparisons", {}).get(f"G_own_cal__{key}")
                if c:
                    pts.append((int(h), c["logloss_gain"]["value"], c["logloss_gain"]["lo"], c["logloss_gain"]["hi"]))
            pa.setdefault(flow, {})[key] = pts
            if flow == "flow_main" and pts:
                x = np.array([p[0] for p in pts], float) * (1.0 + 0.0)
                off = {"D_beh": -0.12, "D_rhy": -0.04, "H_beh": 0.04, "H_rhy": 0.12}[key]
                xs = np.arange(len(pts)) + off
                ax.errorbar(xs, [p[1] for p in pts], yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], color=col, ls=ls, marker=mk, ms=5, lw=1.6, capsize=2, label=label)
    ax.set_xticks(range(len(hs)), [f"{h} 週" for h in hs])
    ax.axhline(0, color=mute, lw=0.8)
    ax.set_title("（a）相對「自己的歷史率（幾何、重校）」的 log loss 改善\n（主要測試，95% 區間；h = 26 未校準）", fontsize=10, color=ink, loc="left")
    ax.set_ylabel("log loss 差（越大越好）", color=mute, fontsize=9, labelpad=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    data["panels"]["a_logloss_gain_vs_G_own_cal"] = pa
    # (b)
    ax = axes[1]
    rec = res.get("recalibration", {}).get("rec_D_beh_h1", {}).get("main")
    pb: dict[str, Any] = {}
    if rec:
        for nm, col, label in (("static", mute, "靜態（驗證期等滲）"), ("R-int13", aqua, "滾動截距 13 週"), ("R-iso13", orange, "滾動等滲 13 週（主要）")):
            rel = rec["fixed_bins"][nm]
            r = [b["ratio"] for b in rel]
            pb[nm] = r
            ax.plot(range(1, len(r) + 1), r, color=col, marker="o", ms=5, lw=1.6, label=label)
        ax.axhspan(0.8, 1.25, color=blue, alpha=0.08, lw=0)
        ax.axhline(1.0, color=mute, lw=0.8)
        ax.set_yscale("log")
        ax.set_yticks([0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.0], ["0.4", "0.6", "0.8", "1.0", "1.25", "1.6", "2.0"])
        ax.set_xlabel("靜態模型預測的十分位箱（低 → 高）", color=mute, fontsize=9)
        ax.set_ylabel("實際 ÷ 預測（h = 1，主要測試）", color=mute, fontsize=9, labelpad=10)
        ax.legend(fontsize=8, frameon=False, loc="best")
    ax.set_title("（b）可靠度：固定箱的 實際 ÷ 預測\n（淡藍帶 = 0.8 到 1.25）", fontsize=10, color=ink, loc="left")
    data["panels"]["b_fixed_bin_ratio_D_beh_h1_main"] = pb
    # (c)
    ax = axes[2]
    pc: dict[str, Any] = {}
    if rec:
        mm = rec["monthly_mean"]
        months = sorted(mm)
        for nm, col, label, ls in (("obs", ink, "實際", "-"), ("static", mute, "靜態", "-"), ("R-iso13", orange, "滾動等滲 13 週", "--")):
            v = [mm[m][nm] * 100 for m in months]
            pc[nm] = v
            ax.plot(range(len(months)), v, color=col, lw=1.8 if nm == "obs" else 1.5, ls=ls, marker="o", ms=4, label=label)
        pc["months"] = months
        ax.set_xticks(range(len(months)), [m[5:] for m in months], fontsize=8)
        ax.set_xlabel("月份", color=mute, fontsize=9)
        ax.set_ylabel("下週有交易的平均機率（%）", color=mute, fontsize=9, labelpad=10)
        ax.legend(fontsize=8, frameon=False, loc="best")
    ax.set_title("（c）逐月平均：實際 vs 預測（h = 1，主要測試）", fontsize=10, color=ink, loc="left")
    data["panels"]["c_monthly_mean_pct"] = pc
    fig.tight_layout()
    fig.savefig(FIG_DIR / "horizon.svg", format="svg")
    (FIG_DIR / "data.json").write_text(json.dumps(fm.rj(data), ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"圖：{FIG_DIR / 'horizon.svg'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
