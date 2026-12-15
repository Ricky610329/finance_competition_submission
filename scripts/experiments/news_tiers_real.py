"""市場消息後的行為分級：步驟 0，真實客戶的目標分布（事先登錄）。規則全文：docs/news-tiers.md（第 2 到 6 節）。

用希臘銀行 FAR-Trans 的真實客戶，算「週 t 的市場漲跌（5 級）→ 週 t+1 的行為（5 級：大幅減碼到大幅加碼）」的分布，
依銀行風險等級 × 帳面賺賠分格。只用 CPU，不呼叫 LLM，0 美元。輸出只有彙總，沒有客戶 ID。

硬性範圍：
- 交易由 numeric_checks.load_real 讀入（日期晚於 2021-12-31 的列一律不讀、核對 sha256、排除 DH）。
- 面板與持倉表用 pyarrow filters 只讀 week ≤ 206（週日 2021-12-26）的列；2022 年的列不進記憶體。
  （唯一的例外：DH 名單要用「全部客戶群」才能重現並核對指紋，所以另外讀 cid、cluster 兩欄，不含任何日期以後的數值。）
- 測試期的保護是結構上的：測試期的列只會被切成「人數用的最小框」（群、格、有沒有交易），
  買賣金額、5 級行為、比例從頭到尾不會對測試期的列計算；輸出的測試期子樹只允許整數，並由 assert_counts_only 檢查。

用法：
    uv run python scripts/experiments/news_tiers_real.py --dry-run   # 只做對齊檢查與人數
    uv run python scripts/experiments/news_tiers_real.py             # 寫 docs/experiments/news_tiers_real.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)  # 空組的百分位、平均會產生 NaN 警告，結果已另外處理

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

CURATED = ROOT / "data" / "curated" / "far_trans"
OUT_JSON = ROOT / "docs" / "experiments" / "news_tiers_real.json"

# ---------------------------------------------------------------------------------------------
# 事先登錄的常數（改動要在 docs/news-tiers.md 第 7 節記一筆偏離）
# ---------------------------------------------------------------------------------------------
START = pd.Timestamp("2018-01-01")  # 第 0 週的週一（與 far_panel.Config.start 相同）
CUTOFF = pd.Timestamp("2021-12-31")
BEHAVIOUR_END = pd.Timestamp("2021-12-26")  # 行為週 t+1 的週日不得晚於這天
DEV_END = pd.Timestamp("2020-06-28")  # 開發期：行為週在這天以前結束
TEST_START = pd.Timestamp("2020-07-05")  # 測試期：週 t 在這天以後結束
BASE_YEAR = 2019  # 門檻的基準期：行為週（t+1）的週日在 2019 年
EDGES = np.array([-0.03, -0.01, 0.01, 0.03])  # 刺激分級的界線，左閉右開
BIN_KEYS = ("strong_drop", "drop", "flat", "rise", "strong_rise")
BIN_ZH = ("強跌", "跌", "平", "漲", "強漲")
LEVEL_KEYS = ("big_sell", "small_sell", "stay", "small_buy", "big_buy")
LEVEL_ZH = ("大幅減碼", "小幅減碼", "不動", "小幅加碼", "大幅加碼")
COND_KEYS = ("big_sell", "small_sell", "small_buy", "big_buy")
RISK_KEYS = ("Conservative", "Income", "Balanced", "Aggressive")
CAP_KEYS = ("LT30K", "30K80K", "80K300K", "GT300K")
GL_KEYS = ("loss", "gain")
NET_ZERO_TOL = 0.005  # |B − S| 小於這個就算「到 0.01 歐元」淨額為 0
STOCK_SHARE_MIN = 0.5
MIN_ROWS, MIN_TRADE_ROWS = 300, 30  # D7「可用」
MIN_WEEKS_D5 = 20
REPS = 2000
SEED = 0
CHUNK = 250
CI = (2.5, 97.5)
REGISTERED_WEEKS = {  # docs/news-tiers.md 2.2 的週數表（年 → 5 級各幾週）
    2018: [0, 10, 29, 12, 0], 2019: [0, 8, 20, 22, 2], 2020: [5, 7, 14, 18, 8], 2021: [1, 5, 21, 22, 2],
}
K = 8  # 彙總欄：n、trade、both、5 級權重


class AlignmentError(AssertionError):
    """對齊檢查不過：停下來，不要放寬。"""


# =============================================================================================
# 週的算術（和 far_panel 相同的定義，但只用日期，不 import 重依賴）
# =============================================================================================

def week_end_date(w: int) -> pd.Timestamp:
    return START + pd.Timedelta(days=7 * int(w) + 6)


def last_week_ending_by(d: pd.Timestamp) -> int:
    """週日 ≤ d 的最後一週編號。"""
    return int(((d - START).days - 6) // 7)


def first_week_ending_from(d: pd.Timestamp) -> int:
    """週日 ≥ d 的第一週編號。"""
    return int(math.ceil(((d - START).days - 6) / 7))


def week_year(w: np.ndarray) -> np.ndarray:
    """週 w 的週日落在哪一年。"""
    return (START + pd.to_timedelta(np.asarray(w) * 7 + 6, unit="D")).year.to_numpy()


# =============================================================================================
# 純函式：分級、門檻、刺激分級、人數、輸出檢查（測試直接用合成資料驗證）
# =============================================================================================

def stimulus_bin(r: np.ndarray) -> np.ndarray:
    """報酬 → 0 強跌、1 跌、2 平、3 漲、4 強漲（左閉右開）；NaN → −1。"""
    r = np.asarray(r, float)
    out = np.digitize(r, EDGES, right=False)  # EDGES[i−1] ≤ x < EDGES[i]
    return np.where(np.isnan(r), -1, out)


def net_zero_mask(traded: np.ndarray, B: np.ndarray, S: np.ndarray) -> np.ndarray:
    """有交易但 B = S（到 0.01 歐元）。"""
    return np.asarray(traded, bool) & (np.abs(np.asarray(B, float) - np.asarray(S, float)) < NET_ZERO_TOL)


def side_thresholds(traded: np.ndarray, B: np.ndarray, S: np.ndarray, V: np.ndarray) -> dict[str, Any]:
    """T_sell、T_buy：基準列中，減碼列的 (S−B)/V 中位數、加碼列的 (B−S)/V 中位數。淨額為 0 的列兩邊都不算。"""
    traded, B, S, V = (np.asarray(x) for x in (traded, B, S, V))
    nz = net_zero_mask(traded, B, S)
    sell = traded.astype(bool) & ~nz & (S > B)
    buy = traded.astype(bool) & ~nz & (B > S)
    ts = float(np.median((S[sell] - B[sell]) / V[sell])) if sell.any() else float("nan")
    tb = float(np.median((B[buy] - S[buy]) / V[buy])) if buy.any() else float("nan")
    return {"t_sell": ts, "t_buy": tb, "n_sell_rows": int(sell.sum()), "n_buy_rows": int(buy.sum()), "n_net_zero_rows": int(nz.sum())}


def classify_levels(traded: np.ndarray, B: np.ndarray, S: np.ndarray, V: np.ndarray, t_sell: float, t_buy: float) -> np.ndarray:
    """(n, 5) 權重矩陣，欄 = 大幅減碼、小幅減碼、不動、小幅加碼、大幅加碼。每列加總為 1。
    淨額為 0 的列：小幅減碼、小幅加碼各 0.5。比較用 ≥ 門檻算「大幅」。"""
    traded, B, S, V = (np.asarray(x) for x in (traded, B, S, V))
    traded = traded.astype(bool)
    w = np.zeros((len(traded), 5))
    w[~traded, 2] = 1.0
    nz = net_zero_mask(traded, B, S)
    w[nz, 1] = 0.5
    w[nz, 3] = 0.5
    sell = traded & ~nz & (S > B)
    buy = traded & ~nz & (B > S)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(sell, (S - B) / V, np.nan)
        rb = np.where(buy, (B - S) / V, np.nan)
    w[sell & (rs >= t_sell), 0] = 1.0
    w[sell & ~(rs >= t_sell), 1] = 1.0
    w[buy & (rb >= t_buy), 4] = 1.0
    w[buy & ~(rb >= t_buy), 3] = 1.0
    assert np.allclose(w.sum(1), 1.0), "每列權重應加總為 1（有 NaN 的交易金額？）"
    return w


def assert_dev_window(t: np.ndarray, h: int, last_dev_week: int) -> None:
    """開發期的列：整個行為窗口 t+1 到 t+h 都要在開發期內（t + h ≤ last_dev_week）。有任何一列超出就丟錯，行為金額不會對測試期或跨界的列計算。"""
    t = np.asarray(t)
    if t.size and int(t.max()) + h > last_dev_week:
        raise AlignmentError(f"開發期的列超出邊界：最大 t = {int(t.max())}，窗口 {h} 週，開發期最後一個行為週 = {last_dev_week}")


def count_groups(frame: dict[str, np.ndarray], group_codes: dict[str, tuple[np.ndarray, int]], n_bins: int = 5) -> dict[str, Any]:
    """只算人數：各（刺激級 × 組）的列數、客戶數、有交易的列數。測試期的列只會進這個函式。
    frame 只能有 cid、bin、traded；group_codes：名稱 → (組代碼 (−1 = 不分), 組數)。回傳全部是整數。"""
    extra = set(frame) - {"cid", "bin", "traded"}
    if extra:
        raise ValueError(f"測試期的計數函式只收 cid、bin、traded，收到多餘欄位：{sorted(extra)}")
    cid, b, tr = frame["cid"], frame["bin"], np.asarray(frame["traded"], bool)
    out: dict[str, Any] = {}
    for name, (codes, n_g) in group_codes.items():
        ok = (codes >= 0) & (b >= 0)
        gid = b[ok] * n_g + codes[ok]
        rows = np.bincount(gid, minlength=n_bins * n_g)
        trades = np.bincount(gid, weights=tr[ok].astype(float), minlength=n_bins * n_g)
        cust = np.bincount(np.unique(np.stack([gid, cid[ok]], 1), axis=0)[:, 0], minlength=n_bins * n_g) if ok.any() else np.zeros(n_bins * n_g, int)
        out[name] = {"rows": rows.astype(int).tolist(), "customers": cust.astype(int).tolist(), "trade_rows": np.rint(trades).astype(int).tolist(),
                     "n_groups": n_g}
    return out


def assert_counts_only(obj: Any, path: str = "test") -> None:
    """測試期子樹的葉子只能是整數（不是浮點數、不是比例），而且鍵名不能像分布或比例。"""
    banned = {"rate", "share", "dist", "prop", "pct", "ratio", "cond", "ci", "mean", "median", "gap", "diff"}  # 以底線切開的詞
    if isinstance(obj, dict):
        for k, v in obj.items():
            if banned & set(str(k).lower().split("_")):
                raise ValueError(f"測試期輸出的鍵名像比例或分布：{path}.{k}")
            assert_counts_only(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_counts_only(v, f"{path}[{i}]")
    elif isinstance(obj, (bool, np.bool_)) or not isinstance(obj, (int, np.integer, str)):
        raise ValueError(f"測試期輸出只允許整數：{path} = {obj!r}")


def build_output(meta: dict[str, Any], dev: dict[str, Any], test_counts: dict[str, Any]) -> dict[str, Any]:
    """組合輸出。測試期只收整數人數；有比例或分布就拒絕（不是靜默丟掉）。"""
    assert_counts_only(test_counts)
    return {"meta": meta, "dev": dev, "test_counts": test_counts}


# =============================================================================================
# bootstrap（客戶群，Poisson(1) 權重，所有統計共用同一組權重）
# =============================================================================================

def boot_sums(M: np.ndarray, reps: int = REPS, seed: int = SEED, chunk: int = CHUNK) -> np.ndarray:
    """M：(群數, 欄數) 的各群彙總。回傳 (reps, 欄數)：每次重抽的加總。每次呼叫用同一個種子，所以權重矩陣在各統計間相同。"""
    rng = np.random.default_rng(seed)
    C = M.shape[0]
    out = np.empty((reps, M.shape[1]))
    for lo in range(0, reps, chunk):
        hi = min(lo + chunk, reps)
        out[lo:hi] = rng.poisson(1.0, size=(hi - lo, C)).astype(np.float64) @ M
    return out


def pct_ci(draws: np.ndarray, axis: int = 0) -> np.ndarray:
    """沿 axis 取 2.5 與 97.5 百分位（忽略 NaN）。回傳 shape (2, ...)。"""
    return np.nanpercentile(draws, CI, axis=axis)


def _r(x: Any, nd: int = 6) -> Any:
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


# =============================================================================================
# D1：刺激級 × 格 的分布
# =============================================================================================

def stat_matrix(cl: np.ndarray, n_cl: int, gid: np.ndarray, n_g: int, stats: np.ndarray) -> np.ndarray:
    """(群, 組 × K) 的彙總。cl 群編號、gid 組編號（≥ 0）、stats (n, K)。"""
    key = cl.astype(np.int64) * n_g + gid
    cols = [np.bincount(key, weights=stats[:, k], minlength=n_cl * n_g).reshape(n_cl, n_g) for k in range(stats.shape[1])]
    return np.stack(cols, axis=2).reshape(n_cl, n_g * stats.shape[1])


def derive(S: np.ndarray) -> dict[str, np.ndarray]:
    """彙總 (..., K) → 交易率、5 級分布、有交易時的 4 級條件分布、買賣都有的比例（占有交易列）。"""
    n, tr, both, w = S[..., 0], S[..., 1], S[..., 2], S[..., 3:8]
    dist = _ratio(w, n[..., None])
    cond = _ratio(w[..., [0, 1, 3, 4]], tr[..., None])
    return {"trade_rate": _ratio(tr, n), "dist": dist, "cond": cond, "both": _ratio(both, tr)}


def d1_block(frame: dict[str, np.ndarray], parts: list[tuple[str, np.ndarray, list[str]]], n_cl: int, reps: int) -> dict[str, Any]:
    """開發期的列 → 各分法（all、cell…）× 刺激級 × 組的結果。frame：cl、cid、bin、week、stats (n, K)。"""
    cl, cid, b, wk, stats = frame["cl"], frame["cid"], frame["bin"], frame["week"], frame["stats"]
    mats, shapes, gids, oks = [], [], [], []
    for name, codes, labels in parts:
        ok = (codes >= 0) & (b >= 0)
        n_g = 5 * len(labels)
        gid = b[ok] * len(labels) + codes[ok]
        mats.append(stat_matrix(cl[ok], n_cl, gid, n_g, stats[ok]))
        shapes.append(n_g)
        gids.append(gid)
        oks.append(ok)
    M = np.concatenate(mats, axis=1)
    point = M.sum(0)
    draws = boot_sums(M, reps)
    out: dict[str, Any] = {}
    off = 0
    for (name, codes, labels), n_g, gid, ok in zip(parts, shapes, gids, oks):
        sl = slice(off, off + n_g * K)
        off += n_g * K
        P = point[sl].reshape(n_g, K)
        D = draws[:, sl].reshape(reps, n_g, K)
        dp, dd = derive(P), derive(D)
        ci = {k: pct_ci(v) for k, v in dd.items()}
        cust = np.bincount(np.unique(np.stack([gid, cid[ok]], 1), axis=0)[:, 0], minlength=n_g)
        # 各週交易率的範圍（週內列數 > 0 的週）
        wdf = pd.DataFrame({"gid": gid, "wk": wk[ok], "n": stats[ok, 0], "tr": stats[ok, 1]}).groupby(["gid", "wk"], sort=False).sum().reset_index()
        wdf["rate"] = wdf["tr"] / wdf["n"]
        wr = wdf.groupby("gid")["rate"].agg(["min", "median", "max", "count"])
        blk: dict[str, Any] = {}
        nl = len(labels)
        for bi, bk in enumerate(BIN_KEYS):
            blk[bk] = {}
            for li, lk in enumerate(labels):
                g = bi * nl + li
                n_rows = int(round(P[g, 0]))
                e: dict[str, Any] = {"rows": n_rows, "customers": int(cust[g]), "trade_rows": int(round(P[g, 1]))}
                if n_rows > 0:
                    e["trade_rate"] = _r(dp["trade_rate"][g])
                    e["trade_rate_ci"] = [_r(ci["trade_rate"][0][g]), _r(ci["trade_rate"][1][g])]
                    e["dist"] = {k: _r(dp["dist"][g, i]) for i, k in enumerate(LEVEL_KEYS)}
                    e["dist_ci"] = {k: [_r(ci["dist"][0][g, i]), _r(ci["dist"][1][g, i])] for i, k in enumerate(LEVEL_KEYS)}
                    if P[g, 1] > 0:
                        e["cond"] = {k: _r(dp["cond"][g, i]) for i, k in enumerate(COND_KEYS)}
                        e["cond_ci"] = {k: [_r(ci["cond"][0][g, i]), _r(ci["cond"][1][g, i])] for i, k in enumerate(COND_KEYS)}
                        e["both_share_of_trade"] = _r(dp["both"][g])
                        e["both_share_of_trade_ci"] = [_r(ci["both"][0][g]), _r(ci["both"][1][g])]
                    if g in wr.index:
                        e["weekly_trade_rate"] = {"n_weeks": int(wr.loc[g, "count"]), "min": _r(wr.loc[g, "min"]), "median": _r(wr.loc[g, "median"]), "max": _r(wr.loc[g, "max"])}
                blk[bk][lk] = e
        out[name] = blk
    return out


# =============================================================================================
# D2、D3：以週為單位
# =============================================================================================

def weekly_table(t: np.ndarray, bin_: np.ndarray, stats: np.ndarray, n_weeks: int, ret_by_week: np.ndarray) -> pd.DataFrame:
    """每週（t = 0..n_weeks−1）的列數、交易率、減碼比例、加碼比例（全部用有該週的母體列）。"""
    ok = bin_ >= 0
    agg = np.stack([np.bincount(t[ok], weights=stats[ok, k], minlength=n_weeks) for k in range(K)], 1)
    df = pd.DataFrame({"week": np.arange(n_weeks), "ret": ret_by_week[:n_weeks], "n": agg[:, 0], "trade": agg[:, 1]})
    df["bin"] = stimulus_bin(df["ret"].to_numpy())
    df["trade_rate"] = _ratio(agg[:, 1], agg[:, 0])
    df["sell_share"] = _ratio(agg[:, 3] + agg[:, 4], agg[:, 0])
    df["buy_share"] = _ratio(agg[:, 6] + agg[:, 7], agg[:, 0])
    df["stay_share"] = _ratio(agg[:, 5], agg[:, 0])
    df["year"] = week_year(df["week"].to_numpy())
    df["week_end"] = [str(week_end_date(w).date()) for w in df["week"]]
    return df[df["n"] > 0].reset_index(drop=True)


def d2_block(wt: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"by_bin": {}, "weeks": []}
    flat = wt[wt["bin"] == 2]
    for bi, bk in enumerate(BIN_KEYS):
        g = wt[wt["bin"] == bi]
        e: dict[str, Any] = {"n_weeks": int(len(g))}
        if len(g):
            for m in ("trade_rate", "sell_share", "buy_share", "stay_share"):
                e[m] = {"median": _r(g[m].median()), "min": _r(g[m].min()), "max": _r(g[m].max())}
            e["pooled_stay_share"] = _r(g["stay_share"].mul(g["n"]).sum() / g["n"].sum())
            e["pooled_trade_rate"] = _r(g["trade"].sum() / g["n"].sum())
            if bi != 2 and len(flat):
                e["median_diff_vs_flat"] = {m: _r(g[m].median() - flat[m].median()) for m in ("trade_rate", "sell_share", "buy_share")}
                e["weeks_trade_rate_above_flat_max"] = int((g["trade_rate"] > flat["trade_rate"].max()).sum())
        out["by_bin"][bk] = e
    out["weeks"] = [{"week": int(r.week), "week_end": r.week_end, "ret": _r(r.ret), "bin": BIN_KEYS[int(r.bin)], "rows": int(r.n),
                     "trade_rate": _r(r.trade_rate), "sell_share": _r(r.sell_share), "buy_share": _r(r.buy_share)} for r in wt.itertuples() if r.bin >= 0]
    return out


def d3_block(wt: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"year_by_bin": {}, "events": []}
    for y, g in wt[wt["bin"] >= 0].groupby("year"):
        d: dict[str, Any] = {}
        for bi, bk in enumerate(BIN_KEYS):
            h = g[g["bin"] == bi]
            if len(h):
                d[bk] = {"n_weeks": int(len(h)), "rows": int(h["n"].sum()), "trade_rate": _r(h["trade"].sum() / h["n"].sum()),
                         "sell_share": _r((h["sell_share"] * h["n"]).sum() / h["n"].sum())}
        out["year_by_bin"][str(int(y))] = d
    by_week = wt.set_index("week")
    for bi in (0, 4):
        for w in wt.loc[wt["bin"] == bi, "week"]:
            nb = [x for x in range(w - 4, w + 5) if x != w and x in by_week.index and by_week.loc[x, "bin"] == 2]
            r = by_week.loc[w]
            e = {"bin": BIN_KEYS[bi], "week": int(w), "week_end": r["week_end"], "ret": _r(r["ret"]), "rows": int(r["n"]), "trade_rate": _r(r["trade_rate"]),
                 "sell_share": _r(r["sell_share"]), "n_flat_neighbours": len(nb)}
            if nb:
                base = by_week.loc[nb]
                e["flat_neighbour_trade_rate"] = _r(base["trade_rate"].mean())
                e["flat_neighbour_sell_share"] = _r(base["sell_share"].mean())
                e["diff_trade_rate"] = _r(r["trade_rate"] - base["trade_rate"].mean())
                e["diff_sell_share"] = _r(r["sell_share"] - base["sell_share"].mean())
            out["events"].append(e)
    return out


# =============================================================================================
# D4：同一週內的客群差距
# =============================================================================================

def d4_gap(cl: np.ndarray, n_cl: int, t: np.ndarray, side: np.ndarray, stats: np.ndarray, wk_bin: np.ndarray, n_weeks: int, reps: int) -> dict[str, Any]:
    """side：0 = A、1 = B、−1 = 不在這個比較。每週先算 A − B（交易率、減碼比例、加碼比例），再對該級的週取平均；bootstrap 只重抽客戶群，週固定。"""
    ok = side >= 0
    # 欄：(週, 組, 4 項 = n、trade、sell、buy)
    cols = np.stack([stats[ok, 0], stats[ok, 1], stats[ok, 3] + stats[ok, 4], stats[ok, 6] + stats[ok, 7]], 1)
    gid = t[ok] * 2 + side[ok]
    M = stat_matrix(cl[ok], n_cl, gid, n_weeks * 2, cols)
    point = M.sum(0).reshape(1, n_weeks, 2, 4)
    draws = boot_sums(M, reps).reshape(reps, n_weeks, 2, 4)

    def gaps(S: np.ndarray) -> np.ndarray:  # (R, n_weeks, 3)
        n = S[..., 0]
        valid = (n[..., 0] > 0) & (n[..., 1] > 0)
        g = np.stack([_ratio(S[..., 1 + m], n)[..., 0] - _ratio(S[..., 1 + m], n)[..., 1] for m in range(3)], -1)
        return np.where(valid[..., None], g, np.nan)

    def bin_means(G: np.ndarray, idx: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            sel = G[:, idx, :]
            return np.where(np.isfinite(sel).any(1), np.nanmean(np.where(np.isfinite(sel), sel, np.nan), axis=1), np.nan)

    Gp, Gd = gaps(point), gaps(draws)
    names = ("trade_rate", "sell_share", "buy_share")
    out: dict[str, Any] = {"by_bin": {}, "weeks_strong_drop": []}
    groups = {bk: np.where(wk_bin == bi)[0] for bi, bk in enumerate(BIN_KEYS)}
    groups["all_weeks"] = np.where(wk_bin >= 0)[0]
    for gk, idx in groups.items():
        if not len(idx):
            continue
        pm = bin_means(Gp, idx)[0]
        dm = bin_means(Gd, idx)
        used = int(np.isfinite(Gp[0, idx, 0]).sum())
        e: dict[str, Any] = {"n_weeks": int(len(idx)), "n_weeks_both_groups": used}
        for m, nm in enumerate(names):
            lo, hi = pct_ci(dm[:, m])
            e[nm] = {"gap": _r(pm[m]), "ci": [_r(lo), _r(hi)], "boot_p_positive": _r(float(np.nanmean(dm[:, m] > 0)))}
        out["by_bin"][gk] = e
    for w in groups["strong_drop"]:
        out["weeks_strong_drop"].append({"week": int(w), "week_end": str(week_end_date(w).date()), "rows_a": int(point[0, w, 0, 0]), "rows_b": int(point[0, w, 1, 0]),
                                         **{nm: _r(Gp[0, w, m]) for m, nm in enumerate(names)}})
    return out


# =============================================================================================
# D5、D6、D7
# =============================================================================================

def d5_block(cid: np.ndarray, traded: np.ndarray) -> dict[str, Any]:
    """「平」級的週，至少 20 週在母體內的客戶：每人交易率的分布與過度離散比。"""
    df = pd.DataFrame({"cid": cid, "tr": traded.astype(float)}).groupby("cid")["tr"].agg(["sum", "count"])
    df = df[df["count"] >= MIN_WEEKS_D5]
    if df.empty:
        return {"n_customers": 0}
    k, n = df["sum"].to_numpy(), df["count"].to_numpy().astype(float)
    r = k / n
    p = k.sum() / n.sum()
    obs = float(np.mean((r - p) ** 2))
    exp = float(np.mean(p * (1 - p) / n))
    pearson = float(np.sum((k - n * p) ** 2 / (n * p * (1 - p))) / (len(k) - 1)) if 0 < p < 1 and len(k) > 1 else float("nan")
    dec = np.percentile(r, np.arange(10, 100, 10))
    return {"n_customers": int(len(df)), "weeks_per_customer": {"min": int(n.min()), "median": _r(np.median(n)), "max": int(n.max())},
            "pooled_trade_rate": _r(p), "never_traded_share": _r(float((k == 0).mean())), "n_never_traded": int((k == 0).sum()),
            "rate_deciles": {f"p{10 * (i + 1)}": _r(v) for i, v in enumerate(dec)}, "rate_mean": _r(r.mean()), "rate_max": _r(r.max()),
            "share_rate_ge_0p2": _r(float((r >= 0.2).mean())), "share_of_all_trades_by_top10pct": _r(float(np.sort(k)[::-1][: max(1, int(round(0.1 * len(k))))].sum() / k.sum())) if k.sum() else None,
            "observed_between_variance": _r(obs, 8), "binomial_variance_if_common_rate": _r(exp, 8), "overdispersion_ratio": _r(obs / exp),
            "overdispersion_pearson": _r(pearson)}


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def mae(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.abs(p - q).mean())


def d6_block(P: np.ndarray, rows: np.ndarray, usable: np.ndarray, pool_all: np.ndarray, pool_bin: np.ndarray) -> dict[str, Any]:
    """P：(5 級 × 格, 5) 的真實分布；rows：每組列數；pool_all：全體母體的 5 級分布；pool_bin：每級自己的分布 (5, 5)。"""
    n_g = P.shape[0] // 5
    stay = np.array([0, 0, 1.0, 0, 0])
    res: dict[str, Any] = {"per_group": {}, "summary": {}}
    rec = []
    for g in range(P.shape[0]):
        if rows[g] <= 0:
            continue
        bi = g // n_g
        rec.append({"g": g, "bin": bi, "rows": rows[g], "usable": bool(usable[g]),
                    "a_tvd": tvd(P[g], stay), "a_mae": mae(P[g], stay),
                    "b_tvd": tvd(P[g], pool_all), "b_mae": mae(P[g], pool_all),
                    "b2_tvd": tvd(P[g], pool_bin[bi]), "b2_mae": mae(P[g], pool_bin[bi])})
    df = pd.DataFrame(rec)

    def summ(d: pd.DataFrame) -> dict[str, Any]:
        w = d["rows"].to_numpy(float)
        return {"n_groups": int(len(d)), **{c: _r(float(np.average(d[c], weights=w))) for c in ("a_tvd", "a_mae", "b_tvd", "b_mae", "b2_tvd", "b2_mae")},
                **{c + "_unweighted": _r(float(d[c].mean())) for c in ("a_tvd", "b_tvd")}}

    res["summary"]["all_groups_row_weighted"] = summ(df)
    if df["usable"].any():
        res["summary"]["usable_groups_row_weighted"] = summ(df[df["usable"]])
    for bi, bk in enumerate(BIN_KEYS):
        d = df[df["bin"] == bi]
        if len(d):
            res["summary"][f"bin_{bk}_row_weighted"] = summ(d)
    res["per_group"] = {int(r.g): {c: _r(getattr(r, c)) for c in ("a_tvd", "a_mae", "b_tvd", "b_mae", "b2_tvd", "b2_mae")} for r in df.itertuples()}
    return res


def usable_flags(rows: np.ndarray, trade_rows: np.ndarray) -> np.ndarray:
    return (np.asarray(rows) >= MIN_ROWS) & (np.asarray(trade_rows) >= MIN_TRADE_ROWS)


# =============================================================================================
# 資料載入與對齊檢查
# =============================================================================================

def load_inputs(log) -> dict[str, Any]:
    """讀交易（load_real）、面板與持倉（只讀 week ≤ 206）。回傳 numpy／pandas 物件與盤點。"""
    import far_horizon as fh  # noqa: PLC0415
    import numeric_checks as nc  # noqa: PLC0415

    t0 = time.time()
    real = nc.load_real()
    tr = real["trades"]
    log(f"交易 {len(tr):,} 筆（{time.time() - t0:.1f} 秒）")
    t_last_beh = last_week_ending_by(BEHAVIOUR_END)  # 207
    t_max = t_last_beh - 1  # 週 t 的最大值 = 206
    # DH 名單要用全部客戶群才能重現；只讀 cid、cluster 兩欄，和 load_real 一樣
    ids = pd.read_parquet(CURATED / "panel.parquet", columns=["cid", "cluster"]).drop_duplicates("cid")
    dh = fh.double_holdout(ids["cluster"].to_numpy())
    flt = [("week", "<=", t_max)]
    panel = pd.read_parquet(CURATED / "panel.parquet", filters=flt, columns=[
        "cid", "cluster", "week", "n_pos", "hold_value_log", "unreal_pct", "idx_ret_1w", "kyc_risk", "kyc_risk_na", "kyc_cap", "kyc_cap_na", "kyc_fallback", "y_trade"])
    panel = panel[~panel["cluster"].isin(dh)].reset_index(drop=True)
    pos = pd.read_parquet(CURATED / "positions.parquet", filters=flt, columns=["cid", "isin", "week", "price", "value", "cat"])
    non_dh_cid = np.zeros(int(max(ids["cid"].max(), tr["cid"].max())) + 1, bool)
    non_dh_cid[panel["cid"].unique()] = True
    pos = pos[non_dh_cid[pos["cid"].to_numpy()]].reset_index(drop=True)
    log(f"面板 {len(panel):,} 列、持倉 {len(pos):,} 列（{time.time() - t0:.1f} 秒）")
    return {"trades": tr, "info": real["info"], "dh": dh, "panel": panel, "pos": pos, "t_max": t_max, "t_last_beh": t_last_beh,
            "n_cid": len(non_dh_cid), "panel_clusters_all": int(ids["cluster"].nunique())}


def weekly_arrays(tr: pd.DataFrame, n_cid: int, n_w: int) -> dict[str, np.ndarray]:
    """(客戶, 週) 的買進金額 B、賣出金額 S、買進筆數 NB、賣出筆數 NS（不含期初載入）。tr 的日期必須已通過 ≤ 2021-12-31。"""
    b = tr[~tr["is_open"]]
    wk = ((pd.to_datetime(b["date"]).dt.normalize() - START).dt.days // 7).to_numpy()
    keep = wk < n_w  # 2021-12-27 之後那個不完整的週不用
    cid, wk, val, side = b["cid"].to_numpy()[keep], wk[keep], b["value"].to_numpy(float)[keep], b["side"].to_numpy()[keep]
    key = cid.astype(np.int64) * n_w + wk
    sz = n_cid * n_w
    f = lambda w: np.bincount(key, weights=w, minlength=sz).reshape(n_cid, n_w)  # noqa: E731
    return {"B": f(val * (side == 1)), "S": f(val * (side == 0)), "NB": f((side == 1).astype(float)), "NS": f((side == 0).astype(float))}


def run_gates(inp: dict[str, Any], arr: dict[str, np.ndarray], P: pd.DataFrame, pos_sum: dict[str, np.ndarray], log) -> list[dict[str, Any]]:
    """對齊檢查（docs/news-tiers.md 第 4 節）。不過就丟 AlignmentError。"""
    gates: list[dict[str, Any]] = []
    tr, panel = inp["trades"], inp["panel"]

    def ok(name: str, cond: bool, detail: dict[str, Any]) -> None:
        gates.append({"gate": name, "passed": bool(cond), **detail})
        log(f"  [{'通過' if cond else '失敗'}] {name}  {detail}")
        if not cond:
            raise AlignmentError(f"對齊檢查不過：{name} {detail}")

    # 1. 週 t+1 有沒有交易：由交易重建 vs 面板 y_trade，逐列
    t = panel["week"].to_numpy().astype(np.int64)
    rebuilt = ((arr["NB"] + arr["NS"])[panel["cid"].to_numpy(), t + 1] > 0).astype(np.int8)
    mism = int((rebuilt != panel["y_trade"].to_numpy()).sum())
    ok("1. 由交易重建的週 t+1 有沒有交易 = 面板 y_trade（逐列）", mism == 0, {"rows_compared": int(len(panel)), "mismatches": mism})
    # 2. 日期
    pmax_week = int(max(panel["week"].max(), inp["pos"]["week"].max()))
    ok("2. 讀進來的交易與價格日期都不晚於 2021-12-31", tr["date"].max() <= CUTOFF and week_end_date(pmax_week + 1) <= CUTOFF,
       {"max_trade_date": str(tr["date"].max().date()), "max_panel_or_position_week": pmax_week, "its_sunday": str(week_end_date(pmax_week).date()),
        "max_behaviour_week_sunday": str(week_end_date(pmax_week + 1).date())})
    # 3. V_t
    cond = panel["n_pos"].to_numpy() > 0
    v_panel = np.expm1(panel["hold_value_log"].to_numpy(np.float64))
    v_pos = pos_sum["tot"][panel["cid"].to_numpy(), t]
    denom = np.maximum(np.maximum(v_panel, v_pos), 1e-12)
    rel = np.where(cond | (v_pos > 0), np.abs(v_panel - v_pos) / denom, 0.0)
    npos_mism = int((pos_sum["n"][panel["cid"].to_numpy(), t] != panel["n_pos"].to_numpy()).sum())
    ok("3. 由持倉表重建的 V_t = 面板 hold_value_log 還原的 V_t（相對差 < 1e-4）", float(rel.max()) < 1e-4 and npos_mism == 0,
       {"rows_compared": int(len(panel)), "max_rel_diff": float(rel.max()), "n_pos_mismatches": npos_mism})
    # 4. DH
    in_pop = P["cluster"].isin(inp["dh"]).sum() + panel["cluster"].isin(inp["dh"]).sum() + tr["cluster"].isin(inp["dh"]).sum()
    ok("4. 母體內沒有 DH 群", int(in_pop) == 0 and len(inp["dh"]) == inp["info"]["dh_clusters"],
       {"dh_clusters": int(len(inp["dh"])), "dh_rows_in_population_panel_trades": int(in_pop)})
    return gates


def position_sums(pos: pd.DataFrame, n_cid: int, n_w: int) -> dict[str, np.ndarray]:
    """持倉表 → (客戶, 週) 的市值合計、股票市值、部位數。"""
    key = pos["cid"].to_numpy().astype(np.int64) * n_w + pos["week"].to_numpy()
    v = pos["value"].to_numpy(np.float64)
    sz = n_cid * n_w
    tot = np.bincount(key, weights=v, minlength=sz).reshape(n_cid, n_w)
    stk = np.bincount(key, weights=v * (pos["cat"].to_numpy() == 0), minlength=sz).reshape(n_cid, n_w)
    n = np.bincount(key, minlength=sz).reshape(n_cid, n_w).astype(np.float64)
    return {"tot": tot, "stock": stk, "n": n}


def own_stock_return(pos: pd.DataFrame, n_cid: int, n_w: int) -> np.ndarray:
    """S2：客戶自己持股的週 t 報酬。股票部位中，週 t−1 與週 t 都持有、且兩週都有價格的，以週 t−1 市值加權的價格變化。回傳 (客戶, 週) 矩陣，算不出來為 NaN。"""
    s = pos[(pos["cat"] == 0) & np.isfinite(pos["price"])][["cid", "isin", "week", "price", "value"]]
    prev = s.rename(columns={"price": "p0", "value": "v0"}).assign(week=lambda d: d["week"] + 1)
    m = s.merge(prev, on=["cid", "isin", "week"], how="inner")
    m = m[m["p0"] > 0]
    num = m["v0"].to_numpy(np.float64) * (m["price"].to_numpy(np.float64) / m["p0"].to_numpy(np.float64) - 1.0)
    key = m["cid"].to_numpy().astype(np.int64) * n_w + m["week"].to_numpy()
    sz = n_cid * n_w
    nu = np.bincount(key, weights=num, minlength=sz)
    de = np.bincount(key, weights=m["v0"].to_numpy(np.float64), minlength=sz)
    out = np.full(sz, np.nan)
    np.divide(nu, de, out=out, where=de > 0)
    return out.reshape(n_cid, n_w)


# =============================================================================================
# 主程式
# =============================================================================================

def build_population(inp: dict[str, Any], pos_sum: dict[str, np.ndarray]) -> pd.DataFrame:
    """面板列（週 t ≤ 206）→ 母體旗標。回傳含 V、股票占比、格代碼的框。"""
    p = inp["panel"]
    t = p["week"].to_numpy().astype(np.int64)
    cid = p["cid"].to_numpy().astype(np.int64)
    V = np.expm1(p["hold_value_log"].to_numpy(np.float64))
    tot, stk = pos_sum["tot"][cid, t], pos_sum["stock"][cid, t]
    has = (p["n_pos"].to_numpy() > 0) & (V > 0)
    stock_ok = has & (stk >= STOCK_SHARE_MIN * tot) & (tot > 0)
    risk = np.where((p["kyc_risk_na"].to_numpy() == 1) | ~np.isfinite(p["kyc_risk"].to_numpy()), -1, p["kyc_risk"].to_numpy()).astype(np.int64)
    cap = np.where((p["kyc_cap_na"].to_numpy() == 1) | ~np.isfinite(p["kyc_cap"].to_numpy()), -1, p["kyc_cap"].to_numpy()).astype(np.int64)
    u = p["unreal_pct"].to_numpy(np.float64)
    gl = np.where(np.isnan(u), -1, (u >= 0).astype(np.int64))
    return pd.DataFrame({"cid": cid, "cluster": p["cluster"].to_numpy().astype(np.int64), "t": t, "V": V, "has_pos": has, "primary": stock_ok, "secondary": has & ~stock_ok,
                         "stock_share": np.where(tot > 0, stk / np.where(tot > 0, tot, 1), np.nan), "risk": risk, "cap": cap, "gl": gl,
                         "s1": p["idx_ret_1w"].to_numpy(np.float64), "kyc_fallback": p["kyc_fallback"].to_numpy()})


def partitions(P: pd.DataFrame) -> list[tuple[str, np.ndarray, list[str]]]:
    risk, cap, gl = P["risk"].to_numpy(), P["cap"].to_numpy(), P["gl"].to_numpy()
    cell = np.where((risk >= 0) & (gl >= 0), risk * 2 + gl, -1)
    capcell = np.where((cap >= 0) & (gl >= 0), cap * 2 + gl, -1)
    return [("all", np.zeros(len(P), np.int64), ["all"]),
            ("cell", cell, [f"{r}_{g}" for r in RISK_KEYS for g in GL_KEYS]),
            ("risk", risk, list(RISK_KEYS)),
            ("gain_loss", gl, list(GL_KEYS)),
            ("cap_cell", capcell, [f"{c}_{g}" for c in CAP_KEYS for g in GL_KEYS])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="只做對齊檢查與人數，不算任何行為分布")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    a = ap.parse_args()
    t_start = time.time()
    log = lambda s: print(f"[{time.time() - t_start:6.1f}s] {s}", flush=True)  # noqa: E731

    inp = load_inputs(log)
    t_max, n_cid = inp["t_max"], inp["n_cid"]
    n_w = t_max + 2  # 週 0 到 t_max + 1（= 207）
    arr = weekly_arrays(inp["trades"], n_cid, n_w)
    pos_sum = position_sums(inp["pos"], n_cid, t_max + 1)
    P = build_population(inp, pos_sum)
    log("對齊檢查")
    gates = run_gates(inp, arr, P, pos_sum, log)

    # ---- 週與刺激 ----
    wkret = inp["panel"].groupby("week")["idx_ret_1w"].agg(["nunique", "first"])
    if int(wkret["nunique"].max()) != 1:
        raise AlignmentError("同一週的 idx_ret_1w 不一致")
    ret_w = np.full(t_max + 1, np.nan)
    ret_w[wkret.index.to_numpy()] = wkret["first"].to_numpy()
    bin_w = stimulus_bin(ret_w)
    dev_t1 = last_week_ending_by(DEV_END) - 1  # 128：t+1 ≤ 129
    dev_t4 = last_week_ending_by(DEV_END) - 4  # 125：t+4 ≤ 129
    test_t0 = first_week_ending_from(TEST_START)  # 130
    dev_last_beh = last_week_ending_by(DEV_END)  # 129：開發期最後一個行為週
    straddle_t = dev_t1 + 1  # 129：t 在開發期、t+1 在測試期，兩期都不算
    assert straddle_t == test_t0 - 1
    yr = week_year(np.arange(t_max + 1))
    tab = {int(y): [int(((bin_w == b) & (yr == y)).sum()) for b in range(5)] for y in range(2018, 2022)}
    ok_tab = tab == REGISTERED_WEEKS
    log(f"2.2 的週數表重現：{ok_tab}  {tab}")
    if not ok_tab:
        raise AlignmentError(f"週數表和登錄的不同：{tab}")
    P["bin"] = np.where(P["t"].to_numpy() <= t_max, bin_w[P["t"].to_numpy()], -1)
    t = P["t"].to_numpy()
    cid = P["cid"].to_numpy()
    prim, sec = P["primary"].to_numpy(), P["secondary"].to_numpy()
    dev1, dev4 = t <= dev_t1, t <= dev_t4
    test = t >= test_t0
    strad = t == straddle_t

    # ---- 測試期：只算人數（結構上只有 cid、bin、traded）----
    parts_all = partitions(P)
    traded_next = (arr["NB"] + arr["NS"])[cid, t + 1] > 0  # 只用「有沒有交易」，不碰金額
    s2_mat = own_stock_return(inp["pos"], n_cid, t_max + 1)
    s2 = s2_mat[cid, t]
    bin_s2 = stimulus_bin(s2)

    def test_counts() -> dict[str, Any]:
        out: dict[str, Any] = {}
        for pop, mask in (("primary", prim), ("secondary", sec)):
            m = test & mask
            codes = {n: (c[m], len(lb)) for n, c, lb in parts_all if pop == "primary" or n == "all"}  # 次要母體不分格
            out[f"s1_{pop}"] = count_groups({"cid": cid[m], "bin": P["bin"].to_numpy()[m], "traded": traded_next[m]}, codes)
        m = test & prim
        codes = {n: (c[m], len(lb)) for n, c, lb in parts_all}
        out["s2_primary"] = count_groups({"cid": cid[m], "bin": bin_s2[m], "traded": traded_next[m]}, codes)
        out["weeks"] = {bk: int(((bin_w == b) & (np.arange(t_max + 1) >= test_t0)).sum()) for b, bk in enumerate(BIN_KEYS)}
        out["dev_straddle_rows"] = {"primary": int((strad & prim).sum()), "secondary": int((strad & sec).sum())}
        out["unclassified_rows"] = {"risk_unknown": int((test & prim & (P["risk"].to_numpy() < 0)).sum()), "gain_loss_unknown": int((test & prim & (P["gl"].to_numpy() < 0)).sum())}
        out["s2_computable_rows"] = int((test & prim & (bin_s2 >= 0)).sum())
        out["primary_rows"] = int((test & prim).sum())
        return out

    tc = test_counts()
    n_prim_dev, n_sec_dev = int((dev1 & prim).sum()), int((dev1 & sec).sum())
    log(f"開發期（1 週）母體列 {n_prim_dev:,}、次要母體 {n_sec_dev:,}；測試期母體列 {tc['primary_rows']:,}；跨界列 {int((strad & prim).sum()):,}")
    pop_counts = {"panel_rows_week_le_206_non_dh": int(len(P)), "rows_with_positions": int(P["has_pos"].sum()), "rows_no_position_or_zero_value": int((~P["has_pos"]).sum()),
                  "primary_rows": int(prim.sum()), "secondary_rows": int(sec.sum()), "primary_customers": int(np.unique(cid[prim]).size),
                  "dev1_primary_rows": n_prim_dev, "dev1_primary_customers": int(np.unique(cid[dev1 & prim]).size), "dev1_secondary_rows": n_sec_dev,
                  "dev4_primary_rows": int((dev4 & prim).sum()), "test_primary_rows": tc["primary_rows"], "test_primary_customers": int(np.unique(cid[test & prim]).size),
                  "dev1_primary_kyc_fallback_share": _r(float(P["kyc_fallback"].to_numpy()[dev1 & prim].mean())),
                  "dev1_primary_risk_unknown_rows": int((dev1 & prim & (P["risk"].to_numpy() < 0)).sum()),
                  "dev1_primary_gain_loss_unknown_rows": int((dev1 & prim & (P["gl"].to_numpy() < 0)).sum()),
                  "dev1_primary_s2_coverage": _r(float((bin_s2[dev1 & prim] >= 0).mean())),
                  "weeks": {"dev_t_max": dev_t1, "dev4_t_max": dev_t4, "test_t_min": test_t0, "test_t_max": t_max, "straddle_t": straddle_t,
                            "dev_last_behaviour_sunday": str(week_end_date(dev_t1 + 1).date()), "test_first_sunday": str(week_end_date(test_t0).date()),
                            "last_behaviour_sunday": str(week_end_date(t_max + 1).date())},
                  "dev_weeks_by_bin": {bk: int(((bin_w[: dev_t1 + 1] == b)).sum()) for b, bk in enumerate(BIN_KEYS)},
                  "week_table_by_year_s1": {str(y): v for y, v in tab.items()}}
    meta: dict[str, Any] = {"spec": "docs/news-tiers.md 第 2 到 6 節（步驟 0）", "gates": gates, "population": pop_counts, "reps": a.reps, "seed": SEED, "dry_run": bool(a.dry_run)}
    if a.dry_run:
        print(json.dumps({"gates": gates, "population": pop_counts, "test_counts_keys": list(tc)}, ensure_ascii=False, indent=1))
        log("dry-run 完成（沒有算任何行為分布）")
        return

    # ---- 門檻：先算，記錄 ----
    base_wk = week_year(np.arange(n_w)) == BASE_YEAR  # 行為週（t+1）的週日在 2019 年
    base = prim & dev1 & base_wk[np.minimum(t + 1, n_w - 1)]
    assert_dev_window(t[base], 1, dev_last_beh)
    Bn, Sn = arr["B"][cid[base], t[base] + 1], arr["S"][cid[base], t[base] + 1]
    thr = side_thresholds(traded_next[base], Bn, Sn, P["V"].to_numpy()[base])
    thr.update({"base_rows": int(base.sum()), "base_weeks": [int(np.where(base_wk)[0].min()), int(np.where(base_wk)[0].max())],
                "base_behaviour_sundays": [str(week_end_date(np.where(base_wk)[0].min()).date()), str(week_end_date(np.where(base_wk)[0].max()).date())]})
    log(f"T_sell = {thr['t_sell']:.6f}（{thr['n_sell_rows']:,} 列）、T_buy = {thr['t_buy']:.6f}（{thr['n_buy_rows']:,} 列）")
    meta["thresholds"] = thr
    ts_, tb_ = thr["t_sell"], thr["t_buy"]

    # ---- 開發期的 5 級行為（1 週、4 週）----
    uniq_cl = np.unique(P["cluster"].to_numpy()[dev1 & (prim | sec)])
    n_cl = len(uniq_cl)
    cl_idx = np.minimum(np.searchsorted(uniq_cl, P["cluster"].to_numpy()), n_cl - 1)  # 只有開發期的群會被用到

    def make_frame(mask: np.ndarray, h: int, bins_: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        c_, t_ = cid[mask], t[mask]
        assert_dev_window(t_, h, dev_last_beh)
        if h == 1:
            B, S = arr["B"][c_, t_ + 1], arr["S"][c_, t_ + 1]
            nb, ns = arr["NB"][c_, t_ + 1], arr["NS"][c_, t_ + 1]
        else:
            sl = lambda x: sum(x[c_, t_ + k] for k in range(1, h + 1))  # noqa: E731
            B, S, nb, ns = sl(arr["B"]), sl(arr["S"]), sl(arr["NB"]), sl(arr["NS"])
        tr = (nb + ns) > 0
        W = classify_levels(tr, B, S, P["V"].to_numpy()[mask], ts_, tb_)
        stats = np.column_stack([np.ones(len(c_)), tr, tr & (nb > 0) & (ns > 0), W])
        return {"cl": cl_idx[mask], "cid": c_, "bin": bins_[mask], "week": t_, "stats": stats, "net_zero": net_zero_mask(tr, B, S)}, W

    dev: dict[str, Any] = {}
    d1: dict[str, Any] = {}
    sub = [p for p in parts_all]  # 全部分法
    main_parts = [p for p in parts_all if p[0] in ("all", "cell")]
    frames: dict[str, Any] = {}
    for stim, bins_ in (("s1", P["bin"].to_numpy()), ("s2", bin_s2)):
        d1[stim] = {}
        for h, dmask in ((1, dev1), (4, dev4)):
            m = dmask & prim
            fr, W = make_frame(m, h, bins_)
            frames[(stim, h)] = (m, fr)
            pp = [(n, c[m], lb) for n, c, lb in (sub if (stim == "s1" and h == 1) else main_parts)]
            log(f"D1 {stim} {h} 週：{int(m.sum()):,} 列")
            blk = d1_block(fr, pp, n_cl, a.reps)
            blk["net_zero_rows"] = {"all": int(fr["net_zero"].sum()), "by_bin": {bk: int((fr["net_zero"] & (fr["bin"] == b)).sum()) for b, bk in enumerate(BIN_KEYS)}}
            blk["rows_total_with_bin"] = int((fr["bin"] >= 0).sum())
            d1[stim][f"w{h}"] = blk
    # 次要母體（股票占不到 50%）：只有整體分布
    m = dev1 & sec
    fr2, _ = make_frame(m, 1, P["bin"].to_numpy())
    d1["secondary_population_s1_w1"] = d1_block(fr2, [("all", np.zeros(int(m.sum()), np.int64), ["all"])], n_cl, a.reps)
    dev["d1"] = d1
    dev["s2_coverage"] = {"dev1_primary_rows": n_prim_dev, "rows_with_s2": int((bin_s2[dev1 & prim] >= 0).sum()), "share": pop_counts["dev1_primary_s2_coverage"]}

    # ---- D2、D3：週 ----
    m1, fr1 = frames[("s1", 1)]
    wt = weekly_table(fr1["week"], fr1["bin"], fr1["stats"], dev_t1 + 1, ret_w)
    dev["d2"] = d2_block(wt)
    dev["d3"] = d3_block(wt)

    # ---- D4 ----
    log("D4")
    gl_p, risk_p = P["gl"].to_numpy()[m1], P["risk"].to_numpy()[m1]
    wk_bin = bin_w[: dev_t1 + 1]
    specs = {"gain_minus_loss": np.where(gl_p == 1, 0, np.where(gl_p == 0, 1, -1)),
             "aggressive_minus_conservative": np.where(risk_p == 3, 0, np.where(risk_p == 0, 1, -1))}
    for r in range(4):
        specs[f"gain_minus_loss_within_{RISK_KEYS[r]}"] = np.where(risk_p == r, specs["gain_minus_loss"], -1)
    for g in range(2):
        specs[f"aggressive_minus_conservative_within_{GL_KEYS[g]}"] = np.where(gl_p == g, specs["aggressive_minus_conservative"], -1)
    dev["d4"] = {k: d4_gap(fr1["cl"], n_cl, fr1["week"], side, fr1["stats"], wk_bin, dev_t1 + 1, a.reps) for k, side in specs.items()}

    # ---- D5 ----
    flat1 = fr1["bin"] == 2
    dev["d5"] = d5_block(fr1["cid"][flat1], fr1["stats"][flat1, 1] > 0)

    # ---- D6 ----
    b1 = d1["s1"]["w1"]
    cell_labels = [f"{r}_{g}" for r in RISK_KEYS for g in GL_KEYS]
    Pm, rows_g, tr_g = [], [], []
    for bk in BIN_KEYS:
        for lk in cell_labels:
            e = b1["cell"][bk][lk]
            rows_g.append(e["rows"])
            tr_g.append(e["trade_rows"])
            Pm.append([e["dist"][k] for k in LEVEL_KEYS] if e["rows"] > 0 else [np.nan] * 5)
    Pm, rows_g, tr_g = np.array(Pm, float), np.array(rows_g), np.array(tr_g)
    # 全體母體分布（開發期、主要母體、所有刺激級與格合併；含風險等級未知與賺賠未知的列）
    allm = frames[("s1", 1)][1]["stats"]
    pool_all = allm[allm[:, 0] > 0, 3:8].sum(0) / allm[:, 0].sum()
    pool_bin = np.array([[b1["all"][bk]["all"]["dist"][k] for k in LEVEL_KEYS] if b1["all"][bk]["all"]["rows"] > 0 else [np.nan] * 5 for bk in BIN_KEYS], float)
    dev["d6"] = {"definition": {"a": "每格都猜全部不動", "b": "每格都用全體母體（開發期、主要母體、所有刺激級與格合併）的分布；主要", "b2": "每格都用同一刺激級的全體母體分布（額外）"},
                 "pool_all_dist": {k: _r(v) for k, v in zip(LEVEL_KEYS, pool_all)},
                 "group_order": [f"{bk}|{lk}" for bk in BIN_KEYS for lk in cell_labels],
                 **d6_block(np.nan_to_num(Pm), rows_g, usable_flags(rows_g, tr_g), pool_all, np.nan_to_num(pool_bin))}

    # ---- D7 ----
    tcell = tc["s1_primary"]["cell"]
    d7 = {}
    for bi, bk in enumerate(BIN_KEYS):
        for ci, lk in enumerate(cell_labels):
            g = bi * 8 + ci
            dr, dt = rows_g[g], tr_g[g]
            tr_rows, tt = tcell["rows"][g], tcell["trade_rows"][g]
            d7[f"{bk}|{lk}"] = {"dev_rows": int(dr), "dev_trade_rows": int(dt), "dev_usable": bool(usable_flags(dr, dt)), "test_rows": int(tr_rows),
                                "test_trade_rows": int(tt), "test_usable": bool(usable_flags(tr_rows, tt)), "both_usable": bool(usable_flags(dr, dt) and usable_flags(tr_rows, tt))}
    dev["d7"] = {"cells": d7, "n_cells": len(d7), "n_dev_usable": sum(v["dev_usable"] for v in d7.values()), "n_test_usable": sum(v["test_usable"] for v in d7.values()),
                 "n_both_usable": sum(v["both_usable"] for v in d7.values()),
                 "rule": f"可用 = 列數 ≥ {MIN_ROWS} 且有交易列數 ≥ {MIN_TRADE_ROWS}"}

    meta.update({"definitions": {
        "bins": {k: z for k, z in zip(BIN_KEYS, BIN_ZH)}, "bin_edges": EDGES.tolist(), "levels": dict(zip(LEVEL_KEYS, LEVEL_ZH)),
        "net_zero_rule": f"|B − S| < {NET_ZERO_TOL}（到 0.01 歐元）：小幅減碼、小幅加碼各 0.5 列；不在 T_sell、T_buy 的計算裡",
        "baseline_period": "行為週（t+1）的週日在 2019 年，主要母體，所有刺激級合併",
        "primary_population": "n_pos > 0、V_t = expm1(hold_value_log) > 0、週 t 結束時股票市值占持倉市值 ≥ 50%",
        "dev_1w": f"t ≤ {dev_t1}（t+1 的週日 ≤ {DEV_END.date()}）", "dev_4w": f"t ≤ {dev_t4}（t+4 的週日 ≤ {DEV_END.date()}；登錄只寫 t+1，這裡要求整個 4 週窗口都在開發期）",
        "test": f"t ≥ {test_t0}（週 t 的週日 ≥ {TEST_START.date()}）；只輸出人數", "straddle": f"t = {straddle_t} 兩期都不算",
        "cells_primary": "風險等級（Conservative、Income、Balanced、Aggressive）× 帳面賺賠（unreal_pct ≥ 0 為 gain、< 0 為 loss）",
        "s2": "客戶自己持有的股票部位，週 t−1 與週 t 都持有且都有價格，以週 t−1 市值加權的價格變化",
        "trade_rate": "週 t+1（或 t+1 到 t+4）有任何一筆行為交易的列數 ÷ 列數",
        "sell_share_buy_share": "5 級權重中減碼（大幅 + 小幅）或加碼的合計 ÷ 列數（淨額為 0 的列各半）",
        "bootstrap": f"客戶群（共用 transactionID 的客戶連成群）Poisson(1) 權重 {a.reps} 次，所有統計共用同一組權重；百分位 2.5 與 97.5",
        "d4_gap": "每週先算 A 組率 − B 組率（兩組都有列的週），再對該級的週取平均；bootstrap 只重抽客戶群，週固定",
        "d5_overdispersion": "實際人間變異 = 每人交易率對合併交易率的平方差平均；二項變異 = 合併率 × (1 − 合併率) ÷ 該人週數 的平均；比值 = 前者 ÷ 後者"}})
    meta["runtime_seconds"] = round(time.time() - t_start, 1)
    out = build_output(meta, dev, tc)
    args_out = a.out
    args_out.parent.mkdir(parents=True, exist_ok=True)
    args_out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"已寫 {args_out}（{args_out.stat().st_size / 1e6:.2f} MB）；總計 {time.time() - t_start:.0f} 秒")


if __name__ == "__main__":
    main()
