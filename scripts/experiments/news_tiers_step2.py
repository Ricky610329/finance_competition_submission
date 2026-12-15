"""市場消息後的行為分級：步驟 2，真人近期水準加 AI 的消息反應（事先登錄）。規則全文：docs/news-tiers.md 第 11 節。

沿用近期（前 4 週的真人交易率）決定水準；AI 只負責「本週消息對前 4 週消息」造成的變化（乘數 m_AI、方向變化），
和同樣參數數目、但不用 AI 的統計乘數比。開發期（t = 8 到 128）擬合、鎖住參數，測試期（t = 130 到 206）只考一次。

    uv run python scripts/experiments/news_tiers_step2.py ceiling                 # 只用 CPU：11.3 的檢查與 11.10 的重算（只讀開發期）
    uv run python scripts/experiments/news_tiers_step2.py plan                    # 列出呼叫與估計花費，不呼叫 API
    uv run python scripts/experiments/news_tiers_step2.py pilot --execute         # 試跑：Haiku R1、R2 各 12 次，Sonnet 12 次
    uv run python scripts/experiments/news_tiers_step2.py run --execute --spend-cap 4 [--only r1,r2|r3]
    uv run python scripts/experiments/news_tiers_step2.py analyze                 # 擬合、測試期評分 → docs/experiments/news_tiers_step2.json

測試期的保護：
- 測試期每週的真人結果（交易、5 級）只在 analyze 的第二階段（B）第一次計算；進入 B 的條件是 R1 全部完成，
  而且階段 A（只用開發期）的參數已經寫進 frozen.json。real_table 對 t > 128 沒有解鎖就丟錯。
- 階段 A 與 B 之間沒有任何會看到測試期結果的輸出；模型式子全部寫在這個檔案裡，不隨結果改動。
- --rehearsal 只用開發期把整條管線（擬合、鎖參數、評分、判定）用假的切點跑一遍，用來除錯，不碰測試期。

原始回應在 outputs/news_tiers_step2/（不進 git）。輸出的 json 只有彙總，沒有客戶 ID。
"""

from __future__ import annotations

import os

os.environ["ANTHROPIC_BATCH_LARGE"] = "true"  # Sonnet 走 Batch（只在這個程序內設，不改 .env）；要在 import llm 之前

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_tiers_agents as na  # noqa: E402  步驟 1：代理人、Store、Runner、Real、risk_level_dist 等
import news_tiers_real as nt  # noqa: E402  步驟 0：資料載入、分級、常數

os.environ.setdefault("LLM_MAX_CONCURRENCY", "8")

ROOT = nt.ROOT
WORKDIR = ROOT / "outputs" / "news_tiers_step2"
MOCK_WORKDIR = ROOT / "outputs" / "news_tiers_step2_mock"
STEP1_WORKDIR = na.WORKDIR
OUT_JSON = ROOT / "docs" / "experiments" / "news_tiers_step2.json"
AGENTS_JSON = ROOT / "docs" / "experiments" / "news_tiers_agents.json"

# ---- 登錄的常數（docs/news-tiers.md 第 11 節）-----------------------------------------------------------------
DEV_T_MAX = 128  # 開發期：t ≤ 128
FIT_T0 = 8  # 擬合期 t = 8 到 128（121 週）
STRADDLE_T = 129  # 跨界週：不當預測對象，但結果進 t = 130 到 133 的「前 4 週」
TEST_T0, TEST_T1 = 130, 206
R1_T0, R1_T1 = 4, 206
WINDOW = 4
N_CELL = 8  # 風險等級 × 帳面賺賠；cell = 風險 × 2 + 賺（0 賠、1 賺）
BLOCK, BOOT_REPS, BOOT_SEED = 4, 2000, 0
HARD_CAP = 4.0
EXTRAPOLATION_MARGIN = 1.3
MODEL_H = na.MODEL  # claude-haiku-5-5
MODEL_S = "claude-sonnet-5-5"
EFFORT = "medium"
MAX_TOKENS = 8000
SUM_TOL = 0.02
PRICES_S = {"input": 2.00, "output": 10.00, "cache_read": 0.10}  # 美元／百萬 tokens（dose_response.PRICES；Sonnet 5.5）
P_FLOOR = 1e-9  # 對數損失的機率下限（只防 log 0）
Q_FLOOR = 1e-3  # q_AI 取對數前的下限（偏離登錄的細節，見 11.15 的偏離表）
M_FLOOR = 1e-4  # p_AI 的下限（算乘數時防分母為 0）
CEIL_L2 = 1e-3  # 11.3 的暫存程式用的小懲罰；只用在 ceiling 重現，11.6 的模型不加
MOVE_IDX = (0, 1, 3, 4)  # 5 級中「有動」的 4 級
V2_KEYS = ("large_reduce", "small_reduce", "small_add", "large_add")
V2_WEEKS = "weeks_with_orders_per_1000"
CELL_RISK = np.repeat(np.arange(4), 2)
CELL_GAIN = np.tile(np.array([0, 1]), 4)
CELL_LABELS = [f"{r}_{g}" for r in nt.RISK_KEYS for g in nt.GL_KEYS]
FIXED_MSGS = na.MSGS  # D1 D2 M1 M2 M3 M4


class TestLocked(RuntimeError):
    """測試期的真人結果在階段 A 鎖住參數以前不能算。"""


# =============================================================================================
# 刺激（只有指數報酬，不含任何行為）
# =============================================================================================

def load_stimulus() -> pd.DataFrame:
    """週 t = 0..206 的指數 1 週、4 週報酬與刺激級。只讀面板的 week、idx_ret_1w、idx_ret_4w 三欄、week ≤ 206。"""
    t_max = nt.last_week_ending_by(nt.BEHAVIOUR_END) - 1
    wk = pd.read_parquet(nt.CURATED / "panel.parquet", filters=[("week", "<=", t_max)], columns=["week", "idx_ret_1w", "idx_ret_4w"])
    g = wk.groupby("week").agg(r1=("idx_ret_1w", "first"), r4=("idx_ret_4w", "first"), n1=("idx_ret_1w", "nunique"), n4=("idx_ret_4w", "nunique"))
    assert int(g["n1"].max()) <= 1 and int(g["n4"].max()) <= 1, "同一週的指數報酬不一致"
    s = pd.DataFrame({"t": np.arange(t_max + 1)}).merge(g[["r1", "r4"]].reset_index().rename(columns={"week": "t"}), on="t", how="left")
    s["bin"] = nt.stimulus_bin(s["r1"].to_numpy())
    chk = s[(s["t"] >= R1_T0) & (s["t"] <= R1_T1)]
    assert not chk[["r1", "r4"]].isna().any().any(), "週 4 到 206 的指數報酬有缺值"
    assert int(s["t"].max()) == R1_T1
    return s


def market_for_week(s: pd.DataFrame, t: int) -> str:
    r = s.iloc[t]
    return na.market_text(nt.BIN_KEYS[int(r["bin"])], float(r["r1"]), float(r["r4"]))


# =============================================================================================
# 真人表：（週 t，格）的列數、有交易列數、5 級權重
# =============================================================================================

@dataclass
class Dense:
    """（週 t，格）的稠密陣列。t0 是第一列的絕對週。n、k、W 都是實際計數（沒有人的格為 0）。"""
    t0: int
    n: np.ndarray  # (T, 8)
    k: np.ndarray  # (T, 8)
    W: np.ndarray  # (T, 8, 5)

    @property
    def t1(self) -> int:
        return self.t0 + len(self.n) - 1


def concat_dense(a: Dense, b: Dense) -> Dense:
    assert b.t0 == a.t1 + 1, f"接不起來：{a.t1} 之後是 {b.t0}"
    return Dense(a.t0, np.concatenate([a.n, b.n]), np.concatenate([a.k, b.k]), np.concatenate([a.W, b.W]))


def real_table(P: pd.DataFrame, arr: dict[str, np.ndarray], thr: dict[str, Any], t_lo: int, t_hi: int, unlocked: bool = False) -> tuple[Dense, dict[str, np.ndarray]]:
    """主要母體、風險等級與帳面賺賠都已知的列 → 每個（週 t，格）的 n、k、5 級權重（週 t+1 的行為；步驟 0 的規則與門檻）。
    另外回傳「主要母體全部列」的週合計 (rows、trade)，用來和步驟 0 的逐週表對帳。
    t_hi > 128（開發期以外）要 unlocked = True，只有 analyze 階段 B 會給。"""
    if t_hi > DEV_T_MAX and not unlocked:
        raise TestLocked(f"t_hi = {t_hi} > {DEV_T_MAX}：測試期的真人結果在階段 A 鎖住參數以前不能算")
    t = P["t"].to_numpy()
    cid = P["cid"].to_numpy()
    prim = P["primary"].to_numpy()
    in_rng = (t >= t_lo) & (t <= t_hi)
    sel = prim & in_rng & (P["risk"].to_numpy() >= 0) & (P["gl"].to_numpy() >= 0)
    T = t_hi - t_lo + 1
    c_, t_ = cid[sel], t[sel]
    B, S = arr["B"][c_, t_ + 1], arr["S"][c_, t_ + 1]
    tr = (arr["NB"][c_, t_ + 1] + arr["NS"][c_, t_ + 1]) > 0
    W = nt.classify_levels(tr, B, S, P["V"].to_numpy()[sel], thr["t_sell"], thr["t_buy"])
    cell = (P["risk"].to_numpy()[sel] * 2 + P["gl"].to_numpy()[sel]).astype(np.int64)
    key = (t_ - t_lo) * N_CELL + cell
    sz = T * N_CELL
    n = np.bincount(key, minlength=sz).reshape(T, N_CELL).astype(float)
    k = np.bincount(key, weights=tr.astype(float), minlength=sz).reshape(T, N_CELL)
    Wd = np.stack([np.bincount(key, weights=W[:, j], minlength=sz).reshape(T, N_CELL) for j in range(5)], axis=2)
    # 全部主要母體列（含風險未知、賺賠未知）的週合計：只對帳用
    m_all = prim & in_rng
    ca, ta = cid[m_all], t[m_all]
    tr_all = (arr["NB"][ca, ta + 1] + arr["NS"][ca, ta + 1]) > 0
    rows_all = np.bincount(ta - t_lo, minlength=T).astype(float)
    trade_all = np.bincount(ta - t_lo, weights=tr_all.astype(float), minlength=T)
    return Dense(t_lo, n, k, Wd), {"rows": rows_all, "trade": trade_all}


def check_against_step0(d: Dense, allw: dict[str, np.ndarray], real_json: dict[str, Any]) -> dict[str, Any]:
    """主要母體全部列的週列數與交易率，和步驟 0 的 d2 逐週表逐週一致；並看 8 格涵蓋幾成。"""
    weeks = {w["week"]: w for w in real_json["dev"]["d2"]["weeks"]}
    max_rows, max_rate = 0, 0.0
    n_cmp = 0
    for i in range(len(d.n)):
        t = d.t0 + i
        if t in weeks and allw["rows"][i] > 0:
            max_rows = max(max_rows, abs(allw["rows"][i] - weeks[t]["rows"]))
            max_rate = max(max_rate, abs(allw["trade"][i] / allw["rows"][i] - weeks[t]["trade_rate"]))
            n_cmp += 1
    assert n_cmp > 0
    if max_rows != 0 or max_rate > 2e-6:
        raise nt.AlignmentError(f"和步驟 0 的逐週表對不上：列數最大差 {max_rows}、交易率最大差 {max_rate}")
    cover = float(d.n.sum() / allw["rows"].sum())
    return {"weeks_compared": n_cmp, "max_abs_diff_rows": float(max_rows), "max_abs_diff_trade_rate": float(max_rate), "cell_coverage_of_primary_rows": cover}


# =============================================================================================
# 沿用近期（11.4）：只讀列 t−4 到 t−1
# =============================================================================================

def carry_forward(d: Dense, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """對 ts 的每一週 t：p_CF (T, 8) = (k 合計 + 1) ÷ (n 合計 + 2)；q_CF (T, 8, 4) = (有動 4 級權重合計 + 1) ÷ (有交易列合計 + 4)。
    合計只用列 t−4 到 t−1（切片是明寫的，不可能讀到列 t 或以後）。"""
    p = np.empty((len(ts), N_CELL))
    q = np.empty((len(ts), N_CELL, 4))
    for i, t in enumerate(ts):
        lo, hi = int(t) - WINDOW - d.t0, int(t) - d.t0
        if lo < 0 or hi > len(d.n):
            raise IndexError(f"週 {t} 的前 {WINDOW} 週（列 {t - WINDOW} 到 {t - 1}）不在表內（{d.t0} 到 {d.t1}）")
        nn, kk = d.n[lo:hi].sum(0), d.k[lo:hi].sum(0)
        ww = d.W[lo:hi][:, :, list(MOVE_IDX)].sum(0)
        p[i] = (kk + 1.0) / (nn + 2.0)
        q[i] = (ww + 1.0) / (kk[:, None] + 4.0)
    return p, q


# =============================================================================================
# AI 的值（11.5）
# =============================================================================================

def week_key(t: int) -> str:
    return f"W{t:03d}"


def build_week_array(rows: list[dict[str, Any]], agents: list[dict[str, Any]], n_weeks: int) -> np.ndarray:
    """R1 回應紀錄 → X[寫法, 風險, 質感, 週 t, 5]（缺漏為 NaN）。每週每位代理人 1 次。"""
    idx = {a["id"]: (na.WORDINGS.index(a["wording"]), na.RISKS.index(a["risk"]), na.TEXTURES.index(a["texture"])) for a in agents}
    X = np.full((2, 4, 3, n_weeks, 5), np.nan)
    for r in rows:
        if r["kind"] != "ok":
            continue
        w, ri, ti = idx[r["agent"]]
        X[w, ri, ti, int(r["msg"][1:])] = r["probs"]
    return X


def weighted_levels(X: np.ndarray, tw: np.ndarray) -> np.ndarray:
    """X[寫法, 風險, 質感, 週, 5] → D[寫法, 風險, 週, 5]：3 種質感依真人質感比重 tw[風險, 質感] 加權；缺漏的質感把權重分給其餘（同步驟 1）。"""
    mask = ~np.isnan(X[..., 0])
    w = tw[None, :, :, None] * mask
    den = w.sum(2)
    with np.errstate(all="ignore"):
        out = np.nansum(X * w[..., None], axis=2) / den[..., None]
    out[den == 0] = np.nan
    return out


@dataclass
class AI:
    """每種寫法、每個風險等級、每週的 AI 值。p (2,4,T)、q (2,4,T,4)、logm (2,4,T)（沒有乘數的週為 0）、dlogq (2,4,T,4)、
    n_missing_p／n_missing_m：沒有值（所有質感都缺）的（寫法, 風險, 週）數。"""
    p: np.ndarray
    q: np.ndarray
    logm: np.ndarray
    dlogq: np.ndarray
    n_missing_p: int
    n_missing_m: int
    n_floor_p: int
    n_floor_q: int


def ai_values(X: np.ndarray, tw: np.ndarray) -> AI:
    D = weighted_levels(X, tw)  # (2,4,T,5)
    T = D.shape[2]
    p_raw = 1.0 - D[..., 2]
    mv = D[..., list(MOVE_IDX)]
    with np.errstate(all="ignore"):
        q = mv / mv.sum(-1, keepdims=True)
    n_floor_p = int((p_raw < M_FLOOR).sum())
    p = np.maximum(p_raw, M_FLOOR)
    n_floor_q = int((q < Q_FLOOR).sum())
    q = np.maximum(q, Q_FLOOR)
    q = q / q.sum(-1, keepdims=True)
    lq = np.log(q)
    logm = np.zeros_like(p)
    dlogq = np.zeros_like(q)
    n_miss_m = 0
    for t in range(R1_T0 + WINDOW, T):  # 乘數與方向變化從 t = 8 起（前 4 週從 R1 的第一週 4 起算）
        pm = p[..., t - WINDOW:t].mean(-1)
        with np.errstate(all="ignore"):
            lm = np.log(p[..., t]) - np.log(pm)
            dq = lq[..., t, :] - lq[..., t - WINDOW:t, :].mean(-2)
        bad = ~np.isfinite(lm)
        n_miss_m += int(bad.sum())
        logm[..., t] = np.where(bad, 0.0, lm)
        dlogq[..., t, :] = np.where(np.isfinite(dq), dq, 0.0)
    return AI(p=np.where(np.isfinite(p), p, np.nan), q=q, logm=logm, dlogq=dlogq, n_missing_p=int(np.isnan(p_raw[..., R1_T0:]).sum()),
              n_missing_m=n_miss_m, n_floor_p=n_floor_p, n_floor_q=n_floor_q)


# =============================================================================================
# 模型（11.6）
# =============================================================================================

def logit_clip(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, P_FLOOR, 1 - P_FLOOR))


def binom_loss(p: np.ndarray, k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """每個單位的二項負對數概似（n = 0 的單位為 0）。"""
    p = np.clip(p, P_FLOOR, 1 - P_FLOOR)
    return -(k * np.log(p) + (n - k) * np.log1p(-p))


def fit_logit(X: np.ndarray, k: np.ndarray, n: np.ndarray, off: np.ndarray) -> np.ndarray:
    """二項 logistic 的最大概似（不加懲罰項）：logit p = X b + off。第 0 欄是截距；其餘欄先標準化再還原。
    L-BFGS-B 加牛頓法收尾，Hessian 用偽逆（欄共線時取最小範數解）。"""
    X = np.asarray(X, float)
    s = np.ones(X.shape[1])
    if X.shape[1] > 1:
        sd = X[:, 1:].std(axis=0)
        s[1:] = np.where(sd > 0, sd, 1.0)
    Xs = X / s
    tot = float(n.sum())

    def f(b: np.ndarray) -> tuple[float, np.ndarray]:
        z = Xs @ b + off
        ll = k * np.logaddexp(0, -z) + (n - k) * np.logaddexp(0, z)
        return float(ll.sum() / tot), Xs.T @ (n * expit(z) - k) / tot

    b = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10}).x
    for _ in range(25):  # 牛頓收尾
        z = Xs @ b + off
        pr = expit(z)
        g = Xs.T @ (n * pr - k) / tot
        H = (Xs * (n * pr * (1 - pr) / tot)[:, None]).T @ Xs
        step = np.linalg.pinv(H, rcond=1e-12) @ g
        v0 = f(b)[0]
        a = 1.0
        while a > 1e-6 and f(b - a * step)[0] > v0 + 1e-15:
            a /= 2
        if a <= 1e-6 or np.abs(a * step).max() < 1e-12:
            break
        b = b - a * step
    return b / s


def fit_delta(logq_cf: np.ndarray, dlogq: np.ndarray, Wm: np.ndarray) -> float:
    """QAI 的 δ：q ∝ q_CF × exp(δ · dlogq)，4 級的多項負對數概似（只有有交易的單位；W 是 4 級權重）。凸，一維。"""
    use = Wm.sum(1) > 0
    lc, dq, w = logq_cf[use], dlogq[use], Wm[use]

    def f(d: float) -> float:
        z = lc + d * dq
        return float(-(w * (z - logsumexp(z, axis=1, keepdims=True))).sum() / w.sum())

    r = minimize_scalar(f, bounds=(-60.0, 60.0), method="bounded", options={"xatol": 1e-12})
    return float(r.x)


def q_model(logq_cf: np.ndarray, dlogq: np.ndarray, delta: float) -> np.ndarray:
    z = logq_cf + delta * dlogq
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def multi_loss(q: np.ndarray, Wm: np.ndarray) -> np.ndarray:
    return -(Wm * np.log(np.clip(q, P_FLOOR, 1.0))).sum(1)


@dataclass
class Frame:
    """一段週 (ts) 的所有單位（T × 8 格，攤平成 N）。"""
    ts: np.ndarray
    n: np.ndarray
    k: np.ndarray
    Wm: np.ndarray  # (N, 4)
    wk: np.ndarray  # 單位屬於 ts 的第幾週
    cell: np.ndarray
    risk: np.ndarray
    gain: np.ndarray
    ret1: np.ndarray  # 百分點
    ret4: np.ndarray
    bin: np.ndarray
    p_cf: np.ndarray
    q_cf: np.ndarray  # (N, 4)
    logm: dict[str, np.ndarray]
    dlogq: dict[str, np.ndarray]
    p_ai: dict[str, np.ndarray]
    q_ai: dict[str, np.ndarray]


def make_frame(d: Dense, ts: np.ndarray, stim: pd.DataFrame, ai: AI) -> Frame:
    ts = np.asarray(ts, int)
    T = len(ts)
    i0 = ts - d.t0
    p_cf, q_cf = carry_forward(d, ts)
    rep = lambda a: np.repeat(a, N_CELL, axis=0)  # noqa: E731  (T, ...) → (T*8, ...)
    tile = lambda a: np.tile(a, T)  # noqa: E731
    r1, r4 = stim["r1"].to_numpy()[ts] * 100, stim["r4"].to_numpy()[ts] * 100
    f = Frame(ts=ts, n=d.n[i0].reshape(-1), k=d.k[i0].reshape(-1), Wm=d.W[i0][:, :, list(MOVE_IDX)].reshape(-1, 4), wk=np.repeat(np.arange(T), N_CELL),
              cell=tile(np.arange(N_CELL)), risk=tile(CELL_RISK), gain=tile(CELL_GAIN), ret1=rep(r1), ret4=rep(r4), bin=rep(stim["bin"].to_numpy()[ts]),
              p_cf=p_cf.reshape(-1), q_cf=q_cf.reshape(-1, 4), logm={}, dlogq={}, p_ai={}, q_ai={})
    for wi, w in enumerate(na.WORDINGS):
        # ai.* 的軸是 (風險, 週, ...)；轉成 (T, 8, ...) 再攤平
        f.logm[w] = ai.logm[wi][:, ts].T[:, CELL_RISK].reshape(-1)
        f.p_ai[w] = ai.p[wi][:, ts].T[:, CELL_RISK].reshape(-1)
        f.dlogq[w] = np.transpose(ai.dlogq[wi][:, ts, :], (1, 0, 2))[:, CELL_RISK, :].reshape(-1, 4)
        f.q_ai[w] = np.transpose(ai.q[wi][:, ts, :], (1, 0, 2))[:, CELL_RISK, :].reshape(-1, 4)
    return f


def news_cols(f: Frame) -> list[np.ndarray]:
    """NEWS 的 11 個消息特徵（11.6）：4 個刺激級虛擬變數（強跌、跌、漲、強漲，以平為基準）、1 週報酬、4 週報酬、|1 週報酬|、
    3 個風險（收益、平衡、積極）× |1 週報酬|、帳面賺 × 1 週報酬。報酬都用百分點。"""
    cols = [(f.bin == b).astype(float) for b in (0, 1, 3, 4)]
    cols += [f.ret1, f.ret4, np.abs(f.ret1)]
    cols += [(f.risk == r).astype(float) * np.abs(f.ret1) for r in (1, 2, 3)]
    cols += [f.gain.astype(float) * f.ret1]
    assert len(cols) == 11
    return cols


# 會不會動的模型：名稱 → (特徵欄函式)。截距 a 一律有；offset = logit p_CF。
BINOM_MODELS: dict[str, Callable[[Frame], list[np.ndarray]]] = {
    "CF+a": lambda f: [],
    "AI-E": lambda f: [f.logm["explicit"]],
    "AI-B": lambda f: [f.logm["background"]],
    "ABS": lambda f: [np.abs(f.ret1)],
    "NEWS": news_cols,
}
BINOM_PARAM_NAMES = {"CF+a": ["a"], "AI-E": ["a", "gamma"], "AI-B": ["a", "gamma"], "ABS": ["a", "b"],
                     "NEWS": ["a", "bin_strong_drop", "bin_drop", "bin_rise", "bin_strong_rise", "ret1", "ret4", "abs_ret1", "abs_ret1_x_income", "abs_ret1_x_balanced",
                              "abs_ret1_x_aggressive", "gain_x_ret1"]}
DIR_MODELS = {"QAI-E": "explicit", "QAI-B": "background"}


def design(f: Frame, name: str) -> np.ndarray:
    return np.column_stack([np.ones(len(f.n))] + BINOM_MODELS[name](f))


def fit_all(f: Frame) -> dict[str, Any]:
    """在 f（開發期擬合期）上擬合所有模型。回傳可序列化的參數；CONST 是合併交易率。"""
    off = logit_clip(f.p_cf)
    params: dict[str, Any] = {"CONST": float(f.k.sum() / f.n.sum())}
    for name in BINOM_MODELS:
        params[name] = [float(x) for x in fit_logit(design(f, name), f.k, f.n, off)]
    lc = np.log(f.q_cf)
    for name, w in DIR_MODELS.items():
        params[name] = float(fit_delta(lc, f.dlogq[w], f.Wm))
    return params


def predict_binom(f: Frame, params: dict[str, Any]) -> dict[str, np.ndarray]:
    off = logit_clip(f.p_cf)
    out = {"CONST": np.full(len(f.n), params["CONST"]), "CF": f.p_cf}
    for name in BINOM_MODELS:
        out[name] = expit(design(f, name) @ np.array(params[name]) + off)
    for key, w in (("RAW-E", "explicit"), ("RAW-B", "background")):  # 沒有 AI 值（所有質感都缺）的單位用沿用近期，不讓 NaN 汙染整段
        out[key] = np.clip(np.where(np.isnan(f.p_ai[w]), f.p_cf, f.p_ai[w]), P_FLOOR, 1 - P_FLOOR)
    return out


def predict_dir(f: Frame, params: dict[str, Any]) -> dict[str, np.ndarray]:
    lc = np.log(f.q_cf)
    out = {"QCF": f.q_cf}
    for name, w in DIR_MODELS.items():
        out[name] = q_model(lc, f.dlogq[w], params[name])
    for key, w in (("QRAW-E", "explicit"), ("QRAW-B", "background")):
        out[key] = np.where(np.isnan(f.q_ai[w]), f.q_cf, f.q_ai[w])
    return out


def week_losses(f: Frame, params: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """每個模型每週的損失合計：會不會動 (T,)；往哪邊 (T,)。"""
    T = len(f.ts)
    lb = {m: np.bincount(f.wk, weights=binom_loss(p, f.k, f.n), minlength=T) for m, p in predict_binom(f, params).items()}
    ld = {m: np.bincount(f.wk, weights=multi_loss(q, f.Wm), minlength=T) for m, q in predict_dir(f, params).items()}
    return lb, ld


# =============================================================================================
# 區間與判定（11.7）
# =============================================================================================

def block_indices(n_weeks: int, reps: int = BOOT_REPS, seed: int = BOOT_SEED, block: int = BLOCK) -> np.ndarray:
    """移動區塊 bootstrap 的週索引 (reps, n_weeks)：重疊區塊（不繞圈），起點在 0 到 n_weeks − block 均勻抽，抽 ceil(n_weeks / block) 個，截成 n_weeks 週。"""
    rng = np.random.default_rng(seed)
    nb = math.ceil(n_weeks / block)
    starts = rng.integers(0, n_weeks - block + 1, size=(reps, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n_weeks]


def improvement(loss_model: np.ndarray, loss_ref: np.ndarray, idx: np.ndarray | None = None) -> float | np.ndarray:
    """改善 % = 100 × (1 − 模型損失 ÷ 對照損失)。給 idx 時回傳每次重抽的值。損失是每週合計；平均列數在比值裡約掉。"""
    if idx is None:
        return float(100 * (1 - loss_model.sum() / loss_ref.sum()))
    return 100 * (1 - loss_model[idx].sum(1) / loss_ref[idx].sum(1))


def paired_improvement(loss_model: np.ndarray, loss_ref: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    d = improvement(loss_model, loss_ref, idx)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"improvement_pct": improvement(loss_model, loss_ref), "ci": [float(lo), float(hi)]}


def verdict_of(lo: float, hi: float) -> str:
    """區間全在 0 以上（下界 > 0）= 成功；全在 0 以下（上界 < 0）= 較差；否則未達門檻（γ 估成剛好 0 時區間是 [0, 0]，自然未達門檻）。"""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "無法判定"
    if lo > 0:
        return "成功"
    if hi < 0:
        return "較差"
    return "未達門檻"


# =============================================================================================
# react_v2：輸出驗證與 5 級轉換（11.5）
# =============================================================================================

def schema_v2() -> dict[str, Any]:
    shares = {"type": "object", "properties": {k: {"type": "number"} for k in V2_KEYS}, "required": list(V2_KEYS), "additionalProperties": False}
    props = {V2_WEEKS: {"type": "integer"}, "if_orders": shares, "reason": {"type": "string"}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def v2_to_levels(weeks: int, shares: np.ndarray) -> np.ndarray:
    """交易機率 = 週數 ÷ 1000；各級 = 交易機率 × 比例；不動 = 1 − 交易機率。順序：大幅減碼、小幅減碼、不動、小幅加碼、大幅加碼。"""
    pm = weeks / 1000.0
    return np.array([pm * shares[0], pm * shares[1], 1.0 - pm, pm * shares[2], pm * shares[3]])


def validate_v2(text: str) -> tuple[np.ndarray | None, str, str]:
    """回傳 (5 級機率或 None, 理由, 狀態)。無效：JSON 壞、欄位缺或型別錯（含非整數、布林）、週數不在 0 到 1000（range）、
    有負的比例（negative）、4 個比例的和與 1 差超過 0.02（sum）。通過者的比例除以和。"""
    try:
        obj = json.loads((text or "").strip())
    except ValueError:
        return None, "", "json"
    if not isinstance(obj, dict):
        return None, "", "schema"
    w = obj.get(V2_WEEKS)
    if isinstance(w, bool) or not isinstance(w, int):
        return None, "", "schema"
    reason = obj.get("reason") if isinstance(obj.get("reason"), str) else ""
    io = obj.get("if_orders")
    if not isinstance(io, dict):
        return None, reason, "schema"
    vals = []
    for k in V2_KEYS:
        v = io.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None, reason, "schema"
        vals.append(float(v))
    if not 0 <= w <= 1000:
        return None, reason, "range"
    s = np.array(vals)
    if (s < 0).any():
        return None, reason, "negative"
    tot = float(s.sum())
    if abs(tot - 1.0) > SUM_TOL:
        return None, reason, "sum"
    return v2_to_levels(w, s / tot), reason, "ok"


# =============================================================================================
# 呼叫：R1、R2（Haiku 直接呼叫）、R3（Sonnet Batch）
# =============================================================================================

def haiku_call(schema: dict[str, Any]) -> Callable[[Any], dict[str, Any]]:
    def call(prompt: Any) -> dict[str, Any]:
        import llm

        settings = replace(llm.get_settings(), anthropic_effort=EFFORT)
        t0 = time.time()
        try:
            r = llm.complete(list(prompt.system), prompt.user, provider="anthropic", model=MODEL_H, max_tokens=MAX_TOKENS, settings=settings, output_schema=schema)
        except llm.RefusalError:
            return {"text": "", "stop_reason": "refusal", "model": MODEL_H, "seconds": round(time.time() - t0, 2), "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}}
        if not r.model.startswith("claude-haiku-"):
            raise RuntimeError(f"回傳的模型不是 Haiku：{r.model}")
        return {"text": r.text, "stop_reason": r.stop_reason, "model": r.model, "seconds": round(time.time() - t0, 2),
                "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}}

    return call


def mock_call_v1(prompt: Any) -> dict[str, Any]:
    return na.mock_call(prompt)


def mock_call_v2(prompt: Any) -> dict[str, Any]:
    seed = int(hashlib.sha256(prompt.prompt_hash.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    obj = {V2_WEEKS: int(rng.integers(0, 120)), "if_orders": {k: round(float(v), 4) for k, v in zip(V2_KEYS, rng.dirichlet([1, 1, 1, 1]))}, "reason": "mock"}
    return {"text": json.dumps(obj), "stop_reason": "end_turn", "model": MODEL_H + "-mock", "seconds": 0.0, "usage": {"input": 700, "output": 900, "cache_read": 0, "cache_write": 0}}


def sonnet_cost(usage: dict[str, int]) -> float:
    """Batch 五折；快取寫入 1 小時 TTL（2 倍輸入價，保守，同 dose_response.call_cost）。"""
    p = PRICES_S
    return float((usage["input"] * p["input"] + usage["cache_read"] * p["cache_read"] + usage["cache_write"] * p["input"] * 2.0 + usage["output"] * p["output"]) / 1e6 * 0.5)


class Runner2(na.Runner):
    """步驟 1 的 Runner（續跑、無效重問一次、花費上限）加上可換的驗證函式與價格函式。"""

    def __init__(self, *a: Any, validate_fn: Callable[[str], tuple[Any, str, str]], cost_fn: Callable[[dict[str, int]], float] = na.cost_of, **kw: Any):
        super().__init__(*a, **kw)
        self.validate_fn, self.cost_fn = validate_fn, cost_fn

    def run_task(self, t: na.Task) -> None:  # 與 na.Runner.run_task 相同，只是驗證與價格可換
        while True:
            state, n_bad = self.store.state(t.key)
            if state == "done" or self.stop:
                return
            attempt = n_bad + 1
            if not self._reserve():
                return
            try:
                prompt = self.prompts[(t.agent, t.cond, t.msg)]
                try:
                    res = self.call_fn(prompt)
                except Exception as e:  # noqa: BLE001
                    with self.lock:
                        self.errors += 1
                        self.consec_errors += 1
                        if self.consec_errors >= 10:
                            self.stop, self.stop_reason = True, f"連續 10 次 API 錯誤，最後一個：{type(e).__name__}: {str(e)[:200]}"
                    self.store.add({"task": t.key, "stage": self.stage, "agent": t.agent, "cond": t.cond, "msg": t.msg, "rep": t.rep, "attempt": attempt, "kind": "error",
                                    "error": f"{type(e).__name__}: {str(e)[:300]}", "cost": 0.0, "prompt_hash": prompt.prompt_hash, "ts": time.time()})
                    return
                usage = res["usage"]
                cost = self.cost_fn(usage)
                p, reason, why = self.validate_fn(res["text"])
                if res["stop_reason"] in ("max_tokens", "refusal"):
                    p, why = None, res["stop_reason"]
                kind = "ok" if p is not None else "invalid"
                with self.lock:
                    self.consec_errors = 0
                    self.calls_made += 1
                    self.max_cost = max(self.max_cost, cost)
                    if self.calls_made >= 5:
                        self.worst = max(self.max_cost * 1.5, 0.0005)
                self.store.add({"task": t.key, "stage": self.stage, "agent": t.agent, "cond": t.cond, "msg": t.msg, "rep": t.rep, "attempt": attempt, "kind": kind, "why": why,
                                "probs": None if p is None else [float(x) for x in p], "reason": reason, "text": res["text"], "stop_reason": res["stop_reason"],
                                "usage": usage, "cost": cost, "seconds": res.get("seconds"), "model": res.get("model"), "prompt_hash": prompt.prompt_hash, "ts": time.time()})
            finally:
                self._release()
            if kind == "ok":
                return


def load_design() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ctx = na.load_context(STEP1_WORKDIR / na.CONTEXT_NAME)
    return na.load_agents(), na.build_design(ctx)


def render_week_prompts(agents: list[dict[str, Any]], stim: pd.DataFrame) -> dict[tuple[str, str, str], Any]:
    """R1：react_v1、I0（沒有資產、部位）、每位代理人、每個 t = 4..206 的消息。"""
    import llm

    prompt = llm.load_prompt("news_tiers/react_v1")
    out = {}
    for t in range(R1_T0, R1_T1 + 1):
        text = market_for_week(stim, t)
        for ag in agents:
            out[(ag["id"], "I0", week_key(t))] = prompt.render(risk=ag["risk_label"], persona=ag["persona"], assets=None, positions=None, market=text)
    return out


def render_msg_prompts(agents: list[dict[str, Any]], design_: dict[str, Any], fmt: str) -> dict[tuple[str, str, str], Any]:
    """R2、R3：react_v1 或 react_v2、I0、24 位、步驟 1 的 6 則消息。"""
    import llm

    prompt = llm.load_prompt(f"news_tiers/react_{fmt}")
    return {(ag["id"], "I0", m): prompt.render(risk=ag["risk_label"], persona=ag["persona"], assets=None, positions=None, market=design_["messages"][m]["text"])
            for ag in agents for m in FIXED_MSGS}


def tasks_r1(agents: list[dict[str, Any]]) -> list[na.Task]:
    return [na.Task(a["id"], "I0", week_key(t), 1) for t in range(R1_T0, R1_T1 + 1) for a in agents]


def tasks_msgs(agents: list[dict[str, Any]], reps: tuple[int, ...]) -> list[na.Task]:
    return [na.Task(a["id"], "I0", m, r) for a in agents for m in FIXED_MSGS for r in reps]


def pilot_pick(tasks: list[na.Task], n: int, seed: int) -> list[na.Task]:
    rng = np.random.default_rng(seed)
    return [tasks[i] for i in sorted(rng.choice(len(tasks), size=n, replace=False))]


def store_paths(workdir: Path) -> dict[str, Path]:
    return {"r1": workdir / "calls_r1.jsonl", "r2": workdir / "calls_r2.jsonl", "r3_v1": workdir / "calls_r3_v1.jsonl", "r3_v2": workdir / "calls_r3_v2.jsonl"}


def total_spent(workdir: Path) -> float:
    return float(sum(na.Store(p).spent() for p in store_paths(workdir).values() if p.exists()))


def run_sonnet(store: na.Store, tasks: list[na.Task], prompts: dict[tuple[str, str, str], Any], fmt: str, workdir: Path, stage: str, mock: bool, cap: float | None, log: Callable[[str], None] = print) -> None:
    """R3：Sonnet、medium、Batch。無效或失敗的重送一次（第 2 輪），之後記為缺漏。續跑：同一批請求內容相同就續取 batch，不重送。"""
    import llm

    schema = na.output_schema() if fmt == "v1" else schema_v2()
    validate = na.validate_output if fmt == "v1" else validate_v2
    settings = replace(llm.get_settings(), anthropic_effort=EFFORT)
    if not mock and not llm.use_batch(MODEL_S, settings):
        raise RuntimeError("Sonnet 沒有走 Batch（use_batch 為 False）：停下來")
    for rnd in (1, 2):
        todo = [t for t in tasks if store.state(t.key) == ("todo", rnd - 1)]
        if not todo:
            continue
        if cap is not None and store.spent() > cap:
            log(f"花費 {store.spent():.4f} 已超過上限 {cap}，停止")
            return
        items = {t.key.replace("|", "_"): (list(prompts[(t.agent, t.cond, t.msg)].system), prompts[(t.agent, t.cond, t.msg)].user) for t in todo}
        by_id = {t.key.replace("|", "_"): t for t in todo}
        assert all(len(k) <= 64 for k in items), "custom_id 超過 64 字元"
        log(f"R3 {fmt} 第 {rnd} 輪：送出 {len(items)} 個（Batch）")
        results: dict[str, Any] = {}
        failures: dict[str, str] = {}
        if mock:
            for cid, t in by_id.items():
                pr = prompts[(t.agent, t.cond, t.msg)]
                m = mock_call_v1(pr) if fmt == "v1" else mock_call_v2(pr)
                results[cid] = llm.LLMResult(text=m["text"], model=MODEL_S + "-mock", stop_reason="end_turn", input_tokens=m["usage"]["input"], output_tokens=m["usage"]["output"], cache_read_tokens=0, cache_write_tokens=0)
        else:
            try:
                results = llm.complete_many(items, provider="anthropic", model=MODEL_S, max_tokens=MAX_TOKENS, settings=settings, output_schema=schema,
                                            batch_state=workdir / f"batch_{stage}_{fmt}_round{rnd}.json")
            except llm.PartialFailure as e:
                results, failures = e.results, e.failures
        for cid, t in by_id.items():
            pr = prompts[(t.agent, t.cond, t.msg)]
            if cid in failures or cid not in results:
                store.add({"task": t.key, "stage": stage, "agent": t.agent, "cond": t.cond, "msg": t.msg, "rep": t.rep, "attempt": rnd, "kind": "invalid", "why": "batch_failure",
                           "probs": None, "reason": "", "text": "", "stop_reason": failures.get(cid, "missing")[:200], "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0},
                           "cost": 0.0, "model": MODEL_S, "prompt_hash": pr.prompt_hash, "ts": time.time()})
                continue
            r = results[cid]
            if not mock and not r.model.startswith("claude-sonnet-"):
                raise RuntimeError(f"回傳的模型不是 Sonnet：{r.model}")
            usage = {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}
            p, reason, why = validate(r.text)
            if r.stop_reason in ("max_tokens", "refusal"):
                p, why = None, r.stop_reason
            store.add({"task": t.key, "stage": stage, "agent": t.agent, "cond": t.cond, "msg": t.msg, "rep": t.rep, "attempt": rnd, "kind": "ok" if p is not None else "invalid", "why": why,
                       "probs": None if p is None else [float(x) for x in p], "reason": reason, "text": r.text, "stop_reason": r.stop_reason, "usage": usage, "cost": sonnet_cost(usage),
                       "seconds": None, "model": r.model, "prompt_hash": pr.prompt_hash, "ts": time.time()})
        log(f"  第 {rnd} 輪完成；累計花費 {store.spent():.4f} 美元")


# =============================================================================================
# 載入真人資料（約 40 秒）
# =============================================================================================

def load_real(log: Callable[[str], None]) -> dict[str, Any]:
    inp = nt.load_inputs(log)
    t_max, n_cid = inp["t_max"], inp["n_cid"]
    arr = nt.weekly_arrays(inp["trades"], n_cid, t_max + 2)
    pos_sum = nt.position_sums(inp["pos"], n_cid, t_max + 1)
    P = nt.build_population(inp, pos_sum)
    thr = json.loads(nt.OUT_JSON.read_text(encoding="utf-8"))["meta"]["thresholds"]
    return {"P": P, "arr": arr, "thr": thr, "inp": inp}


# =============================================================================================
# ceiling：11.3 的檢查（只讀開發期）與 11.10 的重算
# =============================================================================================

def dev_long_table(d: Dense, stim: pd.DataFrame) -> pd.DataFrame:
    """開發期的（週, 格）長表（只要 t ≥ 4、n > 0），欄位同 11.3 的暫存程式。"""
    assert d.t1 <= DEV_T_MAX, f"ceiling 只能用開發期（t ≤ {DEV_T_MAX}），表到 {d.t1}"
    rows = []
    for i in range(len(d.n)):
        t = d.t0 + i
        if t < R1_T0:
            continue
        for c in range(N_CELL):
            if d.n[i, c] > 0:
                rows.append((t, int(CELL_RISK[c]), int(CELL_GAIN[c]), float(d.n[i, c]), float(d.k[i, c]), float(stim["r1"].iloc[t]), float(stim["r4"].iloc[t]), int(stim["bin"].iloc[t])))
    g = pd.DataFrame(rows, columns=["t", "risk", "gl", "n", "trade", "ret1", "ret4", "bin"])
    g["cell"] = g["risk"] * 2 + g["gl"]
    return g


def _ceil_design(dd: pd.DataFrame, kind: str) -> np.ndarray:
    cols = [np.ones(len(dd))]
    cols += [(dd["cell"] == c).astype(float).to_numpy() for c in range(1, 8)]
    if kind in ("news", "recent_news"):
        cols += [(dd["bin"] == b).astype(float).to_numpy() for b in (0, 1, 3, 4)]
        cols += [dd["ret1"].to_numpy() * 10, dd["ret4"].to_numpy() * 10, np.abs(dd["ret1"].to_numpy()) * 10]
        cols += [(dd["risk"] == r).astype(float).to_numpy() * np.abs(dd["ret1"].to_numpy()) * 10 for r in (1, 2, 3)]
        cols += [(dd["gl"] == 1).astype(float).to_numpy() * dd["ret1"].to_numpy() * 10]
    return np.column_stack(cols)


def _ceil_fit(X: np.ndarray, k: np.ndarray, n: np.ndarray, off: np.ndarray, l2: float = CEIL_L2) -> np.ndarray:
    def f(b: np.ndarray) -> tuple[float, np.ndarray]:
        z = X @ b + off
        ll = k * np.logaddexp(0, -z) + (n - k) * np.logaddexp(0, z)
        return float(ll.sum() / n.sum() + l2 * (b[1:] @ b[1:])), X.T @ (n * expit(z) - k) / n.sum() + 2 * l2 * np.r_[0, b[1:]]

    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def _ceil_ll(p: np.ndarray, k: np.ndarray, n: np.ndarray) -> np.ndarray:
    return binom_loss(np.clip(p, 1e-9, 1 - 1e-9), k, n)


def ceiling_core(g: pd.DataFrame, log: Callable[[str], None] = print) -> dict[str, Any]:
    """11.3 的檢查，照暫存程式（ceiling.py）重現：留一週驗證、2018 與 2019 年 → 2020 上半年的遷移、週合計的變異拆解、逐個強跌／強漲週。
    暫存程式的小 L2 懲罰（1e-3）也照用，為了和 11.3 的數字可比；11.6 的模型不加。只讀開發期（t ≤ 128）。"""
    assert int(g["t"].max()) <= DEV_T_MAX, f"ceiling 只能用開發期（t ≤ {DEV_T_MAX}），收到 t = {int(g['t'].max())}"
    g = g[g["t"] >= R1_T0].reset_index(drop=True).copy()
    weeks = np.sort(g["t"].unique())
    piv_k = g.pivot(index="t", columns="cell", values="trade")
    piv_n = g.pivot(index="t", columns="cell", values="n")
    assert not piv_k.isna().any().any(), "有格在某週沒有人：稠密表和暫存程式的 pivot 會不同"
    rk, rn = piv_k.shift(1).rolling(4).sum(), piv_n.shift(1).rolling(4).sum()
    rec = ((rk + 1) / (rn + 2)).stack().rename("recent").reset_index()
    g = g.merge(rec, on=["t", "cell"], how="left")
    k, n = g["trade"].to_numpy(), g["n"].to_numpy()
    recent_ok = g["recent"].notna().to_numpy()
    pred: dict[str, np.ndarray] = {}
    for kind in ("const", "cell", "news", "recent_news"):
        p = np.full(len(g), np.nan)
        for w in weeks:
            tr = (g["t"] != w).to_numpy().copy()
            te = ~tr
            if kind == "recent_news":
                tr = tr & recent_ok
                if g["recent"][te].isna().any():
                    continue
            if kind == "const":
                p[te] = k[tr].sum() / n[tr].sum()
                continue
            X = _ceil_design(g, kind)
            off = logit(g["recent"].fillna(0.5).to_numpy()) if kind == "recent_news" else np.zeros(len(g))
            if kind == "recent_news":
                X = X[:, [0] + list(range(8, X.shape[1]))]
            b = _ceil_fit(X[tr], k[tr], n[tr], off[tr])
            p[te] = expit(X[te] @ b + off[te])
        pred[kind] = p
    pred["recent"] = g["recent"].to_numpy()
    yr = np.where(g["t"] < 52, 2018, np.where(g["t"] < 104, 2019, 2020))
    names = {"const": "const", "cell": "cell_only", "news": "news_only", "recent": "recent", "recent_news": "recent_plus_news"}
    scopes = {"all": recent_ok, "2018_2019": recent_ok & (yr < 2020), "2020_h1": recent_ok & (yr == 2020), "strong_drop": recent_ok & (g["bin"] == 0).to_numpy(), "flat": recent_ok & (g["bin"] == 2).to_numpy()}
    lowo: dict[str, Any] = {}
    for sc, mask in scopes.items():
        base = _ceil_ll(pred["const"][mask], k[mask], n[mask]).sum()
        lowo[sc] = {"n_weeks": int(len(np.unique(g["t"][mask]))), **{names[kk]: float(100 * (1 - _ceil_ll(v[mask], k[mask], n[mask]).sum() / base)) for kk, v in pred.items() if kk != "const"}}
    tr_m, te_m = (yr < 2020) & recent_ok, (yr == 2020) & recent_ok
    out_t: dict[str, np.ndarray] = {}
    for kind in ("cell", "news"):
        X = _ceil_design(g, kind)
        b = _ceil_fit(X[tr_m], k[tr_m], n[tr_m], np.zeros(int(tr_m.sum())))
        out_t[kind] = expit(X[te_m] @ b)
    out_t["const"] = np.full(int(te_m.sum()), k[tr_m].sum() / n[tr_m].sum())
    off = logit(g["recent"].to_numpy())
    X = _ceil_design(g, "recent_news")[:, [0] + list(range(8, 19))]
    b = _ceil_fit(X[tr_m], k[tr_m], n[tr_m], off[tr_m])
    out_t["recent_news"] = expit(X[te_m] @ b + off[te_m])
    out_t["recent"] = g["recent"].to_numpy()[te_m]
    base = _ceil_ll(out_t["const"], k[te_m], n[te_m]).sum()
    transfer = {names[kk]: float(100 * (1 - _ceil_ll(v, k[te_m], n[te_m]).sum() / base)) for kk, v in out_t.items() if kk != "const"}
    wk = g.groupby("t").agg(k=("trade", "sum"), n=("n", "sum"), bin=("bin", "first")).reset_index()
    wk["lz"] = logit(wk["k"] / wk["n"])
    wk["half"] = np.where(wk["t"] < 52, 0, np.where(wk["t"] < 78, 1, np.where(wk["t"] < 104, 2, 3)))

    def r2(groups: Any) -> float:
        m = wk.groupby(groups)["lz"].transform("mean")
        return float(1 - ((wk["lz"] - m) ** 2).sum() / ((wk["lz"] - wk["lz"].mean()) ** 2).sum())

    half_rate = {str(h): float(100 * d["k"].sum() / d["n"].sum()) for h, d in wk.groupby("half")}
    crash = []
    for w in sorted(g["t"][g["bin"].isin([0, 4]) & (g["t"] >= 8)].unique()):
        msk = (g["t"] == w).to_numpy()
        real = 100 * k[msk].sum() / n[msk].sum()
        e = {"t": int(w), "week_end": str(nt.week_end_date(int(w)).date()), "ret1_pct": float(100 * g["ret1"][msk].iloc[0]), "bin": nt.BIN_KEYS[int(g["bin"][msk].iloc[0])], "real_pct": float(real)}
        for kk, v in pred.items():
            if kk != "const":
                e[names[kk]] = float(100 * (v[msk] * n[msk]).sum() / n[msk].sum())
        e["real_multiple_vs_recent"] = float(real / e["recent"])
        crash.append(e)
    return {"unit": "每列平均 log loss，對開發期合併交易率（常數）的改善 %；風險等級與帳面賺賠都已知的 8 格，t = 8 到 128",
            "n_weeks_all": int(len(np.unique(g["t"][recent_ok]))), "lowo": lowo, "transfer_2018_19_to_2020h1": transfer,
            "variance_logit_weekly_rate": {"period_r2": r2("half"), "bin_r2": r2("bin"), "both_r2": r2(["half", "bin"]), "half_year_rates_pct": half_rate,
                                           "periods": "t < 52（2018）、52 到 77（2019 上）、78 到 103（2019 下）、104 以後（2020 上半年）"},
            "crash_weeks": crash, "note_l2": f"和暫存程式一樣，擬合時對非截距係數加 L2 = {CEIL_L2}（只用在這個重現；11.6 的模型不加懲罰）"}


def agg_gain_loss(Xa: np.ndarray, Xb: np.ndarray, tw: np.ndarray, rw: np.ndarray) -> dict[str, np.ndarray]:
    """步驟 1 E5 的帳面賺 − 賠減碼機率差。Xa、Xb：(重抽次數, 寫法 2, 風險 4, 質感 3, 5)（賺、賠）。
    每個風險等級內 3 種質感依 tw 加權；4 個風險等級依 rw（只分風險的真人列數）加權；both = 兩種寫法的加權分布先平均再相減。"""
    def pool(X: np.ndarray) -> np.ndarray:
        D = (X * tw[None, None, :, :, None]).sum(3) / tw.sum(1)[None, None, :, None]
        return (D * rw[None, None, :, None]).sum(2) / rw.sum()

    pa, pb = pool(Xa), pool(Xb)
    red = lambda p: p[..., 0] + p[..., 1]  # noqa: E731
    return {"explicit": red(pa[:, 0]) - red(pb[:, 0]), "background": red(pa[:, 1]) - red(pb[:, 1]), "both": red(pa.mean(1)) - red(pb.mean(1))}


def reread_step1(reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> dict[str, Any]:
    """11.10：步驟 1 的 M2 與 D1 帳面賺 − 賠減碼差（I2g − I2l）。點估計照 E5 的加權；區間：代理人固定，每個（代理人、消息）從 2 次重複中抽 1 次（賺、賠共用），2,000 次，種子 0。"""
    agents, design_ = load_design()
    ctx = na.load_context(STEP1_WORKDIR / na.CONTEXT_NAME)
    store = na.Store(STEP1_WORKDIR / na.STORE_NAME)
    real_json = json.loads(nt.OUT_JSON.read_text(encoding="utf-8"))
    real = na.Real(real_json)
    R, _ = na.build_arrays(store.rows, agents)  # [寫法, 風險, 質感, 條件, 消息, 重複, 5]
    assert not np.isnan(R).any(), "步驟 1 的回應有缺漏：這個重抽假設 2 次重複都在"
    tw = np.array([ctx["texture"][nt.RISK_KEYS[i]]["weights"] for i in range(4)])
    e5 = json.loads(AGENTS_JSON.read_text(encoding="utf-8"))["e5"]["gain_minus_loss"]["I2g-I2l"]
    ia, ib = na.CONDS.index("I2g"), na.CONDS.index("I2l")
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"method": f"點估計 = 步驟 1 E5 的加權（2 次重複的平均）；區間 = 重抽 {reps} 次（種子 {seed}），代理人固定，每個（代理人、消息）從 2 次重複中抽 1 次（賺、賠條件共用），95% 百分位；另附兩種其他抽法",
                           "messages": {}}
    for m in ("M2", "D1"):
        mi = na.MSGS.index(m)
        bk = na.MSG_BIN_KEY[m]
        rw = np.array([x["rows"] for x in real.group("risk", bk)], float)
        Ra = R[:, :, :, ia, mi]  # (2, 4, 3, rep 2, 5)
        Rb = R[:, :, :, ib, mi]
        point = agg_gain_loss(((Ra[..., 0, :] + Ra[..., 1, :]) / 2)[None], ((Rb[..., 0, :] + Rb[..., 1, :]) / 2)[None], tw, rw)
        for kk, key in (("explicit", "explicit"), ("background", "background"), ("both", "both")):
            assert abs(float(point[kk][0]) - e5[m][key]["reduce_gap"]) < 1e-6, f"{m} {kk}：重算 {point[kk][0]} 和步驟 1 的 {e5[m][key]['reduce_gap']} 不同"
        # 三種重抽方式（登錄只寫「2 次重複中抽」）：
        #   paired_one（採用）：每個（代理人、消息）抽 1 次重複（0 或 1），賺、賠兩個條件共用；重現登錄的約 [−0.69, +0.31]
        #   indep_one：每個（代理人、條件、消息）各自抽 1 次
        #   mean_two：每個（代理人、條件、消息）抽 2 次取平均（n = 2 的 bootstrap，標準差只有真正標準誤的 1/√2，區間偏窄）
        pick = lambda R_, c: np.where(c[..., None] == 0, R_[None, ..., 0, :], R_[None, ..., 1, :])  # noqa: E731
        c0 = rng.integers(0, 2, size=(reps,) + Ra.shape[:3])
        draws = {"paired_one": agg_gain_loss(pick(Ra, c0), pick(Rb, c0), tw, rw)}
        draws["indep_one"] = agg_gain_loss(pick(Ra, rng.integers(0, 2, size=(reps,) + Ra.shape[:3])), pick(Rb, rng.integers(0, 2, size=(reps,) + Rb.shape[:3])), tw, rw)
        c1a, c1b = rng.binomial(2, 0.5, size=(reps,) + Ra.shape[:3]), rng.binomial(2, 0.5, size=(reps,) + Rb.shape[:3])
        Xa = (c1a[..., None] * Ra[None, ..., 0, :] + (2 - c1a)[..., None] * Ra[None, ..., 1, :]) / 2
        Xb = (c1b[..., None] * Rb[None, ..., 0, :] + (2 - c1b)[..., None] * Rb[None, ..., 1, :]) / 2
        draws["mean_two"] = agg_gain_loss(Xa, Xb, tw, rw)
        dr = draws["paired_one"]
        ent: dict[str, Any] = {"real_d4_reduce_gap_pp": float(100 * real.d4_gap("gain_minus_loss", bk, "sell_share"))}
        for kk in ("explicit", "background", "both"):
            lo, hi = np.percentile(dr[kk], [2.5, 97.5])
            ent[kk] = {"reduce_gap_pp": float(100 * point[kk][0]), "ci_pp": [float(100 * lo), float(100 * hi)], "ci_contains_real": bool(100 * lo <= ent["real_d4_reduce_gap_pp"] <= 100 * hi),
                       "ci_pp_other_schemes": {sc: [float(100 * x) for x in np.percentile(d_[kk], [2.5, 97.5])] for sc, d_ in draws.items() if sc != "paired_one"}}
        out["messages"][m] = ent
    # 真人：D1、D2 那週有交易時加碼的比例（步驟 0 的逐週表；主要母體全部列）
    wk = {w["week_end"]: w for w in real_json["dev"]["d2"]["weeks"]}
    adds = {}
    for name, d in (("D1", "2020-03-01"), ("D2", "2020-06-14")):
        w = wk[d]
        adds[name] = {"week_end": d, "buy_share": w["buy_share"], "sell_share": w["sell_share"], "trade_rate": w["trade_rate"], "add_share_of_trades": float(w["buy_share"] / (w["buy_share"] + w["sell_share"]))}
    out["real_add_share_by_week"] = adds
    out["step1_agent_add_share_i0"] = {m: {w: json.loads(AGENTS_JSON.read_text(encoding="utf-8"))["e5"]["direction"]["I0"][m][w]["add_share_weighted"] for w in ("explicit", "background", "both")} for m in ("D1", "D2")}
    return out


def clean(x: Any) -> Any:
    """遞迴把 numpy 型別轉成原生型別、非有限的浮點數轉成 None（JSON 不收 NaN）。"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def update_json(path: Path, new: dict[str, Any]) -> None:
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cur.update(clean(new))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_ceiling(a: argparse.Namespace) -> None:
    t_start = time.time()
    log = lambda s: print(f"[{time.time() - t_start:6.1f}s] {s}", flush=True)  # noqa: E731
    stim = load_stimulus()
    R = load_real(log)
    d, allw = real_table(R["P"], R["arr"], R["thr"], 0, DEV_T_MAX)  # 只到 128；t_hi 超過會丟 TestLocked
    real_json = json.loads(nt.OUT_JSON.read_text(encoding="utf-8"))
    chk = check_against_step0(d, allw, real_json)
    log(f"和步驟 0 的逐週表對帳：{chk}")
    g = dev_long_table(d, stim)
    log(f"開發期長表：{len(g)} 列、週 {int(g['t'].min())} 到 {int(g['t'].max())}")
    core = ceiling_core(g, log)
    core["alignment_with_step0"] = chk
    core["ret4_source"] = "面板的 idx_ret_4w（暫存程式用 1 週報酬的連乘；兩者差 < 1e-6）"
    log("11.10 重算")
    core10 = reread_step1()
    update_json(a.out, {"ceiling": core, "step1_rereading": core10})
    print(json.dumps({"lowo": core["lowo"], "transfer": core["transfer_2018_19_to_2020h1"], "variance": core["variance_logit_weekly_rate"], "step1_rereading": core10}, ensure_ascii=False, indent=1))
    log(f"已寫 {a.out}")


# =============================================================================================
# plan、pilot、run
# =============================================================================================

def _setup_calls(workdir: Path, mock: bool) -> dict[str, Any]:
    agents, design_ = load_design()
    stim = load_stimulus()
    prompts = {"r1": render_week_prompts(agents, stim), "r2": render_msg_prompts(agents, design_, "v2"), "r3_v1": render_msg_prompts(agents, design_, "v1"),
               "r3_v2": render_msg_prompts(agents, design_, "v2")}
    paths = store_paths(workdir)
    stores = {k: na.Store(p) for k, p in paths.items()}
    tasks = {"r1": tasks_r1(agents), "r2": tasks_msgs(agents, (1, 2)), "r3_v1": tasks_msgs(agents, (1,)), "r3_v2": tasks_msgs(agents, (1,))}
    return {"agents": agents, "design": design_, "stim": stim, "prompts": prompts, "stores": stores, "tasks": tasks}


def cmd_plan(a: argparse.Namespace) -> None:
    s = _setup_calls(a.workdir, False)
    assert len(s["tasks"]["r1"]) == 4872 and len(s["tasks"]["r2"]) == 288 and len(s["tasks"]["r3_v1"]) == 144 and len(s["tasks"]["r3_v2"]) == 144
    # 對齊：R1 在 6 則消息所在的週，提示和步驟 1 的 I0 提示逐字相同（雜湊）
    st1 = na.Store(STEP1_WORKDIR / na.STORE_NAME)
    h1 = {(r["agent"], r["msg"]): r["prompt_hash"] for r in st1.rows if r["cond"] == "I0" and r["rep"] == 1 and r["kind"] != "error"}
    match = tot = 0
    for m in FIXED_MSGS:
        t = s["design"]["messages"][m]["t"]
        for ag in s["agents"]:
            tot += 1
            match += int(s["prompts"]["r1"][(ag["id"], "I0", week_key(t))].prompt_hash == h1[(ag["id"], m)])
    print(f"R1 在 6 則消息的週，提示雜湊和步驟 1 的 I0 相同：{match}/{tot}")
    print(f"R1 {len(s['tasks']['r1']):,}、R2 {len(s['tasks']['r2'])}、R3 v1 {len(s['tasks']['r3_v1'])}、R3 v2 {len(s['tasks']['r3_v2'])}（Batch）")
    ex = s["prompts"]["r2"][("balanced_occasional_explicit", "I0", "D1")]
    print("\nreact_v2 範例提示（平衡 × 偶爾 × 明寫，D1）：\n----\n" + ex.user + "\n----")
    est = {"r1": len(s["tasks"]["r1"]) * 0.00009, "r2": 288 * 0.0002, "r3": 288 * 0.0018}
    print(f"登錄前的估計（11.13）：R1 約 {est['r1']:.2f}、R2 約 {est['r2']:.2f}、R3 約 {est['r3']:.2f} 美元；上限 {HARD_CAP}")
    plan = {"n_r1": len(s["tasks"]["r1"]), "n_r2": len(s["tasks"]["r2"]), "n_r3": 288, "r1_prompt_hash_match_step1": f"{match}/{tot}",
            "prompt_hashes_sha256": {k: hashlib.sha256("".join(sorted(p.prompt_hash for p in v.values())).encode()).hexdigest() for k, v in s["prompts"].items()}}
    a.workdir.mkdir(parents=True, exist_ok=True)
    (a.workdir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")


PILOT_N = {"r1": 12, "r2": 12, "r3": 12}


def pilot_tasks_all(s: dict[str, Any]) -> dict[str, list[na.Task]]:
    r3 = pilot_pick(s["tasks"]["r3_v1"], 6, 1)
    r3b = pilot_pick(s["tasks"]["r3_v2"], 6, 2)
    return {"r1": pilot_pick(s["tasks"]["r1"], PILOT_N["r1"], 0), "r2": pilot_pick(s["tasks"]["r2"], PILOT_N["r2"], 0), "r3_v1": r3, "r3_v2": r3b}


def stage_report(store: na.Store, tasks: list[na.Task]) -> dict[str, Any]:
    keys = {t.key for t in tasks}
    rows = [r for r in store.rows if r["task"] in keys and r["kind"] != "error"]
    cost = float(sum(r["cost"] for r in rows))
    return {"tasks": len(tasks), "attempts": len(rows), "cost_usd": cost, "cost_per_task": cost / max(len(tasks), 1), "invalid": sum(1 for r in rows if r["kind"] == "invalid"),
            "mean_output_tokens": float(np.mean([r["usage"]["output"] for r in rows])) if rows else 0.0, "max_call_cost": max((r["cost"] for r in rows), default=0.0)}


def extrapolate(rep: dict[str, dict[str, Any]], s: dict[str, Any]) -> dict[str, Any]:
    n_full = {"r1": len(s["tasks"]["r1"]), "r2": len(s["tasks"]["r2"]), "r3_v1": len(s["tasks"]["r3_v1"]), "r3_v2": len(s["tasks"]["r3_v2"])}
    per = {k: rep[k]["cost_per_task"] for k in n_full}
    est = {k: per[k] * n_full[k] for k in n_full}
    total = sum(est.values())
    return {"estimate_by_stage_usd": est, "estimate_total_usd": total, "with_margin_usd": total * EXTRAPOLATION_MARGIN, "cap_usd": HARD_CAP, "over_cap": total * EXTRAPOLATION_MARGIN > HARD_CAP}


def cmd_pilot(a: argparse.Namespace) -> None:
    s = _setup_calls(a.workdir, a.mock)
    pt = pilot_tasks_all(s)
    print("試跑：" + "、".join(f"{k} {len(v)} 次" for k, v in pt.items()) + f"；已花 {total_spent(a.workdir):.4f} 美元")
    if not a.execute:
        print("沒有 --execute：不呼叫 API。")
        return
    cap = min(a.spend_cap or HARD_CAP, HARD_CAP)
    c1, c2 = (mock_call_v1, mock_call_v2) if a.mock else (haiku_call(na.output_schema()), haiku_call(schema_v2()))
    Runner2(s["stores"]["r1"], s["prompts"]["r1"], c1, cap=cap, workers=a.workers, stage="pilot", validate_fn=na.validate_output).run(pt["r1"])
    Runner2(s["stores"]["r2"], s["prompts"]["r2"], c2, cap=cap, workers=a.workers, stage="pilot", validate_fn=validate_v2).run(pt["r2"])
    run_sonnet(s["stores"]["r3_v1"], pt["r3_v1"], s["prompts"]["r3_v1"], "v1", a.workdir, "pilot", a.mock, cap)
    run_sonnet(s["stores"]["r3_v2"], pt["r3_v2"], s["prompts"]["r3_v2"], "v2", a.workdir, "pilot", a.mock, cap)
    rep = {k: stage_report(s["stores"][k], pt[k]) for k in pt}
    ex = extrapolate(rep, s)
    out = {"pilot": rep, "extrapolation": ex}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (a.workdir / "pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"推算全跑（含 × {EXTRAPOLATION_MARGIN}）：{ex['with_margin_usd']:.3f} 美元；上限 {HARD_CAP}" + ("；超過上限，停下來" if ex["over_cap"] else ""))


def cmd_run(a: argparse.Namespace) -> None:
    cap = a.spend_cap if a.spend_cap is not None else HARD_CAP
    if cap > HARD_CAP:
        raise SystemExit(f"--spend-cap {cap} 高過登錄的上限 {HARD_CAP}（只能調低）")
    s = _setup_calls(a.workdir, a.mock)
    pilot_path = a.workdir / "pilot.json"
    if not a.mock:
        if not pilot_path.exists():
            raise SystemExit("還沒有試跑；先執行 pilot --execute")
        ex = json.loads(pilot_path.read_text(encoding="utf-8"))["extrapolation"]
        print(f"試跑推算全跑（含 × {EXTRAPOLATION_MARGIN}）：{ex['with_margin_usd']:.3f} 美元；上限 {HARD_CAP}")
        if ex["over_cap"]:
            raise SystemExit("推算超過上限：停下來，不跑（11.13）")
    only = set(a.only.split(","))
    spent_other = total_spent(a.workdir)
    print(f"已花 {spent_other:.4f} 美元（所有帳本）；上限 {cap}；這次跑：{sorted(only)}")
    if not a.execute:
        for k in ("r1", "r2", "r3_v1", "r3_v2"):
            todo = [t for t in s["tasks"][k] if s["stores"][k].state(t.key)[0] == "todo"]
            print(f"  {k}: 待跑 {len(todo)} / {len(s['tasks'][k])}")
        print("沒有 --execute：不呼叫 API。")
        return
    c1, c2 = (mock_call_v1, mock_call_v2) if a.mock else (haiku_call(na.output_schema()), haiku_call(schema_v2()))
    worst = lambda k: max(json.loads(pilot_path.read_text(encoding="utf-8"))["pilot"][k]["max_call_cost"] * 1.5, 0.0005) if pilot_path.exists() else na.INITIAL_WORST_COST  # noqa: E731
    if "r2" in only:
        Runner2(s["stores"]["r2"], s["prompts"]["r2"], c2, cap=cap - (total_spent(a.workdir) - s["stores"]["r2"].spent()), workers=a.workers, stage="run",
                validate_fn=validate_v2, worst_cost=worst("r2")).run(s["tasks"]["r2"])
    if "r1" in only:
        Runner2(s["stores"]["r1"], s["prompts"]["r1"], c1, cap=cap - (total_spent(a.workdir) - s["stores"]["r1"].spent()), workers=a.workers, stage="run",
                validate_fn=na.validate_output, worst_cost=worst("r1")).run(s["tasks"]["r1"])
    if "r3" in only:
        for fmt in ("v1", "v2"):
            st = s["stores"][f"r3_{fmt}"]
            run_sonnet(st, s["tasks"][f"r3_{fmt}"], s["prompts"][f"r3_{fmt}"], fmt, a.workdir, "run", a.mock, cap - (total_spent(a.workdir) - st.spent()))
    for k in ("r1", "r2", "r3_v1", "r3_v2"):
        cs = na.call_summary(s["stores"][k].rows, s["tasks"][k])
        print(k, json.dumps({x: cs[x] for x in ("tasks_expected", "tasks_ok", "tasks_missing", "tasks_first_attempt_invalid", "api_error_attempts", "cost_usd")}, ensure_ascii=False))


# =============================================================================================
# analyze
# =============================================================================================

def r1_complete(store: na.Store, tasks: list[na.Task]) -> tuple[bool, int]:
    todo = [t for t in tasks if store.state(t.key)[0] == "todo"]
    return len(todo) == 0, len(todo)


def per_bin_block(f: Frame, lb: dict[str, np.ndarray], params: dict[str, Any]) -> dict[str, Any]:
    """測試期分刺激級：每級的週數、列數、各模型每列損失與對 CF+a 的改善 %（只列數字）。"""
    T = len(f.ts)
    wk_bin = np.array([int(f.bin[np.where(f.wk == i)[0][0]]) for i in range(T)])
    wk_rows = np.bincount(f.wk, weights=f.n, minlength=T)
    out = {}
    for b, bk in enumerate(nt.BIN_KEYS):
        sel = wk_bin == b
        if not sel.any():
            continue
        rows = float(wk_rows[sel].sum())
        ent: dict[str, Any] = {"n_weeks": int(sel.sum()), "rows": int(rows), "loss_per_row": {m: float(v[sel].sum() / rows) for m, v in lb.items()},
                               "improvement_vs_cf_plus_a_pct": {m: float(100 * (1 - v[sel].sum() / lb["CF+a"][sel].sum())) for m, v in lb.items()}}
        out[bk] = ent
    return out


def models_vs_refs(lb: dict[str, np.ndarray], idx: np.ndarray | None) -> dict[str, Any]:
    """每個模型對 CF、對 CONST、對 CF+a 的改善 %（有 idx 時帶區間）。"""
    out = {}
    for m, v in lb.items():
        e: dict[str, Any] = {}
        for ref in ("CF", "CONST", "CF+a"):
            if m == ref or ref not in lb:
                continue
            e[f"vs_{ref}"] = paired_improvement(v, lb[ref], idx) if idx is not None else {"improvement_pct": improvement(v, lb[ref])}
        out[m] = e
    return out


def stage_a(real_dev: Dense, stim: pd.DataFrame, ai: AI, fit_hi: int) -> tuple[dict[str, Any], Frame]:
    ts_fit = np.arange(FIT_T0, fit_hi + 1)
    f = make_frame(real_dev, ts_fit, stim, ai)
    return fit_all(f), f


def crash_multipliers(d: Dense, stim: pd.DataFrame, ai: AI, t_hi: int) -> dict[str, Any]:
    """11.9：開發期的強跌、強漲週：真人倍數 = 該週 8 格合計交易率 ÷ 沿用近期（8 格依列數合計）；AI 倍數 = m_AI，4 個風險等級依列數加權。"""
    rows = []
    for t in range(FIT_T0, t_hi + 1):
        b = int(stim["bin"].iloc[t])
        if b not in (0, 4):
            continue
        i = t - d.t0
        p_cf, _ = carry_forward(d, np.array([t]))
        n, k = d.n[i], d.k[i]
        real_rate, cf_rate = float(k.sum() / n.sum()), float((n * p_cf[0]).sum() / n.sum())
        rn = np.array([n[2 * r] + n[2 * r + 1] for r in range(4)])
        e = {"t": t, "week_end": str(nt.week_end_date(t).date()), "ret1_pct": float(100 * stim["r1"].iloc[t]), "bin": nt.BIN_KEYS[b], "real_rate_pct": 100 * real_rate,
             "recent_rate_pct": 100 * cf_rate, "real_multiple": real_rate / cf_rate}
        for wi, w in enumerate(na.WORDINGS):
            m = np.exp(ai.logm[wi][:, t])
            e[f"ai_multiple_{w}"] = float((m * rn).sum() / rn.sum())
        rows.append(e)
    return {"weeks": rows}


def summarize_crash(c: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for bk in ("strong_drop", "strong_rise"):
        ws = [w for w in c["weeks"] if w["bin"] == bk]
        if ws:
            out[bk] = {"n_weeks": len(ws), **{key: {"min": float(min(w[key] for w in ws)), "median": float(np.median([w[key] for w in ws])), "max": float(max(w[key] for w in ws))}
                                              for key in ("real_multiple", "ai_multiple_explicit", "ai_multiple_background")}}
    return out


def score_test(d_all: Dense, stim: pd.DataFrame, ai: AI, params: dict[str, Any], test_lo: int, test_hi: int) -> dict[str, Any]:
    ts = np.arange(test_lo, test_hi + 1)
    f = make_frame(d_all, ts, stim, ai)
    lb, ld = week_losses(f, params)
    idx = block_indices(len(ts))
    n_rows = float(f.n.sum())
    n_trade = float(f.k.sum())
    res: dict[str, Any] = {"n_weeks": int(len(ts)), "rows": int(n_rows), "trade_rows": int(n_trade), "weeks": [int(ts[0]), int(ts[-1])],
                           "binom": models_vs_refs(lb, idx), "loss_per_row": {m: float(v.sum() / n_rows) for m, v in lb.items()},
                           "dir_loss_per_trade_row": {m: float(v.sum() / n_trade) for m, v in ld.items()}}
    dirs = {}
    for m, v in ld.items():
        if m == "QCF":
            continue
        dirs[m] = {"vs_QCF": paired_improvement(v, ld["QCF"], idx)}
    res["dir"] = dirs
    v = {"V3": ("AI-E", "CF+a"), "V3b": ("AI-B", "CF+a"), "V4": ("AI-E", "ABS")}
    verdicts: dict[str, Any] = {}
    for name, (m, ref) in v.items():
        r = paired_improvement(lb[m], lb[ref], idx)
        verdicts[name] = {"model": m, "reference": ref, **r, "verdict": verdict_of(*r["ci"])}
    r5 = dirs["QAI-E"]["vs_QCF"]
    verdicts["V5"] = {"model": "QAI-E", "reference": "QCF", **r5, "verdict": verdict_of(*r5["ci"])}
    res["verdicts"] = verdicts
    res["by_bin"] = per_bin_block(f, lb, params)
    return res


def dev_in_sample(d: Dense, stim: pd.DataFrame, ai: AI, params: dict[str, Any], lo: int, hi: int) -> dict[str, Any]:
    f = make_frame(d, np.arange(lo, hi + 1), stim, ai)
    lb, ld = week_losses(f, params)
    n_rows, n_trade = float(f.n.sum()), float(f.k.sum())
    return {"n_weeks": hi - lo + 1, "rows": int(n_rows), "trade_rows": int(n_trade), "binom": models_vs_refs(lb, None), "loss_per_row": {m: float(v.sum() / n_rows) for m, v in lb.items()},
            "dir_loss_per_trade_row": {m: float(v.sum() / n_trade) for m, v in ld.items()},
            "dir": {m: {"vs_QCF": {"improvement_pct": improvement(v, ld["QCF"])}} for m, v in ld.items() if m != "QCF"}}


def summarize_calls(stores: dict[str, na.Store], tasks: dict[str, list[na.Task]]) -> dict[str, Any]:
    out = {}
    for k in ("r1", "r2", "r3_v1", "r3_v2"):
        cs = na.call_summary(stores[k].rows, tasks[k])
        out[k] = cs
    out["total_cost_usd"] = round(sum(v["cost_usd"] for v in out.values()), 4)
    return out


def cmd_formats(a: argparse.Namespace) -> None:
    """只重算 R2、R3 的格式描述（V6 與 Sonnet；不讀真人資料、不碰測試期），寫進結果檔的 format_and_model。"""
    s = _setup_calls(a.workdir, False)
    tw = np.array([json.loads(AGENTS_JSON.read_text(encoding="utf-8"))["e5"]["weights"]["texture_by_risk"][r] for r in nt.RISK_KEYS])
    update_json(a.out, {"format_and_model": format_block(s, json.loads(nt.OUT_JSON.read_text(encoding="utf-8")), tw)})
    print(f"已更新 {a.out} 的 format_and_model")


def cmd_analyze(a: argparse.Namespace) -> None:
    t_start = time.time()
    log = lambda s: print(f"[{time.time() - t_start:6.1f}s] {s}", flush=True)  # noqa: E731
    rehearsal = a.rehearsal
    if a.mock and not rehearsal:
        raise SystemExit("--mock 只能配 --rehearsal：不能拿替身的 AI 值去算測試期")
    s = _setup_calls(a.workdir, a.mock)
    stim = s["stim"]
    ok, n_todo = r1_complete(s["stores"]["r1"], s["tasks"]["r1"])
    if not ok and not rehearsal:
        raise SystemExit(f"R1 還有 {n_todo} 個沒完成：測試期的真人結果要在 R1 全部完成之後才算")
    if not ok:
        log(f"（預演）R1 還有 {n_todo} 個沒完成，缺漏的當作沒有 AI 值")
    ag_json = json.loads(AGENTS_JSON.read_text(encoding="utf-8"))
    tw_d = ag_json["e5"]["weights"]["texture_by_risk"]
    tw = np.array([tw_d[r] for r in nt.RISK_KEYS])
    X = build_week_array(s["stores"]["r1"].rows, s["agents"], R1_T1 + 1)
    ai = ai_values(X, tw)
    log(f"AI 值：沒有 p_AI 的（寫法, 風險, 週）{ai.n_missing_p}、沒有乘數的 {ai.n_missing_m}、p_AI 碰到下限 {ai.n_floor_p}、q_AI 分量碰到下限 {ai.n_floor_q}")
    R = load_real(log)
    fit_hi = a.fit_hi if rehearsal else DEV_T_MAX
    test_lo, test_hi = (a.test_lo, DEV_T_MAX) if rehearsal else (TEST_T0, TEST_T1)
    real_json = json.loads(nt.OUT_JSON.read_text(encoding="utf-8"))
    # ---- 階段 A：只有開發期 ----
    d_dev, allw = real_table(R["P"], R["arr"], R["thr"], 0, DEV_T_MAX)
    chk = check_against_step0(d_dev, allw, real_json)
    log(f"階段 A：和步驟 0 對帳 {chk}")
    d_fit = Dense(d_dev.t0, d_dev.n[: fit_hi + 1], d_dev.k[: fit_hi + 1], d_dev.W[: fit_hi + 1])  # 擬合只看 t ≤ fit_hi
    params, f_fit = stage_a(d_fit, stim, ai, fit_hi)
    log("擬合完成：" + json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) and len(v) <= 3 else v) for k, v in params.items() if k != "NEWS"}, ensure_ascii=False))
    dev_res = dev_in_sample(d_fit, stim, ai, params, FIT_T0, fit_hi)
    crash = crash_multipliers(d_dev, stim, ai, DEV_T_MAX)
    frozen = {"params": params, "fit_weeks": [FIT_T0, fit_hi], "formulas": "docs/news-tiers.md 11.6", "r1_digest": hashlib.sha256("".join(sorted(f"{r['task']}:{r['prompt_hash']}:{r.get('probs')}" for r in s["stores"]["r1"].rows if r["kind"] == "ok")).encode()).hexdigest(),
              "rehearsal": rehearsal}
    fz_text = json.dumps(frozen, ensure_ascii=False, indent=1)
    a.workdir.mkdir(parents=True, exist_ok=True)
    a.frozen.write_text(fz_text, encoding="utf-8")
    fz_sha = hashlib.sha256(fz_text.encode()).hexdigest()
    log(f"參數已鎖：{a.frozen}（sha256 {fz_sha[:16]}…）")
    # ---- 階段 B：現在才讀測試期的真人結果 ----
    assert a.frozen.exists() and hashlib.sha256(a.frozen.read_text(encoding="utf-8").encode()).hexdigest() == fz_sha
    if rehearsal:
        d_all = d_dev  # 預演：「測試」是開發期的 test_lo 到 128；沒有碰測試期
    else:
        d_rest, _ = real_table(R["P"], R["arr"], R["thr"], DEV_T_MAX + 1, TEST_T1, unlocked=True)
        d_all = concat_dense(d_dev, d_rest)
        assert np.array_equal(d_all.n[: DEV_T_MAX + 1], d_dev.n)
    test_res = score_test(d_all, stim, ai, params, test_lo, test_hi)
    out = {"meta": {"spec": "docs/news-tiers.md 第 11 節（步驟 2）", "rehearsal": rehearsal, "fit_weeks": [FIT_T0, fit_hi], "test_weeks": [test_lo, test_hi], "straddle_week": STRADDLE_T,
                    "bootstrap": {"unit": "週", "scheme": "移動區塊（重疊、不繞圈）", "block": BLOCK, "reps": BOOT_REPS, "seed": BOOT_SEED, "ci": "95% 百分位"},
                    "thresholds": R["thr"], "q_floor": Q_FLOOR, "p_floor": M_FLOOR, "frozen_sha256": fz_sha, "alignment_with_step0": chk,
                    "ai_counts": {"missing_p": ai.n_missing_p, "missing_m": ai.n_missing_m, "p_at_floor": ai.n_floor_p, "q_components_at_floor": ai.n_floor_q},
                    "note": "只有彙總，沒有客戶 ID"},
           "calls": summarize_calls(s["stores"], s["tasks"]), "params": params, "param_names": BINOM_PARAM_NAMES, "dev": dev_res, "test": test_res, "verdicts": test_res["verdicts"],
           "crash": {**crash, "summary": summarize_crash(crash)}, "format_and_model": format_block(s, real_json, tw)}
    target = a.out if not rehearsal else a.workdir / "rehearsal.json"
    update_json(target, out)
    log(f"已寫 {target}")
    print(json.dumps({"params": {k: v for k, v in params.items() if k != "NEWS"}, "verdicts": test_res["verdicts"]}, ensure_ascii=False, indent=1))


# =============================================================================================
# V6 與 R2、R3 的描述（11.8）
# =============================================================================================

def build_msg_array(rows: list[dict[str, Any]], agents: list[dict[str, Any]], n_rep: int) -> np.ndarray:
    """回應 → R[寫法, 風險, 質感, 消息, 重複, 5]（缺漏 NaN）。"""
    idx = {a["id"]: (na.WORDINGS.index(a["wording"]), na.RISKS.index(a["risk"]), na.TEXTURES.index(a["texture"])) for a in agents}
    R = np.full((2, 4, 3, len(FIXED_MSGS), n_rep, 5), np.nan)
    for r in rows:
        if r["kind"] == "ok" and r["cond"] == "I0":
            w, ri, ti = idx[r["agent"]]
            R[w, ri, ti, FIXED_MSGS.index(r["msg"]), r["rep"] - 1] = r["probs"]
    return R


def _nmean(a: np.ndarray, axis: Any = None) -> Any:
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=axis)


def format_summary(R: np.ndarray, tw: np.ndarray, real: na.Real, raw_rows: list[dict[str, Any]] | None = None, fmt: str = "v2") -> dict[str, Any]:
    """R[寫法, 風險, 質感, 消息, 重複, 5] → 11.8 的描述：M2 加權交易率、0 週代理人的 M2 交易機率、6 則消息最低、有 0 的比例、D1÷M2、D1 與 D2 加碼比例、V1 規則。"""
    X = _nmean(R, axis=4)  # (2,4,3,6,5)
    out: dict[str, Any] = {"n_responses": int((~np.isnan(R[..., 0])).sum())}
    mi = {m: i for i, m in enumerate(FIXED_MSGS)}
    per_w: dict[str, Any] = {}
    for wi, w in enumerate(na.WORDINGS):
        D = na.risk_level_dist(X[wi][:, :, None, :, :], tw)[:, 0]  # (4, 6, 5)
        ent: dict[str, Any] = {}
        pool = {}
        for m in FIXED_MSGS:
            rw = np.array([x["rows"] for x in real.group("risk", na.MSG_BIN_KEY[m])], float)
            pool[m] = na.pool_risk(D[:, mi[m], :], rw)
        ent["weighted_trade_rate_by_msg"] = {m: float(1 - pool[m][2]) for m in FIXED_MSGS}
        ent["min_weighted_trade_rate"] = float(min(ent["weighted_trade_rate_by_msg"].values()))
        ent["d1_over_m2_trade_rate"] = float((1 - pool["D1"][2]) / (1 - pool["M2"][2]))
        ent["add_share_by_msg"] = {m: float(na.share_of_moves(pool[m])) for m in ("D1", "D2")}
        rare = 1 - R[wi, :, 0, mi["M2"], :, 2]  # (4 風險, 重複)
        ent["rare_agents_m2_move_prob_mean"] = float(_nmean(rare))
        ent["min_single_response_move_prob"] = float(np.nanmin(1 - R[wi][..., 2]))  # 所有回答（24 位的一半 × 6 則 × 重複）中最低的交易機率
        ent["min_single_response_move_prob_by_msg"] = {m: float(np.nanmin(1 - R[wi][:, :, mi[m], :, 2])) for m in FIXED_MSGS}
        ent["rare_agents_m2_move_prob_by_agent_rep"] = [[None if np.isnan(x) else float(x) for x in row] for row in rare]
        tex = _nmean(1 - X[wi][..., 2], axis=0)  # (3 質感, 6 消息)
        ent["move_by_texture_msg"] = {m: [float(tex[ti, mi[m]]) for ti in range(3)] for m in FIXED_MSGS}
        ent["v1_rule"] = na.verdict_v1([tuple(float(tex[ti, mi[m]]) for ti in range(3)) for m in FIXED_MSGS])
        resp = R[wi].reshape(-1, len(FIXED_MSGS), R.shape[4], 5)
        moves = resp[..., list(MOVE_IDX)]
        valid = ~np.isnan(moves[..., 0])
        ent["share_of_move_outcome_cells_zero"] = float((moves[valid] == 0).mean())
        ent["share_of_responses_with_any_move_outcome_zero"] = float((moves[valid] == 0).any(-1).mean())
        ent["share_of_responses_with_all_move_outcomes_zero"] = float((moves[valid] == 0).all(-1).mean())
        per_w[w] = ent
    out["by_wording"] = per_w
    out["real_refs"] = {"m2_flat_pooled_trade_rate": float(real.pooled("risk", "flat")["trade_rate"]), "d1_week_trade_rate": float(real.weeks["2020-03-01"]["trade_rate"]),
                        "d2_week_trade_rate": float(real.weeks["2020-06-14"]["trade_rate"])}
    return out


def format_block(s: dict[str, Any], real_json: dict[str, Any], tw: np.ndarray) -> dict[str, Any]:
    """V6（R2）與描述：R2（Haiku v2）、R3（Sonnet v1、v2）、步驟 1 的 Haiku v1（I0，2 次重複）作對照。"""
    agents = s["agents"]
    real = na.Real(real_json)
    r2 = build_msg_array(s["stores"]["r2"].rows, agents, 2)
    r3v1 = build_msg_array(s["stores"]["r3_v1"].rows, agents, 1)
    r3v2 = build_msg_array(s["stores"]["r3_v2"].rows, agents, 1)
    st1 = na.Store(STEP1_WORKDIR / na.STORE_NAME)
    Rs1, _ = na.build_arrays(st1.rows, agents)  # [寫法, 風險, 質感, 條件, 消息, 重複, 5]
    r1h = Rs1[:, :, :, na.CONDS.index("I0")]  # (2,4,3,6,2,5)
    out = {"haiku_v2_r2": format_summary(r2, tw, real), "sonnet_v1_r3": format_summary(r3v1, tw, real), "sonnet_v2_r3": format_summary(r3v2, tw, real), "haiku_v1_step1_i0": format_summary(r1h, tw, real)}
    # V6
    e = out["haiku_v2_r2"]["by_wording"]["explicit"]
    a_ok = bool(np.isfinite(e["rare_agents_m2_move_prob_mean"]) and e["rare_agents_m2_move_prob_mean"] <= 0.02 + 1e-12)
    b_ok = e["v1_rule"]["verdict"] == "成功"
    out["v6"] = {"verdict": "成功" if (a_ok and b_ok) else ("無法判定" if not np.isfinite(e["rare_agents_m2_move_prob_mean"]) else "未達門檻"), "a_rare_explicit_m2_move_prob": e["rare_agents_m2_move_prob_mean"],
                 "a_threshold": 0.02, "a_pass": a_ok, "b_v1_rule": e["v1_rule"], "b_pass": b_ok}
    # Sonnet 對 Haiku：同一格式、同一則消息的加權交易率差
    diff: dict[str, Any] = {}
    for fmt, son, hai in (("v1", out["sonnet_v1_r3"], out["haiku_v1_step1_i0"]), ("v2", out["sonnet_v2_r3"], out["haiku_v2_r2"])):
        diff[fmt] = {w: {m: float(son["by_wording"][w]["weighted_trade_rate_by_msg"][m] - hai["by_wording"][w]["weighted_trade_rate_by_msg"][m]) for m in FIXED_MSGS} for w in na.WORDINGS}
    out["sonnet_minus_haiku_trade_rate"] = diff
    return out


# =============================================================================================
# 指令列
# =============================================================================================

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ceiling", "plan", "pilot", "run", "analyze", "formats"):
        p = sub.add_parser(name)
        p.add_argument("--workdir", type=Path, default=None)
        p.add_argument("--out", type=Path, default=OUT_JSON)
        if name in ("pilot", "run"):
            p.add_argument("--execute", action="store_true", help="真的呼叫 API（沒有這個旗標只列計畫）")
            p.add_argument("--spend-cap", type=float, default=None)
            p.add_argument("--workers", type=int, default=na.CONC_THREADS)
        if name in ("pilot", "run", "analyze"):
            p.add_argument("--mock", action="store_true", help="替身，不花錢；寫到 outputs/news_tiers_step2_mock/")
        if name == "run":
            p.add_argument("--only", default="r1,r2,r3", help="逗號分隔：r1、r2、r3")
        if name == "analyze":
            p.add_argument("--rehearsal", action="store_true", help="預演：只用開發期，擬合 t = 8 到 --fit-hi，評分 --test-lo 到 128；不碰測試期，結果寫到 workdir/rehearsal.json")
            p.add_argument("--fit-hi", type=int, default=90)
            p.add_argument("--test-lo", type=int, default=92)
            p.add_argument("--frozen", type=Path, default=None)
    a = ap.parse_args()
    if a.workdir is None:
        a.workdir = MOCK_WORKDIR if getattr(a, "mock", False) else WORKDIR
    if a.cmd == "analyze" and a.frozen is None:
        a.frozen = a.workdir / ("frozen_rehearsal.json" if a.rehearsal else "frozen.json")
    {"ceiling": cmd_ceiling, "plan": cmd_plan, "pilot": cmd_pilot, "run": cmd_run, "analyze": cmd_analyze, "formats": cmd_formats}[a.cmd](a)


if __name__ == "__main__":
    main()
