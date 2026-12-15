"""FAR-Trans 階段 6：下週行動的聯合機率模型，用嚴格的適當計分規則（對數似然）打分。
設計與事先登錄的規則：docs/far-trans-joint.md。階段 1 到 5B 的程式（far_panel、far_models、far_horizon、far_events、far_ladder、far_next）只 import、不修改。

    uv run --with scikit-learn --with lightgbm --with pyarrow python scripts/experiments/far_joint.py [--quick] [--stage val|rehearse|test --confirm-final]

單位 = 面板列（客戶、原點週 t；目標週 t+1）。六個階段，每個階段一個結果：
  S1 下週有沒有交易（全部列）→ S2 類型：只買／只賣／都有（有交易的列）
  → S3 主要買進的資產（有買進的列）→ S4 買進總金額的區間（有買進的列）
  → S5 主要賣出的持股（有賣出的列）→ S6 賣出該持股的比例（有賣出的列，且該持股在重建的持倉裡）。
分數 = 實際結果的對數機率（nats）。標題 = 有交易的列上的平均條件對數似然（S2 + 買進項 + 賣出項），模型聯合 vs 簡單規則聯合。
不打 LLM、不連網；LightGBM 與 BLAS 執行緒上限 5。
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 必須在 import numpy 之前
    os.environ.setdefault(_v, "5")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_horizon as fh  # noqa: E402
import far_ladder as fl  # noqa: E402  （import 時把 far_models 的 GBM 執行緒壓到 5）
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_joint.json"
VAL_DIR = ROOT / "outputs" / "far_joint"
QUICK_DIR = fp.OUT_DIR / "quick"
SEED = fm.SEED
THREADS = 5
fm.GBM_PARAMS["num_threads"] = THREADS

STAGES = ("S1", "S2", "S3", "S4", "S5", "S6")
S1_CHOICES = ("no_trade", "trade")
S2_CHOICES = ("buy_only", "sell_only", "both")  # = fp.CLASS_NAMES = y_class 的 0、1、2
S4_BINS = 5  # K = 5：訓練期有買進列的 log 金額五分位
S6_CHOICES = ("lt_half", "half_to_full", "full")
S6_HALF = 0.5
FULL_TOL = 1e-4  # 賣出量 ÷ 持有量 ≥ 1 − FULL_TOL 算「全部賣出」（positions.units 是 float32，交易 units 是 float64）
OTHER_BUY = ("OTHER_stock", "OTHER_fund", "OTHER_bond")
OTHER_SELL = "OTHER_SELL"
N_BACK = 13  # S3 候選集回看週數（5B 的 N；不是候選數）
EPS_FLOOR = 1e-6  # 每個階段的每個選項至少這麼多機率：(1 − K·ε)·p + ε
RANK_K = {"S3": 30, "S5": 10}  # 排名校準：前 K 名各自一個機率，其餘平分尾端質量
RANK_ALPHA = 0.5  # 排名機率的平滑（每格偽觀測）
S5_BUCKET_EDGES = (2, 3, 4, 6, 10)  # 持股檔數分桶：1、2、3、4–5、6–9、≥10（0 檔 = 確定是 OTHER_SELL）
TEMPS = tuple(float(0.0625 * 64.0 ** (j / 8.0)) for j in range(9))  # softmax 溫度格點（0.0625 到 4，等比；冒煙時 S3 選到 0.25 的舊邊界，所以往小的一端放寬，見文件偏離表）
SHRINK_GRID = (0.5, 1, 2, 5, 10, 20, 50)  # 自己的歷史往全體收縮的強度
DROP_MIN_EVENTS, DROP_MIN_CLUSTERS = 300, 100
REPS, QUICK_REPS = 2000, 200
HEAD_Q = 0.10
TOP_ASSETS = 20  # D3：訓練期主要買進次數最多的 20 檔 + 三個「其餘」桶（依類別）
D3_BLOCK = 4  # 週區塊 bootstrap 的區塊長度（週）
# 實務門檻與判定（施測前寫定，文件 §5、§7、§9）
THRESH = {"rel_nll": 0.02, "ni_capture_pp": -2.0, "ni_logloss_rel": -0.02, "band": (0.8, 1.25), "min_segment": 200, "agg_rel": 0.10}
KYC_TOKENS = ("kyc", "profitability")  # 特徵欄位名稱裡不得出現

# 第一步（驗證期）選出的設定；第二步照這份執行，不重選（文件 §4、§12）。規則 = 驗證期簡單規則裡最好的；模型 = L2、L3 裡驗證期較好的。
LOCKED: dict[str, Any] = {
    "S2": {"model": "L3"},  # 規則 = 自己的歷史類型次數往全體收縮（強度每次由校準期選）
    "S3": {"rule": "rebuy_rec_pop4", "model": "L3"},
    "S4": {"model": "L3"},  # 規則 = 自己的歷史金額區間次數往全體收縮
    "S5": {"rule": "value", "model": "L3"},
    "S6": {"model": "L3"},  # 規則 = 自己的歷史賣出比例區間次數往全體收縮
    "S3gate": {"best": "model"},  # 修訂 A4（次要）：學習式 OTHER 閘三層（constant／rule／model）裡驗證期最好的；S2–S6 的鎖定沒有變
}

TEST_FORBIDDEN_MSG = "val／rehearse 階段（與第一步的滾動季折）不得使用測試期（split = 2）或正式折的列"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 計分器（獨立、可序列化；之後可以拿來給別的模型或 LLM 代理人在同一把尺上打分）
# ---------------------------------------------------------------------------------------------


def floor_mix(p: np.ndarray, eps: float = EPS_FLOOR) -> np.ndarray:
    """(1 − K·ε)·p + ε：每個選項至少 ε，總和仍是 1（不用 clip，避免總和偏離）。最後一軸是選項。"""
    p = np.asarray(p, np.float64)
    k = p.shape[-1]
    if k * eps >= 1.0:
        raise ValueError("選項太多，地板過大")
    return (1.0 - k * eps) * p + eps


def validate_stage(entry: dict[str, Any], tol: float = 1e-6) -> int:
    """檢查一個階段的紀錄（choices、p、outcome），回傳實際結果的位置。機率必須 > 0、總和 = 1。"""
    ch, p = list(entry["choices"]), [float(x) for x in entry["p"]]
    if len(ch) != len(p) or len(set(ch)) != len(ch):
        raise ValueError("choices 與 p 的長度不符或有重複")
    if any((not math.isfinite(x)) or x <= 0.0 for x in p):
        raise ValueError("機率必須是有限的正數（任何實際結果都不能得到 0）")
    if abs(sum(p) - 1.0) > tol:
        raise ValueError(f"機率總和 {sum(p)} ≠ 1")
    if entry["outcome"] not in ch:
        raise ValueError(f"實際結果 {entry['outcome']!r} 不在選項裡")
    return ch.index(entry["outcome"])


def score_record(rec: dict[str, Any]) -> dict[str, float]:
    """一列的紀錄 {階段: {"choices": [...], "p": [...], "outcome": ...}}（只含適用的階段）→ 各階段的對數機率（nats）、cond、total。
    cond = S2 到 S6 的依序加總；total = S1 + cond。各階段項的加總與 total 逐位相等（固定的加法次序）。"""
    terms: dict[str, float] = {}
    for s in STAGES:
        if s in rec:
            terms[s] = math.log(float(rec[s]["p"][validate_stage(rec[s])]))
    cond = 0.0
    for s in STAGES[1:]:
        if s in terms:
            cond = cond + terms[s]
    out: dict[str, float] = dict(terms)
    out["cond"] = cond
    out["total"] = terms.get("S1", 0.0) + cond
    return out


def total_from_terms(terms: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """向量版：terms[階段] 是每列的對數機率（不適用 = NaN）。回傳（cond, total），次序與 score_record 完全相同。"""
    n = len(next(iter(terms.values())))
    cond = np.zeros(n)
    for s in STAGES[1:]:
        if s in terms:
            cond = cond + np.where(np.isnan(terms[s]), 0.0, terms[s])
    s1 = terms.get("S1")
    total = (np.zeros(n) if s1 is None else np.where(np.isnan(s1), 0.0, s1)) + cond
    return cond, total


def floor_lp(lp: np.ndarray, k: np.ndarray | int, eps: float = EPS_FLOOR) -> np.ndarray:
    """實際結果的對數機率加地板：log((1 − K·ε)·p + ε)，K = 該列的選項數（與 floor_mix 同一個公式，但只算實際結果那一格）。"""
    k = np.asarray(k, np.float64)
    return np.log((1.0 - k * eps) * np.exp(lp) + eps)


def temperature_info(j: np.ndarray) -> dict[str, Any]:
    """校準選到的 softmax 溫度（交叉擬合時兩個半邊各一個）；選到格點邊界（0.25 或 4）代表登錄的格點不夠寬。"""
    js = sorted({int(x) for x in np.unique(j)})
    return {"temperature_chosen": [round(TEMPS[x], 3) for x in js], "temperature_at_grid_edge": bool(any(x in (0, len(TEMPS) - 1) for x in js))}


def nats_to_bits(x: float) -> float:
    return x / math.log(2.0)


# ---------------------------------------------------------------------------------------------
# 實際結果的抽取：主要買進的資產、主要賣出的持股（金額最大；平手取 ISIN 編號最小 = ISIN 字串最小）
# ---------------------------------------------------------------------------------------------


def primary_by_key(key: np.ndarray, item: np.ndarray, amount: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """每個 key 內金額（同一 item 先加總）最大的 item；平手取 item 編號最小。
    回傳（唯一 key（遞增）、主要 item、該 key 的總金額、不同 item 的數目）。item 編號 = 排序後 ISIN 清單的位置，所以編號最小 = ISIN 字串最小。"""
    key, item, amount = np.asarray(key, np.int64), np.asarray(item, np.int64), np.asarray(amount, np.float64)
    if len(key) == 0:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0), z
    df = pd.DataFrame({"k": key, "i": item, "a": amount}).groupby(["k", "i"], sort=True)["a"].sum().reset_index()
    o = np.lexsort((df["i"].to_numpy(), -df["a"].to_numpy(), df["k"].to_numpy()))  # key 升冪，金額降冪，item 升冪
    ks, is_, as_ = df["k"].to_numpy()[o], df["i"].to_numpy()[o], df["a"].to_numpy()[o]
    first = np.r_[True, ks[1:] != ks[:-1]]
    uk = ks[first]
    tot = np.add.reduceat(as_, np.flatnonzero(first))
    cnt = np.diff(np.r_[np.flatnonzero(first), len(ks)])
    return uk, is_[first], tot, cnt


def fraction_bin(sold: np.ndarray, held: np.ndarray, tol: float = FULL_TOL) -> np.ndarray:
    """賣出量 ÷ 持有量 → 區間 0（(0, 0.5)）、1（[0.5, 1)）、2（全部賣出：比例 ≥ 1 − tol；賣出量超過週初持有量也算，因為同週買進又賣出）。"""
    sold, held = np.asarray(sold, np.float64), np.asarray(held, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(held > 0, sold / held, np.nan)
    out = np.full(len(r), -1, np.int8)
    ok = np.isfinite(r)
    out[ok & (r < S6_HALF)] = 0
    out[ok & (r >= S6_HALF) & (r < 1.0 - tol)] = 1
    out[ok & (r >= 1.0 - tol)] = 2
    return out


def amount_edges(log_amount_train: np.ndarray, k: int = S4_BINS) -> np.ndarray:
    """訓練期（非 DH）有買進列的 log 金額的 k 分位數內部邊界（k − 1 個）。只由訓練資料決定。"""
    return np.quantile(np.asarray(log_amount_train, np.float64), np.linspace(0, 1, k + 1)[1:-1])


def amount_bin(amount: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """金額 → 區間 0..k−1（log 金額落在邊界上算右邊那一格）。金額 ≤ 0 → −1。"""
    a = np.asarray(amount, np.float64)
    out = np.full(len(a), -1, np.int8)
    ok = a > 0
    out[ok] = np.searchsorted(edges, np.log(a[ok]), side="right").astype(np.int8)
    return out


@dataclass
class Outcomes:
    """與面板列對齊的實際結果（原點週 t → 目標週 t+1）。行為交易，不含 2018-01-02 的期初載入。"""

    has_buy: np.ndarray
    has_sell: np.ndarray
    buy_amt: np.ndarray  # 目標週買進總金額（totalValue 加總）
    buy_prim: np.ndarray  # 主要買進的 ISIN 編號（−1 = 沒買進）
    n_buy_assets: np.ndarray
    sell_prim: np.ndarray  # 主要賣出的 ISIN 編號
    sell_units: np.ndarray  # 目標週賣出主要持股的單位數（加總）
    n_sell_assets: np.ndarray
    buy_cat: np.ndarray  # (n, 3) 目標週有沒有買進股票／基金／債券


def build_outcomes(tx: pd.DataFrame, customers: pd.DataFrame, isins: list[str], cat_of: np.ndarray, cfg: fp.Config, p_cid: np.ndarray, p_week: np.ndarray) -> Outcomes:
    """tx（load_raw 格式，日期欄 date）→ 與面板列（p_cid、p_week，依客戶、週排序）對齊的結果。"""
    n = len(p_cid)
    W = int(p_week.max()) + 3
    t = tx[tx["customerID"].isin(customers["customerID"])].copy()
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    t = t[t["date"] != cfg.open_date]
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    imap = pd.Series(np.arange(len(isins)), index=isins)
    cid = cmap[t["customerID"]].to_numpy().astype(np.int64)
    wk = fp.week_of(t["date"], cfg.start).astype(np.int64)
    isin = imap[t["ISIN"]].to_numpy().astype(np.int64)
    side = (t["transactionType"] == "Buy").to_numpy()
    val = t["totalValue"].to_numpy(np.float64)
    units = t["units"].to_numpy(np.float64)
    rowkey = cid * W + (wk - 1)  # 原點週 t = 目標週 − 1
    pkey = p_cid.astype(np.int64) * W + p_week.astype(np.int64)
    if not np.all(np.diff(pkey) > 0):
        raise ValueError("面板列必須依（客戶、週）嚴格遞增")
    out = Outcomes(np.zeros(n, bool), np.zeros(n, bool), np.zeros(n), np.full(n, -1, np.int64), np.zeros(n, np.int32), np.full(n, -1, np.int64), np.zeros(n), np.zeros(n, np.int32), np.zeros((n, 3), bool))

    for is_buy in (True, False):
        m = side == is_buy
        uk, prim, tot, cnt = primary_by_key(rowkey[m], isin[m], val[m])
        pos = np.minimum(np.searchsorted(pkey, uk), n - 1)
        hit = pkey[pos] == uk
        rows = pos[hit]
        if is_buy:
            out.has_buy[rows], out.buy_amt[rows], out.buy_prim[rows], out.n_buy_assets[rows] = True, tot[hit], prim[hit], cnt[hit]
            cats = cat_of[isin[m]]
            for c in range(3):
                kk = np.unique(rowkey[m][cats == c])
                pp = np.minimum(np.searchsorted(pkey, kk), n - 1)
                out.buy_cat[pp[pkey[pp] == kk], c] = True
        else:
            out.has_sell[rows], out.sell_prim[rows], out.n_sell_assets[rows] = True, prim[hit], cnt[hit]
            # 主要持股的賣出單位數
            sk = rowkey[m] * (len(isins) + 1) + isin[m]
            pk_prim = uk[hit] * (len(isins) + 1) + prim[hit]
            order = np.argsort(sk, kind="stable")
            su = np.add.reduceat(units[m][order], np.r_[0, np.flatnonzero(np.diff(sk[order])) + 1]) if len(sk) else np.zeros(0)
            skeys = sk[order][np.r_[0, np.flatnonzero(np.diff(sk[order])) + 1]] if len(sk) else np.zeros(0, np.int64)
            out.sell_units[rows] = su[np.searchsorted(skeys, pk_prim)]
    return out


# ---------------------------------------------------------------------------------------------
# 把「排名」或「分數」轉成機率（校準在驗證期；每一階共用同一份校準資料）
# ---------------------------------------------------------------------------------------------


class RankCal:
    """排名校準：真實結果的排名分布（驗證期，平手者平分質量），前 K 名各一個機率，第 K 名之後平分尾端質量；加平滑。
    每列的機率向量在該列的選項數小於 K 時重新正規化成 1。bucket 是列的分桶（S5 依持股檔數；S3 只有一桶）。"""

    def __init__(self, K: int, n_buckets: int = 1, alpha: float = RANK_ALPHA):
        self.K, self.nb, self.alpha = K, n_buckets, alpha
        self.pmf = np.full((n_buckets, K + 1), 1.0 / (K + 1))

    def fit(self, bucket: np.ndarray, b: np.ndarray, g: np.ndarray) -> "RankCal":
        """b = 嚴格排在前面的選項數（0 起算的名次），g = 平手區段大小；真實結果平均落在名次 b..b+g−1。"""
        K = self.K
        cnt = np.zeros((self.nb, K + 1))
        b, g, bucket = np.asarray(b, np.int64), np.asarray(g, np.int64), np.asarray(bucket, np.int64)
        for r in range(K):
            cnt[:, r] = np.bincount(bucket, weights=((b <= r) & (r < b + g)) / g, minlength=self.nb)
        cnt[:, K] = np.bincount(bucket, weights=np.maximum(0, b + g - np.maximum(b, K)) / g, minlength=self.nb)
        self.pmf = (cnt + self.alpha) / (cnt.sum(1, keepdims=True) + self.alpha * (K + 1))
        return self

    def mass(self, bucket: np.ndarray, b: np.ndarray, g: np.ndarray, n: np.ndarray) -> np.ndarray:
        """每列真實結果所在的（平手區段）平均機率；n = 該列的選項數。第 r 名（0 起算）的質量：r < K 為 pmf[r]，否則尾端 ÷ (n − K)；總和正規化成 1。"""
        K = self.K
        bucket, b, g, n = (np.asarray(x, np.int64) for x in (bucket, b, g, n))
        pk = self.pmf[bucket, :K]
        tail = self.pmf[bucket, K]
        cum = np.concatenate([np.zeros((len(b), 1)), np.cumsum(pk, axis=1)], axis=1)

        def C(x: np.ndarray) -> np.ndarray:
            xc = np.minimum(x, K)
            base = cum[np.arange(len(x)), xc]
            extra = np.where(x > K, tail * (x - K) / np.maximum(n - K, 1), 0.0)
            return base + extra

        z = C(n)
        return (C(b + g) - C(b)) / (g * z)

    def to_dict(self) -> dict[str, Any]:
        return {"K": self.K, "pmf": [[round(float(x), 6) for x in r] for r in self.pmf]}


def softmax_pick(s_true: np.ndarray, logz: np.ndarray, in_set: np.ndarray) -> int:
    """在溫度格點裡選使「在選項集內的結果」的負對數似然最小的那一格。s_true：(n,) 結果的分數；logz：(n, J) 各溫度的 log Σ exp(s/T)。"""
    if not np.any(in_set):
        return len(TEMPS) // 2
    t = np.asarray(TEMPS)[None, :]
    nll = -(s_true[in_set, None] / t - logz[in_set]).mean(0)
    return int(np.argmin(nll))


def softmax_lp(s_true: np.ndarray, logz: np.ndarray, j: np.ndarray | int) -> np.ndarray:
    """log P(結果 | 在選項集內) = s/T_j − logZ_j；j 可以是每列不同的格點（交叉擬合）。"""
    j = np.broadcast_to(np.asarray(j), s_true.shape)
    t = np.asarray(TEMPS)[j]
    return s_true / t - logz[np.arange(len(s_true)), j]


def other_gate(is_other: np.ndarray, cat_other: np.ndarray, n_cat: int) -> tuple[float, np.ndarray]:
    """選項集外（OTHER）的比例與其類別分布（Laplace 平滑）。"""
    n = len(is_other)
    q = (float(is_other.sum()) + 0.5) / (n + 1.0)
    cnt = np.bincount(cat_other[is_other], minlength=n_cat)[:n_cat].astype(float)
    return q, (cnt + 0.5) / (cnt.sum() + 0.5 * n_cat)


def crossfit_apply(fit_apply, cal_idx: np.ndarray, ev_idx: np.ndarray, week: np.ndarray, crossfit: bool) -> Any:
    """fit_apply(cal_idx, ev_idx) → 與 ev_idx 對齊的陣列（或陣列的 dict／tuple）。crossfit = True 時奇偶週交叉：偶數週的列由奇數週擬合的校準給出，反之亦然。"""
    if not crossfit:
        return fit_apply(cal_idx, ev_idx)
    pieces = []
    for a in (0, 1):
        ev_a = np.flatnonzero(week[ev_idx] % 2 == a)
        if len(ev_a) == 0:
            continue
        cal_a = cal_idx[week[cal_idx] % 2 != a]
        pieces.append((ev_a, fit_apply(cal_a, ev_idx[ev_a])))
    first = pieces[0][1]
    if isinstance(first, dict):
        out = {k: np.zeros((len(ev_idx),) + np.asarray(v).shape[1:]) for k, v in first.items()}
        for ev_a, res in pieces:
            for k, v in res.items():
                out[k][ev_a] = v
        return out
    out = np.zeros((len(ev_idx),) + np.asarray(first).shape[1:])
    for ev_a, res in pieces:
        out[ev_a] = res
    return out


# ---------------------------------------------------------------------------------------------
# 持倉（週末持有）：S5 的選項集、S6 的分母
# ---------------------------------------------------------------------------------------------


class Holdings:
    """持倉表（每個持有中的週末一列，units > 0）依（客戶, 週, ISIN 編號）排序，可查某一列的全部持股與某檔的單位數。"""

    def __init__(self, pos: pd.DataFrame, W: int, A: int):
        self.W, self.A = int(W), int(A)
        cid, wk, isin = pos["cid"].to_numpy(np.int64), pos["week"].to_numpy(np.int64), pos["isin"].to_numpy(np.int64)
        key = (cid * self.W + wk) * self.A + isin
        o = np.argsort(key, kind="stable")
        self.key = key[o]
        self.rk = self.key // self.A
        self.isin = isin[o]
        self.units = pos["units"].to_numpy(np.float64)[o]
        self.value = pos["value"].to_numpy(np.float64)[o]
        self.ret = pos["ret"].to_numpy(np.float64)[o]
        self.age = pos["age_wk"].to_numpy(np.float64)[o]
        self.cat = pos["cat"].to_numpy(np.float64)[o]
        self.cost_open = pos["cost_open"].to_numpy(np.float64)[o]
        # 每列（客戶, 週）的持股數、各持股的市值占比與名次（1 = 最大）
        n = len(self.rk)
        first = np.r_[True, self.rk[1:] != self.rk[:-1]] if n else np.zeros(0, bool)
        starts = np.flatnonzero(first)
        cnt = np.diff(np.r_[starts, n])
        gid = np.cumsum(first) - 1
        pv = np.maximum(self.value, 0.0)
        tot = np.add.reduceat(pv, starts) if n else np.zeros(0)
        self.n_in_row = cnt[gid].astype(np.float64) if n else np.zeros(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.share = np.where(tot[gid] > 0, pv / tot[gid], np.nan) if n else np.zeros(0)
        o2 = np.lexsort((-self.value, gid)) if n else np.zeros(0, np.int64)
        rank = np.empty(n)
        if n:
            rank[o2] = np.arange(n) - np.repeat(starts, cnt) + 1
        self.rank = rank

    def span(self, rowkey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rowkey = np.asarray(rowkey, np.int64)
        return np.searchsorted(self.rk, rowkey, "left"), np.searchsorted(self.rk, rowkey, "right")

    def find(self, cid: np.ndarray, week: np.ndarray, isin: np.ndarray) -> np.ndarray:
        """(客戶, 週, ISIN) 在持倉表的位置；沒有持有 = −1。"""
        q = (np.asarray(cid, np.int64) * self.W + np.asarray(week, np.int64)) * self.A + np.asarray(isin, np.int64)
        if len(self.key) == 0:
            return np.full(len(q), -1, np.int64)
        i = np.minimum(np.searchsorted(self.key, q), len(self.key) - 1)
        return np.where(self.key[i] == q, i, -1)

    def pairs(self, cid: np.ndarray, week: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """對每個（客戶, 週）列出全部持股：回傳（列的位置 u, 持倉表位置 p）。"""
        lo, hi = self.span(np.asarray(cid, np.int64) * self.W + np.asarray(week, np.int64))
        n = hi - lo
        u = np.repeat(np.arange(len(lo)), n)
        p = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
        return u, p


S5_FEATURES = ["h_ret", "h_abs_ret", "h_age", "h_logval", "h_share", "h_rank", "h_nhold", "h_cat", "h_costopen", "h_lnbuy", "h_wsl_buy", "h_lnsell", "h_wsl_sell"]


# ---------------------------------------------------------------------------------------------
# 選項集型階段（S3 買哪一檔、S5 賣哪一檔）共用：每個單位的選項集統計
# ---------------------------------------------------------------------------------------------


def truth_interval(prep: "fn.RankPrep", truth: np.ndarray, n_units: int) -> tuple[np.ndarray, np.ndarray]:
    """真實結果在排序中的位置：b = 嚴格排在前面的選項數，g = 平手區段大小。結果不在選項集裡 = (−1, 0)。"""
    b, g = np.full(n_units, -1, np.int64), np.zeros(n_units, np.int64)
    if prep.empty:
        return b, g
    tr = np.flatnonzero(np.asarray(truth, bool)[prep.order])
    b[prep.us[tr]], g[prep.us[tr]] = prep.b_row[tr], prep.g_row[tr]
    return b, g


def pair_stats(u: np.ndarray, n_units: int, truth: np.ndarray, score: np.ndarray | None, rule_keys: dict[str, list[np.ndarray]], pair_cat: np.ndarray | None = None,
               unit_w: np.ndarray | None = None, unit_group: np.ndarray | None = None, n_groups: int = 0, pair_bucket: np.ndarray | None = None, n_buckets: int = 0) -> dict[str, Any]:
    """一批單位（u 非遞減，0..n_units−1）的選項集統計：
    n_cand、in_set（真實結果在選項集裡）、s_true（模型分數）、logz（各溫度的 log Σ exp(s/T)）、各規則的 (b, g)、
    cat_frac（各溫度下，類別 0/1/2 占 Z 的比例，供衍生指標）、bsum（單位權重 × 桶的機率，依 unit_group 加總，供 D3）。"""
    u = np.asarray(u, np.int64)
    J = len(TEMPS)
    n_cand = np.bincount(u, minlength=n_units)
    out: dict[str, Any] = {"n_cand": n_cand}
    truth = np.asarray(truth, bool)
    out["in_set"] = np.bincount(u[truth], minlength=n_units) > 0
    if score is not None:
        s = np.asarray(score, np.float64)
        out["s_true"] = np.bincount(u[truth], weights=s[truth], minlength=n_units)
        starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]]) if len(u) else np.zeros(0, np.int64)
        m = np.zeros(n_units)
        if len(u):
            m[u[starts]] = np.maximum.reduceat(s, starts)
        logz = np.zeros((n_units, J))
        cat_frac = np.zeros((n_units, J, 3)) if pair_cat is not None else None
        bsum = np.zeros((n_groups, J, n_buckets)) if pair_bucket is not None else None
        for j, T in enumerate(TEMPS):
            z = np.exp((s - m[u]) / T)
            Z = np.bincount(u, weights=z, minlength=n_units)
            with np.errstate(divide="ignore"):
                logz[:, j] = np.where(Z > 0, m / T + np.log(np.maximum(Z, 1e-300)), 0.0)
            if cat_frac is not None:
                for c in range(3):
                    cat_frac[:, j, c] = np.bincount(u, weights=z * (pair_cat == c), minlength=n_units) / np.maximum(Z, 1e-300)
            if bsum is not None:
                w = unit_w[u] * z / np.maximum(Z[u], 1e-300)
                key = unit_group[u].astype(np.int64) * n_buckets + pair_bucket
                bsum[:, j, :] += np.bincount(key, weights=w, minlength=n_groups * n_buckets).reshape(n_groups, n_buckets)
        out["logz"] = logz
        if cat_frac is not None:
            out["cat_frac"] = cat_frac
        if bsum is not None:
            out["bsum"] = bsum
    for name, keys in rule_keys.items():
        prep = fn.RankPrep(u, keys, n_units)
        out[f"b_{name}"], out[f"g_{name}"] = truth_interval(prep, truth, n_units)
    return out


def concat_stats(parts: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in parts[0]:
        out[k] = np.sum([p[k] for p in parts], axis=0) if k == "bsum" else np.concatenate([p[k] for p in parts])
    return out


def choice_calibrate(st: dict[str, Any], week: np.ndarray, cat_other: np.ndarray, bucket: np.ndarray | None, n_other_cats: int, K: int, n_buckets: int, rules: list[str],
                     cal_idx: np.ndarray, ev_idx: np.ndarray, crossfit: bool, certain_other: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """用 cal_idx（有結果的單位）校準，對 ev_idx 的單位輸出：
    模型（softmax + 常數 OTHER 閘）的 lp_model、各規則（排名校準 + 常數 OTHER 閘）的 lp_<規則>、溫度格點 j、gate 項、q、shares。
    lp = 該單位實際結果的對數機率；對沒有實際結果的單位（衍生指標用）只需要 j、q、shares，lp 值無意義。
    certain_other：選項集是空的單位（S5 的 0 檔持股）：OTHER 的機率是 1，不參與校準。"""
    in_set, n_cand = st["in_set"], st["n_cand"]
    has_model = "s_true" in st
    cert = np.zeros(len(in_set), bool) if certain_other is None else certain_other

    def fit_apply(ci: np.ndarray, ei: np.ndarray) -> dict[str, np.ndarray]:
        ci = ci[~cert[ci]]
        q, shares = other_gate(~in_set[ci], cat_other[ci], n_other_cats)
        res: dict[str, np.ndarray] = {"q": np.full(len(ei), q)}
        for c in range(n_other_cats):
            res[f"share{c}"] = np.full(len(ei), shares[c])
        other_lp = np.log(q) + np.log(shares[np.clip(cat_other[ei], 0, n_other_cats - 1)])
        ins = in_set[ei]
        ce = cert[ei]
        kk = n_cand[ei] + n_other_cats  # 該列的選項數（候選 + OTHER）：地板用
        gate = np.where(ce, 0.0, np.where(ins, np.log1p(-q), np.log(q)))
        res["gate"] = gate
        if has_model:
            j = softmax_pick(st["s_true"][ci], st["logz"][ci], in_set[ci] & (n_cand[ci] > 0))
            within = np.where(ins, softmax_lp(np.where(ins, st["s_true"][ei], 0.0), st["logz"][ei], j), 0.0)
            res["j"] = np.full(len(ei), j)
            res["lp_model"] = np.where(ce, 0.0, floor_lp(np.where(ins, np.log1p(-q) + within, other_lp), kk))
        for r in rules:
            bk = bucket[ci] if bucket is not None else np.zeros(len(ci), np.int64)
            ok = in_set[ci]
            rc = RankCal(K, n_buckets).fit(bk[ok], st[f"b_{r}"][ci][ok], st[f"g_{r}"][ci][ok])
            be = bucket[ei] if bucket is not None else np.zeros(len(ei), np.int64)
            mass = np.ones(len(ei))
            if ins.any():
                mass[ins] = rc.mass(be[ins], st[f"b_{r}"][ei][ins], st[f"g_{r}"][ei][ins], n_cand[ei][ins])
            res[f"lp_{r}"] = np.where(ce, 0.0, floor_lp(np.where(ins, np.log1p(-q) + np.log(mass), other_lp), kk))
        return res

    return crossfit_apply(fit_apply, cal_idx, ev_idx, week, crossfit)


# ---------------------------------------------------------------------------------------------
# 資料脈絡與期間（主要設計與滾動季折共用同一套遮罩介面）
# ---------------------------------------------------------------------------------------------


@dataclass
class Period:
    """一次「訓練 → 校準與選擇 → 評估」。三個遮罩都與面板列對齊。train、cal 只含非 DH 的列；ev 含 main 與 DH。
    crossfit = True：校準期 = 評估期（val 階段），所有校準量用週奇偶交叉擬合。"""

    name: str
    train: np.ndarray
    cal: np.ndarray
    ev: np.ndarray
    crossfit: bool
    last_allowed_target_end: pd.Timestamp | None = None  # 折：所有遮罩的目標週不得晚於此日（正式折的季不得被第一步碰到）


def check_period(per: Period, jd: "JointData", stage: str) -> None:
    """val／rehearse 階段（與第一步的折）：任何遮罩（訓練、校準、評估）都不得選到測試期列，也不得超過 last_allowed_target_end。"""
    if stage != "test":
        for nm in ("train", "cal", "ev"):
            m = getattr(per, nm)
            if np.any(jd.split1[m] == 2):
                raise AssertionError(f"{TEST_FORBIDDEN_MSG}（{per.name}.{nm}）")
            if per.last_allowed_target_end is not None and np.any(jd.t_end[m] > per.last_allowed_target_end):
                raise AssertionError(f"{TEST_FORBIDDEN_MSG}（{per.name}.{nm} 超過 {per.last_allowed_target_end.date()}）")


def quarter_bounds(label: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    y, q = int(label[:4]), int(label[-1])
    s = pd.Timestamp(year=y, month=3 * (q - 1) + 1, day=1)
    return s, (s + pd.offsets.QuarterEnd(0)).normalize()


def prev_quarter(label: str) -> str:
    y, q = int(label[:4]), int(label[-1])
    return f"{y - 1}Q4" if q == 1 else f"{y}Q{q - 1}"


DEV_FOLDS = ("2019Q3", "2019Q4")  # 第一步可以看測試指標
CONFIRM_FOLDS = tuple(f"{y}Q{q}" for y in (2020, 2021, 2022) for q in (1, 2, 3, 4))  # 第二步才跑；2022Q4 只到 2022-11-27


class JointData:
    """面板、實際結果、持倉、金額歷史。所有欄位只在這裡建一次。"""

    @classmethod
    def load(cls, pdir: Path, raw_dir: Path = fp.RAW_DIR) -> "JointData":
        panel = fh.load_panel(pdir)
        customers = pd.read_parquet(pdir / "customers.parquet")
        pos = pd.read_parquet(pdir / "positions.parquet")
        tx, _ci, ai, cp = fp.load_raw(raw_dir)
        return cls(panel, customers, pos, tx, ai, cp, fp.Config())

    def __init__(self, panel: pd.DataFrame, customers: pd.DataFrame, pos: pd.DataFrame, tx: pd.DataFrame, ai: pd.DataFrame, cp: pd.DataFrame, cfg: fp.Config):
        t0 = time.time()
        ctx = fn.make_ctx(panel, customers, pos, tx, ai, cp, cfg)
        self.cfg, self.ctx = cfg, ctx
        self.n = len(panel)
        self.cid = panel["cid"].to_numpy().astype(np.int64)
        self.week = panel["week"].to_numpy().astype(np.int64)
        self.cluster = panel["cluster"].to_numpy().astype(np.int64)
        self.split1 = panel["split1"].to_numpy()
        self.is_dh = ctx.is_dh[self.cid]
        self.y_trade = panel["y_trade"].to_numpy().astype(np.int8)
        self.y_class = panel["y_class"].to_numpy().astype(np.int8)
        self.W, self.A = ctx.W, ctx.n_assets
        self.cat_of = ctx.cat_of
        tw = self.week + 1
        self.t_start = fp.week_start(tw, cfg.start)
        self.t_end = fp.week_end(tw, cfg.start)
        self.out = build_outcomes(tx, customers, ctx.isins, ctx.cat_of, cfg, self.cid, self.week)
        self._check_outcomes()
        self.H = Holdings(pos, self.W, self.A)
        rk = self.cid * self.W + self.week
        lo, hi = self.H.span(rk)
        self.n_hold = (hi - lo).astype(np.int64)  # 週末持有的檔數
        o = self.out
        self.prim_pos = np.full(self.n, -1, np.int64)  # 主要賣出的持股在持倉表的位置（不在重建的持倉裡 = −1）
        sr = np.flatnonzero(o.has_sell)
        self.prim_pos[sr] = self.H.find(self.cid[sr], self.week[sr], o.sell_prim[sr])
        self.s6_bin = np.full(self.n, -1, np.int8)
        ok = self.prim_pos >= 0
        self.s6_bin[ok] = fraction_bin(o.sell_units[ok], self.H.units[self.prim_pos[ok]])
        self.B = fl.weekly_buy_matrix(tx, customers, cfg, len(customers), self.W)
        if not np.allclose(self.B[self.cid, self.week + 1], o.buy_amt, rtol=1e-9, atol=1e-6):
            raise AssertionError("weekly_buy_matrix 的目標週買進金額與抽出的結果不一致")
        self.amt_feat = fl.amount_features(self.B, self.cid, self.week)
        self.beh = panel[fm.BEH].to_numpy(np.float32)
        self.own = panel[fp.OWN_HISTORY].to_numpy(np.float32)
        self.panel = panel
        self.touch_first = self._first_touch(tx, customers, ctx)
        log(f"資料脈絡：{self.n:,} 列、{len(customers):,} 位客戶、{self.A} 檔資產；{time.time() - t0:.0f} 秒")

    def _check_outcomes(self) -> None:
        """從原始交易抽出的買／賣旗標必須和面板的 y_trade、y_class 逐列一致（全部列；不印任何期間的數字）。"""
        o = self.out
        cls = np.where(o.has_buy & ~o.has_sell, 0, np.where(~o.has_buy & o.has_sell, 1, np.where(o.has_buy & o.has_sell, 2, -1)))
        if not np.array_equal(cls, self.y_class.astype(int)) or not np.array_equal(o.has_buy | o.has_sell, self.y_trade == 1):
            raise AssertionError("抽出的買賣旗標與面板的 y_trade／y_class 不一致")

    @staticmethod
    def _first_touch(tx: pd.DataFrame, customers: pd.DataFrame, ctx: "fn.Ctx") -> np.ndarray:
        """(客戶, 類別) 第一次碰過的週（含期初載入與賣出；沒有 = BIG）：D1、D2 的母體是「到第 t 週都沒碰過」。"""
        ev = ctx.ev
        out = np.full((len(customers), 3), fn.BIG, np.int64)
        for c in range(3):
            m = ev["cat"].to_numpy() == c
            if m.any():
                np.minimum.at(out[:, c], ev["cid"].to_numpy()[m].astype(np.int64), ev["week"].to_numpy()[m].astype(np.int64))
        return out


def period_main(jd: JointData, stage: str) -> Period:
    if stage == "shiftcheck":
        return period_shift(jd)
    e = 2 if stage == "test" else 1
    tr = (jd.split1 == 0) & ~jd.is_dh
    ca = (jd.split1 == 1) & ~jd.is_dh
    ev = jd.split1 == e
    per = Period(f"main_{stage}", tr, ca, ev, crossfit=(stage == "val"))
    check_period(per, jd, stage)
    return per


def period_shift(jd: JointData) -> Period:
    """移位檢查（修訂 A6）：訓練 = 目標週結束日早於 2021-01-01；校準與選擇 = 2021 上半年；評估 = 2021 下半年（驗證切分）。
    校準期與評估期不同，走和 --stage test 相同的路徑（校準期 ≠ 評估期、不交叉擬合）。不得碰測試期（split 2），也不得超過 2021-12-31。"""
    c = pd.Timestamp("2021-01-01")
    tr = (jd.t_end < c) & ~jd.is_dh
    ca = (jd.t_start >= c) & (jd.t_end <= pd.Timestamp("2021-06-30")) & ~jd.is_dh
    per = Period("shiftcheck", tr, ca, jd.split1 == 1, crossfit=False, last_allowed_target_end=pd.Timestamp("2021-12-31"))
    check_period(per, jd, "shiftcheck")
    return per


def period_fold(jd: JointData, test_q: str, stage: str) -> Period:
    """滾動季折：測試季 Q_k；校準與選擇、早停用 Q_{k−1}；訓練 = 目標週結束日早於 Q_{k−1} 開始日的列。DH 不進任何擬合。評估只用非 DH（main）與 DH 各自報告。"""
    qs, qe = quarter_bounds(test_q)
    ps, pe = quarter_bounds(prev_quarter(test_q))
    if test_q == "2022Q4":
        qe = pd.Timestamp("2022-11-27")
    tr = (jd.t_end < ps) & ~jd.is_dh
    ca = (jd.t_start >= ps) & (jd.t_end <= pe) & ~jd.is_dh
    ev = (jd.t_start >= qs) & (jd.t_end <= qe)
    per = Period(f"fold_{test_q}", tr, ca, ev, crossfit=False, last_allowed_target_end=(qe if stage == "test" else pd.Timestamp("2019-12-31")))
    check_period(per, jd, stage)
    return per


def feature_names_ok(names: list[str]) -> None:
    bad = [c for c in names if any(t in c.lower() for t in KYC_TOKENS)]
    if bad:
        raise AssertionError(f"特徵不得含 KYC 或 profitability：{bad}")


# ---------------------------------------------------------------------------------------------
# 表格型多類階段：S2 類型、S4 買進金額區間、S6 賣出比例（L0 全體比例、L1 自己的歷史往全體收縮、L2 多項邏輯迴歸、L3 多類 GBM）
# ---------------------------------------------------------------------------------------------


def own_counts(binmat: np.ndarray, k: int, cid: np.ndarray, t: np.ndarray) -> np.ndarray:
    """自己的歷史次數：binmat (客戶, 週) 是該週事件的區間（−1 = 沒有事件）；回傳 (列, k) 第 t 週（含）以前每個區間的次數。"""
    out = np.zeros((len(cid), k), np.float32)
    for j in range(k):
        out[:, j] = np.cumsum(binmat == j, axis=1, dtype=np.int32)[cid, t]
    return out


def dirichlet(counts: np.ndarray, prior: np.ndarray, a: float) -> np.ndarray:
    """(次數 + a·全體比例) ÷ (總次數 + a)。"""
    return (counts + a * prior) / (counts.sum(1, keepdims=True) + a)


def nll_rows(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.maximum(P[np.arange(len(y)), y], 1e-300))


def fit_multinomial(Xtr, ytr, Xva, yva, names, K, tag, want_l2: bool = True):
    """回傳 {'L2': (prep, clf) 或 None, 'L3': (booster, rounds)}。"""
    out: dict[str, Any] = {}
    if want_l2:
        from sklearn.linear_model import LogisticRegression

        prep = fm.Prep(names).fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=fm.LOGISTIC_MAX_ITER, tol=1e-4)
        clf.fit(prep.transform(Xtr), ytr)
        fm.LOGISTIC_ITERS[tag] = int(np.max(clf.n_iter_))
        out["L2"] = (prep, clf)
    bst, it = fm.fit_gbm(Xtr, ytr, Xva, yva, names, objective="multiclass", num_class=K)
    out["L3"] = (bst, it)
    return out


def predict_multinomial(fit: dict[str, Any], tier: str, X: np.ndarray, K: int) -> np.ndarray:
    if tier == "L2":
        prep, clf = fit["L2"]
        P = np.zeros((len(X), K))
        P[:, clf.classes_.astype(int)] = clf.predict_proba(prep.transform(X))
        return P
    bst, it = fit["L3"]
    return bst.predict(X, num_iteration=it).reshape(len(X), K)


def tab_stage(name: str, jd: JointData, per: Period, xfn, names: list[str], y: np.ndarray, pop: np.ndarray, counts: np.ndarray | None, K: int, pred_rows: np.ndarray,
              locked_model: str | None = None, want_l2: bool = True, step: int = 400_000) -> dict[str, Any]:
    """一個表格型階段。y：每列的類別（−1 = 不適用）；pop：階段母體；counts：自己的歷史次數 (n, K)；pred_rows：要輸出機率的列。
    回傳 {'P': {層: (len(pred_rows), K)}, 'model': 選到的模型, 'info': ...}；所有機率已加地板。"""
    feature_names_ok(names)
    tr = np.flatnonzero(pop & per.train)
    va = np.flatnonzero(pop & per.cal)
    n_cl = int(len(np.unique(jd.cluster[tr]))) if len(tr) else 0
    dropped = len(tr) < DROP_MIN_EVENTS or n_cl < DROP_MIN_CLUSTERS
    info: dict[str, Any] = {"train_events": int(len(tr)), "train_clusters": n_cl, "cal_events": int(len(va)), "dropped": bool(dropped)}
    prior = np.bincount(y[tr], minlength=K).astype(float)
    prior = (prior + 0.5) / (prior.sum() + 0.5 * K) if len(tr) else np.full(K, 1.0 / K)
    info["prior_train"] = [round(float(x), 5) for x in prior]
    P: dict[str, np.ndarray] = {"L0": np.tile(prior, (len(pred_rows), 1))}
    # L1：自己的歷史往全體收縮，強度 a 由校準期選（val 階段交叉擬合）
    if counts is not None and len(va):
        def fit_apply(ci, ei):
            ci = ci[pop[ci]]
            nl = {a: float(nll_rows(dirichlet(counts[ci], prior, a), y[ci]).mean()) for a in SHRINK_GRID}
            a_best = min(nl, key=nl.get)
            return {"P": dirichlet(counts[ei], prior, a_best), "a": np.full(len(ei), float(a_best))}
        r1 = crossfit_apply(fit_apply, np.flatnonzero(per.cal), pred_rows, jd.week, per.crossfit)
        P["L1"] = r1["P"]
        info["l1_shrink_a"] = sorted({float(x) for x in np.unique(r1["a"])})
    else:
        P["L1"] = P["L0"].copy()
        info["l1_shrink_a"] = None
    P_va: dict[str, np.ndarray] = {}
    fit = None
    if not dropped and len(va):
        t0 = time.time()
        fit = fit_multinomial(xfn(tr), y[tr], xfn(va), y[va], names, K, f"{name}_L2", want_l2)
        for tier in fit:
            P_va[tier] = floor_mix(predict_multinomial(fit, tier, xfn(va), K))
            P[tier] = np.zeros((len(pred_rows), K))
            for a0 in range(0, len(pred_rows), step):
                P[tier][a0:a0 + step] = predict_multinomial(fit, tier, xfn(pred_rows[a0:a0 + step]), K)
        info["gbm_rounds"] = int(fit["L3"][1])
        info["fit_seconds"] = round(time.time() - t0, 1)
        sel = {t: float(nll_rows(P_va[t], y[va]).mean()) for t in P_va}
        info["cal_nll_by_model"] = {t: round(v, 5) for t, v in sel.items()}
        chosen = locked_model or min(sel, key=sel.get)
        info["model_selected_this_run"] = min(sel, key=sel.get)
    else:
        chosen = None
    P["model"] = P[chosen] if chosen else P["L1"]
    info["model"] = chosen if chosen else ("L1（捨棄規則）" if dropped else "L1")
    for k in list(P):
        P[k] = floor_mix(P[k])
    return {"P": P, "model": chosen, "info": info}


def stage_lp(P: np.ndarray, y_rows: np.ndarray) -> np.ndarray:
    """P (n, K)、y_rows (n,)：實際結果的對數機率；y < 0 → NaN。"""
    out = np.full(len(y_rows), np.nan)
    ok = y_rows >= 0
    out[ok] = np.log(P[np.flatnonzero(ok), y_rows[ok]])
    return out


# ---------------------------------------------------------------------------------------------
# S1：下週有沒有交易
# ---------------------------------------------------------------------------------------------


def s1_stage(jd: JointData, per: Period, st: "fl.Stage", locked_model: str | None = None) -> dict[str, Any]:
    """L0 訓練期比例；L1 = 5A 選到的 act_wk_13w（+ 0.5 × 自己的歷史率當同分裁判）+ 等滲；L3 = GBM + 等滲。
    只用在主要設計（折不做 S1）。回傳每列（全部列，只在評估期與校準期有值）的機率與原始分數。"""
    y = jd.y_trade
    tr, va = np.flatnonzero(per.train), np.flatnonzero(per.cal)
    ev_rows = np.flatnonzero(per.ev)
    ev_weeks = jd.week[ev_rows]
    wmin = int(ev_weeks.min()) - fl.ROLL_WINDOW - 3
    score_idx = np.union1d(np.union1d(va, ev_rows), np.flatnonzero((jd.week >= wmin) & (jd.week <= int(ev_weeks.max())) & (jd.split1 != 2 if st.name != "test" else True)))
    names = list(fm.BEH)
    feature_names_ok(names)
    t0 = time.time()
    bst, it = fm.fit_gbm(jd.beh[tr], y[tr], jd.beh[va], y[va], names)
    raw = np.full(jd.n, np.nan, np.float32)
    raw[score_idx] = fl.chunked_predict(lambda ix: bst.predict(jd.beh[ix], num_iteration=it), score_idx)
    p0 = float(y[tr].mean())
    a_beta, _ = fm.pick_beta(y[va], jd.own[va, 0].astype(float), jd.own[va, 1].astype(float), p0)
    own_rate = (jd.own[:, 0] + a_beta * p0) / (jd.own[:, 1] + a_beta)
    rule = np.full(jd.n, np.nan)
    rule[score_idx] = jd.panel["act_wk_13w"].to_numpy(float)[score_idx] + 0.5 * own_rate[score_idx]
    evm = per.ev.copy()
    cal = per.cal.copy()
    p_model = np.full(jd.n, np.nan)
    p_rule = np.full(jd.n, np.nan)
    p_model[ev_rows] = fl.calibrate_eval(raw.astype(np.float64), y, jd.week, cal, evm, per.crossfit)
    p_rule[ev_rows] = fl.calibrate_eval(rule, y, jd.week, cal, evm, per.crossfit)
    if not per.crossfit:  # 校準期的列（衍生指標的再校準要用）：校準量由另一半週擬合（交叉）
        cal_rows = np.flatnonzero(cal)
        p_model[cal_rows] = fl.calibrate_eval(raw.astype(np.float64), y, jd.week, cal, cal, True)
        p_rule[cal_rows] = fl.calibrate_eval(rule, y, jd.week, cal, cal, True)
    info = {"gbm_rounds": int(it), "fit_seconds": round(time.time() - t0, 1), "train_events": int(y[tr].sum()), "train_clusters": int(len(np.unique(jd.cluster[tr][y[tr] == 1]))),
            "own_rate_beta_strength": float(a_beta), "train_rate": p0, "cal_rate": float(y[va].mean()), "model": "L3_GBM", "rule": "act_wk_13w"}
    # 滾動重校 R-iso13（階段 3）：原點週 t 的預測只用 s ≤ t − 1 已實現的最近 13 個原點週
    fit_ok = ~jd.is_dh
    pos_in = np.full(jd.n, -1, np.int64)
    pos_in[score_idx] = np.arange(len(score_idx))
    p_static_sub = np.nan_to_num(p_model[score_idx], nan=float(np.nanmean(p_model[ev_rows])))
    roll = fh.rolling_recal(jd.week[score_idx], y[score_idx], p_static_sub, raw[score_idx].astype(np.float64), fit_ok[score_idx], pos_in[ev_rows], 1, fl.ROLL_WINDOW, "iso")
    p_roll = np.full(jd.n, np.nan)
    p_roll[ev_rows] = roll
    P1 = {"L0": np.full(jd.n, p0), "L1": p_rule, "model": p_model, "model_rolling": p_roll}
    return {"P": P1, "raw": raw, "info": info}


def s1_lp(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    pc = np.clip(p, EPS_FLOOR, 1 - EPS_FLOOR)
    return np.where(y == 1, np.log(pc), np.log1p(-pc))


# ---------------------------------------------------------------------------------------------
# S3：主要買進的資產（選項集 = 5B 的候選集 ∪ OTHER_stock／fund／bond）
# ---------------------------------------------------------------------------------------------

S3_RULES = ["rebuy_rec_pop4", "pop4"]
S5_RULES = ["value", "recent_buy", "gain", "loss", "oldest"]


class RowP1(fn.P1):
    """5B 的 P1，但單位 = 全部面板列（不只有買進的列；衍生指標需要對每一列給出買進分布），正解 = 主要買進的那一檔。
    候選集、特徵、規則排序鍵全部沿用 P1（只用第 t 週以前、非 DH 彙總）。"""

    def __init__(self, ctx: "fn.Ctx", jd: JointData):
        self._jd = jd
        super().__init__(ctx)

    def build_units(self, buys: pd.DataFrame) -> None:
        super().build_units(buys)  # 5B 的單位（至少買了一檔）；先對照我自己的母體
        jd, ctx = self._jd, self.ctx
        base = np.sort(self.u_cid * ctx.W + self.u_t)
        mine_rows = np.flatnonzero(jd.out.has_buy & (jd.split1 >= 0))
        mine = np.sort(jd.cid[mine_rows] * ctx.W + jd.week[mine_rows])
        if not np.array_equal(base, mine):
            raise AssertionError("S3 的母體（有買進、窗口完整的列）與 5B 的 P1 單位不一致")
        n = jd.n
        self.u_cid, self.u_t, self.u_split = jd.cid.copy(), jd.week.copy(), jd.split1.copy()
        self.u_cluster, self.u_dh = jd.cluster.copy(), jd.is_dh.copy()
        self.u_row = np.arange(n, dtype=np.int64)
        self.n_units = n
        br = np.flatnonzero(jd.out.has_buy)
        self.tr_u, self.tr_a = br.astype(np.int64), jd.out.buy_prim[br].astype(np.int64)
        self.tr_key = np.sort(self.tr_u * ctx.n_assets + self.tr_a)  # 正解 = 主要買進的那一檔（每列一個）
        self.n_old = np.zeros(n, np.int64)
        self.n_new = np.zeros(n, np.int64)


def s3_keys(p1: RowP1, f: dict[str, np.ndarray]) -> dict[str, list[np.ndarray]]:
    return {r: p1.rule_keys(r, f) for r in S3_RULES}


def s3_scan(p1: RowP1, rows: np.ndarray, model, n_groups: int = 0, unit_w: np.ndarray | None = None, unit_group: np.ndarray | None = None, bucket_of_asset: np.ndarray | None = None,
            n_buckets: int = 0, with_cat_frac: bool = False, chunk: int = 2000) -> dict[str, Any]:
    """rows（面板列，遞增）的選項集統計（每列：候選數、結果在不在候選裡、結果的分數、各溫度的 logZ、各規則的名次區段、類別比例、D3 的桶機率）。"""
    parts = []
    cat_of = p1.ctx.cat_of
    for c0 in range(0, len(rows), chunk):
        sub = rows[c0:c0 + chunk]
        u, a = p1.gen_pairs(sub, N_BACK)
        if len(u) == 0:
            parts.append(pair_stats(np.zeros(0, np.int64), len(sub), np.zeros(0, bool), np.zeros(0), {r: [np.zeros(0)] for r in S3_RULES}, pair_cat=np.zeros(0) if with_cat_frac else None,
                                    unit_w=None if unit_w is None else unit_w[sub], unit_group=None if unit_group is None else unit_group[sub], n_groups=n_groups,
                                    pair_bucket=None if bucket_of_asset is None else np.zeros(0, np.int64), n_buckets=n_buckets))
            continue
        f = p1.features(sub, u, a)
        X = p1.matrix(f)
        s = model.predict(X)
        truth = p1.truth_flag(sub, u, a)
        parts.append(pair_stats(u, len(sub), truth, s, s3_keys(p1, f), pair_cat=cat_of[a] if with_cat_frac else None,
                                unit_w=None if unit_w is None else unit_w[sub], unit_group=None if unit_group is None else unit_group[sub], n_groups=n_groups,
                                pair_bucket=None if bucket_of_asset is None else bucket_of_asset[a], n_buckets=n_buckets))
    return concat_stats(parts)


def s3_stage(jd: JointData, p1: RowP1, per: Period, score_rows: np.ndarray, need_all: bool, w_row: np.ndarray | None = None, g_row: np.ndarray | None = None, n_groups: int = 0,
             bucket_of_asset: np.ndarray | None = None, n_buckets: int = 0, locked_rule: str | None = None) -> dict[str, Any]:
    """S3 的訓練、掃描與校準。score_rows：要給機率的列（need_all = 評估期全部列，否則只有有買進的列）。
    回傳每列（長度 n，其他 NaN）的對數機率 lp[層]、gate[層]、衍生用的 pfund／pbond、D3 的期望桶數。"""
    o = jd.out
    n = jd.n
    cm = p1.tabs.candidate_matrix(N_BACK, p1.ctx.price)  # (資產, 週)
    cand_n = cm.sum(0)
    tr_rows = np.flatnonzero(o.has_buy & per.train)
    va_rows = np.flatnonzero(o.has_buy & per.cal)
    n_cl = int(len(np.unique(jd.cluster[tr_rows]))) if len(tr_rows) else 0
    dropped = len(tr_rows) < DROP_MIN_EVENTS or n_cl < DROP_MIN_CLUSTERS
    info: dict[str, Any] = {"train_events": int(len(tr_rows)), "train_clusters": n_cl, "cal_events": int(len(va_rows)), "dropped": bool(dropped), "n_back_weeks": N_BACK}
    cat_prim = np.where(o.has_buy, jd.cat_of[np.maximum(o.buy_prim, 0)], -1).astype(np.int64)
    in_cand = np.zeros(n, bool)
    in_cand[o.has_buy] = cm[o.buy_prim[o.has_buy], jd.week[o.has_buy]]
    # L0：訓練期的 OTHER 比例與類別分布；選項集內均勻
    q0, sh0 = other_gate(~in_cand[tr_rows], cat_prim[tr_rows], 3) if len(tr_rows) else (0.2, np.full(3, 1 / 3))
    info["train_other_rate"] = round(float(q0), 4)
    info["train_other_shares"] = [round(float(x), 4) for x in sh0]
    info["cal_other_rate"] = round(float((~in_cand[va_rows]).mean()), 4) if len(va_rows) else None
    # 訓練排序模型
    model = None
    if not dropped and len(va_rows):
        t0 = time.time()
        Xtr, ytr, gtr = fn.p1_train_set(p1, tr_rows, N_BACK, "A", SEED)
        Xva, yva, gva = fn.p1_train_set(p1, va_rows, N_BACK, "A", SEED + 1)
        if len(ytr) and len(yva):
            bst, it = fn.fit_ranker(Xtr, ytr, gtr, Xva, yva, gva, fn.P1_FEATURES)
            model = fn._Booster(bst, it)
            imp = dict(zip(fn.P1_FEATURES, bst.feature_importance("gain").tolist()))
            tot = sum(imp.values()) or 1.0
            info["ranker"] = {"rounds": int(it), "train_rows": int(len(ytr)), "train_units": int(len(gtr)), "gain_top": {k: round(v / tot, 4) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:6]},
                              "seconds": round(time.time() - t0, 1)}
        else:
            info["dropped"] = dropped = True
        del Xtr, ytr, gtr, Xva, yva, gva
    if model is None:
        info["model"] = "L1（捨棄規則或無訓練資料）"
    # 掃描
    scan_rows = np.union1d(va_rows, score_rows)
    if model is not None:
        t0 = time.time()
        st = s3_scan(p1, scan_rows, model, n_groups, w_row, g_row, bucket_of_asset, n_buckets, with_cat_frac=need_all)
        info["scan_seconds"] = round(time.time() - t0, 1)
        info["scan_rows"] = int(len(scan_rows))
    else:
        t0 = time.time()
        # 沒有模型：只掃規則（用均勻分數當模型的佔位，之後不採用）
        class _Zero:
            def predict(self, X):
                return np.zeros(len(X))
        st = s3_scan(p1, scan_rows, _Zero(), n_groups, w_row, g_row, bucket_of_asset, n_buckets, with_cat_frac=need_all)
        info["scan_seconds"] = round(time.time() - t0, 1)
    loc = np.full(n, -1, np.int64)
    loc[scan_rows] = np.arange(len(scan_rows))
    if not np.array_equal(st["in_set"][loc[va_rows]], in_cand[va_rows]) or not np.array_equal(st["n_cand"], cand_n[jd.week[scan_rows]]):
        raise AssertionError("掃描得到的候選集與候選矩陣不一致")
    week_s = jd.week[scan_rows]
    cat_s = cat_prim[scan_rows]
    cal_pos = loc[va_rows]
    sel_res = choice_calibrate(st, week_s, cat_s, None, 3, RANK_K["S3"], 1, S3_RULES, cal_pos, cal_pos, True)  # 選規則：校準期交叉擬合
    rule_nll = {r: float(-sel_res[f"lp_{r}"].mean()) for r in S3_RULES} if len(cal_pos) else {r: 0.0 for r in S3_RULES}
    rule = min(rule_nll, key=lambda k: (rule_nll[k], S3_RULES.index(k)))
    info["rule_cal_nll"] = {k: round(v, 4) for k, v in rule_nll.items()}
    info["rule_selected_this_run"] = rule
    rule = locked_rule or rule
    info["rule"] = rule
    ev_scan_pos = loc[score_rows]
    res = choice_calibrate(st, week_s, cat_s, None, 3, RANK_K["S3"], 1, S3_RULES, cal_pos, ev_scan_pos, per.crossfit)
    lp = {k: np.full(n, np.nan) for k in ("L0", "L1", "model")}
    gate = {k: np.full(n, np.nan) for k in ("L0", "L1", "model")}
    br_ev = o.has_buy[score_rows]
    r_ev = score_rows[br_ev]
    # 注意：校準後的 lp 是對「實際結果」算的，只對有買進的列有意義
    ic = in_cand[r_ev]
    nc = cand_n[jd.week[r_ev]].astype(float)
    with np.errstate(divide="ignore"):
        lp0 = np.where(nc > 0, np.where(ic, np.log1p(-q0) - np.log(np.maximum(nc, 1)), np.log(q0) + np.log(sh0[np.maximum(cat_prim[r_ev], 0)])), np.log(sh0[np.maximum(cat_prim[r_ev], 0)]))
    lp["L0"][r_ev] = floor_lp(lp0, nc + 3)
    gate["L0"][r_ev] = np.where(nc > 0, np.where(ic, np.log1p(-q0), np.log(q0)), 0.0)
    lp["L1"][r_ev] = res[f"lp_{rule}"][br_ev]
    gate["L1"][r_ev] = res["gate"][br_ev]
    if model is not None:
        lp["model"][r_ev] = res["lp_model"][br_ev]
        gate["model"][r_ev] = res["gate"][br_ev]
        info["model"] = "L3_ranker"
    else:
        lp["model"][r_ev] = lp["L1"][r_ev]
        gate["model"][r_ev] = gate["L1"][r_ev]
    if model is not None:
        info.update(temperature_info(res["j"]))
    out: dict[str, Any] = {"lp": lp, "gate": gate, "info": info, "rule": rule, "cand_n": cand_n, "in_cand": in_cand, "cat_prim": cat_prim}
    if need_all and model is None:  # 丟棄規則：沒有排序模型，衍生用的類別機率退回訓練期主要買進的類別比例（常數）
        shares = np.bincount(cat_prim[tr_rows], minlength=3)[:3].astype(float) + 0.5
        shares /= shares.sum()
        pfund, pbond = np.full(n, np.nan), np.full(n, np.nan)
        pfund[score_rows], pbond[score_rows] = shares[1], shares[2]
        out["pfund"], out["pbond"] = pfund, pbond
        info["derived_note"] = "S3 被丟棄：pfund、pbond 用訓練期的常數比例"
    if need_all and model is not None:
        jj = res["j"].astype(int)
        q = res["q"]
        pf = (1 - q) * st["cat_frac"][ev_scan_pos, jj, 1] + q * res["share1"]
        pb = (1 - q) * st["cat_frac"][ev_scan_pos, jj, 2] + q * res["share2"]
        pfund, pbond = np.full(n, np.nan), np.full(n, np.nan)
        pfund[score_rows], pbond[score_rows] = pf, pb
        out["pfund"], out["pbond"] = pfund, pbond
        cf_f, cf_b = np.full(n, np.nan), np.full(n, np.nan)  # 候選內（不含 OTHER）基金、債券占 softmax 質量的比例：學習式閘的衍生用
        cf_f[score_rows], cf_b[score_rows] = st["cat_frac"][ev_scan_pos, jj, 1], st["cat_frac"][ev_scan_pos, jj, 2]
        out["cf_fund"], out["cf_bond"] = cf_f, cf_b
        if "bsum" in st:
            jg = np.zeros(n_groups, int)
            qg, shg = np.zeros(n_groups), np.zeros((n_groups, 3))
            wsum = np.zeros(n_groups)
            gi = g_row[score_rows]
            ok = gi >= 0
            jg[gi[ok]], qg[gi[ok]] = jj[ok], q[ok]
            for c in range(3):
                shg[gi[ok], c] = res[f"share{c}"][ok]
            wsum = np.bincount(gi[ok], weights=w_row[score_rows][ok], minlength=n_groups)
            exp_b = (1 - qg)[:, None] * st["bsum"][np.arange(n_groups), jg, :]
            # OTHER 質量（依類別）加到「其餘」桶：桶編號 = TOP_ASSETS + 類別
            for c in range(3):
                exp_b[:, TOP_ASSETS + c] += qg * shg[:, c] * wsum
            out["bucket_expected"] = exp_b
    return out


# ---------------------------------------------------------------------------------------------
# S5、S6：持股的特徵
# ---------------------------------------------------------------------------------------------


def holding_feats(jd: JointData, p1: RowP1, rows: np.ndarray, p: np.ndarray) -> np.ndarray:
    """持倉表位置 p 的持股，在面板列 rows（一對一）的特徵：報酬、部位年齡、市值、占比、名次、持股數、類別、自己對這檔的買賣歷史。全部截至第 t 週。"""
    H = jd.H
    cid, t = jd.cid[rows], jd.week[rows]
    a = H.isin[p]
    n_b, last_b = p1.pi_buy.query(cid, a, t)
    n_s, last_s = p1.pi_sell.query(cid, a, t)
    cols = [H.ret[p], np.abs(H.ret[p]), H.age[p], np.log1p(np.maximum(H.value[p], 0.0)), H.share[p], H.rank[p], H.n_in_row[p], H.cat[p], H.cost_open[p],
            np.log1p(n_b), np.where(n_b > 0, t - last_b, np.nan), np.log1p(n_s), np.where(n_s > 0, t - last_s, np.nan)]
    return np.column_stack(cols).astype(np.float32)


def s5_pairs(jd: JointData, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return jd.H.pairs(jd.cid[rows], jd.week[rows])


def s5_matrix(jd: JointData, p1: RowP1, rows: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
    r = rows[u]
    return np.hstack([holding_feats(jd, p1, r, p), jd.beh[r]])


S5_NAMES = [*S5_FEATURES, *fm.BEH]


def s5_rule_keys(jd: JointData, p1: RowP1, rows: np.ndarray, u: np.ndarray, p: np.ndarray) -> dict[str, list[np.ndarray]]:
    H = jd.H
    r = rows[u]
    a = H.isin[p]
    n_b, last_b = p1.pi_buy.query(jd.cid[r], a, jd.week[r])
    wsl = np.where(n_b > 0, jd.week[r] - last_b, np.nan)
    return {"value": [H.value[p]], "recent_buy": [np.where(np.isnan(wsl), -1e9, -wsl)], "gain": [H.ret[p]], "loss": [-H.ret[p]], "oldest": [H.age[p]]}


def s5_stage(jd: JointData, p1: RowP1, per: Period, locked_rule: str | None = None) -> dict[str, Any]:
    """S5：有賣出的列上，主要賣出的持股。選項 = 週末持有的部位 ∪ {OTHER_SELL}（賣出的 ISIN 不在重建的持倉裡；0 檔持股 = 確定）。
    回傳每列（長度 n，其他 NaN）的 lp[層]、gate[層]。"""
    o, n = jd.out, jd.n
    sell = o.has_sell
    tr_rows = np.flatnonzero(sell & per.train & (jd.n_hold >= 1))
    va_rows = np.flatnonzero(sell & per.cal & (jd.n_hold >= 1))
    tr_pos = tr_rows[jd.prim_pos[tr_rows] >= 0]
    n_cl = int(len(np.unique(jd.cluster[tr_pos]))) if len(tr_pos) else 0
    dropped = len(tr_pos) < DROP_MIN_EVENTS or n_cl < DROP_MIN_CLUSTERS
    info: dict[str, Any] = {"train_events": int(len(tr_pos)), "train_clusters": n_cl, "cal_events": int((jd.prim_pos[va_rows] >= 0).sum()), "dropped": bool(dropped)}
    ev_rows = np.flatnonzero(sell & per.ev)
    cal_all = np.flatnonzero(sell & per.cal)
    scan_rows = np.union1d(cal_all, ev_rows)
    cert = jd.n_hold[scan_rows] == 0
    nz = scan_rows[~cert]
    in_pos = jd.prim_pos >= 0
    q0 = float((~in_pos[tr_rows]).mean()) if len(tr_rows) else 0.2
    q0 = (q0 * len(tr_rows) + 0.5) / (len(tr_rows) + 1.0)
    info["train_other_rate"] = round(q0, 4)
    info["certain_other_rows_ev"] = int((jd.n_hold[ev_rows] == 0).sum())
    model = None
    if not dropped and len(va_rows):
        t0 = time.time()
        feature_names_ok(S5_NAMES)

        def pairset(rows):
            u, p = s5_pairs(jd, rows)
            truth = p == jd.prim_pos[rows][u]
            hasp = np.bincount(u[truth], minlength=len(rows)) > 0
            keep = hasp[u]
            return u[keep], p[keep], truth[keep], rows

        utr, ptr, ytr, _ = pairset(tr_rows)
        uva, pva, yva, _ = pairset(va_rows)
        Xtr, Xva = s5_matrix(jd, p1, tr_rows, utr, ptr), s5_matrix(jd, p1, va_rows, uva, pva)
        bst, it = fm.fit_gbm(Xtr, ytr.astype(np.int8), Xva, yva.astype(np.int8), S5_NAMES)
        model = (bst, it)
        info["gbm_rounds"] = int(it)
        info["fit_seconds"] = round(time.time() - t0, 1)
        info["train_pairs"] = int(len(ytr))
    # 掃描
    u, p = s5_pairs(jd, nz)
    truth = p == jd.prim_pos[nz][u]
    score = None
    if model is not None:
        score = model[0].predict(s5_matrix(jd, p1, nz, u, p), num_iteration=model[1], raw_score=True)
    else:
        score = np.zeros(len(u))
    stn = pair_stats(u, len(nz), truth, score, s5_rule_keys(jd, p1, nz, u, p))
    # 補上 0 檔持股的列（確定）：把統計擴成 scan_rows 的長度
    full: dict[str, Any] = {}
    for k, v in stn.items():
        shape = (len(scan_rows),) + v.shape[1:]
        fill = -1 if k.startswith("b_") else 0
        arr = np.full(shape, fill, dtype=v.dtype)
        arr[~cert] = v
        full[k] = arr
    loc = np.full(n, -1, np.int64)
    loc[scan_rows] = np.arange(len(scan_rows))
    week_s = jd.week[scan_rows]
    bucket = np.digitize(jd.n_hold[scan_rows], S5_BUCKET_EDGES).astype(np.int64)
    cat0 = np.zeros(len(scan_rows), np.int64)
    cal_pos = loc[cal_all]
    cert_all = cert
    if "s_true" not in full:
        full["s_true"] = np.zeros(len(scan_rows))
        full["logz"] = np.zeros((len(scan_rows), len(TEMPS)))
    kw = dict(st=full, week=week_s, cat_other=cat0, bucket=bucket, n_other_cats=1, K=RANK_K["S5"], n_buckets=len(S5_BUCKET_EDGES) + 1, rules=S5_RULES, certain_other=cert_all)
    cal_nc = cal_pos[~cert_all[cal_pos]]
    sel_res = choice_calibrate(cal_idx=cal_nc, ev_idx=cal_nc, crossfit=True, **kw)
    rule_nll = {r: float(-sel_res[f"lp_{r}"].mean()) for r in S5_RULES} if len(cal_nc) else {r: 0.0 for r in S5_RULES}
    rule = min(rule_nll, key=lambda k: (rule_nll[k], S5_RULES.index(k)))
    info["rule_cal_nll"] = {k: round(v, 4) for k, v in rule_nll.items()}
    info["rule_selected_this_run"] = rule
    rule = locked_rule or rule
    info["rule"] = rule
    ev_pos = loc[ev_rows]
    res = choice_calibrate(cal_idx=cal_nc, ev_idx=ev_pos, crossfit=per.crossfit, **kw)
    lp = {k: np.full(n, np.nan) for k in ("L0", "L1", "model")}
    gate = {k: np.full(n, np.nan) for k in ("L0", "L1", "model")}
    ce = jd.n_hold[ev_rows] == 0
    nh = jd.n_hold[ev_rows].astype(float)
    isin_pos = in_pos[ev_rows]
    lp0 = np.where(ce, 0.0, np.where(isin_pos, np.log1p(-q0) - np.log(np.maximum(nh, 1)), np.log(q0)))
    lp["L0"][ev_rows] = np.where(ce, 0.0, floor_lp(lp0, nh + 1))
    gate["L0"][ev_rows] = np.where(ce, 0.0, np.where(isin_pos, np.log1p(-q0), np.log(q0)))
    lp["L1"][ev_rows] = res[f"lp_{rule}"]
    gate["L1"][ev_rows] = res["gate"]
    if model is not None:
        lp["model"][ev_rows] = res["lp_model"]
        gate["model"][ev_rows] = res["gate"]
        info["model"] = "L3_GBM"
        info.update(temperature_info(res["j"]))
    else:
        lp["model"][ev_rows] = lp["L1"][ev_rows]
        gate["model"][ev_rows] = gate["L1"][ev_rows]
        info["model"] = "L1（捨棄規則）"
    return {"lp": lp, "gate": gate, "info": info, "rule": rule}


# ---------------------------------------------------------------------------------------------
# 條件階段（S2 到 S6）整合：主要設計與滾動季折共用
# ---------------------------------------------------------------------------------------------

TIERS = ("L0", "L1", "model")


def s6_counts(jd: JointData) -> np.ndarray:
    """自己過去賣出比例區間的次數（第 t 週含以前；事件週 = 目標週 s，原點週 s − 1 已知）。"""
    if not hasattr(jd, "_s6c"):
        ok = jd.s6_bin >= 0
        bm = np.full(jd.B.shape, -1, np.int8)
        bm[jd.cid[ok], jd.week[ok] + 1] = jd.s6_bin[ok]
        jd._s6c = own_counts(bm, 3, jd.cid, jd.week)
    return jd._s6c


def run_conditional(jd: JointData, p1: RowP1, per: Period, need_all: bool, locked: dict[str, Any] | None, p_trade: np.ndarray | None = None) -> dict[str, Any]:
    """S2 到 S6。need_all：S2、S3（pfund、pbond）、S4 對校準期與評估期的全部列給機率（衍生指標用）；否則只給各階段母體內的評估列。
    回傳 lp[階段][層]（長度 n，其他 NaN）、gate、各階段資訊、衍生用的陣列。"""
    o, n = jd.out, jd.n
    lk = locked or {}
    ev_rows, cal_rows = np.flatnonzero(per.ev), np.flatnonzero(per.cal)
    all_rows = np.union1d(ev_rows, cal_rows) if need_all else ev_rows
    lp: dict[str, dict[str, np.ndarray]] = {s: {t: np.full(n, np.nan) for t in TIERS} for s in STAGES[1:]}
    info: dict[str, Any] = {}
    out: dict[str, Any] = {"lp": lp, "info": info}

    def put(stage: str, P: dict[str, np.ndarray], rows: np.ndarray, y: np.ndarray) -> None:
        for t in TIERS:
            lp[stage][t][rows] = stage_lp(P[t], np.where(y[rows] >= 0, y[rows], -1))

    # S2
    y2 = jd.y_class.astype(np.int64)
    pop2 = y2 >= 0
    pr2 = all_rows if need_all else all_rows[pop2[all_rows]]
    x2 = lambda r: np.hstack([jd.beh[r], jd.own[r]])  # noqa: E731
    r2 = tab_stage("S2", jd, per, x2, [*fm.BEH, *fp.OWN_HISTORY], y2, pop2, jd.own[:, 2:5], 3, pr2, lk.get("S2", {}).get("model"))
    put("S2", r2["P"], pr2, y2)
    info["S2"] = {**r2["info"], "locked_model": lk.get("S2", {}).get("model")}
    p_buy, p_sell = np.full(n, np.nan), np.full(n, np.nan)
    pm = r2["P"]["model"]
    p_buy[pr2], p_sell[pr2] = pm[:, 0] + pm[:, 2], pm[:, 1] + pm[:, 2]
    out["p_buy"], out["p_sell"] = p_buy, p_sell
    out["P2"] = (pr2, r2["P"])
    # S4
    tr_buy = o.has_buy & per.train
    la_tr = np.log(o.buy_amt[tr_buy]) if tr_buy.any() else np.zeros(1)
    edges = amount_edges(la_tr)
    y4 = amount_bin(o.buy_amt, edges).astype(np.int64)
    bin_val = np.array([float(np.exp(np.median(la_tr[amount_bin(o.buy_amt[tr_buy], edges) == b]))) if (amount_bin(o.buy_amt[tr_buy], edges) == b).any() else np.nan for b in range(S4_BINS)])
    ybt = amount_bin(o.buy_amt[tr_buy], edges)
    bin_mean = np.array([float(o.buy_amt[tr_buy][ybt == b].mean()) if (ybt == b).any() else np.nan for b in range(S4_BINS)])  # 修訂 A1：訓練期各區間買進金額的算術平均（貨幣單位）
    out["edges"], out["bin_val"], out["bin_mean"] = edges, bin_val, bin_mean
    c4 = own_counts(amount_bin(jd.B.ravel(), edges).reshape(jd.B.shape), S4_BINS, jd.cid, jd.week)
    pr4 = all_rows if need_all else all_rows[o.has_buy[all_rows]]
    x4 = lambda r: np.hstack([jd.beh[r], jd.amt_feat[r]])  # noqa: E731
    r4 = tab_stage("S4", jd, per, x4, [*fm.BEH, *fl.AMT], y4, o.has_buy, c4, S4_BINS, pr4, lk.get("S4", {}).get("model"))
    put("S4", r4["P"], pr4, y4)
    info["S4"] = {**r4["info"], "locked_model": lk.get("S4", {}).get("model"), "edges_log_amount": [round(float(e), 4) for e in edges], "bin_value_median": [round(float(v), 1) for v in bin_val], "bin_value_mean": [round(float(v), 1) for v in bin_mean]}
    e_amt = np.full(n, np.nan)
    e_amt[pr4] = r4["P"]["model"] @ np.nan_to_num(bin_val)
    out["e_amt"] = e_amt
    e_amt_mean = np.full(n, np.nan)
    e_amt_mean[pr4] = r4["P"]["model"] @ np.nan_to_num(bin_mean)
    out["e_amt_mean"] = e_amt_mean
    if need_all:
        out["p4_expected_bin"] = np.full(n, np.nan)
        out["p4_expected_bin"][pr4] = r4["P"]["model"] @ np.arange(1, S4_BINS + 1)
        out["p4_L1_expected_bin"] = np.full(n, np.nan)
        out["p4_L1_expected_bin"][pr4] = r4["P"]["L1"] @ np.arange(1, S4_BINS + 1)
    out["y4"] = y4
    out["P4"] = (pr4, r4["P"])
    # S6
    pop6 = jd.s6_bin >= 0
    pr6 = ev_rows[pop6[ev_rows]]
    y6 = jd.s6_bin.astype(np.int64)
    x6 = lambda r: np.hstack([jd.beh[r], holding_feats(jd, p1, r, jd.prim_pos[r])])  # noqa: E731
    r6 = tab_stage("S6", jd, per, x6, S5_NAMES, y6, pop6, s6_counts(jd), 3, pr6, lk.get("S6", {}).get("model"))
    put("S6", r6["P"], pr6, y6)
    info["S6"] = {**r6["info"], "locked_model": lk.get("S6", {}).get("model")}
    # S5
    r5 = s5_stage(jd, p1, per, lk.get("S5", {}).get("rule"))
    for t in TIERS:
        lp["S5"][t] = r5["lp"][t]
    out["gate5"] = r5["gate"]
    info["S5"] = {**r5["info"], "locked_rule": lk.get("S5", {}).get("rule")}
    # S3
    kw: dict[str, Any] = {}
    if need_all:
        ev_main = ev_rows[~jd.is_dh[ev_rows]]
        wk_ev = np.unique(jd.week[ev_main])
        g_row = np.zeros(n, np.int64)
        g_row[ev_rows] = np.clip(np.searchsorted(wk_ev, jd.week[ev_rows]), 0, len(wk_ev) - 1)
        w_row = np.zeros(n)
        if p_trade is not None:
            w_row[ev_main] = p_trade[ev_main] * p_buy[ev_main]
        trb = np.flatnonzero(tr_buy)
        cnt = np.bincount(o.buy_prim[trb], minlength=jd.A)
        top = np.lexsort((np.arange(jd.A), -cnt))[:TOP_ASSETS]
        boa = (TOP_ASSETS + np.clip(jd.cat_of, 0, 2)).astype(np.int64)
        boa[top] = np.arange(len(top))
        kw = dict(w_row=w_row, g_row=g_row, n_groups=len(wk_ev), bucket_of_asset=boa, n_buckets=TOP_ASSETS + 3)
        out["d3"] = {"weeks": wk_ev, "bucket_of_asset": boa, "top_assets": top, "n_buckets": TOP_ASSETS + 3}
    pr3 = all_rows if need_all else all_rows[o.has_buy[all_rows]]
    r3 = s3_stage(jd, p1, per, pr3, need_all, locked_rule=lk.get("S3", {}).get("rule"), **kw)
    for t in TIERS:
        lp["S3"][t] = r3["lp"][t]
    out["gate3"] = r3["gate"]
    info["S3"] = {**r3["info"], "locked_rule": lk.get("S3", {}).get("rule")}
    for k in ("pfund", "pbond", "bucket_expected"):
        if k in r3:
            out[k] = r3[k]
    for k in ("cf_fund", "cf_bond"):
        if k in r3:
            out[k] = r3[k]
    out["in_cand"] = r3["in_cand"]
    if need_all:
        gs = gate_stage(jd, p1, per, all_rows, lk.get("S3gate", {}).get("best"))
        out["gate_stage"] = gs
        info["S3gate"] = gs["info"]
    out["selected"] = {"S2": {"model": r2["info"].get("model_selected_this_run")}, "S3": {"rule": r3["rule"]}, "S4": {"model": r4["info"].get("model_selected_this_run")},
                       "S5": {"rule": r5["rule"]}, "S6": {"model": r6["info"].get("model_selected_this_run")}}
    if need_all:
        out["selected"]["S3gate"] = {"best": gs["best"]}
    return out


# ---------------------------------------------------------------------------------------------
# S3-gate（次要，修訂 A4）：買進的主要資產是否在候選集裡；不在 → 哪一類 OTHER。學習式的 OTHER 閘 vs 登錄的常數閘
# ---------------------------------------------------------------------------------------------

S3GATE_CLASSES = ("IN_CANDIDATES", "OTHER_stock", "OTHER_fund", "OTHER_bond")
S3GATE_TIERS = ("constant", "rule", "model")
S3GATE_NAMES = [*fm.BEH, "g_own_in", "g_own_os", "g_own_of", "g_own_ob", "g_own_n", "g_ncand", "g_nfund", "g_nbond", "g_mk_os", "g_mk_of", "g_mk_ob", "g_mk_logn"]


def gate_labels(jd: JointData, p1: "RowP1") -> tuple[np.ndarray, np.ndarray]:
    """有買進的列：0 = 主要買進的資產在候選集內、1 到 3 = OTHER_stock／fund／bond；其他 −1。另回傳每週候選集的（總數、基金數、債券數）。"""
    cm = p1.tabs.candidate_matrix(N_BACK, p1.ctx.price)
    o = jd.out
    y = np.full(jd.n, -1, np.int64)
    hb = np.flatnonzero(o.has_buy)
    inc = cm[o.buy_prim[hb], jd.week[hb]]
    cat = np.clip(jd.cat_of[o.buy_prim[hb]], 0, 2)
    y[hb] = np.where(inc, 0, 1 + cat)
    cand = np.stack([cm.sum(0), cm[jd.cat_of == 1].sum(0), cm[jd.cat_of == 2].sum(0)], axis=1).astype(np.float32)
    return y, cand


def gate_market(jd: JointData, y: np.ndarray, W: int) -> np.ndarray:
    """(週, 4)：原點週 t 之前（目標週 ≤ t）最近 13 個目標週，非 DH 的買進列裡 OTHER_stock／fund／bond 的比率與 log(1 + 買進列數)。全部只用到第 t 週。"""
    m = (y >= 0) & ~jd.is_dh
    cnt = np.bincount((jd.week[m] + 1) * 4 + y[m], minlength=(W + 2) * 4).reshape(W + 2, 4).astype(np.float64)
    C = np.concatenate([np.zeros((1, 4)), np.cumsum(cnt, axis=0)])  # C[k] = 目標週 < k 的累計
    t = np.arange(W)
    s = C[t + 1] - C[np.maximum(t - 12, 0)]
    tot = s.sum(1)
    return np.column_stack([s[:, 1:] / np.maximum(tot, 1.0)[:, None], np.log1p(tot)]).astype(np.float32)


def shift_fit(logp: np.ndarray, y: np.ndarray) -> np.ndarray:
    """多類的先驗位移校準：找 b（第 0 類固定為 0）使 softmax(log p + b) 在校準列上的負對數似然最小。"""
    from scipy.optimize import minimize

    idx = np.arange(len(y))

    def f(b3: np.ndarray) -> float:
        z = logp + np.r_[0.0, b3]
        m = z.max(1)
        return float(np.mean(m + np.log(np.exp(z - m[:, None]).sum(1)) - z[idx, y]))

    return np.r_[0.0, minimize(f, np.zeros(logp.shape[1] - 1), method="BFGS").x]


def shift_apply(logp: np.ndarray, b: np.ndarray) -> np.ndarray:
    z = logp + b
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def gate_stage(jd: JointData, p1: "RowP1", per: Period, pred_rows: np.ndarray, locked_best: str | None = None) -> dict[str, Any]:
    """三層：constant = 登錄的 v1 常數閘（校準期的 OTHER 比例，Laplace 平滑）；rule = 客戶自己過去的閘結果往校準期全體比例收縮（強度由校準期選）；
    model = 多類 GBM（行為特徵 + 自己的閘歷史 + 候選集描述 + 近 13 週市場 OTHER 比率）再用校準期做先驗位移校準。val 階段全部用週奇偶交叉擬合。"""
    feature_names_ok(S3GATE_NAMES)
    y, cand = gate_labels(jd, p1)
    market = gate_market(jd, y, jd.W)
    hb = np.flatnonzero(y >= 0)
    bm = np.full(jd.B.shape, -1, np.int8)
    bm[jd.cid[hb], jd.week[hb] + 1] = y[hb]
    counts = own_counts(bm, 4, jd.cid, jd.week)
    tr, va = np.flatnonzero((y >= 0) & per.train), np.flatnonzero((y >= 0) & per.cal)

    def xfn(r: np.ndarray) -> np.ndarray:
        w = jd.week[r]
        return np.hstack([jd.beh[r], counts[r], counts[r].sum(1, keepdims=True), cand[w], market[w]])

    n_cl = int(len(np.unique(jd.cluster[tr]))) if len(tr) else 0
    dropped = len(tr) < DROP_MIN_EVENTS or n_cl < DROP_MIN_CLUSTERS or len(va) == 0
    info: dict[str, Any] = {"train_events": int(len(tr)), "train_clusters": n_cl, "cal_events": int(len(va)), "dropped_model": bool(dropped), "classes": list(S3GATE_CLASSES),
                            "train_rates": [round(float((y[tr] == k).mean()), 4) for k in range(4)] if len(tr) else None, "cal_rates": [round(float((y[va] == k).mean()), 4) for k in range(4)] if len(va) else None}

    def const_p(ci: np.ndarray) -> np.ndarray:
        q, sh = other_gate(y[ci] > 0, y[ci] - 1, 3)
        return np.r_[1.0 - q, q * sh]

    def const_fit(ci, ei):
        return np.tile(const_p(ci), (len(ei), 1))

    def rule_fit(ci, ei):
        p0 = const_p(ci)
        nl = {a: float(nll_rows(dirichlet(counts[ci], p0, a), y[ci]).mean()) for a in SHRINK_GRID}
        a = min(nl, key=nl.get)
        return dirichlet(counts[ei], p0, a)

    fits: dict[str, Any] = {"constant": const_fit, "rule": rule_fit}
    loc = np.full(jd.n, -1, np.int64)
    loc[pred_rows] = np.arange(len(pred_rows))
    if not dropped:
        t0 = time.time()
        bst, it = fm.fit_gbm(xfn(tr), y[tr], xfn(va), y[va], S3GATE_NAMES, objective="multiclass", num_class=4)
        raw = np.zeros((len(pred_rows), 4))
        for a0 in range(0, len(pred_rows), 400_000):
            raw[a0:a0 + 400_000] = bst.predict(xfn(pred_rows[a0:a0 + 400_000]), num_iteration=it).reshape(-1, 4)
        raw = floor_mix(raw)
        info["gbm_rounds"], info["fit_seconds"] = int(it), round(time.time() - t0, 1)
        info["model_uncalibrated_cal_nll"] = round(float(nll_rows(raw[loc[va]], y[va]).mean()), 5)

        def model_fit(ci, ei):
            b = shift_fit(np.log(raw[loc[ci]]), y[ci])
            return shift_apply(np.log(raw[loc[ei]]), b)
        fits["model"] = model_fit
    else:
        fits["model"] = rule_fit
    sel_nll, P = {}, {}
    for t, fn_ in fits.items():
        sel_nll[t] = float(nll_rows(floor_mix(crossfit_apply(fn_, va, va, jd.week, True)), y[va]).mean()) if len(va) else float("nan")  # 選擇用：校準期交叉擬合
        P[t] = floor_mix(crossfit_apply(fn_, va, pred_rows, jd.week, per.crossfit))
    best = min(S3GATE_TIERS, key=lambda k: (sel_nll[k], S3GATE_TIERS.index(k)))
    info["cal_nll_by_tier"] = {k: round(v, 5) for k, v in sel_nll.items()}
    info["best_selected_this_run"] = best
    info["locked_best"] = locked_best
    return {"P": P, "y": y, "pred_rows": pred_rows, "info": info, "best": best}


def gate_report(jd: JointData, per: Period, cond: dict[str, Any], reps: int) -> dict[str, Any]:
    """次要：S3-gate 三層的對數損失（含區間）、用各層閘的條件聯合。main（非 DH）。"""
    g = cond["gate_stage"]
    y, pr = g["y"], g["pred_rows"]
    loc = np.full(jd.n, -1, np.int64)
    loc[pr] = np.arange(len(pr))
    ev_rows = np.flatnonzero(per.ev & ~jd.is_dh)
    br = ev_rows[y[ev_rows] >= 0]
    boot = fm.Boot(jd.cluster[br], reps)
    nll = {t: -np.log(g["P"][t][loc[br], y[br]]) for t in S3GATE_TIERS}
    est = {t: boot.mean(nll[t]) for t in S3GATE_TIERS}
    out: dict[str, Any] = {"info": g["info"], "rows": int(len(br)), "mean_gate_nll_nats": {t: J(e) for t, e in est.items()}, "mean_gate_nll_bits": {t: J(bits(e)) for t, e in est.items()}}
    for lab, a, b in (("rule_vs_constant", "constant", "rule"), ("model_vs_constant", "constant", "model"), ("model_vs_rule", "rule", "model")):
        d = est[a] - est[b]
        out[lab] = {"gain_nats": J(d), "rel": J(fl.rel_est(est[a], est[b])), "learned_is_worse": bool(d.ci()[1] < 0)}
    out["beats_constant"] = {t: bool((est["constant"] - est[t]).ci()[0] > 0) for t in ("rule", "model")}
    # 條件聯合（次要）：S3 的閘項換成各層學習式的閘；候選內的部分不變
    lp = cond["lp"]
    trade = ev_rows[jd.y_trade[ev_rows] == 1]
    glog = {t: np.full(jd.n, np.nan) for t in S3GATE_TIERS}
    bs = pr[y[pr] >= 0]
    for t in S3GATE_TIERS:
        glog[t][bs] = np.log(g["P"][t][loc[bs], y[bs]])
    inset = cond["in_cand"]
    joint: dict[str, Any] = {}
    for t in S3GATE_TIERS:
        lp3 = {}
        for tier in ("L1", "model"):
            within = np.minimum(np.where(inset, lp["S3"][tier] - cond["gate3"][tier], 0.0), 0.0)
            lp3[tier] = np.maximum(glog[t] + within, math.log(EPS_FLOOR))
        lp3["L0"] = lp["S3"]["L0"]
        lp2 = {**lp, "S3": lp3}
        jr = joint_report(jd, lp2, trade, reps)
        joint[t] = {"mean_cond_nll_nats": jr["mean_cond_nll_nats"], "model_vs_rule": jr["model_vs_rule"], "model_vs_L0": jr["model_vs_L0"]}
    out["secondary_conditional_joint_with_gate"] = joint
    return out


def gate_derived_arms(cond: dict[str, Any], jd: JointData, pt: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """D1、D2 用學習式的閘重算：P(基金) = P_gate(IN)·P(S3 為基金 | 候選內) + P_gate(OTHER_fund)。回傳 {指標: {臂名: 全長陣列（只有校準期與評估期的列有值）}}。"""
    if "cf_fund" not in cond:
        return {}
    g = cond["gate_stage"]
    pr = g["pred_rows"]
    out: dict[str, dict[str, np.ndarray]] = {"D1": {}, "D2": {}}
    for t in ("rule", "model"):
        P = g["P"][t]
        for key, cf, k in (("D1", "cf_fund", 2), ("D2", "cf_bond", 3)):
            a = np.full(jd.n, np.nan)
            a[pr] = pt[pr] * cond["p_buy"][pr] * (P[:, 0] * cond[cf][pr] + P[:, k])
            out[key][f"derived_learned_gate_{t}"] = a
    return out


# ---------------------------------------------------------------------------------------------
# 評估：階段、聯合（標題）
# ---------------------------------------------------------------------------------------------


def J(x: Any) -> Any:
    """遞迴轉成可寫成 JSON 的物件（Est → {value, lo, hi}）。"""
    if isinstance(x, fm.Est):
        return {k: (None if not math.isfinite(v) else round(float(v), 6)) for k, v in x.to_dict().items()}
    if isinstance(x, dict):
        return {str(k): J(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [J(v) for v in x]
    if isinstance(x, np.ndarray):
        return J(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def bits(e: fm.Est) -> fm.Est:
    return fl.scale(e, 1.0 / math.log(2.0))


def compare_tiers(est: dict[str, fm.Est]) -> dict[str, Any]:
    """est：各層的平均負對數似然（越小越好）。差 = 較簡單 − 較複雜（正值 = 較複雜者較好）。"""
    out: dict[str, Any] = {}
    for lab, a, b in (("model_vs_rule", "L1", "model"), ("model_vs_L0", "L0", "model"), ("rule_vs_L0", "L0", "L1")):
        d = est[a] - est[b]
        rel = fl.rel_est(est[a], est[b])
        out[lab] = {"gain_nats": J(d), "gain_bits": J(bits(d)), "rel": J(rel), "model_worse": bool(d.ci()[1] < 0)}
    return out


def stage_report(jd: JointData, lp: dict[str, dict[str, np.ndarray]], gate: dict[str, dict[str, np.ndarray]], rows: np.ndarray, reps: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in STAGES[1:]:
        r = rows[~np.isnan(lp[s]["model"][rows])]
        if len(r) == 0:
            out[s] = {"n": 0}
            continue
        boot = fm.Boot(jd.cluster[r], reps)
        est = {t: boot.mean(-lp[s][t][r]) for t in TIERS}
        d = {"n": int(len(r)), "clusters": int(len(np.unique(jd.cluster[r]))), "mean_nll_nats": {t: J(e) for t, e in est.items()}, "mean_nll_bits": {t: J(bits(e)) for t, e in est.items()},
             **compare_tiers(est)}
        gk = "gate3" if s == "S3" else ("gate5" if s == "S5" else None)
        if gk and gate.get(gk):
            g = gate[gk]
            d["gate_vs_within"] = {t: {"gate_nll": round(float(-np.nanmean(g[t][r])), 5), "within_nll": round(float(-np.nanmean(lp[s][t][r] - g[t][r])), 5)} for t in TIERS}
        out[s] = d
    return out


def joint_report(jd: JointData, lp: dict[str, dict[str, np.ndarray]], rows: np.ndarray, reps: int) -> dict[str, Any]:
    """標題：有交易的列上的平均條件對數似然（S2 + 買進項 + 賣出項）。rows = 評估期有交易的列（main 或 DH）。"""
    cond = {t: total_from_terms({s: lp[s][t][rows] for s in STAGES[1:]})[0] for t in TIERS}
    boot = fm.Boot(jd.cluster[rows], reps)
    est = {t: boot.mean(-cond[t]) for t in TIERS}
    out: dict[str, Any] = {"rows": int(len(rows)), "clusters": int(len(np.unique(jd.cluster[rows]))), "mean_cond_nll_nats": {t: J(e) for t, e in est.items()},
                           "mean_cond_nll_bits": {t: J(bits(e)) for t, e in est.items()}, **compare_tiers(est)}
    bb = fl.BlockBoot(jd.week[rows], D3_BLOCK, reps)
    est_b = {t: bb.mean(-cond[t]) for t in TIERS}
    out["week_block_bootstrap"] = {lab: {"rel": J(fl.rel_est(est_b[a], est_b[b])), "gain_nats": J(est_b[a] - est_b[b])} for lab, a, b in (("model_vs_rule", "L1", "model"), ("model_vs_L0", "L0", "model"))}
    rel, rel0 = fl.rel_est(est["L1"], est["model"]), fl.rel_est(est["L0"], est["model"])
    out["verdict"] = {"rel_meets_2pct": bool(rel.point >= THRESH["rel_nll"]), "rel_ci_lower_gt0": bool(rel.ci()[0] > 0), "beats_L0": bool(rel0.ci()[0] > 0)}
    out["verdict"]["success"] = bool(all(out["verdict"].values()))
    out["n_s6_skipped_other_sell"] = int((np.isnan(lp["S6"]["model"][rows]) & ~np.isnan(lp["S5"]["model"][rows])).sum())
    return out


def total_report(jd: JointData, lp: dict[str, dict[str, np.ndarray]], lp1: dict[str, np.ndarray], rows: np.ndarray, reps: int) -> dict[str, Any]:
    """含 S1 的聯合對數似然（全部評估列；不是標題）。"""
    tot = {t: total_from_terms({"S1": lp1[t][rows], **{s: lp[s][t][rows] for s in STAGES[1:]}})[1] for t in TIERS}
    boot = fm.Boot(jd.cluster[rows], reps)
    est = {t: boot.mean(-tot[t]) for t in TIERS}
    s1 = {t: boot.mean(-lp1[t][rows]) for t in TIERS}
    return {"rows": int(len(rows)), "mean_total_nll_nats": {t: J(e) for t, e in est.items()}, "mean_total_nll_bits": {t: J(bits(e)) for t, e in est.items()}, **compare_tiers(est),
            "S1": {"mean_nll_nats": {t: J(e) for t, e in s1.items()}, **compare_tiers(s1)}}


# ---------------------------------------------------------------------------------------------
# 衍生指標 vs 專用的一週 GBM（D1、D2、D5）；彙總（D0、D3、D4）
# ---------------------------------------------------------------------------------------------


def dedicated_gbm(jd: JointData, per: Period, pop: np.ndarray, y: np.ndarray) -> dict[str, Any] | None:
    """專用的一週 GBM：同樣的行為特徵、同樣的 GBM 參數與早停、校準期等滲（val 階段交叉擬合）。訓練母體 = pop ∩ 訓練列。"""
    tr, va = np.flatnonzero(pop & per.train), np.flatnonzero(pop & per.cal)
    if len(tr) == 0 or y[tr].sum() == 0 or len(va) == 0 or y[va].sum() == 0:
        return None
    n_cl = int(len(np.unique(jd.cluster[tr][y[tr] == 1])))
    bst, it = fm.fit_gbm(jd.beh[tr], y[tr], jd.beh[va], y[va], list(fm.BEH))
    rows = np.flatnonzero(pop & (per.ev | per.cal))
    raw = np.full(jd.n, np.nan)
    raw[rows] = fl.chunked_predict(lambda ix: bst.predict(jd.beh[ix], num_iteration=it), rows)
    ev_m, cal_m = pop & per.ev, pop & per.cal
    p = np.full(jd.n, np.nan)
    p[np.flatnonzero(ev_m)] = fl.calibrate_eval(raw, y, jd.week, cal_m, ev_m, per.crossfit)
    return {"raw": raw, "p": p, "info": {"train_events": int(y[tr].sum()), "train_clusters": n_cl, "train_rows": int(len(tr)), "gbm_rounds": int(it),
                                         "thin_training": bool(y[tr].sum() < DROP_MIN_EVENTS or n_cl < DROP_MIN_CLUSTERS)}}


def ni_label(cmp: dict[str, Any]) -> dict[str, Any]:
    """三種結果（修訂 A2）：non_inferior = 兩項的區間下界都高於界線；inferior = 任何一項的區間上界低於界線；其餘 inconclusive。區間跨過界線絕不叫「否」。"""
    cap, ll = cmp["capture10_gain_pp"], cmp["logloss_gain_rel"]
    mc, ml = THRESH["ni_capture_pp"], THRESH["ni_logloss_rel"]
    lo_ok = bool(cap["lo"] > mc and ll["lo"] > ml)
    inferior = bool(cap["hi"] < mc or ll["hi"] < ml)
    return {"capture_lo_gt_margin": bool(cap["lo"] > mc), "logloss_rel_lo_gt_margin": bool(ll["lo"] > ml), "capture_hi_lt_margin": bool(cap["hi"] < mc), "logloss_rel_hi_lt_margin": bool(ll["hi"] < ml),
            "label": "non_inferior" if lo_ok else ("inferior" if inferior else "inconclusive"), "non_inferior": lo_ok}


def derived_vs_dedicated(jd: JointData, per: Period, name: str, pop: np.ndarray, y: np.ndarray, d_raw: np.ndarray, reps: int, extra_arms: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    y = y.astype(np.int8)
    ded = dedicated_gbm(jd, per, pop, y)
    out: dict[str, Any] = {"definition": name}
    if ded is None:
        out["status"] = "專用模型訓練資料不足，未比較"
        return out
    out["dedicated_info"] = ded["info"]
    ev_m, cal_m = pop & per.ev, pop & per.cal
    rc = np.full(jd.n, np.nan)
    rc[np.flatnonzero(ev_m)] = fl.calibrate_eval(d_raw, y, jd.week, cal_m, ev_m, per.crossfit)  # 次要：衍生機率再用等滲校準
    ptr = float(y[pop & per.train].mean())
    for pn, dh in (("main", False), ("dh", True)):
        rows = np.flatnonzero(ev_m & (jd.is_dh == dh))
        if len(rows) == 0 or y[rows].sum() == 0:
            continue
        yy, cl, wk = y[rows], jd.cluster[rows], jd.week[rows]
        boot = fm.Boot(cl, reps)
        m_ded = fl.bin_metrics(boot, yy, ded["p"][rows], ded["raw"][rows], wk)
        m_der = fl.bin_metrics(boot, yy, np.clip(d_raw[rows], EPS_FLOOR, 1 - EPS_FLOOR), d_raw[rows], wk)
        m_rc = fl.bin_metrics(boot, yy, rc[rows], d_raw[rows], wk)
        m_l0 = fl.bin_metrics(boot, yy, np.full(len(rows), ptr), np.zeros(len(rows)), wk)
        cmp = fl.compare_bin(m_ded, m_der)
        cmp_rc = fl.compare_bin(m_ded, m_rc)
        ni = ni_label(J(cmp))
        thin = bool(ded["info"]["thin_training"])
        ni["judged"] = not thin  # 修訂 A3：專用模型的訓練事件 < 300（丟棄規則）→ 只描述，不下判定
        ni["verdict"] = ni["label"] if not thin else "descriptive_not_judged"
        out[pn] = {"rows": int(len(rows)), "events": int(yy.sum()), "clusters": int(len(np.unique(cl))), "dedicated": fl.summarize_bin(m_ded), "derived_raw": fl.summarize_bin(m_der),
                   "derived_recalibrated": fl.summarize_bin(m_rc), "chance_train_rate": fl.summarize_bin(m_l0), "derived_minus_dedicated": J(cmp), "derived_recalibrated_minus_dedicated": J(cmp_rc),
                   "non_inferiority": ni, "derived_beats_chance": J(fl.compare_bin(m_l0, m_der))}
        arms: dict[str, Any] = {}
        for an, arr in (extra_arms or {}).items():
            m_a = fl.bin_metrics(boot, yy, np.clip(arr[rows], EPS_FLOOR, 1 - EPS_FLOOR), arr[rows], wk)
            c_a = J(fl.compare_bin(m_ded, m_a))
            arms[an] = {"summary": fl.summarize_bin(m_a), "minus_dedicated": c_a, "label_if_judged": ni_label(c_a)["label"], "mean_pred_over_obs": round(float(np.clip(arr[rows], 0, 1).mean() / max(yy.mean(), 1e-12)), 3)}
        if arms:
            out[pn]["secondary_arms_learned_gate"] = arms
        out[pn]["mean_pred_over_obs"] = {"dedicated": round(float(ded["p"][rows].mean() / yy.mean()), 3), "derived_raw": round(float(d_raw[rows].mean() / yy.mean()), 3)}
    return out


def derive_indicators(p_trade: np.ndarray, p_buy: np.ndarray, p_sell: np.ndarray, p_fund: np.ndarray, p_bond: np.ndarray) -> dict[str, np.ndarray]:
    """由聯合預測直接導出的指標（原始乘積，不再校準）：
    D1 下週首次買基金 = P(交易)·P(類型含買進)·P(S3 ∈ 基金候選 ∪ OTHER_fund)；D2 債券同理；D5 下週有賣出 = P(交易)·P(類型含賣出)。
    D1、D2 只用『主要買進』，下週買進其他檔同時也買基金的情形不算，所以是下界。"""
    return {"D1": p_trade * p_buy * p_fund, "D2": p_trade * p_buy * p_bond, "D5": p_trade * p_sell}


def wape_est(bb: "fl.BlockBoot", pred: np.ndarray, act: np.ndarray) -> fm.Est:
    """每個週一個單位：Σ|預測 − 實際| ÷ Σ實際（pred、act 形狀 (週,) 或 (週, 桶)）。"""
    ae = np.abs(pred - act).reshape(len(pred), -1).sum(1)
    ac = act.reshape(len(act), -1).sum(1)
    return bb.ratio(bb.sums(ae), bb.sums(ac))


def baseline_forecasts(hist_rate: np.ndarray, weeks: np.ndarray, n_t: np.ndarray, const_rate: np.ndarray) -> dict[str, np.ndarray]:
    """hist_rate[w] = 原點週 w 的（每列）實現比例／金額（形狀 (週, 桶) 或 (週,)）；原點週 t 的預測只用 w ≤ t − 1。母體人數 n_t 縮放。"""
    nt = n_t.reshape((-1,) + (1,) * (hist_rate.ndim - 1))
    return {"last_week": hist_rate[weeks - 1] * nt, "mean_4w": np.mean([hist_rate[weeks - j] for j in range(1, 5)], axis=0) * nt, "constant_train_rate": np.broadcast_to(const_rate, hist_rate[weeks].shape) * nt}


def aggregate_report(jd: JointData, per: Period, cond: dict[str, Any], s1: dict[str, Any], reps: int) -> dict[str, Any]:
    """D0 週交易人數（恆等式）、D3 每桶每週的主要買進人數、D4 每週買進總金額；主要（非 DH）母體、測試期的週；週區塊 bootstrap（4 週）。"""
    o, n = jd.out, jd.n
    main = ~jd.is_dh
    ev_rows = np.flatnonzero(per.ev & main)
    weeks = np.unique(jd.week[ev_rows])
    cal_weeks = np.unique(jd.week[per.cal])
    W_ = int(jd.week.max()) + 2
    N_all = np.bincount(jd.week[main], minlength=W_).astype(float)
    pt = s1["P"]["model"]
    bb = fl.BlockBoot(weeks, D3_BLOCK, reps, seed=SEED + 21)
    out: dict[str, Any] = {"weeks": int(len(weeks)), "block_weeks": D3_BLOCK, "calibration_weeks": int(len(cal_weeks))}
    n_t = N_all[weeks]
    # D0
    pred0 = np.bincount(jd.week[ev_rows], weights=pt[ev_rows], minlength=W_)[weeks]
    act0 = np.bincount(jd.week[ev_rows], weights=jd.y_trade[ev_rows].astype(float), minlength=W_)[weeks]
    out["D0_headcount"] = {"note": "恆等式：階段 1 的 S1 模型機率逐週加總，等於 5A 的 P6『M4 機率加總（靜態）』臂，不是新發現", "wape": J(wape_est(bb, pred0, act0)), "mean_pred_over_actual": round(float(pred0.sum() / act0.sum()), 4)}
    # 歷史比率（用全部非 DH 列的週序列；原點週 t 的預測只用 w ≤ t − 1）
    d3 = cond["d3"]
    NB = d3["n_buckets"]
    hb = jd.out.has_buy & main
    bk = d3["bucket_of_asset"][o.buy_prim[hb]]
    cnt_hist = np.bincount(jd.week[hb] * NB + bk, minlength=W_ * NB).reshape(W_, NB).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate_hist = np.where(N_all[:, None] > 0, cnt_hist / N_all[:, None], 0.0)
    trm = per.train & main
    ctr = np.bincount(d3["bucket_of_asset"][o.buy_prim[trm & o.has_buy]], minlength=NB).astype(float) / trm.sum()  # 訓練期每列的主要買進比率
    # D3 實際
    ev_buy = ev_rows[o.has_buy[ev_rows]]
    act3 = np.bincount(np.searchsorted(weeks, jd.week[ev_buy]) * NB + d3["bucket_of_asset"][o.buy_prim[ev_buy]], minlength=len(weeks) * NB).reshape(len(weeks), NB).astype(float)
    pred3 = cond["bucket_expected"]
    wk_idx = np.searchsorted(d3["weeks"], weeks)
    pred3 = pred3[wk_idx]
    base3 = baseline_forecasts(rate_hist, weeks, n_t, ctr)
    # 基線的選擇：校準期的週（val 階段 = 評估期的週）
    n_cal = N_all[cal_weeks]
    act3_cal = np.bincount(np.searchsorted(cal_weeks, jd.week[hb & per.cal]) * NB + bk[per.cal[hb]], minlength=len(cal_weeks) * NB).reshape(len(cal_weeks), NB).astype(float)
    bb_cal = fl.BlockBoot(cal_weeks, D3_BLOCK, 50, seed=SEED + 22)
    base3_cal = baseline_forecasts(rate_hist, cal_weeks, n_cal, ctr)
    sel3 = {k: float(wape_est(bb_cal, v, act3_cal).point) for k, v in base3_cal.items()}
    best3 = min(sel3, key=sel3.get)
    ests3 = {"derived": wape_est(bb, pred3, act3), **{k: wape_est(bb, v, act3) for k, v in base3.items()}}
    out["D3_per_asset_demand"] = _agg_verdict("D3", ests3, best3, sel3, bb, pred3, act3, base3, extra={"buckets": NB, "top_assets": TOP_ASSETS})
    # D4 買進總金額：修訂 A1：判定的臂 = 區間值取訓練期各區間買進金額的算術平均（金額是總和，平均才是對的估計量）；v1 的中位數臂（exp(log 金額中位數)）照登錄保留、只報告
    amt_hist_w = np.bincount(jd.week[main], weights=o.buy_amt[main], minlength=W_)
    amt_rate = np.where(N_all > 0, amt_hist_w / np.maximum(N_all, 1), 0.0)
    act4 = np.bincount(jd.week[ev_rows], weights=o.buy_amt[ev_rows], minlength=W_)[weeks]
    base4 = baseline_forecasts(amt_rate, weeks, n_t, np.array(float(o.buy_amt[trm].sum() / trm.sum())))
    act4_cal = np.bincount(jd.week[per.cal & main], weights=o.buy_amt[per.cal & main], minlength=W_)[cal_weeks]
    base4_cal = baseline_forecasts(amt_rate, cal_weeks, n_cal, np.array(float(o.buy_amt[trm].sum() / trm.sum())))
    sel4 = {k: float(wape_est(bb_cal, v, act4_cal).point) for k, v in base4_cal.items()}
    best4 = min(sel4, key=sel4.get)
    for key, arr, desc in (("D4_weekly_buy_amount", cond["e_amt_mean"], "判定的臂：區間值 = 訓練期（非 DH）該區間買進金額的算術平均（貨幣單位）"),
                           ("D4_median_v1", cond["e_amt"], "v1 登錄的臂：區間值 = exp(訓練期該區間 log 金額的中位數)；中位數低估平均，只報告")):
        pred4 = np.bincount(jd.week[ev_rows], weights=(pt[ev_rows] * cond["p_buy"][ev_rows] * arr[ev_rows]), minlength=W_)[weeks]
        ests4 = {"derived": wape_est(bb, pred4, act4), **{k: wape_est(bb, v, act4) for k, v in base4.items()}}
        out[key] = _agg_verdict("D4", ests4, best4, sel4, bb, pred4, act4, base4, extra={"bin_value": desc})
        out[key]["mean_pred_over_actual"] = round(float(pred4.sum() / act4.sum()), 4)
    return out


def _agg_verdict(tag: str, ests: dict[str, fm.Est], best: str, sel: dict[str, float], bb, pred, act, base, extra: dict[str, Any]) -> dict[str, Any]:
    d_best = fl.rel_est(ests[best], ests["derived"])
    d_const = fl.rel_est(ests["constant_train_rate"], ests["derived"])
    gain_best = ests[best] - ests["derived"]
    gain_const = ests["constant_train_rate"] - ests["derived"]
    v = {"rel_vs_best_meets_10pct": bool(d_best.point >= THRESH["agg_rel"]), "ci_lower_gt0_vs_best": bool(gain_best.ci()[0] > 0), "beats_constant_rate": bool(gain_const.ci()[0] > 0)}
    v["success"] = bool(all(v.values()))
    return {**extra, "wape": {k: J(e) for k, e in ests.items()}, "best_baseline_by_calibration_weeks": best, "calibration_wape": {k: round(x, 4) for k, x in sel.items()},
            "derived_vs_best_baseline": {"gain_wape": J(gain_best), "rel": J(d_best)}, "derived_vs_constant": {"gain_wape": J(gain_const), "rel": J(d_const)}, "verdict": v}


# ---------------------------------------------------------------------------------------------
# 分群校準（S1、S2、S4 的期望區間）
# ---------------------------------------------------------------------------------------------


def ece10(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """十分位等頻箱的 ECE：Σ_箱 |Σp − Σy| ÷ N（單一機率向量與 0/1）。"""
    if len(p) == 0:
        return float("nan")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
    b = np.searchsorted(edges, p, side="right")
    sp, sy = np.bincount(b, weights=p), np.bincount(b, weights=y)
    return float(np.abs(sp - sy).sum() / len(p))


def seg_labels(jd: JointData, rows: np.ndarray) -> dict[str, np.ndarray]:
    p = jd.panel
    act = p["act_wk_52w"].to_numpy(float)[rows]
    band = np.where(act == 0, "act0", np.where(act <= 4, "act1-4", np.where(act <= 12, "act5-12", "act13+")))
    cs, cf, cb = (p[c].to_numpy(float)[rows] for c in ("cat_stock", "cat_fund", "cat_bond"))
    cat = np.where(np.isnan(cs), "no_history", np.where(cb > 0, "has_bond", np.where(cf > 0, "has_fund", "stock_only")))
    kr = p["kyc_risk"].to_numpy(float)[rows]
    kyc = np.where(np.isnan(kr), "kyc_na", np.array(["kyc_conservative", "kyc_income", "kyc_balanced", "kyc_aggressive"])[np.clip(np.nan_to_num(kr, nan=0).astype(int), 0, 3)])
    return {"activity_band": band, "buy_category_history": cat, "kyc_risk(back-fill caveat)": kyc}


def seg_table(labels: dict[str, np.ndarray], mean_ratio_fn, n_events: np.ndarray | None = None, min_events: int = THRESH["min_segment"]) -> list[dict[str, Any]]:
    """labels：分群名稱 → 每列標籤。mean_ratio_fn(mask) → {名稱: (預測平均 ÷ 實際平均, ECE)}。n_events：每列是否算一個事件（預設每列一個）。"""
    out = []
    lo, hi = THRESH["band"]
    for var, lab in labels.items():
        for v in np.unique(lab):
            m = lab == v
            ne = int(m.sum()) if n_events is None else int(n_events[m].sum())
            row: dict[str, Any] = {"variable": var, "segment": str(v), "events": ne, "qualifies": bool(ne >= min_events)}
            res = mean_ratio_fn(m)
            row["tiers"] = {k: {"ratio": round(float(r), 4), "ece": round(float(e), 5), "in_band": bool(lo <= r <= hi)} for k, (r, e) in res.items()}
            out.append(row)
    return out


def seg_summary(table: list[dict[str, Any]]) -> dict[str, Any]:
    tiers = sorted({k for r in table for k in r["tiers"]})
    q = [r for r in table if r["qualifies"]]
    return {"qualifying_segments": len(q), **{f"all_in_band_{k}": bool(all(r["tiers"][k]["in_band"] for r in q)) for k in tiers}, **{f"n_out_of_band_{k}": int(sum(not r["tiers"][k]["in_band"] for r in q)) for k in tiers}}


def segment_report(jd: JointData, per: Period, s1: dict[str, Any], cond: dict[str, Any]) -> dict[str, Any]:
    o = jd.out
    main = per.ev & ~jd.is_dh
    out: dict[str, Any] = {"band": list(THRESH["band"]), "min_events": THRESH["min_segment"], "note": "KYC 可能事後回填，分群只當描述；分桶 ECE 為 10 個等頻箱"}
    # S1
    rows = np.flatnonzero(main)
    y = jd.y_trade[rows].astype(float)
    lab = seg_labels(jd, rows)
    preds = {"rule_static": s1["P"]["L1"][rows], "model_static": s1["P"]["model"][rows], "model_rolling_R_iso13": s1["P"]["model_rolling"][rows]}

    def f1(m):
        return {k: (float(p[m].mean() / max(y[m].mean(), 1e-12)), ece10(p[m], y[m])) for k, p in preds.items()}
    t1 = seg_table(lab, f1, n_events=y)
    out["S1"] = {"table": t1, "summary": seg_summary(t1), "events_definition": "有交易的列數（正例）"}
    # S2（有交易的列；三類各一個比率，ECE 取三類平均；「在帶內」= 三類都在帶內）
    pr2, P2 = cond["P2"]
    sel = np.flatnonzero(main[pr2] & (jd.y_class[pr2] >= 0))
    r2 = pr2[sel]
    Y = np.eye(3)[jd.y_class[r2]]
    lab2 = seg_labels(jd, r2)

    def f2(m):
        res = {}
        for tier in ("L1", "model"):
            Pm = P2[tier][sel][m]
            ratios = Pm.mean(0) / np.maximum(Y[m].mean(0), 1e-12)
            res[tier] = (float(ratios[np.argmax(np.abs(np.log(ratios)))]), float(np.mean([ece10(Pm[:, c], Y[m][:, c]) for c in range(3)])))
        return res
    t2 = seg_table(lab2, f2)
    out["S2"] = {"table": t2, "summary": seg_summary(t2), "events_definition": "有交易的列數；比率取離 1 最遠的那一類（三類都在帶內才算在帶內）"}
    # S4（有買進的列；期望區間 1..5 的預測平均 ÷ 實際平均；ECE 單位是區間數）
    pr4, P4 = cond["P4"]
    sel4 = np.flatnonzero(main[pr4] & o.has_buy[pr4])
    r4 = pr4[sel4]
    yb = cond["y4"][r4] + 1.0
    lab4 = seg_labels(jd, r4)
    ex = {t: P4[t][sel4] @ np.arange(1, S4_BINS + 1) for t in ("L1", "model")}

    def ece_exp(pe, yy):
        edges = np.unique(np.quantile(pe, np.linspace(0, 1, 11)[1:-1]))
        b = np.searchsorted(edges, pe, side="right")
        return float(np.abs(np.bincount(b, weights=pe) - np.bincount(b, weights=yy)).sum() / len(pe))

    def f4(m):
        return {t: (float(ex[t][m].mean() / yb[m].mean()), ece_exp(ex[t][m], yb[m])) for t in ex}
    t4 = seg_table(lab4, f4)
    out["S4_expected_bin"] = {"table": t4, "summary": seg_summary(t4), "events_definition": "有買進的列數；ECE 的單位是區間數（1 到 5）"}
    return out


# ---------------------------------------------------------------------------------------------
# 滾動季折（只有條件階段 S2–S6；穩健性，不是新的測試）
# ---------------------------------------------------------------------------------------------


def fold_report(jd: JointData, p1: RowP1, test_q: str, stage: str, reps: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    t0 = time.time()
    per = period_fold(jd, test_q, stage)
    cond = run_conditional(jd, p1, per, False, None)
    rows = np.flatnonzero(per.ev & ~jd.is_dh & (jd.y_trade == 1))
    out: dict[str, Any] = {"quarter": test_q, "train_rows": int(per.train.sum()), "cal_rows": int(per.cal.sum()), "eval_rows": int(per.ev.sum()), "info": cond["info"], "selected": cond["selected"]}
    arrays: dict[str, np.ndarray] = {}
    if len(rows) >= 10:
        out["joint"] = joint_report(jd, cond["lp"], rows, reps)
        out["stages"] = stage_report(jd, cond["lp"], {"gate3": cond["gate3"], "gate5": cond["gate5"]}, rows, reps)
        cnd = {t: total_from_terms({s: cond["lp"][s][t][rows] for s in STAGES[1:]})[0] for t in TIERS}
        arrays = {"cluster": jd.cluster[rows], "week": jd.week[rows], **{f"nll_{t}": -cnd[t] for t in TIERS}}
    out["seconds"] = round(time.time() - t0, 1)
    return out, arrays


def pool_folds(parts: list[dict[str, np.ndarray]], reps: int) -> dict[str, Any]:
    """各折的有交易列合併，群 bootstrap（同一群在不同折是同一個單位）。"""
    parts = [p for p in parts if p]
    if not parts:
        return {}
    cl = np.concatenate([p["cluster"] for p in parts])
    boot = fm.Boot(cl, reps)
    est = {t: boot.mean(np.concatenate([p[f"nll_{t}"] for p in parts])) for t in TIERS}
    return {"rows": int(len(cl)), "folds": len(parts), "mean_cond_nll_nats": {t: J(e) for t, e in est.items()}, **compare_tiers(est)}


def fold_summary(folds: list[dict[str, Any]], pooled: dict[str, Any]) -> dict[str, Any]:
    ok = [f for f in folds if "joint" in f]
    rel = [(f["quarter"], f["joint"]["model_vs_rule"]["rel"]) for f in ok]
    return {"n_folds": len(folds), "n_with_data": len(ok), "n_ci_excludes0_model_better": int(sum(r["lo"] is not None and r["lo"] > 0 for _, r in rel)),
            "n_ci_excludes0_model_worse": int(sum(r["hi"] is not None and r["hi"] < 0 for _, r in rel)), "per_fold_rel_improvement": {q: r for q, r in rel}, "pooled": pooled}


# ---------------------------------------------------------------------------------------------
# 主要設計
# ---------------------------------------------------------------------------------------------


def run_main(jd: JointData, p1: RowP1, per: Period, st: "fl.Stage", reps: int, locked: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    log("S1：訓練 GBM、校準")
    s1 = s1_stage(jd, per, st)
    log(f"  S1 完成：{s1['info']['gbm_rounds']} 棵、{s1['info']['fit_seconds']} 秒")
    log("S2 到 S6：訓練、掃描、校準")
    cond = run_conditional(jd, p1, per, True, locked, p_trade=s1["P"]["model"])
    res: dict[str, Any] = {"S1": s1["info"], "stage_info": cond["info"], "selected_this_run": cond["selected"], "locked": locked}
    if locked:
        dev = []
        for s, d in cond["selected"].items():
            for k, v in d.items():
                lv = locked.get(s, {}).get(k)
                if lv is not None and v != lv:
                    dev.append({"stage": s, "key": k, "rerun": v, "locked": lv})
        res["deviation_from_locked"] = dev
    y = jd.y_trade
    lp1 = {"L0": s1_lp(s1["P"]["L0"], y), "L1": s1_lp(s1["P"]["L1"], y), "model": s1_lp(s1["P"]["model"], y)}
    ev_rows = np.flatnonzero(per.ev)
    lp = cond["lp"]
    for pn, dh in (("main", False), ("dh", True)):
        rows = ev_rows[jd.is_dh[ev_rows] == dh]
        trade = rows[y[rows] == 1]
        res[pn] = {"eval_rows": int(len(rows)), "trading_rows": int(len(trade)), "joint_conditional": joint_report(jd, lp, trade, reps),
                   "stages": stage_report(jd, lp, {"gate3": cond["gate3"], "gate5": cond["gate5"]}, trade, reps), "total_joint_with_S1": total_report(jd, lp, lp1, rows, reps)}
        log(f"  評估 {pn}：{len(rows):,} 列、有交易 {len(trade):,}")
    # 衍生 vs 專用
    log("衍生指標 vs 專用的一週 GBM")
    o = jd.out
    pt = s1["P"]["model"]
    allp = np.ones(jd.n, bool)
    dv = derive_indicators(pt, cond["p_buy"], cond["p_sell"], cond["pfund"], cond["pbond"])
    defs = {"D1_first_fund_purchase": (jd.touch_first[jd.cid, 1] > jd.week, o.buy_cat[:, 1], dv["D1"]),
            "D2_first_bond_purchase": (jd.touch_first[jd.cid, 2] > jd.week, o.buy_cat[:, 2], dv["D2"]),
            "D5_sells_anything": (allp, o.has_sell, dv["D5"])}
    arms = gate_derived_arms(cond, jd, pt)
    res["derived_vs_dedicated"] = {k: derived_vs_dedicated(jd, per, k, pop, yv.astype(np.int8), d, reps, extra_arms=arms.get(k[:2])) for k, (pop, yv, d) in defs.items()}
    if "gate_stage" in cond:
        res["s3_gate_secondary"] = gate_report(jd, per, cond, reps)
    log("彙總（D0、D3、D4）與分群校準")
    res["aggregates"] = aggregate_report(jd, per, cond, s1, reps)
    res["segment_calibration"] = segment_report(jd, per, s1, cond)
    res["config"] = {"edges_log_amount": cond["edges"], "bin_value_median": cond["bin_val"], "bin_value_mean": cond["bin_mean"], "d3_top_assets": [jd.ctx.isins[i] for i in cond["d3"]["top_assets"]], "seconds": round(time.time() - t0)}
    return res, {"s1": s1, "cond": cond}


# ---------------------------------------------------------------------------------------------
# 輸出與主程式
# ---------------------------------------------------------------------------------------------


def peak_memory_gb() -> float | None:
    """這個程序的峰值常駐記憶體（GB）；Windows 用 peak_wset，需要 psutil（沒有就回傳 None）。"""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(float(getattr(mi, "peak_wset", mi.rss)) / 1e9, 2)
    except Exception:
        return None


def write(path: Path, results: dict[str, Any]) -> None:
    """寫到暫存檔再改名（避免中途當掉留下截斷的檔案）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(J(results), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 6：下週行動的聯合機率模型（docs/far-trans-joint.md）")
    ap.add_argument("--stage", choices=("val", "rehearse", "shiftcheck", "test"), default="val", help="val：評估驗證期（預設）；rehearse：走 test 階段的程式路徑但評估期仍是驗證期；shiftcheck：訓練到 2020、2021 上半年校準、2021 下半年評估，走 test 的路徑（含暫存檔與搬移）；test：2022，需要 --confirm-final")
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--quick", action="store_true", help="10%% 面板、bootstrap 200 次，只能搭配 --stage val")
    ap.add_argument("--parts", default="main,folds", help="main、folds")
    ap.add_argument("--folds", default=None, help="逗號分隔的測試季；預設 val／rehearse = 開發折，test = 正式折")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--panel-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.stage == "test" and (not args.confirm_final or args.quick):
        ap.error("--stage test 需要 --confirm-final，且不能搭配 --quick")
    if args.quick and args.stage != "val":  # shiftcheck 也不能搭配 --quick
        ap.error("--quick 只能搭配 --stage val")
    st = fl.Stage(args.stage)
    pdir = Path(args.panel_dir) if args.panel_dir else fp.OUT_DIR / ("quick" if args.quick else "")
    reps = args.reps or (QUICK_REPS if args.quick else REPS)
    if args.stage in ("test", "shiftcheck"):
        if not LOCKED:
            ap.error(f"--stage {args.stage} 前 LOCKED 不能是空的")
        final_path = OUT_JSON if args.stage == "test" else VAL_DIR / "far_joint_shiftcheck.json"
        out_path = VAL_DIR / f"far_joint_{args.stage}.tmp.json"
    elif args.out:
        final_path = out_path = Path(args.out)
    else:
        final_path = out_path = (pdir / f"far_joint_{'quick' if st.name == 'val' else st.name}.json") if args.quick else (VAL_DIR / f"far_joint_{st.name}.json")
    parts = set(args.parts.split(","))
    if args.stage == "shiftcheck":
        parts = {"main"}  # 折的程式在 rehearse 已經走過
    t_start = time.time()
    jd = JointData.load(pdir)
    p1 = RowP1(jd.ctx, jd)
    log(f"RowP1 完成（候選集回看 {N_BACK} 週）")
    results: dict[str, Any] = {"config": {"stage": st.name, "quick": args.quick, "reps": reps, "threads": THREADS, "thresholds": {k: v for k, v in THRESH.items()}, "temps": list(TEMPS), "rank_k": RANK_K,
                                          "eps_floor": EPS_FLOOR, "n_back_weeks": N_BACK, "dh_clusters": int(len(np.unique(jd.cluster[jd.is_dh]))), "top_assets": TOP_ASSETS}}
    locked = LOCKED if (LOCKED and args.stage in ("test", "rehearse", "shiftcheck")) else None
    if "main" in parts:
        per = period_main(jd, st.name)
        res, _ = run_main(jd, p1, per, st, reps, locked)
        results["main_design"] = res
        write(out_path, results)
    if "folds" in parts:
        if args.folds:
            qs = tuple(args.folds.split(","))
        else:
            qs = CONFIRM_FOLDS if args.stage == "test" else DEV_FOLDS
        if args.stage != "test" and any(q not in DEV_FOLDS for q in qs):
            raise AssertionError(TEST_FORBIDDEN_MSG + "：第一步只能跑開發折")
        folds, arrs = [], []
        for q in qs:
            log(f"折 {q}")
            f, a = fold_report(jd, p1, q, st.name, reps)
            folds.append(f)
            arrs.append(a)
            log(f"  折 {q} 完成：{f['seconds']} 秒")
            results["rolling_folds"] = {"folds": folds, "summary": fold_summary(folds, pool_folds(arrs, reps)), "role": "development" if args.stage != "test" else "confirmatory"}
            write(out_path, results)
    results["config"]["runtime_seconds"] = round(time.time() - t_start)
    results["config"]["peak_memory_gb"] = peak_memory_gb()
    write(out_path, results)
    if args.stage in ("test", "shiftcheck"):
        shutil.move(str(out_path), str(final_path))
    log(f"完成：{final_path}（{time.time() - t_start:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
