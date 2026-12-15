"""有偏誤的交易人格：統計基準習慣模型 × 偏誤傾斜 × 逐週重播（原型）。

    uv run --frozen python scripts/experiments/persona_bias.py --part all [--quick]
    uv run --frozen python scripts/experiments/persona_bias.py --part base      # 只擬合基準習慣模型
    uv run --frozen python scripts/experiments/persona_bias.py --part simulate  # 需要先有 outputs/persona_bias/base/

做法：
1. 基準習慣模型（--part base）：用 FAR-Trans 學「一位交易者下週做什麼」的機率。特徵只用模擬器能從交易者自己的模擬歷史加公開行情
   重算的量（T1 交易與否與類型、T2 賣哪一檔與賣多少、T3 買哪一檔、T4 買多少）。LightGBM，固定種子與執行緒。
2. 偏誤層：每個人格有一組偏誤參數，用 p' ∝ p·exp(F·β) 傾斜基準機率（乘數夾在 [0.25, 4]）。純函式，有單元測試。
3. 模擬器（--part simulate）：2019 到 2021 的真實週收盤價逐週重播；交易者自己的交易會改變自己的狀態（現金、持倉、成本）。
   可以選開迴路（人氣取真實買家）或閉迴路（人氣取模擬交易者自己的買進，混一點真實先驗）。

不呼叫 LLM。這一版不和真實比對，目標是偏誤能明顯、可控地改變行為。
資料界線：2021-12-31 以後的資料一律不進任何表（2022 測試期受保護）；雙重保留（DH）的客戶一律排除。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "persona_bias.json"
OUT_DIR = ROOT / "outputs" / "persona_bias"
BASE_DIR = OUT_DIR / "base"
SIM_DIR = OUT_DIR / "sim"
TW_BIAS_PATH = ROOT / "data" / "layers" / "tw-adult-v2" / "bias-v1" / "records.jsonl"

END = pd.Timestamp("2021-12-31")  # 資料界線（含）
START = fp.Config().start
LAST_WEEK = int(((END - START).days - 6) // 7)  # 週日 ≤ END 的最後一週（= 207，週日 2021-12-26）
W_ALL = LAST_WEEK + 1
LAST_ORIGIN = LAST_WEEK - 1  # 原點週的目標週 ≤ LAST_WEEK
FIT_LAST_TARGET = int(((pd.Timestamp("2020-12-31") - START).days - 6) // 7)  # 擬合期最後的目標週（週日 ≤ 2020-12-31）
VAL_FIRST_TARGET = int((pd.Timestamp("2020-07-06") - START).days // 7)  # 擬合期內留給早停的目標週起點
SANITY_FIRST_TARGET = int(math.ceil((pd.Timestamp("2021-01-01") - START).days / 7))  # 2021 的第一個完整週
SIM_INIT_WEEK = int((pd.Timestamp("2018-12-31") - START).days // 7)  # 2019 第一週（2018-12-31 起）：初始狀態取這週末
SEED = 42
THREADS = 8

BIASES = ["disposition", "averaging_down", "overconfidence", "momentum", "herding", "panic", "familiarity", "breakeven", "inattention"]
BI = {b: i for i, b in enumerate(BIASES)}
BETA_UNIT = math.log(4.0) / 2.0  # 每個等級的 β；±2 ⇒ 乘數 ×4 或 ×0.25
LEVELS = (-2, -1, 0, 1, 2)
TOP_N = 30  # 買進候選：近 4 週買家最多的前 30 檔
N_BUCKETS = 5
KAPPA = 10.0  # 閉迴路：真實先驗的虛擬買進筆數
INFLOW_FRAC, INFLOW_EVERY, CASH_FRAC, CAPITAL0 = 0.02, 4, 0.20, 10_000.0
MIN_CASH_FRAC = 0.01  # 現金低於初始資本這個比例就不能買
CRASH = (pd.Timestamp("2020-02-24"), pd.Timestamp("2020-03-23"))  # 崩盤窗：週一落在此區間的週（至 2020-03-29）
CRASH_BASE = (pd.Timestamp("2020-01-06"), pd.Timestamp("2020-02-17"))  # 對照窗（至 2020-02-23）
EPS = 1e-9

T1_FEATS = ["weeks_since_last_trade", "n_trade_weeks_13", "n_holdings", "portfolio_unrealised_return", "share_of_holdings_in_loss",
            "last_trade_was_buy", "market_ret_1w", "market_ret_4w", "market_drawdown_13w"]
T2_FEATS = ["holding_unrealised_return", "weeks_held", "weight_in_portfolio", "category", "asset_ret_4w"]
T3_FEATS = ["asset_ret_4w", "log1p_popularity", "already_held", "same_category_as_a_holding", "category"]
T4_FEATS = ["log_median_past_buy_value", "log_portfolio_value", "market_ret_4w"]
MODEL_FILES = {"t1_trade": "t1_trade.txt", "t1_type": "t1_type.txt", "t2_sold": "t2_sold.txt", "t2_frac": "t2_frac.txt",
               "t3_buy": "t3_buy.txt", "t4_bucket": "t4_bucket.txt"}


def log(msg: str) -> None:
    fm.log(msg)


# ---------------------------------------------------------------------------------------------
# 護欄
# ---------------------------------------------------------------------------------------------


def assert_no_future(df: pd.DataFrame, col: str, name: str, end: pd.Timestamp = END) -> None:
    """表裡有 2021-12-31 以後的日期就停（2022 測試期受保護）。"""
    if len(df) and pd.to_datetime(df[col]).max() > end:
        raise ValueError(f"{name}：{col} 出現 {end.date()} 以後的日期（{pd.to_datetime(df[col]).max().date()}）；2022 測試期受保護，不可進入任何表")


def assert_week_ok(max_week: int, name: str) -> None:
    """週編號對應的週日不可晚於 2021-12-31。"""
    if max_week > LAST_WEEK:
        raise ValueError(f"{name}：週編號 {max_week} 超過 {LAST_WEEK}（週日 {fp.week_end([LAST_WEEK], START)[0].date()}）；不可使用 2021-12-31 以後的週")


def assert_excluded_dh(cid_used: np.ndarray, cluster_of_cid: np.ndarray, dh_clusters: set[int], name: str) -> None:
    """用到的客戶不可屬於雙重保留（DH）群。"""
    bad = np.isin(cluster_of_cid[np.asarray(cid_used, dtype=np.int64)], np.fromiter(dh_clusters, dtype=np.int64, count=len(dh_clusters)))
    if bad.any():
        raise ValueError(f"{name}：有 {int(bad.sum())} 位客戶屬於雙重保留（DH）群，必須排除")


# ---------------------------------------------------------------------------------------------
# 偏誤層（純函式）
# ---------------------------------------------------------------------------------------------


def beta_of(level) -> np.ndarray:
    """等級 −2..+2 → β = level·ln(4)/2。"""
    return np.asarray(level, dtype=float) * BETA_UNIT


def tilt(p, F, beta, lo: float = 0.25, hi: float = 4.0) -> np.ndarray:
    """p' ∝ p·exp(F·β)；每個動作的乘數 exp(F·β) 先夾在 [lo, hi] 再重新正規化。β = 0 時原樣回傳 p。

    p：(..., K)。F 有兩種形狀：(..., K)（單一偏誤，beta 是純量或 (...)）；(..., K, B)（多個偏誤，beta 是 (..., B)）。
    """
    p = np.asarray(p, dtype=float)
    F = np.nan_to_num(np.asarray(F, dtype=float))
    beta = np.asarray(beta, dtype=float)
    if F.ndim == p.ndim:
        expo = F * (beta if beta.ndim == 0 else beta[..., None])
    else:
        expo = np.einsum("...kb,...b->...k", F, beta)
    m = np.clip(np.exp(expo), lo, hi)
    q = p * m
    s = q.sum(axis=-1, keepdims=True)
    out = q / np.where(s > 0, s, 1.0)
    return np.where(np.all(m == 1.0, axis=-1, keepdims=True), p, out)


def sample_rows(p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """逆累積分布抽樣：每列用一個 [0,1) 的均勻亂數，回傳類別索引（機率 0 的類別不會被抽到）。"""
    c = np.cumsum(p, axis=1)
    idx = (c <= (np.asarray(u)[:, None] * c[:, -1:])).sum(axis=1)
    return np.minimum(idx, p.shape[1] - 1)


# ---- 特徵（偏誤用的 F）----

def f_disposition(ret) -> np.ndarray:
    """賣哪一檔：未實現報酬 / 10% 夾在 [−1, 1]。β>0 先賣賺的、抱著賠的。"""
    return np.clip(np.nan_to_num(np.asarray(ret, dtype=float)) / 0.10, -1.0, 1.0)


def f_averaging_down(held, ret) -> np.ndarray:
    """買哪一檔：已持有而且目前虧損 → 1。"""
    return (np.asarray(held, dtype=bool) & (np.nan_to_num(np.asarray(ret, dtype=float), nan=0.0) < 0)).astype(float)


def f_momentum(r4) -> np.ndarray:
    """買哪一檔：近 4 週報酬 / 10% 夾在 [−1, 1]。β>0 追漲，β<0 逢低。"""
    return np.clip(np.nan_to_num(np.asarray(r4, dtype=float)) / 0.10, -1.0, 1.0)


def f_herding(logpop, mu: float, sd: float) -> np.ndarray:
    """買哪一檔：標準化的 log1p(人氣) 夾在 [−1, 1]。"""
    return np.clip((np.nan_to_num(np.asarray(logpop, dtype=float)) - mu) / max(sd, 1e-9), -1.0, 1.0)


def f_panic(mret1) -> np.ndarray:
    """交易與類型：大盤 1 週跌幅 / 5% 夾在 [0, 1]（上漲時為 0）。"""
    return np.clip(-np.nan_to_num(np.asarray(mret1, dtype=float)) / 0.05, 0.0, 1.0)


def f_familiarity(held, same_cat) -> np.ndarray:
    """買哪一檔：已持有或同類別於持有 → 1。"""
    return (np.asarray(held, dtype=bool) | np.asarray(same_cat, dtype=bool)).astype(float)


def f_breakeven(ret, min_ret_13) -> np.ndarray:
    """賣哪一檔：近 13 週曾經虧損 ≥ 5%，而現在回到成本 ±2% 以內 → 1。"""
    r = np.asarray(ret, dtype=float)
    mn = np.asarray(min_ret_13, dtype=float)
    return ((mn <= -0.05) & (np.abs(r) <= 0.02)).astype(float)  # NaN 比較為 False


def f_overconf_amount(k=None) -> np.ndarray:
    """買多少：(桶索引 − 2) / 2，朝大桶傾斜。"""
    return (np.arange(N_BUCKETS) - 2) / 2.0 if k is None else (np.asarray(k, dtype=float) - 2) / 2.0


def _lv(levels, name: str) -> np.ndarray:
    return np.asarray(levels)[..., BI[name]].astype(float)


# ---- 各步驟的傾斜（把特徵與 β 組起來）----

def tilt_trade(p, levels, activity, oc_ind, panic_f) -> np.ndarray:
    """交易與否：p 是「交易」機率 (n,)。

    偏誤的 logit 位移 = β_oc·[近 13 週賺錢] + β_panic·f_panic − β_inatt，一起走 tilt（乘數夾在 [0.25, 4]）。
    activity 是人格純量：無條件的 logit 位移 activity·ln2（勝算 ×2^activity），在偏誤傾斜之後另外套用，不被偏誤的夾限吃掉。
    """
    p = np.asarray(p, dtype=float)
    b = beta_of(levels)
    shift = b[..., BI["overconfidence"]] * np.asarray(oc_ind, dtype=float) + b[..., BI["panic"]] * np.asarray(panic_f, dtype=float) - b[..., BI["inattention"]]
    if np.any(shift != 0):
        two = np.stack([p, 1.0 - p], axis=-1)
        p = tilt(two, np.stack([shift, np.zeros_like(shift)], axis=-1), np.array(1.0))[..., 0]
    act = np.asarray(activity, dtype=float)
    if np.any(act != 0):
        odds = p / np.maximum(1.0 - p, 1e-12) * 2.0 ** act
        p = np.where(act != 0, odds / (1.0 + odds), p)
    return p


def tilt_type(p3, levels, panic_f) -> np.ndarray:
    """交易類型 (n,3) = [只買, 只賣, 買賣皆有]：恐慌對「只賣、皆有」加權。"""
    p3 = np.asarray(p3, dtype=float)
    f = np.asarray(panic_f, dtype=float)
    F = np.stack([np.zeros_like(f), f, f], axis=-1)
    return tilt(p3, F, beta_of(_lv(levels, "panic")))


def tilt_sell(p, ret, min_ret_13, levels) -> np.ndarray:
    """賣哪一檔：p (n, K) 是各持股的賣出機率（沒持有的位置為 0）；ret、min_ret_13 同形狀。處分效應與回本賣出。"""
    p = np.asarray(p, dtype=float)
    F = np.stack([f_disposition(ret), f_breakeven(ret, min_ret_13)], axis=-1)
    beta = np.stack([beta_of(_lv(levels, "disposition")), beta_of(_lv(levels, "breakeven"))], axis=-1)
    return tilt(p, F, beta)


def tilt_buy(p, held, ret, r4, logpop, same_cat, levels, mu: float, sd: float) -> np.ndarray:
    """買哪一檔：p (n, K) 是各候選的買進機率。攤平、動能、羊群、熟悉。"""
    p = np.asarray(p, dtype=float)
    F = np.stack([f_averaging_down(held, ret), f_momentum(r4), f_herding(logpop, mu, sd), f_familiarity(held, same_cat)], axis=-1)
    beta = np.stack([beta_of(_lv(levels, n)) for n in ("averaging_down", "momentum", "herding", "familiarity")], axis=-1)
    return tilt(p, F, beta)


def tilt_bucket(p5, levels) -> np.ndarray:
    """買多少：過度自信朝大桶傾斜。p5 (n, 5)。"""
    p5 = np.asarray(p5, dtype=float)
    F = np.broadcast_to(f_overconf_amount(), p5.shape)
    return tilt(p5, F, beta_of(_lv(levels, "overconfidence")))


# ---------------------------------------------------------------------------------------------
# 帳本（平均成本法、不收手續費）
# ---------------------------------------------------------------------------------------------


def ledger_buy(units, cost, opw, cash, rows, assets, amount, price, week: int) -> np.ndarray:
    """rows（每位交易者至多一筆）買 assets，金額 amount（受現金上限）；回傳實際成交金額。"""
    amt = np.clip(np.minimum(np.asarray(amount, dtype=float), cash[rows]), 0.0, None)
    new_u = amt / price
    old = units[rows, assets]
    tot = old + new_u
    with np.errstate(invalid="ignore", divide="ignore"):
        cost[rows, assets] = np.where(tot > 0, (old * cost[rows, assets] + amt) / np.where(tot > 0, tot, 1.0), cost[rows, assets])
    opw[rows, assets] = np.where((old <= EPS) & (new_u > 0), week, opw[rows, assets])
    units[rows, assets] = tot
    cash[rows] = cash[rows] - amt
    return amt


def ledger_sell(units, cost, cash, rows, assets, frac, price) -> np.ndarray:
    """rows 賣出 assets 的 frac（≥1 視為全賣）；回傳賣出單位數。成本不變，全賣後歸零。"""
    old = units[rows, assets]
    full = np.asarray(frac) >= 1.0 - 1e-12
    sold = np.where(full, old, old * np.asarray(frac, dtype=float))
    left = old - sold
    left = np.where(left <= EPS * np.maximum(1.0, old), 0.0, left)
    units[rows, assets] = left
    cost[rows, assets] = np.where(left > 0, cost[rows, assets], 0.0)
    cash[rows] = cash[rows] + sold * price
    return sold


def blended_pop(real_pop: np.ndarray, sim_pop: np.ndarray, kappa: float = KAPPA) -> np.ndarray:
    """閉迴路人氣：模擬買進筆數與真實人氣份額混合（真實先驗 κ 筆），再換回真實的人氣尺度。

    real_pop (A,)、sim_pop (P, A) 是各池近 4 週的模擬買進筆數。回傳 (P, A)。
    """
    total = float(real_pop.sum())
    share_real = real_pop / total if total > 0 else np.full_like(real_pop, 1.0 / len(real_pop), dtype=float)
    share = (sim_pop + kappa * share_real[None, :]) / (sim_pop.sum(axis=1, keepdims=True) + kappa)
    return share * total


# ---------------------------------------------------------------------------------------------
# 基準模型介面
# ---------------------------------------------------------------------------------------------


class BaseModels:
    """基準習慣模型：六個 LightGBM。測試用 StubBase 覆寫 predict_*。"""

    def __init__(self, boosters: dict[str, Any], meta: dict[str, Any]):
        self.b = boosters
        self.meta = meta
        self.bucket_typical = np.asarray(meta["bucket_typical"], dtype=float)
        self.frac_means = np.asarray(meta["frac_means"], dtype=float)
        self.pop_mu, self.pop_sd = float(meta["pop_mu"]), float(meta["pop_sd"])

    @classmethod
    def load(cls, d: Path = BASE_DIR) -> "BaseModels":
        import lightgbm as lgb

        mp = Path(d) / "manifest.json"
        if not mp.exists():
            raise FileNotFoundError(f"找不到 {mp}；請先執行 --part base")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        return cls({k: lgb.Booster(model_file=str(Path(d) / f)) for k, f in MODEL_FILES.items()}, meta)

    def _p(self, key: str, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.b[key].predict(np.asarray(X, dtype=np.float32), num_threads=THREADS))

    def trade(self, X): return self._p("t1_trade", X)
    def ttype(self, X): return self._p("t1_type", X).reshape(len(X), 3)
    def sell(self, X): return self._p("t2_sold", X)
    def sell_frac(self, X): return self._p("t2_frac", X).reshape(len(X), 3)
    def buy(self, X): return self._p("t3_buy", X)
    def bucket(self, X): return self._p("t4_bucket", X).reshape(len(X), N_BUCKETS)


# ---------------------------------------------------------------------------------------------
# 世界（價格、大盤、人氣、初始狀態庫）與交易者
# ---------------------------------------------------------------------------------------------


@dataclass
class World:
    price: np.ndarray  # (A, W) 週收盤（過時 = NaN）
    pxf: np.ndarray  # (A, W) 往後填補的價格（估值用）
    cat: np.ndarray  # (A,) 0 股票、1 基金、2 債券、−1 未知
    mret1: np.ndarray  # (W,) 大盤 1 週報酬
    mret4: np.ndarray
    mdd13: np.ndarray  # 距 13 週高點的回撤（≤ 0）
    pop4: np.ndarray  # (A, W) 真實近 4 週買家數（含該週）
    week_start: pd.DatetimeIndex  # (W,) 每週週一
    init_ptr: np.ndarray  # CSR：第 s 位真實客戶的持倉
    init_asset: np.ndarray
    init_w: np.ndarray  # 權重（總和 1）
    init_age: np.ndarray  # 已持有週數
    init_flags: np.ndarray  # (S, 13) 近 13 週有沒有交易
    init_wsl: np.ndarray  # (S,) 距上次交易週數（上限 52）
    init_lastbuy: np.ndarray  # (S,) 上次交易是買（1）或賣（0）；沒交易過 NaN
    r4: np.ndarray = field(init=False)  # (A, W) 近 4 週報酬

    def __post_init__(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            r4 = np.full_like(self.price, np.nan, dtype=float)
            r4[:, 4:] = self.price[:, 4:] / self.price[:, :-4] - 1.0
        self.r4 = r4

    @property
    def A(self) -> int:
        return self.price.shape[0]

    @property
    def n_init(self) -> int:
        return len(self.init_ptr) - 1


@dataclass
class Traders:
    levels: np.ndarray  # (N, 9) int，欄位順序 BIASES
    activity: np.ndarray  # (N,)
    amount: np.ndarray  # (N,)
    init: np.ndarray  # (N,) 初始狀態庫索引
    pool: np.ndarray  # (N,) 人氣池編號（閉迴路用）
    ukey: np.ndarray  # (N,) 亂數鍵：鍵相同的交易者共用同一串亂數（配對）
    group: np.ndarray  # (N,) 群組編號
    group_names: list[str]
    rep: np.ndarray  # (N,)

    @property
    def n(self) -> int:
        return len(self.levels)

    @property
    def n_pools(self) -> int:
        return int(self.pool.max()) + 1


def make_uniforms(ukey: np.ndarray, n_weeks: int, seed: int, k: int = 6) -> np.ndarray:
    """每個亂數鍵一串 (週, k) 的均勻亂數；鍵相同就完全相同（配對比較用）。"""
    out = np.empty((len(ukey), n_weeks, k), dtype=np.float32)
    cache: dict[int, np.ndarray] = {}
    for i, key in enumerate(ukey.tolist()):
        if key not in cache:
            cache[key] = np.random.default_rng(np.random.SeedSequence([seed, int(key)])).random((n_weeks, k), dtype=np.float32)
        out[i] = cache[key]
    return out


@dataclass
class SimResult:
    tr: Traders
    capital: np.ndarray
    w_first: int
    w_last: int
    traded: np.ndarray  # (N, J) bool
    bought: np.ndarray
    sold: np.ndarray
    equity: np.ndarray  # (N, J) 持倉估值 + 現金
    cash: np.ndarray
    nhold: np.ndarray
    contrib: np.ndarray  # (N,) 初始資產 + 累計流入
    odean: np.ndarray  # (N, 4) RG, RL, PG, PL
    buys: pd.DataFrame  # trader, j, asset, r4, amount, losing, held, famil, top5_used, top5_real
    sells: pd.DataFrame  # trader, j, ret, near_cost, asset, frac（asset、frac 供 persona_bias_real 重算用）
    pool_buys: np.ndarray  # (P, A, J)
    closed: bool


def simulate(world: World, base: BaseModels, tr: Traders, w_first: int, w_last: int, *, closed: bool = False, seed: int = 0,
             kappa: float = KAPPA, top_n: int = TOP_N) -> SimResult:
    """逐週重播。第 w 週：用第 w−1 週末的狀態與公開行情算基準機率 → 偏誤傾斜 → 抽樣 → 以第 w 週收盤價成交。"""
    assert_week_ok(w_last, "simulate")
    if w_first < 5:
        raise ValueError("w_first 太小：近 4 週特徵需要前幾週的價格")
    N, A, J = tr.n, world.A, w_last - w_first + 1
    P = tr.n_pools
    U = make_uniforms(tr.ukey, J, seed)
    lv = tr.levels.astype(int)
    beta_all = beta_of(lv)
    lag = (lv[:, BI["inattention"]] > 0).astype(int)
    capital = CAPITAL0 * 2.0 ** tr.amount.astype(float)
    min_cash = MIN_CASH_FRAC * capital
    mu, sd = base.pop_mu, base.pop_sd

    units = np.zeros((N, A))
    cost = np.zeros((N, A))
    opw = np.zeros((N, A), dtype=np.int32)
    w_init = w_first - 1
    for i in range(N):
        s = int(tr.init[i])
        a, wt, age = (world.init_asset[world.init_ptr[s]:world.init_ptr[s + 1]], world.init_w[world.init_ptr[s]:world.init_ptr[s + 1]],
                      world.init_age[world.init_ptr[s]:world.init_ptr[s + 1]])
        px0 = world.pxf[a, w_init]
        units[i, a] = capital[i] * wt / px0
        cost[i, a] = px0
        opw[i, a] = w_init - age
    cash = CASH_FRAC * capital
    contrib = capital * (1.0 + CASH_FRAC)
    flags = world.init_flags[tr.init].astype(np.int8).copy()
    wsl = world.init_wsl[tr.init].astype(float).copy()
    lastbuy = world.init_lastbuy[tr.init].astype(float).copy()
    buyhist = np.full((N, 10), np.nan)
    bptr = np.zeros(N, dtype=int)
    logmed = np.full(N, np.nan)
    retw = np.zeros((N, J))
    odean = np.zeros((N, 4))
    traded = np.zeros((N, J), dtype=bool)
    bought = np.zeros((N, J), dtype=bool)
    sold_f = np.zeros((N, J), dtype=bool)
    equity = np.zeros((N, J), dtype=np.float32)
    cashrec = np.zeros((N, J), dtype=np.float32)
    nhold = np.zeros((N, J), dtype=np.int16)
    pool_buys = np.zeros((P, A, J), dtype=np.float32)
    buy_log: list[pd.DataFrame] = []
    sell_log: list[pd.DataFrame] = []
    ar = np.arange

    for j in range(J):
        w, t = w_first + j, w_first + j - 1
        if j > 0 and j % INFLOW_EVERY == 0:
            cash += INFLOW_FRAC * capital
            contrib += INFLOW_FRAC * capital
        Pw, Pt = world.price[:, w], world.price[:, t]
        pxw, pxt = world.pxf[:, w], world.pxf[:, t]
        priced_w = np.isfinite(Pw)

        # ---- 狀態（第 t 週末）----
        rI, rA = np.nonzero(units > 0)
        u, c = units[rI, rA], cost[rI, rA]
        ps = Pt[rA]
        okp = np.isfinite(ps)
        ret = np.where(okp, ps / c - 1.0, np.nan)
        vp = np.where(okp, u * ps, 0.0)
        tot_vp = np.bincount(rI, vp, minlength=N)
        with np.errstate(invalid="ignore", divide="ignore"):
            port_ret = np.where(tot_vp > 0, np.bincount(rI, vp * np.nan_to_num(ret), minlength=N) / np.where(tot_vp > 0, tot_vp, 1), np.nan)
            n_ok = np.bincount(rI, okp.astype(float), minlength=N)
            share_loss = np.where(n_ok > 0, np.bincount(rI, (okp & (ret < 0)).astype(float), minlength=N) / np.where(n_ok > 0, n_ok, 1), np.nan)
        n_hold = np.bincount(rI, minlength=N)
        port_val = np.bincount(rI, u * pxt[rA], minlength=N)
        # 本週持有的報酬（開盤前持倉；只給之後的週用）
        num = np.bincount(rI, u * np.nan_to_num(pxw[rA] - pxt[rA]), minlength=N)
        den = np.bincount(rI, u * np.nan_to_num(pxt[rA]), minlength=N)
        retw[:, j] = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        r13 = np.prod(1.0 + retw[:, max(0, j - 13):j], axis=1) - 1.0 if j > 0 else np.zeros(N)
        oc_ind = r13 > 0
        ts = np.maximum(t - lag, 0)  # 不專心的人看到的是慢一週的市場
        m1, m4, dd = world.mret1[ts], world.mret4[ts], world.mdd13[ts]
        X1 = np.column_stack([np.minimum(wsl, 52), flags.sum(axis=1), n_hold, port_ret, share_loss, lastbuy, m1, m4, dd])

        # ---- 步驟 1：交易與否 ----
        p_tr = tilt_trade(base.trade(X1), lv, tr.activity, oc_ind, f_panic(m1))
        trade = U[:, j, 0] < p_tr
        idx = np.nonzero(trade)[0]
        ttype = np.full(N, -1)
        if len(idx):
            can_sell = np.bincount(rI[np.isfinite(Pw[rA])], minlength=N) > 0
            buy_ok = cash >= min_cash
            pt = base.ttype(X1[idx]) * np.column_stack([buy_ok[idx], can_sell[idx], buy_ok[idx] & can_sell[idx]])
            alive = pt.sum(axis=1) > 0
            idx, pt = idx[alive], pt[alive]
            if len(idx):
                pt = pt / pt.sum(axis=1, keepdims=True)
                pt = tilt_type(pt, lv[idx], f_panic(m1[idx]))
                ttype[idx] = sample_rows(pt, U[idx, j, 1])  # 0 只買、1 只賣、2 皆有

        # ---- 步驟 2：賣 ----
        sold_asset = np.full(N, -1)
        S = np.nonzero((ttype == 1) | (ttype == 2))[0]
        if len(S):
            loc = np.full(N, -1)
            loc[S] = ar(len(S))
            sel = (loc[rI] >= 0) & np.isfinite(Pw[rA])
            ri, ra = rI[sel], rA[sel]
            li = loc[ri]
            k_ret = ret[sel]
            wh = (t - opw[ri, ra]).astype(float)
            wgt = (u[sel] * pxt[ra]) / np.where(port_val[ri] > 0, port_val[ri], 1.0)
            X2 = np.column_stack([k_ret, wh, wgt, world.cat[ra], world.r4[ra, t]])
            lo13 = np.maximum(t - 12, 0)
            hist = world.pxf[ra][:, lo13:t + 1]
            since = (np.arange(lo13, t + 1)[None, :] >= opw[ri, ra][:, None])  # 只看持有期間
            with np.errstate(invalid="ignore"):
                mn = np.where(since, hist, np.inf).min(axis=1)
                min_ret = np.where(np.isfinite(mn), mn / cost[ri, ra] - 1.0, np.nan)
            nS = len(S)
            dense_p = np.zeros((nS, A)); dense_r = np.full((nS, A), np.nan); dense_m = np.full((nS, A), np.nan)
            rowpos = np.full((nS, A), -1)
            dense_p[li, ra] = base.sell(X2)
            dense_r[li, ra], dense_m[li, ra] = k_ret, min_ret
            rowpos[li, ra] = ar(len(ri))
            q = tilt_sell(dense_p, dense_r, dense_m, lv[S])
            a = sample_rows(q, U[S, j, 2])
            kk = rowpos[ar(nS), a]
            fcls = sample_rows(base.sell_frac(X2[kk]), U[S, j, 3])
            frac = np.where(fcls == 2, 1.0, base.frac_means[fcls])
            # Odean：本週成交價對平均成本
            gain = Pw[ra] > cost[ri, ra] * (1 + 1e-9)
            loss = Pw[ra] < cost[ri, ra] * (1 - 1e-9)
            is_sold = ar(len(ri)) == kk[li]
            np.add.at(odean[:, 0], ri, (is_sold & gain)); np.add.at(odean[:, 1], ri, (is_sold & loss))
            np.add.at(odean[:, 2], ri, (~is_sold & gain)); np.add.at(odean[:, 3], ri, (~is_sold & loss))
            near = np.abs(np.nan_to_num(k_ret[kk], nan=9.0)) <= 0.02
            sell_log.append(pd.DataFrame({"trader": S, "j": j, "ret": Pw[a] / cost[S, a] - 1.0, "near_cost": near, "asset": a, "frac": frac}))
            ledger_sell(units, cost, cash, S, a, frac, Pw[a])
            sold_asset[S] = a
            sold_f[S, j] = True

        # ---- 步驟 3：買 ----
        B = np.nonzero((ttype == 0) | (ttype == 2))[0]
        if len(B):
            real_pop = world.pop4[:, t]
            if closed:
                lo = max(0, j - 4)
                sim_pop = pool_buys[:, :, lo:j].sum(axis=2)
                pop_use = blended_pop(real_pop, sim_pop, kappa)
            else:
                pop_use = np.broadcast_to(real_pop, (P, A))
            score = np.where(priced_w[None, :], pop_use, -np.inf)
            order = np.argsort(-score, axis=1, kind="stable")
            topmask = np.zeros((P, A), dtype=bool)
            np.put_along_axis(topmask, order[:, :top_n], True, axis=1)
            top5 = np.zeros((P, A), dtype=bool)
            np.put_along_axis(top5, order[:, :5], True, axis=1)
            real_order = np.argsort(-np.where(priced_w, real_pop, -np.inf), kind="stable")[:5]
            real5 = np.zeros(A, dtype=bool)
            real5[real_order] = True
            nB = len(B)
            held = units[B] > 0
            cand = (topmask[tr.pool[B]] | held) & priced_w[None, :]
            sa = sold_asset[B]
            cand[ar(nB)[sa >= 0], sa[sa >= 0]] = False  # 本週剛賣的不買回
            rb, ra = np.nonzero(cand)
            gi = B[rb]
            pool_i = tr.pool[gi]
            lp = np.log1p(pop_use[pool_i, ra])
            hc = np.zeros((nB, 3), dtype=bool)
            for k in range(3):
                hc[:, k] = held[:, world.cat == k].any(axis=1)
            catc = world.cat[ra]
            same = np.where(catc >= 0, hc[rb, np.maximum(catc, 0)], False)
            is_held = held[rb, ra]
            r4c = world.r4[ra, t]
            X3 = np.column_stack([r4c, lp, is_held, same, catc])
            dp = np.zeros((nB, A)); dh = np.zeros((nB, A), dtype=bool); dr = np.full((nB, A), np.nan); d4 = np.full((nB, A), np.nan)
            dl = np.zeros((nB, A)); ds = np.zeros((nB, A), dtype=bool)
            with np.errstate(invalid="ignore", divide="ignore"):
                r_state = np.where(is_held, Pt[ra] / np.where(cost[gi, ra] > 0, cost[gi, ra], np.nan) - 1.0, np.nan)
            dp[rb, ra] = base.buy(X3)
            dh[rb, ra], dr[rb, ra], d4[rb, ra], dl[rb, ra], ds[rb, ra] = is_held, r_state, r4c, lp, same
            q = tilt_buy(dp, dh, dr, d4, dl, ds, lv[B], mu, sd)
            ok = q.sum(axis=1) > 0
            a = sample_rows(q, U[B, j, 4])
            X4 = np.column_stack([logmed[B], np.log1p(port_val[B]), m4[B]])
            kb = sample_rows(tilt_bucket(base.bucket(X4), lv[B]), U[B, j, 5])
            want = np.maximum(base.bucket_typical[kb] * 2.0 ** tr.amount[B], min_cash[B])
            keep = ok & (cash[B] >= min_cash[B])
            Bk, ak = B[keep], a[keep]
            amt = ledger_buy(units, cost, opw, cash, Bk, ak, want[keep], Pw[ak], w)
            bought[Bk, j] = True
            np.add.at(pool_buys[:, :, j], (tr.pool[Bk], ak), 1.0)
            pos = bptr[Bk] % 10
            buyhist[Bk, pos] = amt
            bptr[Bk] += 1
            logmed[Bk] = np.log(np.nanmedian(buyhist[Bk], axis=1))
            kpos = ar(nB)[keep]
            pk = tr.pool[Bk]
            buy_log.append(pd.DataFrame({
                "trader": Bk, "j": j, "asset": ak, "r4": d4[kpos, ak], "amount": amt, "losing": f_averaging_down(dh[kpos, ak], dr[kpos, ak]).astype(bool),
                "held": dh[kpos, ak], "famil": ds[kpos, ak] | dh[kpos, ak], "top5_used": top5[pk, ak], "top5_real": real5[ak]}))

        # ---- 收尾 ----
        did = traded[:, j] = bought[:, j] | sold_f[:, j]
        flags = np.concatenate([flags[:, 1:], did[:, None].astype(np.int8)], axis=1)
        wsl = np.where(did, 0.0, np.minimum(wsl + 1, 52))
        lastbuy = np.where(did, bought[:, j].astype(float), lastbuy)
        rI2, rA2 = np.nonzero(units > 0)
        equity[:, j] = np.bincount(rI2, units[rI2, rA2] * pxw[rA2], minlength=N) + cash
        cashrec[:, j] = cash
        nhold[:, j] = np.bincount(rI2, minlength=N)

    cat_df = lambda L, cols: pd.concat(L, ignore_index=True) if L else pd.DataFrame(columns=cols)  # noqa: E731
    buys = cat_df(buy_log, ["trader", "j", "asset", "r4", "amount", "losing", "held", "famil", "top5_used", "top5_real"])
    sells = cat_df(sell_log, ["trader", "j", "ret", "near_cost", "asset", "frac"])
    return SimResult(tr, capital, w_first, w_last, traded, bought, sold_f, equity, cashrec, nhold, contrib, odean, buys, sells, pool_buys, closed)


# ---------------------------------------------------------------------------------------------
# 指標
# ---------------------------------------------------------------------------------------------


def window_mask(week_start: pd.DatetimeIndex, w_first: int, w_last: int, lo: pd.Timestamp, hi: pd.Timestamp) -> np.ndarray:
    ws = week_start[w_first:w_last + 1]
    return np.asarray((ws >= lo) & (ws <= hi))


def trader_table(res: SimResult, world: World) -> pd.DataFrame:
    """每位交易者的計數欄（群組彙總時加總再算比率）。"""
    N, J = res.traded.shape
    crash = window_mask(world.week_start, res.w_first, res.w_last, *CRASH)
    base = window_mask(world.week_start, res.w_first, res.w_last, *CRASH_BASE)
    d = pd.DataFrame({"weeks": J, "trade_weeks": res.traded.sum(axis=1), "n_buys": res.bought.sum(axis=1), "n_sells": res.sold.sum(axis=1),
                      "RG": res.odean[:, 0], "RL": res.odean[:, 1], "PG": res.odean[:, 2], "PL": res.odean[:, 3],
                      "crash_weeks": int(crash.sum()), "base_weeks": int(base.sum()),
                      "crash_trades": res.traded[:, crash].sum(axis=1), "base_trades": res.traded[:, base].sum(axis=1),
                      "crash_sells": res.sold[:, crash].sum(axis=1), "crash_buys": res.bought[:, crash].sum(axis=1),
                      "sum_nhold": res.nhold.sum(axis=1), "final_ret": res.equity[:, -1] / res.contrib - 1.0})
    b, s = res.buys, res.sells
    g = lambda df, col, how="sum": df.groupby("trader")[col].agg(how).reindex(range(N)).fillna(0.0).to_numpy()  # noqa: E731
    if len(b):
        r4ok = b["r4"].notna()
        d["buys_r4_sum"] = g(b.assign(r4=b["r4"].fillna(0.0)), "r4")
        d["buys_r4_n"] = g(b.assign(x=r4ok.astype(float)), "x")
        d["buys_amount_rel"] = g(b.assign(x=b["amount"].to_numpy() / res.capital[b["trader"].to_numpy()]), "x")
        for col in ("losing", "held", "famil", "top5_used", "top5_real"):
            d[f"buys_{col}"] = g(b.assign(x=b[col].astype(float)), "x")
    else:
        for col in ("buys_r4_sum", "buys_r4_n", "buys_amount_rel", "buys_losing", "buys_held", "buys_famil", "buys_top5_used", "buys_top5_real"):
            d[col] = 0.0
    d["sells_near"] = g(s.assign(x=s["near_cost"].astype(float)), "x") if len(s) else 0.0
    return d


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


METRICS = {
    "trade_share": lambda s: _ratio(s["trade_weeks"], s["weeks"]),
    "pgr_minus_plr": lambda s: _ratio(s["RG"], s["RG"] + s["PG"]) - _ratio(s["RL"], s["RL"] + s["PL"]),
    "crash_amplification": lambda s: _ratio(_ratio(s["crash_trades"], s["crash_weeks"]), _ratio(s["base_trades"], s["base_weeks"])),
    "crash_sell_share": lambda s: _ratio(s["crash_sells"], s["crash_sells"] + s["crash_buys"]),
    "buy_concentration_top5": lambda s: _ratio(s["buys_top5_used"], s["n_buys"]),
    "buy_concentration_top5_real": lambda s: _ratio(s["buys_top5_real"], s["n_buys"]),
    "buy_momentum_r4": lambda s: _ratio(s["buys_r4_sum"], s["buys_r4_n"]),
    "mean_n_holdings": lambda s: _ratio(s["sum_nhold"], s["weeks"]),
    "final_return": lambda s: s["final_ret"] / max(s["_n"], 1),
    "share_buys_into_losers": lambda s: _ratio(s["buys_losing"], s["n_buys"]),
    "share_buys_already_held": lambda s: _ratio(s["buys_held"], s["n_buys"]),
    "share_buys_familiar": lambda s: _ratio(s["buys_famil"], s["n_buys"]),
    "share_sells_near_cost": lambda s: _ratio(s["sells_near"], s["n_sells"]),
    "mean_buy_amount_rel_capital": lambda s: _ratio(s["buys_amount_rel"], s["n_buys"]),
    "sell_share_of_actions": lambda s: _ratio(s["n_sells"], s["n_sells"] + s["n_buys"]),
    # 整段期間一次都沒交易的人占比（每人 0/1，加總除以人數）
    "share_never_traded": lambda s: s.get("never_traded", float("nan")) / max(s["_n"], 1),
}


def _sums(arrs: dict[str, np.ndarray], idx: np.ndarray | None = None) -> dict[str, float]:
    """各計數欄對交易者加總（比率用「加總再相除」）。weeks、crash_weeks 等是每人常數，加總後就是人週數。"""
    s = {c: float((a if idx is None else a[idx]).sum()) for c, a in arrs.items()}
    s["_n"] = float(len(next(iter(arrs.values()))) if idx is None else len(idx))
    return s


def aggregate(tab: pd.DataFrame, n_boot: int = 200, seed: int = 0, metrics: dict | None = None) -> dict[str, dict[str, float | None]]:
    """一組交易者的指標：點估計用加總再算比率；SE 用以交易者為單位的重抽。"""
    metrics = metrics or METRICS
    arrs = {c: tab[c].to_numpy(float) for c in tab.columns}
    if "trade_weeks" in arrs:
        arrs["never_traded"] = (arrs["trade_weeks"] == 0).astype(float)
    point = _sums(arrs)
    out = {k: {"value": f(point)} for k, f in metrics.items()}
    if len(tab) >= 5 and n_boot:
        rng = np.random.default_rng(seed)
        draws = {k: [] for k in metrics}
        for _ in range(n_boot):
            s = _sums(arrs, rng.integers(0, len(tab), len(tab)))
            for k, f in metrics.items():
                draws[k].append(f(s))
        for k in metrics:
            v = np.asarray(draws[k], dtype=float)
            out[k]["se"] = float(np.nanstd(v)) if np.isfinite(v).any() else None
    return {k: {kk: (None if vv is None or not np.isfinite(vv) else float(vv)) for kk, vv in d.items()} for k, d in out.items()}


# ---------------------------------------------------------------------------------------------
# 真實資料 → 世界與基準模型訓練表
# ---------------------------------------------------------------------------------------------


@dataclass
class Data:
    cfg: fp.Config
    isins: list[str]
    cat: np.ndarray
    C: int
    entry: np.ndarray  # (C,) 第一個有交易的週
    ok: np.ndarray  # (C,) 非 DH 且（quick 時）被抽中
    cluster: np.ndarray  # (C,)
    price: np.ndarray
    pxf: np.ndarray
    mret1: np.ndarray
    mret4: np.ndarray
    mdd13: np.ndarray
    nb: np.ndarray  # (C, W) 當週買進筆數（(客戶, ISIN, 週) 為單位）
    ns: np.ndarray
    buys: pd.DataFrame  # cid, isin, week, units, value（行為買單，不含期初載入）
    sells: pd.DataFrame
    pos: pd.DataFrame  # cid, isin, week, units, avg_cost, open_week, price, ret, value, age_wk, cat
    pop4: np.ndarray  # (A, W)
    dh_clusters: set[int]


def weekly_market(cp: pd.DataFrame, stocks: set[str], n_weeks: int, cfg: fp.Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """大盤（等權重股票指數）每週的 1 週報酬、4 週報酬、13 週回撤；規則同 far_panel.market_features，另加回撤。"""
    idx = fp.market_index(cp, stocks)
    days = pd.date_range(cfg.start - pd.Timedelta(days=7), fp.week_end(n_weeks - 1, cfg.start)[0], freq="D")
    level = idx.reindex(idx.index.union(days)).sort_index().ffill().reindex(days)
    lv = level.loc[fp.week_end(np.arange(-1, n_weeks), cfg.start)].to_numpy()  # lv[j] = 第 j−1 週週日
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = lv[1:] / lv[:-1] - 1.0
        r4 = np.full(n_weeks, np.nan)
        r4[3:] = lv[4:] / lv[:n_weeks - 3] - 1.0
        dd = np.full(n_weeks, np.nan)
        for w in range(n_weeks):
            seg = lv[max(0, w - 11):w + 2]  # 第 w−12 .. w 週
            dd[w] = lv[w + 1] / np.nanmax(seg) - 1.0 if np.isfinite(seg).any() else np.nan
    return r1, r4, dd


def load_data(quick: bool, raw_dir: Path = fp.RAW_DIR, quick_fraction: float = 0.15) -> Data:
    """原始檔 → 表。一讀進來就砍掉 2021-12-31 以後的列；DH 客戶在這裡就排除。"""
    from far_horizon import double_holdout  # 晚一點 import：測試不需要

    cfg = fp.Config()
    tx, _ci, ai, cp = fp.load_raw(raw_dir)
    tx, cp, ai = tx[tx["date"] <= END].copy(), cp[cp["date"] <= END].copy(), ai[ai["timestamp"] <= END].copy()
    assert_no_future(tx, "date", "transactions"); assert_no_future(cp, "date", "close_prices"); assert_no_future(ai, "timestamp", "asset_information")
    log(f"交易 {len(tx):,} 筆、價格 {len(cp):,} 筆（皆 ≤ {END.date()}）")

    cust = pd.read_parquet(fp.OUT_DIR / "customers.parquet", columns=["customerID", "cid", "cluster", "entry_week"])
    panel_clusters = pd.read_parquet(fp.OUT_DIR / "panel.parquet", columns=["cluster"])["cluster"].to_numpy()  # 只讀群編號（沒有日期欄）
    dh = double_holdout(panel_clusters)  # 內部核對 configs/far_trans.lock.json 的指紋
    C = int(cust["cid"].max()) + 1
    cluster = np.zeros(C, dtype=np.int64)
    cluster[cust["cid"].to_numpy()] = cust["cluster"].to_numpy()
    entry = np.zeros(C, dtype=np.int64)
    entry[cust["cid"].to_numpy()] = cust["entry_week"].to_numpy()
    ok = ~np.isin(cluster, np.fromiter(dh, dtype=np.int64, count=len(dh)))
    if quick:
        rng = np.random.default_rng(SEED)
        cl = np.unique(cluster[ok])
        keep = rng.choice(cl, size=max(1, int(len(cl) * quick_fraction)), replace=False)
        ok &= np.isin(cluster, keep)
    log(f"客戶 {C:,}：DH 群 {len(dh):,} 個（排除）；可用 {int(ok.sum()):,} 位")

    cmap = pd.Series(cust["cid"].to_numpy(), index=cust["customerID"])
    tx["cid"] = tx["customerID"].map(cmap)
    if tx["cid"].isna().any():
        raise ValueError("有交易的客戶不在客戶表")
    tx["cid"] = tx["cid"].astype(np.int64)
    tx = tx[ok[tx["cid"].to_numpy()]].copy()
    assert_excluded_dh(tx["cid"].unique(), cluster, dh, "交易表")
    tx["date"] = pd.to_datetime(tx["date"]).dt.normalize()
    tx["week"] = fp.week_of(tx["date"], cfg.start)
    tx = tx[tx["week"] <= LAST_WEEK].copy()  # 2021-12-27 起那週跨年（週日 2022-01-02），整週丟棄
    assert_week_ok(int(tx["week"].max()), "交易表")
    tx["is_open"] = tx["date"] == cfg.open_date
    tx["side"] = (tx["transactionType"] == "Buy").astype(np.int8)

    isins, cat = fp.asset_table(ai, tx["ISIN"].unique(), cp["ISIN"].unique())
    imap = pd.Series(np.arange(len(isins)), index=isins)
    tx["isin"] = tx["ISIN"].map(imap).to_numpy().astype(np.int64)
    A = len(isins)
    price = fp.weekly_price_table(cp, isins, W_ALL, cfg).astype(np.float64)
    pxf = pd.DataFrame(price.T).ffill().to_numpy().T.copy()
    mret1, mret4, mdd13 = weekly_market(cp, {isins[j] for j in range(A) if cat[j] == 0}, W_ALL, cfg)

    # 行為買賣（不含期初載入）
    beh = tx[~tx["is_open"]]
    ev = beh.groupby(["cid", "isin", "week", "side"], sort=True).agg(units=("units", "sum"), value=("totalValue", "sum")).reset_index()
    buys, sells = ev[ev["side"] == 1].drop(columns="side").reset_index(drop=True), ev[ev["side"] == 0].drop(columns="side").reset_index(drop=True)
    nb = np.bincount(buys["cid"].to_numpy() * W_ALL + buys["week"].to_numpy(), minlength=C * W_ALL).reshape(C, W_ALL).astype(np.float32)
    ns = np.bincount(sells["cid"].to_numpy() * W_ALL + sells["week"].to_numpy(), minlength=C * W_ALL).reshape(C, W_ALL).astype(np.float32)

    # 持倉重建（平均成本法，沿用 far_panel）
    agg = tx.groupby(["cid", "isin", "date", "side"], sort=False).agg(week=("week", "first"), units=("units", "sum"), value=("totalValue", "sum"),
                                                                       is_open=("is_open", "first")).reset_index()
    pos = fp.expand_positions(fp.reconstruct_positions(agg), LAST_ORIGIN)
    assert_week_ok(int(pos["week"].max()), "持倉表")
    wk = pos["week"].to_numpy().astype(np.int64)
    pi = pos["isin"].to_numpy().astype(np.int64)
    pos["cid"] = pos["cid"].astype(np.int64)
    pos["price"] = price[pi, wk]
    pos["ret"] = np.where(np.isfinite(pos["price"]), pos["price"] / pos["avg_cost"] - 1.0, np.nan)
    pos["value"] = pos["units"].to_numpy() * np.where(np.isfinite(pos["price"]), pos["price"], pos["avg_cost"])
    pos["cat"] = cat[pi]
    pos["age_wk"] = wk - pos["open_week"].to_numpy()
    pos["isin"] = pi
    pos["week"] = wk

    nbuy = np.zeros((A, W_ALL))
    np.add.at(nbuy, (buys["isin"].to_numpy(), buys["week"].to_numpy()), 1.0)
    cs = np.concatenate([np.zeros((A, 1)), np.cumsum(nbuy, axis=1)], axis=1)
    w = np.arange(W_ALL)
    pop4 = cs[:, w + 1] - cs[:, np.maximum(w - 3, 0)]
    return Data(cfg, isins, cat, C, entry, ok, cluster, price, pxf, mret1, mret4, mdd13, nb, ns, buys, sells, pos, pop4, dh)


def customer_week_state(D: Data) -> dict[str, np.ndarray]:
    """每位客戶每週末（原點週）的 T1 特徵，(C, W)。"""
    C, W = D.C, W_ALL
    act = (D.nb + D.ns) > 0
    ar = np.arange(W)[None, :]
    lt = np.maximum.accumulate(np.where(act, ar, -1), axis=1)
    wsl = np.minimum(np.where(lt >= 0, ar - lt, ar + 1), 52).astype(np.float32)
    cs = np.concatenate([np.zeros((C, 1), np.float32), np.cumsum(act, axis=1, dtype=np.float32)], axis=1)
    n13 = (cs[:, 1:] - cs[:, np.maximum(np.arange(W) + 1 - 13, 0)]).astype(np.float32)
    rows = np.arange(C)[:, None]
    ltc = np.maximum(lt, 0)
    lb = np.where(lt >= 0, (D.nb[rows, ltc] >= D.ns[rows, ltc]).astype(np.float32), np.nan).astype(np.float32)
    pos = D.pos
    fi = pos["cid"].to_numpy() * W + pos["week"].to_numpy()
    n = C * W
    ret = pos["ret"].to_numpy(float)
    fin = np.isfinite(ret)
    v = pos["units"].to_numpy(float) * np.where(fin, pos["price"].to_numpy(float), 0.0)
    n_hold = np.bincount(fi, minlength=n).astype(np.float32)
    vs = np.bincount(fi, weights=v, minlength=n)
    vr = np.bincount(fi, weights=v * np.where(fin, ret, 0.0), minlength=n)
    nfin = np.bincount(fi, weights=fin.astype(float), minlength=n)
    nloss = np.bincount(fi, weights=(fin & (ret < 0)).astype(float), minlength=n)
    hval = np.bincount(fi, weights=pos["value"].to_numpy(float), minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        port_ret = np.where(vs > 0, vr / np.where(vs > 0, vs, 1), np.nan).astype(np.float32)
        share_loss = np.where(nfin > 0, nloss / np.where(nfin > 0, nfin, 1), np.nan).astype(np.float32)
    return {"act": act, "wsl": wsl, "n13": n13, "lastbuy": lb, "n_hold": n_hold.reshape(C, W), "port_ret": port_ret.reshape(C, W),
            "share_loss": share_loss.reshape(C, W), "hval": hval.reshape(C, W).astype(np.float32)}


def t1_table(D: Data, st: dict[str, np.ndarray]) -> pd.DataFrame:
    """T1：每位可用客戶、每個原點週一列（原點週 = 第一個有交易的週 .. LAST_ORIGIN）。"""
    C, W = D.C, W_ALL
    nrows = np.where(D.ok, np.maximum(LAST_ORIGIN - D.entry + 1, 0), 0).astype(np.int64)
    cid = np.repeat(np.arange(C), nrows)
    start = np.cumsum(nrows) - nrows
    t = np.repeat(D.entry, nrows) + np.arange(nrows.sum()) - np.repeat(start, nrows)
    fi = cid * W + t
    flat = lambda a: a.reshape(-1)[fi]  # noqa: E731
    nb1, ns1 = D.nb[cid, t + 1], D.ns[cid, t + 1]
    df = pd.DataFrame({"cid": cid.astype(np.int32), "t": t.astype(np.int16),
                       "weeks_since_last_trade": flat(st["wsl"]), "n_trade_weeks_13": flat(st["n13"]), "n_holdings": flat(st["n_hold"]),
                       "portfolio_unrealised_return": flat(st["port_ret"]), "share_of_holdings_in_loss": flat(st["share_loss"]),
                       "last_trade_was_buy": flat(st["lastbuy"]),
                       "market_ret_1w": D.mret1[t].astype(np.float32), "market_ret_4w": D.mret4[t].astype(np.float32), "market_drawdown_13w": D.mdd13[t].astype(np.float32),
                       "y_trade": ((nb1 + ns1) > 0).astype(np.int8),
                       "y_class": np.where(nb1 + ns1 == 0, -1, np.where(ns1 == 0, 0, np.where(nb1 == 0, 1, 2))).astype(np.int8)})
    assert_week_ok(int(df["t"].max()) + 1, "T1 目標週")
    return df


def _key(cid, isin, week) -> np.ndarray:
    return (np.asarray(cid, dtype=np.int64) * len(_NISIN) + np.asarray(isin, dtype=np.int64)) * W_ALL + np.asarray(week, dtype=np.int64)


_NISIN: list = []  # 組鍵用的 ISIN 數（build 時設定）


def _lookup(keys_sorted: np.ndarray, vals: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.searchsorted(keys_sorted, q)
    hit = (i < len(keys_sorted)) & (keys_sorted[np.minimum(i, len(keys_sorted) - 1)] == q)
    return hit, np.where(hit, vals[np.minimum(i, len(keys_sorted) - 1)], 0.0)


def t2_table(D: Data, t1: pd.DataFrame) -> pd.DataFrame:
    """T2：下週有賣出的客戶週 × 當時持有的每一檔。目標 sold、賣出比例等級。"""
    _NISIN[:] = D.isins
    W = W_ALL
    sr = t1[t1["y_class"].isin([1, 2])]
    sk = np.unique(sr["cid"].to_numpy(np.int64) * W + sr["t"].to_numpy(np.int64))
    pos = D.pos
    pk = pos["cid"].to_numpy() * W + pos["week"].to_numpy()
    p = pos[np.isin(pk, sk)].reset_index(drop=True)
    rk = p["cid"].to_numpy() * W + p["week"].to_numpy()
    _, inv = np.unique(rk, return_inverse=True)
    tot = np.bincount(inv, weights=p["value"].to_numpy(float))
    sells = D.sells.assign(k=_key(D.sells["cid"], D.sells["isin"], D.sells["week"])).sort_values("k")
    hit, sold_u = _lookup(sells["k"].to_numpy(), sells["units"].to_numpy(float), _key(p["cid"], p["isin"], p["week"] + 1))
    units = p["units"].to_numpy(float)
    frac = np.clip(sold_u / np.where(units > 0, units, 1), 0, 1)
    y = hit & (sold_u > 0)
    anyrow = np.bincount(inv, weights=y.astype(float)) > 0
    keep = anyrow[inv]
    wk = p["week"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        r4 = D.price[p["isin"].to_numpy(), wk] / D.price[p["isin"].to_numpy(), np.maximum(wk - 4, 0)] - 1.0
    r4 = np.where(wk >= 4, r4, np.nan)
    fcls = np.where(frac < 0.5, 0, np.where(frac < 1 - 1e-6, 1, 2))
    out = pd.DataFrame({"cid": p["cid"], "t": wk.astype(np.int16), "holding_unrealised_return": p["ret"].astype(np.float32), "weeks_held": p["age_wk"].astype(np.float32),
                        "weight_in_portfolio": (p["value"].to_numpy(float) / np.where(tot[inv] > 0, tot[inv], 1)).astype(np.float32),
                        "category": p["cat"].astype(np.float32), "asset_ret_4w": r4.astype(np.float32), "y_sold": y.astype(np.int8),
                        "y_frac": np.where(y, fcls, -1).astype(np.int8), "frac": np.where(y, frac, np.nan).astype(np.float32)})
    return out[keep].reset_index(drop=True)


def t3_table(D: Data, t1: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """T3：下週有買進的客戶週 × 候選（近 4 週買家最多的前 30 檔 + 已持有）。"""
    _NISIN[:] = D.isins
    W, A = W_ALL, len(D.isins)
    br = t1[t1["y_class"].isin([0, 2])]
    bc, bt = br["cid"].to_numpy(np.int64), br["t"].to_numpy(np.int64)
    nrow = len(br)
    top = np.argsort(-D.pop4, axis=0, kind="stable")[:TOP_N].T  # (W, 30)
    cand_isin = top[bt]  # (nrow, 30)
    ci_ = np.repeat(np.arange(nrow), TOP_N)
    cand = pd.DataFrame({"row": ci_, "cid": bc[ci_], "t": bt[ci_], "isin": cand_isin.ravel()})
    rk = bc * W + bt
    order = np.argsort(rk, kind="stable")
    pos = D.pos
    pk = pos["cid"].to_numpy() * W + pos["week"].to_numpy()
    sel = np.isin(pk, rk)
    p = pos[sel].reset_index(drop=True)
    prow = order[np.searchsorted(rk[order], p["cid"].to_numpy() * W + p["week"].to_numpy())]
    held = pd.DataFrame({"row": prow, "cid": p["cid"].to_numpy(), "t": p["week"].to_numpy(), "isin": p["isin"].to_numpy()})
    hk = _key(held["row"], held["isin"], 0)  # 以 (row, isin) 為鍵
    ck = _key(cand["row"], cand["isin"], 0)
    extra = held[~np.isin(hk, ck)]
    allc = pd.concat([cand, extra], ignore_index=True)
    ak = _key(allc["row"], allc["isin"], 0)
    already = np.isin(ak, hk)
    hc = np.zeros((nrow, 3), dtype=bool)
    hcat = D.cat[held["isin"].to_numpy()]
    m = hcat >= 0
    hc[held["row"].to_numpy()[m], hcat[m]] = True
    ac = D.cat[allc["isin"].to_numpy()]
    same = np.where(ac >= 0, hc[allc["row"].to_numpy(), np.maximum(ac, 0)], False)
    buys = D.buys.assign(k=_key(D.buys["cid"], D.buys["isin"], D.buys["week"])).sort_values("k")
    hit, _ = _lookup(buys["k"].to_numpy(), buys["value"].to_numpy(float), _key(allc["cid"], allc["isin"], allc["t"] + 1))
    ii, tt = allc["isin"].to_numpy(), allc["t"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        r4 = np.where(tt >= 4, D.price[ii, tt] / D.price[ii, np.maximum(tt - 4, 0)] - 1.0, np.nan)
    out = pd.DataFrame({"cid": allc["cid"].to_numpy(), "t": tt.astype(np.int16), "row": allc["row"].to_numpy(), "asset_ret_4w": r4.astype(np.float32),
                        "log1p_popularity": np.log1p(D.pop4[ii, tt]).astype(np.float32), "already_held": already.astype(np.int8),
                        "same_category_as_a_holding": same.astype(np.int8), "category": ac.astype(np.float32), "y_buy": hit.astype(np.int8)})
    n_buys_all = len(D.buys[np.isin(D.buys["cid"].to_numpy() * W + D.buys["week"].to_numpy() - 1, rk)])
    cov = {"candidate_rows": int(len(out)), "buy_rows_in_candidates": int(out["y_buy"].sum()), "buys_in_those_weeks": int(n_buys_all),
           "coverage": float(out["y_buy"].sum() / max(n_buys_all, 1))}
    return out, cov


def t4_table(D: Data, st: dict[str, np.ndarray]) -> pd.DataFrame:
    """T4：每一筆（客戶, ISIN, 週）買進，特徵取前一週末。過去買進金額中位數 = 前 10 筆買進的中位數（不含當週）。"""
    b = D.buys.sort_values(["cid", "week", "isin"]).reset_index(drop=True)
    b["roll"] = b.groupby("cid")["value"].rolling(10, min_periods=1).median().reset_index(level=0, drop=True).sort_index().to_numpy()
    last = b.groupby(["cid", "week"], sort=False).tail(1)[["cid", "week", "roll"]].copy()
    last["prev"] = last.groupby("cid")["roll"].shift(1)
    b = b.merge(last[["cid", "week", "prev"]], on=["cid", "week"], how="left")
    t = b["week"].to_numpy().astype(np.int64) - 1
    b = b[(t >= D.entry[b["cid"].to_numpy()]) & (t >= 0) & D.ok[b["cid"].to_numpy()]].reset_index(drop=True)
    t = b["week"].to_numpy().astype(np.int64) - 1
    hv = st["hval"][b["cid"].to_numpy(), t]
    return pd.DataFrame({"cid": b["cid"].to_numpy(), "t": t.astype(np.int16), "log_median_past_buy_value": np.log(b["prev"].to_numpy(float)).astype(np.float32),
                         "log_portfolio_value": np.log1p(hv).astype(np.float32), "market_ret_4w": D.mret4[t].astype(np.float32), "value": b["value"].to_numpy(float)})


# ---------------------------------------------------------------------------------------------
# 基準模型訓練
# ---------------------------------------------------------------------------------------------


def lgb_params(objective: str, num_class: int | None, quick: bool) -> dict[str, Any]:
    p = {**{k: v for k, v in fm.GBM_PARAMS.items()}, "learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 1.0,
         "bagging_fraction": 1.0, "bagging_freq": 0, "lambda_l2": 10.0, "objective": objective, "seed": SEED, "num_threads": THREADS,
         "deterministic": True, "force_row_wise": True, "verbose": -1}
    if num_class:
        p.update(num_class=num_class, metric="multi_logloss")
    else:
        p["metric"] = "binary_logloss"
    return p


def fit_lgb(X: np.ndarray, y: np.ndarray, tr: np.ndarray, es: np.ndarray, names: list[str], num_class: int | None, quick: bool):
    """先在 tr 擬合並用 es 早停，再用 tr ∪ es 以同樣輪數重擬合。回傳 (模型, 最佳輪數)。"""
    import lightgbm as lgb

    obj = "multiclass" if num_class else "binary"
    params = lgb_params(obj, num_class, quick)
    cap = 120 if quick else 600
    d_tr = lgb.Dataset(X[tr], y[tr], feature_name=names, free_raw_data=True)
    d_es = lgb.Dataset(X[es], y[es], reference=d_tr)
    b = lgb.train(params, d_tr, cap, valid_sets=[d_es], callbacks=[lgb.early_stopping(30, verbose=False)])
    best = max(int(b.best_iteration), 20)
    full = tr | es
    b2 = lgb.train(params, lgb.Dataset(X[full], y[full], feature_name=names), best)
    return b2, best


def logloss_bin(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logloss_multi(y: np.ndarray, P: np.ndarray) -> float:
    P = np.clip(P, 1e-6, 1.0)
    return float(-np.mean(np.log(P[np.arange(len(y)), y])))


def split_masks(t_target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """目標週 → (擬合訓練, 擬合內早停, 2021 健檢)。2020-12-28 起那週跨年，丟棄。"""
    tr = t_target < VAL_FIRST_TARGET
    es = (t_target >= VAL_FIRST_TARGET) & (t_target <= FIT_LAST_TARGET)
    sa = t_target >= SANITY_FIRST_TARGET
    return tr, es, sa


def train_base(D: Data, quick: bool, out_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    st = customer_week_state(D)
    log("T1 表…")
    t1 = t1_table(D, st)
    res: dict[str, Any] = {"quick": quick, "seed": SEED, "fit_period": "目標週 2018-01 .. 2020-12", "sanity_period": "目標週 2021-01 .. 2021-12（只作健檢）",
                           "t1_rows": int(len(t1))}
    boosters: dict[str, Any] = {}
    meta: dict[str, Any] = {"t1_feats": T1_FEATS, "t2_feats": T2_FEATS, "t3_feats": T3_FEATS, "t4_feats": T4_FEATS, "seed": SEED,
                            "lightgbm": __import__("lightgbm").__version__}

    # ---- T1 交易與否 ----
    tt = t1["t"].to_numpy().astype(int) + 1
    tr, es, sa = split_masks(tt)
    X = t1[T1_FEATS].to_numpy(np.float32)
    y = t1["y_trade"].to_numpy()
    b, best = fit_lgb(X, y, tr, es, T1_FEATS, None, quick)
    p_sa = b.predict(X[sa], num_threads=THREADS)
    const = float(y[tr | es].mean())
    res["t1_trade"] = {"n_fit": int((tr | es).sum()), "n_sanity": int(sa.sum()), "rounds": best, "logloss_2021": logloss_bin(y[sa], p_sa),
                       "logloss_const_2021": logloss_bin(y[sa], np.full(sa.sum(), const)), "trade_rate_fit": const, "trade_rate_2021": float(y[sa].mean()), "mean_pred_2021": float(p_sa.mean())}
    boosters["t1_trade"] = b
    log(f"T1 交易：{res['t1_trade']}")

    # ---- T1 類型 ----
    m = (t1["y_trade"].to_numpy() == 1)
    yc = t1["y_class"].to_numpy().astype(int)
    b, best = fit_lgb(X[m], yc[m], tr[m], es[m], T1_FEATS, 3, quick)
    P = b.predict(X[m][sa[m]], num_threads=THREADS).reshape(-1, 3)
    prior = np.bincount(yc[m][tr[m] | es[m]], minlength=3) / max((tr[m] | es[m]).sum(), 1)
    res["t1_type"] = {"n_fit": int((tr | es)[m].sum()), "n_sanity": int(sa[m].sum()), "rounds": best, "logloss_2021": logloss_multi(yc[m][sa[m]], P),
                      "logloss_const_2021": logloss_multi(yc[m][sa[m]], np.tile(prior, (int(sa[m].sum()), 1))), "class_prior_fit": prior.tolist(),
                      "class_share_2021": (np.bincount(yc[m][sa[m]], minlength=3) / max(sa[m].sum(), 1)).tolist(), "classes": ["buy_only", "sell_only", "both"]}
    boosters["t1_type"] = b
    log(f"T1 類型：{res['t1_type']}")

    # ---- T2 ----
    log("T2 表…")
    t2 = t2_table(D, t1)
    t2t = t2["t"].to_numpy().astype(int) + 1
    tr2, es2, sa2 = split_masks(t2t)
    X2 = t2[T2_FEATS].to_numpy(np.float32)
    y2 = t2["y_sold"].to_numpy()
    b, best = fit_lgb(X2, y2, tr2, es2, T2_FEATS, None, quick)
    p2 = b.predict(X2[sa2], num_threads=THREADS)
    # 列內正規化後的「哪一檔被賣」：以列為單位的 top-1 命中率 vs 隨機
    rk = t2["cid"].to_numpy(np.int64) * W_ALL + t2["t"].to_numpy(np.int64)
    sub = t2[sa2].assign(p=p2, rk=rk[sa2])
    top1 = sub.loc[sub.groupby("rk")["p"].idxmax()]
    rnd = (sub.groupby("rk")["y_sold"].sum() / sub.groupby("rk").size()).mean()
    res["t2_sold"] = {"n_fit": int((tr2 | es2).sum()), "n_sanity": int(sa2.sum()), "rounds": best, "logloss_2021": logloss_bin(y2[sa2], p2),
                      "logloss_const_2021": logloss_bin(y2[sa2], np.full(sa2.sum(), float(y2[tr2 | es2].mean()))), "sold_rate_fit": float(y2[tr2 | es2].mean()),
                      "top1_hit_2021": float(top1["y_sold"].mean()), "random_hit_2021": float(rnd)}
    boosters["t2_sold"] = b
    log(f"T2 賣哪一檔：{res['t2_sold']}")
    ms = y2 == 1
    yf = t2["y_frac"].to_numpy().astype(int)
    b, best = fit_lgb(X2[ms], yf[ms], tr2[ms], es2[ms], T2_FEATS, 3, quick)
    Pf = b.predict(X2[ms][sa2[ms]], num_threads=THREADS).reshape(-1, 3)
    prior = np.bincount(yf[ms][tr2[ms] | es2[ms]], minlength=3) / max((tr2 | es2)[ms].sum(), 1)
    fr = t2["frac"].to_numpy()
    frac_means = [float(np.nanmean(fr[ms & (yf == k) & (tr2 | es2)])) if (ms & (yf == k) & (tr2 | es2)).any() else (0.25, 0.75, 1.0)[k] for k in range(3)]
    frac_means[2] = 1.0
    res["t2_frac"] = {"n_fit": int((tr2 | es2)[ms].sum()), "n_sanity": int(sa2[ms].sum()), "rounds": best, "logloss_2021": logloss_multi(yf[ms][sa2[ms]], Pf),
                      "logloss_const_2021": logloss_multi(yf[ms][sa2[ms]], np.tile(prior, (int(sa2[ms].sum()), 1))), "class_prior_fit": prior.tolist(),
                      "frac_means": frac_means, "classes": ["<50%", "50-<100%", "100%"]}
    boosters["t2_frac"] = b
    log(f"T2 賣多少：{res['t2_frac']}")
    meta["frac_means"] = frac_means
    del t2, X2

    # ---- T3 ----
    log("T3 表…")
    t3, cov = t3_table(D, t1)
    t3t = t3["t"].to_numpy().astype(int) + 1
    tr3, es3, sa3 = split_masks(t3t)
    keep = tr3 | es3 | sa3
    X3 = t3[T3_FEATS].to_numpy(np.float32)
    y3 = t3["y_buy"].to_numpy()
    b, best = fit_lgb(X3, y3, tr3, es3, T3_FEATS, None, quick)
    p3 = b.predict(X3[sa3], num_threads=THREADS)
    sub = t3[sa3].assign(p=p3)
    top1 = sub.loc[sub.groupby("row")["p"].idxmax()]
    res["t3_buy"] = {"n_fit": int((tr3 | es3).sum()), "n_sanity": int(sa3.sum()), "rounds": best, "logloss_2021": logloss_bin(y3[sa3], p3),
                     "logloss_const_2021": logloss_bin(y3[sa3], np.full(sa3.sum(), float(y3[tr3 | es3].mean()))), "buy_rate_fit": float(y3[tr3 | es3].mean()),
                     "top1_hit_2021": float(top1["y_buy"].mean()), "random_hit_2021": float((sub.groupby("row")["y_buy"].sum() / sub.groupby("row").size()).mean()),
                     "candidate_coverage": cov}
    boosters["t3_buy"] = b
    log(f"T3 買哪一檔：{res['t3_buy']}")
    fit3 = tr3 | es3
    lp = X3[fit3, 1]
    meta["pop_mu"], meta["pop_sd"] = float(lp.mean()), float(lp.std())
    del t3, X3

    # ---- T4 ----
    log("T4 表…")
    t4 = t4_table(D, st)
    t4t = t4["t"].to_numpy().astype(int) + 1
    tr4, es4, sa4 = split_masks(t4t)
    fit4 = tr4 | es4
    val = t4["value"].to_numpy()
    edges = np.quantile(val[fit4], np.linspace(0, 1, N_BUCKETS + 1)[1:-1])
    yb = np.searchsorted(edges, val, side="right").astype(int)
    typical = [float(np.median(val[fit4 & (yb == k)])) for k in range(N_BUCKETS)]
    X4 = t4[T4_FEATS].to_numpy(np.float32)
    b, best = fit_lgb(X4, yb, tr4, es4, T4_FEATS, N_BUCKETS, quick)
    P4 = b.predict(X4[sa4], num_threads=THREADS).reshape(-1, N_BUCKETS)
    prior = np.bincount(yb[fit4], minlength=N_BUCKETS) / max(fit4.sum(), 1)
    res["t4_bucket"] = {"n_fit": int(fit4.sum()), "n_sanity": int(sa4.sum()), "rounds": best, "logloss_2021": logloss_multi(yb[sa4], P4),
                        "logloss_const_2021": logloss_multi(yb[sa4], np.tile(prior, (int(sa4.sum()), 1))), "bucket_edges": edges.tolist(), "bucket_typical": typical}
    boosters["t4_bucket"] = b
    log(f"T4 買多少：{res['t4_bucket']}")
    meta.update(bucket_edges=edges.tolist(), bucket_typical=typical)

    for k, bst in boosters.items():
        bst.save_model(str(out_dir / MODEL_FILES[k]))
    meta["sha256"] = {k: hashlib.sha256((out_dir / f).read_bytes()).hexdigest() for k, f in MODEL_FILES.items()}
    (out_dir / "manifest.json").write_text(json.dumps(fm.rj(meta), ensure_ascii=False, indent=1), encoding="utf-8")
    res["seconds"] = round(time.time() - t0)
    return res


# ---------------------------------------------------------------------------------------------
# 世界（模擬用）
# ---------------------------------------------------------------------------------------------


def build_world(D: Data) -> World:
    """價格、大盤、人氣、初始狀態庫（第 SIM_INIT_WEEK 週末仍持有、有價格的非 DH 客戶）。"""
    st = customer_week_state(D)
    pos = D.pos[(D.pos["week"] == SIM_INIT_WEEK) & D.ok[D.pos["cid"].to_numpy()]]
    pos = pos[np.isfinite(pos["price"].to_numpy())]
    pos = pos.assign(v=pos["units"].to_numpy(float) * pos["price"].to_numpy(float)).sort_values(["cid", "isin"])
    pos = pos[pos["v"] > 0]
    cids = pos["cid"].unique()
    tot = pos.groupby("cid")["v"].transform("sum").to_numpy()
    ptr = np.concatenate([[0], np.cumsum(pos.groupby("cid", sort=True).size().to_numpy())])
    flags = st["act"][cids][:, SIM_INIT_WEEK - 12:SIM_INIT_WEEK + 1].astype(np.int8)
    ws = pd.DatetimeIndex(D.cfg.start + pd.to_timedelta(np.arange(W_ALL) * 7, unit="D"))
    return World(price=D.price, pxf=D.pxf, cat=D.cat.astype(int), mret1=D.mret1, mret4=D.mret4, mdd13=D.mdd13, pop4=D.pop4, week_start=ws,
                 init_ptr=ptr.astype(np.int64), init_asset=pos["isin"].to_numpy(np.int64), init_w=pos["v"].to_numpy() / tot, init_age=pos["age_wk"].to_numpy(np.int64),
                 init_flags=flags, init_wsl=st["wsl"][cids, SIM_INIT_WEEK].astype(float), init_lastbuy=st["lastbuy"][cids, SIM_INIT_WEEK].astype(float))


# ---------------------------------------------------------------------------------------------
# 人格集合
# ---------------------------------------------------------------------------------------------

ARCHETYPES: dict[str, dict[str, int]] = {
    "none": {},
    "處分型(disposition)": {"disposition": 2},
    "攤平型(averaging_down)": {"averaging_down": 2},
    "過度自信型(overconfidence+activity)": {"overconfidence": 2, "activity": 1},
    "追高型(momentum+2)": {"momentum": 2},
    "逢低型(momentum-2)": {"momentum": -2},
    "羊群型(herding)": {"herding": 2},
    "恐慌型(panic)": {"panic": 2},
    "注意力有限型(inattention+activity-1)": {"inattention": 2, "activity": -1},
}


def pack(specs: list[dict[str, int]], init: np.ndarray, pool: np.ndarray, ukey: np.ndarray, group: np.ndarray, names: list[str], rep: np.ndarray) -> Traders:
    lv = np.zeros((len(specs), len(BIASES)), dtype=np.int8)
    act, amt = np.zeros(len(specs)), np.zeros(len(specs))
    for i, s in enumerate(specs):
        for k, v in s.items():
            if k == "activity":
                act[i] = v
            elif k == "amount":
                amt[i] = v
            else:
                lv[i, BI[k]] = v
    return Traders(lv, act, amt, np.asarray(init), np.asarray(pool), np.asarray(ukey), np.asarray(group), names, np.asarray(rep))


def archetype_traders(n_init: int, n_per: int, reps: int, seed: int) -> Traders:
    rng = np.random.default_rng(seed)
    names = list(ARCHETYPES)
    specs, init, pool, ukey, group, rep = [], [], [], [], [], []
    for r in range(reps):
        base_init = rng.integers(0, n_init, n_per)  # 各群組共用（配對）
        for g, nm in enumerate(names):
            for i in range(n_per):
                specs.append(ARCHETYPES[nm]); init.append(base_init[i]); pool.append(r * len(names) + g); ukey.append(r * n_per + i); group.append(g); rep.append(r)
    return pack(specs, init, pool, ukey, group, names, rep)


LEVEL_PROBS = {-2: 0.05, -1: 0.2, 0: 0.5, 1: 0.2, 2: 0.05}
DISPOSITION_PROBS = {-2: 0.02, -1: 0.08, 0: 0.30, 1: 0.35, 2: 0.25}  # 處分效應偏正


def sample_levels(rng: np.random.Generator, n: int) -> list[dict[str, int]]:
    def draw(probs):
        return int(rng.choice(list(probs), p=list(probs.values())))
    out = []
    for _ in range(n):
        d = {b: draw(DISPOSITION_PROBS if b == "disposition" else LEVEL_PROBS) for b in BIASES}
        d["activity"], d["amount"] = draw(LEVEL_PROBS), draw(LEVEL_PROBS)
        out.append(d)
    return out


def population_traders(n_init: int, n: int, reps: int, seed: int) -> Traders:
    rng = np.random.default_rng(seed)
    specs, init, pool, ukey, rep = [], [], [], [], []
    for r in range(reps):
        sp = sample_levels(rng, n)
        ini = rng.integers(0, n_init, n)
        for i in range(n):
            specs.append(sp[i]); init.append(ini[i]); pool.append(r); ukey.append(1000 + r * n + i); rep.append(r)
    return pack(specs, init, pool, ukey, np.zeros(len(specs), dtype=int), ["population"], rep)


def load_taiwan(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def center_records(recs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """把台灣人格的等級改成「相對其他台灣人格」：每一項減掉 340 位的中位數，再截在 −2..+2。

    AI 定等級時，0 對照的是「一般台灣散戶」；基底模型學的是希臘銀行客戶的平均，兩把尺沒有對齊
    （原始等級下，多數人格交易頻率偏低、幾乎不交易）。置中後，平均的台灣人格回到基底習慣，人格之間的差異保留。
    """
    keys = [k for k in BIASES]
    med = {k: float(np.median([int(r.get("levels", {}).get(k, 0)) for r in recs])) for k in keys}
    for k in ("activity", "amount"):
        med[k] = float(np.median([int(r.get(k, 0)) for r in recs]))
    out = []
    for r in recs:
        lv = {k: int(np.clip(round(int(r.get("levels", {}).get(k, 0)) - med[k]), -2, 2)) for k in keys}
        out.append({**r, "levels": lv,
                    "activity": int(np.clip(round(int(r.get("activity", 0)) - med["activity"]), -2, 2)),
                    "amount": int(np.clip(round(int(r.get("amount", 0)) - med["amount"]), -2, 2))})
    return out, med


def taiwan_traders(recs: list[dict[str, Any]], n_init: int, reps: int, seed: int, name: str = "taiwan") -> Traders:
    rng = np.random.default_rng(seed)
    specs, init, pool, ukey, rep = [], [], [], [], []
    for r in range(reps):
        ini = rng.integers(0, n_init, len(recs))
        for i, rc in enumerate(recs):
            lv = {k: int(v) for k, v in rc.get("levels", {}).items() if k in BI}
            specs.append({**lv, "activity": int(rc.get("activity", 0)), "amount": int(rc.get("amount", 0))}); init.append(ini[i]); pool.append(r)
            ukey.append(5000 + r * len(recs) + i); rep.append(r)
    return pack(specs, init, pool, ukey, np.zeros(len(specs), dtype=int), [name], rep)


def dose_traders(bias: str, n_init: int, n_per: int, reps: int, seed: int) -> Traders:
    """單一偏誤 −2..+2 各 n_per 人；各等級共用初始狀態與亂數鍵（配對）。"""
    rng = np.random.default_rng(seed)
    specs, init, pool, ukey, group, rep = [], [], [], [], [], []
    for r in range(reps):
        ini = rng.integers(0, n_init, n_per)
        for g, lvl in enumerate(LEVELS):
            for i in range(n_per):
                specs.append({bias: lvl}); init.append(ini[i]); pool.append(r * len(LEVELS) + g); ukey.append(r * n_per + i); group.append(g); rep.append(r)
    return pack(specs, init, pool, ukey, group, [f"{bias}={l:+d}" for l in LEVELS], rep)


PRIMARY = {  # 偏誤 → [(指標, 預期方向)]；方向 +1 表示等級越高指標越高
    "disposition": [("pgr_minus_plr", +1)],
    "averaging_down": [("share_buys_into_losers", +1)],
    "overconfidence": [("trade_share", +1), ("mean_buy_amount_rel_capital", +1)],
    "momentum": [("buy_momentum_r4", +1)],
    "herding": [("buy_concentration_top5", +1)],
    "panic": [("crash_sell_share", +1)],
    "familiarity": [("share_buys_already_held", +1), ("share_buys_familiar", +1)],
    "breakeven": [("share_sells_near_cost", +1)],
    "inattention": [("trade_share", -1), ("crash_amplification", -1)],
    "activity": [("trade_share", +1)],  # 人格純量（不在 BIASES 裡）：額外檢查它也能控制交易頻率
}


def group_metrics(res: SimResult, world: World, n_boot: int = 200) -> dict[str, dict[str, dict[str, float | None]]]:
    tab = trader_table(res, world)
    out = {}
    for g, nm in enumerate(res.tr.group_names):
        sub = tab[res.tr.group == g].reset_index(drop=True)
        out[nm] = {**aggregate(sub, n_boot, seed=g), "_n_traders": {"value": float(len(sub))}}
    return out


def paired_contrast(res: SimResult, world: World, g_hi: int, g_lo: int, metrics: list[str], n_boot: int = 500, seed: int = 0) -> dict[str, dict[str, float | None]]:
    """兩個群組（共用初始狀態與亂數鍵）的指標差，以配對單位（亂數鍵）重抽的 95% 區間。"""
    tab = trader_table(res, world)
    hi, lo = tab[res.tr.group == g_hi].reset_index(drop=True), tab[res.tr.group == g_lo].reset_index(drop=True)
    if not np.array_equal(res.tr.ukey[res.tr.group == g_hi], res.tr.ukey[res.tr.group == g_lo]) or not np.array_equal(
            res.tr.init[res.tr.group == g_hi], res.tr.init[res.tr.group == g_lo]):
        raise ValueError("兩個群組沒有配對（亂數鍵或初始狀態不同）")
    ah, al = {c: hi[c].to_numpy(float) for c in hi.columns}, {c: lo[c].to_numpy(float) for c in lo.columns}
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float | None]] = {}
    draws = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(hi), len(hi))
        sh, sl = _sums(ah, idx), _sums(al, idx)
        for m in metrics:
            draws[m].append(METRICS[m](sh) - METRICS[m](sl))
    for m in metrics:
        d = METRICS[m](_sums(ah)) - METRICS[m](_sums(al))
        v = np.asarray(draws[m], dtype=float)
        ok = np.isfinite(v)
        out[m] = {"diff": float(d) if np.isfinite(d) else None, "lo": float(np.percentile(v[ok], 2.5)) if ok.sum() > 20 else None,
                  "hi": float(np.percentile(v[ok], 97.5)) if ok.sum() > 20 else None}
    return out


def monotone_report(vals: list[float], ses: list[float | None], sign: int) -> dict[str, Any]:
    v = np.asarray(vals, dtype=float) * sign
    d = np.diff(v)
    se = np.array([s if s is not None else 0.0 for s in ses], dtype=float)
    se_d = np.sqrt(se[1:] ** 2 + se[:-1] ** 2)
    rank = pd.Series(np.arange(len(v))).corr(pd.Series(v), method="spearman") if np.isfinite(v).all() else float("nan")
    return {"strictly_monotone": bool(np.isfinite(d).all() and (d > 0).all()), "monotone_within_1se": bool(np.isfinite(d).all() and (d > -se_d).all()),
            "spearman_with_level": None if not np.isfinite(rank) else float(rank), "range": float(v[-1] - v[0]) * sign if np.isfinite(v).all() else None}


# ---------------------------------------------------------------------------------------------
# 模擬實驗
# ---------------------------------------------------------------------------------------------


def save_traj(name: str, res: SimResult, sim_dir: Path = SIM_DIR) -> None:
    sim_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sim_dir / f"{name}.npz", equity=res.equity, cash=res.cash, nhold=res.nhold, traded=res.traded.astype(np.int8), bought=res.bought.astype(np.int8),
                        sold=res.sold.astype(np.int8), group=res.tr.group, rep=res.tr.rep, levels=res.tr.levels, w_first=res.w_first, w_last=res.w_last)


def run_simulate(base: BaseModels, world: World, quick: bool, out_json: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    n_per, n_pop, reps, n_dose = (20, 40, 1, 25) if quick else (100, 200, 3, 100)
    w_first = SIM_INIT_WEEK + 1
    w_last = int(np.searchsorted(world.week_start, pd.Timestamp("2020-06-29"))) if quick else LAST_WEEK
    w_last = min(w_last, LAST_WEEK)
    log(f"模擬 週 {w_first}..{w_last}（{world.week_start[w_first].date()} .. {world.week_start[w_last].date()}）；初始狀態庫 {world.n_init} 位")
    results: dict[str, Any] = {"config": {"quick": quick, "weeks": [int(w_first), int(w_last)], "traders_per_archetype": n_per, "population": n_pop, "reps": reps,
                                          "dose_traders_per_level": n_dose, "kappa": KAPPA, "top_n": TOP_N, "seed": SEED, "init_pool": world.n_init}}
    n_init = world.n_init
    timing: dict[str, float] = {}

    def run(name: str, tr: Traders, closed: bool) -> tuple[SimResult, dict]:
        s = time.time()
        res = simulate(world, base, tr, w_first, w_last, closed=closed, seed=SEED)
        save_traj(f"{name}_{'closed' if closed else 'open'}", res, OUT_DIR / "quick" / "sim" if quick else SIM_DIR)
        gm = group_metrics(res, world)
        sd = OUT_DIR / "quick" / "sim" if quick else SIM_DIR
        trader_table(res, world).assign(group=res.tr.group, rep=res.tr.rep, init=res.tr.init).to_parquet(sd / f"{name}_{'closed' if closed else 'open'}_traders.parquet")
        timing[f"{name}_{'closed' if closed else 'open'}"] = round(time.time() - s, 1)
        log(f"{name} {'閉' if closed else '開'}迴路：{tr.n} 位，{time.time() - s:.0f} 秒")
        return res, gm

    arch = archetype_traders(n_init, n_per, reps, SEED + 1)
    _, results["archetypes"] = run("archetypes", arch, False)
    pop = population_traders(n_init, n_pop, reps, SEED + 2)
    res_pop, results["population"] = run("population", pop, False)
    # 人群內：每個偏誤的等級與行為相關
    tab = trader_table(res_pop, world)
    results["population_by_bias"] = {}
    for b in BIASES:
        lvl = res_pop.tr.levels[:, BI[b]]
        results["population_by_bias"][b] = {str(int(l)): aggregate(tab[lvl == l].reset_index(drop=True), 0) for l in LEVELS if (lvl == l).sum() >= 5}
    recs = load_taiwan(TW_BIAS_PATH)
    if recs:
        _, results["taiwan"] = run("taiwan", taiwan_traders(recs, n_init, reps, SEED + 3), False)
        centered, medians = center_records(recs)
        # 同一組種子與初始狀態（配對），只差在等級是否置中
        _, results["taiwan_centered"] = run("taiwan_centered", taiwan_traders(centered, n_init, reps, SEED + 3, "taiwan_centered"), False)
        results["taiwan_centered"]["_medians_subtracted"] = medians
    else:
        log(f"沒有 {TW_BIAS_PATH.relative_to(ROOT)}，略過台灣人格")

    results["dose_response"] = {}
    dose_gm: dict[str, dict] = {}
    for b in [*BIASES, "activity"]:
        res_b, gm = run(f"dose_{b}", dose_traders(b, n_init, n_dose, reps, SEED + 4), False)
        dose_gm[b] = gm
        entry: dict[str, Any] = {"levels": list(LEVELS), "metrics": {}, "monotone": {}}
        for m, sign in PRIMARY[b]:
            vals = [gm[f"{b}={l:+d}"][m]["value"] for l in LEVELS]
            ses = [gm[f"{b}={l:+d}"][m].get("se") for l in LEVELS]
            entry["metrics"][m] = {"values": vals, "se": ses, "expected_sign": sign}
            entry["monotone"][m] = monotone_report([np.nan if v is None else v for v in vals], ses, sign)
        entry["paired_plus2_minus_minus2"] = paired_contrast(res_b, world, LEVELS.index(2), LEVELS.index(-2), [m for m, _ in PRIMARY[b]])
        entry["all_metrics"] = {f"{b}={l:+d}": {k: v["value"] for k, v in gm[f"{b}={l:+d}"].items()} for l in LEVELS}
        results["dose_response"][b] = entry

    # 閉迴路 vs 開迴路（同一批初始狀態與亂數）
    _, arch_c = run("archetypes", arch, True)
    _, pop_c = run("population", pop, True)
    _, herd_c = run("dose_herding", dose_traders("herding", n_init, n_dose, reps, SEED + 4), True)
    keys = ["trade_share", "buy_concentration_top5", "buy_concentration_top5_real", "buy_momentum_r4", "pgr_minus_plr", "mean_n_holdings", "final_return"]

    def diff(a: dict, c: dict) -> dict:
        return {nm: {k: (None if a[nm][k]["value"] is None or c[nm][k]["value"] is None else c[nm][k]["value"] - a[nm][k]["value"]) for k in keys} for nm in a}

    results["loop"] = {"definition": "閉迴路 − 開迴路（同一批初始狀態與亂數）", "archetypes": diff(results["archetypes"], arch_c), "population": diff(results["population"], pop_c),
                       "dose_herding": diff(dose_gm["herding"], herd_c), "archetypes_closed": arch_c, "population_closed": pop_c, "dose_herding_closed": herd_c}
    results["config"]["seconds_per_run"] = timing
    results["config"]["seconds_total"] = round(time.time() - t0)
    return results


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def write_json(path: Path, values: dict[str, Any]) -> None:
    """把 values 的每個鍵併進 JSON 檔（其他鍵不動）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for k, v in values.items():
        cur[k] = fm.rj(v)
    path.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8；錯誤訊息也要看得懂
    ap = argparse.ArgumentParser(description="有偏誤的交易人格原型（基準習慣模型 × 偏誤傾斜 × 逐週重播）")
    ap.add_argument("--part", choices=["base", "simulate", "all"], default="all")
    ap.add_argument("--quick", action="store_true", help="少量客戶／交易者／週數的冒煙測試；結果放在 outputs/persona_bias/quick/，不寫 docs")
    args = ap.parse_args()
    t0 = time.time()
    base_dir = OUT_DIR / "quick" / "base" if args.quick else BASE_DIR
    out_json = OUT_DIR / "quick" / "persona_bias_quick.json" if args.quick else OUT_JSON
    D = None
    if args.part in ("base", "all"):
        D = load_data(args.quick)
        res = train_base(D, args.quick, base_dir)
        write_json(out_json, {"base": res})
        log(f"基準模型已存到 {base_dir}；指標寫入 {out_json}")
    if args.part in ("simulate", "all"):
        if D is None:
            D = load_data(args.quick)
        base = BaseModels.load(base_dir)
        world = build_world(D)
        res = run_simulate(base, world, args.quick)
        cfg = res.pop("config")
        write_json(out_json, {**res, "sim_config": cfg})
        log(f"模擬結果寫入 {out_json}")
    log(f"完成，共 {time.time() - t0:.0f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
