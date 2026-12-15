"""FAR-Trans 階段 5B：從交易紀錄能訓練出對銀行有用的客戶資訊嗎？每個結果都和亂猜、不用機器學習的簡單規則比。
設計與事先登錄的規則：docs/far-trans-next.md。面板、切分、群、Boot、指標沿用階段 1（far_panel.py、far_models.py）與階段 3 的雙重保留（far_horizon.py），import 重用，不複製、不修改。

    uv run --with scikit-learn --with lightgbm --with pyarrow python scripts/experiments/far_next.py --quick                 # 冒煙（10% 面板，只到驗證期）
    uv run --with scikit-learn --with lightgbm --with pyarrow python scripts/experiments/far_next.py --stage val            # 第一步：只到驗證期（選簡單規則、N）
    uv run --with scikit-learn --with lightgbm --with pyarrow python scripts/experiments/far_next.py --stage test --confirm-final   # 第二步：測試期（一次）

目標：P1 下一次買哪一檔（排序，條件式：已知下週會買）、P2 第一次買新類別（基金 MTF、債券、股票〔探索〕）、P5 轉到網路銀行。
- 不呼叫 LLM、不用 GPU。LightGBM 與邏輯迴歸最多 5 個執行緒。
- 所有資產層級的彙總（熱門度、候選集）只用非 DH 的客戶，且嚴格截至第 t 週週日；DH 客戶的資料不進任何擬合或彙總。
- `limit_prices.csv` 的 `profitability` 用到 2022-11 的價格，不讀、不當特徵。價格只用 `close_prices.csv`（截至第 t 週週日）。
- 驗證階段（--stage val、--quick）不評分任何測試期的列（有斷言）。
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "5")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_horizon as fh  # noqa: E402
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_next.json"
VAL_JSON = ROOT / "outputs" / "far_next" / "val_stage.json"
QUICK_DIR = fp.OUT_DIR / "quick"
SEED = 42
THREADS = 5  # 另一個 agent 同時在跑：LightGBM 與 BLAS 上限
H = 13  # P2、P5 的窗口（週）
CAND_GRID = (13, 26, 52, 104)  # P1 候選集回看週數 N 的候選（驗證期選）
NEG_PER_UNIT = 100  # P1 訓練與早停：每個單位抽 100 個負例（只在訓練；評估用完整候選集）
TOPS = (0.05, 0.10, 0.20)
HIT_KS = (1, 5, 10)
BIG = 10**6
# 實務門檻（看測試期之前寫定，理由見文件 §6）
THRESH = {"ll_rel": 0.01, "capture10": 0.02, "p1_hit10": 0.02, "p1_hit1_old": 0.02}  # 「重買舊的」的 hit@10 已飽和（驗證期簡單規則 0.94），改看 hit@1
# 第一步（驗證期，2026-11-17）選出的設定；第二步照這份執行，不重選（文件 §10）。規則 = 驗證期簡單規則裡最好的；模型 = L2、L3 裡驗證期較好的。
LOCKED: dict[str, Any] = {
    "p1": {"N": 13, "all": {"rule": "rebuy_rec_pop4", "model": "L3A"}, "old": {"rule": "rebuy_rec_pop4", "model": "L3A"}, "new": {"rule": "pop4", "model": "L3A"}},
    "p2-mtf": {"rule": "neg_tenure_wk", "rule_auc": "neg_tenure_wk", "model": "L3"},
    "p2-bond": {"rule": "hold_value_log", "rule_auc": "hold_value_log", "model": "L2"},
    "p2-stock": {"rule": "neg_tenure_wk", "rule_auc": "neg_tenure_wk", "model": "L3"},  # 探索，不計入成功判定
    "p5-inet": {"rule": "hold_value_log", "rule_auc": "n_pos", "model": "L3"},
    "p5-inet_b": {"rule": "open_inet", "rule_auc": "n_pos", "model": "L2"},  # 敏感度，不計入成功判定
}
QUICK = False  # main 依 --quick 設定

# ---------------------------------------------------------------------------------------------
# 特徵欄位
# ---------------------------------------------------------------------------------------------

BEH = fm.BEH  # 階段 1 的行為特徵（25 + 市場 3）
KYC = fm.KYC
P1_ASSET = ["a_cat", "a_sub", "a_sector", "a_lp1", "a_lp4", "a_lp13", "a_lp52", "a_lpcum", "a_sh13", "a_lsell4", "a_ret1", "a_ret4", "a_ret13", "a_ret26", "a_dd52", "a_vol13", "a_age"]
P1_PAIR = ["p_known", "p_held", "p_lnbuy", "p_wsl_buy", "p_lnsell", "p_wsl_sell", "p_pos_ret", "p_pos_age", "p_cat_match"]
P1_CUST = [*BEH, "c_ndistinct"]
P1_FEATURES = [*P1_ASSET, *P1_PAIR, *P1_CUST]
FORBIDDEN_COLUMNS = ("profitability",)  # limit_prices.csv 的欄位，永遠不能當特徵

P1_RULES = ["pop_train", "pop_cum", "pop4", "pop13", "pop52", "rebuy_rec_pop4", "rebuy_cnt_pop4", "rebuy_rec_pop13", "rebuy_cnt_pop13"]
P1_NEW_RULES = ["pop_train", "pop_cum", "pop4", "pop13", "pop52"]  # 「買新的」：已知的資產不在候選裡，重買規則退化成熱門度

P2_RULES = ["n_tx_13w", "n_tx_52w", "act_wk_52w", "hold_value_log", "n_pos", "tenure_wk", "n_touched"]  # 每個再加反向（neg_）：符號也由驗證期決定
P5_RULES = ["n_tx_13w", "n_tx_52w", "act_wk_52w", "hold_value_log", "tenure_wk", "n_pos", "ch_phone", "ch_branch"]
TIME_COLS = ("idx_ret_1w", "idx_ret_4w", "idx_vol_4w", "mk_share4", "mk_share13", "mk_adopt13", "mk_pen")  # 週層級（全體共用）的欄位：L3x 不用，看時間指紋有沒有害處（探索）


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


rj = fm.rj


# ---------------------------------------------------------------------------------------------
# 小工具：稠密矩陣、前綴和、視窗
# ---------------------------------------------------------------------------------------------


def dense2(i: np.ndarray, w: np.ndarray, n_i: int, n_w: int, weights: np.ndarray | None = None) -> np.ndarray:
    """(i, w) 稠密矩陣：落在同格的筆數（或權重和）。"""
    flat = np.asarray(i, np.int64) * n_w + np.asarray(w, np.int64)
    return np.bincount(flat, weights=weights, minlength=n_i * n_w).reshape(n_i, n_w)


def prefix(mat: np.ndarray) -> np.ndarray:
    """沿週（軸 1）的前綴和，cs[:, k] = 第 0 到 k−1 週的和（多一個前導 0 欄）。"""
    cs = np.zeros((mat.shape[0], mat.shape[1] + 1))
    np.cumsum(mat, axis=1, out=cs[:, 1:])
    return cs


def window_all(cs: np.ndarray, k: int) -> np.ndarray:
    """(i, 週) 矩陣：第 t 週的視窗和 = 第 (t−k, t] 週（含第 t 週，不足 k 週就從第 0 週起）。只用到第 t 週為止的資料。"""
    n_w = cs.shape[1] - 1
    idx = np.maximum(np.arange(n_w) + 1 - k, 0)
    return cs[:, 1:] - cs[:, idx]


def first_week_by(cid: np.ndarray, week: np.ndarray, n: int) -> np.ndarray:
    """每個客戶的最小週（沒有 = BIG）。"""
    ft = np.full(n, BIG, np.int64)
    if len(cid):
        np.minimum.at(ft, np.asarray(cid, np.int64), np.asarray(week, np.int64))
    return ft


# ---------------------------------------------------------------------------------------------
# 排序指標（對平手取精確期望）
# ---------------------------------------------------------------------------------------------

_LF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 4001, dtype=np.float64)))])  # log(n!)


def _logc(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    return _LF[n] - _LF[k] - _LF[n - k]


class RankPrep:
    """把候選列依各單位內的分數排序，找出平手的區段。分數由大到小（keys 是字典序，第一個最優先）；同分者視為隨機次序，指標取期望（精確）。

    u：單位編號（非遞減）；keys：分數陣列的清單；n_units：單位總數（沒有任何候選列的單位，指標為 0）。
    """

    def __init__(self, u: np.ndarray, keys: list[np.ndarray], n_units: int):
        self.n_units = n_units
        u = np.asarray(u, np.int64)
        n = len(u)
        if n == 0:
            self.empty = True
            return
        self.empty = False
        ks = [np.nan_to_num(np.asarray(k, np.float64), nan=-np.inf) for k in keys]
        self.order = np.lexsort(tuple(-k for k in reversed(ks)) + (u,)) if ks else np.argsort(u, kind="stable")
        us = u[self.order]
        ksort = [k[self.order] for k in ks]
        unit_new = np.ones(n, bool)
        unit_new[1:] = us[1:] != us[:-1]
        starts = np.flatnonzero(unit_new)
        pos = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
        run_new = unit_new.copy()
        for k in ksort:
            run_new[1:] |= k[1:] != k[:-1]
        run_first = np.flatnonzero(run_new)
        run_id = np.cumsum(run_new) - 1
        run_size = np.diff(np.r_[run_first, n])
        self.us = us
        self.b_row = pos[run_first][run_id]  # 嚴格排在前面的列數
        self.g_row = run_size[run_id]  # 平手區段的大小

    def metrics(self, truth: np.ndarray) -> dict[str, np.ndarray]:
        """每單位：hit@1/5/10（前 k 名內有正解的機率）、mrr（第一個正解的倒數名次的期望）、cov（正解在候選裡）。對平手取精確期望。"""
        nu = self.n_units
        out = {f"hit{k}": np.zeros(nu) for k in HIT_KS} | {"mrr": np.zeros(nu), "cov": np.zeros(nu)}
        if self.empty:
            return out
        tr = np.flatnonzero(np.asarray(truth, bool)[self.order])
        if len(tr) == 0:
            return out
        ut, bt, gt = self.us[tr], self.b_row[tr], self.g_row[tr]
        minb = np.full(nu, BIG, np.int64)
        np.minimum.at(minb, ut, bt)
        sel = bt == minb[ut]  # 第一個含正解的平手區段
        m = np.bincount(ut[sel], minlength=nu).astype(np.int64)
        g = np.zeros(nu, np.int64)
        g[ut[sel]] = gt[sel]
        has = m > 0
        b = np.where(has, minb, 0)
        out["cov"] = has.astype(float)
        mm, gg = m[has], g[has]
        for k in HIT_KS:
            s = np.clip(k - b[has], 0, gg)
            miss = np.where(s <= gg - mm, np.exp(_logc(gg - mm, np.minimum(s, gg - mm)) - _logc(gg, s)), 0.0)
            out[f"hit{k}"][has] = 1.0 - miss
        # mrr：Σ_{r=1}^{G−m+1} C(G−r, m−1)/C(G, m) / (b + r)
        ln = gg - mm + 1
        tot = int(ln.sum())
        unit_of = np.repeat(np.arange(len(gg)), ln)
        r = np.arange(tot) - np.repeat(np.cumsum(ln) - ln, ln) + 1
        gR, mR, bR = gg[unit_of], mm[unit_of], b[has][unit_of]
        pr = np.exp(_logc(gR - r, mR - 1) - _logc(gR, mR))
        mrr = np.bincount(unit_of, weights=pr / (bR + r), minlength=len(gg))
        out["mrr"][has] = mrr
        return out


def capture_weights(group: np.ndarray, score: np.ndarray, frac: float) -> np.ndarray:
    """每個 group（原點週）內依 score 由高到低取前 frac；同分者平均分配名額（期望）。回傳每列被選中的權重 [0, 1]（Σ 權重 = frac × 列數，亂猜 = frac）。"""
    group = np.asarray(group)
    score = np.nan_to_num(np.asarray(score, np.float64), nan=-np.inf)
    n = len(score)
    w = np.zeros(n)
    if n == 0:
        return w
    order = np.lexsort((-score, group))
    g, s = group[order], score[order]
    new_g = np.ones(n, bool)
    new_g[1:] = g[1:] != g[:-1]
    gstarts = np.flatnonzero(new_g)
    gsize = np.diff(np.r_[gstarts, n])
    pos = np.arange(n) - np.repeat(gstarts, gsize)
    k_row = np.repeat(frac * gsize, gsize)
    new_run = new_g.copy()
    new_run[1:] |= s[1:] != s[:-1]
    rstarts = np.flatnonzero(new_run)
    rsize = np.diff(np.r_[rstarts, n])
    rid = np.cumsum(new_run) - 1
    slots = np.clip(k_row[rstarts] - pos[rstarts], 0, rsize)  # 這個平手區段拿到的名額（可為小數）
    w[order] = (slots / rsize)[rid]
    return w


def auc_rank(y: np.ndarray, s: np.ndarray) -> float:
    """AUC（同分算 0.5）。"""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(np.asarray(s, np.float64)).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logloss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), fm.EPS, 1 - fm.EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def est_rel(boot: fm.Boot, loss_best: np.ndarray, loss_simple: np.ndarray) -> fm.Est:
    """相對改善 1 − LL(best)/LL(simple)，配對 bootstrap。"""
    n = boot.sums(np.ones(len(loss_best)))
    lb, ls = boot.ratio(boot.sums(loss_best), n), boot.ratio(boot.sums(loss_simple), n)
    return fm.Est(1.0 - lb.point / ls.point, 1.0 - lb.draws / ls.draws)


def est_capture(boot: fm.Boot, y: np.ndarray, w: np.ndarray) -> fm.Est:
    """捕捉率 = 被選中的正例 ÷ 全部正例（群 bootstrap）。"""
    return boot.ratio(boot.sums(w * y), boot.sums(y))


# ---------------------------------------------------------------------------------------------
# 資料脈絡
# ---------------------------------------------------------------------------------------------


@dataclass
class Ctx:
    cfg: fp.Config
    panel: pd.DataFrame
    customers: pd.DataFrame  # customerID, cid, cluster, entry_week, opening_start
    ev: pd.DataFrame  # 全部交易：cid, isin, week, side(1 買), cat, ch(0 網銀 1 電話 2 分行), is_open
    isins: list[str]
    cat_of: np.ndarray
    sub_of: np.ndarray
    sector_of: np.ndarray
    price: np.ndarray  # (資產, 週)，過時 = NaN
    pos: pd.DataFrame  # 持倉表
    L: int
    W: int
    is_dh: np.ndarray  # 每個客戶是否在 DH
    entry: np.ndarray  # 每個客戶在面板的第一週（沒有面板列 = BIG）
    start: np.ndarray  # 每個客戶在面板的第一列位置
    train_last_week: int  # 訓練期最後一個目標週
    n_assets: int


def asset_attributes(ai: pd.DataFrame, isins: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """資產的靜態屬性（子類別、行業）。和面板同一個「最新一列」規則（asset_table）；類別在同一時間戳重複的 5 檔以那一列為準。
    不使用 marketID、資料表的時間戳（時間戳是資產進入資料集的日期，不是屬性）。"""
    a = ai.sort_values("timestamp").groupby("ISIN").tail(1).set_index("ISIN").reindex(isins)
    sub = a["assetSubCategory"].fillna("NA")
    sec = a["sector"].fillna("NA")
    sub_code = pd.Series(pd.factorize(sub.where(a["assetCategory"].notna(), "NA"), sort=True)[0], index=isins).to_numpy().astype(np.int16)
    sec_code = pd.Series(pd.factorize(sec.where(a["assetCategory"].notna(), "NA"), sort=True)[0], index=isins).to_numpy().astype(np.int16)
    return sub_code, sec_code


def build_events(tx: pd.DataFrame, customers: pd.DataFrame, isins: list[str], cat_of: np.ndarray, cfg: fp.Config, L: int) -> pd.DataFrame:
    tx = tx[tx["customerID"].isin(customers["customerID"])].copy()
    tx["date"] = pd.to_datetime(tx["date"]).dt.normalize()
    cmap = pd.Series(customers["cid"].to_numpy(), index=customers["customerID"])
    imap = pd.Series(np.arange(len(isins)), index=isins)
    ev = pd.DataFrame({
        "cid": cmap[tx["customerID"]].to_numpy().astype(np.int32),
        "isin": imap[tx["ISIN"]].to_numpy().astype(np.int32),
        "week": fp.week_of(tx["date"], cfg.start).astype(np.int32),
        "side": (tx["transactionType"] == "Buy").to_numpy().astype(np.int8),
        "is_open": (tx["date"] == cfg.open_date).to_numpy(),
        "ch": tx["channel"].map(fp.CHANNEL_CODE).fillna(2).to_numpy().astype(np.int8),
    })
    ev["cat"] = cat_of[ev["isin"].to_numpy()]
    return ev[ev["week"] <= L].reset_index(drop=True)


def make_ctx(panel: pd.DataFrame, customers: pd.DataFrame, pos: pd.DataFrame, tx: pd.DataFrame, ai: pd.DataFrame, cp: pd.DataFrame, cfg: fp.Config) -> Ctx:
    """原始表 + 階段 1 的面板 → 脈絡。tx 的日期欄叫 date（load_raw 的格式）。"""
    isins, cat_of = fp.asset_table(ai, tx["ISIN"].unique(), cp["ISIN"].unique())
    sub_of, sec_of = asset_attributes(ai, isins)
    L = int(panel["week"].max()) + 1
    W = L + 1
    ev = build_events(tx, customers, isins, cat_of, cfg, L)
    smp = pos.iloc[:: max(1, len(pos) // 50000)]
    if len(smp) and not np.array_equal(cat_of[smp["isin"].to_numpy().astype(int)], smp["cat"].to_numpy()):
        raise ValueError("持倉表的 ISIN 編號與資產表對不上")
    price = fp.weekly_price_table(cp, isins, W, cfg)
    dh_groups = fh.double_holdout(panel["cluster"].to_numpy())
    is_dh = customers["cluster"].isin(dh_groups).to_numpy()
    C = len(customers)
    start = np.full(C, -1, np.int64)
    entry = np.full(C, BIG, np.int64)
    first = panel.groupby("cid").agg(s=("week", "size"), w=("week", "min"))
    start[first.index.to_numpy()] = np.cumsum(first["s"].to_numpy()) - first["s"].to_numpy()
    entry[first.index.to_numpy()] = first["w"].to_numpy()
    train_last = int(np.flatnonzero(fp.window_split(np.arange(W), np.arange(W), cfg, L) == 0).max())
    return Ctx(cfg, panel, customers, ev, isins, cat_of, sub_of, sec_of, price, pos, L, W, is_dh, entry, start, train_last, len(isins))


def load_ctx(pdir: Path, raw_dir: Path = fp.RAW_DIR) -> Ctx:
    cfg = fp.Config()
    panel = fh.load_panel(pdir)
    customers = pd.read_parquet(pdir / "customers.parquet")
    tx, _ci, ai, cp = fp.load_raw(raw_dir)
    return make_ctx(panel, customers, pd.read_parquet(pdir / "positions.parquet"), tx, ai, cp, cfg)


# ---------------------------------------------------------------------------------------------
# 資產層級的彙總（只用非 DH 客戶、截至第 t 週）
# ---------------------------------------------------------------------------------------------


class AssetTables:
    """資產 × 週的行為彙總（不含期初載入）：買進客戶數、賣出客戶數、全部交易筆數，各自的前綴和。所有視窗只含第 t 週以前。"""

    def __init__(self, ev: pd.DataFrame, n_assets: int, n_weeks: int):
        b = ev[~ev["is_open"].to_numpy()]
        buys = b[b["side"] == 1].drop_duplicates(["cid", "isin", "week"])
        sells = b[b["side"] == 0].drop_duplicates(["cid", "isin", "week"])
        self.cs_buy = prefix(dense2(buys["isin"], buys["week"], n_assets, n_weeks))
        self.cs_sell = prefix(dense2(sells["isin"], sells["week"], n_assets, n_weeks))
        self.cs_any = prefix(dense2(b["isin"], b["week"], n_assets, n_weeks))
        self.n_assets, self.n_weeks = n_assets, n_weeks
        self.first_trade = np.full(n_assets, BIG, np.int64)
        if len(b):
            np.minimum.at(self.first_trade, b["isin"].to_numpy().astype(np.int64), b["week"].to_numpy().astype(np.int64))

    def candidate_matrix(self, n_back: int, price: np.ndarray) -> np.ndarray:
        """(資產, 週)：截至第 t 週，近 n_back 週內有人交易過，且第 t 週有價格（不過時）。"""
        return (window_all(self.cs_any, n_back) > 0) & np.isfinite(price)


def asset_feature_mats(tabs: AssetTables, price: np.ndarray, train_last_week: int) -> dict[str, np.ndarray]:
    """(資產, 週) 的特徵矩陣，全部只用到第 t 週為止。"""
    W = price.shape[1]
    m: dict[str, np.ndarray] = {}
    for k in (1, 4, 13, 52):
        m[f"w{k}"] = window_all(tabs.cs_buy, k)
    m["cum"] = tabs.cs_buy[:, 1:]
    m["sell4"] = window_all(tabs.cs_sell, 4)
    out = {
        "a_lp1": np.log1p(m["w1"]), "a_lp4": np.log1p(m["w4"]), "a_lp13": np.log1p(m["w13"]), "a_lp52": np.log1p(m["w52"]), "a_lpcum": np.log1p(m["cum"]),
        "a_sh13": m["w13"] / np.maximum(m["w13"].sum(0, keepdims=True), 1.0), "a_lsell4": np.log1p(m["sell4"]),
        "raw_pop4": m["w4"], "raw_pop13": m["w13"], "raw_pop52": m["w52"], "raw_popcum": m["cum"],
    }
    p = price.astype(np.float64)
    for k in (1, 4, 13, 26):
        r = np.full_like(p, np.nan)
        if W > k:
            r[:, k:] = p[:, k:] / p[:, :-k] - 1.0
        out[f"a_ret{k}"] = r
    dfp = pd.DataFrame(p.T)
    out["a_dd52"] = (p / dfp.rolling(52, min_periods=4).max().to_numpy().T - 1.0)
    out["a_vol13"] = dfp.pct_change(fill_method=None).rolling(13, min_periods=6).std().to_numpy().T
    age = np.arange(W)[None, :] - tabs.first_trade[:, None].astype(np.float64)
    out["a_age"] = np.where(age >= 0, age, np.nan)
    out["pop_train"] = tabs.cs_buy[:, train_last_week + 1]  # (資產,) 訓練期總熱門度，供「全體熱門度（訓練期）」規則；不當特徵
    return {k: v.astype(np.float32) if v.ndim == 2 else v for k, v in out.items()}


# ---------------------------------------------------------------------------------------------
# 客戶 × 資產 的歷史（因果：只含第 t 週以前）
# ---------------------------------------------------------------------------------------------


class PairIndex:
    """(客戶, 資產, 週) 事件的索引。query 回傳截至第 t 週（含）的事件週數與最後一次的週；沒有 = −1。"""

    def __init__(self, cid, isin, week, n_assets: int, n_weeks: int):
        self.n_assets, self.n_weeks = int(n_assets), int(n_weeks)
        self.key = np.unique((np.asarray(cid, np.int64) * self.n_assets + np.asarray(isin, np.int64)) * self.n_weeks + np.asarray(week, np.int64))

    def query(self, cid, isin, t) -> tuple[np.ndarray, np.ndarray]:
        base = (np.asarray(cid, np.int64) * self.n_assets + np.asarray(isin, np.int64)) * self.n_weeks
        t = np.asarray(t, np.int64)
        hi = np.searchsorted(self.key, base + t, side="right")
        lo = np.searchsorted(self.key, base, side="left")
        n = hi - lo
        last = np.where(n > 0, self.key[np.maximum(hi - 1, 0)] - base, -1)
        return n.astype(np.int64), last.astype(np.int64)


class PosIndex:
    """持倉表索引：(客戶, 資產, 週) → 是否持有、未實現報酬、部位年齡。持倉表每個持有中的週末一列。"""

    def __init__(self, pos: pd.DataFrame, n_assets: int, n_weeks: int):
        self.n_assets, self.n_weeks = int(n_assets), int(n_weeks)
        key = (pos["cid"].to_numpy(np.int64) * self.n_assets + pos["isin"].to_numpy(np.int64)) * self.n_weeks + pos["week"].to_numpy(np.int64)
        o = np.argsort(key, kind="stable")
        self.key = key[o]
        self.ret = pos["ret"].to_numpy(np.float32)[o]
        self.age = pos["age_wk"].to_numpy(np.float32)[o]

    def query(self, cid, isin, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = (np.asarray(cid, np.int64) * self.n_assets + np.asarray(isin, np.int64)) * self.n_weeks + np.asarray(t, np.int64)
        i = np.searchsorted(self.key, q)
        j = np.minimum(i, len(self.key) - 1)
        held = (i < len(self.key)) & (self.key[j] == q) if len(self.key) else np.zeros(len(q), bool)
        ret = np.where(held, self.ret[j], np.nan) if len(self.key) else np.full(len(q), np.nan, np.float32)
        age = np.where(held, self.age[j], np.nan) if len(self.key) else np.full(len(q), np.nan, np.float32)
        return held, ret, age


def distinct_bought_matrix(buys: pd.DataFrame, n_cust: int, n_weeks: int) -> np.ndarray:
    """(客戶, 週)：截至第 t 週，行為買進過幾種不同的資產。"""
    first = buys.groupby(["cid", "isin"], sort=False)["week"].min().reset_index()
    return prefix(dense2(first["cid"], first["week"], n_cust, n_weeks))[:, 1:].astype(np.float32)


# ---------------------------------------------------------------------------------------------
# P1：下一次買哪一檔
# ---------------------------------------------------------------------------------------------


class P1:
    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        ev = ctx.ev
        nondh = ~ctx.is_dh[ev["cid"].to_numpy()]
        self.tabs = AssetTables(ev[nondh], ctx.n_assets, ctx.W)
        self.mats = asset_feature_mats(self.tabs, ctx.price, ctx.train_last_week)
        beh = ev[~ev["is_open"].to_numpy()]
        buys = beh[beh["side"] == 1]
        self.pi_buy = PairIndex(buys["cid"], buys["isin"], buys["week"], ctx.n_assets, ctx.W)
        sells = beh[beh["side"] == 0]
        self.pi_sell = PairIndex(sells["cid"], sells["isin"], sells["week"], ctx.n_assets, ctx.W)
        self.pi_touch = PairIndex(ev["cid"], ev["isin"], ev["week"], ctx.n_assets, ctx.W)  # 含期初載入與賣出：「碰過」
        self.posi = PosIndex(ctx.pos, ctx.n_assets, ctx.W)
        self.nd = distinct_bought_matrix(buys, len(ctx.customers), ctx.W)
        self.panel_beh = ctx.panel[BEH].to_numpy(np.float32)
        self._cand: dict[int, list[np.ndarray]] = {}
        self.build_units(buys)

    # ---- 單位 ----
    def build_units(self, buys: pd.DataFrame) -> None:
        ctx = self.ctx
        b = buys.drop_duplicates(["cid", "isin", "week"])
        uk = np.unique(b["cid"].to_numpy(np.int64) * ctx.W + b["week"].to_numpy(np.int64))
        ucid, uw = uk // ctx.W, uk % ctx.W
        t = uw - 1
        ok = (t >= 0) & (t >= ctx.entry[ucid]) & (t <= ctx.L - 1)  # 面板在原點週 t 有這位客戶的列（進入週當週就買的不算）
        sp = fp.window_split(uw, uw, ctx.cfg, ctx.L)
        ok &= sp >= 0
        self.u_cid, self.u_t, self.u_split = ucid[ok].astype(np.int64), t[ok].astype(np.int64), sp[ok].astype(np.int8)
        self.u_cluster = ctx.customers["cluster"].to_numpy()[self.u_cid]
        self.u_dh = ctx.is_dh[self.u_cid]
        self.u_row = (ctx.start[self.u_cid] + self.u_t - ctx.entry[self.u_cid]).astype(np.int64)
        if not (np.array_equal(ctx.panel["week"].to_numpy()[self.u_row].astype(np.int64), self.u_t) and np.array_equal(ctx.panel["cid"].to_numpy()[self.u_row].astype(np.int64), self.u_cid)):
            raise AssertionError("單位對到的面板列（客戶、週）不一致")
        self.n_units = len(self.u_cid)
        ukey = self.u_cid * ctx.W + (self.u_t + 1)
        bk = b["cid"].to_numpy(np.int64) * ctx.W + b["week"].to_numpy(np.int64)
        pos = np.searchsorted(ukey, bk)  # ukey 已排序（uk 排序後篩選）
        pos = np.minimum(pos, max(len(ukey) - 1, 0))
        hit = (len(ukey) > 0) & (ukey[pos] == bk) if len(ukey) else np.zeros(len(bk), bool)
        self.tr_u = pos[hit].astype(np.int64)
        self.tr_a = b["isin"].to_numpy(np.int64)[hit]
        n_t, _ = self.pi_touch.query(self.u_cid[self.tr_u], self.tr_a, self.u_t[self.tr_u])
        held, _, _ = self.posi.query(self.u_cid[self.tr_u], self.tr_a, self.u_t[self.tr_u])
        self.tr_known = (n_t > 0) | held
        self.n_old = np.bincount(self.tr_u[self.tr_known], minlength=self.n_units)
        self.n_new = np.bincount(self.tr_u[~self.tr_known], minlength=self.n_units)
        o = np.argsort(self.tr_u * ctx.n_assets + self.tr_a)
        self.tr_key = (self.tr_u * ctx.n_assets + self.tr_a)[o]

    def cand_lists(self, n_back: int) -> list[np.ndarray]:
        if n_back not in self._cand:
            cm = self.tabs.candidate_matrix(n_back, self.ctx.price)
            self._cand[n_back] = [np.flatnonzero(cm[:, t]) for t in range(self.ctx.W)]
        return self._cand[n_back]

    # ---- 候選列 ----
    def gen_pairs(self, uidx: np.ndarray, n_back: int) -> tuple[np.ndarray, np.ndarray]:
        cl = self.cand_lists(n_back)
        t = self.u_t[uidx]
        n = np.array([len(cl[x]) for x in t], np.int64)
        if len(uidx) == 0 or n.sum() == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.repeat(np.arange(len(uidx)), n), np.concatenate([cl[x] for x in t]).astype(np.int64)

    def truth_flag(self, uidx: np.ndarray, u: np.ndarray, a: np.ndarray) -> np.ndarray:
        q = uidx[u] * self.ctx.n_assets + a
        i = np.minimum(np.searchsorted(self.tr_key, q), max(len(self.tr_key) - 1, 0))
        return (self.tr_key[i] == q) if len(self.tr_key) else np.zeros(len(q), bool)

    def known_flag(self, uidx: np.ndarray, u: np.ndarray, a: np.ndarray) -> np.ndarray:
        cid, t = self.u_cid[uidx][u], self.u_t[uidx][u]
        n_t, _ = self.pi_touch.query(cid, a, t)
        held, _, _ = self.posi.query(cid, a, t)
        return (n_t > 0) | held

    def features(self, uidx: np.ndarray, u: np.ndarray, a: np.ndarray, light: bool = False) -> dict[str, np.ndarray]:
        """候選列的特徵。light = 只算規則需要的欄位（選 N 時用）。全部截至第 t 週。"""
        ctx = self.ctx
        cid, t = self.u_cid[uidx][u], self.u_t[uidx][u]
        f: dict[str, np.ndarray] = {}
        n_b, last_b = self.pi_buy.query(cid, a, t)
        n_t, _ = self.pi_touch.query(cid, a, t)
        held, pret, page = self.posi.query(cid, a, t)
        f["p_known"] = ((n_t > 0) | held).astype(np.float32)
        f["p_held"] = held.astype(np.float32)
        f["p_lnbuy"] = np.log1p(n_b).astype(np.float32)
        f["p_wsl_buy"] = np.where(n_b > 0, t - last_b, np.nan).astype(np.float32)
        for k in ("pop4", "pop13", "pop52", "popcum"):
            f[f"raw_{k}"] = self.mats[f"raw_{k}"][a, t]
        f["raw_pop_train"] = self.mats["pop_train"][a]
        if light:
            return f
        n_s, last_s = self.pi_sell.query(cid, a, t)
        f["p_lnsell"] = np.log1p(n_s).astype(np.float32)
        f["p_wsl_sell"] = np.where(n_s > 0, t - last_s, np.nan).astype(np.float32)
        f["p_pos_ret"], f["p_pos_age"] = pret.astype(np.float32), page.astype(np.float32)
        f["a_cat"] = ctx.cat_of[a].astype(np.float32)
        f["a_sub"] = ctx.sub_of[a].astype(np.float32)
        f["a_sector"] = ctx.sector_of[a].astype(np.float32)
        for name in P1_ASSET:
            if name in self.mats:
                f[name] = self.mats[name][a, t]
        rows = self.u_row[uidx][u]
        cust = self.panel_beh[rows]
        for j, name in enumerate(BEH):
            f[name] = cust[:, j]
        shares = np.stack([cust[:, BEH.index("cat_stock")], cust[:, BEH.index("cat_fund")], cust[:, BEH.index("cat_bond")]], axis=1)
        f["p_cat_match"] = shares[np.arange(len(a)), np.clip(ctx.cat_of[a], 0, 2)]
        f["c_ndistinct"] = self.nd[cid, t]
        return f

    def matrix(self, f: dict[str, np.ndarray]) -> np.ndarray:
        return np.stack([f[c].astype(np.float32) for c in P1_FEATURES], axis=1)

    # ---- 規則的排序鍵（由大到小，字典序）----
    @staticmethod
    def rule_keys(rule: str, f: dict[str, np.ndarray]) -> list[np.ndarray]:
        def rec(x):
            return np.where(np.isnan(x), -1e9, -x)  # 距上次買進越近越前面；持有但沒買進過的最後

        if rule == "pop_train":
            return [f["raw_pop_train"]]
        if rule == "pop_cum":
            return [f["raw_popcum"]]
        if rule in ("pop4", "pop13", "pop52"):
            return [f[f"raw_{rule}"]]
        if not rule.startswith(("rebuy_rec_", "rebuy_cnt_")):
            raise ValueError(rule)
        kind, pop = rule.rsplit("_", 1)
        pk = f[f"raw_{pop}"]
        if kind == "rebuy_rec":
            return [f["p_known"], rec(f["p_wsl_buy"]), f["p_lnbuy"], pk]
        if kind == "rebuy_cnt":
            return [f["p_known"], f["p_lnbuy"], rec(f["p_wsl_buy"]), pk]
        raise ValueError(rule)

    # ---- 評估 ----
    def evaluate(self, uidx: np.ndarray, n_back: int, rules: list[str], models: dict[str, Any], chunk: int = 1500, light: bool = False) -> dict[str, dict[str, dict[str, np.ndarray]]]:
        """回傳 {模型名: {群: {指標: (len(uidx),) 陣列}}}。群：all（任一正解，全部候選）、old（正解限舊的，全部候選）、new（正解限新的，候選排除已知）。
        models: {名稱: (類型, 物件, 組別)}，類型 'lr'/'gbm'，組別 'A'（全部候選訓練）或 'N'（只排新的）。"""
        out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        nu = len(uidx)

        def slot(name: str, g: str) -> dict[str, np.ndarray]:
            d = out.setdefault(name, {}).setdefault(g, {})
            if not d:
                d.update({k: np.zeros(nu) for k in [f"hit{k}" for k in HIT_KS] + ["mrr", "cov"]})
            return d

        for c0 in range(0, nu, chunk):
            ci = np.arange(c0, min(c0 + chunk, nu))
            sub = uidx[ci]
            u, a = self.gen_pairs(sub, n_back)
            if len(u) == 0:
                continue
            f = self.features(sub, u, a, light=light)
            truth = self.truth_flag(sub, u, a)
            known = f["p_known"] > 0
            t_all, t_old, t_new = truth, truth & known, truth & ~known
            scorers: dict[str, tuple[list[np.ndarray], str]] = {"random": ([np.zeros(len(u))], "AN")}
            for r in rules:
                scorers[r] = (self.rule_keys(r, f), "AN")
            if models:
                X = self.matrix(f)
                for name, (kind, obj, grp) in models.items():
                    scorers[name] = ([model_score(kind, obj, X)], grp)
            nsub = len(ci)
            sel = ~known
            for name, (keys, grp) in scorers.items():
                if grp != "N":  # N 類模型只排新的，對「全部候選」沒有意義
                    prep = RankPrep(u, keys, nsub)
                    for g, tt in (("all", t_all), ("old", t_old)):
                        for k, v in prep.metrics(tt).items():
                            slot(name, g)[k][ci] = v
                prepn = RankPrep(u[sel], [k[sel] for k in keys], nsub)
                for k, v in prepn.metrics(t_new[sel]).items():
                    slot(name, "new")[k][ci] = v
        return out


def model_score(kind: str, obj: Any, X: np.ndarray) -> np.ndarray:
    if kind == "lr":
        return lr_decision(obj, X)
    return obj.predict(X)


def group_members(p1: P1, uidx: np.ndarray) -> dict[str, np.ndarray]:
    return {"all": np.ones(len(uidx), bool), "old": p1.n_old[uidx] > 0, "new": p1.n_new[uidx] > 0}


def summarize_p1(res: dict, members: dict[str, np.ndarray], metric: str = "hit10") -> dict[str, dict[str, float]]:
    """每個模型、每群的平均（點估計）。"""
    out: dict[str, dict[str, float]] = {}
    for name, groups in res.items():
        for g, d in groups.items():
            mem = members[g]
            if mem.sum() == 0:
                continue
            out.setdefault(name, {})[g] = float(d[metric][mem].mean())
    return out


# ---- P1 的訓練集 ----


def p1_train_set(p1: P1, uidx: np.ndarray, n_back: int, mode: str, seed: int, neg: int = NEG_PER_UNIT, chunk: int = 3000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mode 'A'：全部候選（正解 = 買進的任何一檔）；mode 'N'：只留客戶沒碰過的候選（正解 = 新的）。每個單位保留全部正例 + 最多 neg 個隨機負例。
    只含至少有一個正例在候選裡的單位。回傳 X、y、各單位的列數（供 lambdarank 的 group）。"""
    rng = np.random.default_rng(seed)
    Xs, ys, gs = [], [], []
    for c0 in range(0, len(uidx), chunk):
        sub = uidx[c0:c0 + chunk]
        u, a = p1.gen_pairs(sub, n_back)
        if len(u) == 0:
            continue
        truth = p1.truth_flag(sub, u, a)
        known = p1.known_flag(sub, u, a)
        if mode == "N":
            keep0 = ~known
            truth = truth & keep0
            u, a, truth = u[keep0], a[keep0], truth[keep0]
        npos = np.bincount(u, weights=truth, minlength=len(sub))
        r = rng.random(len(u))
        r[truth] = -1.0
        o = np.lexsort((r, u))
        ustart = np.r_[0, np.flatnonzero(np.diff(u[o])) + 1]
        cnt = np.diff(np.r_[ustart, len(u)])
        pos_in = np.arange(len(u)) - np.repeat(ustart, cnt)
        take = np.zeros(len(u), bool)
        take[o] = pos_in < (neg + np.repeat(npos[u[o][ustart]], cnt)).astype(np.int64)
        take &= (npos[u] > 0)
        if not take.any():
            continue
        u, a, truth = u[take], a[take], truth[take]
        f = p1.features(sub, u, a)
        Xs.append(p1.matrix(f))
        ys.append(truth.astype(np.int8))
        gs.append(np.bincount(u)[np.bincount(u) > 0])
    if not Xs:
        return np.zeros((0, len(P1_FEATURES)), np.float32), np.zeros(0, np.int8), np.zeros(0, np.int64)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)


# ---------------------------------------------------------------------------------------------
# 模型零件（執行緒上限 5）
# ---------------------------------------------------------------------------------------------


def gbm_params(objective: str, **extra) -> dict[str, Any]:
    p = {**fm.GBM_PARAMS, "num_threads": THREADS, "objective": objective}
    if objective == "binary":
        p["metric"] = "binary_logloss"
    return {**p, **extra}


def fit_binary_gbm(X_tr, y_tr, X_va, y_va, names):
    import lightgbm as lgb

    dtr = lgb.Dataset(X_tr, y_tr, feature_name=list(names), free_raw_data=True)
    dva = lgb.Dataset(X_va, y_va, reference=dtr)
    b = lgb.train(gbm_params("binary"), dtr, fm.GBM_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(fm.GBM_PATIENCE, verbose=False)])
    return b, b.best_iteration


RANK_PARAMS = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0)
RANK_ROUNDS, RANK_PATIENCE = 500, 30


def fit_ranker(Xtr, ytr, gtr, Xva, yva, gva, names):
    import lightgbm as lgb

    params = {**RANK_PARAMS, "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10], "verbose": -1, "num_threads": THREADS, "seed": SEED}
    dtr = lgb.Dataset(Xtr, ytr, group=gtr, feature_name=list(names), free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, group=gva, reference=dtr)
    b = lgb.train(params, dtr, RANK_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(RANK_PATIENCE, verbose=False)])
    return b, b.best_iteration


class _Booster:
    """predict 時固定最佳棵數。"""

    def __init__(self, b, it: int):
        self.b, self.it = b, it

    def predict(self, X):
        return self.b.predict(X, num_iteration=self.it)


def lr_fit(X, y, names, tag):
    """邏輯迴歸。訓練列全是缺值的欄位（例如「只排新的」時的持倉報酬）先丟掉。回傳 (prep, clf, 保留的欄位位置)。"""
    keep = np.flatnonzero(~np.isnan(X).all(axis=0))
    prep, clf = fm.fit_logistic(X[:, keep], y, [names[j] for j in keep], tag)
    return prep, clf, keep


def lr_decision(bundle, X: np.ndarray) -> np.ndarray:
    prep, clf, keep = bundle
    return clf.decision_function(prep.transform(X[:, keep]))


# ---------------------------------------------------------------------------------------------
# P1 流程
# ---------------------------------------------------------------------------------------------


def pick_rule(res: dict, members: dict[str, np.ndarray], g: str, rules: list[str]) -> tuple[str, dict[str, float]]:
    sc = {r: float(res[r][g]["hit10"][members[g]].mean()) for r in rules}
    return max(sc, key=lambda k: (sc[k], -rules.index(k))), sc


N_TOL = 0.002  # 最佳規則的 hit@10 與最高者相差不到 0.002 的 N 視為持平，取最小的（候選集小、算得快）


def choose_n(score_by_n: dict[int, float]) -> int:
    best = max(score_by_n.values())
    return min(n for n, v in score_by_n.items() if v >= best - N_TOL)


def run_p1(ctx: Ctx, stage: str, reps: int, quick: bool) -> dict[str, Any]:
    t0 = time.time()
    p1 = P1(ctx)
    log(f"P1 單位 {p1.n_units:,}（訓練 {(p1.u_split == 0).sum():,}、驗證 {(p1.u_split == 1).sum():,}、測試 {(p1.u_split == 2).sum():,}）；建表 {time.time() - t0:.0f} 秒")
    va = np.flatnonzero((p1.u_split == 1) & ~p1.u_dh)
    tr = np.flatnonzero((p1.u_split == 0) & ~p1.u_dh)
    assert (p1.u_split[va] == 1).all() and (p1.u_split[tr] == 0).all() and not p1.u_dh[va].any()
    out: dict[str, Any] = {"units": {"train": int(len(tr)), "val": int(len(va))}}
    mem_va = group_members(p1, va)
    out["units"]["val_groups"] = {g: int(m.sum()) for g, m in mem_va.items()}

    # ---- 1. 選 N（驗證期；只用規則；指標 = 最佳規則的全部候選 hit@10）----
    nsel: dict[int, Any] = {}
    for n_back in CAND_GRID:
        res = p1.evaluate(va, n_back, P1_RULES, {}, light=True)
        best, sc = pick_rule(res, mem_va, "all", P1_RULES)
        cl_ = p1.cand_lists(n_back)
        ncand = float(np.mean([len(cl_[x]) for x in p1.u_t[va]]))
        nsel[n_back] = {"best_rule": best, "hit10_by_rule": sc, "coverage_all": float(res["random"]["all"]["cov"][mem_va["all"]].mean()),
                        "coverage_old": float(res["random"]["old"]["cov"][mem_va["old"]].mean()), "coverage_new": float(res["random"]["new"]["cov"][mem_va["new"]].mean()),
                        "mean_candidates_val_units": ncand, "random_hit10_all": float(res["random"]["all"]["hit10"][mem_va["all"]].mean())}
        log(f"  N={n_back}：最佳規則 {best}、hit@10 {sc[best]:.4f}；涵蓋率（任一正解）{nsel[n_back]['coverage_all']:.3f}")
    n_chosen = LOCKED.get("p1", {}).get("N") if stage == "test" else None
    if n_chosen is None:
        n_chosen = choose_n({n: nsel[n]["hit10_by_rule"][nsel[n]["best_rule"]] for n in CAND_GRID})
    out["n_selection"] = {str(k): v for k, v in nsel.items()}
    out["N_chosen"] = int(n_chosen)

    # ---- 2. 訓練 L2、L3（A：全部候選；N：只排新的）----
    models: dict[str, Any] = {}
    info: dict[str, Any] = {}
    for mode in ("A", "N"):
        t1 = time.time()
        Xtr, ytr, gtr = p1_train_set(p1, tr, n_chosen, mode, SEED)
        Xva, yva, gva = p1_train_set(p1, va, n_chosen, mode, SEED + 1)
        info[f"train_{mode}"] = {"rows": int(len(ytr)), "groups": int(len(gtr)), "val_rows": int(len(yva)), "val_groups": int(len(gva))}
        log(f"  訓練集 {mode}：{len(ytr):,} 列、{len(gtr):,} 組；驗證（早停）{len(yva):,} 列、{len(gva):,} 組；{time.time() - t1:.0f} 秒")
        prep_clf = lr_fit(Xtr, ytr, P1_FEATURES, f"P1_L2{mode}")
        models[f"L2{mode}"] = ("lr", prep_clf, mode)
        t2 = time.time()
        bst, it = fit_ranker(Xtr, ytr, gtr, Xva, yva, gva, P1_FEATURES)
        models[f"L3{mode}"] = ("gbm", _Booster(bst, it), mode)
        imp = dict(zip(P1_FEATURES, bst.feature_importance("gain").tolist()))
        tot = sum(imp.values()) or 1.0
        info[f"gbm_{mode}"] = {"rounds": int(it), "seconds": round(time.time() - t2), "gain_top": {k: round(v / tot, 4) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:8]}}
        info[f"lr_iter_{mode}"] = fm.LOGISTIC_ITERS.get(f"P1_L2{mode}")
        log(f"  L3{mode}：{it} 棵、{time.time() - t2:.0f} 秒；前三重要 {list(info[f'gbm_{mode}']['gain_top'])[:3]}")
        del Xtr, ytr, gtr, Xva, yva, gva
    out["training"] = info

    # ---- 3. 驗證期評估（點估計）----
    res_va = p1.evaluate(va, n_chosen, P1_RULES, models)
    sel: dict[str, Any] = {"N": int(n_chosen)}
    for g, rules in (("all", P1_RULES), ("old", P1_RULES), ("new", P1_NEW_RULES)):
        best, sc = pick_rule(res_va, mem_va, g, rules)
        mods = ["L3A", "L2A"] if g != "new" else ["L3N", "L2N", "L3A", "L2A"]  # 平手取清單先出現的；new 的模型池是 N、A 四個
        msc = {m: float(res_va[m][g]["hit10"][mem_va[g]].mean()) for m in mods}
        bm = max(msc, key=lambda k: (msc[k], -mods.index(k)))
        sel[g] = {"rule": best, "model": bm, "rule_hit10": sc, "model_hit10": msc}
        log(f"  驗證 {g}（{int(mem_va[g].sum()):,} 單位）：最佳規則 {best} {sc[best]:.4f}；最佳模型 {bm} {msc[bm]:.4f}；亂猜 {float(res_va['random'][g]['hit10'][mem_va[g]].mean()):.4f}")
    out["selection"] = sel
    out["val_point"] = {m: {g: {k: float(d[k][mem_va[g]].mean()) for k in d} for g, d in groups.items() if mem_va[g].sum()} for m, groups in res_va.items()}
    if stage == "val":
        return out

    # ---- 4. 測試期（一次）；smoke = 冒煙，用驗證期的列走一遍報告程式（--quick 專用，不碰測試期）----
    te_split = 2 if stage == "test" else 1
    lk = LOCKED["p1"] if stage == "test" else {g: {"rule": sel[g]["rule"], "model": sel[g]["model"]} for g in ("all", "old", "new")}
    for g in ("all", "old", "new"):
        if sel[g]["rule"] != lk[g]["rule"] or sel[g]["model"] != lk[g]["model"]:
            out.setdefault("deviation_from_locked", []).append({g: {"rerun": [sel[g]["rule"], sel[g]["model"]], "locked": [lk[g]["rule"], lk[g]["model"]]}})
    out["test"] = {}
    for label, mask in (("main", ~p1.u_dh), ("dh", p1.u_dh)):
        te = np.flatnonzero((p1.u_split == te_split) & mask)
        res = p1.evaluate(te, n_chosen, P1_RULES, models)
        out["test"][label] = p1_test_report(p1, te, res, lk, reps)
        log(f"  P1 測試 {label}：{len(te):,} 單位")
    return out


def p1_test_report(p1: P1, te: np.ndarray, res: dict, lk: dict, reps: int) -> dict[str, Any]:
    members = group_members(p1, te)
    cl = p1.u_cluster[te]
    wk = p1.u_t[te]
    rep: dict[str, Any] = {"units": {g: int(m.sum()) for g, m in members.items()}}
    for g in ("all", "old", "new"):
        mem = members[g]
        if mem.sum() == 0:
            continue
        boot = fm.Boot(cl[mem], reps)
        wboot = fm.Boot(wk[mem], reps, seed=SEED + 1)
        rules = P1_RULES if g != "new" else P1_NEW_RULES
        rule, model = lk[g]["rule"], lk[g]["model"]
        oracle = max(rules, key=lambda r: float(res[r][g]["hit10"][mem].mean()))
        show = ["random", rule, oracle, model] + [m for m in (["L2A", "L3A"] if g != "new" else ["L2N", "L3N", "L2A", "L3A"]) if m != model]
        table: dict[str, Any] = {}
        for name in dict.fromkeys(show):
            d = res[name][g]
            table[name] = {k: boot.mean(d[k][mem]).to_dict() for k in [f"hit{k}" for k in HIT_KS] + ["mrr", "cov"]}
        rules_point = {r: {k: float(res[r][g][k][mem].mean()) for k in ("hit1", "hit5", "hit10", "mrr", "cov")} for r in rules}
        diffs: dict[str, Any] = {}
        pairs = {"model_minus_rule": (model, rule), "rule_minus_random": (rule, "random"), "model_minus_random": (model, "random"), "model_minus_oracle_rule": (model, oracle)}
        for pn, (a_, b_) in pairs.items():
            diffs[pn] = {}
            for k in [f"hit{k}" for k in HIT_KS] + ["mrr"]:
                e = boot.mean(res[a_][g][k][mem]) - boot.mean(res[b_][g][k][mem])
                diffs[pn][k] = e.to_dict()
            ew = wboot.mean(res[a_][g]["hit10"][mem]) - wboot.mean(res[b_][g]["hit10"][mem])
            diffs[pn]["hit10_week_block"] = ew.to_dict()
        rep[g] = {"rule": rule, "model": model, "oracle_rule_on_test": oracle, "table": table, "rules_point": rules_point, "diffs": diffs,
                  "verdict": verdict_p1(g, diffs["model_minus_rule"], diffs["rule_minus_random"])}
    return rep


def verdict_p1(group: str, model_minus_rule: dict, rule_minus_random: dict) -> dict[str, Any]:
    """成功 = 模型 − 最佳簡單規則 的群 bootstrap 區間排除 0，且點估計 ≥ 實務門檻。all、new 看 hit@10；old 看 hit@1（hit@10 已飽和）。"""
    metric, thr = ("hit1", THRESH["p1_hit1_old"]) if group == "old" else ("hit10", THRESH["p1_hit10"])
    d = model_minus_rule[metric]
    ok = (d["lo"] > 0) and (d["value"] >= thr)
    r = rule_minus_random[metric]
    return {"success": bool(ok), "metric": metric, "model_minus_rule": d, "threshold": thr, "rule_beats_random": bool(r["lo"] > 0)}


# ---------------------------------------------------------------------------------------------
# P2 / P5：二元目標
# ---------------------------------------------------------------------------------------------


def market_series(ev: pd.DataFrame, customers: pd.DataFrame, is_dh: np.ndarray, W: int, c: int | None, channel: bool) -> dict[str, np.ndarray]:
    """週層級的市場特徵（只用非 DH 客戶、截至第 t 週）。c：類別（P2）；channel=True：網路銀行（P5）。"""
    C = len(customers)
    nd = ~is_dh
    evn = ev[nd[ev["cid"].to_numpy()] & ~ev["is_open"].to_numpy()]
    entered = np.bincount(customers["entry_week"].to_numpy()[nd].clip(0, W - 1), minlength=W).cumsum().astype(np.float64)
    entered = np.maximum(entered, 1.0)
    out: dict[str, np.ndarray] = {}
    if channel:
        sel = evn["ch"] == 0
        n_sel = prefix(np.bincount(evn.loc[sel, "week"], minlength=W)[None, :].astype(np.float64))
        n_all = prefix(np.bincount(evn["week"], minlength=W)[None, :].astype(np.float64))
        for k in (4, 13):
            out[f"mk_share{k}"] = (window_all(n_sel, k) / np.maximum(window_all(n_all, k), 1.0))[0]
        first = first_week_by(evn.loc[sel, "cid"], evn.loc[sel, "week"], C)
    else:
        buys = evn[(evn["side"] == 1)].drop_duplicates(["cid", "isin", "week"])
        bw = buys.drop_duplicates(["cid", "week"])
        n_c = prefix(np.bincount(buys.loc[buys["cat"] == c, "week"], minlength=W)[None, :].astype(np.float64))
        n_all = prefix(np.bincount(bw["week"], minlength=W)[None, :].astype(np.float64))
        for k in (4, 13):
            out[f"mk_share{k}"] = (window_all(n_c, k) / np.maximum(window_all(n_all, k), 1.0))[0]
        first = first_week_by(buys.loc[buys["cat"] == c, "cid"], buys.loc[buys["cat"] == c, "week"], C)
        ft_all = first_week_by(ev.loc[(ev["cat"] == c).to_numpy() & nd[ev["cid"].to_numpy()], "cid"], ev.loc[(ev["cat"] == c).to_numpy() & nd[ev["cid"].to_numpy()], "week"], C)
        touched = np.bincount(ft_all[nd & (ft_all < BIG)].clip(0, W - 1), minlength=W).cumsum()
        out["mk_pen"] = touched / entered
    fnd = first[nd & (first < BIG)]
    cnt = np.bincount(fnd.clip(0, W - 1), minlength=W).astype(np.float64)
    out["mk_adopt13"] = window_all(prefix(cnt[None, :]), 13)[0] / entered
    return out


def cross_sell_dataset(ctx: Ctx, kind: str, stage: str) -> dict[str, Any]:
    """kind：'mtf'、'bond'、'stock'（P2，category 1/2/0）；'inet'（P5 主要：排除期初載入用過網銀的客戶）；'inet_b'（P5 敏感度：含這些客戶，加旗標）。
    回傳 X（float32）、欄位名、y、split、DH、週、群、規則分數等。測試期的列只在 stage == 'test' 時保留。"""
    panel, ev, cust = ctx.panel, ctx.ev, ctx.customers
    C, W = len(cust), ctx.W
    cid = panel["cid"].to_numpy().astype(np.int64)
    t = panel["week"].to_numpy().astype(np.int64)
    beh = ev[~ev["is_open"].to_numpy()]
    ft_cat = [first_week_by(ev.loc[ev["cat"] == k, "cid"], ev.loc[ev["cat"] == k, "week"], C) for k in (0, 1, 2)]  # 碰過 = 任何交易（含期初載入、賣出）
    if kind in ("mtf", "bond", "stock"):
        c = {"stock": 0, "mtf": 1, "bond": 2}[kind]
        pop = ft_cat[c][cid] > t  # 截至第 t 週（含）還沒碰過 c
        tb = beh[(beh["side"] == 1) & (beh["cat"] == c)]
        ser = market_series(ev, cust, ctx.is_dh, W, c, channel=False)
    else:
        c = None
        ib = beh[beh["ch"] == 0]
        tb = ib
        used = prefix(dense2(ib["cid"], ib["week"], C, W))[:, 1:]  # 第 t 週（含）以前網銀交易筆數
        open_inet = np.zeros(C, bool)
        oi = ev[ev["is_open"].to_numpy() & (ev["ch"] == 0).to_numpy()]
        open_inet[oi["cid"].unique()] = True
        pop = (panel["ever_traded"].to_numpy() == 1) & (used[cid, t] == 0)
        if kind == "inet":
            pop &= ~open_inet[cid]
        ser = market_series(ev, cust, ctx.is_dh, W, None, channel=True)
    cs = prefix(dense2(tb["cid"], tb["week"], C, W))
    y = (cs[cid, np.minimum(t + H + 1, W)] - cs[cid, t + 1]) > 0
    sp = fp.window_split(t + 1, t + H, ctx.cfg, ctx.L)
    keep = pop & (sp >= 0)
    if stage != "test":
        keep &= sp != 2
    rows = np.flatnonzero(keep)
    cid_r, t_r = cid[rows], t[rows]
    cols = [*BEH]
    X = [panel[BEH].to_numpy(np.float32)[rows]]
    names = list(BEH)
    nd = distinct_bought_matrix(beh[beh["side"] == 1], C, W)
    extra: dict[str, np.ndarray] = {"c_ndistinct": nd[cid_r, t_r]}
    n_touched = sum((ft_cat[k][cid_r] <= t_r).astype(np.float32) for k in (0, 1, 2))
    extra["n_touched"] = n_touched
    if c is not None:
        for k, nm in enumerate(("t_stock", "t_fund", "t_bond")):
            extra[nm] = (ft_cat[k][cid_r] <= t_r).astype(np.float32)
    else:
        oi_flag = np.zeros(C, np.float32)
        oi_flag[ev.loc[ev["is_open"].to_numpy() & (ev["ch"] == 0).to_numpy(), "cid"].unique()] = 1.0
        extra["open_inet"] = oi_flag[cid_r]
    for k, v in ser.items():
        extra[k] = v[t_r].astype(np.float32)
    X.append(np.stack(list(extra.values()), axis=1).astype(np.float32))
    names += list(extra)
    X = np.concatenate(X, axis=1)
    kyc = panel[KYC].to_numpy(np.float32)[rows]
    pn = panel.iloc[rows]
    colidx = {n: i for i, n in enumerate(names)}
    rule_scores: dict[str, np.ndarray] = {}
    for r in (P2_RULES if c is not None else P5_RULES):
        rule_scores[r] = X[:, colidx[r]]
        rule_scores[f"neg_{r}"] = -X[:, colidx[r]]
    if kind == "inet_b":
        rule_scores["open_inet"] = X[:, colidx["open_inet"]]
    return {"kind": kind, "X": X, "names": names, "kyc": kyc, "y": y[rows].astype(np.int8), "split": sp[rows].astype(np.int8), "dh": ctx.is_dh[cid_r],
            "week": t_r, "cluster": pn["cluster"].to_numpy(), "cid": cid_r, "rules": rule_scores}


def cap_table(y: np.ndarray, week: np.ndarray, score: np.ndarray) -> dict[str, float]:
    return {f"capture{int(f * 100)}": float((capture_weights(week, score, f) * y).sum() / max(y.sum(), 1)) for f in TOPS}


def run_binary(ds: dict[str, Any], stage: str, reps: int, label: str, lk: dict[str, Any] | None) -> dict[str, Any]:
    X, names, y, sp, dh, wk, cl = ds["X"], ds["names"], ds["y"], ds["split"], ds["dh"], ds["week"], ds["cluster"]
    if stage != "test":
        assert not (sp == 2).any(), "驗證階段、冒煙不得包含測試期的列"
    tr, va = np.flatnonzero((sp == 0) & ~dh), np.flatnonzero((sp == 1) & ~dh)
    out: dict[str, Any] = {"label": label}
    out["counts"] = {s: {"rows": int(m.sum()), "pos": int(y[m].sum()), "rate": float(y[m].mean()) if m.sum() else None, "clusters": int(np.unique(cl[m]).size),
                         "clusters_pos": int(np.unique(cl[m & (y == 1)]).size), "customers_pos": int(np.unique(ds["cid"][m & (y == 1)]).size)}
                     for s, m in (("train", (sp == 0) & ~dh), ("val", (sp == 1) & ~dh))}
    ntr = out["counts"]["train"]
    min_pos, min_cl = (30, 5) if QUICK else (300, 100)  # 文件 §5：訓練期 < 300 個正例列或 < 100 個群就放棄（--quick 的 10% 面板放寬，只為了冒煙）
    out["retained"] = bool(ntr["pos"] >= min_pos and ntr["clusters_pos"] >= min_cl)
    if not out["retained"]:
        log(f"  {label}：訓練期正例 {ntr['pos']}／群 {ntr['clusters_pos']} 不足，放棄")
        return out
    ytr, yva = y[tr], y[va]
    p0, pv = float(ytr.mean()), float(yva.mean())
    # ---- 規則：驗證期原始分數的 AUC 選 ----
    rule_auc = {r: auc_rank(yva, s[va]) for r, s in ds["rules"].items()}
    rule_cap = {r: cap_table(yva, wk[va], s[va])["capture10"] for r, s in ds["rules"].items()}
    best_rule = max(rule_cap, key=lambda r: (rule_cap[r], -list(rule_cap).index(r)))  # 規則、模型都以驗證期原始分數的前 10% 捕捉率選（營運指標；AUC 另報）
    out["val_rules"] = {"auc": rule_auc, "capture10": rule_cap, "chosen": best_rule, "chosen_by_auc": max(rule_auc, key=rule_auc.get)}
    # ---- 模型 ----
    t0 = time.time()
    lrb = lr_fit(X[tr], ytr, names, f"{label}_L2")
    raw = {"L2": (lr_decision(lrb, X[va]), lambda ix: lr_decision(lrb, X[ix]))}
    bst, it = fit_binary_gbm(X[tr], ytr, X[va], yva, names)
    raw["L3"] = (bst.predict(X[va], num_iteration=it), lambda ix: bst.predict(X[ix], num_iteration=it))
    Xk = np.concatenate([X, ds["kyc"]], axis=1)
    bstk, itk = fit_binary_gbm(Xk[tr], ytr, Xk[va], yva, [*names, *KYC])
    raw["L3k"] = (bstk.predict(Xk[va], num_iteration=itk), lambda ix: bstk.predict(Xk[ix], num_iteration=itk))
    tcols = [j for j, n in enumerate(names) if n not in TIME_COLS]
    bstx, itx = fit_binary_gbm(X[tr][:, tcols], ytr, X[va][:, tcols], yva, [names[j] for j in tcols])
    raw["L3x"] = (bstx.predict(X[va][:, tcols], num_iteration=itx), lambda ix: bstx.predict(X[ix][:, tcols], num_iteration=itx))
    out["training"] = {"gbm_x_rounds": int(itx), "lr_iter": fm.LOGISTIC_ITERS.get(f"{label}_L2"), "gbm_rounds": int(it), "gbm_k_rounds": int(itk), "seconds": round(time.time() - t0),
                       "gain_top": {k: round(v, 4) for k, v in sorted(zip(names, (bst.feature_importance("gain") / max(bst.feature_importance("gain").sum(), 1)).tolist()), key=lambda kv: -kv[1])[:8]}}
    model_auc = {m: auc_rank(yva, raw[m][0]) for m in raw}
    model_cap = {m: cap_table(yva, wk[va], raw[m][0])["capture10"] for m in raw}
    best_model = max(("L2", "L3"), key=lambda m: (model_cap[m], m == "L3"))  # L3k、L3x 是探索，不參與選擇
    out["val_models"] = {"auc": model_auc, "capture10": model_cap, "chosen": best_model}
    out["val_point_insample_iso"] = {}
    isos = {m: fm.iso_fit(raw[m][0], yva) for m in raw}
    isos["rule"] = {r: fm.iso_fit(ds["rules"][r][va], yva) for r in ds["rules"]}
    for nm, p in (("L0", np.full(len(yva), p0)), ("L0v", np.full(len(yva), pv)), ("rule", isos["rule"][best_rule].predict(ds["rules"][best_rule][va])), ("L2", isos["L2"].predict(raw["L2"][0])),
                  ("L3", isos["L3"].predict(raw["L3"][0]))):
        out["val_point_insample_iso"][nm] = {"logloss": float(logloss_rows(yva, p).mean())}
    log(f"  {label}：訓練 {ntr['pos']} 正例／{ntr['clusters_pos']} 群；驗證正例率 {pv:.4f}；最佳規則 {best_rule}（捕捉率 {rule_cap[best_rule]:.3f}、AUC {rule_auc[best_rule]:.3f}）；AUC L2 {model_auc['L2']:.3f}、L3 {model_auc['L3']:.3f}、L3k {model_auc['L3k']:.3f}、L3x {model_auc['L3x']:.3f}；捕捉率 L2 {model_cap['L2']:.3f}、L3 {model_cap['L3']:.3f}；{time.time() - t0:.0f} 秒")
    out["selection"] = {"rule": best_rule, "rule_auc": out["val_rules"]["chosen_by_auc"], "model": best_model}
    if stage == "val":
        return out
    te_split = 2 if stage == "test" else 1
    rule_auc_best = out["val_rules"]["chosen_by_auc"]
    lk = lk if stage == "test" else {"rule": best_rule, "rule_auc": rule_auc_best, "model": best_model}
    assert lk is not None
    if (lk["rule"], lk["rule_auc"], lk["model"]) != (best_rule, rule_auc_best, best_model):
        out["deviation_from_locked"] = {"rerun": [best_rule, rule_auc_best, best_model], "locked": [lk["rule"], lk["rule_auc"], lk["model"]]}
    rule, model = lk["rule"], lk["model"]
    out["test"] = {}
    for tag, mask in (("main", ~dh), ("dh", dh)):
        te = np.flatnonzero((sp == te_split) & mask)
        out["test"][tag] = binary_test_report(ds, te, y, wk, cl, rule, model, raw, isos, p0, pv, reps, lk["rule_auc"])
    return out


def binary_test_report(ds, te, y, wk, cl, rule, model, raw, isos, p0, pv, reps, rule_auc) -> dict[str, Any]:
    yt, wt = y[te], wk[te]
    boot = fm.Boot(cl[te], reps)
    wboot = fm.Boot(wt, reps, seed=SEED + 1)
    rules_point = {r: {"auc": auc_rank(yt, s[te]), **cap_table(yt, wt, s[te])} for r, s in ds["rules"].items()}
    oracle = max(rules_point, key=lambda r: (rules_point[r]["capture10"], -list(rules_point).index(r)))  # 事後最佳規則（測試期挑；同樣以前 10% 捕捉率）
    sc: dict[str, tuple[np.ndarray, np.ndarray]] = {  # 名稱 → (原始分數, 機率)
        "L0": (np.zeros(len(te)), np.full(len(te), p0)), "L0v": (np.zeros(len(te)), np.full(len(te), pv)),
        "rule": (ds["rules"][rule][te], isos["rule"][rule].predict(ds["rules"][rule][te])),
        "oracle_rule": (ds["rules"][oracle][te], isos["rule"][oracle].predict(ds["rules"][oracle][te])),
    }
    if rule_auc != rule:  # 驗證期 AUC 選出的規則和捕捉率選出的不同：也當參考規則，模型要兩個都贏
        sc["rule_auc"] = (ds["rules"][rule_auc][te], isos["rule"][rule_auc].predict(ds["rules"][rule_auc][te]))
    for m in ("L2", "L3", "L3k", "L3x"):
        r = raw[m][1](te)
        sc[m] = (r, isos[m].predict(r))
    rep: dict[str, Any] = {"rows": int(len(te)), "pos": int(yt.sum()), "rate": float(yt.mean()), "clusters": boot.K, "weeks": wboot.K, "rule": rule, "model": model, "oracle_rule_on_test": oracle}
    mets: dict[str, Any] = {}
    cap: dict[str, dict[str, fm.Est]] = {}
    for nm, (s, p) in sc.items():
        m = fm.binary_metrics(boot, yt, p, s)
        mets[nm] = fm.summarize(m)
        cap[nm] = {}
        for f in TOPS:
            w = capture_weights(wt, s, f)
            cap[nm][f"capture{int(f * 100)}"] = est_capture(boot, yt, w)
        mets[nm]["capture"] = {k: v.to_dict() for k, v in cap[nm].items()}
        mets[nm]["lift10"] = {"value": cap[nm]["capture10"].point / 0.10}
        mets[nm]["auc_raw"] = auc_rank(yt, s)
    rep["models"] = mets
    rep["rules_point"] = rules_point
    ll = {nm: logloss_rows(yt, p) for nm, (s, p) in sc.items()}
    diffs: dict[str, Any] = {}
    for dn, (b_, s_) in {"model_vs_rule": (model, "rule"), "rule_vs_L0v": ("rule", "L0v"), "model_vs_L0v": (model, "L0v"), "model_vs_oracle_rule": (model, "oracle_rule"), "L3k_vs_L3": ("L3k", "L3"), "L3x_vs_L3": ("L3x", "L3"),
                        **({"model_vs_rule_auc": (model, "rule_auc")} if "rule_auc" in sc else {})}.items():
        wb = {}
        for tag, bt in (("cluster", boot), ("week_block", wboot)):
            e_rel = est_rel(bt, ll[b_], ll[s_])
            e_cap = {k: bt.ratio(bt.sums(capture_weights(wt, sc[b_][0], f) * yt), bt.sums(yt)) - bt.ratio(bt.sums(capture_weights(wt, sc[s_][0], f) * yt), bt.sums(yt))
                     for k, f in (("capture10", 0.10),)}
            wb[tag] = {"ll_rel": e_rel.to_dict(), "capture10": e_cap["capture10"].to_dict()}
        d_cl = {"cluster": wb["cluster"], "week_block": wb["week_block"]}
        d_cl["capture5_20_cluster"] = {k: (cap[b_][k] - cap[s_][k]).to_dict() for k in ("capture5", "capture20")}
        diffs[dn] = d_cl
    rep["diffs"] = diffs
    def legs(v: dict) -> dict[str, bool]:
        return {"ll_rel": bool(v["ll_rel"]["lo"] > 0 and v["ll_rel"]["value"] >= THRESH["ll_rel"]),
                "capture10": bool(v["capture10"]["lo"] > 0 and v["capture10"]["value"] >= THRESH["capture10"])}

    main_legs = legs(diffs["model_vs_rule"]["cluster"])
    auc_legs = legs(diffs["model_vs_rule_auc"]["cluster"]) if "model_vs_rule_auc" in diffs else None
    all_legs = [*main_legs.values(), *(auc_legs.values() if auc_legs else [])]
    v = diffs["model_vs_rule"]["cluster"]
    rep["verdict"] = {
        "success": bool(all(all_legs)), "partial": bool(any(all_legs) and not all(all_legs)),
        "legs_vs_rule": main_legs, "legs_vs_rule_auc": auc_legs, "rule_auc": rule_auc,
        "ll_rel": v["ll_rel"], "capture10": v["capture10"], "thresholds": {"ll_rel": THRESH["ll_rel"], "capture10": THRESH["capture10"]},
        "rule_beats_random": bool(diffs["rule_vs_L0v"]["cluster"]["capture10"]["lo"] > 0 and diffs["rule_vs_L0v"]["cluster"]["ll_rel"]["lo"] > 0),
    }
    return rep


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 5B（文件 docs/far-trans-next.md）")
    ap.add_argument("--quick", action="store_true", help="10%% 面板、只到驗證期、bootstrap 不做；輸出到 quick/")
    ap.add_argument("--stage", choices=("val", "test"), default="val")
    ap.add_argument("--smoke-report", action="store_true", help="用驗證期的列走一遍測試期的報告程式（確認不會當掉、估時間），不碰測試期；結果不是正式結果（預設輸出到 outputs/far_next/smoke.json）")
    ap.add_argument("--parts", default="p1,p2,p5")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--confirm-final", action="store_true", help="確認要評估 2022 測試期（--stage test 需要）")
    args = ap.parse_args()
    global QUICK
    QUICK = bool(args.quick)
    stage = "smoke" if args.smoke_report else ("val" if args.quick else args.stage)
    if args.smoke_report and args.stage == "test":
        raise SystemExit("--smoke-report 不能與 --stage test 並用")
    if stage == "test":
        fm.require_confirm_final(ap, args.confirm_final, "far_next.py --stage test ")
    if stage == "test" and not LOCKED:
        raise SystemExit("LOCKED 是空的：第一步（驗證期）完成並把選擇寫進 LOCKED 之後，才能跑測試期")
    pdir = QUICK_DIR if args.quick else fp.OUT_DIR
    ctx = load_ctx(pdir)
    log(f"載入：面板 {len(ctx.panel):,} 列、客戶 {len(ctx.customers):,}、資產 {ctx.n_assets}、最後完整週 {ctx.L}；DH 客戶 {int(ctx.is_dh.sum()):,}；stage={stage}")
    parts = set(args.parts.split(","))
    result: dict[str, Any] = {"stage": stage, "quick": bool(args.quick), "reps": args.reps, "thresholds": THRESH}
    reps = 200 if args.quick else args.reps
    if "p1" in parts:
        result["p1"] = run_p1(ctx, stage, reps, args.quick)
    for tag, kinds in (("p2", ("mtf", "bond", "stock")), ("p5", ("inet", "inet_b"))):
        if tag not in parts:
            continue
        result[tag] = {}
        for kind in kinds:
            t0 = time.time()
            ds = cross_sell_dataset(ctx, kind, stage)
            log(f"{tag}-{kind}：{len(ds['y']):,} 列、{ds['X'].shape[1]} 欄；{time.time() - t0:.0f} 秒")
            result[tag][kind] = run_binary(ds, stage, reps, f"{tag}-{kind}", LOCKED.get(f"{tag}-{kind}") if stage == "test" else None)
            del ds
    if args.out:
        outp = Path(args.out)
    elif args.quick:
        outp = pdir / "far_next_quick.json"
    elif stage == "smoke":
        outp = ROOT / "outputs" / "far_next" / "smoke.json"
    elif stage == "val":
        outp = VAL_JSON
    else:
        outp = OUT_JSON
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rj(result), ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"已寫入 {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
