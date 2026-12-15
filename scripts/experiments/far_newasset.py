"""FAR-Trans 階段 8：新商品（冷啟動）。AI 代理人只用在「模型沒有資料」的地方——這個分工的建議對不對？
設計與事先登錄的規則：docs/far-trans-newasset.md。既有的 far_*.py 只 import、不修改。

    uv run python scripts/experiments/far_newasset.py --stage plan                         # 資料檢查（只用到驗證期的標籤；不碰 2022 標籤）
    uv run --with lightgbm python scripts/experiments/far_newasset.py --stage free         # 第一步：免費的臂（L0、L1、L2、L3）在訓練期與驗證期
    uv run --with lightgbm python scripts/experiments/far_newasset.py --stage pilot [--mock]       # 第一步：先導（≤ 20 次呼叫）；冷啟動模型是 L3，所以都要 --with lightgbm
    uv run --with lightgbm python scripts/experiments/far_newasset.py --stage cal [--mock]         # 第一步：代理人校準池（2022 之前的上市）
    uv run --with lightgbm python scripts/experiments/far_newasset.py --stage test --confirm-final # 第二步（一次）

單位 = 一次「上市」（launch）× 一位「買進者」。上市 = 一檔 2018-01-03 之後才進資產表、不在期初持倉、第一筆非期初交易（非 DH 客戶）落在資產表時間戳前 7 天到後 28 天的資產；
第一筆交易所在的週 = t0。買進者 = 週 t0 起 4 週內買進、且在第 t0 − 1 週週底已在紀錄裡並且活躍（過去 52 週有非期初訂單，或持有部位）的非 DH 客戶。
計分尺 = 條件的選擇題：一位真實買進者 + 9 位隨機的活躍非買進者（10 選 1），每個臂給 10 個機率，計分 = 對真實買進者的對數機率。亂猜 = ln 10。
所有臂看到的客戶資訊都只到第 t0 − 1 週週底；新商品自己沒有任何歷史。不碰 DH、KYC、`profitability`。
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):  # 必須在 import numpy 之前；另一批工作共用這台機器，一律 1 條執行緒
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_agent as fa  # noqa: E402  （帳本、快取、雜湊、校準格點、判定；只 import）
import far_horizon as fh  # noqa: E402  （雙重保留 DH；只 import）
import far_models as fm  # noqa: E402  （群 bootstrap；只 import）
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
CURATED = fp.OUT_DIR
OUT_DIR = ROOT / "outputs" / "far_newasset"
DEFAULT_OUT_DIR = OUT_DIR
OUT_JSON = ROOT / "docs" / "experiments" / "far_newasset.json"
PROMPT_ID = "far_newasset/choose"
MODEL = fa.MODEL
EFFORT = fa.EFFORT
MAX_TOKENS = 16000

# ---- 登錄的常數 ----
K_WEEKS = 4  # 買進窗口：t0 起 4 週
M_SET = 10  # 選擇題：10 選 1
CAP_PER_LAUNCH = 80  # 每個上市最多取幾位買進者進計分集（避免一檔 1,000 人的債券決定結論）
POOL_PER_LAUNCH = 60  # 開發期補充池：每個 2022 之前（有買進者）的上市最多取幾位買進者；39 個上市共 907 題（同時當代理人的校準池）
BURN_IN_WEEKS = 26  # 2018 年初的前 26 週不算上市（客戶歷史還沒累積）
LAG_DAYS = (-7, 28)  # 第一筆交易日 − 資產表最早時間戳（天）要落在這個範圍
SET_SEED = 20261120
FOLD_SEED = 20261121
POOL_SEED = 20261122
TEST_SEED = 20261123
REPS_FREE = 10  # 免費臂在選擇題上的負例重抽次數（只用來降低免費臂的抽樣雜訊；代理人的集合固定）
N_NEG_TRAIN = 300  # 訓練模型：每個上市抽幾個負例
N_POS_TRAIN = 300  # 訓練模型：每個上市最多幾個正例
BOOT_REPS, BOOT_SEED = 2000, 42
MARGIN = 0.05  # 實務門檻：條件負對數似然相對改善 5%（見文件第 5 節的檢定力）
EPS = 1e-6
CAP = {"step1": 3.4, "step2": 2.6}  # 美元；合計 6.0（協調者核可的本階段總上限，含先導）；步驟 1 = 先導 + 開發期補充池（907 題 × 2 臂）
N_FOLDS = 5
CTX_MAX_ORDERS, CTX_MAX_HOLD = 12, 6  # 代理人看到的每位客戶：最近最多 12 筆訂單（整週整週取）、最多 6 檔持倉
GBM_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=7, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0,
                  verbose=-1, num_threads=1, seed=42, deterministic=True, force_row_wise=True)
ARMS = ("A", "AM")
FREE_ARMS = ("L0", "R", "L2", "L3")

CUST_FEATURES = ["f_ntx52", "f_ntx13", "f_act13", "f_act52", "f_tenure", "f_since_last", "f_npos", "f_holdval", "f_buy_share", "f_share_stock", "f_share_fund", "f_share_bond", "f_inet"]
PAIR_FEATURES = ["m_cat_all", "m_cat_52", "m_cat_13", "m_cat_last", "m_g2_all", "m_g2_52", "m_ctry_all", "m_ctry_52", "m_g2ctry_all", "h_cat_n", "h_cat_share", "h_g2_n", "h_ctry_n", "f_share_cat"]
ASSET_FEATURES = ["a_stock", "a_fund", "a_bond"]
MODEL_FEATURES = CUST_FEATURES + PAIR_FEATURES + ASSET_FEATURES
PANEL_COLS = ["cid", "cluster", "week", "n_tx_13w", "n_tx_52w", "act_wk_13w", "act_wk_52w", "tenure_wk", "weeks_since_last", "ever_traded", "n_pos", "hold_value_log",
              "buy_share_all", "cat_stock", "cat_fund", "cat_bond", "ch_internet"]

# 簡單規則（單一特徵；分數越高越可能買）。名稱 → (特徵名, 轉換)
RULES = {
    "cat52": "m_cat_52", "catall": "m_cat_all", "g2all": "m_g2_all", "ctryall": "m_ctry_all", "g2ctry": "m_g2ctry_all", "act52": "f_ntx52",
    "share_cat": "f_share_cat", "hold_cat": "h_cat_share", "recent_cat": "m_cat_last_rev", "holdval": "f_holdval",
}

# 釘死的常數（第一步結束時填入；--stage test 與現況不符就拒絕）。None = 還沒填
PINNED: dict[str, Any] | None = {
    "template_digest": "27018979ab64b26f616ad733fa318852e6dff10524818c32425f66da9a47efca",
    "model": "claude-haiku-5-5",
    "effort": "high",
    "prompt_id": "far_newasset/choose",
    "k_weeks": 4,
    "m_set": 10,
    "cap_per_launch": 80,
    "pool_per_launch": 60,
    "seeds": [20261120, 20261121, 20261122, 20261123],
    "margin": 0.05,
    # 第一步（驗證期）選出的免費臂設定；第二步照這份執行、不重選（和 load_choice() 讀 free_val.json 的結果必須相同）
    "choice": {"rule": "recent_cat", "beta": 0.9, "model": ["L3", 400], "tau_model": 1.0, "l2_C": 0.01},
    "pool_sha256": "bc490d1c799ea754bc3933126096007bdbbca7c0efc91d4177ba952167162653",  # 補充池 907 題的鍵（2022 之前的上市；抽法由種子決定）
    "pool_prompts_sha256_A": "7442133171b8a70cafae27cfe57681cd4abeeddaf68547b454f29f76b12a2d5c",  # 補充池 907 題 A 臂 prompt（渲染後）的雜湊；pilot、cal、test 付費前都重建並比對
    "design_digest": "0c0ac0161f6c0091bf6050aaf047de29a3a15e644f8cbe7377ee0ad536d3e003",  # 上市規則、特徵、規則清單、訓練列數、GBM 參數、脈絡長度、區塊格式版本的雜湊
    # 代理人校準（τ, λ）：校準池（--stage cal，付費）跑完後由協調者填入；空的時候 --stage test 會拒絕
    "calibration": {"A": (2.0, 0.1), "AM": (1.5, 0.02)},  # 2026-11-20 開發期補充池（outputs/far_newasset/report_cal.json 的 pinned_calibration）
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


rj = fm.rj


# ---------------------------------------------------------------------------------------------
# 世界：資產屬性、客戶、面板、持倉、交易（可由合成資料建構，測試用）
# ---------------------------------------------------------------------------------------------


@dataclass
class World:
    cfg: fp.Config
    isins: list[str]
    meta: pd.DataFrame  # index = 資產編號；欄：cat（0 股 1 基金 2 債券，−1 未知）、sub、sector、industry、country、ts（資產表最早一列的時間戳）
    cust: pd.DataFrame  # cid, cluster, is_dh
    tx: pd.DataFrame  # cid, isin, week, date, side（1 買）, eur, is_open（只含非 DH 客戶；DH 不進來）
    panel: dict[str, np.ndarray]  # 每個欄位一個陣列（只含非 DH 客戶的列），依 (cid, week) 排序
    pos: pd.DataFrame  # cid, isin, week, value, ret, age_wk（只含非 DH 客戶）
    last_full: int
    codes: list[str] | None = None  # 遮蔽的資產代碼（和階段 7 同一套，依 ISIN 的 sha256 排序後編號）
    desc: list[str] | None = None
    start: np.ndarray = field(default=None)  # 每個客戶在面板陣列的起點（−1 = 沒有）
    entry: np.ndarray = field(default=None)  # 每個客戶在面板的第一週
    n_rows: np.ndarray = field(default=None)
    cat_of: np.ndarray = field(default=None)
    g2_key: np.ndarray = field(default=None)
    ctry_key: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        dh = set(self.cust.loc[self.cust["is_dh"], "cid"].tolist())  # DH 客戶（雙重保留）不得出現在任何一張表
        if dh & (set(self.tx["cid"].unique().tolist()) | set(np.unique(self.panel["cid"]).tolist()) | set(self.pos["cid"].unique().tolist())):
            raise ValueError("DH 客戶的資料不得進入 World")
        C = int(self.cust["cid"].max()) + 1
        cid, week = self.panel["cid"], self.panel["week"]
        self.start = np.full(C, -1, np.int64)
        self.entry = np.full(C, 10**6, np.int64)
        self.n_rows = np.zeros(C, np.int64)
        if len(cid):
            first = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
            ids = cid[first]
            self.start[ids] = first
            self.entry[ids] = week[first]
            self.n_rows[ids] = np.diff(np.r_[first, len(cid)])
        self.cat_of = self.meta["cat"].to_numpy(np.int64)
        self.g2_key, self.ctry_key = group_keys(self.meta)
        self.pos = self.pos.sort_values("week", kind="stable").reset_index(drop=True)
        self._pos_weeks = self.pos["week"].to_numpy()
        self.tx = self.tx.sort_values(["cid", "week"], kind="stable").reset_index(drop=True)

    def panel_rows(self, cids: np.ndarray, u: int) -> tuple[np.ndarray, np.ndarray]:
        """第 u 週（含）已在面板的客戶：回傳 (客戶, 面板陣列的位置)。"""
        cids = np.asarray(cids, np.int64)
        ok = (self.start[cids] >= 0) & (self.entry[cids] <= u) & (u - self.entry[cids] < self.n_rows[cids])
        c = cids[ok]
        return c, self.start[c] + (u - self.entry[c])

    def pos_at(self, u: int) -> pd.DataFrame:
        lo, hi = np.searchsorted(self._pos_weeks, u, "left"), np.searchsorted(self._pos_weeks, u, "right")
        return self.pos.iloc[lo:hi]


def group_keys(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """g2 = 同「次類別」：債券、基金用 (類別, 次類別)，股票用 (類別, 產業部門)；ctry = (類別, 上市國家)。"""
    cat = meta["cat"].astype(int).astype(str)
    sub = meta["sub"].fillna("NA").astype(str)
    sec = meta["sector"].fillna("NA").astype(str)
    ctry = meta["country"].fillna("NA").astype(str)
    g2 = np.where(meta["cat"].to_numpy() == 0, cat + "|" + sec, cat + "|" + sub)
    return g2.astype(object), (cat + "|" + ctry).to_numpy().astype(object)


def asset_meta(ai: pd.DataFrame, mk: pd.DataFrame, isins: list[str]) -> pd.DataFrame:
    """資產屬性取資產表「最早的一列」（時間戳與屬性都是上市當時的；後來更新的列不用）。"""
    first = ai.sort_values("timestamp", kind="stable").groupby("ISIN").head(1).set_index("ISIN")
    first = first.merge(mk[["marketID", "country"]].drop_duplicates("marketID"), left_on="marketID", right_on="marketID", how="left").set_index(first.index)
    out = pd.DataFrame(index=pd.RangeIndex(len(isins)))
    f = first.reindex(isins)
    out["cat"] = f["assetCategory"].map(fp.CATEGORY_CODE).fillna(-1).astype(int).to_numpy()
    out["sub"] = f["assetSubCategory"].to_numpy()
    out["sector"] = f["sector"].to_numpy()
    out["industry"] = f["industry"].to_numpy()
    out["country"] = f["country"].to_numpy()
    out["ts"] = pd.to_datetime(f["timestamp"]).to_numpy()
    return out


def load_world() -> World:
    """原始檔 + 階段 1 的面板 → World。只留非 DH 客戶。"""
    cfg = fp.Config()
    tx, _ci, ai, cp = fp.load_raw()
    cp_isin = cp["ISIN"].unique()
    cust = pd.read_parquet(CURATED / "customers.parquet")
    # DH 要用面板的群抽，才和其他所有 FAR 程式是同一批客戶（2026-11-22 修正）。
    # 已發表的結果（docs/experiments/far_newasset*.json、報告 5.26）是用客戶表的群（25,051 個，比面板多 16 個）抽的，
    # 和正式的 DH 只重疊 1,145／5,007 群；那些數字沒有重跑，見 docs/far-trans-newasset.md 第 13 節。
    dh_groups = fh.double_holdout(pd.read_parquet(CURATED / "panel.parquet", columns=["cluster"])["cluster"].to_numpy())
    cust["is_dh"] = cust["cluster"].isin(dh_groups)
    isins, _cat = fp.asset_table(ai, tx["ISIN"].unique(), cp_isin)
    mk = pd.read_csv(fp.RAW_DIR / "markets.csv")
    meta = asset_meta(ai, mk, isins)
    keep = cust[~cust["is_dh"]]
    cmap = pd.Series(keep["cid"].to_numpy(), index=keep["customerID"])
    t = tx[tx["customerID"].isin(cmap.index)].copy()
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    imap = pd.Series(np.arange(len(isins)), index=isins)
    txd = pd.DataFrame({"cid": cmap[t["customerID"]].to_numpy().astype(np.int32), "isin": imap[t["ISIN"]].to_numpy().astype(np.int32),
                        "week": fp.week_of(t["date"], cfg.start).astype(np.int32), "date": t["date"].to_numpy(), "side": (t["transactionType"] == "Buy").to_numpy().astype(np.int8),
                        "eur": t["totalValue"].to_numpy(np.float64), "is_open": (t["date"] == cfg.open_date).to_numpy()})
    last_full = fp.last_full_week(tx["date"].max(), cfg.start)
    panel = pd.read_parquet(CURATED / "panel.parquet", columns=PANEL_COLS)
    panel = panel[~panel["cluster"].isin(dh_groups)]
    if not (panel["cid"].is_monotonic_increasing and (panel.groupby("cid")["week"].diff().dropna() == 1).all()):
        panel = panel.sort_values(["cid", "week"]).reset_index(drop=True)
    pos = pd.read_parquet(CURATED / "positions.parquet", columns=["cid", "isin", "week", "value", "ret", "age_wk"])
    pos = pos[pos["cid"].isin(keep["cid"])]
    import behavior_profile_far as bpf

    a = bpf.build_assets(ai)
    codes, desc, extra = [], [], 0
    for isin in isins:
        if isin in a.code:
            codes.append(a.code[isin])
            desc.append(a.desc[isin])
        else:
            extra += 1
            codes.append(f"U{extra:03d}")
            desc.append("other")
    return World(cfg, isins, meta, cust[["cid", "cluster", "is_dh"]].copy(), txd, {c: panel[c].to_numpy() for c in panel.columns}, pos, last_full, codes, desc)


# ---------------------------------------------------------------------------------------------
# 上市的辨認
# ---------------------------------------------------------------------------------------------


def identify_launches(w: World) -> pd.DataFrame:
    """上市 = 不在期初持倉、資產表最早時間戳 > 期初載入日之後、第一筆非期初交易（非 DH）的日子落在時間戳前 7 天到後 28 天的資產。
    t0 = 第一筆交易所在的週。切分用階段 1 的 window_split（窗口 = t0 到 t0 + 3 週整段）。2018 年初的 BURN_IN_WEEKS 週內的不算。"""
    tx = w.tx
    opened = set(tx.loc[tx["is_open"], "isin"].unique().tolist())
    b = tx[~tx["is_open"]]
    first = b.groupby("isin")["date"].min()
    d = pd.DataFrame({"t_first": first})
    d.index.name = None
    d["ts"] = w.meta["ts"].reindex(d.index).to_numpy()
    d["lag"] = (d["t_first"] - pd.to_datetime(d["ts"])).dt.days
    d = d[(~d.index.isin(opened)) & (pd.to_datetime(d["ts"]) > w.cfg.open_date + pd.Timedelta(days=1)) & (d["lag"] >= LAG_DAYS[0]) & (d["lag"] <= LAG_DAYS[1])].copy()
    d["t0"] = fp.week_of(d["t_first"], w.cfg.start)
    d = d[d["t0"] >= BURN_IN_WEEKS].copy()
    d["split"] = fp.window_split(d["t0"].to_numpy(), d["t0"].to_numpy() + K_WEEKS - 1, w.cfg, w.last_full)
    d["isin"] = d.index.to_numpy()
    d["cat"] = w.cat_of[d["isin"].to_numpy()]
    return d.sort_values(["t0", "isin"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# 一個上市的表：合格客戶（第 t0 − 1 週週底已在紀錄、活躍）、標籤、特徵（全部只用到第 t0 − 1 週）
# ---------------------------------------------------------------------------------------------


def _count_by(cid: np.ndarray, n: int, mask: np.ndarray) -> np.ndarray:
    return np.bincount(cid[mask], minlength=n).astype(np.float64)


def build_table(w: World, isin: int, t0: int) -> pd.DataFrame:
    """合格客戶 × 特徵 × 標籤。u = t0 − 1。特徵只看 week ≤ u 的交易、面板與持倉；標籤看週 t0 到 t0 + K − 1 的買進。"""
    u = t0 - 1
    allc = w.cust.loc[~w.cust["is_dh"], "cid"].to_numpy()
    c, rows = w.panel_rows(allc, u)
    P = w.panel
    active = (P["n_tx_52w"][rows] > 0) | (P["n_pos"][rows] > 0)
    c, rows = c[active], rows[active]
    n = int(w.cust["cid"].max()) + 1
    t = w.tx
    pre = t[(~t["is_open"].to_numpy()) & (t["week"].to_numpy() <= u) & (t["side"].to_numpy() == 1)]
    pc, pw, pi = pre["cid"].to_numpy(np.int64), pre["week"].to_numpy(np.int64), pre["isin"].to_numpy(np.int64)
    cat, g2, ctry = int(w.cat_of[isin]), w.g2_key[isin], w.ctry_key[isin]
    m_cat = w.cat_of[pi] == cat
    m_g2 = w.g2_key[pi] == g2
    m_ctry = w.ctry_key[pi] == ctry
    r52, r13 = pw > u - 52, pw > u - 13
    cnt = {"m_cat_all": _count_by(pc, n, m_cat), "m_cat_52": _count_by(pc, n, m_cat & r52), "m_cat_13": _count_by(pc, n, m_cat & r13),
           "m_g2_all": _count_by(pc, n, m_g2), "m_g2_52": _count_by(pc, n, m_g2 & r52), "m_ctry_all": _count_by(pc, n, m_ctry), "m_ctry_52": _count_by(pc, n, m_ctry & r52),
           "m_g2ctry_all": _count_by(pc, n, m_g2 & m_ctry)}
    last = np.full(n, -1.0)
    sel = m_cat
    np.maximum.at(last, pc[sel], pw[sel].astype(np.float64))
    pp = w.pos_at(u)
    qc, qi = pp["cid"].to_numpy(np.int64), pp["isin"].to_numpy(np.int64)
    qv = np.maximum(pp["value"].to_numpy(np.float64), 0.0)
    h_cat_n = np.bincount(qc[w.cat_of[qi] == cat], minlength=n).astype(np.float64)
    h_cat_v = np.bincount(qc[w.cat_of[qi] == cat], weights=qv[w.cat_of[qi] == cat], minlength=n)
    h_tot_v = np.bincount(qc, weights=qv, minlength=n)
    h_g2_n = np.bincount(qc[w.g2_key[qi] == g2], minlength=n).astype(np.float64)
    h_ctry_n = np.bincount(qc[w.ctry_key[qi] == ctry], minlength=n).astype(np.float64)
    df = pd.DataFrame({"cid": c.astype(np.int64)})
    df["cluster"] = w.cust.set_index("cid")["cluster"].reindex(c).to_numpy()

    def col(name: str, fill: float = 0.0) -> np.ndarray:
        return np.nan_to_num(P[name][rows].astype(np.float64), nan=fill)

    df["f_ntx52"], df["f_ntx13"] = np.log1p(col("n_tx_52w")), np.log1p(col("n_tx_13w"))
    df["f_act13"], df["f_act52"] = col("act_wk_13w"), col("act_wk_52w")
    df["f_tenure"], df["f_since_last"] = np.log1p(col("tenure_wk")), np.log1p(col("weeks_since_last"))
    df["f_npos"], df["f_holdval"] = np.log1p(col("n_pos")), col("hold_value_log")
    df["f_buy_share"] = col("buy_share_all", 0.5)
    df["f_share_stock"], df["f_share_fund"], df["f_share_bond"] = col("cat_stock"), col("cat_fund"), col("cat_bond")
    df["f_inet"] = col("ch_internet")
    for k, v in cnt.items():
        df[k] = np.log1p(v[c])
    df["m_cat_last"] = np.where(last[c] >= 0, np.log1p(np.maximum(u - last[c], 0.0)), np.log1p(400.0))
    df["m_cat_last_rev"] = -df["m_cat_last"]
    df["h_cat_n"] = np.log1p(h_cat_n[c])
    df["h_cat_share"] = np.where(h_tot_v[c] > 0, h_cat_v[c] / np.maximum(h_tot_v[c], 1e-9), 0.0)
    df["h_g2_n"], df["h_ctry_n"] = np.log1p(h_g2_n[c]), np.log1p(h_ctry_n[c])
    df["f_share_cat"] = df[["f_share_stock", "f_share_fund", "f_share_bond"][cat]].to_numpy() if cat in (0, 1, 2) else 0.0
    df["a_stock"], df["a_fund"], df["a_bond"] = float(cat == 0), float(cat == 1), float(cat == 2)
    # 標籤：週 t0 到 t0 + K − 1 買進這檔
    lab = t[(t["isin"].to_numpy() == isin) & (t["side"].to_numpy() == 1) & (~t["is_open"].to_numpy()) & (t["week"].to_numpy() >= t0) & (t["week"].to_numpy() <= t0 + K_WEEKS - 1)]
    buyers = set(lab["cid"].tolist())
    df["y"] = df["cid"].isin(buyers).astype(np.int8)
    df.attrs.update({"isin": int(isin), "t0": int(t0), "n_buyers_all": len(buyers)})
    return df


# ---------------------------------------------------------------------------------------------
# 選擇題的抽樣
# ---------------------------------------------------------------------------------------------


def sample_positives(tab: pd.DataFrame, cap: int, seed: int) -> np.ndarray:
    """這個上市的買進者（表內的列位置）；超過 cap 就用固定種子隨機取 cap 位，回傳排序後的列位置。"""
    pos = np.flatnonzero(tab["y"].to_numpy() == 1)
    if len(pos) <= cap:
        return pos
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pos, size=cap, replace=False))


def draw_sets(tab: pd.DataFrame, pos_rows: np.ndarray, seed: int, reps: int = 1, m: int = M_SET) -> np.ndarray:
    """每位買進者 × reps 次：9 位從「非買進者」均勻抽的客戶（不重複）。回傳 (len(pos_rows), reps, m)，第 0 欄 = 買進者，其餘 = 負例（列位置，尚未洗牌）。
    買進者本人與同上市的其他買進者都不會進負例（負例 = 窗口內沒有買進這檔的客戶）。"""
    neg = np.flatnonzero(tab["y"].to_numpy() == 0)
    if len(neg) < m - 1:
        raise ValueError("負例不夠抽")
    rng = np.random.default_rng(seed)
    out = np.empty((len(pos_rows), reps, m), np.int64)
    out[:, :, 0] = pos_rows[:, None]
    for i in range(len(pos_rows)):
        for r in range(reps):
            out[i, r, 1:] = rng.choice(neg, size=m - 1, replace=False)
    return out


def shuffle_order(seed: int, key: tuple, m: int = M_SET) -> np.ndarray:
    """代理人看到的候選次序（C01 到 C10 對應的原欄位置）：由 (種子, 上市, 買進者) 決定，與標籤無關。"""
    h = int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:12], 16)
    return np.random.default_rng(h).permutation(m)


# ---------------------------------------------------------------------------------------------
# 計分尺：10 選 1 的條件對數似然、命中率、前 10% 捕捉率
# ---------------------------------------------------------------------------------------------


def logsumexp_rows(s: np.ndarray) -> np.ndarray:
    mx = s.max(-1, keepdims=True)
    return (mx + np.log(np.exp(s - mx).sum(-1, keepdims=True)))[..., 0]


def set_logp(scores: np.ndarray) -> np.ndarray:
    """scores (…, m)，第 0 欄是買進者；回傳 log softmax 的第 0 欄。"""
    return scores[..., 0] - logsumexp_rows(scores)


def set_hit1(scores: np.ndarray) -> np.ndarray:
    """買進者排第一的機率（同分平分）。亂猜 = 1/m。這就是「10 位裡的前 10%」的捕捉率。"""
    s0 = scores[..., :1]
    top = scores.max(-1)
    n_top = (scores >= top[..., None] - 1e-12).sum(-1)
    return np.where(scores[..., 0] >= top - 1e-12, 1.0 / n_top, 0.0)


def capture_frac(scores_all: np.ndarray, s_pos: np.ndarray, frac: float = 0.10) -> np.ndarray:
    """買進者在「全體合格客戶」依分數排序後的前 frac 之內的機率（同分平分，精確）。"""
    N = len(scores_all)
    srt = np.sort(scores_all)
    k = frac * N
    greater = N - np.searchsorted(srt, s_pos, side="right")
    equal = np.searchsorted(srt, s_pos, side="right") - np.searchsorted(srt, s_pos, side="left")
    return np.clip((k - greater) / np.maximum(equal, 1), 0.0, 1.0)


def p_from_scores(scores: np.ndarray, tau: float = 1.0) -> np.ndarray:
    z = scores / tau
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def floor_p(p: np.ndarray) -> np.ndarray:
    return (1.0 - p.shape[-1] * EPS) * p + EPS


def nll_from_p(p_set: np.ndarray, true_col: int = 0) -> np.ndarray:
    return -np.log(floor_p(p_set)[..., true_col])


# ---------------------------------------------------------------------------------------------
# 免費的臂：L0、簡單規則 R、冷啟動模型 L2（正則化邏輯迴歸）與 L3（小型梯度提升樹）
# ---------------------------------------------------------------------------------------------


def rule_scores(tab: pd.DataFrame, rule: str) -> np.ndarray:
    return tab[RULES[rule]].to_numpy(np.float64)


def fit_beta(z_sets: np.ndarray, grid: np.ndarray = np.linspace(0.0, 6.0, 61)) -> float:
    """條件 logit 的單一係數：p ∝ exp(β z)。z_sets (…, m)，第 0 欄是買進者。取訓練集上對數似然最大的 β（格點）。"""
    best, best_ll = 0.0, -np.inf
    zf = z_sets.reshape(-1, z_sets.shape[-1])
    for b in grid:
        ll = float(set_logp(b * zf).mean())
        if ll > best_ll + 1e-12:
            best, best_ll = float(b), ll
    return best


class LogReg:
    """L2 正則化邏輯迴歸（牛頓法；標準化特徵；純 numpy，不需要 sklearn）。"""

    def __init__(self, C: float = 0.1, iters: int = 30):
        self.C, self.iters = C, iters

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogReg":
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        w = np.zeros(Z.shape[1])
        lam = 1.0 / self.C
        reg = np.full(Z.shape[1], lam)
        reg[0] = 0.0
        for _ in range(self.iters):
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
            g = Z.T @ (p - y) + reg * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg) + 1e-8 * np.eye(Z.shape[1])
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        self.w = w
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.c_[np.ones(len(X)), (X - self.mu) / self.sd] @ self.w


class Gbm:
    """L3：LightGBM 二元分類，小而強正則化（沒有資產 ID 的特徵；每棵樹 7 片葉）。`rounds` 在訓練期的分組交叉驗證挑。"""

    def __init__(self, rounds: int = 100):
        self.rounds = rounds

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Gbm":
        import lightgbm as lgb

        self.booster = lgb.train(dict(GBM_PARAMS), lgb.Dataset(X, y), num_boost_round=self.rounds)
        return self

    def score(self, X: np.ndarray, rounds: int | None = None) -> np.ndarray:
        return self.booster.predict(X, num_iteration=rounds or self.rounds, raw_score=True)


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def training_rows(tabs: list[pd.DataFrame], seed: int, n_neg: int = N_NEG_TRAIN, n_pos: int = N_POS_TRAIN) -> tuple[np.ndarray, np.ndarray]:
    """每個上市：最多 n_pos 個買進者 + n_neg 個隨機非買進者（固定種子）。回傳 (X, y)。上市只貢獻自己的列，沒有資產 ID。"""
    Xs, ys = [], []
    for i, t in enumerate(tabs):
        rng = np.random.default_rng(seed + 1000 * i + int(t.attrs["isin"]))
        pos = np.flatnonzero(t["y"].to_numpy() == 1)
        neg = np.flatnonzero(t["y"].to_numpy() == 0)
        if len(pos) > n_pos:
            pos = rng.choice(pos, n_pos, replace=False)
        if len(neg) > n_neg:
            neg = rng.choice(neg, n_neg, replace=False)
        idx = np.r_[pos, neg]
        Xs.append(t[MODEL_FEATURES].to_numpy(np.float64)[idx])
        ys.append(t["y"].to_numpy()[idx].astype(np.float64))
    return np.vstack(Xs), np.concatenate(ys)


@dataclass
class Sets:
    """一批計分用的選擇題：每個上市一個條目。rows[l] = (買進者列位置, 負例集合 (n, reps, m))；tabs[l] = 該上市的表。"""
    launch: list[int]  # 上市編號（launches 的列號）
    tabs: dict[int, pd.DataFrame]
    pos: dict[int, np.ndarray]
    sets: dict[int, np.ndarray]


def build_sets(tabs: dict[int, pd.DataFrame], cap: int, seed: int, reps: int) -> Sets:
    pos, sets = {}, {}
    for l, t in tabs.items():
        p = sample_positives(t, cap, seed + 7 * l)
        if len(p) == 0:
            continue
        pos[l] = p
        sets[l] = draw_sets(t, p, seed + 13 * l, reps)
    return Sets(sorted(pos), tabs, pos, sets)


def gather_scores(S: Sets, score_by_launch: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """依選擇題集合取出每個臂的分數：(n, reps, m)。"""
    return {l: score_by_launch[l][S.sets[l]] for l in S.launch}


def pooled(arr_by_launch: dict[int, np.ndarray], launches: list[int]) -> np.ndarray:
    return np.concatenate([arr_by_launch[l].reshape(len(arr_by_launch[l]), -1).mean(1) if arr_by_launch[l].ndim > 1 else arr_by_launch[l] for l in launches]) if launches else np.zeros(0)


def per_instance(vals: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """(n, reps) → (n,)：負例重抽的平均。"""
    return {l: (v.mean(1) if v.ndim > 1 else v) for l, v in vals.items()}


def free_arm_scores(tabs_fit: list[pd.DataFrame], tabs_pred: dict[int, pd.DataFrame], rule: str, beta: float, l2_C: float, gbm_rounds: int | None, seed: int = SET_SEED) -> dict[str, dict[int, np.ndarray]]:
    """用 tabs_fit（2022 之前、窗口已結束的上市）訓練 L2、L3，對 tabs_pred 的每個上市給全體合格客戶的分數。回傳 {臂: {上市: 分數 (n_eligible,)}}。
    R 的分數 = β × 規則特徵（β 另外給）。L0 = 全 0。"""
    X, y = training_rows(tabs_fit, seed)
    lr = LogReg(C=l2_C).fit(X, y)
    gb = Gbm(gbm_rounds).fit(X, y) if gbm_rounds else None
    out: dict[str, dict[int, np.ndarray]] = {"L0": {}, "R": {}, "L2": {}, "L3": {}}
    for l, t in tabs_pred.items():
        Xp = t[MODEL_FEATURES].to_numpy(np.float64)
        out["L0"][l] = np.zeros(len(t))
        out["R"][l] = beta * rule_scores(t, rule)
        out["L2"][l] = lr.score(Xp)
        if gb is not None:
            out["L3"][l] = gb.score(Xp)
    return out


def fold_assignment(launch_ids: list[int], k: int = N_FOLDS, seed: int = FOLD_SEED) -> dict[int, int]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(launch_ids))
    return {launch_ids[j]: int(i % k) for i, j in enumerate(order)}


def fit_tau(logits_by_launch: dict[int, np.ndarray], S: Sets, grid: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)) -> float:
    """溫度 τ：p ∝ exp(s/τ)，在選擇題上取平均對數似然最大者（沒有 τ 的規則 R 不用）。"""
    g = gather_scores(S, logits_by_launch)
    best, best_ll = 1.0, -np.inf
    for tau in grid:
        ll = float(np.mean(np.concatenate([set_logp(v / tau).ravel() for v in g.values()])))
        if ll > best_ll + 1e-12:
            best, best_ll = tau, ll
    return best


# ---------------------------------------------------------------------------------------------
# 比較：群 bootstrap（以買進者的客戶群為單位）、相對改善、判定、逐上市的離開一個
# ---------------------------------------------------------------------------------------------


def boot_compare(ref: np.ndarray, new: np.ndarray, cluster: np.ndarray, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> dict[str, Any]:
    """ref、new：逐買進者的條件負對數似然（越小越好）；cluster：買進者的客戶群編號（同一位客戶出現在多個上市 = 同一群）。
    區間 = 重抽客戶群；這個區間是「以實際發生的上市為條件」的，不含上市之間的變異（上市只有幾個）。"""
    ref, new, cluster = np.asarray(ref, np.float64), np.asarray(new, np.float64), np.asarray(cluster)
    bt = fm.Boot(cluster, reps, seed)
    e_ref, e_new = bt.mean(ref), bt.mean(new)
    d = e_ref - e_new
    rel_draws = np.where(e_ref.draws > 0, (e_ref.draws - e_new.draws) / e_ref.draws, np.nan)
    lo_d, hi_d = d.ci()
    r = rel_draws[np.isfinite(rel_draws)]
    rel_ci = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
    sd = float((ref - new).std(ddof=1)) if len(ref) > 1 else float("nan")
    return {"n": int(len(ref)), "n_clusters": int(bt.K), "sd_diff": sd, "ref_mean": float(ref.mean()), "new_mean": float(new.mean()), "diff": float(ref.mean() - new.mean()), "diff_ci": [lo_d, hi_d],
            "rel": float((ref.mean() - new.mean()) / ref.mean()), "rel_ci": rel_ci}


def verdict(c: dict[str, Any], margin: float = MARGIN) -> dict[str, str]:
    """成功 = 相對改善 ≥ margin 且下界 > 0；較差 = 上界 < −margin；未達門檻 = 非劣（下界 > −margin）但不是成功；無法判定 = 其餘。區間含 0 或跨過界線絕不寫成「輸」。"""
    return fa.verdict_superiority(c, margin)


def leave_one_launch_out(ref: np.ndarray, new: np.ndarray, launch: np.ndarray) -> dict[str, Any]:
    """逐一拿掉一個上市（同一天、同產業的雙胞胎算兩個上市；另外在文件裡以「事件」為單位解讀）後的相對改善：回傳最小、最大與逐個的值。"""
    out = {}
    for l in np.unique(launch):
        k = launch != l
        if k.sum() >= 2 and ref[k].mean() > 0:
            out[int(l)] = float((ref[k].mean() - new[k].mean()) / ref[k].mean())
    vals = list(out.values())
    return {"min": float(min(vals)) if vals else None, "max": float(max(vals)) if vals else None, "per_launch": out}


def half_width(sd: float, n: int) -> float:
    return 1.96 * sd / math.sqrt(max(n, 1))


def n_needed(sd: float, hw: float) -> int:
    return int(math.ceil((1.96 * sd / hw) ** 2))


# ---------------------------------------------------------------------------------------------
# 代理人：遮蔽、prompt、剖析、校準、呼叫
# ---------------------------------------------------------------------------------------------

ISIN_RE = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}\d\b")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b|(?<![\d,.])(19|20)\d{2}(?![\d,])")
LABELS = [f"C{i + 1:02d}" for i in range(M_SET)]


def asset_descriptor(meta_row: pd.Series) -> str:
    """新商品的遮蔽描述：只有類別、次類別、產業部門、行業、上市國家。沒有名稱、ISIN、代號、日期、市場代碼。"""
    word = {0: "stock", 1: "fund", 2: "bond"}.get(int(meta_row["cat"]), "other")
    parts = [f"type: {word}"]
    for key, label in (("sub", "sub-category"), ("sector", "sector"), ("industry", "industry"), ("country", "listed in")):
        v = meta_row.get(key)
        if isinstance(v, str) and v:
            parts.append(f"{label}: {v}")
    return "; ".join(parts)


class ContextBuilder:
    """為代理人的 prompt 建每位候選客戶的脈絡（只含第 u = t0 − 1 週以前的資訊）。沿用階段 7 的區塊文字（fa.block_*）。"""

    def __init__(self, w: World, codes: list[str], desc: list[str], max_orders: int = CTX_MAX_ORDERS, max_hold: int = CTX_MAX_HOLD):
        import far_agent_export as fx

        self.w, self.codes, self.desc, self.fx = w, codes, desc, fx
        self.max_orders, self.max_hold = max_orders, max_hold
        t = w.tx
        self.book = fx.OrderBook(t["cid"].to_numpy(np.int64), t["week"].to_numpy(np.int64), t["isin"].to_numpy(np.int64), t["side"].to_numpy(np.int8), t["eur"].to_numpy(np.float64), t["is_open"].to_numpy())

    def build(self, c: int, u: int) -> dict[str, Any]:
        w = self.w
        _, rows = w.panel_rows(np.array([c]), u)
        P = w.panel
        r = int(rows[0])
        ever = float(P["ever_traded"][r]) > 0
        pp = w.pos_at(u)
        pp = pp[pp["cid"] == c]
        order = np.argsort(-pp["value"].to_numpy(), kind="stable")
        tot = float(np.maximum(pp["value"].to_numpy(), 0.0).sum())
        hold = [{"code": self.codes[int(pp["isin"].iloc[i])], "desc": self.desc[int(pp["isin"].iloc[i])], "eur": float(pp["value"].iloc[i]),
                 "share": float(max(pp["value"].iloc[i], 0.0) / tot) if tot > 0 else 0.0, "ret": float(pp["ret"].iloc[i]) if np.isfinite(pp["ret"].iloc[i]) else 0.0, "age_wk": float(pp["age_wk"].iloc[i])}
                for i in order[: self.max_hold]]
        ctx: dict[str, Any] = {"tenure_wk": int(P["tenure_wk"][r]), "weeks_since_last": (float(P["weeks_since_last"][r]) if ever else None), "act_13w": int(P["act_wk_13w"][r]),
                               "act_52w": int(P["act_wk_52w"][r]), "n_hold": int(len(pp)), "holdings": hold}
        ctx.update(self.fx.build_orders_ctx(self.book, c, u, self.codes, self.desc, w.cat_of, max_orders=self.max_orders))
        return ctx


def _n(x: float) -> int:
    """表裡的 log1p 計數 → 整數。"""
    return int(round(float(np.expm1(x))))


def new_product_words(meta_row: pd.Series) -> dict[str, str]:
    """新商品的類別、分組（股票看產業部門，其他看次類別）與上市國家，用在「配對」那一行的文字。只有描述性欄位，沒有名稱、代碼、日期。"""
    cat = int(meta_row["cat"])
    word = {0: "stock", 1: "fund", 2: "bond"}.get(cat, "other")
    key = "sector" if cat == 0 else "sub"
    g2 = meta_row.get(key) if isinstance(meta_row.get(key), str) and meta_row.get(key) else None
    ctry = meta_row.get("country") if isinstance(meta_row.get("country"), str) and meta_row.get("country") else None
    return {"cat": word, "g2_kind": "sector" if cat == 0 else "sub-category", "g2": g2 or "unknown", "country": ctry or "unknown"}


def block_summary(r: pd.Series, new: dict[str, str]) -> str:
    """一位候選客戶「和新商品的配對」與客戶層級的摘要：**把冷啟動模型 L2、L3 與簡單規則 R 用到的每一個輸入都寫成文字**（欄位在 CUST_FEATURES、PAIR_FEATURES），
    所以代理人看到的資訊不比免費臂少。全部只到第 t0 − 1 週。"""
    never = float(r["m_cat_last"]) >= float(np.log1p(399.0))
    when = "never" if never else ("in week 0" if _n(r["m_cat_last"]) == 0 else f"{_n(r['m_cat_last'])} weeks before week 0")
    cat, gk, g2, ct = new["cat"], new["g2_kind"], new["g2"], new["country"]
    l1 = (f"Order counts: {_n(r['f_ntx13'])} orders in the last 13 weeks and {_n(r['f_ntx52'])} in the last 52 weeks; purchases are {float(r['f_buy_share']):.0%} of all orders; "
          f"share of traded value in stocks / funds / bonds: {float(r['f_share_stock']):.0%} / {float(r['f_share_fund']):.0%} / {float(r['f_share_bond']):.0%}; {float(r['f_inet']):.0%} of orders placed online; "
          f"total value of current positions {_n(r['f_holdval']):,} EUR.")
    l2 = (f"Purchase orders compared with the new product (a {cat}; {gk}: {g2}; listed in {ct}): "
          f"other {cat}s (same category): {_n(r['m_cat_13'])} in the last 13 weeks, {_n(r['m_cat_52'])} in the last 52 weeks, {_n(r['m_cat_all'])} in total, the latest {when}; "
          f"same {gk} ({g2}): {_n(r['m_g2_52'])} in the last 52 weeks, {_n(r['m_g2_all'])} in total; "
          f"same category and listing country ({ct}): {_n(r['m_ctry_52'])} in the last 52 weeks, {_n(r['m_ctry_all'])} in total; same {gk} and country: {_n(r['m_g2ctry_all'])} in total.")
    l3 = (f"Current positions compared with the new product: {_n(r['h_cat_n'])} in the same category ({float(r['h_cat_share']):.0%} of the position value), "
          f"{_n(r['h_g2_n'])} in the same {gk}, {_n(r['h_ctry_n'])} in the same category and listing country.")
    return "\n".join((l1, l2, l3))


def candidate_block(label: str, c: dict[str, Any], summary: str) -> str:
    return f"## Customer {label}\n{fa.block_activity(c)}\n{summary}\n{fa.block_orders(c)}\n{fa.block_holdings(c)}"


def model_block(labels: list[str], p: np.ndarray) -> str:
    lines = ["Estimated probability that each customer is the buyer (from a statistical model trained on earlier launches of other assets; an estimate, not a fact; use it as you see fit):"]
    lines += [f"- {lb}: {x:.3f}" for lb, x in zip(labels, p)]
    return "\n".join(lines)


def template_digest() -> str:
    h = hashlib.sha256()
    for n in ("choose.system.j2", "choose.user.j2"):
        h.update((ROOT / "prompts" / "far_newasset" / n).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def render_prompt(asset_text: str, blocks: list[str], model_text: str | None):
    """代理人的 prompt：新商品描述 + 10 位候選客戶 + （AM）模型估計。不讀任何標籤。"""
    from llm import load_prompt

    return load_prompt(PROMPT_ID).render(asset=asset_text, candidates="\n\n".join(blocks), model_block=model_text, n=len(blocks), k_weeks=K_WEEKS)


def output_schema() -> dict[str, Any]:
    props = {lb: {"type": "number"} for lb in LABELS}
    inner = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    return {"type": "object", "properties": {"p": inner}, "required": ["p"], "additionalProperties": False}


def parse_choice(text: str) -> tuple[np.ndarray | None, dict[str, Any]]:
    """嚴格剖析：JSON、10 個標籤齊全、非負且有限、總和在 [0.5, 2]。總和與 1 差 > 0.02 就正規化並記錄。無效 → (None, info)。"""
    info: dict[str, Any] = {"json_ok": False, "normalised": False, "fence": False}
    t, fence = fa.strip_fence(text)
    info["fence"] = fence
    try:
        obj = json.loads(t)
        d = obj["p"]
        v = np.array([float(d[lb]) for lb in LABELS], np.float64)
    except Exception:  # noqa: BLE001
        return None, info
    info["json_ok"] = True
    if not np.all(np.isfinite(v)) or (v < 0).any():
        return None, info
    s = float(v.sum())
    if not (0.5 <= s <= 2.0):
        return None, info
    if abs(s - 1.0) > fa.SUM_TOL:
        info["normalised"] = True
    return v / s, info


def calibrate_choice(p: np.ndarray, tau: float, lam: float) -> np.ndarray:
    """p ← (1 − λ) 正規化(p^τ) + λ / m（和階段 7 同一個形式與格點）。p (…, m)。"""
    q = np.power(np.maximum(p, 1e-300), tau)
    q = q / q.sum(-1, keepdims=True)
    return (1.0 - lam) * q + lam / p.shape[-1]


def fit_calibration(p: np.ndarray) -> tuple[float, float]:
    """p (n, m)：第 0 欄是買進者（洗牌前的位置）。格點取平均對數似然最大者；(1, 0) 排最前面，平手 = 不校準。"""
    best, best_ll = (1.0, 0.0), -np.inf
    for tau in fa.TAUS:
        for lam in fa.LAMS:
            ll = float(np.log(floor_p(calibrate_choice(p, tau, lam))[:, 0]).mean())
            if ll > best_ll + 1e-12:
                best, best_ll = (tau, lam), ll
    return best


def usage_cost(u: dict[str, int]) -> float:
    return fa.usage_cost(u)


def live_call(prompt) -> dict[str, Any]:
    from dataclasses import replace

    import llm

    settings = replace(llm.get_settings(), anthropic_effort=EFFORT)
    t0 = time.time()
    try:
        r = llm.complete(list(prompt.system), prompt.user, model=MODEL, max_tokens=MAX_TOKENS, settings=settings, output_schema=output_schema())
    except llm.RefusalError:
        return {"text": "", "stop_reason": "refusal", "seconds": round(time.time() - t0, 2), "usage": {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}}
    return {"text": r.text, "stop_reason": r.stop_reason, "seconds": round(time.time() - t0, 2),
            "usage": {"input": r.input_tokens, "output": r.output_tokens, "cache_read": r.cache_read_tokens, "cache_write": r.cache_write_tokens}}


def mock_call(prompt, arm: str, attempt: int, model_p: np.ndarray | None) -> dict[str, Any]:
    """不打 API 的替身：A 給隨機 Dirichlet；AM 回傳模型估計加一點雜訊（可重現：只依 prompt 雜湊）。"""
    seed = int(hashlib.sha256(f"{prompt.prompt_hash}|{arm}|{attempt}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(M_SET)) if (arm == "A" or model_p is None) else p_from_scores(np.log(np.maximum(model_p, 1e-6)) + rng.normal(0, 0.2, M_SET))
    return {"text": json.dumps({"p": {lb: float(x) for lb, x in zip(LABELS, p)}}), "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 3500, "output": 2000, "cache_read": 0, "cache_write": 0}}


SpendCapReached = fa.SpendCapReached


def run_arm(insts: list[Instance], arm: str, cache: fa.Cache, ledger: fa.Ledger, step: str, mock: bool, workers: int, chunk: int = 16) -> dict[str, dict[str, Any]]:
    """每個選擇題呼叫（或讀快取）一次，剖析，無效就重試一次，仍無效就用均勻（L0）。回傳 {key: {"p": 向量, "info": ...}}。花費超過上限就停。"""
    prompts = {i.key: render_prompt(i.asset_text, i.blocks, model_block(LABELS, i.model_p) if arm == "AM" else None) for i in insts}
    by = {i.key: i for i in insts}
    state: dict[str, dict[str, Any]] = {}
    for attempt in (0, 1):
        pending, groups = [], {}
        for i in insts:
            if attempt == 1 and (i.key not in state or state[i.key]["valid"]):
                continue
            k = fa.call_key(prompts[i.key].prompt_hash, arm, attempt)
            rec = cache.data.get(k)
            if rec is not None:
                p, info = parse_choice(rec["text"])
                state[i.key] = {"p": p, "info": {**info, "stop_reason": rec.get("stop_reason")}, "attempts": attempt + 1, "valid": p is not None}
            elif k in groups:
                groups[k].append(i)
            else:
                groups[k] = [i]
                pending.append(i)
        avg = ledger.spent(step) / max(1, sum(1 for x in ledger.rows if x["step"] == step)) if ledger.rows else 0.005
        for c0 in range(0, len(pending), chunk):
            batch = pending[c0:c0 + chunk]
            proj = max(avg, 0.003) * len(batch) * 1.5
            if ledger.spent(step) + proj > CAP[step]:
                raise SpendCapReached(f"{step} 已花 {ledger.spent(step):.3f} 美元，下一批預估再花 {proj:.3f}，會超過上限 {CAP[step]:.2f}")
            failures: list[str] = []
            done: list[Instance] = []

            def one(i: Instance):
                p = prompts[i.key]
                return mock_call(p, arm, attempt, i.model_p) if mock else live_call(p)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(one, i): i for i in batch}
                for fut in as_completed(futs):
                    i = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        failures.append(f"{type(exc).__name__}: {exc}")
                        continue
                    pr = prompts[i.key]
                    cache.put({"key": fa.call_key(pr.prompt_hash, arm, attempt), "row": i.key, "arm": arm, "attempt": attempt, **res})
                    ledger.add({"step": step, "row": i.key, "arm": arm, "attempt": attempt, "cost": 0.0 if mock else usage_cost(res["usage"]), "usage": res["usage"], "seconds": res["seconds"], "stop_reason": res["stop_reason"]})
                    done.append(i)
            avg = ledger.spent(step) / max(1, sum(1 for x in ledger.rows if x["step"] == step))
            for i0 in done:
                for i in groups[fa.call_key(prompts[i0.key].prompt_hash, arm, attempt)]:
                    p, info = parse_choice(cache.data[fa.call_key(prompts[i.key].prompt_hash, arm, attempt)]["text"])
                    state[i.key] = {"p": p, "info": info, "attempts": attempt + 1, "valid": p is not None}
            if failures:
                raise fa.CallFailures(f"{len(failures)} 個呼叫失敗（已快取的成功結果保留；重跑同一個指令續跑）：{failures[:3]}")
    out = {}
    for i in insts:
        st = state[i.key]
        p = st["p"] if st["valid"] else np.full(M_SET, 1.0 / M_SET)
        out[i.key] = {"p": p, "info": {**st["info"], "attempts": st["attempts"], "row_invalid": not st["valid"]}}
    return out


# ---------------------------------------------------------------------------------------------
# 報告
# ---------------------------------------------------------------------------------------------


def arm_metrics(S: Sets, score_by_arm: dict[str, dict[int, np.ndarray]], tau_by_arm: dict[str, float], launches: list[int], full_capture: bool = True) -> dict[str, Any]:
    """每個臂在選擇題上的平均條件負對數似然、命中率（= 10 選 1 的捕捉率）、全體前 10% 的捕捉率。launches = 要納入的上市編號。"""
    out: dict[str, Any] = {}
    for arm, sc in score_by_arm.items():
        if not sc:
            continue
        tau = tau_by_arm.get(arm, 1.0)
        g = {l: sc[l][S.sets[l]] for l in launches}
        nll = np.concatenate([-set_logp(g[l] / tau).mean(1) for l in launches])
        hit = np.concatenate([set_hit1(g[l]).mean(1) for l in launches])
        cap = np.concatenate([capture_frac(sc[l], sc[l][S.pos[l]]) for l in launches]) if full_capture else None
        out[arm] = {"nll": float(nll.mean()), "hit1": float(hit.mean()), "capture10_full": float(cap.mean()) if cap is not None else None, "n": int(len(nll))}
    return out


def instance_vectors(S: Sets, score_by_arm: dict[str, dict[int, np.ndarray]], tau_by_arm: dict[str, float], launches: list[int]) -> dict[str, np.ndarray]:
    return {arm: np.concatenate([-set_logp(sc[l][S.sets[l]] / tau_by_arm.get(arm, 1.0)).mean(1) for l in launches]) for arm, sc in score_by_arm.items() if sc}


# ---------------------------------------------------------------------------------------------
# 階段
# ---------------------------------------------------------------------------------------------


def split_tables(w: World, launches: pd.DataFrame, splits: tuple[int, ...]) -> dict[int, pd.DataFrame]:
    """只建指定切分的上市表。第一步只允許 split ∈ {0, 1}（斷言不碰 2022）。"""
    out = {}
    for l, r in launches.iterrows():
        if int(r["split"]) in splits:
            out[int(l)] = build_table(w, int(r["isin"]), int(r["t0"]))
    return out


def count_table(launches: pd.DataFrame, tabs: dict[int, pd.DataFrame], cap: int) -> pd.DataFrame:
    rows = []
    for l, t in tabs.items():
        r = launches.loc[l]
        npos = int(t["y"].sum())
        rows.append({"launch": l, "split": int(r["split"]), "t0": int(r["t0"]), "cat": int(r["cat"]), "eligible": len(t), "buyers_all": int(t.attrs["n_buyers_all"]), "buyers_eligible": npos, "scored": min(npos, cap)})
    return pd.DataFrame(rows)


def stage_plan(w: World, launches: pd.DataFrame, allow_test: bool = False) -> dict[str, Any]:
    splits = (0, 1, 2) if allow_test else (0, 1)
    tabs = split_tables(w, launches, splits)
    ct = count_table(launches, tabs, CAP_PER_LAUNCH)
    cat_name = {0: "stock", 1: "fund", 2: "bond"}
    ct["cat"] = ct["cat"].map(cat_name)
    summ = ct.groupby("split").agg(launches=("launch", "size"), with_buyers=("buyers_eligible", lambda s: int((s > 0).sum())), buyers_eligible=("buyers_eligible", "sum"), scored=("scored", "sum")).reset_index()
    by_cat = ct[ct["buyers_eligible"] > 0].groupby(["split", "cat"]).agg(launches=("launch", "size"), buyers=("buyers_eligible", "sum")).reset_index()
    n_total = launches["split"].value_counts().sort_index().to_dict()
    return {"launches_by_split_incl_zero": {int(k): int(v) for k, v in n_total.items()}, "summary": summ.to_dict("records"), "by_category": by_cat.to_dict("records"), "per_launch": ct.to_dict("records")}


def stage_free(w: World, launches: pd.DataFrame, reps: int = REPS_FREE) -> dict[str, Any]:
    """第一步：免費的臂在訓練期（分組交叉驗證）與驗證期（只用訓練期的上市擬合）。"""
    tabs = split_tables(w, launches, (0, 1))
    assert all(int(launches.loc[l, "split"]) in (0, 1) for l in tabs), "第一步不得碰 2022"
    tr = [l for l in tabs if launches.loc[l, "split"] == 0 and tabs[l]["y"].sum() > 0]
    va = [l for l in tabs if launches.loc[l, "split"] == 1 and tabs[l]["y"].sum() > 0]
    log(f"訓練期有買進者的上市 {len(tr)} 個、驗證期 {len(va)} 個")
    S_tr = build_sets({l: tabs[l] for l in tr}, CAP_PER_LAUNCH, SET_SEED, reps)
    S_va = build_sets({l: tabs[l] for l in va}, CAP_PER_LAUNCH, SET_SEED, reps)
    # ---- 規則：β 與選擇用「2022 之前全部上市」的選擇題（訓練期 + 驗證期）合併；驗證期的規則數字因此是樣本內的，另外列出「只用訓練期選出的規則」在驗證期的數字當對照 ----
    rule_res = {}
    for r in RULES:
        z_tr = np.concatenate([rule_scores(tabs[l], r)[S_tr.sets[l]].reshape(-1, M_SET) for l in S_tr.launch])
        z_va = np.concatenate([rule_scores(tabs[l], r)[S_va.sets[l]].reshape(-1, M_SET) for l in S_va.launch])
        b_tr, b_all = fit_beta(z_tr), fit_beta(np.vstack([z_tr, z_va]))
        rule_res[r] = {"beta_train_only": b_tr, "train_nll_train_only": float(-set_logp(b_tr * z_tr).mean()), "val_nll_train_only": float(-set_logp(b_tr * z_va).mean()),
                       "beta": b_all, "pooled_nll": float(-set_logp(b_all * np.vstack([z_tr, z_va])).mean()), "val_nll_pooled_beta": float(-set_logp(b_all * z_va).mean())}
    best_rule = min(rule_res, key=lambda r: rule_res[r]["pooled_nll"])
    best_rule_train_only = min(rule_res, key=lambda r: rule_res[r]["train_nll_train_only"])
    beta = rule_res[best_rule]["beta"]
    # ---- 冷啟動模型：分組（依上市）交叉驗證挑 C、rounds、τ（只用訓練期）----
    folds = fold_assignment(tr)
    grid = [("L2", c) for c in (0.01, 0.03, 0.1, 0.3, 1.0)] + ([("L3", r) for r in (50, 100, 200, 400, 800)] if lightgbm_available() else [])
    cv: dict[tuple, dict[int, np.ndarray]] = {g: {} for g in grid}
    for f in range(N_FOLDS):
        fit_ids = [l for l in tr if folds[l] != f]
        pred_ids = [l for l in tr if folds[l] == f]
        X, y = training_rows([tabs[l] for l in fit_ids], SET_SEED)
        lr_models = {c: LogReg(C=c).fit(X, y) for kind, c in grid if kind == "L2"}
        gb = Gbm(max(r for kind, r in grid if kind == "L3")).fit(X, y) if lightgbm_available() else None
        for l in pred_ids:
            Xp = tabs[l][MODEL_FEATURES].to_numpy(np.float64)
            for kind, p in grid:
                cv[(kind, p)][l] = lr_models[p].score(Xp) if kind == "L2" else gb.score(Xp, rounds=p)
    cv_res = {}
    for g in grid:
        tau = fit_tau(cv[g], S_tr)
        lp = np.concatenate([set_logp(cv[g][l][S_tr.sets[l]] / tau).ravel() for l in S_tr.launch])
        cv_res[g] = {"tau": tau, "cv_nll": float(-lp.mean())}
    best_l2 = min([g for g in grid if g[0] == "L2"], key=lambda g: cv_res[g]["cv_nll"])
    best_l3 = min([g for g in grid if g[0] == "L3"], key=lambda g: cv_res[g]["cv_nll"]) if lightgbm_available() else None
    pick = best_l2 if best_l3 is None or cv_res[best_l2]["cv_nll"] <= cv_res[best_l3]["cv_nll"] else best_l3
    # ---- 驗證期：只用訓練期（全部）擬合 ----
    tabs_fit = [tabs[l] for l in tr]
    sc = free_arm_scores(tabs_fit, {l: tabs[l] for l in va}, best_rule, beta, best_l2[1], best_l3[1] if best_l3 else None)
    taus = {"L0": 1.0, "R": 1.0, "L2": cv_res[best_l2]["tau"], "L3": cv_res[best_l3]["tau"] if best_l3 else 1.0}
    metrics = arm_metrics(S_va, sc, taus, S_va.launch)
    inst = instance_vectors(S_va, sc, taus, S_va.launch)
    cl = np.concatenate([tabs[l]["cluster"].to_numpy()[S_va.pos[l]] for l in S_va.launch])
    lid = np.concatenate([np.full(len(S_va.pos[l]), l) for l in S_va.launch])
    comps = {}
    for a, b in (("R", "L2"), ("R", "L3"), ("L0", "R"), ("L0", "L2")):
        if a in inst and b in inst:
            comps[f"{b}_vs_{a}"] = {**boot_compare(inst[a], inst[b], cl), "leave_one_launch_out": leave_one_launch_out(inst[a], inst[b], lid)}
    per_launch = []
    for l in S_va.launch:
        row = {"launch": l, "n": int(len(S_va.pos[l]))}
        for arm in ("L0", "R", "L2", "L3"):
            if arm in sc and sc[arm]:
                row[arm] = float(-set_logp(sc[arm][l][S_va.sets[l]] / taus[arm]).mean())
        per_launch.append(row)
    return {"rule_selection": {"best": best_rule, "best_if_train_only": best_rule_train_only, "table": rule_res}, "cold_start_cv": {str(k): v for k, v in cv_res.items()}, "cold_start_pick": list(pick), "best_l2": list(best_l2), "best_l3": list(best_l3) if best_l3 else None,
            "tau": taus, "validation": {"arms": metrics, "comparisons": comps, "per_launch": per_launch, "n_launches": len(va), "chance_nll": math.log(M_SET), "chance_hit1": 1.0 / M_SET},
            "paired_sd": {k: v["sd_diff"] for k, v in comps.items()}, "lightgbm": lightgbm_available()}


# ---------------------------------------------------------------------------------------------
# 代理人的選擇題（Instance）與評估
# ---------------------------------------------------------------------------------------------


@dataclass
class Instance:
    """一個選擇題。cands = 客戶編號（依 C01 到 C10 的次序，已洗牌）；order：shuffled[k] = original[order[k]]（original 第 0 欄是買進者）。
    free[臂] = 原次序（買進者在第 0 欄）的分數；model_p = 洗牌後的冷啟動模型機率（只給 AM 的 prompt）。真實答案只用在計分，不進 prompt。"""
    key: str
    launch: int
    cluster: int
    cands: list[int]
    order: np.ndarray
    asset_text: str
    blocks: list[str]
    free: dict[str, np.ndarray]
    model_p: np.ndarray | None = None


def make_instances(w: World, launches: pd.DataFrame, S: Sets, free_scores: dict[str, dict[int, np.ndarray]], choice: dict[str, Any], seed: int, ctxb: "ContextBuilder") -> list[Instance]:
    """把選擇題集合（Sets，reps = 1）變成代理人的 Instance。客戶脈絡只到 u = t0 − 1 週。"""
    out = []
    tau_m = float(choice["tau_model"])
    for l in S.launch:
        t, row = S.tabs[l], launches.loc[l]
        u = int(row["t0"]) - 1
        atext = asset_descriptor(w.meta.loc[int(row["isin"])])
        new = new_product_words(w.meta.loc[int(row["isin"])])
        for i, pr in enumerate(S.pos[l]):
            orig = S.sets[l][i, 0, :]
            order = shuffle_order(seed, (l, int(t["cid"].iloc[pr])))
            shuf = orig[order]
            cids = [int(t["cid"].iloc[j]) for j in shuf]
            blocks = [candidate_block(LABELS[k], ctxb.build(cids[k], u), block_summary(t.iloc[int(shuf[k])], new)) for k in range(M_SET)]
            free = {arm: sc[l][orig] for arm, sc in free_scores.items() if sc}
            model_p = p_from_scores(free["L_model"] / tau_m)[order] if "L_model" in free else None  # 洗牌後第 k 位 = 原次序第 order[k] 位
            out.append(Instance(f"{l}-{int(t['cid'].iloc[pr])}", l, int(t["cluster"].iloc[pr]), cids, order, atext, blocks, free, model_p))
    return out


def to_orig(p_shuffled: np.ndarray, order: np.ndarray) -> np.ndarray:
    """洗牌後的機率 → 原次序（第 0 欄 = 買進者）。shuffled[k] = original[order[k]]，所以 original[order[k]] = shuffled[k]。"""
    out = np.empty_like(p_shuffled)
    out[order] = p_shuffled
    return out


def interpret(h_model: dict[str, Any]) -> dict[str, Any]:
    """登錄的解讀規則（施測前寫定）：A 對冷啟動模型。只有「成功」才支持「代理人用在新商品」這個分工；其他一律不支持，但「無法判定」不等於被否定。"""
    v = h_model["verdict"]["verdict"]
    text = {"成功": "A 贏過冷啟動模型：這個測試支持「新商品由代理人處理」的分工（僅限這幾個上市）",
            "未達門檻": "A 不比冷啟動模型差，但沒有達到門檻的改善：這個測試不支持「新商品由代理人處理」的分工（沒有證據顯示代理人更好）",
            "較差": "A 比冷啟動模型差：這個測試不支持「新商品由代理人處理」的分工",
            "無法判定": "無法判定：區間跨過界線（檢定力不足）；這個測試不支持這個分工，但也沒有否定它"}[v]
    return {"supported": v == "成功", "verdict": v, "text": text}


def evaluate(insts: list[Instance], results: dict[str, dict[str, dict[str, Any]]], calib: dict[str, Any] | None, choice: dict[str, Any], reps: int = BOOT_REPS,
             launch_cat: dict[int, int] | None = None) -> dict[str, Any]:
    """所有臂在同一批選擇題上：條件負對數似然、命中率（10 選 1 的前 10%）、各個比較。calib = 釘死的 (τ, λ)（沒有時，用依上市奇偶的交叉擬合）。"""
    n = len(insts)
    cl = np.array([i.cluster for i in insts])
    lid = np.array([i.launch for i in insts])
    tau_m = float(choice["tau_model"])
    arms_p: dict[str, np.ndarray] = {  # 臂 → (n, m) 原次序的機率（第 0 欄 = 買進者）
        "L0": np.full((n, M_SET), 1.0 / M_SET),
        "R": np.stack([p_from_scores(i.free["R"]) for i in insts]),
        "M": np.stack([p_from_scores(i.free["L_model"] / tau_m) for i in insts]),
    }
    if "L2" in insts[0].free:
        arms_p["L2"] = np.stack([p_from_scores(i.free["L2"]) for i in insts])
    out: dict[str, Any] = {"n": n, "n_launches": int(len(np.unique(lid))), "n_clusters": int(len(np.unique(cl)))}
    cal_used: dict[str, Any] = {}
    for arm in ARMS:
        if arm not in results:
            continue
        pr = np.stack([to_orig(results[arm][i.key]["p"], i.order) for i in insts])
        arms_p[arm + "_raw"] = pr
        if calib is not None and arm in calib:
            tau, lam = calib[arm]
            arms_p[arm] = calibrate_choice(pr, tau, lam)
            cal_used[arm] = [tau, lam]
        else:  # 交叉擬合：依上市編號奇偶
            cp = np.empty_like(pr)
            for par in (0, 1):
                fit, app = (lid % 2) != par, (lid % 2) == par
                tau, lam = fit_calibration(pr[fit]) if fit.sum() >= 5 else (1.0, 0.0)
                cp[app] = calibrate_choice(pr[app], tau, lam)
            arms_p[arm] = cp
            cal_used[arm] = "crossfit_by_launch_parity"
    nll = {a: nll_from_p(p) for a, p in arms_p.items()}
    hit = {a: set_hit1(p) for a, p in arms_p.items()}
    out["arms"] = {a: {"nll": float(v.mean()), "hit1": float(hit[a].mean())} for a, v in nll.items()}
    out["chance"] = {"nll": math.log(M_SET), "hit1": 1.0 / M_SET}
    out["calibration"] = cal_used
    comps = {}
    pairs = {"H1_A_vs_R": ("R", "A"), "H2_A_vs_M": ("M", "A"), "H3_AM_vs_M": ("M", "AM"), "H4_M_vs_R": ("R", "M"), "H5_AM_vs_A": ("A", "AM"), "A_vs_L0": ("L0", "A"), "M_vs_L0": ("L0", "M")}
    for name, (ref, new) in pairs.items():
        if ref in nll and new in nll:
            c = boot_compare(nll[ref], nll[new], cl, reps)
            comps[name] = {**c, "verdict": verdict(c), "leave_one_launch_out": leave_one_launch_out(nll[ref], nll[new], lid), "hit1_ref": float(hit[ref].mean()), "hit1_new": float(hit[new].mean())}
            rr, nn = (ref + "_raw") if (ref + "_raw") in nll else ref, (new + "_raw") if (new + "_raw") in nll else new
            if (rr, nn) != (ref, new):
                c0 = boot_compare(nll[rr], nll[nn], cl, reps)
                comps[name]["uncalibrated"] = {**c0, "verdict": verdict(c0)}
    out["comparisons"] = comps
    if "H2_A_vs_M" in comps:
        out["interpretation"] = interpret(comps["H2_A_vs_M"])
    if launch_cat is not None:  # 開發期補充證據：以「上市」為單位（重抽上市，不是客戶）
        out["launch_level"] = launch_level_report(nll, hit, lid, launch_cat, pairs, reps)
    out["per_launch"] = [{"launch": int(l), "n": int((lid == l).sum()), **{a: float(v[lid == l].mean()) for a, v in nll.items() if not a.endswith("_raw")}} for l in sorted(set(lid.tolist()))]
    out["paired_sd"] = {k: v["sd_diff"] for k, v in comps.items()}
    raw_arms = [a for a in ARMS if a in results]
    if raw_arms:
        out["invalid"] = {a: {"row_invalid": int(sum(results[a][i.key]["info"]["row_invalid"] for i in insts)), "normalised": int(sum(bool(results[a][i.key]["info"].get("normalised")) for i in insts)),
                              "retried": int(sum(results[a][i.key]["info"]["attempts"] > 1 for i in insts))} for a in raw_arms}
    return out


def launch_level_report(nll: dict[str, np.ndarray], hit: dict[str, np.ndarray], lid: np.ndarray, launch_cat: dict[int, int], pairs: dict[str, tuple[str, str]], reps: int) -> dict[str, Any]:
    """開發期補充證據：各比較的相對改善與**上市群 bootstrap**（重抽上市）、逐上市的勝負計數、依類別（債券、股票、基金）的拆解。
    基準臂是用這些上市調過的（R 的規則與 β 選自這些上市），偏向基準；所以輸了是弱證據、贏了是較強的證據。"""
    cat_name = {0: "stock", 1: "fund", 2: "bond"}
    launches = sorted(set(lid.tolist()))
    out: dict[str, Any] = {"label": "開發期補充證據", "n_launches": len(launches), "n_items": int(len(lid))}
    for name, (ref, new) in pairs.items():
        if ref not in nll or new not in nll or name in ("A_vs_L0", "M_vs_L0"):
            continue
        c = boot_compare(nll[ref], nll[new], lid, reps)
        per = {l: (float(nll[ref][lid == l].mean()), float(nll[new][lid == l].mean())) for l in launches}
        better = [l for l, (a, b) in per.items() if b < a - 1e-12]
        worse = [l for l, (a, b) in per.items() if b > a + 1e-12]
        macro = float(np.mean([a for a, _ in per.values()]) - np.mean([b for _, b in per.values()])) / float(np.mean([a for a, _ in per.values()]))
        by_cat = {}
        for k, cname in cat_name.items():
            ls = [l for l in launches if launch_cat.get(l) == k]
            m = np.isin(lid, ls)
            if len(ls) < 5 or m.sum() < 5:  # 上市少於 5 個（基金只有 2 個）只報點估計
                if ls:
                    by_cat[cname] = {"n_launches": len(ls), "n_items": int(m.sum()), "rel": float((nll[ref][m].mean() - nll[new][m].mean()) / nll[ref][m].mean()), "rel_ci": None, "n_better": int(sum(l in better for l in ls))}
                continue
            cc = boot_compare(nll[ref][m], nll[new][m], lid[m], reps)
            by_cat[cname] = {"n_launches": len(ls), "n_items": int(m.sum()), "rel": cc["rel"], "rel_ci": cc["rel_ci"], "ref_mean": cc["ref_mean"], "new_mean": cc["new_mean"], "n_better": int(sum(l in better for l in ls))}
        out[name] = {**{k: c[k] for k in ("n", "n_clusters", "ref_mean", "new_mean", "diff", "diff_ci", "rel", "rel_ci", "sd_diff")}, "verdict": verdict(c), "n_launches_new_better": len(better), "n_launches_new_worse": len(worse),
                     "n_launches_tied": len(launches) - len(better) - len(worse), "macro_rel_launch_mean": macro, "by_category": by_cat}
    return out


def prompt_stats(insts: list[Instance]) -> dict[str, Any]:
    """渲染後的 prompt 長度（字元；約 4 字元 = 1 token）。用來在付費前估花費。"""
    ln = [len(render_prompt(i.asset_text, i.blocks, None).user) for i in insts[:50]]
    return {"chars_mean": float(np.mean(ln)), "tokens_est_mean": float(np.mean(ln) / 4 + 700), "n": len(ln)}


def pre2022_tables(w: World, launches: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {l: t for l, t in split_tables(w, launches, (0, 1)).items() if t["y"].sum() > 0}


def free_scores_for(tabs_pre: dict[int, pd.DataFrame], tabs_pred: dict[int, pd.DataFrame], choice: dict[str, Any], oof: bool) -> dict[str, dict[int, np.ndarray]]:
    """免費臂的分數（全體合格客戶）：R = β × 規則；L_model = 選定的冷啟動模型（L2 或 L3）；L2 = 邏輯迴歸（描述用）。
    oof = True（2022 之前的上市）：**逐一拿掉一個上市（leave-one-launch-out）**——每個上市的分數由「沒有它」的其他 2022 之前的上市訓練的模型給出；
    False（2022 的上市）：用全部 2022 之前的上市訓練。超參數用 choice（釘死的），不重選。R 的規則與 β 是用這些上市選的（樣本內，偏向規則）。"""
    kind, hp = choice["model"]
    ids = sorted(tabs_pre)
    out: dict[str, dict[int, np.ndarray]] = {"R": {}, "L_model": {}, "L2": {}}
    c2 = choice.get("l2_C")

    def fit(tr: list[int], kind_: str, hp_):
        X, y = training_rows([tabs_pre[l] for l in tr], SET_SEED)
        return LogReg(C=hp_).fit(X, y) if kind_ == "L2" else Gbm(int(hp_)).fit(X, y)

    def feats(l: int) -> np.ndarray:
        return tabs_pred[l][MODEL_FEATURES].to_numpy(np.float64)

    if oof:
        for l in ids:
            if l not in tabs_pred:
                continue
            rest = [x for x in ids if x != l]
            out["L_model"][l] = fit(rest, kind, hp).score(feats(l))
            if c2 is not None:
                out["L2"][l] = fit(rest, "L2", c2).score(feats(l))
    else:
        mdl = fit(ids, kind, hp)
        m2 = fit(ids, "L2", c2) if c2 is not None else None
        for l in tabs_pred:
            out["L_model"][l] = mdl.score(feats(l))
            if m2 is not None:
                out["L2"][l] = m2.score(feats(l))
    for l, t in tabs_pred.items():
        out["R"][l] = float(choice["beta"]) * rule_scores(t, choice["rule"])
    return out


def build_pool(w: World, launches: pd.DataFrame, choice: dict[str, Any]) -> tuple[Sets, dict[str, dict[int, np.ndarray]]]:
    tabs = pre2022_tables(w, launches)
    S = build_sets(tabs, POOL_PER_LAUNCH, POOL_SEED, 1)
    return S, free_scores_for(tabs, tabs, choice, oof=True)


def load_choice(out_dir: Path | None = None) -> dict[str, Any]:
    """免費臂的選擇（規則、β、模型、τ）：從第一步的 free_val.json 讀（釘死版在 PINNED["choice"]）。"""
    r = json.loads(((out_dir or OUT_DIR) / "free_val.json").read_text(encoding="utf-8"))
    rule = r["rule_selection"]["best"]
    kind, hp = r["cold_start_pick"]
    return {"rule": rule, "beta": r["rule_selection"]["table"][rule]["beta"], "model": [kind, hp], "tau_model": r["tau"][kind], "l2_C": r["best_l2"][1]}


def sha256_keys(keys: list[str]) -> str:
    return fa.sha256_json(keys)


def design_digest() -> str:
    """程式裡寫死的設計（上市的辨認規則、特徵清單、規則清單、訓練列數、GBM 參數、客戶脈絡的長度、區塊格式版本）的雜湊。釘死後，任何一項改變都會被拒絕。"""
    return fa.sha256_json({"features": MODEL_FEATURES, "cust": CUST_FEATURES, "pair": PAIR_FEATURES, "rules": RULES, "lag_days": list(LAG_DAYS), "burn_in": BURN_IN_WEEKS, "k": K_WEEKS, "m": M_SET,
                           "n_neg_train": N_NEG_TRAIN, "n_pos_train": N_POS_TRAIN, "gbm": GBM_PARAMS, "ctx": [CTX_MAX_ORDERS, CTX_MAX_HOLD], "folds": N_FOLDS, "pool_oof": "leave-one-launch-out", "block": "summary-v1",
                           "eligibility": "orders_52w_or_position", "reps_free": REPS_FREE})


def pool_prompt_digest(insts: list[Instance]) -> str:
    """校準池 A 臂的 prompt（渲染後）的雜湊：涵蓋模板、遮蔽、候選區塊、特徵文字、抽題。A 的 prompt 不含模型輸出，所以不依賴任何擬合。"""
    return fa.sha256_json(sorted((i.key, render_prompt(i.asset_text, i.blocks, None).prompt_hash) for i in insts))


def pool_digest_from_world(w: World, launches: pd.DataFrame) -> str:
    """不擬合任何模型：用全 0 的分數建校準池，只為了得到 A 臂 prompt 的雜湊（和 stage_agent 用的是同一批題與同一個 ContextBuilder）。"""
    tabs = pre2022_tables(w, launches)
    S = build_sets(tabs, POOL_PER_LAUNCH, POOL_SEED, 1)
    free = {"R": {l: np.zeros(len(t)) for l, t in tabs.items()}, "L_model": {l: np.zeros(len(t)) for l, t in tabs.items()}}
    insts = make_instances(w, launches, S, free, {"tau_model": 1.0}, SET_SEED, ContextBuilder(w, w.codes, w.desc))
    return pool_prompt_digest(insts)


def check_pool(w: World, launches: pd.DataFrame) -> list[str]:
    """釘死的校準池 prompt 雜湊與現況不符就回傳錯誤（pilot、cal、test 都先檢查；之後才付費）。"""
    if PINNED is None or not PINNED.get("pool_prompts_sha256_A"):
        return ["PINNED['pool_prompts_sha256_A'] 是空的"]
    cur = pool_digest_from_world(w, launches)
    return [] if cur == PINNED["pool_prompts_sha256_A"] else [f"校準池 A 臂的 prompt 雜湊與釘死的值不同：{cur} ≠ {PINNED['pool_prompts_sha256_A']}（候選區塊、特徵文字、抽題、遮蔽或模板有改動）"]


def stage_agent(w: World, launches: pd.DataFrame, stage: str, n: int, mock: bool, workers: int, out_dir: Path, choice: dict[str, Any] | None = None) -> dict[str, Any]:
    """pilot（均勻間隔的 n 題、只 A）與 cal（開發期補充池：2022 之前每個有買進者的上市最多 60 題、A 與 AM）。付費；上限見 CAP['step1']。只用 2022 之前的上市。"""
    choice = choice or (PINNED or {}).get("choice") or load_choice(out_dir)
    S, free = build_pool(w, launches, choice)
    insts = make_instances(w, launches, S, free, choice, SET_SEED, ContextBuilder(w, w.codes, w.desc))
    if stage == "pilot":  # 均勻間隔取 n 題（涵蓋不同年份與類別的上市；校準池是它的超集，所以先導的呼叫會被快取沿用）
        insts = insts[:: max(1, len(insts) // max(n, 1))][:n]
    arms = ("A",) if stage == "pilot" else ARMS
    suffix = "_mock" if mock else ""
    ledger, cache = fa.Ledger(out_dir / f"ledger{suffix}.jsonl"), fa.Cache(out_dir / f"cache{suffix}.jsonl")
    log(f"{stage}：{len(insts)} 題 × {len(arms)} 臂；上限 {CAP['step1']:.2f} 美元（帳本已花 {ledger.spent('step1'):.3f}）")
    results = {a: run_arm(insts, a, cache, ledger, "step1", mock, workers) for a in arms}
    launch_cat = {int(l): int(launches.loc[l, "cat"]) for l in S.launch}
    rep = evaluate(insts, results, None, choice, launch_cat=launch_cat if stage == "cal" else None)
    rep["stage"], rep["not_evidence"], rep["pool_sha256"] = stage, "開發期補充證據：2022 之前的上市；基準臂（R 的規則與 β）是用這些上市選的，偏向基準；不是證據，不是登錄的標題", sha256_keys([i.key for i in insts])
    rep["pool_prompts_sha256_A"] = pool_prompt_digest(insts)  # stage_agent 的 insts 在先導時是子集；完整池的雜湊由 check_pool 檢查
    rep["prompt"] = prompt_stats(insts)
    rep["cost"] = {"spent_step1": ledger.spent("step1"), "calls": sum(1 for r in ledger.rows if r["step"] == "step1")}
    if stage == "cal":
        rep["pinned_calibration"] = {a: list(fit_calibration(np.stack([to_orig(results[a][i.key]["p"], i.order) for i in insts]))) for a in arms}
    (out_dir / f"report_{stage}{suffix}.json").write_text(json.dumps(rj(rep), ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


def check_pinned(choice: dict[str, Any]) -> list[str]:
    """第二步的釘死常數和現況不符就回傳錯誤清單（空 = 通過）。"""
    if PINNED is None:
        return ["PINNED 還是空的：第一步結束時要把免費臂的選擇、校準參數、模板雜湊填進 far_newasset.py"]
    errs = []
    cur = {"template_digest": template_digest(), "model": MODEL, "effort": EFFORT, "prompt_id": PROMPT_ID, "k_weeks": K_WEEKS, "m_set": M_SET, "cap_per_launch": CAP_PER_LAUNCH, "pool_per_launch": POOL_PER_LAUNCH,
           "seeds": [SET_SEED, FOLD_SEED, POOL_SEED, TEST_SEED], "margin": MARGIN, "choice": choice, "design_digest": design_digest()}
    for k, v in cur.items():
        if PINNED.get(k) != v:
            errs.append(f"{k} 與釘死的值不同：{v!r} ≠ {PINNED.get(k)!r}")
    if not PINNED.get("calibration"):
        errs.append("PINNED['calibration'] 是空的：校準池（--stage cal）還沒跑")
    return errs


def run_test(w: World, launches: pd.DataFrame, mock: bool, workers: int, out_dir: Path, choice: dict[str, Any], calib: dict[str, Any] | None) -> dict[str, Any]:
    """第二步的核心：2022 的上市。免費臂用全部 2022 之前的上市訓練（超參數釘死），A、AM 各呼叫一次。結果由呼叫端決定要不要搬到 docs/experiments。"""
    tabs_pre = pre2022_tables(w, launches)
    tabs_te = {l: t for l, t in split_tables(w, launches, (2,)).items() if t["y"].sum() > 0}
    free = free_scores_for(tabs_pre, tabs_te, choice, oof=False)
    S = build_sets(tabs_te, CAP_PER_LAUNCH, TEST_SEED, 1)
    insts = make_instances(w, launches, S, free, choice, SET_SEED, ContextBuilder(w, w.codes, w.desc))
    suffix = "_mock" if mock else ""
    ledger, cache = fa.Ledger(out_dir / f"ledger{suffix}.jsonl"), fa.Cache(out_dir / f"cache{suffix}.jsonl")
    log(f"test：{len(insts)} 題 × {len(ARMS)} 臂；上限 {CAP['step2']:.2f} 美元")
    results = {a: run_arm(insts, a, cache, ledger, "step2", mock, workers) for a in ARMS}
    rep = evaluate(insts, results, calib, choice)
    rep["stage"], rep["sample_sha256"] = "test", sha256_keys([i.key for i in insts])
    rep["cost"] = {"spent_step2": ledger.spent("step2"), "calls": sum(1 for r in ledger.rows if r["step"] == "step2")}
    return rep


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 8：新商品（冷啟動）（docs/far-trans-newasset.md）")
    ap.add_argument("--stage", choices=("plan", "free", "pilot", "cal", "test"), required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.stage == "test" and (not args.confirm_final or args.mock):
        ap.error("--stage test 需要 --confirm-final，且不能搭配 --mock（會讀真實的 2022 標籤）")
    os.environ["LLM_MAX_CONCURRENCY"] = str(args.workers)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "free" and not lightgbm_available():
        ap.error("--stage free 需要 lightgbm（沒有它，冷啟動模型的選擇會悄悄變成 L2，覆蓋 free_val.json）：uv run --with lightgbm python scripts/experiments/far_newasset.py --stage free")
    choice = None
    if args.stage in ("pilot", "cal", "test"):
        choice = (PINNED or {}).get("choice")
        errs = [] if choice else ["PINNED['choice'] 是空的"]
        if choice and (OUT_DIR / "free_val.json").exists() and load_choice() != choice:
            errs.append(f"outputs/far_newasset/free_val.json 的選擇 {load_choice()} 與釘死的 {choice} 不同（是不是沒有 --with lightgbm 重跑了 free？）")
        if choice and choice["model"][0] == "L3" and not lightgbm_available():
            errs.append("冷啟動模型是 L3，需要 lightgbm：uv run --with lightgbm python scripts/experiments/far_newasset.py ...")
        if args.stage == "test":
            errs += check_pinned(choice or {})
        if errs:
            for e in errs:
                print("拒絕：" + e)
            return 2
    w = load_world()
    launches = identify_launches(w)
    if args.stage in ("pilot", "cal", "test"):
        errs = check_pool(w, launches)  # 付費之前先確認 prompt 與釘死的一致
        if errs:
            for e in errs:
                print("拒絕：" + e)
            return 2
    if args.stage == "plan":
        rep = stage_plan(w, launches)
        (OUT_DIR / "plan.json").write_text(json.dumps(rj(rep), ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(rj(rep["summary"]), ensure_ascii=False, indent=1))
        return 0
    if args.stage == "free":
        rep = stage_free(w, launches)
        (OUT_DIR / "free_val.json").write_text(json.dumps(rj(rep), ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(rj({k: rep[k] for k in ("rule_selection", "cold_start_pick", "tau", "validation")}), ensure_ascii=False, indent=1))
        return 0
    try:
        if args.stage in ("pilot", "cal"):
            rep = stage_agent(w, launches, args.stage, args.n, args.mock, args.workers, OUT_DIR, choice)
            print(json.dumps(rj({k: rep[k] for k in ("n", "arms", "chance", "calibration", "cost", "prompt") if k in rep}), ensure_ascii=False, indent=1))
            return 0
        calib = {k: tuple(v) for k, v in PINNED["calibration"].items()}
        rep = run_test(w, launches, False, args.workers, OUT_DIR, choice, calib)
        rep["pinned"] = PINNED
        tmp = OUT_DIR / "far_newasset_test.tmp.json"
        tmp.write_text(json.dumps(rj(rep), ensure_ascii=False, indent=1), encoding="utf-8")
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp), str(OUT_JSON))  # 成功才搬
        log(f"完成：{OUT_JSON}")
        return 0
    except SpendCapReached as exc:
        print(f"花費上限：{exc}")
        return 3
    except fa.CallFailures as exc:
        print(f"呼叫失敗：{exc}")
        return 4


if __name__ == "__main__":
    sys.exit(main())
