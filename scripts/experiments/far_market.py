"""FAR-Trans 階段 6 延伸：市場資訊研究（事先登錄）。問兩件事：
  ① 六步統計模型有沒有真的用到市場資訊（指數特徵、資產自己的價格特徵）？拿掉之後條件聯合對數似然變差多少？（A 臂）
  ② 加上「每位客戶過去在重挫週的反應」這種個人化的市場反應特徵，能不能讓模型更好？（D 臂）
設計與事先登錄：docs/far-market.md。重用訓練做法研究（far_train）的評估機器：折、種子、配對基準快取、配對群 bootstrap、一致性規則；不修改任何既有 far_*.py。

    uv run --with lightgbm --with scikit-learn --with pyarrow --with psutil python scripts/experiments/far_market.py --part smoke --quick
    ... far_market.py --part run --quick --arms D2          # 10% 面板，不是證據；輸出在 outputs/far_market/quick/
    ... far_market.py --part run --registered [--arms A1,A2,A3,D2,D1,A0,DS1]   # 完整資料；登錄文件 commit 之後才能跑
    ... far_market.py --part assemble --registered          # 只讀各臂的報告 → docs/experiments/far_market.json

不打 LLM、不連網、只用 CPU。LightGBM 與 BLAS 執行緒上限 5（import far_train 時設定）。不碰 2022 年與 DH 的擬合（沿用 far_train 的折與遮罩防護）。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402
import far_train as tr  # noqa: E402  （import 時把 LightGBM 與 BLAS 執行緒設成 5）

ROOT = fj.ROOT
OUT_MARKET = ROOT / "outputs" / "far_market"
OUT_FINAL = ROOT / "docs" / "experiments" / "far_market.json"

# ---- 事先登錄的設定（docs/far-market.md）-------------------------------------------------------
FOLDS = tr.FOLDS  # 2020Q1 到 2021Q4 共 8 折（和訓練做法研究相同）
SCREEN_FOLDS, CONFIRM_FOLDS = tr.SCREEN_FOLDS, tr.CONFIRM_FOLDS  # 這個研究不用來篩選：兩半都報，確認折（2021）是主要
SEEDS = tr.SEED_OFFSETS  # 5 個種子偏移，每個臂都對同一個種子的基準配對
LAST_ALLOWED = tr.LAST_ALLOWED  # 2021-12-31
EQ_TOL = tr.EQ_TOL  # 基準重現：和快取的逐列對數機率差 ≤ 1e-6 nats

# 重挫週：idx_ret_1w ≤ 這個數字。= 2018–2019 兩年（104 週，其中 103 週有值）idx_ret_1w 的第 10 百分位，只算一次、寫死。
# 算法：np.percentile(週報酬[週結束日 ≤ 2019-12-31 且非 NaN], 10)（線性內插）→ −0.015283923。2020 年之後的任何資料都沒有參與決定這個數字
# （tests 會用面板重算一次核對；2020 年有 8 週、2021 年有 2 週達到這個門檻）。
SHARP_DROP_THR = -0.015283923
KAPPA_RATE = 5.0  # D：「重挫週的交易率 − 其他週的交易率」往 0 收縮的假想週數
KAPPA_SELL = 3.0  # D：「重挫週的賣出占比」往客戶整體賣出占比收縮的假想交易週數
NARROW_LOSS = 0.001  # A：區間含 0 時，拿掉的損失上界 < 0.1% 才說「沒有用到」
D_MIN_REL = 0.001  # D：成功的點估計門檻 0.1%（A 的「窄」同一個量級；要和指揮者確認）
MIN_SEEDS_SAME = tr.MIN_SEEDS_POSITIVE  # 至少 4／5 個種子同號
MAX_OTHER_FOLDS = tr.MAX_WORSE_FOLDS  # 至多 1 折反向（區間完全在另一側）

STAGES = tr.STAGES  # S2..S6
MARKET_COLS = [fm.BEH.index(c) for c in fp.MARKET_FEATURES]  # jd.beh、p1.panel_beh 的欄位位置
S3_PRICE = ["a_ret1", "a_ret4", "a_ret13", "a_ret26", "a_dd52", "a_vol13"]  # S3 候選列的資產自己的價格特徵（動能 1／4／13／26 週、距 52 週高點、波動）
D_NAMES = ["d_n_drop_wks", "d_react_trade", "d_react_sell_share"]
D1_NAMES = [*D_NAMES, "d_n_drop_wks_x_depth", "d_react_trade_x_depth", "d_react_sell_share_x_depth", "d_drop_now"]

ARM_STAGES: dict[str, tuple[str, ...]] = {  # 每個臂動到的階段（其餘階段直接用快取的基準）
    "A1": STAGES, "A2": ("S3",), "A3": STAGES, "D2": ("S2", "S4", "S6"), "D1": ("S2", "S4", "S6"),
}
ARM_ORDER = ("A1", "A2", "A3", "D2", "D1", "A0", "DS1")
S1_ARM = "A0"  # S1 沒有指數特徵 vs 有
S1_D_ARM = "DS1"  # S1 加 D1 特徵 vs 一般特徵
S1_ARMS = (S1_ARM, S1_D_ARM)
ARM_KIND = {"A1": "A", "A2": "A", "A3": "A", "A0": "A", "D2": "D", "D1": "D", "DS1": "D"}
D_VERSION = "v2"  # D 特徵定義的版本（v2 = 反應週取重挫週的下一週）；放進 D 臂的快取目錄名稱，定義改了就不會讀到舊快取


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 特徵的拿掉（A）：在來源陣列上設成常數 0，離開一定還原。
# 不用「依名稱刪欄」：S6 的欄位順序是 [beh, holding]，名稱清單卻是 [holding, beh]（far_joint 1264–1265），依名稱位置刪會刪錯。
# LightGBM 不會對常數欄分裂，等同拿掉（tests 核對同種子下預測與真的刪掉一欄相同或回報差異）。
# ---------------------------------------------------------------------------------------------


@contextlib.contextmanager
def zero_market(jd: Any, p1: Any) -> Iterator[None]:
    """A1：把三個指數特徵（idx_ret_1w、idx_ret_4w、idx_vol_4w）設成 0。jd.beh 給 S2、S4、S5、S6；p1.panel_beh（另一份陣列）給 S3。"""
    saved = [(a, a[:, MARKET_COLS].copy()) for a in (jd.beh, p1.panel_beh)]
    try:
        for a, _s in saved:
            a[:, MARKET_COLS] = 0.0
        yield
    finally:
        for a, s in saved:
            a[:, MARKET_COLS] = s


@contextlib.contextmanager
def zero_price_s3(p1: Any) -> Iterator[None]:
    """A2：S3 候選列的資產自己的價格特徵（p1.mats 的 a_ret1/4/13/26、a_dd52、a_vol13）設成 0。S5 沒有這類特徵（見文件第 3 節）。"""
    saved = {k: p1.mats[k] for k in S3_PRICE}
    try:
        for k in S3_PRICE:
            p1.mats[k] = np.zeros_like(saved[k])
        yield
    finally:
        for k, v in saved.items():
            p1.mats[k] = v


@contextlib.contextmanager
def patched_f_names(names: list[str]) -> Iterator[None]:
    """D：tab_arm 把 tr.F_NAMES 當作 F 槽的欄位名稱；範圍內換成 D 的名稱，離開一定還原。"""
    orig = tr.F_NAMES
    tr.F_NAMES = list(names)
    try:
        yield
    finally:
        tr.F_NAMES = orig


@contextlib.contextmanager
def arm_scope(arm: str, jd: Any, p1: Any) -> Iterator[None]:
    with contextlib.ExitStack() as es:
        if arm in ("A1", "A3"):
            es.enter_context(zero_market(jd, p1))
        if arm in ("A2", "A3"):
            es.enter_context(zero_price_s3(p1))
        if arm == "D2":
            es.enter_context(patched_f_names(D_NAMES))
        if arm == "D1":
            es.enter_context(patched_f_names(D1_NAMES))
        yield


# ---------------------------------------------------------------------------------------------
# D 特徵：客戶過去在重挫週的反應。第 t 週的特徵只用第 s < t 週（嚴格早於 t）。
# ---------------------------------------------------------------------------------------------


def excl_cumsum(x: np.ndarray) -> np.ndarray:
    """(客戶, 週) → [:, t] = Σ_{s<t} x[:, s]（嚴格早於 t，不含 t）。"""
    c = np.cumsum(x, axis=1, dtype=np.int32)
    out = np.zeros_like(c)
    out[:, 1:] = c[:, :-1]
    return out


def reaction_features(trade: np.ndarray, sell: np.ndarray, lived: np.ndarray, drop: np.ndarray, kappa_rate: float = KAPPA_RATE, kappa_sell: float = KAPPA_SELL) -> np.ndarray:
    """回傳 (客戶, 週, 3) float32。模型在原點週 t 預測第 t + 1 週，當週的市場項是第 t 週的指數報酬，所以「對重挫週的反應」量在重挫週的**下一週**：
    重挫週 s 的反應週是 s + 1。一組（s, s + 1）在原點週 t 可用，若且唯若 s + 1 ≤ t（反應週已經發生；第 t + 1 週以後的任何東西都不用）。
    組的條件：客戶在 s 與 s + 1 兩週都已「當客戶」（lived）。drop[s] 決定這一組是「重挫週後」還是「其他週後」（s ≥ t 的 drop 不用）。
    0 = d_n_drop_wks：可用的（重挫週, 反應週）組數 n_d；
    1 = d_react_trade：反應週有交易的比率，「重挫週後」減「其他週後」，往 0 收縮：(k_d − n_d·k_o/n_o) ÷ (n_d + κ)；n_d 或 n_o 為 0 → 0；
        （等價於把重挫週後的交易率往「自己其他週後的交易率」收縮 κ 個假想週，再減去其他週後的交易率）
    2 = d_react_sell_share：重挫週後的反應週中，「有交易的週」裡「有賣出的週」的占比，往客戶整體（所有可用組的反應週）的賣出占比收縮 κ_s 個假想交易週：
        (ks_d + κ_s·p_all) ÷ (k_d + κ_s)；客戶還沒有任何交易的反應週 → NaN。
    trade、sell、lived：(客戶, 週) 布林（lived = 客戶已經有面板列、且週結束日不晚於 2021-12-31）；drop：(週,) 布林。
    第 t 週的特徵只讀 trade／sell／lived 的第 0 到 t 週與 drop 的第 0 到 t − 1 週：改第 t + 1 週以後不會動它；改第 t 週可能會動它（第 t 週可能是反應週）。"""
    L = np.asarray(lived, bool)

    def nxt(a: np.ndarray) -> np.ndarray:  # [:, s] = 第 s + 1 週（最後一週沒有下一週 = False）
        a = np.asarray(a, bool)
        return np.concatenate([a[:, 1:], np.zeros((a.shape[0], 1), bool)], axis=1)
    P = L & nxt(L)  # 組（s, s + 1）有效：兩週都已當客戶
    T = nxt(trade) & P  # 反應週有交易
    Sx = nxt(sell) & T  # 反應週有賣出
    dr = np.asarray(drop, bool)[None, :]
    Pd, Po = P & dr, P & ~dr
    n_d, n_o = excl_cumsum(Pd).astype(np.float64), excl_cumsum(Po).astype(np.float64)  # [:, t] = Σ_{s ≤ t − 1}，即反應週 s + 1 ≤ t
    k_d, k_o = excl_cumsum(Pd & T).astype(np.float64), excl_cumsum(Po & T).astype(np.float64)
    ks_d = excl_cumsum(Pd & Sx).astype(np.float64)
    kt_all, ks_all = excl_cumsum(T).astype(np.float64), excl_cumsum(Sx).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where((n_d > 0) & (n_o > 0), (k_d - n_d * (k_o / n_o)) / (n_d + kappa_rate), 0.0)
        p_all = ks_all / kt_all
        f2 = np.where(kt_all > 0, (ks_d + kappa_sell * p_all) / (k_d + kappa_sell), np.nan)
    return np.stack([n_d, f1, f2], axis=-1).astype(np.float32)


def week_idx_ret(jd: Any) -> np.ndarray:
    """(週,) 市場指數的週報酬 idx_ret_1w（面板每週一個值；沒有 = NaN）。"""
    idx = np.full(jd.W, np.nan)
    g = jd.panel[["week", "idx_ret_1w"]].groupby("week")["idx_ret_1w"].first()
    idx[g.index.to_numpy().astype(np.int64)] = g.to_numpy(np.float64)
    return idx


def drop_array(jd: Any, thr: float = SHARP_DROP_THR) -> np.ndarray:
    """(週,) 是不是重挫週：idx_ret_1w ≤ 固定門檻（NaN 不算）。"""
    idx = week_idx_ret(jd)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(idx), False, idx <= thr)


def week_end_array(jd: Any) -> pd.DatetimeIndex:
    return fp.week_end(np.arange(jd.W), jd.cfg.start)


def lived_matrix(jd: Any) -> np.ndarray:
    """(客戶, 週)：客戶已有面板列（週 ≥ 進入週）、且該週的週日不晚於 2021-12-31。2022 年的週一律不算（防偷看）。"""
    ok_week = np.asarray(week_end_array(jd) <= LAST_ALLOWED)
    return (np.arange(jd.W)[None, :] >= jd.ctx.entry[:, None]) & ok_week[None, :]


class DFeatures:
    """D 臂的特徵來源：由（客戶, 週）的買進／賣出金額矩陣（FeatureStore.hist）、客戶進入週、固定門檻的重挫旗標建出。"""

    def __init__(self, jd: Any, hist: Any, thr: float = SHARP_DROP_THR):
        idx = week_idx_ret(jd)
        self.drop = drop_array(jd, thr)
        self.depth = np.where(np.isnan(idx), 0.0, np.maximum(0.0, -idx))
        self.F = reaction_features(hist.B > 0, hist.S > 0, lived_matrix(jd), self.drop)

    def matrix(self, cid: np.ndarray, week: np.ndarray, d1: bool) -> np.ndarray:
        f = self.F[np.asarray(cid, np.int64), np.asarray(week, np.int64)]
        if not d1:
            return f
        dep = self.depth[np.asarray(week, np.int64)].astype(np.float32)[:, None]
        flag = self.drop[np.asarray(week, np.int64)].astype(np.float32)[:, None]
        return np.hstack([f, f * dep, flag]).astype(np.float32)


class DStore(tr.FeatureStore):
    """FeatureStore：F 槽（f_feats）換成 D 特徵；S2、S4、S6 走 tab_arm 的 F 槽（和槓桿 F 相同的接法）。S3、S5 沒有接。"""

    def __init__(self, jd: Any, p1: Any, dfeat: DFeatures, d1: bool):
        super().__init__(jd, p1)
        self.dfeat, self.d1 = dfeat, d1

    def f_feats(self, rows: np.ndarray) -> np.ndarray:
        return self.dfeat.matrix(self.jd.cid[rows], self.jd.week[rows], self.d1)


# ---------------------------------------------------------------------------------------------
# 判定（事先登錄，文件第 6 節）
# ---------------------------------------------------------------------------------------------


def consistency(rel: dict[str, Any], per_seed: list[dict[str, Any]], per_fold: list[dict[str, Any]]) -> dict[str, Any]:
    """對稱版的一致性規則：合併區間排除 0（方向 = 區間所在的一側）、至少 4／5 個種子點估計同號、至多 1 折「區間完全在另一側」。
    rel = (基準 − 臂) ÷ 基準：負 = 臂（拿掉特徵）較差。"""
    lo, hi = rel.get("lo"), rel.get("hi")
    direction = -1 if (hi is not None and hi < 0) else (1 if (lo is not None and lo > 0) else 0)
    vals = [r["value"] for r in per_seed if r.get("value") is not None]
    same = int(sum((v < 0) if direction < 0 else (v > 0) for v in vals)) if direction else 0
    if direction < 0:
        other = int(sum(r.get("lo") is not None and r["lo"] > 0 for r in per_fold))
    elif direction > 0:
        other = int(sum(r.get("hi") is not None and r["hi"] < 0 for r in per_fold))
    else:
        other = 0
    return {"direction": direction, "seeds_same_sign": same, "seeds_of": len(vals), "folds_other_way": other,
            "ok": bool(direction != 0 and same >= MIN_SEEDS_SAME and other <= MAX_OTHER_FOLDS)}


def a_reading(rel: dict[str, Any], per_seed: list[dict[str, Any]], per_fold: list[dict[str, Any]]) -> dict[str, Any]:
    """A 臂（拿掉特徵）的讀法。顯著變差（一致）→ 有用到，貢獻 = 拿掉後 NLL 相對增加；區間含 0 → 無法判定，且只有拿掉的損失上界（−下界）< 0.1% 才說沒有用到；顯著變好 → 拿掉較好。"""
    c = consistency(rel, per_seed, per_fold)
    lo, hi, v = rel.get("lo"), rel.get("hi"), rel.get("value")
    out: dict[str, Any] = {"consistency": c, "value": v, "lo": lo, "hi": hi}
    if c["ok"] and c["direction"] < 0:
        out.update(reading="有用到", contribution_rel=-v)
    elif c["ok"] and c["direction"] > 0:
        out.update(reading="拿掉較好", contribution_rel=-v)
    elif lo is not None and hi is not None and lo <= 0 <= hi and -lo < NARROW_LOSS:
        out.update(reading="沒有用到（區間窄）", contribution_rel=-v, loss_upper_bound=-lo, gain_upper_bound=hi)  # 拿掉可能「變好」的上界也一併留下，讀者自己看區間有多寬
    else:
        out.update(reading="無法判定", contribution_rel=-v if v is not None else None)
    return out


def d_verdict(rel: dict[str, Any], per_seed: list[dict[str, Any]], per_fold: list[dict[str, Any]], threshold: float = D_MIN_REL) -> dict[str, Any]:
    """D 臂（加特徵）的判定，只用四個詞：成功（下界 > 0、一致、點估計 ≥ 門檻）、未達門檻（下界 > 0、一致、點估計 < 門檻）、較差（上界 < 0、一致）、無法判定（其餘）。"""
    c = consistency(rel, per_seed, per_fold)
    v = rel.get("value")
    if c["ok"] and c["direction"] > 0:
        word = "成功" if v >= threshold else "未達門檻"
    elif c["ok"] and c["direction"] < 0:
        word = "較差"
    else:
        word = "無法判定"
    return {"verdict": word, "consistency": c, "value": v, "lo": rel.get("lo"), "hi": rel.get("hi"), "threshold": threshold}


def reading_for(arm: str, rel: dict[str, Any], per_seed: list[dict[str, Any]], per_fold: list[dict[str, Any]]) -> dict[str, Any]:
    return a_reading(rel, per_seed, per_fold) if ARM_KIND[arm] == "A" else d_verdict(rel, per_seed, per_fold)


# ---------------------------------------------------------------------------------------------
# 路徑、折、基準（唯讀）
# ---------------------------------------------------------------------------------------------


@dataclass
class MEnv:
    jd: Any
    p1: Any
    fs: tr.FeatureStore
    base_paths: tr.Paths  # outputs/far_train[/quick]：只讀（階段 A 的基準快取）
    mpaths: tr.Paths  # outputs/far_market[/quick]
    reps: int
    quick: bool
    d_stores: dict[str, DStore] | None = None
    _dfeat: DFeatures | None = None

    def arm_paths(self, arm: str) -> tr.Paths:
        name = f"{arm}-{D_VERSION}" if arm in ("D1", "D2") else arm
        return tr.sub_paths(self.mpaths, str(Path("arms") / name))  # 每個臂各自的快取與模型目錄（不和基準或別的臂共用檔名；D 臂帶特徵定義的版本）

    def store(self, arm: str) -> tr.FeatureStore:
        if arm not in ("D1", "D2"):
            return self.fs
        if self.d_stores is None:
            self.d_stores = {}
        if arm not in self.d_stores:
            if self._dfeat is None:
                self._dfeat = DFeatures(self.jd, self.fs.hist)
            self.d_stores[arm] = DStore(self.jd, self.p1, self._dfeat, d1=(arm == "D1"))
        return self.d_stores[arm]


def make_paths(quick: bool) -> tuple[tr.Paths, tr.Paths]:
    return tr.Paths(quick), tr.Paths(quick, OUT_MARKET)


def load_fold(env: MEnv, q: str) -> tuple[tr.FoldCtx, dict[str, np.ndarray]]:
    """唯讀：BASE.npz 來自 far_train 的快取（缺了就丟錯，不重算、不寫進 outputs/far_train）；折的脈絡用 far_train 的 make_fold（防 2022 與 DH）。"""
    p = tr.base_path(env.base_paths, q)
    if not p.exists():
        raise FileNotFoundError(f"缺少基準快取 {p}（先跑完 far_train 階段 A）")
    stock, binfo = tr.load_npz(p)
    fc = tr.make_fold(env.jd, q, tr.selected_models(binfo["selected"]))
    if not np.array_equal(fc.rows, stock["rows"]):
        raise AssertionError("BASE 快取的評估列與目前的折不一致（面板變了？）")
    return fc, stock


def base_stage_lp(env: MEnv, q: str, stage: str, k: int) -> np.ndarray:
    """基準@種子 k 的某階段（far_train 的快取，唯讀；缺了就丟錯）。"""
    p = tr.stage_path(env.base_paths, q, stage, tr.Spec(seeds=(k,)))
    if not p.exists():
        raise FileNotFoundError(f"缺少種子基準快取 {p}")
    return tr.load_npz(p)[0]["lp"]


def baseline_lps(env: MEnv, q: str, k: int) -> dict[str, np.ndarray]:
    return {s: base_stage_lp(env, q, s, k) for s in STAGES}


def arm_spec(arm: str, k: int) -> tr.Spec:
    return tr.Spec(seeds=(k,), feat_f=(arm in ("D1", "D2")))


def arm_lps(env: MEnv, fc: tr.FoldCtx, arm: str, k: int, check_idle: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """種子 k 的臂：動到的階段用臂自己的管線（far_train 的 get_stage，在臂的範圍內、臂自己的快取目錄），其餘階段直接用基準@種子 k 的快取陣列。"""
    paths = env.arm_paths(arm)
    base = baseline_lps(env, fc.q, k)
    out: dict[str, np.ndarray] = {}
    infos: dict[str, Any] = {}
    stages = STAGES if arm == "NULL" else ARM_STAGES[arm]
    with arm_scope(arm, env.jd, env.p1):
        for s in STAGES:
            if s not in stages:
                out[s] = base[s]
                continue
            t0 = time.time()
            arr, info = tr.get_stage(env.jd, env.p1, fc, env.store(arm), paths, s, arm_spec(arm, k))
            out[s] = arr["lp"]
            infos[s] = info
            log(f"{arm} {fc.q} 種子 {k} {s}：{info.get('seconds')} 秒（本次 {time.time() - t0:.0f} 秒）")
            if check_idle and arm != "NULL":
                d = np.nanmax(np.abs(arr["lp"] - base[s])) if np.isfinite(arr["lp"] - base[s]).any() else 0.0
                if not d > 1e-9:
                    raise AssertionError(f"{arm}@種子{k} 在 {fc.q} {s} 空轉（和基準逐列相同）")
    return out, infos


# ---------------------------------------------------------------------------------------------
# 比較與報告
# ---------------------------------------------------------------------------------------------


def subset_pair(pair: dict[str, np.ndarray], m: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[..., m] for k, v in pair.items()}


def drop_mask(week: np.ndarray, drop: np.ndarray) -> np.ndarray:
    """列的原點週是不是重挫週（固定門檻）。"""
    return np.asarray(drop)[np.asarray(week, np.int64)]


def split_report(pair: dict[str, np.ndarray], drop: np.ndarray, reps: int) -> dict[str, Any]:
    """描述性的次要分析：重挫週 vs 其他週的列（原點週依固定門檻），各自的聯合相對改善與列數；不下判定。"""
    m = drop_mask(pair["week"], drop)
    out: dict[str, Any] = {"definition": "列的原點週 idx_ret_1w ≤ 固定門檻 = 重挫週；描述性，不下判定", "n_drop_weeks": int(len(np.unique(pair["week"][m])))}
    for name, mk in (("drop_weeks", m), ("other_weeks", ~m)):
        if mk.sum() == 0:
            out[name] = {"rows": 0}
            continue
        c = tr.compare(pair["cluster"][mk], pair["base"][mk], pair["arm"][mk], reps)
        out[name] = {"rows": int(mk.sum()), **c.d()}
    return out


def half_report(arm: str, pairs: list[dict[str, np.ndarray]], folds: tuple[str, ...], reps: int, drop: np.ndarray, with_stages: bool = True) -> dict[str, Any]:
    pooled = tr.pool_pairs(pairs)
    boot = fm.Boot(pooled["cluster"], reps)
    cp = tr.compare_pair(pooled, reps, stages=tr.STAGES if with_stages else (), boot=boot)
    per_fold = {q: tr.fold_rel_row(pr, reps) for q, pr in zip(folds, pairs)}
    rep: dict[str, Any] = {"folds": list(folds), "pooled": tr.strip_est(cp), "per_fold": per_fold}
    rel = rep["pooled"]["joint"]["rel"]
    rep["reading"] = reading_for(arm, rel, rep["pooled"]["per_seed"], list(per_fold.values()))
    rep["drop_split"] = split_report(pooled, drop, reps)
    return rep


def arm_report(arm: str, pairs: list[dict[str, np.ndarray]], folds: tuple[str, ...], reps: int, drop: np.ndarray, extra: dict[str, Any]) -> dict[str, Any]:
    rep: dict[str, Any] = {"arm": arm, "kind": ARM_KIND[arm], "stages_changed": list(ARM_STAGES.get(arm, ("S1",))), **extra}
    for name, qs in (("confirm", CONFIRM_FOLDS), ("screen", SCREEN_FOLDS)):
        sel = [(q, p) for q, p in zip(folds, pairs) if q in qs]
        if sel:
            rep[name] = half_report(arm, [p for _q, p in sel], tuple(q for q, _p in sel), reps, drop, with_stages=(arm not in S1_ARMS))
    allp = tr.pool_pairs(pairs)  # 8 折合併：描述性，只給聯合與重挫週分割（重挫週在 2020 年有 8 週，比確認折的 2 週有力）
    rep["all_folds_descriptive"] = {"joint": tr.compare(allp["cluster"], allp["base"], allp["arm"], reps).d(), "drop_split": split_report(allp, drop, reps)}
    return rep


# ---------------------------------------------------------------------------------------------
# 臂的執行
# ---------------------------------------------------------------------------------------------


def arm_info_summary(env: MEnv, arm: str, folds: tuple[str, ...]) -> dict[str, Any]:
    """每個階段的秒數、L2／L3 選擇翻轉、被設定截斷（溫度貼邊、棵數撞上限）；只讀臂的快取 info。"""
    paths = env.arm_paths(arm)
    sec: dict[str, float] = {}
    flips: list[str] = []
    censored: dict[str, list[str]] = {}
    nfeat: dict[str, int] = {}
    for q in folds:
        for k in SEEDS:
            for s in ARM_STAGES[arm]:
                info = tr.load_npz(tr.stage_path(paths, q, s, arm_spec(arm, k)))[1]
                sec[s] = round(sec.get(s, 0.0) + float(info.get("seconds") or 0.0), 1)
                if s in ("S2", "S4", "S6") and info.get("would_select") not in (None, info.get("locked_model")):
                    flips.append(f"{q}:{s}:seed{k}")
                for f in tr.censor_flags(s, info):
                    censored.setdefault(f, []).append(f"{q}:{s}:seed{k}")
                if info.get("n_features") is not None:
                    nfeat[s] = int(info["n_features"])
    return {"seconds_by_stage": sec, "l2_l3_would_flip": flips, "censored_by_fixed_settings": censored, "n_features_tab_stages": nfeat}


def run_stage_arm(env: MEnv, arm: str, folds: tuple[str, ...]) -> dict[str, Any]:
    t0 = time.time()
    pairs = []
    for q in folds:
        fc, stock = load_fold(env, q)
        base_list = [baseline_lps(env, q, k) for k in SEEDS]
        arm_list = [arm_lps(env, fc, arm, k)[0] for k in SEEDS]
        pairs.append(tr.make_pair(stock, base_list, arm_list))
        log(f"[{arm}] {q} 完成（累計 {time.time() - t0:.0f} 秒）")
    t_train = time.time() - t0
    rep = arm_report(arm, pairs, folds, env.reps, drop_array(env.jd), {"seed_offsets": list(SEEDS), "train_seconds": round(t_train, 1)})
    rep.update(arm_info_summary(env, arm, folds))
    rep["total_seconds"] = round(time.time() - t0, 1)
    return rep


# ---- S1「下週有沒有交易」：A0（有／沒有指數特徵）與 DS1（一般特徵／加 D1 特徵）共用同一份「一般特徵」基準，只訓練一次 ----

S1_VARIANTS = ("normal", "no_market", "d1")  # 一般特徵（= fm.BEH）、拿掉三個指數特徵、一般特徵加 D1 的七欄


def s1_cache_path(env: MEnv, q: str, variant: str, k: int) -> Path:
    """三種變體共用的快取目錄 arms/S1：A0 與 DS1 的「一般特徵」基準是同一個檔案。"""
    return tr.sub_paths(env.mpaths, str(Path("arms") / "S1")).cache / q / f"S1__{variant}_seed-{k}.npz"


def s1_matrix(env: MEnv, rows: np.ndarray, variant: str) -> np.ndarray:
    """S1 的特徵矩陣。no_market 的零欄在 zero_market 範圍內（呼叫端負責）；d1 = jd.beh 後面接 D1 的七欄（第 t 週的列只用反應週 s + 1 ≤ t 的組）。"""
    jd = env.jd
    if variant != "d1":
        return jd.beh[rows]
    return np.hstack([jd.beh[rows], env.store("D1").dfeat.matrix(jd.cid[rows], jd.week[rows], True)])


def s1_nll(env: MEnv, fc: tr.FoldCtx, variant: str, k: int) -> dict[str, np.ndarray]:
    """S1 的逐列負對數似然（評估列 = 測試季、非 DH、全部列）。遮罩與折相同；GBM 用 far_train 的 train_one（二元、預設設定）；等滲校準用校準季。"""
    if variant not in S1_VARIANTS:
        raise KeyError(variant)
    jd, per = env.jd, fc.per
    path = s1_cache_path(env, fc.q, variant, k)
    if path.exists():
        return tr.load_npz(path)[0]
    t0 = time.time()
    scope = zero_market(jd, env.p1) if variant == "no_market" else contextlib.nullcontext()
    names = list(fm.BEH) + (list(D1_NAMES) if variant == "d1" else [])
    with scope:
        tr_i, va_i, ev_i = np.flatnonzero(per.train), np.flatnonzero(per.cal), np.flatnonzero(per.ev)
        y = jd.y_trade
        r = tr.train_one("binary", tr.Data(s1_matrix(env, tr_i, variant), y[tr_i], s1_matrix(env, va_i, variant), y[va_i], names), fm.SEED + k)
        b, it = r["orig"]
        idx = np.union1d(va_i, ev_i)
        raw = np.full(jd.n, np.nan)
        raw[idx] = fl.chunked_predict(lambda ix: b.predict(s1_matrix(env, ix, variant), num_iteration=it), idx)
    p = fl.calibrate_eval(raw, y, jd.week, per.cal, per.ev, False)
    nll = -fj.s1_lp(p, y[ev_i])
    arrays = {"nll": nll, "rows": ev_i, "cluster": jd.cluster[ev_i], "week": jd.week[ev_i]}
    tr.save_npz(path, arrays, {"rounds": int(it), "seconds": round(time.time() - t0, 1), "variant": variant, "seed": k, "n_train": int(len(tr_i)), "n_features": len(names)})
    log(f"S1 {fc.q} 種子 {k} 變體 {variant}：{time.time() - t0:.0f} 秒，{it} 棵")
    return arrays


def run_s1_arm(env: MEnv, arm: str, folds: tuple[str, ...]) -> dict[str, Any]:
    """A0：基準 = 一般特徵、臂 = 拿掉三個指數特徵；DS1：基準 = 一般特徵、臂 = 加 D1。一般特徵的基準兩個臂共用（快取）。"""
    t0 = time.time()
    other = {S1_ARM: "no_market", S1_D_ARM: "d1"}[arm]
    pairs = []
    for q in folds:
        per = ft.period_fold_tune(env.jd, q)
        tr.assert_phase_ab(per, env.jd)
        fc = tr.make_ctx(env.jd, per, q, {}, lambda p: tr.assert_phase_ab(p, env.jd))
        w = [s1_nll(env, fc, "normal", k) for k in SEEDS]
        wo = [s1_nll(env, fc, other, k) for k in SEEDS]
        bk, ak = np.stack([x["nll"] for x in w]), np.stack([x["nll"] for x in wo])
        pairs.append({"cluster": w[0]["cluster"], "week": w[0]["week"], "base": bk.mean(0), "arm": ak.mean(0), "base_k": bk, "arm_k": ak, "ref_base0": bk[0]})
    what = "臂 = 拿掉三個指數特徵" if arm == S1_ARM else "臂 = 加 D1 的七個特徵（和 D1 臂同一組定義）"
    rep = arm_report(arm, pairs, folds, env.reps, drop_array(env.jd),
                     {"definition": f"S1「下週有沒有交易」的二元 NLL（測試季全部列、非 DH）；基準 = 一般特徵（fm.BEH）、{what}；兩邊都在這個研究裡訓練（沒有快取的基準；A0 與 DS1 共用一般特徵的基準）",
                      "seed_offsets": list(SEEDS)})
    rep["total_seconds"] = round(time.time() - t0, 1)
    return rep


def anchor_check(env: MEnv, folds: tuple[str, ...]) -> dict[str, Any]:
    """基準重現：不動任何特徵的 NULL 臂（種子 0、S2–S6）和 far_train 快取的逐列對數機率比較；> EQ_TOL 就停。"""
    out: dict[str, Any] = {"tolerance_nats": EQ_TOL, "folds": {}}
    ok = True
    for q in folds:
        fc, _stock = load_fold(env, q)
        lps, _ = arm_lps(env, fc, "NULL", 0, check_idle=False)
        base = baseline_lps(env, q, 0)
        row = {}
        for s in STAGES:
            d = np.abs(lps[s] - base[s])
            same_nan = bool(np.array_equal(np.isnan(lps[s]), np.isnan(base[s])))
            mx = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
            row[s] = {"max_abs_diff": mx, "nan_pattern_equal": same_nan}
            ok &= bool(same_nan and mx <= EQ_TOL)
        out["folds"][q] = row
    out["all_within_tol"] = ok
    if not ok:
        raise AssertionError(f"NULL 臂與 far_train 的基準快取不一致，停：{out}")
    return out


# ---------------------------------------------------------------------------------------------
# 輸出
# ---------------------------------------------------------------------------------------------


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_MARKET / (path.name + ".tmp")
    fj.write(tmp, obj)
    shutil.move(str(tmp), str(path))


def report_path(env_or_paths: Any, name: str) -> Path:
    return env_or_paths.root / "reports" / f"{name}.json"


def design_section() -> dict[str, Any]:
    return {"folds": list(FOLDS), "screen_folds": list(SCREEN_FOLDS), "confirm_folds": list(CONFIRM_FOLDS), "seed_offsets": list(SEEDS), "sharp_drop_threshold": SHARP_DROP_THR,
            "kappa_rate": KAPPA_RATE, "kappa_sell": KAPPA_SELL, "narrow_loss": NARROW_LOSS, "d_min_rel": D_MIN_REL, "min_seeds_same_sign": MIN_SEEDS_SAME, "max_folds_other_way": MAX_OTHER_FOLDS,
            "market_features": list(fp.MARKET_FEATURES), "s3_price_features": S3_PRICE, "d_names": D_NAMES, "d1_names": D1_NAMES, "arm_stages": {k: list(v) for k, v in ARM_STAGES.items()},
            "no_2022_no_dh_fitting": "沿用 far_train 的折與遮罩防護（assert_phase_ab）；D 特徵只讀週結束日 ≤ 2021-12-31 的週；CPU only；不呼叫 LLM"}


def part_run(env: MEnv, arms: list[str], folds: tuple[str, ...], registered: bool) -> None:
    anchor_folds = tuple(q for q in folds if q in (("2020Q4", "2021Q4") if env.quick else ("2020Q1", "2021Q4")))
    ap = report_path(env.mpaths, "anchor")
    if not ap.exists():
        write_json(ap, {"anchor": anchor_check(env, anchor_folds or folds[:1]), "registered": registered})
    for arm in arms:
        t0 = time.time()
        rep = run_s1_arm(env, arm, folds) if arm in S1_ARMS else run_stage_arm(env, arm, folds)
        rep["registered"] = registered
        rep["quick"] = env.quick
        write_json(report_path(env.mpaths, arm), rep)
        c = rep.get("confirm", {})
        log(f"[{arm}] 完成 {time.time() - t0:.0f} 秒；確認折 {c.get('pooled', {}).get('joint', {}).get('rel')}；{c.get('reading', {}).get('reading') or c.get('reading', {}).get('verdict')}")


def part_assemble(env_paths: tr.Paths, quick: bool, registered: bool, arms: list[str]) -> dict[str, Any]:
    reps: dict[str, Any] = {}
    for a in arms:
        p = report_path(env_paths, a)
        if not p.exists():
            log(f"沒有 {a} 的報告，略過")
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if not quick and not r.get("registered"):
            raise AssertionError(f"{a} 的報告不是 --registered 的完整資料執行，不能寫進 docs/experiments/far_market.json")
        reps[a] = r
    anchor_p = report_path(env_paths, "anchor")
    res = {"design": design_section(), "anchor": json.loads(anchor_p.read_text(encoding="utf-8")).get("anchor") if anchor_p.exists() else None, "arms": reps, "quick": quick}
    dest = (env_paths.root / "far_market.json") if quick else OUT_FINAL
    write_json(dest, res)
    log(f"組裝完成：{dest}")
    return res


# ---------------------------------------------------------------------------------------------
# 冒煙（--quick；不是證據）
# ---------------------------------------------------------------------------------------------


def leak_check_real(env: MEnv, n_rows: int = 3000) -> dict[str, Any]:
    """真資料上的防偷看：把第 t + 1 週以後的 B、S 全改掉、第 t 週以後的 drop 也改掉，第 t 週的 D 特徵逐位不變（隨機抽一批 (客戶, 週)）。"""
    jd = env.jd
    hist = env.fs.hist
    df = DFeatures(jd, hist)
    lived = lived_matrix(jd)
    rng = np.random.default_rng(0)
    rows = rng.choice(jd.n, min(n_rows, jd.n), replace=False)
    ok = True
    for r in rows:
        c, t = int(jd.cid[r]), int(jd.week[r])
        B2, S2 = hist.B[c:c + 1].copy(), hist.S[c:c + 1].copy()
        B2[:, t + 1:] = rng.random(B2[:, t + 1:].shape) * (rng.random(B2[:, t + 1:].shape) < 0.5)
        S2[:, t + 1:] = rng.random(S2[:, t + 1:].shape) * (rng.random(S2[:, t + 1:].shape) < 0.5)
        drop2 = df.drop.copy()
        drop2[t:] = ~drop2[t:]
        f2 = reaction_features(B2 > 0, S2 > 0, lived[c:c + 1], drop2)[0, t]
        ok &= bool(np.array_equal(f2, df.F[c, t], equal_nan=True))
    return {"rows_checked": int(len(rows)), "future_perturbation_leaves_features_unchanged": bool(ok)}


def part_smoke(env: MEnv, folds: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"note": "10% 面板的冒煙，不是證據；不報任何臂的差", "folds": {}}
    t_all = time.time()
    out["anchor_null_arm_vs_far_train_cache"] = anchor_check(env, folds)
    out["leak_check_real_data"] = leak_check_real(env)
    df = env.store("D2").dfeat
    yrs = np.asarray(week_end_array(env.jd).year)
    out["d_features"] = {"threshold": SHARP_DROP_THR, "n_drop_weeks_by_year": {int(y): int(df.drop[yrs == y].sum()) for y in (2018, 2019, 2020, 2021, 2022)},
                         "finite_fraction": [round(float(np.isfinite(df.F[..., j]).mean()), 4) for j in range(3)]}
    for q in folds:
        fc, stock = load_fold(env, q)
        base0 = baseline_lps(env, q, 0)
        row: dict[str, Any] = {}
        for arm in ("A1", "A2", "A3", "D2", "D1"):
            t0 = time.time()
            lps, infos = arm_lps(env, fc, arm, 0)
            row[arm] = {"stages_run": list(infos), "unchanged_stages_are_cached_arrays": all(lps[s] is base0[s] or np.array_equal(lps[s], base0[s], equal_nan=True) for s in STAGES if s not in ARM_STAGES[arm]),
                        "max_abs_diff_in_changed_stages": {s: float(np.nanmax(np.abs(lps[s] - base0[s]))) for s in ARM_STAGES[arm]},
                        "n_features_tab_stages": {s: infos[s].get("n_features") for s in infos if s in ("S2", "S4", "S6")}, "seconds": round(time.time() - t0, 1)}
        out["folds"][q] = row
    # A0：一折、種子 0；和 far_joint.s1_stage 的模型層機率核對（同一個 GBM 種子與校準）
    q0 = folds[-1]
    fc0, _ = load_fold(env, q0)
    t0 = time.time()
    a = s1_nll(env, fc0, "normal", 0)
    b = s1_nll(env, fc0, "no_market", 0)
    c = s1_nll(env, fc0, "d1", 0)
    check: dict[str, Any] = {"fold": q0, "rows": int(len(a["nll"])), "all_finite": bool(all(np.isfinite(x["nll"]).all() for x in (a, b, c))), "same_rows": bool(np.array_equal(a["rows"], c["rows"]) and np.array_equal(a["rows"], b["rows"])),
                             "d1_matrix_columns": int(s1_matrix(env, a["rows"][:5], "d1").shape[1]), "baseline_shared_cache_file": str(s1_cache_path(env, q0, "normal", 0).name), "seconds_three_variants": round(time.time() - t0, 1)}
    try:
        import types

        r1 = fj.s1_stage(env.jd, fc0.per, types.SimpleNamespace(name=f"fold_{q0}"))
        pm = r1["P"]["model"][a["rows"]]
        ref_nll = -fj.s1_lp(pm, env.jd.y_trade[a["rows"]])
        check["max_abs_diff_vs_fj_s1_stage_nll"] = float(np.nanmax(np.abs(ref_nll - a["nll"])))
    except Exception as e:  # noqa: BLE001  這個核對是額外的；失敗只記錄原因，不當成流程失敗
        check["fj_s1_stage_check"] = f"未完成：{type(e).__name__}: {e}"
    out["S1_A0_DS1"] = check
    out["seconds"] = round(time.time() - t_all, 1)
    write_json(env.mpaths.root / "smoke.json", out)
    return out


# ---------------------------------------------------------------------------------------------
# 命令列
# ---------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FAR-Trans 市場資訊研究（docs/far-market.md）")
    ap.add_argument("--part", required=True, choices=("smoke", "run", "assemble"))
    ap.add_argument("--quick", action="store_true", help="10%% 面板、bootstrap 200 次；輸出在 outputs/far_market/quick/，不是證據")
    ap.add_argument("--arms", default=None, help="逗號分隔：A1,A2,A3,D2,D1,A0,DS1（預設全部）")
    ap.add_argument("--folds", default=None, help="逗號分隔的測試季（必須在 2020Q1–2021Q4）")
    ap.add_argument("--registered", action="store_true", help="完整資料的臂：登錄文件 commit 之後才能跑")
    ap.add_argument("--reps", type=int, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.part == "smoke" and not args.quick:
        ap.error("--part smoke 只能搭配 --quick（完整資料的臂要 --part run --registered）")
    if args.part == "run" and not args.quick and not args.registered:
        ap.error("--part run 在完整資料上：登錄文件 commit 之後加 --registered")
    if args.part == "assemble" and not args.quick and not args.registered:
        ap.error("--part assemble 要寫 docs/experiments/far_market.json：只有完整資料的 --registered 執行才能組裝（--quick 另寫到 outputs/far_market/quick/）")
    arms = [a for a in args.arms.split(",") if a] if args.arms else list(ARM_ORDER)
    for a in arms:
        if a not in ARM_ORDER:
            ap.error(f"不認得的臂：{a}（可用：{','.join(ARM_ORDER)}）")
    folds = tuple(f for f in args.folds.split(",") if f) if args.folds else (("2020Q4", "2021Q4") if args.quick else FOLDS)
    for q in folds:
        if q not in FOLDS:
            raise AssertionError(f"{ft.STEP2_FORBIDDEN_MSG}：{q} 不在 {FOLDS[0]}–{FOLDS[-1]}")
    reps = args.reps or (tr.QUICK_REPS if args.quick else tr.REPS)
    base_paths, mpaths = make_paths(args.quick)
    t_start = time.time()
    if args.part == "assemble":
        part_assemble(mpaths, args.quick, args.registered, arms)
        return 0
    jd, p1 = ft.load_data(args.quick)
    log(f"資料就緒（{time.time() - t_start:.0f} 秒）")
    env = MEnv(jd, p1, tr.FeatureStore(jd, p1), base_paths, mpaths, reps, args.quick)
    if args.part == "smoke":
        part_smoke(env, folds)
    else:
        part_run(env, arms, folds, args.registered)
    log(f"全部完成（{time.time() - t_start:.0f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
