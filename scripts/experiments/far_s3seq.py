"""FAR-Trans 聯合模型 S3（下週主要買進哪一檔）的序列推薦模型：從客戶的買賣序列學客戶狀態與資產向量。設計、防護與指令：docs/far-s3seq.md。

    # 訓練並存檔（可續跑；完整資料八折 × 兩個版本）
    uv run --with "torch==2.14.1+cu130" --with scikit-learn --with lightgbm --with pyarrow \
        --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
        python scripts/experiments/far_s3seq.py --part train [--folds 2020Q1,2020Q2,...] [--quick] [--device auto|cpu|cuda]
    # 只對非 DH 的校準與評估列報告（探索用的描述）
    ... far_s3seq.py --part report [--quick]

給另一支程式用的介面（只需要 numpy，不需要 torch）：
    from far_s3seq import load_scorer
    score = load_scorer("2021Q4", retrain=False)      # 存檔不存在 → FileNotFoundError
    s = score(rows, asset_idx)                         # rows：面板列編號；asset_idx：與 jd.ctx.isins 對齊；回傳等長 float32，沒有分數 = NaN

- 核心（事件表、視窗、模型、損失、訓練、存讀檔）都用純陣列；JointData 只在 prepare()／fold_masks() 這層薄薄接上。torch 在訓練時才 import。
- 不呼叫 LLM、不連網、不碰 ollama、不改任何既有檔案（只 import）。2022 年完全不碰：序列事件與所有遮罩的日期不得晚於 2021-12-31；DH 客戶不進訓練與早停。
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "far_s3seq"
LAST_ALLOWED = pd.Timestamp("2021-12-31")  # 序列事件與所有遮罩的日期上限
START = pd.Timestamp("2018-01-01")  # 第 0 週的週一（= far_panel.Config.start）
FOLDS: tuple[str, ...] = tuple(f"{y}Q{q}" for y in (2020, 2021) for q in (1, 2, 3, 4))  # 與 far_train.FOLDS 相同（adapter 會核對）
QUICK_FOLDS: tuple[str, ...] = ("2020Q4", "2021Q4")
N_BACK = 13  # 候選集回看週數（= far_joint.N_BACK）

# ---- 事先寫定的超參數（docs/far-s3seq.md）----
SEED = 42
EMB, HIDDEN = 64, 128
LR, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 512, 30, 3
CLIP = 1.0
MAX_LEN = 256  # 每列的視窗：該客戶第 t 週（含）以前的最後 256 筆事件（偏離，見文件）
OOF_K = 3  # 訓練列的折外分數：依群切成 3 份
OOF_SEED = 20261124  # 切份的固定種子
MEM_FRACTION = 0.4  # 與 far_seq.py 相同：顯示卡與別的專案共用
MIN_FREE_GB = 3.0

# ---- 事件的離散化（固定邊界，不看資料）----
TYPE_START, TYPE_BUY, TYPE_SELL, TYPE_OPEN, TYPE_QUERY = 0, 1, 2, 3, 4
N_TYPE, N_CAT = 5, 4  # 類別 0 股票、1 基金、2 債券、3 = 沒有（起點）
AMT_EDGES = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])  # log10(totalValue) 的邊界 → 8 格（0 到 7）；8 = 沒有
N_AMT = len(AMT_EDGES) + 1
GAP_EDGES = np.array([0, 1, 2, 3, 5, 9, 14, 27, 53])  # 距上一筆的週數：0、1、2、3–4、5–8、9–13、14–26、27–52、≥53 → 1 到 9；0 = 沒有上一筆
N_GAP = len(GAP_EDGES) + 1
HELD, PREV, NEVER = 0, 1, 2
PRIOR_NAMES = ("held", "prev_bought", "never_bought")  # 與 far_train2.TYPE_NAMES 相同


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 事件表（嚴格依客戶、日期、檔案順序排序；日期不得晚於 2021-12-31）
# ---------------------------------------------------------------------------------------------


@dataclass
class Events:
    """扁平的事件表，客戶的事件連續（依日期）。key = 客戶 × n_weeks + 週，遞增，供視窗用二分搜尋。"""

    ptr: np.ndarray  # (n_cust + 1,) 每位客戶第一筆事件的位置
    cid: np.ndarray
    week: np.ndarray
    typ: np.ndarray
    asset: np.ndarray
    cat: np.ndarray
    gap: np.ndarray
    amt: np.ndarray
    key: np.ndarray
    n_assets: int
    n_weeks: int
    n_cust: int
    max_date: pd.Timestamp
    _pair: dict = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.cid)

    def pair_seen(self, cid: np.ndarray, asset: np.ndarray, t: np.ndarray, buys_only: bool = False) -> np.ndarray:
        """該客戶在第 t 週（含）以前有沒有出現過這檔資產。預設任何事件（期初持有、買進、賣出）；buys_only = 只算行為買進（不含期初載入與賣出）。"""
        if buys_only not in self._pair:
            m = (self.typ == TYPE_BUY) if buys_only else np.ones(len(self), bool)
            self._pair[buys_only] = np.unique((self.cid[m].astype(np.int64) * self.n_assets + self.asset[m]) * self.n_weeks + self.week[m])
        keys = self._pair[buys_only]
        base = (np.asarray(cid, np.int64) * self.n_assets + np.asarray(asset, np.int64)) * self.n_weeks
        lo = np.searchsorted(keys, base, side="left")
        hi = np.searchsorted(keys, base + np.asarray(t, np.int64), side="right")
        return hi > lo


def gap_bucket(prev_week: np.ndarray, week: np.ndarray, has_prev: np.ndarray) -> np.ndarray:
    d = np.asarray(week, np.int64) - np.asarray(prev_week, np.int64)
    return np.where(has_prev, np.searchsorted(GAP_EDGES, d, side="right"), 0).astype(np.int8)


def amount_bucket(value: np.ndarray) -> np.ndarray:
    x = np.log10(np.maximum(np.asarray(value, np.float64), 1e-9))
    return np.searchsorted(AMT_EDGES, x, side="right").astype(np.int8)


def build_events(cid: np.ndarray, date: Any, asset: np.ndarray, side: np.ndarray, is_open: np.ndarray, value: np.ndarray, cat_of: np.ndarray, n_cust: int, n_weeks: int,
                 order: np.ndarray | None = None) -> Events:
    """原始交易 → 事件表。side：1 買、0 賣；is_open：期初載入（獨立的事件類型，不分買賣）。
    日期晚於 2021-12-31 的事件直接 AssertionError（呼叫端要先濾掉，濾完這裡再核對一次）。同一客戶依（日期、order）排序，order 預設為輸入順序。"""
    date = pd.to_datetime(pd.Series(np.asarray(date))).dt.normalize().reset_index(drop=True)
    n = len(date)
    max_date = date.max() if n else START
    if n and max_date > LAST_ALLOWED:
        raise AssertionError(f"序列事件不得晚於 {LAST_ALLOWED.date()}（遇到 {max_date.date()}）")
    cid = np.asarray(cid, np.int64)
    order = np.arange(n) if order is None else np.asarray(order)
    o = np.lexsort((order, date.to_numpy().astype("datetime64[ns]").astype(np.int64), cid))
    cid, asset = cid[o], np.asarray(asset, np.int64)[o]
    week = ((date - START).dt.days // 7).to_numpy().astype(np.int64)[o]
    if n and (week.max() >= n_weeks or week.min() < 0):
        raise AssertionError("事件的週超出 [0, n_weeks)")
    side, is_open, value = np.asarray(side)[o], np.asarray(is_open, bool)[o], np.asarray(value, np.float64)[o]
    typ = np.where(is_open, TYPE_OPEN, np.where(side == 1, TYPE_BUY, TYPE_SELL)).astype(np.int8)
    first = np.r_[True, cid[1:] != cid[:-1]] if n else np.zeros(0, bool)
    prev_week = np.r_[0, week[:-1]] if n else week
    ptr = np.searchsorted(cid, np.arange(n_cust + 1), side="left").astype(np.int64)
    return Events(ptr, cid, week, typ, asset, np.asarray(cat_of)[asset].astype(np.int8), gap_bucket(prev_week, week, ~first), amount_bucket(value),
                  cid * n_weeks + week, int(len(cat_of)), int(n_weeks), int(n_cust), max_date)


def row_windows(ev: Events, cid: np.ndarray, week: np.ndarray, max_len: int = MAX_LEN) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每列（客戶, 原點週 t）的視窗：該客戶第 t 週（含）以前的最後 max_len 筆事件。回傳（視窗第一筆在事件表的位置、視窗長度、截斷前的事件數）。
    這是 h 唯一的入口：訓練、早停、存檔、報告都走這裡，所以嚴格因果（只看 week ≤ t）。QUERY token 另算，不佔這 max_len 的名額。"""
    cid, week = np.asarray(cid, np.int64), np.asarray(week, np.int64)
    end = np.searchsorted(ev.key, cid * ev.n_weeks + week, side="right")
    n_all = end - ev.ptr[cid]
    n = np.minimum(n_all, max_len)
    return (end - n).astype(np.int64), n.astype(np.int64), n_all.astype(np.int64)


def used_event_mask(n_events: int, start: np.ndarray, n: np.ndarray) -> np.ndarray:
    """被任何視窗用到的事件（差分陣列）。"""
    diff = np.bincount(start, minlength=n_events + 1) - np.bincount(start + n, minlength=n_events + 1)
    return np.cumsum(diff[:n_events]) > 0


# ---------------------------------------------------------------------------------------------
# 資料集：整張面板的列資訊（與 JointData 解耦，測試用合成資料）
# ---------------------------------------------------------------------------------------------


@dataclass
class Prep:
    ev: Events
    cid: np.ndarray  # (n,) 面板列的客戶
    week: np.ndarray  # (n,) 原點週 t
    target: np.ndarray  # (n,) 目標週主要買進資產（−1 = 沒買進）
    is_dh: np.ndarray
    t_end: np.ndarray  # (n,) datetime64：目標週結束日
    split1: np.ndarray
    cm: np.ndarray  # (資產, 週) 候選集：第 t 週以前 13 週內有非 DH 客戶交易過且第 t 週有收盤價
    held_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None  # (cid, week, asset) → 週末是否持有（報告用）
    cluster: np.ndarray | None = None  # (n,) 面板列的群（共用 transactionID 的客戶同群）；折外分數依群切份

    @property
    def n_assets(self) -> int:
        return self.ev.n_assets


def check_rows(prep: Prep, rows: np.ndarray, name: str, allow_dh: bool = False) -> None:
    """任何用到的列：目標週結束日不得晚於 2021-12-31、不得在測試期（split 2）；擬合用的列另外不得是 DH 客戶。"""
    rows = np.asarray(rows)
    if len(rows) == 0:
        return
    if np.any(prep.t_end[rows] > np.datetime64(LAST_ALLOWED)):
        raise AssertionError(f"{name} 含目標週結束日晚於 {LAST_ALLOWED.date()} 的列")
    if np.any(prep.split1[rows] == 2):
        raise AssertionError(f"{name} 含測試期（split 2）的列")
    if not allow_dh and np.any(prep.is_dh[rows]):
        raise AssertionError(f"{name} 含 DH 客戶的列（DH 不得進訓練或早停）")


def check_events(prep: Prep) -> None:
    if len(prep.ev) and prep.ev.max_date > LAST_ALLOWED:
        raise AssertionError(f"序列事件晚於 {LAST_ALLOWED.date()}")


@dataclass
class RowSet:
    rows: np.ndarray  # 面板列編號
    start: np.ndarray
    n: np.ndarray
    week: np.ndarray
    target: np.ndarray
    stats: dict[str, Any]


def make_rowset(prep: Prep, rows: np.ndarray, max_len: int = MAX_LEN, drop_out_of_cand: bool = True) -> RowSet:
    """有買進的列 → 視窗。目標不在候選集的列跳過（drop_out_of_cand）；回傳的 stats 記錄跳過數與被截斷的比例。"""
    rows = np.asarray(rows, np.int64)
    if np.any(prep.target[rows] < 0):
        raise ValueError("RowSet 只收有買進的列")
    wk, tg = prep.week[rows], prep.target[rows]
    in_cand = prep.cm[tg, wk]
    keep = in_cand if drop_out_of_cand else np.ones(len(rows), bool)
    rows, wk, tg = rows[keep], wk[keep], tg[keep]
    start, n, n_all = row_windows(prep.ev, prep.cid[rows], wk, max_len)
    stats = {"rows_in": int(len(in_cand)), "rows_kept": int(len(rows)), "rows_skipped_target_not_in_candidates": int((~in_cand).sum()) if drop_out_of_cand else 0,
             "rows_truncated": int((n_all > max_len).sum()), "mean_window_len": float(n.mean()) if len(n) else 0.0}
    return RowSet(rows, start, n, wk, tg, stats)


def concat_rowsets(a: RowSet, b: RowSet) -> RowSet:
    return RowSet(*(np.concatenate([getattr(a, k), getattr(b, k)]) for k in ("rows", "start", "n", "week", "target")),
                  {k: a.stats.get(k, 0) + b.stats.get(k, 0) for k in ("rows_in", "rows_kept", "rows_skipped_target_not_in_candidates", "rows_truncated")})


def trained_mask(prep: Prep, rs: RowSet) -> np.ndarray:
    """輸出向量有被訓練過的資產 = 出現在至少一個（被使用的）訓練列的候選集裡（候選裡的負例也有梯度）。"""
    if len(rs.rows) == 0:
        return np.zeros(prep.n_assets, bool)
    return prep.cm[:, np.unique(rs.week)].any(axis=1)


def input_map(prep: Prep, rs: RowSet) -> np.ndarray:
    """輸入端：訓練視窗裡沒出現過的資產，輸入向量沒被訓練 → 對到零向量（padding 位置），避免隨機初始值當雜訊。回傳 (A + 1,)，最後一格 = 沒有／起點。"""
    A = prep.n_assets
    used = used_event_mask(len(prep.ev), rs.start, rs.n)
    seen = np.zeros(A + 1, bool)
    seen[np.unique(prep.ev.asset[used])] = True
    m = np.arange(A + 1)
    m[~seen] = A
    m[A] = A
    return m.astype(np.int64)


# ---------------------------------------------------------------------------------------------
# 損失與指標（純函式；訓練、早停、報告、測試共用同一個）
# ---------------------------------------------------------------------------------------------


def softmax_nll_np(scores: np.ndarray, cand: np.ndarray, scored: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """候選內的 softmax 負對數似然。scores (R, A)、cand (R, A) 候選遮罩、scored (A,) 有分數的資產、target (R,)。
    只在「候選 ∩ 有分數」上做 softmax；目標不在其中的列 = NaN。回傳 (nll (R,), 該列有分數的候選數 (R,))。"""
    m = cand & scored[None, :]
    n = m.sum(1)
    ok = m[np.arange(len(target)), target]
    s = np.where(m, scores.astype(np.float64), -np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = np.max(s, axis=1, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        lz = np.log(np.sum(np.where(m, np.exp(s - mx), 0.0), axis=1)) + mx[:, 0]
        nll = np.where(ok, lz - s[np.arange(len(target)), target], np.nan)
    return nll, n


# ---------------------------------------------------------------------------------------------
# 模型與訓練（torch 在這裡才 import）
# ---------------------------------------------------------------------------------------------


@functools.cache
def _nn():
    import torch
    from torch import nn

    class SeqRec(nn.Module):
        """資產向量（維度 emb）+ 事件類型／類別／間隔／金額小向量 → 單層 GRU（隱藏 hidden）→ 客戶狀態 h（取序列最後的 QUERY 那一步的輸出）；分數 = h · E_out[a] + b[a]。"""

        def __init__(self, n_assets: int, in_map: np.ndarray, emb: int = EMB, hidden: int = HIDDEN):
            super().__init__()
            self.n_assets, self.hidden = n_assets, hidden
            self.a_in = nn.Embedding(n_assets + 1, emb, padding_idx=n_assets)  # 最後一格 = 沒有／起點／訓練沒見過的資產（零向量）
            self.t_emb, self.c_emb = nn.Embedding(N_TYPE, 8), nn.Embedding(N_CAT, 4)
            self.g_emb, self.m_emb = nn.Embedding(N_GAP, 8), nn.Embedding(N_AMT + 1, 8)
            self.gru = nn.GRU(emb + 8 + 4 + 8 + 8, hidden, num_layers=1, batch_first=True)
            self.E_out = nn.Parameter(torch.randn(n_assets, hidden) * 0.1)  # 輸出向量與輸入向量分開
            self.b = nn.Parameter(torch.zeros(n_assets))
            self.register_buffer("in_map", torch.as_tensor(in_map, dtype=torch.long))

        def encode(self, asset, typ, cat, gap, amt, last):
            x = torch.cat([self.a_in(self.in_map[asset]), self.t_emb(typ), self.c_emb(cat), self.g_emb(gap), self.m_emb(amt)], dim=-1)
            out, _ = self.gru(x)
            return out[torch.arange(out.shape[0], device=out.device), last]

        def logits(self, h):
            return h @ self.E_out.T + self.b

    return torch, SeqRec


class EventTensors:
    """事件表的欄位放到裝置上（尾端多一格假事件，空表也能索引）。"""

    def __init__(self, ev: Events, device: Any):
        torch, _ = _nn()
        z = lambda a: torch.as_tensor(np.r_[a.astype(np.int64), 0], device=device)  # noqa: E731
        self.asset, self.typ, self.cat, self.gap, self.amt, self.week = z(ev.asset), z(ev.typ), z(ev.cat), z(ev.gap), z(ev.amt), z(ev.week)
        self.edges = torch.as_tensor(GAP_EDGES, device=device)
        self.A, self.device = ev.n_assets, device

    def batch(self, start: np.ndarray, n: np.ndarray, week: np.ndarray):
        """一批視窗 → 補齊到同長的輸入。位置 0 = 起點（BOS），1 到 n = 事件，n + 1 = QUERY（讀出用；間隔 = 原點週 t − 視窗最後一筆事件的週，同一套分桶；
        視窗沒有事件 = 最大的桶）。補齊的位置在右邊，GRU 單向所以不影響位置 ≤ n + 1 的輸出。回傳的最後一個元素是 h 所在的位置（n + 1）。"""
        torch, _ = _nn()
        st, nn_, wk = (torch.as_tensor(a, device=self.device) for a in (start, n, week))
        L = int(n.max()) + 2 if len(n) else 2
        pos = torch.arange(L, device=self.device)[None, :]
        valid = (pos >= 1) & (pos <= nn_[:, None])
        is_q = pos == (nn_[:, None] + 1)
        idx = torch.where(valid, st[:, None] + pos - 1, torch.zeros_like(valid, dtype=torch.long))
        pick = lambda col, fill: torch.where(valid, col[idx], torch.full_like(idx, fill))  # noqa: E731
        last_wk = self.week[torch.clamp(st + nn_ - 1, min=0)]
        q_gap = torch.where(nn_ > 0, torch.bucketize(wk - last_wk, self.edges, right=True), torch.full_like(nn_, N_GAP - 1))
        typ = torch.where(is_q, torch.full_like(idx, TYPE_QUERY), pick(self.typ, TYPE_START))
        gap = torch.where(is_q, q_gap[:, None].expand_as(idx), pick(self.gap, 0))
        return pick(self.asset, self.A), typ, pick(self.cat, N_CAT - 1), gap, pick(self.amt, N_AMT), nn_ + 1


def is_oom(exc: BaseException) -> bool:
    torch, _ = _nn()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def pick_device(arg: str):
    """與 far_seq.pick_device 相同的規則：顯示卡與別的專案共用，記憶體上限 0.4；沒有 CUDA 或可用記憶體 < 3 GB 就用 CPU。"""
    torch, _ = _nn()
    if arg != "cpu" and torch.cuda.is_available():
        free, _t = torch.cuda.mem_get_info()
        if arg == "cuda" or free >= MIN_FREE_GB * 2**30:
            torch.cuda.set_per_process_memory_fraction(MEM_FRACTION)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            return torch.device("cuda")
        log(f"GPU 可用記憶體只有 {free / 2**30:.1f} GB（< {MIN_FREE_GB}），改用 CPU")
    return torch.device("cpu")


def mem_stats(device: Any) -> dict[str, float]:
    torch, _ = _nn()
    if device.type != "cuda":
        return {}
    return {"max_allocated_gb": torch.cuda.max_memory_allocated() / 2**30, "max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}


@dataclass
class Fit:
    net: Any
    trained: np.ndarray
    n_target_train: np.ndarray  # 每檔資產當過訓練列目標的次數
    info: dict[str, Any]


def make_batches(n_win: np.ndarray, bs: int, rng: np.random.Generator) -> list[np.ndarray]:
    """隨機排列後，每 16 批一組依視窗長度排序再切批（少補齊），批的順序再洗牌。"""
    perm = rng.permutation(len(n_win))
    out = []
    for i in range(0, len(perm), bs * 16):
        ch = perm[i:i + bs * 16]
        ch = ch[np.argsort(n_win[ch], kind="stable")]
        out += [ch[j:j + bs] for j in range(0, len(ch), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def encode_rowset(net: Any, et: EventTensors, start: np.ndarray, n: np.ndarray, week: np.ndarray, bs: int = BATCH) -> np.ndarray:
    """視窗 → 客戶狀態 h (R, hidden)，float32。依長度排序成批；顯示卡記憶體不足就批次減半重做這一批。"""
    torch, _ = _nn()
    net.eval()
    h = np.zeros((len(start), net.hidden), np.float32)
    order = np.argsort(n, kind="stable")
    i = 0
    with torch.no_grad():
        while i < len(order):
            b = order[i:i + bs]
            try:
                h[b] = net.encode(*et.batch(start[b], n[b], week[b])).float().cpu().numpy()
                i += bs
            except RuntimeError as ex:
                if not is_oom(ex) or bs <= 16:
                    raise
                torch.cuda.empty_cache()
                bs //= 2
                log(f"  編碼 OOM，批次降為 {bs}")
    return h


def eval_nll(net: Any, et: EventTensors, prep: Prep, rs: RowSet, trained: np.ndarray) -> dict[str, float]:
    """早停與報告共用：在 候選 ∩ 有分數 上的 softmax NLL；目標沒有分數的列跳過。"""
    h = encode_rowset(net, et, rs.start, rs.n, rs.week)
    E, b = net.E_out.detach().cpu().numpy(), net.b.detach().cpu().numpy()
    tot, cnt, uni = 0.0, 0, 0.0
    for c0 in range(0, len(h), 4096):
        s = slice(c0, c0 + 4096)
        nll, ncand = softmax_nll_np(h[s] @ E.T + b, prep.cm[:, rs.week[s]].T, trained, rs.target[s])
        ok = np.isfinite(nll)
        tot, cnt, uni = tot + float(nll[ok].sum()), cnt + int(ok.sum()), uni + float(np.log(ncand[ok]).sum())
    return {"nll": tot / max(cnt, 1), "uniform_nll": uni / max(cnt, 1), "rows_scored": cnt, "rows": int(len(h)), "rows_skipped_target_untrained": int(len(h) - cnt)}


def fit_model(prep: Prep, train: RowSet, cal: RowSet | None, device: Any, seed: int = SEED, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, fixed_epochs: int | None = None,
              emb: int = EMB, hidden: int = HIDDEN, bs: int = BATCH, tag: str = "") -> Fit:
    """訓練。cal 給定 = 早停（看校準列的候選內 softmax NLL，耐心 patience，載回最佳 epoch）；fixed_epochs 給定 = 固定 epoch 數（重訓版，不早停）。"""
    torch, SeqRec = _nn()
    import torch.nn.functional as F
    if len(train.rows) == 0:
        raise ValueError("訓練列是空的")
    if cal is not None and len(cal.rows) == 0:
        raise ValueError("校準列是空的，無法早停")
    check_events(prep)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    trained = trained_mask(prep, train)
    net = SeqRec(prep.n_assets, input_map(prep, train), emb, hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    et = EventTensors(prep.ev, device)
    cm_dev = torch.as_tensor(prep.cm, device=device)
    tg_all = torch.as_tensor(train.target, device=device)
    wk_all = torch.as_tensor(train.week, device=device)
    n_target = np.bincount(train.target, minlength=prep.n_assets)
    hist: list[dict[str, float]] = []
    best, best_state, best_ep, bad = np.inf, None, -1, 0
    n_ep = fixed_epochs if fixed_epochs is not None else max_epochs
    t0 = time.time()
    for ep in range(n_ep):
        te = time.time()
        while True:  # OOM → 批次減半，重跑這個 epoch
            try:
                net.train()
                tot = torch.zeros((), device=device)
                for b in make_batches(train.n, bs, rng):
                    h = net.encode(*et.batch(train.start[b], train.n[b], train.week[b]))
                    bt = torch.as_tensor(b, device=device)
                    lg = net.logits(h).masked_fill(~cm_dev[:, wk_all[bt]].T, float("-inf"))
                    loss = F.cross_entropy(lg, tg_all[bt])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
                    opt.step()
                    tot += loss.detach() * len(b)
                break
            except RuntimeError as ex:
                if not is_oom(ex) or bs <= 16:
                    raise
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                bs //= 2
                log(f"  {tag} 訓練 OOM，批次降為 {bs}，重跑 epoch {ep + 1}")
        row = {"epoch": ep + 1, "train_nll": float(tot) / len(train.rows)}
        if cal is not None and fixed_epochs is None:
            ev_ = eval_nll(net, et, prep, cal, trained)
            row.update(cal_nll=ev_["nll"], cal_uniform_nll=ev_["uniform_nll"])
        row["seconds"] = time.time() - te
        hist.append(row)
        log(f"  {tag} ep{ep + 1:02d} train {row['train_nll']:.4f}" + (f" cal {row['cal_nll']:.4f}（均勻 {row['cal_uniform_nll']:.4f}）" if "cal_nll" in row else "") + f" ({row['seconds']:.1f}s)")
        if cal is not None and fixed_epochs is None:
            if row["cal_nll"] < best - 1e-7:
                best, best_ep, bad = row["cal_nll"], ep + 1, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    info = {"epochs_run": len(hist), "best_epoch": best_ep if fixed_epochs is None else fixed_epochs, "best_cal_nll": best if np.isfinite(best) else None, "history": hist,
            "train_seconds": time.time() - t0, "final_batch": bs, "n_params": int(sum(p.numel() for p in net.parameters())), "train_stats": train.stats,
            "cal_stats": cal.stats if cal is not None else None, "trained_assets": int(trained.sum()), "seed": seed, "fixed_epochs": fixed_epochs}
    return Fit(net, trained, n_target, info)


# ---------------------------------------------------------------------------------------------
# 訓練列的折外分數（供混合臂：訓練列若用全量模型的分數是樣本內的，GBM 會過度信任）
# ---------------------------------------------------------------------------------------------


def oof_parts(clusters: np.ndarray, k: int = OOF_K, seed: int = OOF_SEED) -> np.ndarray:
    """每列的群 → 份編號 0..k−1。把不重複的群依固定種子洗牌後輪流分到 k 份（同一群的所有列同一份）；只由「群的集合」與種子決定，可重現。"""
    uniq = np.unique(clusters)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    part_u = np.empty(len(uniq), np.int64)
    part_u[perm] = np.arange(len(uniq)) % k
    return part_u[np.searchsorted(uniq, clusters)]


def subset_rowset(rs: RowSet, keep: np.ndarray) -> RowSet:
    return RowSet(rs.rows[keep], rs.start[keep], rs.n[keep], rs.week[keep], rs.target[keep],
                  {"rows_kept": int(keep.sum()), "rows_truncated": 0, "rows_in": int(keep.sum()), "rows_skipped_target_not_in_candidates": 0})


def fit_oof(prep: Prep, rows: np.ndarray, epochs: int, device: Any, k: int = OOF_K, seed: int = SEED, emb: int = EMB, hidden: int = HIDDEN, max_len: int = MAX_LEN, tag: str = "") -> dict[str, Any]:
    """rows = 該版本的訓練用列（有買進、非 DH；非重訓版 = 訓練遮罩，重訓版 = 訓練 ∪ 校準）。依群切 k 份；第 p 個折外模型用其餘 k−1 份訓練 epochs 個 epoch（= 全量模型的最佳 epoch，不早停），
    對第 p 份的列算 h，並帶自己的 E_out、b、有分數的遮罩。回傳 {rows, part, h, E_out, b, trained, n_target_train, info}。"""
    if prep.cluster is None:
        raise ValueError("折外分數需要 Prep.cluster（每列的群）")
    rows = np.unique(np.asarray(rows, np.int64))
    check_rows(prep, rows, "折外分數的列")  # 非 DH、不在測試期、不晚於 2021-12-31
    if len(np.unique(prep.cluster[rows])) < k:
        raise ValueError(f"群數少於 {k}，無法切份")
    part = oof_parts(prep.cluster[rows], k)
    rs_all = make_rowset(prep, rows, max_len)
    part_of = part[np.searchsorted(rows, rs_all.rows)]
    et = EventTensors(prep.ev, device)
    H = np.zeros((len(rows), hidden), np.float32)
    Es, bs_, trs, nts, parts_info = [], [], [], [], []
    t0 = time.time()
    for p in range(k):
        held = part == p
        sub = subset_rowset(rs_all, part_of != p)
        if np.isin(prep.cluster[sub.rows], np.unique(prep.cluster[rows[held]])).any():
            raise AssertionError("折外模型的訓練列含有被留出的群")
        fit = fit_model(prep, sub, None, device, seed, fixed_epochs=epochs, emb=emb, hidden=hidden, tag=f"{tag} 折外{p + 1}/{k}")
        hr = rows[held]
        start, n, _ = row_windows(prep.ev, prep.cid[hr], prep.week[hr], max_len)
        H[held] = encode_rowset(fit.net, et, start, n, prep.week[hr])
        Es.append(fit.net.E_out.detach().cpu().numpy().astype(np.float32))
        bs_.append(fit.net.b.detach().cpu().numpy().astype(np.float32))
        trs.append(fit.trained)
        nts.append(fit.n_target_train.astype(np.int64))
        parts_info.append({"part": p, "groups_held_out": int(len(np.unique(prep.cluster[rows[held]]))), "groups_train": int(len(np.unique(prep.cluster[sub.rows]))), "rows_held_out": int(held.sum()),
                           "rows_train": int(len(sub.rows)), "epochs": int(epochs), "train_seconds": fit.info["train_seconds"], "trained_assets": fit.info["trained_assets"],
                           "final_train_nll": fit.info["history"][-1]["train_nll"]})
        del fit
    return {"rows": rows, "part": part.astype(np.int8), "h": H, "E_out": np.stack(Es), "b": np.stack(bs_), "trained": np.stack(trs), "n_target_train": np.stack(nts),
            "info": {"k": k, "seed": OOF_SEED, "epochs": int(epochs), "rows": int(len(rows)), "seconds": time.time() - t0, "parts": parts_info}}


# ---------------------------------------------------------------------------------------------
# 存檔與讀檔（讀檔只要 numpy）
# ---------------------------------------------------------------------------------------------


def fold_dir(fold: str, retrain: bool, quick: bool = False, root: Path | None = None) -> Path:
    return (root or OUT_DIR) / ("quick" if quick else "") / (fold + ("_retrain" if retrain else ""))


def _put(d: Path, name: str, **arrays: np.ndarray) -> None:
    tmp = d / (name + ".part")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, d / name)


def _oof_arrays(oof: dict[str, Any], h_dtype: str) -> dict[str, np.ndarray]:
    return {"oof_rows": oof["rows"].astype(np.int64), "oof_part": oof["part"], "oof_h": oof["h"].astype(h_dtype), "oof_E_out": oof["E_out"], "oof_b": oof["b"], "oof_trained": oof["trained"],
            "oof_n_target_train": oof["n_target_train"]}


def _write_info(d: Path, info: dict[str, Any]) -> None:
    tmp = d / "info.json.part"
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=1, default=_jd), encoding="utf-8")
    os.replace(tmp, d / "info.json")


def save_fold(d: Path, fit: Fit, h_rows: np.ndarray, h: np.ndarray, info: dict[str, Any], h_dtype: str = "float32", oof: dict[str, Any] | None = None) -> None:
    """scorer.npz（E_out、b、trained、n_target_train、h_rows、h；有 oof 時另有 oof_*）→ model_state.npz → info.json（最後寫，是完成記號）。"""
    d.mkdir(parents=True, exist_ok=True)
    order = np.argsort(h_rows, kind="stable")
    extra = _oof_arrays(oof, h_dtype) if oof is not None else {}
    _put(d, "scorer.npz", E_out=fit.net.E_out.detach().cpu().numpy().astype(np.float32), b=fit.net.b.detach().cpu().numpy().astype(np.float32), trained=fit.trained,
         n_target_train=fit.n_target_train.astype(np.int64), h_rows=np.asarray(h_rows, np.int64)[order], h=h[order].astype(h_dtype), **extra)
    _put(d, "model_state.npz", **{k: v.detach().cpu().numpy() for k, v in fit.net.state_dict().items()})
    _write_info(d, info)


def add_oof(d: Path, oof: dict[str, Any], info: dict[str, Any], h_dtype: str) -> None:
    """已完成的存檔（只有全量模型）補上折外分數：全量模型的陣列原封不動（逐位相同），只加 oof_*。"""
    with np.load(d / "scorer.npz", allow_pickle=False) as z:
        base = {k: z[k] for k in z.files if not k.startswith("oof_")}
    _put(d, "scorer.npz", **base, **_oof_arrays(oof, h_dtype))
    _write_info(d, info)


def has_oof(d: Path) -> bool:
    if not (d / "info.json").exists():
        return False
    return "oof" in json.loads((d / "info.json").read_text(encoding="utf-8"))


def _jd(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def is_done(d: Path) -> bool:
    return (d / "scorer.npz").exists() and (d / "info.json").exists()


def load_arrays(fold: str, retrain: bool, quick: bool = False, root: Path | None = None) -> dict[str, np.ndarray]:
    d = fold_dir(fold, retrain, quick, root)
    if not is_done(d):
        raise FileNotFoundError(f"找不到 S3 序列模型的存檔：{d}（先跑 far_s3seq.py --part train --folds {fold}{' --quick' if quick else ''}）")
    with np.load(d / "scorer.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def pair_scores(h: np.ndarray, E_out: np.ndarray, b: np.ndarray, hi: np.ndarray, ai: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    out = np.empty(len(hi), np.float32)
    for c0 in range(0, len(hi), chunk):
        s = slice(c0, c0 + chunk)
        out[s] = np.einsum("ij,ij->i", h[hi[s]].astype(np.float32), E_out[ai[s]]) + b[ai[s]]
    return out


def load_scorer(fold: str, retrain: bool, quick: bool = False, root: Path | None = None) -> Callable[..., np.ndarray]:
    """回傳 score(rows, asset_idx)：rows 是面板列編號、asset_idx 是資產編號（與 jd.ctx.isins 對齊），兩者等長；回傳等長的 float32 分數，沒有分數 = NaN。
    - 列屬於該版本的訓練用列（非重訓版 = 訓練遮罩的有買進列；重訓版 = 訓練 ∪ 校準）→ 用「沒看過該群」的折外模型的 h 與它自己的 E_out、b、有分數遮罩（折外分數）。
      其他列（非重訓版的校準列與評估列、重訓版的評估列、所有 DH 列）→ 全量模型。同一次呼叫裡可以混合。oof=False 時全部用全量模型（訓練列就是樣本內分數）。
    - 沒有分數 = 這檔資產對「用到的那個模型」來說訓練期沒出現在任何訓練列的候選集（輸出向量沒被訓練過），或這一列沒有存 h。strict=True 時，沒存 h 的列改丟 KeyError。
    - score.has_oof：存檔裡有沒有折外分數（舊存檔沒有時，訓練列退回全量模型）。
    需要的檔案不存在時丟 FileNotFoundError。只需要 numpy。"""
    z = load_arrays(fold, retrain, quick, root)
    E_out, b, trained, h_rows, h = z["E_out"], z["b"], z["trained"], z["h_rows"], z["h"]
    A = len(trained)
    has = "oof_rows" in z
    if has:
        o_rows, o_part, o_h, o_E, o_b, o_tr = z["oof_rows"], z["oof_part"], z["oof_h"], z["oof_E_out"], z["oof_b"], z["oof_trained"]

    def score(rows: np.ndarray, asset_idx: np.ndarray, strict: bool = False, oof: bool = True) -> np.ndarray:
        rows, ai = np.asarray(rows, np.int64), np.asarray(asset_idx, np.int64)
        if rows.shape != ai.shape:
            raise ValueError("rows 與 asset_idx 必須等長")
        out = np.full(len(rows), np.nan, np.float32)
        pos = np.minimum(np.searchsorted(h_rows, rows), max(len(h_rows) - 1, 0))
        has_h = (h_rows[pos] == rows) if len(h_rows) else np.zeros(len(rows), bool)
        if strict and not has_h.all():
            raise KeyError(f"{int((~has_h).sum())} 列沒有存客戶狀態 h（例如列 {int(rows[~has_h][0])}）")
        valid = (ai >= 0) & (ai < A)
        part = np.full(len(rows), -1, np.int64)  # −1 = 全量模型；p = 第 p 個折外模型
        po = np.zeros(len(rows), np.int64)
        if has and oof and len(o_rows):
            po = np.minimum(np.searchsorted(o_rows, rows), len(o_rows) - 1)
            is_o = o_rows[po] == rows
            part[is_o] = o_part[po[is_o]]
        ok = has_h & valid & (part < 0)
        ok[ok] &= trained[ai[ok]]
        out[ok] = pair_scores(h, E_out, b, pos[ok], ai[ok])
        for p in np.unique(part[part >= 0]):
            sel = (part == p) & valid
            sel[sel] &= o_tr[p][ai[sel]]
            out[sel] = pair_scores(o_h, o_E[p], o_b[p], po[sel], ai[sel])
        return out

    score.has_oof = has
    return score


# ---------------------------------------------------------------------------------------------
# 一折：遮罩 → 訓練 → 存檔
# ---------------------------------------------------------------------------------------------


@dataclass
class Masks:
    train: np.ndarray  # 布林，面板列；非 DH
    cal: np.ndarray
    ev: np.ndarray
    dh_extra: np.ndarray  # 布林：評估期與校準期的 DH 列（只存 h，不評估）


def needed_rows(prep: Prep, m: Masks) -> np.ndarray:
    """要存 h 的列 = 訓練、校準、評估遮罩裡有買進的列，加上評估期與校準期的全部 DH 買進列。"""
    has_buy = prep.target >= 0
    return np.flatnonzero(((m.train | m.cal | m.ev) & has_buy) | (m.dh_extra & has_buy))


def check_masks(prep: Prep, m: Masks) -> None:
    check_events(prep)
    for nm in ("train", "cal"):
        check_rows(prep, np.flatnonzero(getattr(m, nm)), nm)
    check_rows(prep, np.flatnonzero(m.ev), "ev", allow_dh=True)
    check_rows(prep, np.flatnonzero(m.dh_extra), "dh_extra", allow_dh=True)
    if np.any(prep.is_dh[m.train | m.cal]):
        raise AssertionError("訓練或校準遮罩含 DH")


def train_fold(prep: Prep, m: Masks, fold: str, retrain: bool, device: Any, quick: bool = False, root: Path | None = None, force: bool = False, h_dtype: str = "float32",
               max_epochs: int = MAX_EPOCHS, emb: int = EMB, hidden: int = HIDDEN, max_len: int = MAX_LEN, seed: int = SEED, oof_k: int = OOF_K) -> dict[str, Any]:
    """訓練一折的一個版本並存檔：全量模型 + oof_k 個折外模型（訓練列的折外分數）。retrain = 用同一折早停得到的 epoch 數，在 訓練 ∪ 校準 上重訓（需要先有非重訓版）。
    可續跑：完成的直接略過；只有全量模型的舊存檔（沒有折外分數）會原封不動保留全量模型、只補折外模型。"""
    d = fold_dir(fold, retrain, quick, root)
    torch, _ = _nn()
    has_buy = prep.target >= 0
    version_rows = np.flatnonzero((m.train | m.cal if retrain else m.train) & has_buy)
    tag = f"{fold}{' 重訓' if retrain else ''}"
    if is_done(d) and not force:
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        if "oof" in info:
            log(f"{tag}：已完成，略過（{d}）")
            return info
        log(f"{tag}：只有全量模型，補折外模型（全量模型不動）")
        check_masks(prep, m)
        oof = fit_oof(prep, version_rows, int(info["best_epoch"]), device, oof_k, seed, emb, hidden, max_len, tag)
        info["oof"] = oof["info"]
        add_oof(d, oof, info, info.get("h_dtype", h_dtype))
        log(f"{tag}：折外模型 {oof['info']['seconds']:.0f} 秒")
        return info
    check_masks(prep, m)
    tr = make_rowset(prep, np.flatnonzero(m.train & has_buy), max_len)
    ca = make_rowset(prep, np.flatnonzero(m.cal & has_buy), max_len)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if retrain:
        base = json.loads((fold_dir(fold, False, quick, root) / "info.json").read_text(encoding="utf-8"))
        fit = fit_model(prep, concat_rowsets(tr, ca), None, device, seed, fixed_epochs=int(base["best_epoch"]), emb=emb, hidden=hidden, tag=tag)
    else:
        fit = fit_model(prep, tr, ca, device, seed, max_epochs, emb=emb, hidden=hidden, tag=tag)
    t1 = time.time()
    need = needed_rows(prep, m)
    check_rows(prep, need, "需要的列", allow_dh=True)
    start, n, n_all = row_windows(prep.ev, prep.cid[need], prep.week[need], max_len)
    et = EventTensors(prep.ev, device)
    h = encode_rowset(fit.net, et, start, n, prep.week[need])
    info = {"fold": fold, "retrain": retrain, "quick": quick, "device": str(device), "torch": torch.__version__, "hyper": {"emb": emb, "hidden": hidden, "lr": LR, "batch": BATCH, "max_epochs": max_epochs, "patience": PATIENCE,
                                                                                                                          "max_len": max_len, "clip": CLIP, "seed": seed},
            **fit.info, "encode_seconds": time.time() - t1, "h_rows": int(len(need)), "h_dtype": h_dtype, "h_rows_truncated": int((n_all > max_len).sum()), "gpu_memory": mem_stats(device)}
    if not retrain:  # 非重訓版另報校準列（DH 已排除）的涵蓋率
        info["cal_final"] = eval_nll(fit.net, et, prep, ca, fit.trained)
    oof = fit_oof(prep, version_rows, int(info["best_epoch"]), device, oof_k, seed, emb, hidden, max_len, tag)
    info["oof"] = oof["info"]
    info["gpu_memory"] = mem_stats(device)
    save_fold(d, fit, need, h, info, h_dtype, oof)
    size = sum(f.stat().st_size for f in d.iterdir()) / 2**20
    log(f"{tag}：全量 {fit.info['train_seconds']:.0f} 秒 + 折外 {oof['info']['seconds']:.0f} 秒、最佳 epoch {info['best_epoch']}、h {len(need):,} 列、存檔 {size:.1f} MB → {d}")
    info["dir_mb"] = size
    return info


# ---------------------------------------------------------------------------------------------
# 報告（探索用的描述：只對非 DH 的校準與評估列）
# ---------------------------------------------------------------------------------------------


def prior_class(prep: Prep, rows: np.ndarray) -> np.ndarray:
    """目標資產對該客戶（與 far_train2.pair_types 同一個定義）：held = 原點週週末在持倉；prev_bought = 沒持有、但到第 t 週為止有過行為買進（不含期初載入）；never_bought = 其餘。"""
    cid, wk, tg = prep.cid[rows], prep.week[rows], prep.target[rows]
    held = prep.held_fn(cid, wk, tg) if prep.held_fn is not None else np.zeros(len(rows), bool)
    seen = prep.ev.pair_seen(cid, tg, wk, buys_only=True)
    return np.where(held, HELD, np.where(seen, PREV, NEVER)).astype(np.int8)


def _sources(arrays: dict[str, np.ndarray], rows: np.ndarray, use_oof: bool) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """每列用哪個模型的 h：[(列的位置, h, E_out, b, 有分數的遮罩)]。use_oof = False → 全量模型；True → 折外模型（列必須是版本的訓練用列）。"""
    if not use_oof:
        h_rows = arrays["h_rows"]
        pos = np.searchsorted(h_rows, rows)
        if not np.array_equal(h_rows[np.minimum(pos, len(h_rows) - 1)], rows):
            raise KeyError("報告的列沒有存 h")
        return [(np.arange(len(rows)), arrays["h"][pos], arrays["E_out"], arrays["b"], arrays["trained"])]
    o_rows = arrays["oof_rows"]
    pos = np.searchsorted(o_rows, rows)
    if not np.array_equal(o_rows[np.minimum(pos, len(o_rows) - 1)], rows):
        raise KeyError("報告的列不在折外分數的列裡（只有版本的訓練用列有折外分數）")
    part = arrays["oof_part"][pos]
    return [(np.flatnonzero(part == p), arrays["oof_h"][pos[part == p]], arrays["oof_E_out"][p], arrays["oof_b"][p], arrays["oof_trained"][p]) for p in np.unique(part)]


def report_rows(prep: Prep, arrays: dict[str, np.ndarray], rows: np.ndarray, label: str, oof: bool = False) -> dict[str, Any]:
    """非 DH 的有買進列：模型單獨的候選內 softmax NLL、均勻猜（同一個有分數的候選集）、hit@1／@10，依 持有／以前買過／從沒買過 分開；附涵蓋率。
    oof = False：全量模型的分數（訓練列就是樣本內）；oof = True：折外分數（只能給版本的訓練用列）。"""
    rows = np.asarray(rows, np.int64)
    if np.any(prep.is_dh[rows]):
        raise AssertionError("報告不得含 DH 的列")
    check_rows(prep, rows, label)
    wk, tg = prep.week[rows], prep.target[rows]
    cls = prior_class(prep, rows)
    in_cand = prep.cm[tg, wk]
    acc = {k: np.zeros(len(rows)) for k in ("nll", "uni", "hit1", "hit10", "n_cand", "n_scored", "tgt_scored")}
    for idx, hs, E, b, trained in _sources(arrays, rows, oof):
        for c0 in range(0, len(idx), 4096):
            s = idx[c0:c0 + 4096]
            sc = hs[c0:c0 + 4096].astype(np.float32) @ E.T + b
            cand = prep.cm[:, wk[s]].T
            nll, ns = softmax_nll_np(sc, cand, trained, tg[s])
            m = cand & trained[None, :]
            tsc = sc[np.arange(sc.shape[0]), tg[s]]
            rank = 1 + np.sum(np.where(m, sc, -np.inf) > tsc[:, None], axis=1)
            acc["nll"][s], acc["uni"][s] = nll, np.log(np.maximum(ns, 1))
            acc["hit1"][s], acc["hit10"][s] = rank <= 1, rank <= 10
            acc["n_cand"][s], acc["n_scored"][s], acc["tgt_scored"][s] = cand.sum(1), ns, trained[tg[s]]
    ok = np.isfinite(acc["nll"])

    def block(sel: np.ndarray) -> dict[str, Any]:
        k = sel & ok
        if not k.any():
            return {"rows": int(sel.sum()), "rows_scored": 0}
        return {"rows": int(sel.sum()), "rows_scored": int(k.sum()), "nll": float(acc["nll"][k].mean()), "uniform_nll": float(acc["uni"][k].mean()),
                "hit_at_1": float(acc["hit1"][k].mean()), "hit_at_10": float(acc["hit10"][k].mean()), "uniform_hit_at_1": float(np.mean(1.0 / np.maximum(acc["n_scored"][k], 1)))}

    out: dict[str, Any] = {"label": label, "overall": block(np.ones(len(rows), bool)), "by_prior": {PRIOR_NAMES[c]: block(cls == c) for c in (HELD, PREV, NEVER)}}
    out["coverage"] = {"rows": int(len(rows)), "target_in_candidates": float(in_cand.mean()) if len(rows) else None,
                       "candidates_scored_share": float(acc["n_scored"][in_cand].sum() / max(acc["n_cand"][in_cand].sum(), 1)) if in_cand.any() else None,
                       "target_scored_share_among_in_candidates": float(acc["tgt_scored"][in_cand].mean()) if in_cand.any() else None}
    return out


def fold_report(prep: Prep, m: Masks, fold: str, quick: bool, root: Path | None = None) -> dict[str, Any]:
    has_buy = prep.target >= 0
    out: dict[str, Any] = {}
    for retrain in (False, True):
        d = fold_dir(fold, retrain, quick, root)
        if not is_done(d):
            continue
        z = load_arrays(fold, retrain, quick, root)
        key = "retrain" if retrain else "base"
        out[key] = {"cal": report_rows(prep, z, np.flatnonzero(m.cal & has_buy & ~prep.is_dh), f"{fold}.{key}.cal" + ("（重訓版：校準列已在訓練內，樣本內）" if retrain else "")),
                    "ev": report_rows(prep, z, np.flatnonzero(m.ev & has_buy & ~prep.is_dh), f"{fold}.{key}.ev")}
        if "oof_rows" in z:  # 訓練列（非 DH）：樣本內（全量模型）對照折外分數，描述用
            tr_rows = np.flatnonzero((m.train | m.cal if retrain else m.train) & has_buy & ~prep.is_dh)
            out[key]["train_rows"] = {"in_sample": report_rows(prep, z, tr_rows, f"{fold}.{key}.train（全量模型，樣本內）"),
                                      "oof": report_rows(prep, z, tr_rows, f"{fold}.{key}.train（折外）", oof=True)}
    return out


# ---------------------------------------------------------------------------------------------
# 與 JointData 接上（薄的一層；單元測試不走這裡）
# ---------------------------------------------------------------------------------------------


def load_jd(quick: bool):
    import far_joint as fj
    import far_panel as fp

    return fj.JointData.load(fp.OUT_DIR / ("quick" if quick else ""))


def prepare(jd: Any, max_date: pd.Timestamp = LAST_ALLOWED) -> Prep:
    """原始交易（只留日期 ≤ 2021-12-31）→ 事件表；候選集矩陣（只用 ≤ 2021-12-31 的非 DH 事件）。ctx.ev 沒有金額、也含 2022，所以事件表從原始交易重建。"""
    import far_next as fn
    import far_panel as fp

    ctx = jd.ctx
    tx = fp.load_raw(fp.RAW_DIR)[0]
    tx = tx[tx["customerID"].isin(ctx.customers["customerID"])].reset_index(drop=True)
    date = pd.to_datetime(tx["date"]).dt.normalize()
    keep = (date <= max_date).to_numpy()
    tx, date = tx[keep].reset_index(drop=True), date[keep].reset_index(drop=True)
    cmap = pd.Series(ctx.customers["cid"].to_numpy(), index=ctx.customers["customerID"])
    imap = pd.Series(np.arange(len(ctx.isins)), index=ctx.isins)
    ev = build_events(cmap[tx["customerID"]].to_numpy(), date, imap[tx["ISIN"]].to_numpy(), (tx["transactionType"] == "Buy").to_numpy().astype(np.int8), (date == ctx.cfg.open_date).to_numpy(),
                      tx["totalValue"].to_numpy(), ctx.cat_of, len(ctx.customers), ctx.W)
    # 與 ctx.ev 核對（只比 2021-12-31 以前、完整的週）：同樣的（客戶, 資產, 週）多重集合
    w_cut = int(fp.week_of(pd.Series([max_date]), ctx.cfg.start)[0])
    e0 = ctx.ev[ctx.ev["week"] < w_cut]
    mine = ev.week < w_cut
    ka = np.sort(e0["cid"].to_numpy(np.int64) * 10**9 + e0["isin"].to_numpy(np.int64) * 10**5 + e0["week"].to_numpy(np.int64))
    kb = np.sort(ev.cid[mine] * 10**9 + ev.asset[mine] * 10**5 + ev.week[mine])
    if not np.array_equal(ka, kb):
        raise AssertionError("事件（客戶、資產、週）與 ctx.ev 不一致")
    # 候選集：非 DH、≤ 2021-12-31 的事件
    ce = ctx.ev[(ctx.ev["week"] < w_cut) & ~ctx.is_dh[ctx.ev["cid"].to_numpy()]]
    cm = fn.AssetTables(ce, ctx.n_assets, ctx.W).candidate_matrix(N_BACK, ctx.price)
    H = jd.H
    return Prep(ev, jd.cid, jd.week, jd.out.buy_prim.astype(np.int64), jd.is_dh, jd.t_end.to_numpy(), jd.split1, cm, lambda c, w, a_: H.find(c, w, a_) >= 0, jd.cluster)


def fold_masks(jd: Any, q: str) -> Masks:
    """far_train.make_fold 的遮罩（它的防護擋 DH、測試期與 2021-12-31 之後）；DH 的校準期與評估期買進列另外算（只存 h）。"""
    import far_joint as fj
    import far_train as ftr

    if FOLDS != ftr.FOLDS:
        raise AssertionError("折清單與 far_train.FOLDS 不一致")
    fc = ftr.make_fold(jd, q, {})
    per = fc.per
    qs, qe = fj.quarter_bounds(q)
    ps, pe = fj.quarter_bounds(fj.prev_quarter(q))
    in_period = ((jd.t_start >= ps) & (jd.t_end <= pe)) | ((jd.t_start >= qs) & (jd.t_end <= qe))
    dh_extra = jd.is_dh & np.asarray(in_period) & jd.out.has_buy
    return Masks(per.train.copy(), per.cal.copy(), per.ev.copy(), dh_extra)


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans S3 序列推薦模型（docs/far-s3seq.md）")
    ap.add_argument("--part", choices=["train", "report"], required=True)
    ap.add_argument("--folds", default=None, help="逗號分隔；預設完整資料八折、--quick 為 2020Q4,2021Q4")
    ap.add_argument("--quick", action="store_true", help="10% 面板；輸出在 outputs/far_s3seq/quick/")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--force", action="store_true", help="已完成的折也重做")
    ap.add_argument("--h-dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--no-retrain", action="store_true", help="只訓練非重訓版")
    args = ap.parse_args(argv)
    folds = tuple(args.folds.split(",")) if args.folds else (QUICK_FOLDS if args.quick else FOLDS)
    bad = [f for f in folds if f not in FOLDS]
    if bad:
        raise SystemExit(f"折必須在 {FOLDS[0]}–{FOLDS[-1]}（2022 年不碰）：{bad}")
    t_all = time.time()
    jd = load_jd(args.quick)
    prep = prepare(jd)
    log(f"事件 {len(prep.ev):,} 筆（最晚 {prep.ev.max_date.date()}）、客戶 {prep.ev.n_cust:,}、資產 {prep.n_assets}、面板 {len(prep.cid):,} 列")
    if args.part == "train":
        torch, _ = _nn()
        device = pick_device(args.device)
        log(f"裝置：{device}" + (f"（{torch.cuda.get_device_name(0)}，記憶體上限 {MEM_FRACTION:.0%}）" if device.type == "cuda" else ""))
        for q in folds:
            m = fold_masks(jd, q)
            for retrain in ((False,) if args.no_retrain else (False, True)):
                train_fold(prep, m, q, retrain, device, args.quick, force=args.force, h_dtype=args.h_dtype, max_epochs=args.max_epochs)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        log(f"完成（{time.time() - t_all:.0f} 秒）" + (f"；顯示卡峰值 {mem_stats(device)}" if device.type == "cuda" else ""))
    else:
        res: dict[str, Any] = {"note": "探索用的描述；只含非 DH 的校準與評估列；NLL = 候選 ∩ 有分數 上的 softmax；均勻 = 同一個集合上的均勻猜", "folds": {}}
        for q in folds:
            res["folds"][q] = fold_report(prep, fold_masks(jd, q), q, args.quick)
        out = OUT_DIR / ("quick" if args.quick else "") / "report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=_jd), encoding="utf-8")
        log(f"報告寫到 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
