"""FAR-Trans 序列模型（階段 2）：因果 GRU 預測下週有沒有交易（T1）與交易種類（T2a）。設計與事先登錄的規則：docs/far-trans-model.md「第二階段：序列模型」。

    uv run --with "torch==2.14.1+cu130" --with scikit-learn --with lightgbm --with pyarrow \
        --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
        python scripts/experiments/far_seq.py --stage tune|final|all [--quick] [--confirm-final] [--device auto|cpu|cuda]

- --stage final 與 all 會評估 2022 測試期（含 --quick），需要 --confirm-final，否則在載入資料前拒絕；--stage tune 只用驗證期，不需要。
- 面板、切分、群、holdout、指標與 bootstrap 都重用 far_panel.py、far_models.py（import，不複製）。
- 輸入：行為與市場特徵（和 M4 同一組，訓練期統計標準化）加上「上一週實際動作」（取自同一客戶前一列的目標，嚴格因果）。不放 KYC、不放日曆特徵。
- 上下文規則（訓練與評分相同）：固定窗口 L = 104 週、暖機 26 週；客戶的列切成不重疊的評分區塊（每塊最多 78 列），每塊用「該塊最後一列往前 104 列」當輸入，只對區塊內的列算損失／出預測。
- GPU：RTX 3060 與別的專案共用 → 記憶體上限 0.4、批次小、OOM 時減半重跑、沒有 CUDA 或可用記憶體不足就用 CPU。
- 結果（只有彙總，沒有客戶 ID）：docs/experiments/far_seq.json；權重：outputs/far_seq/（不進 git）。--quick：10% 的群、bootstrap 200 次、epoch 上限 3、輸出放在面板資料夾。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402

ROOT = fp.ROOT
OUT_JSON = ROOT / "docs" / "experiments" / "far_seq.json"
WEIGHTS_DIR = ROOT / "outputs" / "far_seq"
SEED = fm.SEED
EPS = fm.EPS

# ---- 事先登錄的固定設定（docs/far-trans-model.md §14.1–14.3）----
WINDOW, BURN = 104, 26
STRIDE = WINDOW - BURN
LAMBDA_T2A = 0.3
LR, WEIGHT_DECAY, DROPOUT, CLIP = 2e-3, 1e-4, 0.1, 1.0
BATCH = 256
MAX_EPOCHS, PATIENCE = 30, 4
GRID = [(h, nl) for h in (64, 128) for nl in (1, 2)]  # (隱藏大小, 層數)
SEEDS = (42, 43, 44)
MEM_FRACTION = 0.4
MIN_FREE_GB = 3.0
ACTION_COLS = ["prev_trade", "prev_buy_only", "prev_sell_only", "prev_both", "prev_bv_stock", "prev_bv_fund", "prev_bv_bond", "first_row"]
PERMS = 1000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 輸入的建法（嚴格因果）
# ---------------------------------------------------------------------------------------------


def lag_actions(cid: np.ndarray, week: np.ndarray, y_trade: np.ndarray, y_class: np.ndarray, bv: np.ndarray) -> np.ndarray:
    """位置 t 的「t 週發生了什麼」= 同一客戶上一列（t−1，目標週就是 t）的目標。第一列（或週不連續）全 0 並標 first_row。
    cid、week 已依 (cid, week) 排序。回傳 (N, 8)，欄位順序見 ACTION_COLS。"""
    n = len(cid)
    same = np.zeros(n, bool)
    same[1:] = (cid[1:] == cid[:-1]) & (week[1:] == week[:-1] + 1)
    idx = np.where(same, np.arange(n) - 1, 0)
    yt = np.where(same, y_trade[idx], 0)
    yc = np.where(same, y_class[idx], -1)
    b = np.where(same[:, None], bv[idx], 0.0).astype(np.float64)
    tot = b.sum(1)
    out = np.zeros((n, len(ACTION_COLS)), np.float32)
    out[:, 0] = yt
    out[:, 1], out[:, 2], out[:, 3] = yc == 0, yc == 1, yc == 2
    out[:, 4:7] = np.where(tot[:, None] > 0, b / np.maximum(tot, 1e-12)[:, None], 0.0)
    out[:, 7] = ~same
    return out


BV_COLS = ["bv_next_stock", "bv_next_fund", "bv_next_bond"]


def build_inputs(panel: pd.DataFrame, prep: fm.Prep) -> np.ndarray:
    """(N, F)：標準化的行為與市場特徵（prep 只用訓練列的統計）+ 上週動作。"""
    xb = prep.transform(panel[fm.BEH].to_numpy(np.float32))
    a = lag_actions(panel["cid"].to_numpy(), panel["week"].to_numpy(), panel["y_trade"].to_numpy(), panel["y_class"].to_numpy(), panel[BV_COLS].to_numpy(np.float64))
    return np.hstack([xb, a]).astype(np.float32)


def make_blocks(lo: np.ndarray, hi: np.ndarray, floor: np.ndarray, first_len: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每位客戶要評分的列 [lo, hi]（全域列號，含端點）→ 不重疊的評分區塊。回傳 (窗口起點, 窗口終點, 評分起點)。
    每塊終點往前 WINDOW 列是輸入（不低於 floor = 客戶第一列）；評分區塊 = 終點往前 m 列（m ≤ STRIDE；第一塊長度由 first_len 決定，其餘 STRIDE）。"""
    s, e, ss = [], [], []
    for i in range(len(lo)):
        end, m = int(hi[i]), int(first_len[i]) if first_len is not None else STRIDE
        while end >= lo[i]:
            m = min(m, end - int(lo[i]) + 1)
            s.append(max(int(floor[i]), end - WINDOW + 1))
            e.append(end)
            ss.append(end - m + 1)
            end -= m
            m = STRIDE
    return np.asarray(s, np.int64), np.asarray(e, np.int64), np.asarray(ss, np.int64)


# ---------------------------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------------------------


class SeqNet(nn.Module):
    """單向（因果）GRU：位置 t 的輸出只依賴位置 ≤ t 的輸入。兩個頭：T1 logit、T2a 三類 logits。"""

    def __init__(self, n_in: int, hidden: int = 128, layers: int = 1, dropout: float = DROPOUT):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.mid = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
        self.h1 = nn.Linear(hidden, 1)
        self.h3 = nn.Linear(hidden, 3)
        self.hidden = hidden

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        h, _ = self.gru(self.inp(x))
        m = self.mid(h)
        out = (self.h1(m).squeeze(-1), self.h3(m))
        return (*out, h) if return_hidden else out


def masked_losses(logit1, logit3, y1, ycls, m1, m2):
    """T1：m1 為 1 的位置的二元交叉熵平均；T2a：m2 為 1 的位置的多類交叉熵平均（m2 必須只含 ycls ≥ 0 的位置）。"""
    l1 = F.binary_cross_entropy_with_logits(logit1, y1, reduction="none")
    l1 = (l1 * m1).sum() / m1.sum().clamp(min=1.0)
    ce = F.cross_entropy(logit3.reshape(-1, 3), ycls.clamp(min=0).reshape(-1), reduction="none").reshape(ycls.shape)
    l2 = (ce * m2).sum() / m2.sum().clamp(min=1.0)
    return l1, l2


class SeqData:
    """把整個面板的輸入與標籤放到裝置上（客戶的列在面板裡連續）。X 約 N × 40 個 float32（5.9M 列約 1 GB）。"""

    def __init__(self, X: np.ndarray, y1: np.ndarray, ycls: np.ndarray, train_mask: np.ndarray, cust: np.ndarray, emb_rows: np.ndarray, device: torch.device):
        self.device, self.N, self.n_in = device, len(X), X.shape[1]
        self.X = torch.as_tensor(X, device=device)
        self.y1 = torch.as_tensor(y1.astype(np.float32), device=device)
        self.cls = torch.as_tensor(ycls.astype(np.int64), device=device)
        self.trm = torch.as_tensor(train_mask.astype(np.float32), device=device)
        self.cust = torch.as_tensor(cust.astype(np.int64), device=device)
        self.emb_rows = torch.as_tensor(emb_rows.astype(bool), device=device)
        self.ar = torch.arange(WINDOW, device=device)

    def batch(self, s: np.ndarray, e: np.ndarray, ss: np.ndarray):
        st, en, sst = (torch.as_tensor(a, device=self.device) for a in (s, e, ss))
        idx = st[:, None] + self.ar[None, :]
        valid = idx <= en[:, None]
        idc = torch.where(valid, idx, en[:, None])
        return idc, valid & (idx >= sst[:, None])


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def train_epoch(model: SeqNet, opt: torch.optim.Optimizer, D: SeqData, blocks, bs: int, rng: np.random.Generator) -> float:
    model.train()
    s, e, ss = blocks
    perm = rng.permutation(len(s))
    tot, nb = torch.zeros((), device=D.device), 0
    for i in range(0, len(perm), bs):
        b = perm[i:i + bs]
        idc, sc = D.batch(s[b], e[b], ss[b])
        lg1, lg3 = model(D.X[idc])
        m1 = sc.float() * D.trm[idc]
        ycl = D.cls[idc]
        l1, l2 = masked_losses(lg1, lg3, D.y1[idc], ycl, m1, m1 * (ycl >= 0).float())
        loss = l1 + LAMBDA_T2A * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        tot += loss.detach()
        nb += 1
    return float(tot / max(nb, 1))


@torch.no_grad()
def score(model: SeqNet, D: SeqData, blocks, bs: int = 512, want_emb: bool = False, n_cust: int = 0):
    """逐區塊評分。回傳 (p1 (N,)、p3 (N, 3)、嵌入平均 (n_cust, h) 或 None)；沒評分到的列是 NaN。"""
    model.eval()
    s, e, ss = blocks
    p1 = np.full(D.N, np.nan, np.float32)
    p3 = np.full((D.N, 3), np.nan, np.float32)
    esum = torch.zeros((n_cust, model.hidden), device=D.device) if want_emb else None
    ecnt = torch.zeros(n_cust, device=D.device) if want_emb else None
    i = 0
    while i < len(s):
        try:
            sl = slice(i, i + bs)
            idc, sc = D.batch(s[sl], e[sl], ss[sl])
            lg1, lg3, h = model(D.X[idc], return_hidden=True)
            rows = idc[sc]
            p1[rows.cpu().numpy()] = torch.sigmoid(lg1[sc]).cpu().numpy()
            p3[rows.cpu().numpy()] = torch.softmax(lg3[sc], -1).cpu().numpy()
            if want_emb:
                m = sc & D.emb_rows[idc]
                esum.index_add_(0, D.cust[idc][m], h[m].float())
                ecnt.index_add_(0, D.cust[idc][m], torch.ones(int(m.sum()), device=D.device))
            i += bs
        except RuntimeError as ex:  # CUDA 記憶體不足：批次減半，同一批重做
            if not is_oom(ex) or bs <= 16:
                raise
            torch.cuda.empty_cache()
            bs //= 2
            log(f"  評分 OOM，批次降為 {bs}")
    emb = (esum / ecnt.clamp(min=1.0)[:, None]).cpu().numpy() if want_emb else None
    return p1, p3, emb, (ecnt.cpu().numpy() if want_emb else None)


def val_logloss(p1: np.ndarray, y: np.ndarray, rows: np.ndarray) -> float:
    p = np.clip(p1[rows].astype(np.float64), EPS, 1 - EPS)
    return float(-(y[rows] * np.log(p) + (1 - y[rows]) * np.log1p(-p)).mean())


def train_model(D: SeqData, tr_spans: tuple, va_spans: tuple, val_rows: np.ndarray, y1: np.ndarray, hidden: int, layers: int, seed: int, max_epochs: int, tag: str,
                bs: int = BATCH) -> tuple[SeqNet, dict[str, Any]]:
    """tr_spans / va_spans = (lo, hi, floor)（每客戶）。以驗證期 T1 原始 log loss 早停，載回最佳 epoch。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SeqNet(D.n_in, hidden, layers).to(D.device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    va_blocks = make_blocks(*va_spans)
    best, best_state, best_ep, bad, lr = np.inf, None, -1, 0, LR
    hist: list[dict[str, float]] = []
    t0 = time.time()
    for ep in range(max_epochs):
        te0 = time.time()
        blocks = make_blocks(*tr_spans, first_len=rng.integers(1, STRIDE + 1, size=len(tr_spans[0])))
        while True:  # OOM → 批次減半，重跑這個 epoch
            try:
                loss = train_epoch(model, opt, D, blocks, bs, rng)
                break
            except RuntimeError as ex:
                if not is_oom(ex) or bs <= 16:
                    raise
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                bs //= 2
                log(f"  {tag} 訓練 OOM，批次降為 {bs}，重跑 epoch {ep}")
        p1, _, _, _ = score(model, D, va_blocks)
        vl = val_logloss(p1, y1, val_rows)
        hist.append({"epoch": ep, "train_loss": loss, "val_logloss": vl, "lr": lr, "seconds": time.time() - te0})
        log(f"  {tag} ep{ep:02d} train {loss:.5f} val {vl:.5f} lr {lr:.1e} ({time.time() - te0:.0f}s)")
        if vl < best - 1e-7:
            best, best_ep, bad, best_state = vl, ep, 0, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            lr *= 0.5
            for g in opt.param_groups:
                g["lr"] = lr
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, {"n_params": n_params, "best_epoch": best_ep, "best_val_logloss": best, "epochs_run": len(hist), "history": hist, "train_seconds": time.time() - t0, "final_batch": bs}


# ---------------------------------------------------------------------------------------------
# 客戶層級的區間（每客戶一段連續的列）
# ---------------------------------------------------------------------------------------------


def customer_index(cid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(客戶代碼 inv、每客戶第一列 r0、每客戶最後一列 r1)；cid 已排序。"""
    _, r0, inv, cnt = np.unique(cid, return_index=True, return_inverse=True, return_counts=True)
    return inv, r0, r0 + cnt - 1


def span(inv: np.ndarray, mask: np.ndarray, nc: int, contiguous: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """每客戶在 mask 為真的列中的第一列與最後一列（沒有 = −1）。要求每客戶的這些列是連續的。"""
    rows = np.flatnonzero(mask)
    first, last = np.full(nc, -1, np.int64), np.full(nc, -1, np.int64)
    if len(rows):
        c = inv[rows]
        uc, fi = np.unique(c, return_index=True)
        la = np.r_[fi[1:], len(c)] - 1
        first[uc], last[uc] = rows[fi], rows[la]
        ok = (last[uc] - first[uc] + 1) == np.bincount(c, minlength=nc)[uc]
        if contiguous and not ok.all():
            raise ValueError("客戶的列在這個切分裡不連續")
    return first, last


def spans_for(inv: np.ndarray, r0: np.ndarray, mask: np.ndarray, contiguous: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """回傳 (有列的客戶代碼, lo, hi, floor)。"""
    first, last = span(inv, mask, len(r0), contiguous)
    c = np.flatnonzero(first >= 0)
    return c, first[c], last[c], r0[c]


# ---------------------------------------------------------------------------------------------
# S11：嵌入 vs KYC 風險等級
# ---------------------------------------------------------------------------------------------


def ari_nmi(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """調整蘭德指數與（算術平均正規化的）互資訊，由列聯表算（和 sklearn 一致）。"""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    na, nb_ = ai.max() + 1, bi.max() + 1
    ct = np.bincount(ai * nb_ + bi, minlength=na * nb_).reshape(na, nb_).astype(np.float64)
    n = ct.sum()
    comb = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sij, sa, sb = comb(ct).sum(), comb(ct.sum(1)).sum(), comb(ct.sum(0)).sum()
    exp = sa * sb / comb(n)
    mx = (sa + sb) / 2.0
    ari = 1.0 if mx == exp else (sij - exp) / (mx - exp)
    pa, pb = ct.sum(1) / n, ct.sum(0) / n
    nz = ct > 0
    pij = ct / n
    mi = float((pij[nz] * np.log(pij[nz] / (pa[:, None] * pb[None, :])[nz])).sum())
    ha, hb = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(), -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    nmi = 1.0 if ha == 0 and hb == 0 else (mi / ((ha + hb) / 2.0) if (ha + hb) > 0 else 0.0)
    return float(ari), float(nmi)


def permuted_labels(labels: np.ndarray, rng: np.random.Generator, strata: np.ndarray | None) -> np.ndarray:
    if strata is None:
        return rng.permutation(labels)
    out = labels.copy()
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        out[ix] = labels[rng.permutation(ix)]
    return out


def alignment(cluster_labels: np.ndarray, risk: np.ndarray, strata: np.ndarray, perms: int = PERMS, seed: int = SEED) -> dict[str, Any]:
    """一組分群標籤對風險等級：ARI、NMI，與兩種置換虛無分布（全域、活躍度五分位內）的 95 百分位與單尾 p。"""
    ari, nmi = ari_nmi(cluster_labels, risk)
    res: dict[str, Any] = {"ari": ari, "nmi": nmi}
    rng = np.random.default_rng(seed)
    for name, st in (("global", None), ("within_activity_quintile", strata)):
        a, m = np.empty(perms), np.empty(perms)
        for i in range(perms):
            a[i], m[i] = ari_nmi(cluster_labels, permuted_labels(risk, rng, st))
        res[f"null_{name}"] = {"ari_p95": float(np.percentile(a, 95)), "ari_mean": float(a.mean()), "nmi_p95": float(np.percentile(m, 95)), "nmi_mean": float(m.mean()),
                               "p_value_ari": float((1 + (a >= ari).sum()) / (perms + 1)), "p_value_nmi": float((1 + (m >= nmi).sum()) / (perms + 1))}
    return res


def embedding_report(emb: np.ndarray, raw: np.ndarray, act: np.ndarray, risk: np.ndarray, ks: tuple[int, ...] = (4, 8)) -> dict[str, Any]:
    """emb：序列模型嵌入；raw：原始標準化行為特徵的客戶平均；act：活躍度（一維）。risk：確認的風險等級（0 到 3）。"""
    from sklearn.cluster import KMeans

    def std(x):
        x = np.asarray(x, np.float64)
        x = x.reshape(len(x), -1)
        sd = x.std(0)
        sd[sd == 0] = 1.0
        return (x - x.mean(0)) / sd

    strata = pd.qcut(pd.Series(act).rank(method="first"), 5, labels=False).to_numpy()
    out: dict[str, Any] = {"customers": int(len(risk)), "risk_counts": {int(k): int((risk == k).sum()) for k in np.unique(risk)}}
    for k in ks:
        entry: dict[str, Any] = {}
        for name, x in (("embedding", emb), ("baseline_B_raw_features", raw), ("baseline_A_activity_only", act)):
            lab = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(std(x))
            entry[name] = alignment(lab, risk, strata)
            entry[name]["cluster_sizes"] = np.bincount(lab, minlength=k).tolist()
        out[f"k{k}"] = entry
    e = out["k4"]["embedding"]
    if e["ari"] > e["null_within_activity_quintile"]["ari_p95"]:
        verdict = "aligned_beyond_activity"
    elif e["ari"] > e["null_global"]["ari_p95"]:
        verdict = "activity_only"
    else:
        verdict = "no_alignment"
    out["verdict_k4"] = verdict
    return out


# ---------------------------------------------------------------------------------------------
# 基線（重新擬合，才有逐列預測可以配對）
# ---------------------------------------------------------------------------------------------


def t1_baselines(panel: pd.DataFrame, tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """M1v、M2v、M4：回傳 {名稱: (原始分數, 重校後機率)}（測試列）與資訊。步驟與 far_models.run_t1 相同。"""
    y = panel["y_trade"].to_numpy()
    p0 = float(y[tr].mean())
    pv = float(y[va].mean())
    k, n = panel["own_k"].to_numpy(), panel["own_n"].to_numpy()
    a, _ = fm.pick_beta(y[va], k[va], n[va], p0)
    own = lambda ix: (k[ix] + a * p0) / (n[ix] + a)  # noqa: E731
    raw_te = own(te)
    preds = {"M1v": (np.full(len(te), pv), np.full(len(te), pv)), "M2v": (raw_te, fm.iso_fit(own(va), y[va]).predict(raw_te))}
    X = panel[fm.BEH].to_numpy(np.float32)
    bst, bi = fm.fit_gbm(X[tr], y[tr], X[va], y[va], fm.BEH)
    raw_va, raw_te4 = bst.predict(X[va], num_iteration=bi), bst.predict(X[te], num_iteration=bi)
    preds["M4"] = (raw_te4, fm.iso_fit(raw_va, y[va]).predict(raw_te4))
    return preds, {"beta_strength": a, "m4_rounds": bi}


def t2a_baselines(panel: pd.DataFrame, reps: int) -> dict[str, Any]:
    """T2a 的 B、O（Dirichlet 自己的歷史）、G（GBM 多類）；步驟與 far_models.run_t2 的 T2a 相同。回傳預測、列號與基準。"""
    ycls = panel["y_class"].to_numpy()
    split = panel["split1"].to_numpy()
    rows = ycls >= 0
    tr, va, te = (np.flatnonzero((split == s) & rows) for s in (0, 1, 2))
    Y = np.eye(3)[np.maximum(ycls, 0)]
    counts = panel[["cum_buyonly", "cum_sellonly", "cum_both"]].to_numpy(np.float64)
    prior = Y[tr].mean(0)
    res = {a: float(-(Y[va] * np.log(np.clip(fm.dirichlet_own(counts[va], prior, a), EPS, 1))).sum(1).mean()) for a in fm.DIRICHLET_GRID}
    a_best = min(res, key=res.get)
    preds = {"B": np.tile(prior, (len(te), 1)), "O": fm.dirichlet_own(counts[te], prior, a_best)}
    X = panel[fm.BEH].to_numpy(np.float32)
    bst, bi = fm.fit_gbm(X[tr], ycls[tr], X[va], ycls[va], fm.BEH, objective="multiclass", num_class=3)
    preds["G"] = bst.predict(X[te], num_iteration=bi)
    return {"tr": tr, "va": va, "te": te, "Y": Y, "preds": preds, "info": {"dirichlet_strength": a_best, "gbm_rounds": bi, "rows": {"train": len(tr), "val": len(va), "test": len(te)}}}


# ---------------------------------------------------------------------------------------------
# 一個流程（A 或 B）
# ---------------------------------------------------------------------------------------------


def pick_device(arg: str) -> torch.device:
    if arg != "cpu" and torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if arg == "cuda" or free >= MIN_FREE_GB * 2**30:
            torch.cuda.set_per_process_memory_fraction(MEM_FRACTION)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            return torch.device("cuda")
        log(f"GPU 可用記憶體只有 {free / 2**30:.1f} GB（< {MIN_FREE_GB}），改用 CPU")
    return torch.device("cpu")


def mem_stats(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {}
    return {"max_allocated_gb": torch.cuda.max_memory_allocated() / 2**30, "max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}


def build_flow_data(panel: pd.DataFrame, ok_tr: np.ndarray, ok_te: np.ndarray, device: torch.device):
    """該流程的列集合、Prep（只用該流程的訓練列）、裝置上的資料。"""
    tr, va, te = fm.split_rows(panel, ok_tr, ok_te)
    prep = fm.Prep(fm.BEH).fit(panel[fm.BEH].to_numpy(np.float32)[tr])
    X = build_inputs(panel, prep)
    inv, r0, r1 = customer_index(panel["cid"].to_numpy())
    trm = np.zeros(len(panel), bool)
    trm[tr] = True
    emb_rows = (panel["split1"].to_numpy() == 2)
    D = SeqData(X, panel["y_trade"].to_numpy(), panel["y_class"].to_numpy(), trm, inv, emb_rows, device)
    return {"tr": tr, "va": va, "te": te, "prep": prep, "X": X, "D": D, "inv": inv, "r0": r0, "r1": r1, "trm": trm}


def spans_train_val(fd: dict[str, Any], panel_len: int) -> tuple[tuple, tuple, np.ndarray]:
    inv, r0 = fd["inv"], fd["r0"]
    m_tr, m_va = np.zeros(panel_len, bool), np.zeros(panel_len, bool)
    m_tr[fd["tr"]] = True
    m_va[fd["va"]] = True
    _, lo, hi, fl = spans_for(inv, r0, m_tr)
    _, vlo, vhi, vfl = spans_for(inv, r0, m_va)
    return (lo, hi, fl), (vlo, vhi, vfl), fd["va"]


def run_tune(panel: pd.DataFrame, hold: np.ndarray, device: torch.device, max_epochs: int) -> dict[str, Any]:
    """§14.3：只用非 holdout 群的訓練列訓練、驗證列評分；不讀任何測試列。"""
    log("調參（只用非 holdout 群的訓練與驗證列，不讀測試列）")
    fd = build_flow_data(panel, ~hold, hold, device)
    tr_sp, va_sp, val_rows = spans_train_val(fd, len(panel))
    y1 = panel["y_trade"].to_numpy()
    res = []
    for h, nl in GRID:
        t0 = time.time()
        _, info = train_model(fd["D"], tr_sp, va_sp, val_rows, y1, h, nl, SEED, max_epochs, f"tune h{h} L{nl}")
        res.append({"hidden": h, "layers": nl, "val_logloss": info["best_val_logloss"], "best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"], "n_params": info["n_params"],
                    "train_seconds": time.time() - t0})
        log(f"  → h={h} layers={nl}: val log loss {info['best_val_logloss']:.5f}")
    best = min(res, key=lambda r: r["val_logloss"])
    out = {"grid": res, "chosen": {"hidden": best["hidden"], "layers": best["layers"]}, "gpu_memory": mem_stats(device), "val_rows": int(len(val_rows)),
           "note": "調參只用非 holdout 群的訓練與驗證列；沒有讀任何測試列"}
    del fd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def month_table(panel: pd.DataFrame, te: np.ndarray, y: np.ndarray, cols: dict[str, np.ndarray]) -> dict[str, Any]:
    month = panel["week_end"].dt.to_period("M").astype(str).to_numpy()[te]
    df = pd.DataFrame({"month": month, "obs": y[te], **cols}).groupby("month").mean()
    return {m: {k: float(v) for k, v in r.items()} for m, r in df.iterrows()}


def bins_outside(rel: list[dict[str, float]]) -> dict[str, int]:
    out = sum(1 for b in rel if b["mean_pred"] > 0 and not (0.8 <= b["mean_obs"] / b["mean_pred"] <= 1.25))
    return {"bins": len(rel), "outside_0.8_1.25": out}


def run_flow(panel: pd.DataFrame, label: str, ok_tr: np.ndarray, ok_te: np.ndarray, cfg_net: tuple[int, int], seeds: tuple[int, ...], device: torch.device, reps: int, max_epochs: int,
             full: bool, ref: dict[str, Any] | None) -> dict[str, Any]:
    """full = True（流程 A）：另做 T2a、嵌入、週區塊 bootstrap。"""
    log(f"{label}：基線（CPU）")
    tr, va, te = fm.split_rows(panel, ok_tr, ok_te)
    y = panel["y_trade"].to_numpy()
    t0 = time.time()
    base, binfo = t1_baselines(panel, tr, va, te)
    log(f"  基線完成（{time.time() - t0:.0f} 秒）")
    yt = y[te]
    boot = fm.Boot(panel["cluster"].to_numpy()[te], reps)
    out: dict[str, Any] = {"info": {"rows": {"train": len(tr), "val": len(va), "test": len(te)}, "positive_rate": {"train": float(y[tr].mean()), "val": float(y[va].mean()), "test": float(yt.mean())},
                                    "test_customers": int(np.unique(panel["cid"].to_numpy()[te]).size), "test_clusters": boot.K, **binfo}}
    metrics = {n: fm.binary_metrics(boot, yt, p, r) for n, (r, p) in base.items()}
    if ref is not None:  # 重現階段 1
        chk = {}
        for nm in ("M4", "M2v"):
            old = ref["models"][nm]["logloss"]["value"]
            chk[nm] = {"phase1": old, "now": metrics[nm]["logloss"].point, "abs_diff": abs(old - metrics[nm]["logloss"].point)}
        out["reproduction_check"] = chk
        log(f"  重現檢查 M4：階段 1 {chk['M4']['phase1']:.5f}、現在 {chk['M4']['now']:.5f}")

    fd = build_flow_data(panel, ok_tr, ok_te, device)
    D = fd["D"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tr_sp, va_sp, val_rows = spans_train_val(fd, len(panel))
    # 最終評分的區塊：驗證與測試列
    m_eval = np.zeros(len(panel), bool)
    m_eval[va] = True
    m_eval[te] = True
    _, elo, ehi, efl = spans_for(fd["inv"], fd["r0"], m_eval, contiguous=False)
    eval_blocks = make_blocks(elo, ehi, efl)
    hidden, layers = cfg_net
    seed_res: dict[int, dict[str, Any]] = {}
    emb = None
    for sd in seeds:
        model, info = train_model(D, tr_sp, va_sp, val_rows, y, hidden, layers, sd, max_epochs, f"{label} seed{sd}")
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "hidden": hidden, "layers": layers, "n_in": D.n_in}, WEIGHTS_DIR / f"{'A' if full else 'B'}_seed{sd}.pt")
        want = full and sd == seeds[0]
        p1, p3, e_mat, e_cnt = score(model, D, eval_blocks, want_emb=want, n_cust=len(fd["r0"]))
        if want:
            emb = (e_mat, e_cnt)
        raw_va, raw_te = p1[va].astype(np.float64), p1[te].astype(np.float64)
        iso = fm.iso_fit(raw_va, y[va])
        seed_res[sd] = {"raw_va": raw_va, "raw_te": raw_te, "cal_te": iso.predict(raw_te), "p3": p3, "info": info}
        log(f"  seed{sd}：{info['train_seconds']:.0f} 秒，最佳 epoch {info['best_epoch']}，val {info['best_val_logloss']:.5f}")
        del model
    out["training"] = {str(sd): {k: v for k, v in r["info"].items()} for sd, r in seed_res.items()}
    out["gpu_memory"] = mem_stats(device)
    # ---- 集成（探索）----
    ens_va = np.mean([r["raw_va"] for r in seed_res.values()], 0)
    ens_te = np.mean([r["raw_te"] for r in seed_res.values()], 0)
    ens_cal = fm.iso_fit(ens_va, y[va]).predict(ens_te)
    preds = {f"S{sd}": (r["raw_te"], r["cal_te"]) for sd, r in seed_res.items()}
    preds["S_ens"] = (ens_te, ens_cal)
    metrics |= {n: fm.binary_metrics(boot, yt, p, r) for n, (r, p) in preds.items()}
    out["models"] = {n: fm.summarize(m) for n, m in metrics.items()}
    prim = f"S{seeds[0]}"
    comps = {}
    for sd in seeds:
        for b in ("M4", "M2v"):
            comps[f"S{sd}_vs_{b}"] = fm.compare(metrics[b], metrics[f"S{sd}"])
    comps["S_ens_vs_M4"] = fm.compare(metrics["M4"], metrics["S_ens"])
    out["comparisons"] = comps
    ece_diff = metrics[prim]["ece"] - metrics["M4"]["ece"]
    out["S10"] = {"ece_diff_seq_minus_M4": ece_diff.to_dict(), "noninferior_margin": 0.0005, "bins_seq": bins_outside(out["models"][prim]["reliability"]), "bins_M4": bins_outside(out["models"]["M4"]["reliability"]),
                  "S5_ece_threshold_10pct_of_rate": 0.1 * float(yt.mean()), "ece_seq": out["models"][prim]["ece"], "ece_M4": out["models"]["M4"]["ece"]}
    out["seed_logloss"] = {f"S{sd}": metrics[f"S{sd}"]["logloss"].point for sd in seeds}
    if full:
        wb = fm.Boot(panel["week"].to_numpy()[te], reps, seed=SEED + 1)

        def ll(p):
            p = np.clip(p, EPS, 1 - EPS)
            return wb.mean(-(yt * np.log(p) + (1 - yt) * np.log1p(-p)))

        out["week_block_bootstrap_logloss_gain"] = {f"{prim}_vs_M4": (ll(base["M4"][1]) - ll(preds[prim][1])).to_dict(), f"{prim}_vs_M2v": (ll(base["M2v"][1]) - ll(preds[prim][1])).to_dict()}
        out["monthly_mean_test"] = month_table(panel, te, y, {"M4": base["M4"][1], prim: preds[prim][1]})
        # 各風險等級（確認的）平均預測
        conf = (panel["kyc_risk_pred"].to_numpy()[te] == 0) & (panel["kyc_risk_na"].to_numpy()[te] == 0)
        risk_te = np.where(conf, panel["kyc_risk"].to_numpy()[te], -1)
        out["by_risk_test"] = {fm.RISK_NAME.get(r, "predicted_or_NA"): {"n": int((risk_te == r).sum()), "obs": float(yt[risk_te == r].mean()), "M4": float(base["M4"][1][risk_te == r].mean()),
                                                                          prim: float(preds[prim][1][risk_te == r].mean())} for r in (0, 1, 2, 3, -1) if (risk_te == r).any()}
        # T2a
        out["T2a"] = run_t2a_compare(panel, seed_res, seeds, reps)
        # S11
        out["S11_embedding_vs_kyc"] = run_s11(panel, fd, emb)
    del fd, D
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_t2a_compare(panel: pd.DataFrame, seed_res: dict[int, dict[str, Any]], seeds: tuple[int, ...], reps: int) -> dict[str, Any]:
    log("T2a：基線與比較")
    b = t2a_baselines(panel, reps)
    te = b["te"]
    Y = b["Y"][te]
    boot = fm.Boot(panel["cluster"].to_numpy()[te], reps, seed=SEED + 4)
    P = dict(b["preds"])
    for sd in seeds:
        p3 = seed_res[sd]["p3"][te]
        if np.isnan(p3).any():
            raise ValueError("T2a 測試列有沒評分到的位置")
        P[f"S{sd}"] = p3.astype(np.float64)
    mets = {n: fm.mc_metrics(boot, Y, p, False) for n, p in P.items()}
    prim = f"S{seeds[0]}"
    comps = {f"{prim}_vs_G": {"logloss_gain": (mets["G"]["logloss"] - mets[prim]["logloss"]).to_dict(), "brier_gain": (mets["G"]["brier"] - mets[prim]["brier"]).to_dict()},
             f"{prim}_vs_O": {"logloss_gain": (mets["O"]["logloss"] - mets[prim]["logloss"]).to_dict(), "brier_gain": (mets["O"]["brier"] - mets[prim]["brier"]).to_dict()}}
    return {"info": b["info"], "models": {n: {**{k: v.to_dict() for k, v in m.items()}, "ece_per_class": fm.class_ece(Y, P[n])} for n, m in mets.items()}, "comparisons": comps,
            "note": "早停看 T1 的驗證 log loss，T2a 頭只是跟著訓練（探索）；T2a 不校準"}


def run_s11(panel: pd.DataFrame, fd: dict[str, Any], emb: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
    log("S11：嵌入對風險等級")
    e_mat, e_cnt = emb
    inv = fd["inv"]
    split = panel["split1"].to_numpy()
    rows = np.flatnonzero(split == 2)
    _, last_row = span(inv, split == 2, len(fd["r0"]))
    conf = (panel["kyc_risk_pred"].to_numpy() == 0) & (panel["kyc_risk_na"].to_numpy() == 0)
    cust = np.flatnonzero((last_row >= 0) & (e_cnt > 0))
    last = last_row[cust]
    sel = conf[last]
    cust, last = cust[sel], last[sel]
    risk = panel["kyc_risk"].to_numpy()[last].astype(int)
    # 活躍度與原始特徵的客戶平均（測試期的列）
    sub = pd.DataFrame(fd["X"][rows][:, : fd["X"].shape[1] - len(ACTION_COLS)])
    sub["c"] = inv[rows]
    sub["act"] = panel["act_wk_13w"].to_numpy()[rows]
    g = sub.groupby("c").mean()
    g = g.loc[cust]
    act = g["act"].to_numpy()
    raw = g.drop(columns="act").to_numpy()
    rep = embedding_report(e_mat[cust], raw, act, risk)
    rep["definition"] = "最後一層 GRU 隱藏狀態，取客戶測試期所有評分列的平均；風險 = 測試期最後一列的確認風險等級；活躍度 = 測試期 act_wk_13w 平均；k = 4（另報 8）；置換 1000 次"
    return rep


# ---------------------------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------------------------


def holdout_mask(panel: pd.DataFrame) -> np.ndarray:
    """和 far_models.main 相同的抽法（種子 42、20% 的群）。"""
    clusters = np.sort(panel["cluster"].unique())
    rng = np.random.default_rng(fm.SEED)
    hold = set(rng.choice(clusters, size=int(round(fm.HOLDOUT_FRAC * len(clusters))), replace=False).tolist())
    fp.check_holdout("phase1_holdout", hold, len(clusters))  # 完整面板上和鎖定檔核對
    return panel["cluster"].isin(hold).to_numpy()


def load_panel(pdir: Path) -> pd.DataFrame:
    panel = pd.read_parquet(pdir / "panel.parquet")
    if not (panel["cid"].is_monotonic_increasing and (panel.groupby("cid")["week"].diff().dropna() == 1).all()):
        panel = panel.sort_values(["cid", "week"]).reset_index(drop=True)
    return panel


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 序列模型（docs/far-trans-model.md 第二階段）")
    ap.add_argument("--stage", choices=["tune", "final", "all"], default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--flows", default="A,B")
    ap.add_argument("--panel-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--confirm-final", action="store_true", help="確認要評估 2022 測試期（--stage final／all 需要；tune 只用驗證期）")
    args = ap.parse_args()
    if args.stage in ("final", "all"):
        fm.require_confirm_final(ap, args.confirm_final, f"far_seq.py --stage {args.stage} ")
    pdir = Path(args.panel_dir) if args.panel_dir else fp.OUT_DIR / ("quick" if args.quick else "")
    reps = args.reps or (200 if args.quick else 2000)
    max_epochs = args.max_epochs or (3 if args.quick else MAX_EPOCHS)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    out_path = Path(args.out) if args.out else (pdir / "far_seq_quick.json" if args.quick else OUT_JSON)
    tune_path = (pdir / "far_seq_tune_quick.json") if args.quick else (WEIGHTS_DIR / "tune.json")
    device = pick_device(args.device)
    log(f"裝置：{device}" + (f"（{torch.cuda.get_device_name(0)}，記憶體上限 {MEM_FRACTION:.0%}）" if device.type == "cuda" else ""))
    t_start = time.time()
    panel = load_panel(pdir)
    hold = holdout_mask(panel)
    log(f"面板 {len(panel):,} 列、{panel['cid'].nunique():,} 位客戶、群 {panel['cluster'].nunique():,}、holdout 群 {panel.loc[hold, 'cluster'].nunique():,}")
    results: dict[str, Any] = {"config": {"seeds": list(seeds), "window": WINDOW, "burn_in": BURN, "stride": STRIDE, "lambda_t2a": LAMBDA_T2A, "lr": LR, "weight_decay": WEIGHT_DECAY, "dropout": DROPOUT,
                                           "batch": BATCH, "max_epochs": max_epochs, "patience": PATIENCE, "grid": GRID, "bootstrap_reps": reps, "quick": args.quick,
                                           "device": str(device), "torch": torch.__version__, "features": {"behaviour_incl_market": fm.BEH, "actions": ACTION_COLS}}}
    if args.stage in ("tune", "all"):
        t0 = time.time()
        tune = run_tune(panel, hold, device, max_epochs)
        tune["seconds"] = time.time() - t0
        tune_path.parent.mkdir(parents=True, exist_ok=True)
        tune_path.write_text(json.dumps(fm.rj(tune), ensure_ascii=False, indent=1), encoding="utf-8")
        results["tune"] = tune
        log(f"選定：{tune['chosen']}（寫到 {tune_path}）")
    if args.stage in ("final", "all"):
        tune = json.loads(tune_path.read_text(encoding="utf-8"))
        results["tune"] = tune
        net = (int(tune["chosen"]["hidden"]), int(tune["chosen"]["layers"]))
        ref_path = fm.OUT_JSON
        ref = json.loads(ref_path.read_text(encoding="utf-8")) if (ref_path.exists() and not args.quick) else None
        everyone = np.ones(len(panel), bool)
        flows = args.flows.split(",")
        if "A" in flows:
            results["flow_A_all_customers"] = run_flow(panel, "流程 A", everyone, everyone, net, seeds, device, reps, max_epochs, True, ref["T1_main_all_customers"] if ref else None)
            write(out_path, results)
        if "B" in flows:
            results["flow_B_unseen_clusters"] = run_flow(panel, "流程 B", ~hold, hold, net, seeds, device, reps, max_epochs, False, ref["T1_holdout_unseen_clusters"] if ref else None)
            write(out_path, results)
    results["config"]["runtime_seconds"] = round(time.time() - t_start)
    if device.type == "cuda":
        results["config"]["final_gpu_memory"] = mem_stats(device)
    write(out_path, results)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log(f"完成：{out_path}（{time.time() - t_start:.0f} 秒）")
    return 0


def write(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fm.rj(results), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
