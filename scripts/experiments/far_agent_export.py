"""FAR-Trans 階段 7 的匯出：重擬合階段 6 的主要設計（LOCKED），把有交易的列上各層（規則、模型、L0）的完整機率向量匯出成 JSONL，
並建立代理人 prompt 用的結構化脈絡（只含第 t 週以前的資訊）。階段 6 的程式（far_joint 等）只 import、不修改。

    uv run --with scikit-learn --with lightgbm --with pyarrow --with psutil python scripts/experiments/far_agent_export.py val
    uv run --with scikit-learn --with lightgbm --with pyarrow --with psutil python scripts/experiments/far_agent_export.py repro --n N --seed S

val   ：驗證期（2021H2，main 非 DH）。階段 = val（週奇偶交叉擬合，和階段 6 的驗證期報告完全一樣）。斷言不碰 split 2。
repro ：重現檢查（獨立指令，會碰 2022）：用 test 階段的路徑（訓練 → 驗證期校準 → 2022 評估）匯出 2022 main 的有交易列，
        算出條件負對數似然，和階段 6 已公布的 4.016（模型）、4.607（規則）比，容差 0.005。除了這兩個數字，不印任何 2022 的東西。
        逐列、逐階段另外斷言「匯出的向量算出的對數機率 = 階段 6 的 run_conditional 的 lp」（容差 1e-6，不印數字，不符就中止）。
        接著依 --seed、--n 抽 2022 的樣本（每群最多一列）寫檔，只印列數與雜湊。

輸出在 outputs/far_agent/（不進 git）。
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 必須在 import numpy 之前
    os.environ.setdefault(_v, "5")

import argparse  # noqa: E402
import gzip  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behavior_profile_far as bpf  # noqa: E402  （遮蔽用的資產代碼，和 5.16 同一套；只 import）
import far_agent as fa  # noqa: E402
import far_joint as fj  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402

OUT_DIR = fa.OUT_DIR
PUBLISHED = {"model": 4.016, "rule": 4.607}  # 階段 6 第二步已公布的測試期（main）條件負對數似然，docs/far-trans-joint.md 第 16.1 節
REPRO_TOL = 0.005
EPS = fj.EPS_FLOOR
N_CTX_VAL = 600  # 驗證期替代抽樣的前幾列建立 prompt 脈絡
VAL_SEED = 20261118


QUIET = False  # repro 指令：不印任何 2022 的細節（列數、計數等），只印重現的兩個數字


def log(msg: str) -> None:
    if not QUIET:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# 擷取階段 6 擬合出來的東西（不改 far_joint：在執行期包住幾個函式）
# ---------------------------------------------------------------------------------------------


class Capture:
    """包住 fm.fit_gbm、fn.fit_ranker、fj.choice_calibrate，記下呼叫與結果。離開時還原。"""

    def __init__(self) -> None:
        self.gbm: list[dict[str, Any]] = []
        self.ranker: list[Any] = []
        self.calib: list[dict[str, Any]] = []

    def __enter__(self) -> "Capture":
        self._o = (fm.fit_gbm, fn.fit_ranker, fj.choice_calibrate)
        sig = inspect.signature(self._o[2])

        def fit_gbm(*a, **k):
            r = self._o[0](*a, **k)
            names = k.get("names", a[4] if len(a) > 4 else None)
            self.gbm.append({"names": list(names), "objective": k.get("objective", "binary"), "num_class": k.get("num_class"), "booster": r[0], "it": r[1]})
            return r

        def fit_ranker(*a, **k):
            r = self._o[1](*a, **k)
            self.ranker.append(fn._Booster(r[0], r[1]))
            return r

        def choice_calibrate(*a, **k):
            self.calib.append(dict(sig.bind(*a, **k).arguments))
            return self._o[2](*a, **k)

        fm.fit_gbm, fn.fit_ranker, fj.choice_calibrate = fit_gbm, fit_ranker, choice_calibrate
        return self

    def __exit__(self, *exc) -> None:
        fm.fit_gbm, fn.fit_ranker, fj.choice_calibrate = self._o


def unfloor(p: np.ndarray) -> np.ndarray:
    """地板的反函數：(p − ε)/(1 − Kε)，最後一軸是選項。"""
    k = p.shape[-1]
    return np.maximum((p - EPS) / (1.0 - k * EPS), 0.0)


# ---------------------------------------------------------------------------------------------
# 校準參數（照 fj.choice_calibrate 的 fit_apply 逐行對應，單位 = 校準期的選項集統計）
# ---------------------------------------------------------------------------------------------


def fit_choice_params(call: dict[str, Any], rule: str, cal_idx: np.ndarray) -> dict[str, Any]:
    st = call["st"]
    cert = call.get("certain_other")
    cert = np.zeros(len(st["in_set"]), bool) if cert is None else cert
    in_set, n_cand = st["in_set"], st["n_cand"]
    ci = cal_idx[~cert[cal_idx]]
    n_oc = call["n_other_cats"]
    q, shares = fj.other_gate(~in_set[ci], call["cat_other"][ci], n_oc)
    j = fj.softmax_pick(st["s_true"][ci], st["logz"][ci], in_set[ci] & (n_cand[ci] > 0))
    bucket = call["bucket"]
    bk = bucket[ci] if bucket is not None else np.zeros(len(ci), np.int64)
    ok = in_set[ci]
    rc = fj.RankCal(call["K"], call["n_buckets"]).fit(bk[ok], st[f"b_{rule}"][ci][ok], st[f"g_{rule}"][ci][ok])
    return {"q": float(q), "shares": np.asarray(shares, np.float64), "T": float(fj.TEMPS[int(j)]), "rc": rc}


def params_by_parity(call: dict[str, Any], rule: str) -> dict[Any, dict[str, Any]]:
    cal, week = call["cal_idx"], call["week"]
    if call["crossfit"]:
        return {a: fit_choice_params(call, rule, cal[week[cal] % 2 != a]) for a in (0, 1)}
    return {None: fit_choice_params(call, rule, cal)}


def seg_softmax(s: np.ndarray, u: np.ndarray, n_units: int, T: float) -> np.ndarray:
    """各單位內的 softmax(s/T)（u 非遞減）。"""
    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]]) if len(u) else np.zeros(0, np.int64)
    m = np.full(n_units, -np.inf)
    if len(u):
        m[u[starts]] = np.maximum.reduceat(s, starts)
    z = np.exp((s - m[u]) / T)
    Z = np.bincount(u, weights=z, minlength=n_units)
    return z / Z[u]


def pair_bg(prep: "fn.RankPrep", n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    """RankPrep 的（嚴格排在前面的列數 b、平手區段大小 g）換回原本的列次序。"""
    b, g = np.zeros(n_pairs, np.int64), np.zeros(n_pairs, np.int64)
    if not prep.empty:
        b[prep.order], g[prep.order] = prep.b_row, prep.g_row
    return b, g


# ---------------------------------------------------------------------------------------------
# 資產代碼（遮蔽）
# ---------------------------------------------------------------------------------------------


def asset_tables(ctx: "fn.Ctx", ai: pd.DataFrame) -> tuple[list[str], list[str]]:
    """資產編號 → 遮蔽代碼與描述（和 5.16 同一套：代碼依 ISIN 的 sha256 排序後編號）。資產表沒有的 ISIN 用 U 開頭的代碼。"""
    a = bpf.build_assets(ai)
    codes, desc = [], []
    extra = 0
    for isin in ctx.isins:
        if isin in a.code:
            codes.append(a.code[isin])
            desc.append(a.desc[isin])
        else:
            extra += 1
            codes.append(f"U{extra:03d}")
            desc.append("other")
    if len(set(codes)) != len(codes):
        raise AssertionError("資產代碼重複")
    return codes, desc


# ---------------------------------------------------------------------------------------------
# 匯出
# ---------------------------------------------------------------------------------------------


def export_period(jd: "fj.JointData", p1: "fj.RowP1", per: "fj.Period", codes: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """有交易的列（main = 非 DH、評估期）→ 每列各層的完整機率向量。回傳（列, 附屬資料），並斷言和 run_conditional 的 lp 逐列一致。"""
    o, n = jd.out, jd.n
    rows = np.flatnonzero(per.ev & ~jd.is_dh & (jd.y_trade == 1))
    log(f"匯出 {len(rows):,} 列（main 有交易）；階段 {per.name}，crossfit={per.crossfit}")
    lk = fj.LOCKED
    with Capture() as cap:
        cond = fj.run_conditional(jd, p1, per, False, lk)
    log("run_conditional 完成（階段 6 自己的 lp 當對照）")
    lp = cond["lp"]
    # ---- S2（來自 run_conditional）----
    pr2, P2 = cond["P2"]
    pos2 = np.searchsorted(pr2, rows)
    if not np.array_equal(pr2[pos2], rows):
        raise AssertionError("S2 的預測列不涵蓋有交易的列")
    s2 = {t: unfloor(P2[k][pos2]) for t, k in (("L0", "L0"), ("R", "L1"), ("M", "model"))}
    # ---- S4（有交易的列都要；run_conditional 只給有買進的列）----
    tr_buy = o.has_buy & per.train
    edges = fj.amount_edges(np.log(o.buy_amt[tr_buy]))
    y4 = fj.amount_bin(o.buy_amt, edges).astype(np.int64)
    c4 = fj.own_counts(fj.amount_bin(jd.B.ravel(), edges).reshape(jd.B.shape), fj.S4_BINS, jd.cid, jd.week)
    x4 = lambda r: np.hstack([jd.beh[r], jd.amt_feat[r]])  # noqa: E731
    r4 = fj.tab_stage("S4", jd, per, x4, [*fm.BEH, *fl.AMT], y4, o.has_buy, c4, fj.S4_BINS, rows, lk["S4"]["model"])
    s4 = {t: unfloor(r4["P"][k]) for t, k in (("L0", "L0"), ("R", "L1"), ("M", "model"))}
    pr4, P4 = cond["P4"]
    sub = np.searchsorted(rows, pr4[np.isin(pr4, rows)])
    if not np.allclose(P4["model"][np.isin(pr4, rows)], r4["P"]["model"][sub], atol=1e-9):
        raise AssertionError("S4 重新擬合的模型機率和 run_conditional 不同")
    # ---- S6（規則層每列一個向量；模型層每檔持股一個向量）----
    pop6 = jd.s6_bin >= 0
    y6 = jd.s6_bin.astype(np.int64)
    x6 = lambda r: np.hstack([jd.beh[r], fj.holding_feats(jd, p1, r, jd.prim_pos[r])])  # noqa: E731
    with Capture() as cap6:
        r6 = fj.tab_stage("S6", jd, per, x6, fj.S5_NAMES, y6, pop6, fj.s6_counts(jd), 3, rows, lk["S6"]["model"])
    b6 = [g for g in cap6.gbm if g["objective"] == "multiclass" and g["num_class"] == 3][-1]
    s6_rule, s6_l0 = unfloor(r6["P"]["L1"]), unfloor(r6["P"]["L0"])
    # ---- 持股的 pair 與 S5 ----
    nh = jd.n_hold[rows]
    u5, p5 = fj.s5_pairs(jd, rows)
    X5 = fj.s5_matrix(jd, p1, rows, u5, p5)
    b5 = [g for g in cap.gbm if g["objective"] == "binary" and g["names"] == fj.S5_NAMES][-1]
    sc5 = b5["booster"].predict(X5, num_iteration=b5["it"], raw_score=True)
    keys5 = fj.s5_rule_keys(jd, p1, rows, u5, p5)
    call5 = cap.calib[1]  # S5 的校準：[選規則, 正式]
    if call5["n_other_cats"] != 1:
        raise AssertionError("擷取到的校準呼叫順序不如預期（S5）")
    rule5 = lk["S5"]["rule"]
    par5 = params_by_parity(call5, rule5)
    X6 = np.hstack([jd.beh[rows[u5]], fj.holding_feats(jd, p1, rows[u5], p5)])
    s6_model_pairs = b6["booster"].predict(X6, num_iteration=b6["it"]).reshape(-1, 3)
    # S6 模型層在真實持股的 pair 上，要和 tab_stage 回傳的一致
    truth_pair = p5 == jd.prim_pos[rows][u5]
    ur = u5[truth_pair]
    if not np.allclose(floor6(s6_model_pairs[truth_pair]), r6["P"]["model"][ur], atol=1e-9):
        raise AssertionError("S6 重新預測的模型機率和 tab_stage 不同")
    in_pos = jd.prim_pos >= 0
    tr5 = np.flatnonzero(o.has_sell & per.train & (jd.n_hold >= 1))
    q05 = float((~in_pos[tr5]).mean())
    q05 = (q05 * len(tr5) + 0.5) / (len(tr5) + 1.0)
    s5_vec = s5_vectors(jd, rows, u5, sc5, keys5[rule5], nh, par5, q05)
    # ---- S3 ----
    call3 = cap.calib[3]
    if call3["n_other_cats"] != 3:
        raise AssertionError("擷取到的校準呼叫順序不如預期（S3）")
    rule3 = lk["S3"]["rule"]
    par3 = params_by_parity(call3, rule3)
    cm = p1.tabs.candidate_matrix(fj.N_BACK, p1.ctx.price)
    cat_prim = np.where(o.has_buy, jd.cat_of[np.maximum(o.buy_prim, 0)], -1).astype(np.int64)
    in_cand = np.zeros(jd.n, bool)
    in_cand[o.has_buy] = cm[o.buy_prim[o.has_buy], jd.week[o.has_buy]]
    tr3 = np.flatnonzero(o.has_buy & per.train)
    q03, sh03 = fj.other_gate(~in_cand[tr3], cat_prim[tr3], 3)
    s3_vec, n_empty = s3_vectors(jd, p1, rows, cap.ranker[-1], rule3, par3, q03, sh03)
    log(f"S3 掃描完成（沒有候選的列 {n_empty}）")
    # ---- 組裝 ----
    out: list[dict[str, Any]] = []
    for k, r in enumerate(rows):
        h0, h1 = np.searchsorted(u5, k, "left"), np.searchsorted(u5, k, "right")
        hold = [codes[a] for a in jd.H.isin[p5[h0:h1]]]
        cidx, vR3, vM3, vL3 = s3_vec[k]
        has_b, has_s = bool(o.has_buy[r]), bool(o.has_sell[r])
        truth: dict[str, Any] = {"S2": fj.S2_CHOICES[int(jd.y_class[r])], "S3": None, "S4": None, "S5": None, "S6": None}
        if has_b:
            a = int(o.buy_prim[r])
            truth["S3"] = codes[a] if cm[a, jd.week[r]] else fj.OTHER_BUY[int(jd.cat_of[a])]
            truth["S4"] = int(y4[r])
        if has_s:
            truth["S5"] = codes[int(o.sell_prim[r])] if jd.prim_pos[r] >= 0 else fj.OTHER_SELL
            truth["S6"] = int(jd.s6_bin[r]) if jd.prim_pos[r] >= 0 else None
        nh_k = len(hold)
        vR5, vM5, vL5 = s5_vec[k]
        s6M = np.round(s6_model_pairs[h0:h1], 11).tolist()
        s6R = [np.round(s6_rule[k], 11).tolist()] * nh_k
        s6L = [np.round(s6_l0[k], 11).tolist()] * nh_k
        tiers = {t: {"S2": np.round(s2[t][k], 11).tolist(), "S3": np.round(v3, 11).tolist(), "S4": np.round(s4[t][k], 11).tolist(), "S5": np.round(v5, 11).tolist(), "S6": s6}
                 for t, v3, v5, s6 in (("L0", vL3, vL5, s6L), ("R", vR3, vR5, s6R), ("M", vM3, vM5, s6M))}
        out.append({"id": int(r), "cid": int(jd.cid[r]), "week": int(jd.week[r]), "cluster": int(jd.cluster[r]), "split": int(jd.split1[r]), "truth": truth,
                    "cands": [codes[a] for a in cidx], "hold": hold, "tiers": tiers})
    meta = {"stage": per.name, "crossfit": bool(per.crossfit), "n_rows": len(out), "edges_log_amount": [float(e) for e in edges], "bins_eur": [round(float(np.exp(e))) for e in edges],
            "L0": {"S2": np.round(s2["L0"][0], 11).tolist(), "S3": {"q": float(q03), "shares": [float(x) for x in sh03]}, "S4": np.round(s4["L0"][0], 11).tolist(),
                   "S5": {"q": float(q05)}, "S6": np.round(s6_l0[0], 11).tolist()},
           "locked": {k: v for k, v in lk.items()}, "temperature": {"S3": [p["T"] for p in par3.values()], "S5": [p["T"] for p in par5.values()]}}
    verify_against_phase6(out, lp, rows)
    return out, meta


def floor6(p: np.ndarray) -> np.ndarray:
    return fj.floor_mix(p)


def s5_vectors(jd, rows, u5, sc5, key5, nh, par5, q0):
    """每列的 S5 向量（持股 + OTHER_SELL）：模型（softmax + OTHER 質量）、規則（排名校準）、L0。0 檔持股 = [1]。"""
    prep = fn.RankPrep(u5, list(key5), len(rows))
    b, g = pair_bg(prep, len(u5))
    buck = np.digitize(nh, fj.S5_BUCKET_EDGES).astype(np.int64)
    week = jd.week[rows]
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [None] * len(rows)  # type: ignore[list-item]
    starts = np.searchsorted(u5, np.arange(len(rows)), "left")
    ends = np.searchsorted(u5, np.arange(len(rows)), "right")
    cache: dict[Any, dict[str, np.ndarray]] = {}
    for a, par in par5.items():
        sel = np.flatnonzero(week % 2 == a) if a is not None else np.arange(len(rows))
        pm = np.zeros(len(u5))
        pr = np.zeros(len(u5))
        pair_sel = np.isin(u5, sel)
        sm = seg_softmax(sc5, u5, len(rows), par["T"])
        mass = par["rc"].mass(buck[u5], b, g, nh[u5]) if len(u5) else np.zeros(0)
        q = par["q"]
        pm[pair_sel] = ((1 - q) * sm)[pair_sel]
        pr[pair_sel] = ((1 - q) * mass)[pair_sel]
        for k in sel:
            if nh[k] == 0:
                out[k] = (np.array([1.0]), np.array([1.0]), np.array([1.0]))
                continue
            sl = slice(starts[k], ends[k])
            l0 = np.r_[np.full(nh[k], (1 - q0) / nh[k]), q0]
            out[k] = (np.r_[pr[sl], q], np.r_[pm[sl], q], l0)
    return out


def s3_vectors(jd, p1, rows, model, rule, par3, q0, sh0, chunk: int = 2000):
    """每列的 S3 向量（候選 + 三個 OTHER）：回傳 [(候選資產編號, 規則, 模型, L0)]。"""
    out: list[Any] = [None] * len(rows)
    n_empty = 0
    week = jd.week[rows]
    for a, par in par3.items():
        sel = np.flatnonzero(week % 2 == a) if a is not None else np.arange(len(rows))
        for c0 in range(0, len(sel), chunk):
            ix = sel[c0:c0 + chunk]
            sub = rows[ix]
            u, ast = p1.gen_pairs(sub, fj.N_BACK)
            n_u = np.bincount(u, minlength=len(sub))
            if len(u):
                f = p1.features(sub, u, ast)
                s = model.predict(p1.matrix(f))
                prep = fn.RankPrep(u, p1.rule_keys(rule, f), len(sub))
                b, g = pair_bg(prep, len(u))
                sm = seg_softmax(s, u, len(sub), par["T"])
                mass = par["rc"].mass(np.zeros(len(u), np.int64), b, g, n_u[u])
            q, sh = par["q"], par["shares"]
            starts = np.r_[0, np.cumsum(n_u)]
            for i, k in enumerate(ix):
                lo, hi = starts[i], starts[i + 1]
                oth = q * sh
                if n_u[i] == 0:
                    n_empty += 1
                    v = oth / oth.sum()
                    out[k] = (np.zeros(0, np.int64), v, v, np.asarray(sh, np.float64))
                    continue
                cidx = ast[lo:hi]
                out[k] = (cidx, np.r_[(1 - q) * mass[lo:hi], oth], np.r_[(1 - q) * sm[lo:hi], oth], np.r_[np.full(hi - lo, (1 - q0) / (hi - lo)), q0 * np.asarray(sh0)])
    return out, n_empty


def verify_against_phase6(rows_out: list[dict[str, Any]], lp: dict[str, dict[str, np.ndarray]], rows: np.ndarray) -> None:
    """匯出的向量經計分器算出的各階段對數機率，必須和階段 6 的 run_conditional 的 lp 逐列一致（容差 1e-6）。不符就中止（不印數字）。"""
    names = {"R": "L1", "M": "model", "L0": "L0"}
    bad = 0
    for k, row in enumerate(rows_out):
        r = int(rows[k])
        for t, nm in names.items():
            sc = fa.score_vectors(row, fa.full_vecs(row, t))
            for s in fa.STAGES5:
                ref = lp[s][nm][r]
                mine = sc.get(s, np.nan)
                if np.isnan(ref) != (s not in sc):
                    bad += 1
                elif not np.isnan(ref) and abs(ref - mine) > 1e-6:
                    bad += 1
    if bad:
        raise AssertionError(f"匯出的向量和階段 6 的 lp 不一致（{bad} 項）")
    log("逐列、逐階段、逐層與階段 6 的 lp 一致（容差 1e-6）")


def cond_mean(rows_out: list[dict[str, Any]], tier: str) -> float:
    return float(np.mean([-fa.score_vectors(r, fa.full_vecs(r, tier))["cond"] for r in rows_out]))


# ---------------------------------------------------------------------------------------------
# prompt 脈絡（結構化；只用第 t 週以前）
# ---------------------------------------------------------------------------------------------


def weekly_stock_index_returns(price: np.ndarray, cat_of: np.ndarray, max_abs: float = 0.5) -> np.ndarray:
    """等權重股票指數的週報酬（每檔連續兩週都有價格才算；|報酬| > 50% 視為資料錯誤而排除，和 5.16 的指數同一規則）。第 w 週的值 = 第 w−1 週到第 w 週。"""
    st = price[cat_of == 0].astype(np.float64)
    r = np.full(st.shape, np.nan)
    r[:, 1:] = st[:, 1:] / st[:, :-1] - 1.0
    r[np.abs(r) > max_abs] = np.nan
    ok = np.isfinite(r)
    cnt = ok.sum(0)
    tot = np.where(ok, r, 0.0).sum(0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)


class OrderBook:
    """一位客戶的訂單表（客戶 × 週 × 資產 × 方向 加總金額）。build_orders 只回傳 week ≤ t 的訂單，所以不可能看到未來。"""

    def __init__(self, cid: np.ndarray, week: np.ndarray, isin: np.ndarray, side: np.ndarray, eur: np.ndarray, is_open: np.ndarray):
        o = np.lexsort((side, isin, week, cid))
        self.cid, self.week, self.isin, self.side, self.eur, self.is_open = (x[o] for x in (cid, week, isin, side, eur, is_open))

    def slice(self, c: int, t: int) -> pd.DataFrame:
        lo, hi = np.searchsorted(self.cid, c, "left"), np.searchsorted(self.cid, c, "right")
        sl = slice(lo, hi)
        d = pd.DataFrame({"week": self.week[sl], "isin": self.isin[sl], "side": self.side[sl], "eur": self.eur[sl], "is_open": self.is_open[sl]})
        return d[d["week"] <= t]


def build_orders_ctx(book: OrderBook, c: int, t: int, codes: list[str], desc: list[str], cat_of: np.ndarray, max_orders: int = 60) -> dict[str, Any]:
    d = book.slice(c, t)
    beh = d[~d["is_open"]]
    g = beh.groupby(["week", "side", "isin"], sort=True)["eur"].sum().reset_index()
    g = g.sort_values(["week", "side", "isin"], ascending=[True, False, True]).reset_index(drop=True)
    recent_weeks: list[int] = []
    n = 0
    for w in sorted(g["week"].unique(), reverse=True):  # 從最近的週往前，整週整週地取
        if n >= max_orders:
            break
        recent_weeks.append(int(w))
        n += int((g["week"] == w).sum())
    keep = g[g["week"].isin(recent_weeks)]
    old = g[~g["week"].isin(recent_weeks)]
    ctx: dict[str, Any] = {"orders": [{"w": int(r.week) - t, "side": "BUY" if r.side == 1 else "SELL", "code": codes[int(r.isin)], "desc": desc[int(r.isin)], "eur": float(r.eur)} for r in keep.itertuples()], "older": None}
    ctx["orders"].sort(key=lambda x: (x["w"], x["side"] != "BUY", x["code"]))
    if len(old):
        bo = old[old["side"] == 1]
        tot = float(bo["eur"].sum())
        mix = {}
        for ci, nm in enumerate(("stocks", "funds", "bonds")):
            mix[nm] = float(bo[cat_of[bo["isin"].to_numpy()] == ci]["eur"].sum() / tot) if tot > 0 else 0.0
        ctx["older"] = {"n_orders": int(len(old)), "n_weeks": int(old["week"].nunique()), "buy_eur": tot, "sell_eur": float(old[old["side"] == 0]["eur"].sum()), "buy_mix": mix}
    return ctx


def build_candidates_ctx(d_all: pd.DataFrame, held: set[int], cand_idx: np.ndarray, pop4: np.ndarray, codes: list[str], desc: list[str], t: int) -> dict[str, Any]:
    """候選清單：候選集裡 4 週人氣最高的 30 檔（人氣平手取代碼小者），加上這位客戶自己交易過（含期初載入與賣出）且在候選集裡的資產（最近的 20 檔）。"""
    cset = set(int(a) for a in cand_idx)
    own: dict[int, dict[str, Any]] = {}
    for isin, g in d_all.groupby("isin"):
        isin = int(isin)
        if isin not in cset and isin not in held:
            continue
        gb = g[~g["is_open"]]
        b, s = gb[gb["side"] == 1], gb[gb["side"] == 0]
        own[isin] = {"nbuy": int(b["week"].nunique()), "nsell": int(s["week"].nunique()), "last_w": (int(gb["week"].max()) - t) if len(gb) else None}
    order = sorted(cand_idx.tolist(), key=lambda a: (-float(pop4[a]), codes[a]))[:fa.POP_LIST]
    own_only = sorted([a for a in own if a in cset and a not in set(order)], key=lambda a: (-(own[a]["last_w"] if own[a]["last_w"] is not None else -10_000), codes[a]))[:fa.OWN_LIST]

    def entry(a: int, pop_rank: bool) -> dict[str, Any]:
        o = own.get(a)
        return {"code": codes[a], "desc": desc[a], "pop4": int(pop4[a]), "pop_rank": pop_rank, "own": ({**o, "held": a in held} if o else None)}

    return {"cands": [entry(a, True) for a in order] + [entry(a, False) for a in own_only], "n_cand": int(len(cand_idx))}


class ContextBuilder:
    def __init__(self, jd: "fj.JointData", p1: "fj.RowP1", tx: pd.DataFrame, codes: list[str], desc: list[str], edges_log: np.ndarray):
        self.jd, self.p1, self.codes, self.desc = jd, p1, codes, desc
        ctx = jd.ctx
        t = tx[tx["customerID"].isin(ctx.customers["customerID"])].copy()
        t["date"] = pd.to_datetime(t["date"]).dt.normalize()
        cmap = pd.Series(ctx.customers["cid"].to_numpy(), index=ctx.customers["customerID"])
        imap = pd.Series(np.arange(len(ctx.isins)), index=ctx.isins)
        self.book = OrderBook(cmap[t["customerID"]].to_numpy().astype(np.int64), fp.week_of(t["date"], jd.cfg.start).astype(np.int64), imap[t["ISIN"]].to_numpy().astype(np.int64),
                              (t["transactionType"] == "Buy").to_numpy().astype(np.int8), t["totalValue"].to_numpy(np.float64), (t["date"] == jd.cfg.open_date).to_numpy())
        self.idx_ret = weekly_stock_index_returns(ctx.price, ctx.cat_of)
        self.cm = p1.tabs.candidate_matrix(fj.N_BACK, ctx.price)
        self.amt_bin = fj.amount_bin(jd.B.ravel(), edges_log).reshape(jd.B.shape)
        self.c4 = fj.own_counts(self.amt_bin, fj.S4_BINS, jd.cid, jd.week)
        self.c6 = fj.s6_counts(jd)
        self.beh_names = list(fm.BEH)

    def build(self, r: int) -> dict[str, Any]:
        jd, p1 = self.jd, self.p1
        c, t = int(jd.cid[r]), int(jd.week[r])
        beh = {n: float(jd.beh[r, i]) for i, n in enumerate(self.beh_names)}
        ever = beh["ever_traded"] > 0
        ctx: dict[str, Any] = {"tenure_wk": int(beh["tenure_wk"]), "weeks_since_last": (beh["weeks_since_last"] if ever else None), "act_13w": int(beh["act_wk_13w"]), "act_52w": int(beh["act_wk_52w"]), "n_hold": int(jd.n_hold[r])}
        ctx.update(build_orders_ctx(self.book, c, t, self.codes, self.desc, jd.cat_of))
        # 持倉（第 t 週週末）
        u, p = jd.H.pairs(np.array([c]), np.array([t]))
        hv = jd.H
        order = np.argsort(-hv.value[p], kind="stable")
        pv = np.maximum(hv.value[p], 0.0)
        tot = float(pv.sum())
        hold = [{"code": self.codes[int(hv.isin[p[i]])], "desc": self.desc[int(hv.isin[p[i]])], "eur": float(hv.value[p[i]]), "share": float(pv[i] / tot) if tot > 0 else 0.0,
                 "ret": float(hv.ret[p[i]]), "age_wk": float(hv.age[p[i]])} for i in order[:fa.HOLD_LIST]]
        ctx["holdings"] = hold
        held = set(int(x) for x in hv.isin[p])
        ctx["own_class"] = [int(x) for x in jd.own[r, 2:5]]
        ctx["own_amount"] = [int(x) for x in self.c4[r]]
        ctx["own_frac"] = [int(x) for x in self.c6[r]]
        w = self.idx_ret[max(0, t - 12):t + 1]
        ctx["market"] = {"weekly": [float(x) for x in w], "ret_4w": float(np.prod(1 + w[-4:]) - 1), "ret_13w": float(np.prod(1 + self.idx_ret[max(0, t - 12):t + 1]) - 1)}
        d_all = self.book.slice(c, t)
        cand_idx = np.flatnonzero(self.cm[:, t])
        ctx.update(build_candidates_ctx(d_all, held, cand_idx, p1.mats["raw_pop4"][:, t], self.codes, self.desc, t))
        return ctx


# ---------------------------------------------------------------------------------------------
# 寫檔與讀檔
# ---------------------------------------------------------------------------------------------


def write_export(path: Path, meta: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def load_period(stage: str, quick: bool = False):
    tx_, _ci, ai, _cp = fp.load_raw(fp.RAW_DIR)
    jd = fj.JointData.load(fp.OUT_DIR / "quick" if quick else fp.OUT_DIR)
    p1 = fj.RowP1(jd.ctx, jd)
    codes, desc = asset_tables(jd.ctx, ai)
    return jd, p1, tx_, codes, desc


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 管線預設不是 UTF-8
    ap = argparse.ArgumentParser(description="FAR-Trans 階段 7 的匯出（docs/far-trans-agent.md）")
    ap.add_argument("cmd", choices=("val", "repro"))
    ap.add_argument("--n", type=int, default=None, help="repro：2022 樣本的列數（第一步由驗證期的標準差決定）")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="10%% 面板冒煙；輸出檔名加 quick_ 前綴；只能搭配 val")
    args = ap.parse_args()
    if args.quick and args.cmd != "val":
        ap.error("--quick 只能搭配 val")
    t0 = time.time()
    pre = "quick_" if args.quick else ""
    jd, p1, tx, codes, desc = load_period(args.cmd, args.quick)
    stage = "val" if args.cmd == "val" else "test"
    global QUIET
    QUIET = args.cmd == "repro"
    per = fj.period_main(jd, stage)
    if args.cmd == "val":
        if np.any(jd.split1[per.ev] == 2) or np.any(jd.split1[per.train] == 2) or np.any(jd.split1[per.cal] == 2):
            raise AssertionError(fj.TEST_FORBIDDEN_MSG)
    rows_out, meta = export_period(jd, p1, per, codes)
    meta["asset_desc"] = dict(zip(codes, desc))
    if args.cmd == "val":
        ids = np.array([r["id"] for r in rows_out])
        cl = np.array([r["cluster"] for r in rows_out])
        sample = fa.draw_sample(ids, cl, VAL_SEED)
        write_export(OUT_DIR / f"{pre}export_val.jsonl.gz", meta, rows_out)
        by_id = {r["id"]: r for r in rows_out}
        assert all(by_id[i]["split"] == 1 for i in sample)
        cb = ContextBuilder(jd, p1, tx, codes, desc, np.asarray(meta["edges_log_amount"]))
        ctxs = {str(i): cb.build(i) for i in sample[:N_CTX_VAL]}
        (OUT_DIR / f"{pre}ctx_val.json").write_text(json.dumps(ctxs), encoding="utf-8")
        (OUT_DIR / f"{pre}sample_val.json").write_text(json.dumps({"seed": VAL_SEED, "n_clusters": len(sample), "ids": sample}), encoding="utf-8")
        log(f"驗證期：{len(rows_out):,} 列、{len(sample):,} 群；R {cond_mean(rows_out, 'R'):.3f}、M {cond_mean(rows_out, 'M'):.3f}（階段 6 驗證期：4.861、4.379）；{time.time() - t0:.0f} 秒")
    else:
        mR, mM = cond_mean(rows_out, "R"), cond_mean(rows_out, "M")
        print(f"重現檢查：模型 {mM:.3f}（公布 {PUBLISHED['model']}）、規則 {mR:.3f}（公布 {PUBLISHED['rule']}）", flush=True)
        if abs(mM - PUBLISHED["model"]) > REPRO_TOL or abs(mR - PUBLISHED["rule"]) > REPRO_TOL:
            print("重現失敗：超過 0.005 nats。中止，不寫樣本。", flush=True)
            return 2
        write_export(OUT_DIR / "export_test.jsonl.gz", meta, rows_out)
        if args.n is not None:
            seed = args.seed if args.seed is not None else 0
            ids = np.array([r["id"] for r in rows_out])
            cl = np.array([r["cluster"] for r in rows_out])
            sample = fa.draw_sample(ids, cl, seed, args.n)
            cb = ContextBuilder(jd, p1, tx, codes, desc, np.asarray(meta["edges_log_amount"]))
            ctxs = {str(i): cb.build(i) for i in sample}
            (OUT_DIR / "ctx_test.json").write_text(json.dumps(ctxs), encoding="utf-8")
            doc = {"seed": seed, "n": len(sample), "ids": sample}
            doc["sha256"] = fa.sha256_json({"seed": seed, "ids": sample})
            (OUT_DIR / "sample_test.json").write_text(json.dumps(doc), encoding="utf-8")
            print(f"2022 樣本：{len(sample)} 列（每群一列），sha256 {doc['sha256']}", flush=True)
        print(f"匯出檔（解壓後內容）sha256：{fa.sha256_gz(OUT_DIR / 'export_test.jsonl.gz')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
