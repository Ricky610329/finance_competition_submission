"""資訊梯子（docs/info-ladder.md）的資料處理：select（面板 → 25 位與預測點）與 export（八個滾動季 → 預測點的參照與提示脈絡）。
只用 CPU、不連網、不呼叫 LLM。重的 import（lightgbm 等）都在這個檔案；info_ladder.py 的純函式不需要它們。

    uv run --with scikit-learn --with lightgbm --with pyarrow --with psutil python scripts/experiments/info_ladder.py select
    uv run --with scikit-learn --with lightgbm --with pyarrow --with psutil python scripts/experiments/info_ladder.py export

折的建構沿用 far_joint_tune.period_fold_tune（和 far_train 的 BASE 相同的遮罩：只到 2021Q4、不含 DH、不含 2022）；
每折各自選規則與模型（locked = None，和 far_train.run_base 一樣），不用 far_joint.LOCKED（LOCKED 是在 2021 下半年的驗證期選的，那一段在這個研究的驗收期裡）。
S1 = far_joint.s1_stage 的 L1（簡單規則）與 model（GBM + 等滲校準）。真實客戶 ID 不讀、不寫；只用面板的內部編號 cid。
"""

from __future__ import annotations

import gzip
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import far_agent as fa  # noqa: E402
import far_agent_export as fx  # noqa: E402
import far_joint as fj  # noqa: E402
import far_joint_tune as ft  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_panel as fp  # noqa: E402
import far_train as tr  # noqa: E402  （import 時把 LightGBM 與 BLAS 執行緒設成 5）
import info_ladder as il  # noqa: E402

PANEL_COLS = ["cid", "cluster", "week", "n_tx_1w", "y_trade", "kyc_risk", "kyc_risk_pred", "kyc_risk_na", "kyc_clean", "kyc_fallback"]


# ---------------------------------------------------------------------------------------------
# select
# ---------------------------------------------------------------------------------------------


def cmd_select(args: Any) -> int:
    wd = Path(args.workdir)
    out = wd / "sample.json"
    if out.exists() and not args.force:
        print(f"拒絕：{out.name} 已存在（預測點的清單釘死之後不改；要覆寫請明確用 --force）。")
        return 2
    t0 = time.time()
    pdir = fp.OUT_DIR
    panel = pd.read_parquet(pdir / "panel.parquet", columns=PANEL_COLS)
    positions = pd.read_parquet(pdir / "positions.parquet", columns=["cid", "week", "units", "price"])
    dh = fj.fh.double_holdout(panel["cluster"].to_numpy())
    summary = il.summarise_customers(panel, positions, dh, args.kyc_rule)
    elig = il.eligible_by_group(summary)
    cl = summary["cluster"]
    persons = il.draw_persons(elig, lambda c: int(cl.loc[c]))
    cids = {p["cid"] for p in persons}
    sub = panel[panel["cid"].isin(cids)]
    flags = {int(c): dict(zip(g["week"].astype(int).tolist(), g["y_trade"].astype(int).tolist())) for c, g in sub.groupby("cid")}
    doc = il.make_sample(persons, flags)
    il.verify_sample(doc)
    # 不變條件：沒有 DH、同一個關聯戶群最多一位、每位在每一年都有 20 個預測點
    assert not any(summary.loc[p["cid"], "is_dh"] for p in persons)
    assert len({p["cluster"] for p in persons}) == len(persons)
    pts = pd.DataFrame(doc["points"])
    cnt = pts.groupby(["pid", "year"]).size()
    short = cnt[cnt < il.POINTS_PER_YEAR]
    wd.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc), encoding="utf-8")
    s = il.sample_summary(doc)
    print("各群合格人數 → 抽到：" + "；".join(f"{il.GROUP_NAME[g]} {len(elig[g])} → {s['persons_by_group'].get(il.GROUP_NAME[g], 0)}" for g in il.GROUPS))
    print("有面板列、非 DH、2019 年底有持股、等級為真實填答的客戶數：" + f"{int((summary['holds'] & summary['risk_real'] & ~summary['is_dh']).sum())}（全部有 2019 年底面板列的客戶 {len(summary)}）")
    for y in ("2020", "2021"):
        d = s["points_by_year"][y]
        print(f"{y} 年預測點：有交易 {d['trade']}、沒交易 {d['no_trade']}（合計 {d['trade'] + d['no_trade']}）；該年完全沒有交易的人：{len(s['persons_without_trade_in_year'][y])} 位 {s['persons_without_trade_in_year'][y]}")
    print(f"每人每年不足 {il.POINTS_PER_YEAR} 個的（客戶, 年）：{len(short)}")
    print(f"sample.json sha256 = {doc['sha256']}；{time.time() - t0:.0f} 秒")
    return 0


# ---------------------------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------------------------


def export_points(jd: Any, p1: Any, per: Any, rows: np.ndarray, codes: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """far_agent_export.export_period 的「指定列」版本：rows（遞增）可以是有交易或沒交易的列（export_period 只匯出有交易的列）。
    和 export_period 的差別只有四處：（1）每折各自選規則與模型（locked = None，不用 LOCKED）；（2）S2 自己用 tab_stage 對 rows 預測（run_conditional 只給有交易的列）；
    （3）沒交易的列 truth 全是 None；（4）和 run_conditional 的 lp 逐項核對只針對有交易的列。其餘的步驟與 export_period 逐行相同，並呼叫同一組輔助函式。
    回傳（列, 這一折的 meta, run_conditional 的 selected）。"""
    o = jd.out
    with fx.Capture() as cap:
        cond = fj.run_conditional(jd, p1, per, False, None)
    lp, sel = cond["lp"], cond["selected"]
    fx.log("run_conditional 完成（階段 6 自己的 lp 當對照）")
    # ---- S2 ----
    y2 = jd.y_class.astype(np.int64)
    x2 = lambda r: np.hstack([jd.beh[r], jd.own[r]])  # noqa: E731
    r2 = fj.tab_stage("S2", jd, per, x2, [*fm.BEH, *fp.OWN_HISTORY], y2, y2 >= 0, jd.own[:, 2:5], 3, rows, sel["S2"]["model"])
    pr2, P2 = cond["P2"]
    m2 = np.isin(pr2, rows)
    if not np.allclose(P2["model"][m2], r2["P"]["model"][np.searchsorted(rows, pr2[m2])], atol=1e-9):
        raise AssertionError("S2 重新預測的模型機率和 run_conditional 不同")
    s2 = {t: fx.unfloor(r2["P"][k]) for t, k in (("L0", "L0"), ("R", "L1"), ("M", "model"))}
    # ---- S4 ----
    tr_buy = o.has_buy & per.train
    edges = fj.amount_edges(np.log(o.buy_amt[tr_buy]))
    y4 = fj.amount_bin(o.buy_amt, edges).astype(np.int64)
    c4 = fj.own_counts(fj.amount_bin(jd.B.ravel(), edges).reshape(jd.B.shape), fj.S4_BINS, jd.cid, jd.week)
    x4 = lambda r: np.hstack([jd.beh[r], jd.amt_feat[r]])  # noqa: E731
    r4 = fj.tab_stage("S4", jd, per, x4, [*fm.BEH, *fl.AMT], y4, o.has_buy, c4, fj.S4_BINS, rows, sel["S4"]["model"])
    s4 = {t: fx.unfloor(r4["P"][k]) for t, k in (("L0", "L0"), ("R", "L1"), ("M", "model"))}
    pr4, P4 = cond["P4"]
    m4 = np.isin(pr4, rows)
    if not np.allclose(P4["model"][m4], r4["P"]["model"][np.searchsorted(rows, pr4[m4])], atol=1e-9):
        raise AssertionError("S4 重新擬合的模型機率和 run_conditional 不同")
    # ---- S6 ----
    pop6 = jd.s6_bin >= 0
    y6 = jd.s6_bin.astype(np.int64)
    x6 = lambda r: np.hstack([jd.beh[r], fj.holding_feats(jd, p1, r, jd.prim_pos[r])])  # noqa: E731
    with fx.Capture() as cap6:
        r6 = fj.tab_stage("S6", jd, per, x6, fj.S5_NAMES, y6, pop6, fj.s6_counts(jd), 3, rows, sel["S6"]["model"])
    b6 = [g for g in cap6.gbm if g["objective"] == "multiclass" and g["num_class"] == 3][-1]
    s6_rule, s6_l0 = fx.unfloor(r6["P"]["L1"]), fx.unfloor(r6["P"]["L0"])
    # ---- 持股的 pair 與 S5 ----
    nh = jd.n_hold[rows]
    u5, p5 = fj.s5_pairs(jd, rows)
    X5 = fj.s5_matrix(jd, p1, rows, u5, p5)
    b5 = [g for g in cap.gbm if g["objective"] == "binary" and g["names"] == fj.S5_NAMES][-1]
    sc5 = b5["booster"].predict(X5, num_iteration=b5["it"], raw_score=True)
    keys5 = fj.s5_rule_keys(jd, p1, rows, u5, p5)
    call5 = cap.calib[1]  # S5 的校準：[選規則, 正式]（選規則與否，呼叫次序都一樣）
    if call5["n_other_cats"] != 1:
        raise AssertionError("擷取到的校準呼叫順序不如預期（S5）")
    rule5 = sel["S5"]["rule"]
    par5 = fx.params_by_parity(call5, rule5)
    X6 = np.hstack([jd.beh[rows[u5]], fj.holding_feats(jd, p1, rows[u5], p5)])
    s6_model_pairs = b6["booster"].predict(X6, num_iteration=b6["it"]).reshape(-1, 3)
    truth_pair = p5 == jd.prim_pos[rows][u5]
    ur = u5[truth_pair]
    if not np.allclose(fx.floor6(s6_model_pairs[truth_pair]), r6["P"]["model"][ur], atol=1e-9):
        raise AssertionError("S6 重新預測的模型機率和 tab_stage 不同")
    in_pos = jd.prim_pos >= 0
    tr5 = np.flatnonzero(o.has_sell & per.train & (jd.n_hold >= 1))
    q05 = float((~in_pos[tr5]).mean())
    q05 = (q05 * len(tr5) + 0.5) / (len(tr5) + 1.0)
    s5_vec = fx.s5_vectors(jd, rows, u5, sc5, keys5[rule5], nh, par5, q05)
    # ---- S3 ----
    call3 = cap.calib[3]
    if call3["n_other_cats"] != 3:
        raise AssertionError("擷取到的校準呼叫順序不如預期（S3）")
    rule3 = sel["S3"]["rule"]
    par3 = fx.params_by_parity(call3, rule3)
    cm = p1.tabs.candidate_matrix(fj.N_BACK, p1.ctx.price)
    cat_prim = np.where(o.has_buy, jd.cat_of[np.maximum(o.buy_prim, 0)], -1).astype(np.int64)
    in_cand = np.zeros(jd.n, bool)
    in_cand[o.has_buy] = cm[o.buy_prim[o.has_buy], jd.week[o.has_buy]]
    tr3 = np.flatnonzero(o.has_buy & per.train)
    q03, sh03 = fj.other_gate(~in_cand[tr3], cat_prim[tr3], 3)
    s3_vec, n_empty = fx.s3_vectors(jd, p1, rows, cap.ranker[-1], rule3, par3, q03, sh03)
    # ---- 組裝 ----
    out: list[dict[str, Any]] = []
    for k, r in enumerate(rows):
        h0, h1 = np.searchsorted(u5, k, "left"), np.searchsorted(u5, k, "right")
        hold = [codes[a] for a in jd.H.isin[p5[h0:h1]]]
        cidx, vR3, vM3, vL3 = s3_vec[k]
        has_b, has_s = bool(o.has_buy[r]), bool(o.has_sell[r])
        truth: dict[str, Any] = {"S2": None, "S3": None, "S4": None, "S5": None, "S6": None}
        if jd.y_trade[r] == 1:
            truth["S2"] = fj.S2_CHOICES[int(jd.y_class[r])]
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
        out.append({"jrow": int(r), "cands": [codes[a] for a in cidx], "hold": hold, "truth": truth, "tiers": tiers})
    meta = {"bins_eur": [round(float(np.exp(e))) for e in edges], "edges_log_amount": [float(e) for e in edges], "crossfit": False,
            "L0": {"S2": np.round(s2["L0"][0], 11).tolist(), "S3": {"q": float(q03), "shares": [float(x) for x in sh03]}, "S4": np.round(s4["L0"][0], 11).tolist(),
                   "S5": {"q": float(q05)}, "S6": np.round(s6_l0[0], 11).tolist()},
           "rule3": rule3, "rule5": rule5, "s3_empty_candidate_rows": int(n_empty)}
    # 和 run_conditional 的 lp 逐項核對：只針對有交易的列（沒交易的列沒有結果可比）
    tmask = jd.y_trade[rows] == 1
    trade_out = [{"id": 0, "truth": x["truth"], "cands": x["cands"], "hold": x["hold"], "tiers": x["tiers"]} for x, m in zip(out, tmask) if m]
    fx.verify_against_phase6(trade_out, lp, rows[tmask])
    return out, meta, sel


def ladder_context(cb: Any, jd: Any, r: int, codes: list[str], idx_of: dict[str, int]) -> dict[str, Any]:
    """一個預測點的提示脈絡：far_agent_export.ContextBuilder 的（活動、訂單、持股、行情、候選）加上標籤、習慣摘要、候選資產的近期報酬。全部只用第 t 週（含）以前的資訊。"""
    c, t = int(jd.cid[r]), int(jd.week[r])
    ctx = cb.build(r)
    ctx["habits"] = il.habit_summary(il.order_lines(cb.book, c, t, jd.cat_of), t)
    pr = jd.panel.iloc[r]
    ctx["tags"] = il.decode_tags({k: pr[k] for k in ("kyc_type", "kyc_risk", "kyc_risk_pred", "kyc_cap", "kyc_cap_pred", "kyc_clean")})
    price = jd.ctx.price
    for a in ctx["cands"]:
        i = idx_of[a["code"]]
        for k, lag in (("ret4", 4), ("ret13", 13)):
            p0, p1_ = (price[i, t - lag], price[i, t]) if t - lag >= 0 else (np.nan, np.nan)
            a[k] = float(p1_ / p0 - 1.0) if np.isfinite(p0) and np.isfinite(p1_) and p0 > 0 else None
    return ctx


def cmd_export(args: Any) -> int:
    wd = Path(args.workdir)
    out_path = wd / "export.jsonl.gz"
    if out_path.exists() and not args.force and not args.quarters:
        print(f"拒絕：{out_path.name} 已存在（要重匯出請用 --force）。")
        return 2
    doc = json.loads((wd / "sample.json").read_text(encoding="utf-8"))
    il.verify_sample(doc)
    pts = doc["points"]
    t_all = time.time()
    jd, p1, tx, codes, desc = fx.load_period("val")
    idx_of = {c: i for i, c in enumerate(codes)}
    key = pd.Index(jd.cid.astype(np.int64) * (jd.W + 1) + jd.week.astype(np.int64))
    pkey = np.array([p["cid"] * (jd.W + 1) + p["week"] for p in pts], np.int64)
    jrow = key.get_indexer(pkey)
    if (jrow < 0).any():
        raise AssertionError("有預測點在面板裡找不到列")
    # ---- 不變條件（每個預測點都要過；不印任何分數）----
    if np.any(jd.is_dh[jrow]):
        raise AssertionError("有預測點屬於 DH 客戶")
    if np.any(jd.t_end[jrow] > il.LAST_ALLOWED):
        raise AssertionError("有預測點的目標週晚於 2021-12-31")
    if not np.array_equal(jd.y_trade[jrow].astype(int), np.array([p["trade"] for p in pts])):
        raise AssertionError("sample.json 的有沒有交易和面板不一致")
    if any(p["quarter"] != il.target_fold(p["week"]) for p in pts):
        raise AssertionError("預測點的季和日曆不一致")
    quarters = args.quarters.split(",") if args.quarters else list(il.FOLDS)
    by_q: dict[str, list[int]] = {q: [] for q in il.FOLDS}
    for i, p in enumerate(pts):
        by_q[p["quarter"]].append(i)
    if sum(len(v) for v in by_q.values()) != len(pts):
        raise AssertionError("有預測點不屬於任何一折，或同時屬於兩折")
    meta_q: dict[str, Any] = {}
    rows_out: dict[int, dict[str, Any]] = {}
    ctx_t = 0.0
    for q in quarters:
        t0 = time.time()
        idxs = by_q[q]
        if not idxs:
            continue
        per = ft.period_fold_tune(jd, q)
        tr.assert_phase_ab(per, jd)
        rq = np.array(sorted(jrow[i] for i in idxs), np.int64)
        if not per.ev[rq].all():
            raise AssertionError(f"{q}：有預測點不在這一折的評估期")
        # 每一折的擬合只用該季以前的資料（再斷言一次）
        for nm in ("train", "cal"):
            m = getattr(per, nm)
            if np.any(jd.t_end[m] >= il.quarter_start(q)) or np.any(jd.is_dh[m]):
                raise AssertionError(f"{q}.{nm}：擬合遮罩用到該季（或之後）的資料，或含 DH")
        fx.log(f"{q}：{len(rq)} 個預測點；訓練列 {int(per.train.sum()):,}、校準列 {int(per.cal.sum()):,}")
        s1 = fj.s1_stage(jd, per, types.SimpleNamespace(name=f"fold_{q}"))
        p_rule, p_model = s1["P"]["L1"][rq], s1["P"]["model"][rq]
        if not (np.isfinite(p_rule).all() and np.isfinite(p_model).all()):
            raise AssertionError(f"{q}：S1 的機率有缺值")
        pts_q, meta, sel = export_points(jd, p1, per, rq, codes)
        meta["L0"]["S1"] = float(s1["info"]["train_rate"])
        meta["s1_info"] = {k: s1["info"][k] for k in ("gbm_rounds", "train_rate", "cal_rate", "own_rate_beta_strength", "rule")}
        meta["selected"] = {s: dict(v) for s, v in sel.items()}
        meta_q[q] = meta
        edges = np.asarray(meta["edges_log_amount"])
        tc = time.time()
        cb = fx.ContextBuilder(jd, p1, tx, codes, desc, edges)
        for x, pr_, pm_ in zip(pts_q, p_rule, p_model):
            r = x["jrow"]
            i = int(np.flatnonzero(jrow == r)[0])
            x.update({"id": pts[i]["id"], "cid": pts[i]["cid"], "week": pts[i]["week"], "quarter": q, "s1": {"R": float(pr_), "M": float(pm_), "L0": meta["L0"]["S1"]}, "ctx": ladder_context(cb, jd, r, codes, idx_of)})
            del x["jrow"]
            rows_out[x["id"]] = x
        ctx_t += time.time() - tc
        # 和 far_train 的 BASE 快取核對（只印最大差，不印任何分數）
        base = ROOT_FAR_TRAIN / q / "BASE.npz"
        if base.exists():
            fx.log(f"{q}：和 BASE.npz 逐列對數機率核對，最大差 {check_against_base(base, pts_q, rq):.2e}")
        fx.log(f"{q} 完成：{time.time() - t0:.0f} 秒")
    if args.quarters:
        print("只匯出部分的季（除錯）；不寫 export.jsonl.gz。")
        return 0
    if len(rows_out) != len(pts):
        raise AssertionError("匯出的預測點數和 sample.json 不一致")
    head = {"sample_sha256": doc["sha256"], "quarters": meta_q, "asset_desc": dict(zip(codes, desc)), "created": time.strftime("%Y-%m-%d %H:%M:%S"), "rule_s1": "far_joint.s1_stage 的 L1（act_wk_13w + 0.5 × 自己的歷史率，等滲校準）",
            "model_s1": "far_joint.s1_stage 的 model（GBM + 等滲校準）", "fold_selection": "每折各自選規則與模型（不用 LOCKED）"}
    tmp = out_path.with_name(out_path.name + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"meta": head}) + "\n")
        for i in sorted(rows_out):
            f.write(json.dumps(rows_out[i]) + "\n")
    tmp.replace(out_path)
    print(f"匯出完成：{len(rows_out)} 個預測點、{len(meta_q)} 折；總共 {time.time() - t_all:.0f} 秒（其中脈絡 {ctx_t:.0f} 秒）→ {out_path}")
    return 0


ROOT_FAR_TRAIN = tr.OUT_DIR / "cache"


def check_against_base(base_path: Path, pts_q: list[dict[str, Any]], rq: np.ndarray) -> float:
    """我的各層（L0、R=L1、M=model）在有交易的列上的各階段對數機率，對 far_train 的 BASE.npz（每折的階段 6 程序）。回傳最大絕對差。"""
    arrays, _ = tr.load_npz(base_path)
    pos = {int(r): i for i, r in enumerate(arrays["rows"])}
    worst = 0.0
    for x, r in zip(pts_q, rq):
        if x["truth"]["S2"] is None:
            continue
        i = pos[int(r)]
        for t, nm in (("L0", "L0"), ("R", "L1"), ("M", "model")):
            sc = fa.score_vectors(x, fa.full_vecs(x, t))
            for s in fa.STAGES5:
                ref = arrays[f"lp_{s}_{nm}"][i]
                if (s in sc) != bool(np.isfinite(ref)):
                    return float("inf")
                if s in sc:
                    worst = max(worst, abs(sc[s] - float(ref)))
    return worst


def cmd_export_extra(args: Any) -> int:
    """既有的 export.jsonl.gz：每個預測點的 ctx 補上 own_last（距上次買進、上次賣出幾週）與 pos_hist（對目前持有的每一檔：買它、賣它的週數與距上次買、賣幾週）。
    只讀訂單簿（week ≤ t），不重新擬合任何模型，不改其他欄位（所以舊設定的提示不變）。每補一種欄位先備份一份。"""
    import shutil

    wd = Path(args.workdir)
    path = wd / "export.jsonl.gz"
    t0 = time.time()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    head = json.loads(lines[0])
    need = [k for k in ("own_last", "pos_hist") if not head["meta"].get(f"{k}_added")]
    if not need:
        print("export.jsonl.gz 已經有 own_last 與 pos_hist。")
        return 0
    jd, p1, tx, codes, desc = fx.load_period("val")
    idx_of = {c: i for i, c in enumerate(codes)}
    q0 = next(iter(head["meta"]["quarters"].values()))
    cb = fx.ContextBuilder(jd, p1, tx, codes, desc, np.asarray(q0["edges_log_amount"]))  # 只用它的訂單簿（和區間邊界無關）
    out = []
    for line in lines[1:]:
        r = json.loads(line)
        c, w = int(r["cid"]), int(r["week"])
        ol = il.order_lines(cb.book, c, w, jd.cat_of)
        if "own_last" in need:
            r["ctx"]["own_last"] = il.last_trade_weeks(ol, w)
        if "pos_hist" in need:
            r["ctx"]["pos_hist"] = il.position_history(ol, w, {h["code"]: idx_of[h["code"]] for h in r["ctx"]["holdings"]})
        out.append(json.dumps(r))
    for k in need:
        head["meta"][f"{k}_added"] = True
    backup = wd / ("export.pre_pos_hist.jsonl.gz" if "pos_hist" in need else "export.pre_own_last.jsonl.gz")
    shutil.copy2(path, backup)
    tmp = path.with_name(path.name + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write("\n".join([json.dumps(head), *out]) + "\n")
    tmp.replace(path)
    print(f"{'、'.join(need)} 已加入 {len(out)} 個預測點；{time.time() - t0:.0f} 秒（備份：{backup.name}）")
    return 0
