"""scripts/experiments/far_joint.py（FAR-Trans 階段 6：下週行動的聯合機率模型）的測試。
全部用合成資料；純 numpy／pandas 的部分不需要 sklearn、lightgbm、pyarrow、網路；需要它們的測試先 importorskip。
涵蓋：計分器（各階段項加總 = 總和、逐位相等、向量版 = 逐列版）、不得有 0 機率（含 OTHER）、排名校準、
主要買進資產與主要賣出持股的抽取（含平手）、賣出比例區間、金額區間邊界只由訓練期決定、因果性（截掉未來，特徵不變）、
階段閘（val／rehearse 與第一步的折碰到測試期或正式折的列會中止）、丟棄規則、衍生指標公式、分群校準、不使用 KYC 與 profitability。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_joint as fj  # noqa: E402
import far_ladder as fl  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402
import far_panel as fp  # noqa: E402

TS = pd.Timestamp
START = TS("2018-01-01")
DATA_END = TS("2018-10-03")
CFG = fp.Config(train_end=TS("2018-05-31"), val_start=TS("2018-06-01"), val_end=TS("2018-07-31"), test_start=TS("2018-08-01"), test_end=DATA_END)
A, A2, B, F, D, G = "GRS000000001", "GRS000000005", "GRB000000002", "GRF000000003", "GRS000000004", "GRS000000006"
DAYS = pd.bdate_range("2018-01-01", DATA_END)


# ---------------------------------------------------------------------------------------------
# 計分器
# ---------------------------------------------------------------------------------------------


def make_record(rng: np.random.Generator) -> dict:
    def stage(choices, outcome):
        p = rng.random(len(choices)) + 0.05
        p = (p / p.sum()).tolist()
        return {"choices": choices, "p": p, "outcome": outcome}
    return {"S1": stage(["no_trade", "trade"], "trade"), "S2": stage(["buy_only", "sell_only", "both"], "both"), "S3": stage(["A", "B", "OTHER_stock"], "OTHER_stock"),
            "S4": stage(["b0", "b1", "b2", "b3", "b4"], "b2"), "S5": stage(["A", "B", "OTHER_SELL"], "A"), "S6": stage(["lt_half", "half_to_full", "full"], "full")}


def test_stage_terms_sum_exactly_to_total_and_cond():
    rng = np.random.default_rng(0)
    for _ in range(50):
        rec = make_record(rng)
        sc = fj.score_record(rec)
        terms = [sc[s] for s in fj.STAGES]
        assert sc["total"] == sc["S1"] + sc["cond"]  # 逐位相等
        cond = 0.0
        for s in fj.STAGES[1:]:
            cond = cond + sc[s]
        assert sc["cond"] == cond
        assert sc["total"] == pytest.approx(math.fsum(terms), abs=1e-12)
        for s in fj.STAGES:
            assert sc[s] == pytest.approx(math.log(rec[s]["p"][rec[s]["choices"].index(rec[s]["outcome"])]))


def test_record_is_json_serialisable_and_scores_identically_after_round_trip():
    rec = make_record(np.random.default_rng(1))
    again = json.loads(json.dumps(rec))
    assert fj.score_record(again) == fj.score_record(rec)


def test_no_trade_row_only_has_s1_term():
    rec = {"S1": {"choices": ["no_trade", "trade"], "p": [0.9, 0.1], "outcome": "no_trade"}}
    sc = fj.score_record(rec)
    assert sc["total"] == sc["S1"] == pytest.approx(math.log(0.9)) and sc["cond"] == 0.0


def test_vectorised_scorer_matches_row_level_reference_exactly():
    rng = np.random.default_rng(2)
    recs = []
    for _ in range(40):
        r = make_record(rng)
        drop = rng.integers(0, 4)  # 隨機拿掉 S3／S4 或 S5／S6，模擬不適用
        if drop == 0:
            del r["S3"], r["S4"]
        elif drop == 1:
            del r["S5"], r["S6"]
        elif drop == 2:
            del r["S6"]
        recs.append(r)
    ref = [fj.score_record(r) for r in recs]
    terms = {s: np.array([fj.score_record(r)[s] if s in r else np.nan for r in recs]) for s in fj.STAGES}
    cond, total = fj.total_from_terms(terms)
    assert np.array_equal(cond, np.array([r["cond"] for r in ref]))
    assert np.array_equal(total, np.array([r["total"] for r in ref]))


@pytest.mark.parametrize("bad", [{"p": [0.5, 0.5, 0.0]}, {"p": [0.6, 0.6, -0.2]}, {"p": [0.5, 0.4, 0.2]}, {"p": [float("nan"), 0.5, 0.5]}])
def test_scorer_rejects_zero_negative_nonnormalised_probabilities(bad):
    entry = {"choices": ["a", "b", "c"], "p": [0.2, 0.3, 0.5], "outcome": "c", **bad}
    with pytest.raises(ValueError):
        fj.validate_stage(entry)


def test_scorer_rejects_unknown_outcome_and_duplicate_choices():
    with pytest.raises(ValueError):
        fj.validate_stage({"choices": ["a", "b"], "p": [0.5, 0.5], "outcome": "z"})
    with pytest.raises(ValueError):
        fj.validate_stage({"choices": ["a", "a"], "p": [0.5, 0.5], "outcome": "a"})


def test_floor_mix_keeps_sum_and_every_choice_positive_even_for_one_hot_and_other():
    p = np.zeros((4, 200))
    p[np.arange(4), [0, 5, 100, 199]] = 1.0  # 全部質量在一個選項上：其他選項（含 OTHER）本來是 0
    q = fj.floor_mix(p)
    assert np.allclose(q.sum(1), 1.0) and (q >= fj.EPS_FLOOR - 1e-15).all() and (q > 0).all()
    with pytest.raises(ValueError):
        fj.floor_mix(np.ones((1, 2_000_000)) / 2_000_000, eps=1.0)


def test_other_gate_never_gives_zero_to_other_even_if_never_observed():
    q, sh = fj.other_gate(np.zeros(50, bool), np.full(50, -1), 3)  # 驗證期沒有任何 OTHER
    assert 0 < q < 0.05 and (sh > 0).all() and sh.sum() == pytest.approx(1.0)
    q2, sh2 = fj.other_gate(np.ones(10, bool), np.zeros(10, int), 3)  # 全是 OTHER_stock
    assert q2 < 1 and (sh2 > 0).all()


# ---------------------------------------------------------------------------------------------
# 排名校準與 softmax
# ---------------------------------------------------------------------------------------------


def test_rank_calibration_masses_sum_to_one_over_positions():
    rng = np.random.default_rng(3)
    K = 5
    rc = fj.RankCal(K, n_buckets=1).fit(np.zeros(400, int), rng.geometric(0.4, 400) - 1, np.ones(400, int))
    for n in (3, 5, 6, 40):
        m = rc.mass(np.zeros(n, int), np.arange(n), np.ones(n, int), np.full(n, n))
        assert m.sum() == pytest.approx(1.0) and (m > 0).all()
    assert rc.pmf.sum() == pytest.approx(1.0)


def test_rank_calibration_follows_the_empirical_rank_distribution():
    rng = np.random.default_rng(4)
    b = rng.choice(np.arange(4), size=4000, p=[0.6, 0.25, 0.1, 0.05])
    rc = fj.RankCal(6).fit(np.zeros(4000, int), b, np.ones(4000, int))
    assert rc.pmf[0, 0] == pytest.approx(0.6, abs=0.02) and rc.pmf[0, 1] == pytest.approx(0.25, abs=0.02)
    assert rc.pmf[0, 0] > rc.pmf[0, 3] > rc.pmf[0, 5]  # 越後面越小；沒出現的名次仍有平滑質量
    assert (rc.pmf > 0).all()


def test_rank_calibration_ties_share_mass_equally_and_tail_is_uniform():
    rc = fj.RankCal(3, alpha=0.5)
    rc.pmf = np.array([[0.5, 0.2, 0.1, 0.2]])  # 前 3 名各自一個機率，尾端 0.2
    n = 8
    # 兩個結果並列第 1、第 2 名（b = 0，g = 2）：機率 = 前兩名平均
    m = rc.mass(np.array([0]), np.array([0]), np.array([2]), np.array([n]))
    assert m[0] == pytest.approx((0.5 + 0.2) / 2)
    # 尾端：第 4 名之後每名 0.2 ÷ (8 − 3)
    m_tail = rc.mass(np.array([0, 0]), np.array([3, 7]), np.array([1, 1]), np.array([n, n]))
    assert np.allclose(m_tail, 0.2 / 5)
    # 選項數小於 K：重新正規化
    m_small = rc.mass(np.array([0, 0]), np.array([0, 1]), np.array([1, 1]), np.array([2, 2]))
    assert m_small.sum() == pytest.approx(1.0) and m_small[0] == pytest.approx(0.5 / 0.7)


def test_rank_calibration_fit_counts_fractional_credit_for_ties():
    rc = fj.RankCal(3, alpha=0.0).fit(np.zeros(2, int), np.array([0, 1]), np.array([2, 1]))
    # 第一筆平分到名次 0、1 各 0.5；第二筆在名次 1
    assert rc.pmf[0, :3] == pytest.approx([0.25, 0.75, 0.0])


def test_softmax_probabilities_sum_to_one_including_other_and_ties_in_rank():
    rng = np.random.default_rng(5)
    n_units, sizes = 6, rng.integers(2, 9, 6)
    u = np.repeat(np.arange(n_units), sizes)
    s = rng.normal(size=len(u))
    truth = np.zeros(len(u), bool)
    truth[np.cumsum(sizes) - sizes] = True
    st = fj.pair_stats(u, n_units, truth, s, {"r": [rng.integers(0, 3, len(u)).astype(float)]})
    for j, T in enumerate(fj.TEMPS):
        for k in range(n_units):
            sk = s[u == k]
            assert np.exp(sk / T - st["logz"][k, j]).sum() == pytest.approx(1.0)
    assert (st["n_cand"] == sizes).all() and st["in_set"].all()
    assert np.allclose(st["s_true"], s[np.cumsum(sizes) - sizes])


def test_pair_stats_truth_interval_matches_brute_force_with_ties():
    rng = np.random.default_rng(6)
    n_units, sizes = 8, rng.integers(3, 8, 8)
    u = np.repeat(np.arange(n_units), sizes)
    key = rng.integers(0, 3, len(u)).astype(float)
    truth = np.zeros(len(u), bool)
    for k in range(n_units):
        idx = np.flatnonzero(u == k)
        truth[rng.choice(idx)] = True
    st = fj.pair_stats(u, n_units, truth, None, {"r": [key]})
    for k in range(n_units):
        idx = np.flatnonzero(u == k)
        t_idx = idx[truth[idx]][0]
        better = (key[idx] > key[t_idx]).sum()
        tied = (key[idx] == key[t_idx]).sum()
        assert st["b_r"][k] == better and st["g_r"][k] == tied


def test_pair_stats_marks_outside_choice_set():
    u = np.array([0, 0, 1, 1])
    st = fj.pair_stats(u, 3, np.array([True, False, False, False]), np.array([0.1, 0.2, 0.3, 0.4]), {"r": [np.array([1.0, 2, 3, 4])]})
    assert list(st["in_set"]) == [True, False, False] and list(st["n_cand"]) == [2, 2, 0]  # 單位 2 沒有任何候選
    assert st["b_r"][1] == -1 and st["g_r"][1] == 0


def test_choice_calibration_floors_every_tier_even_for_extreme_scores():
    rng = np.random.default_rng(11)
    n_units, m = 60, 6
    u = np.repeat(np.arange(n_units), m)
    s = rng.normal(size=len(u))
    truth = np.zeros(len(u), bool)
    truth[np.arange(n_units) * m] = True
    s[truth] -= 5000.0  # 真實結果的分數極低：softmax 機率會小到 exp(-20000)
    keys = [rng.integers(0, 3, len(u)).astype(float)]
    st = fj.pair_stats(u, n_units, truth, s, {"r": keys})
    # 一半單位的結果在選項集外（OTHER）
    st["in_set"][::2] = False
    week = np.arange(n_units) % 7
    cat = np.where(st["in_set"], -1, rng.integers(0, 3, n_units))
    res = fj.choice_calibrate(st, week, cat, None, 3, 5, 1, ["r"], np.arange(n_units), np.arange(n_units), True)
    floor = math.log(fj.EPS_FLOOR)
    for k in ("lp_model", "lp_r"):
        assert np.isfinite(res[k]).all() and (res[k] >= floor - 1e-9).all()
    assert (res["lp_model"][st["in_set"]] <= 0).all()
    # S5 型：持股數 0 的列是確定的 OTHER，lp = 0
    cert = np.zeros(n_units, bool)
    cert[:5] = True
    st2 = {**st, "n_cand": np.where(cert, 0, st["n_cand"]), "in_set": st["in_set"] & ~cert}
    res2 = fj.choice_calibrate(st2, week, np.zeros(n_units, int), None, 1, 5, 1, ["r"], np.arange(5, n_units), np.arange(n_units), False, certain_other=cert)
    assert (res2["lp_model"][:5] == 0).all() and (res2["lp_r"][:5] == 0).all() and (res2["lp_model"] >= floor - 1e-9).all()


def test_floor_lp_matches_floor_mix_on_the_realised_choice():
    p = np.array([0.7, 0.2, 0.1, 0.0])
    q = fj.floor_mix(p)
    assert fj.floor_lp(np.log(np.maximum(p[:3], 1e-300)), 4) == pytest.approx(np.log(q[:3]))
    assert fj.floor_lp(np.array([-1e4]), 200)[0] == pytest.approx(math.log(fj.EPS_FLOOR), rel=1e-6)


def test_temperature_info_flags_grid_edges():
    assert fj.temperature_info(np.array([4.0, 4.0]))["temperature_at_grid_edge"] is False
    assert fj.temperature_info(np.array([0.0, 3.0]))["temperature_at_grid_edge"] is True
    assert fj.temperature_info(np.array([8.0]))["temperature_chosen"] == [4.0]


def test_crossfit_uses_only_the_other_parity_weeks():
    week = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    cal = np.arange(8)
    seen = {}

    def fa(ci, ei):
        seen[int(week[ei][0] % 2)] = set((week[ci] % 2).tolist())
        return np.full(len(ei), float(week[ci].sum()))

    out = fj.crossfit_apply(fa, cal, np.arange(8), week, True)
    assert seen[0] == {1} and seen[1] == {0}
    assert out[0] == 1 + 3 + 5 + 7 and out[1] == 0 + 2 + 4 + 6
    out2 = fj.crossfit_apply(fa, cal, np.arange(8), week, False)
    assert (out2 == 28).all()


def test_softmax_pick_selects_the_true_temperature():
    rng = np.random.default_rng(7)
    T_true = fj.TEMPS[5]
    n, m = 4000, 12
    s = rng.normal(size=(n, m)) * 2.0
    p = np.exp(s / T_true)
    p /= p.sum(1, keepdims=True)
    pick = np.array([rng.choice(m, p=row) for row in p])
    s_true = s[np.arange(n), pick]
    logz = np.stack([np.log(np.exp(s / T).sum(1)) for T in fj.TEMPS], axis=1)
    assert fj.softmax_pick(s_true, logz, np.ones(n, bool)) in (4, 5, 6)


# ---------------------------------------------------------------------------------------------
# 結果抽取：主要買進、主要賣出、比例區間、金額區間
# ---------------------------------------------------------------------------------------------


def test_primary_by_key_largest_amount_ties_go_to_smallest_isin_index():
    key = np.array([5, 5, 5, 7, 7, 9, 9, 9])
    item = np.array([4, 2, 2, 8, 3, 6, 1, 6])
    amt = np.array([10.0, 6.0, 5.0, 4.0, 4.0, 3.0, 9.0, 4.0])
    uk, prim, tot, cnt = fj.primary_by_key(key, item, amt)
    # key 5：item 2 合計 11 > item 4 的 10；key 7：平手 → 較小編號 3；key 9：item 1 = 9 > item 6 = 7
    assert list(uk) == [5, 7, 9] and list(prim) == [2, 3, 1]
    assert list(tot) == [21.0, 8.0, 16.0] and list(cnt) == [2, 2, 2]


def test_primary_by_key_empty_and_single():
    uk, prim, tot, cnt = fj.primary_by_key(np.array([], int), np.array([], int), np.array([]))
    assert len(uk) == 0
    uk, prim, tot, cnt = fj.primary_by_key(np.array([3]), np.array([9]), np.array([2.5]))
    assert list(prim) == [9] and tot[0] == 2.5 and cnt[0] == 1


def test_fraction_bin_edges_and_full_tolerance():
    sold = np.array([1.0, 4.999, 5.0, 9.0, 9.99999, 10.0, 12.0, 3.0, 1.0])
    held = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.0, np.nan])
    b = fj.fraction_bin(sold, held)
    assert list(b) == [0, 0, 1, 1, 2, 2, 2, -1, -1]  # 9.99999/10 在容許誤差內 = 全部賣出；賣出量超過持有量 = 全部賣出；持有量 0 或缺值 = 不適用
    assert fj.fraction_bin(np.array([float(np.float32(7.3))]), np.array([7.3]))[0] == 2  # float32 持有量 vs float64 賣出量


def test_amount_bins_are_fixed_from_training_only():
    rng = np.random.default_rng(8)
    train = np.exp(rng.normal(8, 1, 5000))
    edges = fj.amount_edges(np.log(train))
    assert len(edges) == fj.S4_BINS - 1
    b = fj.amount_bin(train, edges)
    assert np.bincount(b, minlength=fj.S4_BINS).min() > 0.18 * len(train)  # 訓練期內大約各占五分之一
    # 之後的資料再大再小，邊界不變、區間落在兩端
    assert list(fj.amount_bin(np.array([1e-3, 1e12, 0.0]), edges)) == [0, fj.S4_BINS - 1, -1]
    assert np.array_equal(fj.amount_edges(np.log(train)), edges)


# ---------------------------------------------------------------------------------------------
# 合成世界（面板、持倉、結果、候選集）
# ---------------------------------------------------------------------------------------------


def px(isin: str, d: pd.Timestamp) -> float:
    k = (d - START).days
    return {A: 10.0 + 0.02 * k, A2: 20.0 + 0.01 * k, B: 100.0 + 0.01 * k, F: 5.0 + 0.01 * k, D: 8.0 + 0.01 * k, G: 7.0 + 0.01 * k}[isin]


def cp_frame() -> pd.DataFrame:
    rows = [(i, d, px(i, d)) for i in (A, A2, B, F, D, G) for d in DAYS]
    return pd.DataFrame(rows, columns=["ISIN", "date", "closePrice"])


def ai_frame() -> pd.DataFrame:
    return pd.DataFrame({"ISIN": [A, A2, B, F, D, G], "assetCategory": ["Stock", "Stock", "Bond", "MTF", "Stock", "Stock"], "assetSubCategory": [None, None, "Corporate", "Equity", None, None],
                         "sector": ["Energy", "Technology", "Corporate", None, "Energy", "Energy"], "timestamp": TS("2018-01-02")})


def trade(cust: str, isin: str, side: str, date: str, units: float, tid: int, value: float | None = None) -> dict:
    d = TS(date)
    return {"customerID": cust, "ISIN": isin, "transactionID": tid, "transactionType": side, "date": d, "totalValue": units * px(isin, d) if value is None else value, "units": units, "channel": "Internet Banking"}


def tx_frame(through: str | None = None) -> pd.DataFrame:
    rows = [
        trade("C1", A, "Buy", "2018-01-02", 10, 1),            # 期初載入
        trade("C1", A, "Buy", "2018-02-07", 10, 2),            # 第 5 週
        trade("C1", A, "Sell", "2018-03-14", 5, 3),            # 第 10 週：賣一半
        trade("C1", F, "Buy", "2018-03-15", 20, 4),            # 第 10 週：同週買基金 → 都有
        trade("C1", A2, "Buy", "2018-05-02", 5, 5),            # 第 17 週
        trade("C1", A, "Sell", "2018-06-13", 15, 6),           # 第 23 週：A 剩 15，全部賣出
        trade("C2", B, "Buy", "2018-04-04", 5, 7),
        trade("C2", F, "Buy", "2018-06-13", 4, 8),
        trade("C2", B, "Buy", "2018-07-11", 7, 9),
        trade("C3", D, "Buy", "2018-01-02", 10, 10),           # 只有期初載入
        trade("C4", B, "Buy", "2018-01-02", 3, 11),
        trade("C4", A, "Buy", "2018-02-14", 2, 12),
        trade("C4", A, "Sell", "2018-04-04", 2, 13),
        trade("C5", A, "Buy", "2018-03-07", 2, 14),
        trade("C5", G, "Buy", "2018-03-14", 3, 15),
        trade("C5", F, "Buy", "2018-05-30", 3, 16),
        trade("C5", A2, "Buy", "2018-07-04", 2, 17),
        trade("C5", A, "Sell", "2018-08-08", 2, 18),
        trade("C6", A2, "Buy", "2018-01-16", 3, 19),
        trade("C6", A2, "Buy", "2018-01-30", 3, 20),
        trade("C6", A2, "Buy", "2018-03-14", 3, 21),
        # C7：同一週買兩檔且金額相同（平手 → 較小的 ISIN 編號是 A），另賣出一檔不在持倉的 ISIN（OTHER_SELL）
        trade("C7", A, "Buy", "2018-01-03", 1, 22, value=100.0),
        trade("C7", A2, "Buy", "2018-02-06", 1, 23, value=500.0),
        trade("C7", A, "Buy", "2018-02-07", 1, 24, value=500.0),
        trade("C7", D, "Sell", "2018-03-21", 1, 25),
        trade("C7", A2, "Buy", "2018-04-10", 9, 26),
    ]
    df = pd.DataFrame(rows)
    return df if through is None else df[df["date"] <= TS(through)].reset_index(drop=True)


def ci_frame(custs=("C1", "C2", "C3", "C4", "C5", "C6", "C7")) -> pd.DataFrame:
    return pd.DataFrame([{"customerID": c, "customerType": "Mass", "riskLevel": "Income", "investmentCapacity": "CAP_LT_30K", "lastQuestionnaireDate": TS("2017-06-01"), "timestamp": TS("2018-01-02")} for c in custs])


def build_world(through: str | None = None, data_end: pd.Timestamp = DATA_END) -> fj.JointData:
    tx, ai, cp = tx_frame(through), ai_frame(), cp_frame()
    cp = cp[cp["date"] <= data_end]
    data = fp.build_panel(tx, ci_frame(), ai, cp, CFG, data_end)
    jd = fj.JointData(data.panel, data.customers, data.positions, tx, ai, cp, CFG)
    jd.ctx.is_dh = np.zeros(len(jd.ctx.customers), bool)  # 合成資料太小，DH 的抽法不重要；全部算非 DH
    jd.is_dh = np.zeros(jd.n, bool)
    return jd


@pytest.fixture(scope="module")
def world():
    return build_world()


def cid_of(jd: fj.JointData, c: str) -> int:
    return int(jd.ctx.customers.loc[jd.ctx.customers["customerID"] == c, "cid"].iloc[0])


def wk(date: str) -> int:
    return int(fp.week_of([TS(date)], START)[0])


def row_of(jd: fj.JointData, c: str, week: int) -> int:
    return int(np.flatnonzero((jd.cid == cid_of(jd, c)) & (jd.week == week))[0])


def test_outcomes_match_a_brute_force_reading_of_the_raw_trades(world):
    jd = world
    tx = tx_frame()
    tx = tx[tx["date"] != CFG.open_date]
    isins = jd.ctx.isins
    cmap = dict(zip(jd.ctx.customers["customerID"], jd.ctx.customers["cid"]))
    n_checked = 0
    for r in range(jd.n):
        c, t = int(jd.cid[r]), int(jd.week[r])
        sub = tx[(tx["customerID"].map(cmap) == c) & (fp.week_of(tx["date"], START) == t + 1)]
        buys, sells = sub[sub["transactionType"] == "Buy"], sub[sub["transactionType"] == "Sell"]
        assert bool(jd.out.has_buy[r]) == (len(buys) > 0) and bool(jd.out.has_sell[r]) == (len(sells) > 0)
        if len(buys):
            by = buys.groupby("ISIN")["totalValue"].sum()
            best = min(by.index, key=lambda i: (-by[i], isins.index(i)))
            assert isins[jd.out.buy_prim[r]] == best and jd.out.buy_amt[r] == pytest.approx(by.sum()) and jd.out.n_buy_assets[r] == len(by)
        else:
            assert jd.out.buy_prim[r] == -1
        if len(sells):
            by = sells.groupby("ISIN")["totalValue"].sum()
            best = min(by.index, key=lambda i: (-by[i], isins.index(i)))
            assert isins[jd.out.sell_prim[r]] == best
            assert jd.out.sell_units[r] == pytest.approx(sells[sells["ISIN"] == best]["units"].sum())
        n_checked += 1
    assert n_checked == jd.n


def test_primary_buy_tie_goes_to_the_smaller_isin(world):
    jd = world
    r = row_of(jd, "C7", wk("2018-02-06") - 1)  # 同一週（2018-02-06 與 02-07）買 A2 與 A，金額都是 500：平手 → 較小的 ISIN
    assert jd.out.has_buy[r] and jd.out.n_buy_assets[r] == 2 and jd.ctx.isins[jd.out.buy_prim[r]] == A
    # 另用 primary_by_key 驗證（A 的編號 < A2 的編號）
    assert jd.ctx.isins.index(A) < jd.ctx.isins.index(A2)
    uk, prim, _, _ = fj.primary_by_key(np.array([0, 0]), np.array([jd.ctx.isins.index(A2), jd.ctx.isins.index(A)]), np.array([500.0, 500.0]))
    assert jd.ctx.isins[prim[0]] == A


def test_sell_outcomes_partial_full_and_not_in_holdings(world):
    jd = world
    r_half = row_of(jd, "C1", wk("2018-03-14") - 1)  # 賣 5 / 持有 20（期初 10 + 買 10）
    assert jd.prim_pos[r_half] >= 0 and jd.s6_bin[r_half] == 0
    r_full = row_of(jd, "C1", wk("2018-06-13") - 1)  # 賣 15 / 持有 15
    assert jd.s6_bin[r_full] == 2
    r_other = row_of(jd, "C7", wk("2018-03-21") - 1)  # C7 賣 D，但持倉裡沒有 D
    assert jd.out.has_sell[r_other] and jd.prim_pos[r_other] == -1 and jd.s6_bin[r_other] == -1
    both = row_of(jd, "C1", wk("2018-03-14") - 1)
    assert jd.out.has_buy[both] and jd.out.has_sell[both] and jd.y_class[both] == 2


def test_outcome_flags_agree_with_panel_labels_on_every_row(world):
    jd = world
    jd._check_outcomes()  # 不一致會丟 AssertionError
    jd.y_class[0] = 2 if jd.y_class[0] != 2 else 1
    with pytest.raises(AssertionError):
        jd._check_outcomes()
    jd.y_class[0] = jd.panel["y_class"].to_numpy()[0]


def test_holdings_pairs_find_and_features(world):
    jd = world
    r = row_of(jd, "C1", wk("2018-03-01"))
    u, p = jd.H.pairs(jd.cid[[r]], jd.week[[r]])
    assert len(p) == jd.n_hold[r] and (u == 0).all()
    got = jd.H.find(np.array([jd.cid[r]]), np.array([jd.week[r]]), jd.H.isin[p[:1]])
    assert got[0] == p[0]
    assert jd.H.find(np.array([jd.cid[r]]), np.array([jd.week[r]]), np.array([jd.ctx.isins.index(G)]))[0] == -1
    assert jd.H.share[p].sum() == pytest.approx(1.0) and set(jd.H.rank[p].astype(int)) == set(range(1, len(p) + 1))


# ---------------------------------------------------------------------------------------------
# S3 母體 = 5B 的 P1 單位；因果性
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def p1_world(world):
    return fj.RowP1(world.ctx, world)  # 建構時內部斷言：母體（有買進、窗口完整的列）與 5B 的 P1 單位完全相同


def test_s3_population_equals_p1_units_and_truth_is_primary_only(world, p1_world):
    jd, p1 = world, p1_world
    buy = np.flatnonzero(jd.out.has_buy & (jd.split1 >= 0))
    assert len(buy) > 0 and p1.n_units == jd.n
    for r in buy[:30]:
        u, a = p1.gen_pairs(np.array([r]), fj.N_BACK)
        truth = p1.truth_flag(np.array([r]), u, a)
        assert truth.sum() <= 1  # 只有主要買進的那一檔是正解
        if truth.any():
            assert a[truth][0] == jd.out.buy_prim[r]
    no_buy = np.flatnonzero(~jd.out.has_buy)[:20]
    for r in no_buy:
        u, a = p1.gen_pairs(np.array([r]), fj.N_BACK)
        assert not p1.truth_flag(np.array([r]), u, a).any()


def test_base_population_mismatch_is_detected(world, monkeypatch):
    jd = world
    monkeypatch.setattr(jd.out, "has_buy", jd.out.has_buy.copy())
    jd.out.has_buy[np.flatnonzero(jd.out.has_buy)[0]] = False
    with pytest.raises(AssertionError):
        fj.RowP1(jd.ctx, jd)


def test_truncating_the_future_does_not_change_features():
    full = build_world()
    cut = pd.Timestamp("2018-08-15")
    part = build_world("2018-08-15", cut)
    L = fp.last_full_week(cut, START)
    assert full.ctx.customers["customerID"].tolist() == part.ctx.customers["customerID"].tolist()
    p1f, p1p = fj.RowP1(full.ctx, full), fj.RowP1(part.ctx, part)
    kf = {(int(c), int(w)): i for i, (c, w) in enumerate(zip(full.cid, full.week))}
    rows_p = [i for i in range(part.n) if part.week[i] <= L - 2]
    rows_f = np.array([kf[(int(part.cid[i]), int(part.week[i]))] for i in rows_p])
    rows_p = np.array(rows_p)
    assert len(rows_p) > 50
    assert np.array_equal(full.amt_feat[rows_f], part.amt_feat[rows_p], equal_nan=True)  # 自己的金額歷史
    assert np.array_equal(full.beh[rows_f], part.beh[rows_p], equal_nan=True)
    assert np.array_equal(full.own[rows_f], part.own[rows_p], equal_nan=True)
    assert np.array_equal(full.n_hold[rows_f], part.n_hold[rows_p])
    # 持股特徵（對每一列的全部持股）
    for i, j in list(zip(rows_p, rows_f))[::7]:
        up, pp = part.H.pairs(part.cid[[i]], part.week[[i]])
        uf, pf = full.H.pairs(full.cid[[j]], full.week[[j]])
        if len(pp) == 0:
            assert len(pf) == 0
            continue
        fp_, ff = fj.holding_feats(part, p1p, np.full(len(pp), i), pp), fj.holding_feats(full, p1f, np.full(len(pf), j), pf)
        assert np.array_equal(fp_, ff, equal_nan=True)
    # S3 的候選集與特徵
    some = rows_p[::11]
    somef = np.array([kf[(int(part.cid[i]), int(part.week[i]))] for i in some])
    for i, j in zip(some, somef):
        up, ap = p1p.gen_pairs(np.array([i]), fj.N_BACK)
        uf, af = p1f.gen_pairs(np.array([j]), fj.N_BACK)
        assert np.array_equal(ap, af)
        fa, fb = p1p.matrix(p1p.features(np.array([i]), up, ap)), p1f.matrix(p1f.features(np.array([j]), uf, af))
        assert np.array_equal(fa, fb, equal_nan=True)


def test_feature_lists_have_no_kyc_or_profitability():
    for names in (fm.BEH, fl.AMT, fp.OWN_HISTORY, fn.P1_FEATURES, fj.S5_NAMES):
        fj.feature_names_ok(list(names))
    with pytest.raises(AssertionError):
        fj.feature_names_ok(["act_wk_4w", "kyc_risk"])
    with pytest.raises(AssertionError):
        fj.feature_names_ok(["profitability"])


# ---------------------------------------------------------------------------------------------
# 階段閘與折
# ---------------------------------------------------------------------------------------------


class Stub:
    """check_period、period_fold 需要的最小欄位。"""

    def __init__(self, n=20_000, seed=0):
        rng = np.random.default_rng(seed)
        wk_ = rng.integers(0, 255, n)
        self.week = wk_
        self.t_start = fp.week_start(wk_ + 1, START)
        self.t_end = fp.week_end(wk_ + 1, START)
        self.is_dh = rng.random(n) < 0.2
        self.split1 = fp.window_split(wk_ + 1, wk_ + 1, fp.Config(), 255)


def test_stage_gate_refuses_test_rows_in_val_and_rehearse():
    s = Stub()
    n = len(s.week)
    ok = fj.Period("ok", (s.split1 == 0), (s.split1 == 1), (s.split1 == 1), True)
    fj.check_period(ok, s, "val")
    for field in ("train", "cal", "ev"):
        kw = {"train": s.split1 == 0, "cal": s.split1 == 1, "ev": s.split1 == 1}
        kw[field] = (s.split1 == 2) | (s.split1 == 0)
        with pytest.raises(AssertionError):
            fj.check_period(fj.Period("bad", kw["train"], kw["cal"], kw["ev"], False), s, "rehearse")
    fj.check_period(fj.Period("test", s.split1 == 0, s.split1 == 1, s.split1 == 2, False), s, "test")  # test 階段允許
    assert n > 0


def test_main_period_val_never_selects_test_rows():
    s = Stub()
    s.cid = np.zeros(len(s.week), int)
    for stage in ("val", "rehearse"):
        per = fj.period_main(s, stage)
        assert not (s.split1[per.train | per.cal | per.ev] == 2).any()
        assert not (per.train & s.is_dh).any() and not (per.cal & s.is_dh).any()  # DH 不進任何擬合
    assert (s.split1[fj.period_main(s, "test").ev] == 2).all()


def test_folds_use_only_the_past_and_exclude_dh_from_fitting():
    s = Stub()
    for q in ("2019Q3", "2019Q4"):
        per = fj.period_fold(s, q, "val")
        qs, qe = fj.quarter_bounds(q)
        ps, pe = fj.quarter_bounds(fj.prev_quarter(q))
        assert (s.t_end[per.train] < ps).all() and (s.t_start[per.cal] >= ps).all() and (s.t_end[per.cal] <= pe).all()
        assert (s.t_start[per.ev] >= qs).all() and (s.t_end[per.ev] <= qe).all()
        assert not (per.train & s.is_dh).any() and not (per.cal & s.is_dh).any()
        assert not (per.train & per.cal).any() and not (per.cal & per.ev).any()
        assert per.train.sum() > 0 and per.cal.sum() > 0 and per.ev.sum() > 0
        assert (s.t_end[per.train | per.cal | per.ev] <= pd.Timestamp("2019-12-31")).all()


@pytest.mark.parametrize("q", ["2020Q1", "2021Q4", "2022Q1", "2022Q4"])
def test_confirmatory_folds_are_refused_outside_the_test_stage(q):
    s = Stub()
    with pytest.raises(AssertionError):
        fj.period_fold(s, q, "val")
    with pytest.raises(AssertionError):
        fj.period_fold(s, q, "rehearse")


def test_confirmatory_fold_and_partial_last_quarter_in_test_stage():
    s = Stub()
    per = fj.period_fold(s, "2022Q4", "test")
    assert (s.t_end[per.ev] <= pd.Timestamp("2022-11-27")).all()  # 2022Q4 只到 2022-11-27
    assert (s.t_end[per.train | per.cal | per.ev] <= pd.Timestamp("2022-11-27")).all()
    assert (s.t_end[per.train] < pd.Timestamp("2022-07-01")).all()


def test_quarter_helpers():
    assert fj.prev_quarter("2020Q1") == "2019Q4" and fj.prev_quarter("2019Q3") == "2019Q2"
    s, e = fj.quarter_bounds("2019Q4")
    assert s == pd.Timestamp("2019-10-01") and e == pd.Timestamp("2019-12-31")
    assert fj.DEV_FOLDS == ("2019Q3", "2019Q4") and fj.CONFIRM_FOLDS[0] == "2020Q1" and fj.CONFIRM_FOLDS[-1] == "2022Q4" and len(fj.CONFIRM_FOLDS) == 12
    assert not set(fj.DEV_FOLDS) & set(fj.CONFIRM_FOLDS)


def _run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["far_joint.py", *argv])
    return fj.main()


def test_test_stage_requires_confirmation_and_refuses_quick(monkeypatch):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--stage", "test")
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--stage", "test", "--confirm-final", "--quick")
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--stage", "rehearse", "--quick")


def test_test_stage_requires_locked_selection(monkeypatch):
    monkeypatch.setattr(fj, "LOCKED", {})
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--stage", "test", "--confirm-final")


def test_locked_is_filled_before_the_test_run():
    assert set(fj.LOCKED) >= {"S2", "S3", "S4", "S5", "S6"}


# ---------------------------------------------------------------------------------------------
# 階段整合：合成世界上整條路徑能跑、沒有 0 機率
# ---------------------------------------------------------------------------------------------


def synth_period(jd: fj.JointData) -> fj.Period:
    return fj.Period("synth", (jd.split1 == 0), (jd.split1 == 1), (jd.split1 == 2) | (jd.split1 == 1), False)


def test_conditional_stages_run_end_to_end_with_no_zero_probabilities(world, p1_world):
    jd, p1 = world, p1_world
    per = synth_period(jd)
    cond = fj.run_conditional(jd, p1, per, True, None, p_trade=np.full(jd.n, 0.05))
    for s in fj.STAGES[1:]:
        for t in fj.TIERS:
            v = cond["lp"][s][t]
            assert not np.isinf(v).any()
            assert np.nanmax(v) <= 1e-12 if np.isfinite(v).any() else True  # 對數機率 ≤ 0
    assert all(cond["info"][s]["dropped"] for s in ("S2", "S3", "S5", "S6"))  # 合成資料的訓練事件 < 300：全部走丟棄規則
    for s in ("S2", "S3", "S4", "S5", "S6"):
        a, b = cond["lp"][s]["model"], cond["lp"][s]["L1"]
        assert np.array_equal(a, b, equal_nan=True)  # 丟棄 = 模型層就是 L1 層，所有層一致
    assert np.isfinite(cond["pfund"][per.ev | per.cal]).all()
    for k in ("pfund", "pbond"):
        v = cond[k][np.isfinite(cond[k])]
        assert ((v > 0) & (v < 1)).all()
    # S4 邊界只由訓練期決定
    tr_buy = jd.out.has_buy & per.train
    assert np.array_equal(cond["edges"], fj.amount_edges(np.log(jd.out.buy_amt[tr_buy])))


def test_joint_report_and_stage_report_run_and_conditional_equals_sum_of_stage_terms(world, p1_world):
    jd, p1 = world, p1_world
    per = synth_period(jd)
    cond = fj.run_conditional(jd, p1, per, True, None, p_trade=np.full(jd.n, 0.05))
    rows = np.flatnonzero(per.ev & (jd.y_trade == 1))
    jr = fj.joint_report(jd, cond["lp"], rows, 50)
    cnd = fj.total_from_terms({s: cond["lp"][s]["model"][rows] for s in fj.STAGES[1:]})[0]
    assert jr["mean_cond_nll_nats"]["model"]["value"] == pytest.approx(float(-cnd.mean()), rel=1e-5)
    manual = np.zeros(len(rows))
    for s in fj.STAGES[1:]:
        manual += np.nan_to_num(cond["lp"][s]["model"][rows])
    assert np.allclose(cnd, manual)
    assert fj.stage_report(jd, cond["lp"], {"gate3": cond["gate3"], "gate5": cond["gate5"]}, rows, 50)["S3"]["n"] > 0


# ---------------------------------------------------------------------------------------------
# 表格階段：丟棄規則與機率檢查
# ---------------------------------------------------------------------------------------------


class Tab:
    def __init__(self, n, n_cl, seed=0):
        rng = np.random.default_rng(seed)
        self.cluster = rng.integers(0, n_cl, n)
        self.week = rng.integers(0, 60, n)
        self.X = rng.normal(size=(n, 4)).astype(np.float32)
        z = self.X[:, 0] * 1.5 + rng.normal(size=n)
        self.y = np.digitize(z, [-0.5, 0.8]).astype(np.int64)
        self.counts = rng.integers(0, 4, (n, 3)).astype(np.float32)


def tab_run(t: Tab, n_train: int, crossfit=False):
    n = len(t.y)
    idx = np.arange(n)
    per = fj.Period("t", idx < n_train, (idx >= n_train) & (idx < n_train + 400), idx >= n_train + 400, crossfit)
    pop = np.ones(n, bool)
    return fj.tab_stage("T", t, per, lambda r: t.X[r], ["a", "b", "c", "d"], t.y, pop, t.counts, 3, np.flatnonzero(per.ev | per.cal))


def test_drop_rule_by_events_and_by_clusters_uses_l1_in_every_tier():
    small = Tab(900, 400)
    r = tab_run(small, 200)  # 訓練事件 200 < 300
    assert r["info"]["dropped"] and r["model"] is None and np.array_equal(r["P"]["model"], r["P"]["L1"])
    few_cl = Tab(3000, 50)
    r2 = tab_run(few_cl, 2000)  # 事件夠，但群 50 < 100
    assert r2["info"]["dropped"] and r2["info"]["train_clusters"] < fj.DROP_MIN_CLUSTERS
    for P in (r["P"], r2["P"]):
        for v in P.values():
            assert np.allclose(v.sum(1), 1.0) and (v > 0).all()


def test_tab_stage_model_tier_probabilities_are_positive_and_beat_the_prior():
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    t = Tab(6000, 800, seed=3)
    r = tab_run(t, 4000)
    assert not r["info"]["dropped"] and r["model"] in ("L2", "L3")
    for v in r["P"].values():
        assert np.allclose(v.sum(1), 1.0) and (v >= fj.EPS_FLOOR * 0.99).all()
    nll = {k: float(fj.nll_rows(v[400:], t.y[4400:]).mean()) for k, v in r["P"].items()}  # P 的列順序 = 校準期 400 列 + 評估期
    assert nll["model"] < nll["L0"]


def test_tab_stage_crossfit_shrinkage_runs():
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    t = Tab(1500, 400, seed=4)
    r = tab_run(t, 600, crossfit=True)
    assert np.allclose(r["P"]["L1"].sum(1), 1.0)


def test_stage_lp_masks_not_applicable_rows():
    P = np.array([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]])
    lp = fj.stage_lp(P, np.array([0, -1, 1]))
    assert lp[0] == pytest.approx(math.log(0.5)) and np.isnan(lp[1]) and lp[2] == pytest.approx(math.log(0.1))


def test_dirichlet_and_own_counts():
    prior = np.array([0.5, 0.3, 0.2])
    assert np.allclose(fj.dirichlet(np.zeros((1, 3)), prior, 5.0), prior)
    big = fj.dirichlet(np.array([[100.0, 0, 0]]), prior, 5.0)
    assert big[0, 0] > 0.95 and big.sum() == pytest.approx(1.0)
    bm = np.array([[-1, 0, 0, 2, -1], [1, -1, -1, -1, 1]], np.int8)
    c = fj.own_counts(bm, 3, np.array([0, 0, 1]), np.array([1, 3, 4]))
    assert c.tolist() == [[1, 0, 0], [2, 0, 1], [0, 2, 0]]  # 第 t 週（含）以前的次數


# ---------------------------------------------------------------------------------------------
# 衍生指標、彙總、分群校準
# ---------------------------------------------------------------------------------------------


def test_derived_indicator_formulas_on_a_toy_example():
    pt = np.array([0.1, 0.5, 1.0])
    p_buy, p_sell = np.array([0.6, 0.5, 0.2]), np.array([0.7, 0.5, 0.9])  # 買進 = 只買 + 都有；賣出 = 只賣 + 都有
    p_fund, p_bond = np.array([0.3, 0.0, 0.5]), np.array([0.1, 0.2, 0.0])
    d = fj.derive_indicators(pt, p_buy, p_sell, p_fund, p_bond)
    assert np.allclose(d["D1"], [0.1 * 0.6 * 0.3, 0.0, 0.1]) and np.allclose(d["D2"], [0.006, 0.05, 0.0]) and np.allclose(d["D5"], [0.07, 0.25, 0.9])
    # p_buy、p_sell 由 S2 的三類機率組成
    P2 = np.array([[0.3, 0.4, 0.3]])
    assert (P2[:, 0] + P2[:, 2])[0] == pytest.approx(0.6) and (P2[:, 1] + P2[:, 2])[0] == pytest.approx(0.7)


def test_weekly_aggregate_helpers_wape_and_baselines():
    weeks = np.array([3, 4, 5])
    rate = np.array([0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4])
    n_t = np.array([100.0, 100.0, 100.0])
    b = fj.baseline_forecasts(rate, weeks, n_t, np.array(0.25))
    assert np.allclose(b["last_week"], [0.0, 10.0, 20.0]) and np.allclose(b["constant_train_rate"], 25.0)
    assert b["mean_4w"][2] == pytest.approx(np.mean(rate[1:5]) * 100)  # 原點週 5 只用週 1 到 4
    bb = fl.BlockBoot(weeks, 2, 100)
    e = fj.wape_est(bb, np.array([10.0, 20.0, 30.0]), np.array([10.0, 10.0, 40.0]))
    assert e.point == pytest.approx(20.0 / 60.0)
    e2 = fj.wape_est(bb, np.array([[1.0, 2.0], [3.0, 4.0], [0, 0]]), np.array([[1.0, 1.0], [4.0, 4.0], [1, 1]]))
    assert e2.point == pytest.approx((1 + 1 + 2) / 12)


def test_ece_and_segment_ratio_band():
    rng = np.random.default_rng(9)
    p = rng.random(5000) * 0.3
    y = (rng.random(5000) < p).astype(float)
    assert fj.ece10(p, y) < 0.02
    assert fj.ece10(np.clip(p * 2, 0, 1), y) > 0.1
    lab = {"v": np.array(["a"] * 300 + ["b"] * 100)}
    tab = fj.seg_table(lab, lambda m: {"model": (1.0 if m.sum() == 300 else 1.5, 0.01)})
    assert [r["qualifies"] for r in tab] == [True, False]
    assert tab[0]["tiers"]["model"]["in_band"] and not tab[1]["tiers"]["model"]["in_band"]
    summ = fj.seg_summary(tab)
    assert summ["qualifying_segments"] == 1 and summ["all_in_band_model"]  # 不到 200 個事件的分群不計入


def test_nats_to_bits():
    assert fj.nats_to_bits(math.log(2.0)) == pytest.approx(1.0)


def test_write_is_atomic_and_leaves_no_partial_file(tmp_path):
    target = tmp_path / "out.json"
    fj.write(target, {"a": np.float64(1.5), "b": [np.int64(2)]})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1.5, "b": [2]}
    assert not (tmp_path / "out.json.part").exists()


# ---------------------------------------------------------------------------------------------
# 修訂 A1–A6：D4 平均臂、三種非劣性標籤、學習式 OTHER 閘、shiftcheck
# ---------------------------------------------------------------------------------------------


def _cmp(cap, ll):
    return {"capture10_gain_pp": {"value": sum(cap) / 2, "lo": cap[0], "hi": cap[1]}, "logloss_gain_rel": {"value": sum(ll) / 2, "lo": ll[0], "hi": ll[1]}}


def test_noninferiority_three_outcome_labels():
    assert fj.ni_label(_cmp((-1.0, 3.0), (-0.01, 0.02)))["label"] == "non_inferior"
    assert fj.ni_label(_cmp((-9.0, 6.0), (-0.01, 0.02)))["label"] == "inconclusive"  # 區間跨過界線：不叫「否」
    assert fj.ni_label(_cmp((-1.0, 3.0), (-0.05, 0.03)))["label"] == "inconclusive"
    assert fj.ni_label(_cmp((-25.0, -9.0), (-0.4, -0.3)))["label"] == "inferior"  # 上界低於界線
    assert fj.ni_label(_cmp((-1.0, 3.0), (-0.4, -0.03)))["label"] == "inferior"  # 任何一項的上界低於界線
    assert fj.ni_label(_cmp((-2.0, 3.0), (0.0, 0.02)))["label"] == "inconclusive"  # 下界剛好等於界線不算高於
    assert fj.ni_label(_cmp((-1.0, 3.0), (-0.01, 0.02)))["non_inferior"] is True


def test_shift_fit_recovers_a_prior_shift_and_is_identity_when_calibrated():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(12)
    base = np.array([0.9, 0.05, 0.01, 0.04])
    true = np.array([0.6, 0.05, 0.02, 0.33])
    y = rng.choice(4, size=20000, p=true)
    b = fj.shift_fit(np.log(np.tile(base, (len(y), 1))), y)
    assert b[0] == 0.0
    p = fj.shift_apply(np.log(base)[None, :], b)[0]
    assert np.allclose(p, np.bincount(y, minlength=4) / len(y), atol=1e-3)
    y0 = rng.choice(4, size=20000, p=base)
    b0 = fj.shift_fit(np.log(np.tile(base, (len(y0), 1))), y0)
    assert np.abs(b0).max() < 0.15
    assert fj.shift_apply(np.log(np.tile(base, (3, 1))), np.zeros(4)).sum(1) == pytest.approx(1.0)


def test_gate_labels_and_market_are_causal_and_consistent(world):
    jd = world
    p1 = fj.RowP1(jd.ctx, jd)
    y, cand = fj.gate_labels(jd, p1)
    cm = p1.tabs.candidate_matrix(fj.N_BACK, p1.ctx.price)
    hb = np.flatnonzero(jd.out.has_buy)
    assert (y[~jd.out.has_buy] == -1).all() and (y[hb] >= 0).all()
    assert ((y[hb] == 0) == cm[jd.out.buy_prim[hb], jd.week[hb]]).all()
    other = hb[y[hb] > 0]
    assert (y[other] - 1 == np.clip(jd.cat_of[jd.out.buy_prim[other]], 0, 2)).all()
    assert (cand[:, 0] == cm.sum(0)).all()
    mk = fj.gate_market(jd, y, jd.W)
    for t in (5, 20, 30):  # 手算：原點週 t 用目標週 t−12..t 的非 DH 買進列
        sel = (y >= 0) & ~jd.is_dh & (jd.week + 1 >= t - 12) & (jd.week + 1 <= t)
        tot = sel.sum()
        for k in (1, 2, 3):
            assert mk[t, k - 1] == pytest.approx((y[sel] == k).sum() / max(tot, 1), abs=1e-6)
        assert mk[t, 3] == pytest.approx(math.log1p(tot), abs=1e-5)
    cut = pd.Timestamp("2018-08-15")  # 截掉未來，過去的週不變
    part = build_world("2018-08-15", cut)
    p1p = fj.RowP1(part.ctx, part)
    yp, _ = fj.gate_labels(part, p1p)
    mkp = fj.gate_market(part, yp, part.W)
    L = fp.last_full_week(cut, START)
    assert np.allclose(mkp[: L - 1], mk[: L - 1], atol=1e-6)


def test_gate_stage_tiers_are_probabilities_and_constant_tier_is_the_v1_gate(world, p1_world):
    jd, p1 = world, p1_world
    per = synth_period(jd)
    pr = np.flatnonzero(per.ev | per.cal)
    g = fj.gate_stage(jd, p1, per, pr)
    for t, P in g["P"].items():
        assert P.shape == (len(pr), 4) and np.allclose(P.sum(1), 1.0) and (P > 0).all()
    y = g["y"]
    va = np.flatnonzero((y >= 0) & per.cal)
    if len(va):
        q, sh = fj.other_gate(y[va] > 0, y[va] - 1, 3)
        v1 = np.r_[1 - q, q * sh]
        assert np.allclose(g["P"]["constant"][0], fj.floor_mix(v1), atol=1e-9)  # 常數層 = 登錄的 v1 閘
    assert g["best"] in fj.S3GATE_TIERS and g["info"]["dropped_model"]  # 合成資料訓練事件 < 300


def test_bin_mean_arm_is_the_training_arithmetic_mean_in_currency(world, p1_world):
    jd, p1 = world, p1_world
    per = synth_period(jd)
    cond = fj.run_conditional(jd, p1, per, True, None, p_trade=np.full(jd.n, 0.05))
    tr = jd.out.has_buy & per.train
    b = fj.amount_bin(jd.out.buy_amt[tr], cond["edges"])
    for k in range(fj.S4_BINS):
        if (b == k).any():
            assert cond["bin_mean"][k] == pytest.approx(jd.out.buy_amt[tr][b == k].mean())
            assert cond["bin_mean"][k] >= cond["bin_val"][k] - 1e-9  # 平均 ≥ 中位數取 exp（Jensen；單一區間內的中位數 ≤ 平均在此資料成立）
    assert np.isfinite(cond["e_amt_mean"][per.ev | per.cal]).all()
    assert "S3gate" in cond["selected"]


def test_shift_period_masks_never_touch_test_rows_or_2022():
    s = Stub()
    per = fj.period_shift(s)
    assert not (s.split1[per.train | per.cal | per.ev] == 2).any()
    assert (s.t_end[per.train] < pd.Timestamp("2021-01-01")).all()
    assert (s.t_start[per.cal] >= pd.Timestamp("2021-01-01")).all() and (s.t_end[per.cal] <= pd.Timestamp("2021-06-30")).all()
    assert (s.split1[per.ev] == 1).all() and not per.crossfit
    assert not (per.train & s.is_dh).any() and not (per.cal & s.is_dh).any()
    assert per.train.sum() > 0 and per.cal.sum() > 0 and per.ev.sum() > 0
    assert not (per.cal & per.ev).any()
    assert fj.period_main(s, "shiftcheck").name == "shiftcheck"
    with pytest.raises(AssertionError):  # 若遮罩選到測試期，閘會中止
        bad = fj.Period("bad", per.train, per.cal, per.ev | (s.split1 == 2), False, last_allowed_target_end=pd.Timestamp("2021-12-31"))
        fj.check_period(bad, s, "shiftcheck")


def test_shiftcheck_stage_is_refused_with_quick_and_with_empty_locked(monkeypatch):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--stage", "shiftcheck", "--quick")
    monkeypatch.setattr(fj, "LOCKED", {})
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--stage", "shiftcheck")


def test_locked_has_the_gate_key_and_peak_memory_helper():
    assert fj.LOCKED["S3gate"]["best"] in fj.S3GATE_TIERS
    pm = fj.peak_memory_gb()
    assert pm is None or pm > 0
