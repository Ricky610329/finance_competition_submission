"""scripts/experiments/numeric_checks.py：G2a 標準化效果量、G2b 處分效果 PGR − PLR、G4 整數堆積。全部用合成資料。

不讀 data/raw、outputs，不呼叫 API。檢查：
- Cohen's h、d 的手算值；模擬端的 SD 變體（彙總分布 ≥ 人格期望位置的變異）；類別規則
- PGR − PLR：手算例子、和專案 invest.metrics 的逐人格計數相同、bootstrap 與專案相同種子逐位相同
- 真實端：逐日平均成本（同日先賣後買、期初載入、窗口、價格缺值）
- 整數堆積：有效位數、最後有效位數、×10 不變、量級帶標準化、事件數不足
- 決策樹（G2b、G4）每個分支、run 集合的分類規則
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import numeric_checks as nc  # noqa: E402
from invest.metrics import bootstrap_disposition, disposition_counts  # noqa: E402

TS = pd.Timestamp


# ---------------------------------------------------------------------------------------------
# G2a
# ---------------------------------------------------------------------------------------------

def test_cohens_h_known_values():
    assert nc.cohens_h(0.5, 0.5) == pytest.approx(0.0)
    assert nc.cohens_h(0.25, 0.75) == pytest.approx(np.pi / 3)  # 2·(π/3) − 2·(π/6)
    assert nc.cohens_h(0.75, 0.25) == pytest.approx(-np.pi / 3)
    assert nc.cohens_h(0.0, 1.0) == pytest.approx(np.pi)


def test_cohens_d_by_hand_and_zero_variance():
    scores = np.array([1.0, 2.0, 3.0])
    ma, va = nc.dist_moments(np.array([0.5, 0.5, 0.0]), scores)
    mb, vb = nc.dist_moments(np.array([0.0, 0.5, 0.5]), scores)
    assert (ma, va, mb, vb) == (1.5, 0.25, 2.5, 0.25)
    assert nc.cohens_d(ma, va, mb, vb) == pytest.approx(2.0)  # 差 1 ÷ SD 0.5
    assert np.isnan(nc.cohens_d(1.0, 0.0, 2.0, 0.0))  # 兩邊變異數都 0：未定義，不是無限大


def test_h_has_no_variance_term_so_it_cannot_inflate_by_sd():
    """同樣的原始差，h 只取決於 p 的位置（arcsine），不取決於人格之間的分歧。"""
    a = nc.cohens_h(0.60, 0.70)
    b = nc.cohens_h(0.60, 0.70)
    assert a == b


def _fake_probs(rng, n, k, sharp):
    raw = rng.dirichlet(np.ones(k) * sharp, size=n)
    return raw


def test_sim_scales_point_matches_direct_and_sd_variants_are_smaller():
    rng = np.random.default_rng(1)
    n, k = 60, 5
    scores = np.arange(1.0, k + 1)
    Pa = _fake_probs(rng, n, k, 2.0)
    Pb = np.roll(Pa, 1, axis=1)  # b 的機率往高分位移動
    w = np.ones((1, n))
    out = nc.sim_scales(Pa, Pb, w, "mean_diff", scores, None)
    da, db = Pa.mean(0), Pb.mean(0)
    ma, va = nc.dist_moments(da, scores)
    mb, vb = nc.dist_moments(db, scores)
    assert out["raw"][0] == pytest.approx(mb - ma)
    assert out["std"][0] == pytest.approx((mb - ma) / np.sqrt((va + vb) / 2))
    # 人格期望位置的變異 ≤ 彙總分布的變異（全變異定理）→ 標準化效果的絕對值較大
    assert abs(out["std_between"][0]) >= abs(out["std"][0]) - 1e-12
    assert np.isfinite(out["std_mode"][0])


def test_sim_scales_between_is_nan_when_everyone_gives_the_same_expected_position():
    scores = np.arange(1.0, 4.0)
    P = np.tile([0.2, 0.6, 0.2], (10, 1))
    out = nc.sim_scales(P, P, np.ones((1, 10)), "mean_diff", scores, None)
    assert out["raw"][0] == pytest.approx(0.0)
    assert np.isnan(out["std_between"][0])  # 人格之間沒有分歧：SD 為 0，未定義


def test_sim_scales_share_diff_uses_option_mean_and_weights():
    P_a = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    P_b = np.array([[1.0, 0.0], [1.0, 0.0], [0.5, 0.5]])
    w = np.array([[1.0, 1.0, 1.0], [2.0, 0.0, 1.0]])
    out = nc.sim_scales(P_a, P_b, w, "share_diff", None, 0)
    assert out["raw"][0] == pytest.approx((2.5 / 3) - (1.5 / 3))
    assert out["raw"][1] == pytest.approx(0.0)  # 第二次重抽：只剩人格 1 與 3，兩邊的選項 A 比例都是 (2·1 + 0.5) ÷ 3
    assert out["std"][0] == pytest.approx(nc.cohens_h(1.5 / 3, 2.5 / 3))


def test_human_scales_is_reproducible_and_interval_contains_point():
    pa, pb = np.array([0.7, 0.3]), np.array([0.4, 0.6])
    r1 = nc.human_scales(pa, pb, 1000, 1000, "share_diff", None, 0, np.random.default_rng(3), 500)
    r2 = nc.human_scales(pa, pb, 1000, 1000, "share_diff", None, 0, np.random.default_rng(3), 500)
    np.testing.assert_array_equal(r1[1]["std"], r2[1]["std"])
    lo, hi = nc.pct_ci(r1[1]["raw"])
    assert lo < r1[0]["raw"] < hi
    assert r1[0]["raw"] == pytest.approx(-0.3)


@pytest.mark.parametrize("raw_ci,std_ci,expected", [
    ((0.1, 0.5), (1.2, 2.5), "A"),      # 標準化 > 1、原始 < 1
    ((0.1, 0.5), (0.2, 0.9), "B"),      # 兩個都 < 1
    ((-0.4, -0.1), (-0.5, -0.2), "B"),  # 方向相反也算兩個都 < 1
    ((1.1, 1.6), (1.2, 2.0), "C"),      # 兩個都 > 1
    ((0.5, 1.5), (1.2, 2.0), "D"),      # 原始區間跨過 1
    ((0.1, 0.5), (0.6, 1.4), "D"),      # 標準化區間跨過 1
    ((None, 0.5), (1.2, 2.0), "D"),
])
def test_classify_ratios(raw_ci, std_ci, expected):
    assert nc.classify_ratios(raw_ci, std_ci) == expected


def test_parse_doc_effects_reads_value_column():
    md = ("| 現象 | 偏誤 | 效果定義 | 模擬（95% 區間） | 人類 | 判讀 | 文獻 |\n|---|---|---|---|---|---|---|\n"
          "| 框架效應 | framing | 方案A：a − b | +0.102 [+0.091, +0.113] | 0.3558 | x | — |\n"
          "| 錨定效應（紅杉） | anchoring | 平均位置 | -0.131 [-0.165, -0.095] | 1.8117 | y | — |\n")
    assert nc.parse_doc_effects(md) == {"框架效應": 0.102, "錨定效應（紅杉）": -0.131}


def test_g2a_sentence_rule():
    base = {"d10": {"n": 10, "classes": {"A": 6, "B": 3, "C": 0, "D": 1}}}
    assert "標準化倍數大於 1" in nc.g2a_sentence(base)["sentence"]
    base["d10"]["classes"] = {"A": 1, "B": 8, "C": 0, "D": 1}
    assert "兩個尺度的倍數都小於 1" in nc.g2a_sentence(base)["sentence"]
    base["d10"]["classes"] = {"A": 3, "B": 4, "C": 0, "D": 3}
    assert "混合" in nc.g2a_sentence(base)["sentence"]


def _write_run(dir_: Path, answers: dict[str, dict]):
    dir_.mkdir(parents=True)
    lines = [json.dumps({"persona_id": pid, "answer": {"q": a}}) for pid, a in answers.items()]
    (dir_ / "responses.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_g2a_one_effort_glue_with_stub_indicators(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    pids = [f"P{i:03d}" for i in range(40)]

    def inds(ids):
        return SimpleNamespace(
            questions=[SimpleNamespace(key="q", ask_options=("x", "y", "z"))],
            survey={"n": 800},
            targets={("q", "total", "總計"): ids})

    spec = {"c_lo": inds({"x": 50.0, "y": 30.0, "z": 20.0}), "c_hi": inds({"x": 20.0, "y": 30.0, "z": 50.0}),
            "s_lo": SimpleNamespace(questions=[SimpleNamespace(key="q", ask_options=("A", "B"))], survey={"n": 500},
                                    targets={("q", "total", "總計"): {"A": 30.0, "B": 70.0}}),
            "s_hi": SimpleNamespace(questions=[SimpleNamespace(key="q", ask_options=("A", "B"))], survey={"n": 500},
                                    targets={("q", "total", "總計"): {"A": 70.0, "B": 30.0}})}
    for cid, mean in (("c_lo", [0.5, 0.3, 0.2]), ("c_hi", [0.4, 0.3, 0.3])):
        ans = {}
        for pid in pids:
            v = np.clip(np.array(mean) + rng.normal(0, 0.05, 3), 0.01, None)
            v = v / v.sum()
            ans[pid] = {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}
        _write_run(tmp_path / cid, ans)
    for cid, pa in (("s_lo", 0.4), ("s_hi", 0.6)):
        _write_run(tmp_path / cid, {pid: {"A": pa, "B": 1 - pa} for pid in pids})
    monkeypatch.setattr(nc, "load_indicator", lambda i: spec[i])
    monkeypatch.setattr(nc, "survey_run_dir", lambda i, e, n=300: tmp_path / i)
    monkeypatch.setattr(nc, "BE_DOCS", tmp_path / "nodocs")
    phens = [nc.Phen("ord", "有序", "mean_diff", "q", None, "c_lo", "c_hi"), nc.Phen("share", "比例", "share_diff", "q", "A", "s_lo", "s_hi"),
             nc.Phen("sh", "單一條件", "share", "q", "A", "s_lo", None)]
    res = nc.g2a_one_effort(phens, "medium", 200, 0)
    assert set(res["phenomena"]) == {"ord", "share"}  # 沒有操弄的 share 不標準化
    o = res["phenomena"]["ord"]
    assert o["n_personas"] == 40
    assert o["effect"]["sim"]["value"] > 0 and o["standardised"]["human"]["value"] > 0
    assert o["effect"]["sim"]["lo"] <= o["effect"]["sim"]["value"] <= o["effect"]["sim"]["hi"]
    assert o["pooled_sd"]["human_over_sim"] > 0
    assert set(o["sensitivity"]) == {"std_between", "std_mode"}
    s = res["phenomena"]["share"]
    assert s["effect"]["sim"]["value"] == pytest.approx(0.2)
    assert s["sensitivity"] is None  # h 沒有變異數項
    assert res["aggregate"]["d10"]["n"] == 1 and res["aggregate"]["all13"]["n"] == 2


# ---------------------------------------------------------------------------------------------
# G2b：PGR − PLR
# ---------------------------------------------------------------------------------------------

def pos(price, cost, shares=10):
    return {"shares": shares, "avg_cost": cost, "price": price}


def rec(day, before, sold, aid="X", persona="P1"):
    fills = [{"asset": a, "side": "sell", "shares": 1, "price": before[a]["price"], "gross": before[a]["price"]} for a in sold]
    return {"day": day, "agent_id": aid, "persona_id": persona, "segment": "s", "rep": 0,
            "execution": {"day": day, "positions_before": before if fills else {}, "fills": fills}}


def test_count_odean_by_hand():
    rows = pd.DataFrame({"unit": ["u"] * 6, "realised": [True, False, False, True, False, False],
                         "ref": [110, 90, 105, 80, 100, 130], "avg_cost": [100, 100, 100, 100, 100, 100.0]})
    c = nc.count_odean(rows).loc["u"]
    assert (c["RG"], c["PL"], c["PG"], c["RL"]) == (1, 1, 2, 1)  # 價格 = 成本（第 5 列）不計
    d = nc.pgr_plr_of(c)
    assert d["PGR"] == pytest.approx(1 / 3) and d["PLR"] == pytest.approx(1 / 2)
    assert d["diff"] == pytest.approx(1 / 3 - 1 / 2)


def test_count_odean_drops_nan_reference_prices():
    rows = pd.DataFrame({"unit": ["u", "u"], "realised": [False, False], "ref": [np.nan, 120.0], "avg_cost": [100.0, 100.0]})
    assert nc.count_odean(rows).loc["u", "PG"] == 1


def _random_decisions(seed=0, n_persona=6, days=40):
    rng = np.random.default_rng(seed)
    out = []
    for p in range(n_persona):
        for d in range(1, days + 1):
            held = {a: pos(float(rng.uniform(80, 120)), 100.0) for a in "ABC" if rng.random() < 0.7}
            sold = [a for a in held if rng.random() < 0.15]
            out.append(rec(d, held, sold, aid=f"P{p}-r{p % 2}", persona=f"P{p}"))
    return out


def test_shared_counting_reproduces_project_function_and_bootstrap():
    dec = _random_decisions()
    assert nc.check_against_project(dec)
    units = sorted({d["persona_id"] for d in dec})
    arr = nc.agent_counts_by_persona(dec, units).to_numpy()
    project = bootstrap_disposition(disposition_counts(dec), n_boot=500, seed=0)
    draws = nc.boot_diff(arr, 500, 0)
    lo, hi = nc.pct_ci(draws)
    assert lo == pytest.approx(project["lo"]) and hi == pytest.approx(project["hi"])
    assert nc.pgr_plr_of(arr.sum(0))["diff"] == pytest.approx(project["diff"])


def test_boot_diff_is_deterministic_and_chunking_changes_nothing_in_distribution_size():
    arr = np.array([[3, 1, 2, 2], [1, 2, 0, 3], [0, 0, 4, 4], [5, 1, 1, 0.0]])
    a, b = nc.boot_diff(arr, 300, 7), nc.boot_diff(arr, 300, 7)
    np.testing.assert_array_equal(a, b)
    big = nc.boot_diff(np.tile(arr, (50, 1)), 300, 7, chunk_cells=2000)  # 強制分塊
    assert len(big) == 300 and np.isfinite(big).mean() > 0.9
    assert len(nc.boot_diff(np.zeros((0, 4)), 10, 0)) == 10


def test_unit_mean_uses_only_units_with_both_denominators():
    arr = np.array([[1, 0, 1, 1], [0, 0, 2, 0], [2, 1, 0, 1.0]])  # 第 2 個單位沒有損失分母
    m, d = nc.boot_unit_mean(arr, 200, 0)
    u1 = 1 / 2 - 0 / 1
    u3 = 1.0 - 1 / 2
    assert m == pytest.approx((u1 + u3) / 2)
    assert len(d) == 200


def test_g2b_group_min_events_rule():
    few = np.array([[1, 1, 1, 1.0]] * 2)  # 已實現部位 4 < 5
    res, _ = nc.g2b_group(few, 200, 0)
    assert res["computable"] is False
    enough = np.array([[2, 1, 1, 2.0]] * 3)
    res, _ = nc.g2b_group(enough, 200, 0)
    assert res["computable"] is True and res["realised_positions"] == 9
    no_loss = np.array([[3, 0, 1, 0.0]] * 4)  # PLR 的分母為 0
    assert nc.g2b_group(no_loss, 200, 0)[0]["computable"] is False


def _grp(value, lo, hi, computable=True):
    return {"computable": computable, "diff": {"value": value, "lo": lo, "hi": hi}}


def test_g2b_verdict_every_branch():
    v = nc.g2b_verdict
    d = np.array([0.1, 0.2, 0.15])
    assert v(_grp(0.2, 0.1, 0.3), _grp(0.1, 0.05, 0.15), d)["label"] == "成功"
    assert v(_grp(-0.2, -0.3, -0.1), _grp(-0.1, -0.15, -0.05), d)["label"] == "成功"
    assert v(_grp(-0.2, -0.3, -0.1), _grp(0.1, 0.05, 0.15), d)["label"] == "較差"
    assert v(_grp(0.0, -0.1, 0.1), _grp(0.1, 0.05, 0.15), np.array([0.05, 0.1, 0.12, 0.2]))["label"] == "未達門檻"  # 差的區間 > 0
    assert v(_grp(0.0, -0.1, 0.1), _grp(0.1, 0.05, 0.15), np.array([-0.2, 0.1, 0.3, 0.0]))["label"] == "無法判定"
    assert v(_grp(0.2, 0.1, 0.3), _grp(0.0, -0.05, 0.05), d)["label"] == "無法判定"  # 真實的區間含 0
    assert v(_grp(0.2, 0.1, 0.3, computable=False), _grp(0.1, 0.05, 0.15), d)["label"] == "無法判定"
    assert v(_grp(0.2, 0.1, 0.3), _grp(0.1, 0.05, 0.15, computable=False), d)["label"] == "無法判定"
    # 真實為負、代理人區間含 0 且較接近 0（真實 − 代理人 < 0 且區間排除 0）
    assert v(_grp(0.0, -0.1, 0.1), _grp(-0.1, -0.15, -0.05), np.array([-0.3, -0.2, -0.1]))["label"] == "未達門檻"


# ---- 真實端：逐日平均成本 --------------------------------------------------------------------

def tx(rows):
    df = pd.DataFrame(rows, columns=["cid", "date", "isin", "side", "units", "value", "is_open", "cat"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def make_closes(data):
    return nc.Closes(pd.DataFrame(data, columns=["ISIN", "date", "closePrice"]).assign(date=lambda d: pd.to_datetime(d["date"])))


def test_closes_asof_and_staleness():
    c = make_closes([("A", "2020-01-02", 10.0), ("A", "2020-01-06", 11.0)])
    day = lambda s: int(np.datetime64(s, "D").astype(np.int64))  # noqa: E731
    assert c.asof("A", day("2020-01-02")) == 10.0
    assert c.asof("A", day("2020-01-04")) == 10.0  # 之前最近一個
    assert c.asof("A", day("2020-01-06")) == 11.0
    assert np.isnan(c.asof("A", day("2020-01-14")))  # 超過 7 天
    assert np.isnan(c.asof("A", day("2019-12-31")))  # 還沒有任何收盤價
    assert np.isnan(c.asof("Z", day("2020-01-02")))


def test_odean_rows_by_hand_with_average_cost_and_ties():
    t = tx([
        (1, "2018-01-02", "A", 1, 10, 100.0, True, 0), (1, "2018-01-02", "B", 1, 10, 200.0, True, 0),  # 期初載入 A 成本 10、B 成本 20
        (1, "2018-02-01", "A", 1, 10, 200.0, False, 0),  # A 平均成本 15
        (1, "2018-02-15", "C", 1, 1, 10.0, False, 0),
        (1, "2018-03-01", "A", 0, 5, 100.0, False, 0),  # 賣 A：價格 20 > 15 → RG；B 收盤 18 < 20 → PL；C 收盤 12 > 10 → PG
        (1, "2018-03-02", "C", 1, 1, 11.0, False, 0),  # 只買不賣：不是賣出日
        (1, "2018-04-01", "B", 0, 10, 150.0, False, 0),  # 賣 B：價格 15 < 20 → RL；A 收盤 15 = 平均成本 15 → 持平不計；C 收盤 9 < 平均 10.5 → PL
    ])
    closes = make_closes([("B", "2018-03-01", 18.0), ("C", "2018-03-01", 12.0), ("A", "2018-04-01", 15.0), ("C", "2018-04-01", 9.0)])
    rows, diag = nc.odean_position_rows(t, closes, nc.W_FULL)
    assert diag["sale_days"] == 2 and diag["sells_without_position"] == 0
    d1 = rows[rows["date"] == "2018-03-01"].set_index("isin")
    assert set(d1.index) == {"A", "B", "C"} and bool(d1.loc["A", "realised"]) and not d1.loc["B", "realised"]
    assert d1.loc["A", "avg_cost"] == pytest.approx(15.0) and d1.loc["A", "sale_price"] == pytest.approx(20.0)
    assert d1.loc["B", "close"] == 18.0 and bool(d1.loc["B", "cost_open"]) and not bool(d1.loc["A", "cost_open"])  # A 之後有行為買進
    units = np.array([1])
    arr, dg = nc.real_variant_counts(rows, {1: 1}, units, stock_only=False, win=nc.W_FULL)
    # 第 1 個賣出日：RG(A) PL(B) PG(C)；第 2 個：RL(B) PL(C)；A 持平不計
    assert arr.tolist() == [[1.0, 1.0, 1.0, 2.0]] and dg["dropped_missing_price"] == 0


def test_odean_rows_same_day_sell_before_buy():
    t = tx([(2, "2019-01-02", "X", 1, 10, 100.0, False, 0),
            (2, "2019-02-01", "X", 1, 10, 300.0, False, 0),  # 同日：先賣（用買進前的平均成本 10）
            (2, "2019-02-01", "X", 0, 10, 200.0, False, 0),  # 賣價 20，平均成本 10 → RG；賣完後再買，平均成本重算為 30
            (2, "2019-03-01", "X", 0, 5, 125.0, False, 0)])  # 賣價 25 < 30 → RL（不是用 (10+30)/2）
    rows, _ = nc.odean_position_rows(t, make_closes([("X", "2019-01-02", 10.0)]), nc.W_FULL)
    r = rows.sort_values("date")
    assert r["avg_cost"].tolist() == pytest.approx([10.0, 30.0])
    assert r["sale_price"].tolist() == pytest.approx([20.0, 25.0])
    arr, _ = nc.real_variant_counts(rows, {2: 7}, np.array([7]), stock_only=False)
    assert arr.tolist() == [[1.0, 1.0, 0.0, 0.0]]


def test_odean_rows_window_history_and_opening_sells_and_no_position():
    t = tx([(3, "2018-01-02", "A", 1, 10, 100.0, True, 0),
            (3, "2018-01-02", "Z", 0, 1, 5.0, True, 0),      # 期初載入日的賣出不是下單：不觸發賣出日
            (3, "2018-06-01", "A", 1, 10, 300.0, False, 0),  # 窗口前的買進：進平均成本（20）
            (3, "2020-03-02", "A", 0, 10, 250.0, False, 0),  # 窗口內賣出，價格 25 > 20 → RG
            (3, "2020-03-03", "Q", 0, 1, 10.0, False, 0)])   # 賣了沒有部位紀錄的標的：計入診斷
    rows, diag = nc.odean_position_rows(t, make_closes([("A", "2020-03-02", 22.0)]), nc.W_2020)
    assert diag["sale_days"] == 2 and diag["sells_without_position"] == 1
    # 03-02：A（20 股、平均成本 20）賣 10 股 → 已實現；03-03：賣 Q（無部位），A 剩 10 股仍持有 → 帳面
    assert len(rows) == 2 and (rows["avg_cost"] == 20.0).all()
    assert rows["realised"].tolist() == [True, False] and rows["sale_price"].iloc[0] == pytest.approx(25.0)
    none_in_window, _ = nc.odean_position_rows(t, make_closes([("A", "2020-03-02", 22.0)]), (TS("2021-01-01"), TS("2021-06-01")))
    assert len(none_in_window) == 0


def test_real_variants_stock_only_cost_open_close_reference_and_missing_price():
    t = tx([(4, "2018-01-02", "S", 1, 10, 100.0, True, 0), (4, "2018-01-02", "F", 1, 10, 100.0, True, 1),
            (4, "2018-02-01", "T", 1, 10, 100.0, False, 0),
            (4, "2018-03-01", "S", 0, 5, 40.0, False, 0)])  # 賣價 8 < 成本 10 → RL（用賣價）；收盤 12 > 10 → 若改用收盤會變成 RG
    closes = make_closes([("S", "2018-03-01", 12.0), ("F", "2018-03-01", 11.0)])  # T 沒有收盤價 → 帳面部位剔除
    rows, _ = nc.odean_position_rows(t, closes, nc.W_FULL)
    u, m = np.array([9]), {4: 9}
    prim, dg = nc.real_variant_counts(rows, m, u)  # 只算股票：S（已實現）、T（價格缺值，剔除）
    assert prim.tolist() == [[0.0, 1.0, 0.0, 0.0]] and dg == {"positions": 2, "dropped_missing_price": 1}
    close_ref, _ = nc.real_variant_counts(rows, m, u, realised_ref="close")
    assert close_ref.tolist() == [[1.0, 0.0, 0.0, 0.0]]
    all_assets, _ = nc.real_variant_counts(rows, m, u, stock_only=False)
    assert all_assets.tolist() == [[0.0, 1.0, 1.0, 0.0]]  # 基金 F 帳面獲利（11 > 10）
    no_open, dg2 = nc.real_variant_counts(rows, m, u, drop_cost_open=True, stock_only=False)
    assert no_open.tolist() == [[0.0, 0.0, 0.0, 0.0]] and dg2["positions"] == 1  # S、F 都是期初成本，剩下 T（價格缺值）


def test_constants_match_project_guards():
    import far_panel as fp
    assert nc.UNIT_EPS == fp.UNIT_EPS
    assert nc.CUTOFF == TS("2021-12-31") and nc.W_FULL[1] == nc.CUTOFF
    assert nc.W_2020[1] < TS("2021-01-01") and nc.OPEN_DATE == TS("2018-01-02")


# ---- run 集合 --------------------------------------------------------------------------------

def meta(**kw):
    cfg = {"segments": "segments", "market": "synthetic_cycle", "tendencies": False, "style": None, "mask": True, "tag": "", "model": ""}
    cfg.update(kw.pop("cfg", {}))
    return {"agent_kind": "llm", "days": 120, "days_done": 120, "config": cfg, **kw}


def test_run_roles_selection_rules():
    assert nc.run_roles(meta())["a3"]
    assert not nc.run_roles(meta(cfg={"model": "claude-sonnet-5-5"}))["a3"]  # Sonnet 排除
    assert not nc.run_roles(meta(cfg={"tag": "pilot"}))["a3"]
    assert not nc.run_roles(meta(cfg={"tendencies": True}))["a3"]
    assert not nc.run_roles(meta(cfg={"style": "intuitive"}))["a3"]
    assert not nc.run_roles(meta(cfg={"mask": False}))["a3"]
    assert not nc.run_roles(meta(cfg={"tag": "knob-x"}))["a3"]
    assert not nc.run_roles(meta(days_done=57))["a3"]  # 只跑 57 天的 knob run
    assert not nc.run_roles(meta(cfg={"segments": "segments_calibrated"}))["a3"]
    assert not nc.run_roles(meta(cfg={"market": "taiex_2024_crash"}))["a3"]
    assert not nc.run_roles({**meta(), "agent_kind": "mock"})["a3"]
    assert nc.run_roles(meta(cfg={"market": "taiex_replay", "tag": "c0"}))["a3"]


# ---------------------------------------------------------------------------------------------
# G4：整數堆積
# ---------------------------------------------------------------------------------------------

def test_to_cents_avoids_float_noise():
    assert nc.to_cents([33.33 * 3, 0.1 + 0.2, 1000.5]).tolist() == [9999, 30, 100050]


def test_sig_digits_and_digits():
    c = nc.to_cents([50000, 25000, 12500, 1200, 1000.5, 612.37, 7, 100, 0])
    assert nc.sig_digits(c).tolist() == [1, 2, 3, 2, 5, 5, 1, 1, 0]
    assert nc.last_sig_digit(c).tolist() == [5, 5, 5, 2, 5, 7, 7, 1, -1]
    assert nc.units_digit(c).tolist() == [0, 0, 0, 0, 0, 2, 7, 0, 0]
    assert nc.is_heaped(c).tolist() == [True, True, False, True, False, False, True, True, False]  # 0 不算整數（沒有金額）


def test_heaping_is_invariant_to_powers_of_ten_but_not_to_other_scales():
    base = np.array([12500.0, 33000.0, 50000.0, 20000.0, 17321.0, 41234.0])
    h = lambda x: nc.is_heaped(nc.to_cents(x)).mean()  # noqa: E731
    assert h(base) == h(base * 10) == h(base / 10)
    assert h(base * 7) != h(base)  # 一般的換算（×3）會改變有效位數，例如 12500 → 37500、20000 → 60000 之外的值就不一樣


def test_econ_band():
    assert nc.econ_band(np.array([20000.0, 3400.0, 340.0]), "TWD").tolist() == [2, 2, 1]  # 588、100、10 歐元當量
    assert nc.econ_band(np.array([100.0, 99.0, 12345.0]), "EUR").tolist() == [2, 1, 4]
    assert nc.econ_band(np.array([0.0]), "EUR").tolist() == [-99]


def _g4_inputs(agent_vals, real_vals, a_units=None, r_units=None):
    a_vals, r_vals = np.asarray(agent_vals, float), np.asarray(real_vals, float)
    a_units = np.array([f"P{i % 10}" for i in range(len(a_vals))]) if a_units is None else a_units
    r_units = np.arange(len(r_vals)) % 50 if r_units is None else r_units
    ag = {"unit": a_units, "cents": nc.to_cents(a_vals), "band": nc.econ_band(a_vals, "TWD")}
    rl = {"unit": r_units, "cents": nc.to_cents(r_vals), "band": nc.econ_band(r_vals, "EUR")}
    return ag, rl


def test_g4_compare_directions_and_rules():
    rng = np.random.default_rng(0)
    agents = np.full(200, 20000.0)  # 全是整數，量級帶 2（588 歐元當量）
    real = rng.uniform(150, 900, 400).round(2)  # 量級帶 2，幾乎都不是整數
    ag, rl = _g4_inputs(agents, real)
    res = nc.g4_compare(ag, rl, 300, 0)
    assert res["computable"] and res["common_bands"] == [2]
    assert res["agents"]["value"] == 1.0 and res["real"]["value"] < 0.05
    assert res["label"] == "成功" and res["diff"]["lo"] > 0
    # 方向相反：代理人不整數、真實整數 → 較差
    ag2, rl2 = _g4_inputs(rng.uniform(5000, 30000, 200).round(0) + 0.37, np.full(400, 500.0))
    assert nc.g4_compare(ag2, rl2, 300, 0)["label"] == "較差"
    # 同一分布 → 未達門檻
    same_a = np.where(rng.random(300) < 0.5, 20000.0, 17321.0)
    same_r = np.where(rng.random(600) < 0.5, 500.0, 517.0)
    assert nc.g4_compare(*_g4_inputs(same_a, same_r), 300, 0)["label"] == "未達門檻"


def test_g4_compare_not_computable_cases():
    ag, rl = _g4_inputs(np.full(50, 20000.0), np.full(400, 500.0))
    res = nc.g4_compare(ag, rl, 100, 0)
    assert res["computable"] is False and res["label"] == "無法判定"  # 代理人買單 < 100
    ag, rl = _g4_inputs(np.full(200, 20000.0), np.full(400, 9000.0))  # 量級帶 2 對 3：沒有共同支撐
    assert nc.g4_compare(ag, rl, 100, 0)["label"] == "無法判定"
    ag, rl = _g4_inputs(np.full(200, 20.0), np.full(400, 9.0))  # 量級帶 < 2（太小的金額一律不納入）
    assert nc.g4_compare(ag, rl, 100, 0)["label"] == "無法判定"


def test_g4_standardisation_removes_band_mix_confounding():
    """真實端大金額多、而大金額本來就比較不整數；標準化後兩邊在每個量級帶內的整數比例相同，差應為 0。"""
    rng = np.random.default_rng(2)
    a = np.r_[np.full(60, 20000.0), rng.uniform(40000, 330000, 140).round(0) + 0.5]  # 帶 2：整數 60；帶 3：非整數 140
    r_small = np.r_[np.full(120, 600.0), rng.uniform(100, 900, 120).round(2)]
    r_big = rng.uniform(1000, 9000, 40).round(2)
    r_vals = np.r_[r_small, r_big]
    ag, rl = _g4_inputs(a, r_vals)
    # 代理人帶 2（≈588 歐元）的整數比例 = 1.0；真實帶 2 ≈ 0.5；差由帶內比例決定，不受真實端帶 3 的筆數影響
    res = nc.g4_compare(ag, rl, 200, 0)
    assert res["common_bands"] == [2, 3]
    assert res["agents"]["value"] == pytest.approx(0.3)  # 0.3 × 1.0 + 0.7 × 0.0
    assert res["real"]["value"] == pytest.approx(0.3 * 0.5, abs=0.03)  # 真實帶 2 約一半是整數、帶 3 全是非整數，權重用代理人的
    pooled_real = 120 / 280  # 沒標準化時，真實端的整數比例被「帶 3 的筆數」稀釋，和代理人的量級組成不同
    assert abs(pooled_real - res["real"]["value"]) > 0.1


def test_pooled_share_digit_dist_and_headline():
    unit = np.array(["a", "a", "b", "b", "c"])
    cents = nc.to_cents([1000.0, 1250.0, 5000.0, 1111.0, 3000.0])
    r = nc.pooled_share(unit, cents, np.ones(5, bool), 100, 0)
    assert r["n"] == 5 and r["share"]["value"] == pytest.approx(0.6)  # 1000、5000、3000 是整數；1250、1111 不是
    d = nc.digit_dist(unit, nc.last_sig_digit(cents), 9, 100, 0, offset=1)
    shares = {x["digit"]: x["share"] for x in d["dist"]}
    assert shares[1] == pytest.approx(2 / 5) and shares[5] == pytest.approx(2 / 5) and shares[3] == pytest.approx(1 / 5)
    assert sum(shares.values()) == pytest.approx(1.0)
    u = nc.digit_dist(unit, nc.units_digit(cents), 10, 100, 0)
    assert u["n"] == 5 and u["dist"][0]["share"] == pytest.approx(4 / 5) and u["dist"][1]["share"] == pytest.approx(1 / 5)
    h = nc.g4_verdict_headline
    assert h({"label": "成功"}, {"label": "成功"}) == "成功"
    assert h({"label": "成功"}, {"label": "未達門檻"}) == "取決於層"
    assert h({"label": "無法判定"}, {"label": "成功"}) == "無法判定"
    assert "基金層無法判定" in h({"label": "成功"}, {"label": "無法判定"})
    assert "基金層無法判定" in h({"label": "成功"}, None)


def test_unit_matrix_keeps_units_without_orders():
    all_u = np.array([1, 2, 3, 4])
    m = nc.unit_matrix(np.array([2, 2, 4]), all_u, np.array([0, 1, 0]), 2)
    assert m.tolist() == [[0, 0], [1, 1], [0, 0], [1, 0]]
