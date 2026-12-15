"""scripts/experiments/sim_vs_real.py：真實 vs 模擬的同一套指標。全部用合成資料（不讀 data/raw、outputs，不呼叫 API）。

- 兩個來源走同一條計算路徑（正規化表 → person_stats）：換掉來源名稱與 ID 型別，結果逐位相同
- 日曆對齊：模擬的第 n 天 ↔ 真實日期；窗口週只收完整週
- 處分計數：手算的小例子（獲利、虧損、期初成本、4 週追蹤）
- 逢低、賣出占比、風險人週的手算例子
- bootstrap 可重現、可配對
- 零格規則、事件太少不可算
- 校準評分：closer／overshoot／未能評分
- 校準客群設定：和 segments.yaml 只差 tendency、不含偏誤名稱、C2 的數字和 ANCHORS 一致
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import sim_vs_real as sv  # noqa: E402

TS = pd.Timestamp
requires_taiex = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data/lived/taiex_daily.csv").exists(),
    reason="需先以 scripts/build_lived_data.py 抓取加權指數日收盤資料",
)
BDAYS = pd.bdate_range("2019-10-01", "2020-07-31")


def px(prefix: dict | None = None, **fn) -> pd.DataFrame:
    """每個標的的日收盤：fn[標的] = 函式(日期) → 價格。"""
    rows = [(a, d, f(d)) for a, f in fn.items() for d in BDAYS]
    return pd.DataFrame(rows, columns=["asset", "date", "close"])


def trade(unit, person, date, asset, side, units, value, is_open=False, group="Balanced", equity=True):
    return dict(unit=unit, person=person, group=group, segment=np.nan, date=TS(date), asset=asset, side=side, units=units, value=value,
                is_open=is_open, equity=equity)


def source(trades, prices, persons=None, name="test") -> sv.Source:
    t = pd.DataFrame(trades)
    if persons is None:
        persons = t.drop_duplicates("person")[["person", "unit", "group", "segment"]].reset_index(drop=True)
    return sv.Source(name, t, prices, persons, TS("2020-01-02"), TS("2020-07-06"), {})


def stats_of(src) -> pd.Series:
    st, _ = sv.person_stats(src)
    return st.set_index("person")


# ---------------------------------------------------------------- 日曆

def test_window_weeks_only_complete_weeks():
    pre, crash = sv.window_weeks(*sv.WINDOWS["pre"]), sv.window_weeks(*sv.WINDOWS["crash"])
    assert (sv.monday(pre[0]), sv.monday(pre[-1])) == (TS("2020-01-06"), TS("2020-02-17")) and len(pre) == 7
    assert (sv.monday(crash[0]), sv.monday(crash[-1])) == (TS("2020-02-24"), TS("2020-03-30")) and len(crash) == 6
    assert len(sv.window_weeks(*sv.WINDOWS["base2019"])) == 51
    assert set(pre).isdisjoint(crash)


def test_obs_weeks_need_full_four_week_lookahead():
    ow = sv.obs_weeks_for(TS("2020-01-02"), TS("2020-07-06"))
    span = sv.window_weeks("2020-01-02", "2020-07-06")
    assert ow == [w for w in span if w + 4 <= span[-1]] and sv.monday(ow[0]) == TS("2020-01-06") and len(span) - len(ow) == 4


@requires_taiex
def test_sim_dates_align_with_market_calendar(tmp_path):
    from invest.agents import MockAgent
    from invest.sim import SimConfig, Simulation
    from invest.market import load_market
    from memory.layers import load_layer
    from personas.store import load_persona_set

    cfg = SimConfig(market="taiex_replay", days=60, agents_per_segment=1)
    out = Simulation(cfg, agent=MockAgent(0, {}), out_dir=tmp_path / "run", personas=load_persona_set("tw-adult-v2"),
                     life=load_layer("tw-adult-v2", "life-v2")).run()
    src = sv.load_sim(out)
    market = load_market("taiex_replay", days=60)
    assert src.first_date == TS(market.dates[market.warmup + 1]) == TS("2020-01-02")
    assert src.last_date == TS(market.dates[market.warmup + 60])
    # 期初載入的日期是第 0 天，所有成交日期都在第 1 到第 60 天的日期之內
    beh, op = src.trades[~src.trades["is_open"]], src.trades[src.trades["is_open"]]
    assert len(op) and (op["date"] == TS(market.dates[market.warmup])).all()
    assert len(beh) and beh["date"].between(src.first_date, src.last_date).all()
    # 重建的持倉和帳本一致
    chk = sv.check_positions_against_ledger(src, out)
    assert chk["checked_positions"] > 0 and chk["mismatches"] == 0


# ---------------------------------------------------------------- 兩個來源走同一條路

def test_same_tables_same_numbers_regardless_of_source_label():
    prices = px(X=lambda d: 100.0 if d <= TS("2020-01-10") else 120.0, Y=lambda d: 100.0 - (0.0 if d <= TS("2020-03-02") else 20.0))
    trades = [
        trade("u1", "p1", "2019-12-31", "X", "buy", 10, 1000, is_open=True),
        trade("u1", "p1", "2020-02-04", "X", "sell", 10, 1200),
        trade("u2", "p2", "2020-01-07", "Y", "buy", 10, 1000),
        trade("u2", "p2", "2020-03-10", "Y", "sell", 5, 400),
        trade("u2", "p2", "2020-03-12", "Y", "buy", 5, 400),
    ]
    a = stats_of(source(trades, prices, name="FAR-Trans"))
    # 換成整數 ID、不同來源名稱、不同欄位順序，結果必須逐位相同
    t2 = pd.DataFrame(trades).replace({"p1": 101, "p2": 102, "u1": 7, "u2": 8})[::-1].reset_index(drop=True)
    persons = t2.drop_duplicates("person")[["person", "unit", "group", "segment"]]
    b = stats_of(sv.Source("whatever", t2, prices, persons, TS("2020-01-02"), TS("2020-07-06"), {}))
    pd.testing.assert_frame_equal(a.sort_index().reset_index(drop=True)[sv.COUNTS], b.sort_index().reset_index(drop=True)[sv.COUNTS])


# ---------------------------------------------------------------- 處分計數（手算）

def disposition_fixture():
    prices = px(X=lambda d: 100.0 if d <= TS("2020-01-10") else 120.0, Y=lambda d: 100.0 if d <= TS("2020-01-10") else 80.0)
    trades = [
        # p1：期初持有 X（成本 100，期初載入），2020-02-04 賣掉；週末價格從 01-19 起 120（+20%）
        trade("u1", "p1", "2019-12-31", "X", "buy", 10, 1000, is_open=True),
        trade("u1", "p1", "2020-02-04", "X", "sell", 10, 1200),
        # p2：2020-01-07 行為買進 Y（成本 100），之後跌到 80（−20%），一直抱著
        trade("u2", "p2", "2020-01-07", "Y", "buy", 10, 1000),
    ]
    return source(trades, prices)


def test_disposition_counts_by_hand():
    st = stats_of(disposition_fixture())
    ow = sv.obs_weeks_for(TS("2020-01-02"), TS("2020-07-06"))
    # p1：週末快照 01-19、01-26、02-02 三個週末有獲利部位（02-04 賣出後沒有部位）；賣出在這三個快照之後 4 週內 → 全部算賣出
    assert (st.loc["p1", "g_n"], st.loc["p1", "g_s"]) == (3, 3) and st.loc["p1", "l_n"] == 0
    # 成本是期初價：不進「排除期初成本」的口徑
    assert (st.loc["p1", "go_n"], st.loc["p1", "go_s"]) == (0, 0)
    # p2：01-13 當週起每個觀察週都是 −20%，從不賣
    assert (st.loc["p2", "l_n"], st.loc["p2", "l_s"]) == (len(ow) - 1, 0) and st.loc["p2", "g_n"] == 0
    assert (st.loc["p2", "lo_n"], st.loc["p2", "lo_s"]) == (len(ow) - 1, 0)  # 行為買進 → 兩個口徑都算


def test_sale_outside_four_week_horizon_is_not_counted():
    prices = px(X=lambda d: 100.0 if d <= TS("2020-01-10") else 120.0)
    trades = [trade("u1", "p1", "2020-01-07", "X", "buy", 10, 1000), trade("u1", "p1", "2020-04-06", "X", "sell", 10, 1200)]
    st = stats_of(source(trades, prices))
    # 01-19 的快照：之後 4 週是 01-20 到 02-16，賣出在 04-06 → 不算；03-08 以後的快照才算
    ow = [w for w in sv.obs_weeks_for(TS("2020-01-02"), TS("2020-07-06")) if sv.monday(w) + pd.Timedelta(days=6) < TS("2020-04-06")]
    assert st.loc["p1", "g_n"] == len(ow) - 1  # 第一個觀察週（01-06）的週日價格還是 100
    sold_snap = [w for w in ow[1:] if sv.monday(w + 1) <= TS("2020-04-06") <= sv.monday(w + 5) - pd.Timedelta(days=1)]
    assert st.loc["p1", "g_s"] == len(sold_snap) == 4


def test_ratio_zero_cell_rule_and_min_events():
    base = {k: 0.0 for k in sv.COUNTS}
    s = np.array([{**base, "g_n": 0, "l_n": 50, "l_s": 6}[k] for k in sv.COUNTS], float)
    assert np.isnan(sv.derive(s)["m4_ratio"])  # 沒有獲利部位 → 沒有比值（不是校正後的數字）
    assert sv.computable(s)["m4"] is False
    s2 = np.array([{**base, "g_n": 40, "g_s": 0, "l_n": 50, "l_s": 6}[k] for k in sv.COUNTS], float)
    r = float(sv.derive(s2)["m4_ratio"])
    assert np.isfinite(r) and 0 < r < 1  # 獲利部位一次都沒賣：原始比值 0，校正後有限
    assert float(sv.derive(s2)["m4_ratio_raw"]) == 0.0
    assert sv.computable(s2)["m4"] is True
    few = np.array([{**base, "g_n": 4, "g_s": 2, "l_n": 5, "l_s": 1}[k] for k in sv.COUNTS], float)
    assert sv.computable(few)["m4"] is False and sv.computable(few)["m2"] is False


# ---------------------------------------------------------------- M1、M2、M3

def test_risk_person_weeks_and_trade_weeks():
    prices = px(X=lambda d: 100.0)
    trades = [
        trade("u1", "a", "2019-12-31", "X", "buy", 10, 1000, is_open=True),  # 進入週 = 2019-12-30 那週
        trade("u1", "a", "2020-01-08", "X", "buy", 1, 100), trade("u1", "a", "2020-01-09", "X", "sell", 1, 100),  # 同一週兩筆 → 算 1 週
        trade("u1", "a", "2020-02-26", "X", "buy", 1, 100), trade("u1", "a", "2020-03-03", "X", "sell", 1, 100),
        trade("u1", "a", "2020-03-04", "X", "sell", 1, 100),
        trade("u2", "b", "2020-01-14", "X", "buy", 10, 1000),  # 進入週 = 01-13 那週：進入週的交易不算，之後的週才是風險週
        trade("u2", "b", "2020-02-05", "X", "buy", 1, 100),
    ]
    st = stats_of(source(trades, prices))
    assert (st.loc["a", "n_pre"], st.loc["a", "k_pre"], st.loc["a", "n_crash"], st.loc["a", "k_crash"]) == (7, 1, 6, 2)
    assert (st.loc["b", "n_pre"], st.loc["b", "k_pre"], st.loc["b", "n_crash"], st.loc["b", "k_crash"]) == (5, 1, 6, 0)
    assert (st.loc["a", "trades_crash"], st.loc["a", "sells_crash"]) == (3, 2)


def test_buy_the_dip_uses_20_day_high_and_buy_value():
    # Z：先漲到 100，再在 2020-03-02 起跌到 85（比近 20 日高點低 15%）；W：一路 100
    prices = px(Z=lambda d: 100.0 if d < TS("2020-03-02") else 85.0, W=lambda d: 100.0)
    trades = [
        trade("u1", "a", "2019-12-31", "W", "buy", 10, 1000, is_open=True),
        trade("u1", "a", "2020-03-03", "Z", "buy", 1, 300),  # 低於 20 日高點 ≥10% → 逢低
        trade("u1", "a", "2020-03-04", "W", "buy", 1, 100),  # 不是逢低
        trade("u1", "a", "2020-02-21", "Z", "buy", 1, 999),  # 崩盤窗口之前，不算
        trade("u1", "a", "2020-03-05", "Z", "buy", 1, 50, equity=False),  # 非股票：只進 all 口徑
    ]
    st = stats_of(source(trades, prices))
    assert st.loc["a", "buys_crash"] == 2 and st.loc["a", "dip_val"] == 300 and st.loc["a", "buy_val"] == 400
    assert st.loc["a", "dip_all"] == 350 and st.loc["a", "buyval_all"] == 450
    m = sv.derive(st[sv.COUNTS].to_numpy(float).sum(0))
    assert float(m["m3"]) == pytest.approx(0.75)
    d = sv.dip_table(prices)
    z = d[d["asset"] == "Z"].set_index("date")["dip"]
    assert z[TS("2020-03-02")] == 1.0 and z[TS("2020-02-28")] == 0.0
    assert d[d["asset"] == "W"]["dip"].dropna().eq(0).all()
    assert d[d["asset"] == "W"].head(sv.DIP_WINDOW - 1)["dip"].isna().all()  # 不足 20 筆 → 缺值


# ---------------------------------------------------------------- bootstrap

def test_bootstrap_reproducible_and_paired():
    rng = np.random.default_rng(1)
    arr = np.abs(rng.normal(5, 2, size=(30, len(sv.COUNTS)))).round()
    a, b = sv.summarize(arr, 300, 7), sv.summarize(arr, 300, 7)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert json.dumps(a, sort_keys=True) != json.dumps(sv.summarize(arr, 300, 8), sort_keys=True)
    # 配對：同 seed、同單位數 → 同一批索引
    np.testing.assert_allclose(sv.boot_sums(2 * arr, 50, 3), 2 * sv.boot_sums(arr, 50, 3))
    # 單位整組一起抽：每次重抽的總和必定是各單位列的整數倍組合
    one = np.zeros((4, len(sv.COUNTS)))
    one[:, 0] = [1, 10, 100, 1000]
    s = sv.boot_sums(one, 40, 0)[:, 0]
    assert (s == np.round(s)).all() and s.min() >= 4


# ---------------------------------------------------------------- 校準評分

def _arr(n_units=8, **c):
    base = {k: 0.0 for k in sv.COUNTS}
    base.update(c)
    return np.tile(np.array([base[k] for k in sv.COUNTS], float) / n_units, (n_units, 1))


def test_score_calibration_closer_overshoot_and_unscored():
    targets = {"m1_ratio": 1.6, "m2": 0.33, "m3": 0.97, "m4_ratio": 1.65}
    common = dict(n_pre=300, n_crash=300)
    c0 = _arr(k_pre=30, k_crash=15, trades_crash=40, sells_crash=26, buys_crash=14, dip_val=40, buy_val=100, g_n=100, g_s=5, l_n=100, l_s=10)
    c1 = _arr(**common, k_pre=30, k_crash=48, trades_crash=40, sells_crash=14, buys_crash=26, dip_val=80, buy_val=100, g_n=100, g_s=9, l_n=100, l_s=5)
    c0 = c0 + _arr(**common)
    res = sv.score_calibration({"C0": c0, "C1": c1}, targets, n_boot=200, seed=0)
    v = res["variants"]["C1"]
    assert v["closer_count"] == 4 and all(e["scored"] for e in v["metrics"].values())
    assert v["significant_count"] == 4 and v["meets_rule"] is True  # 各單位完全相同 → 重抽後的差值恆定，區間排除 0
    assert v["metrics"]["m4_ratio"]["closer"] and not v["metrics"]["m4_ratio"]["overshoot"]
    # 過頭：C0 的 M3 = 0.95（差 0.02），C1 = 1.00（差 0.03，在真實值 0.97 的另一側）→ 越過而且比 C0 的差距更大
    c1o = _arr(**common, k_pre=30, k_crash=48, trades_crash=40, sells_crash=14, buys_crash=26, dip_val=100, buy_val=100, g_n=100, g_s=9, l_n=100, l_s=5)
    c0o = _arr(**common, k_pre=30, k_crash=15, trades_crash=40, sells_crash=26, buys_crash=14, dip_val=95, buy_val=100, g_n=100, g_s=5, l_n=100, l_s=10)
    r2 = sv.score_calibration({"C0": c0o, "C1": c1o}, targets, n_boot=50, seed=0)["variants"]["C1"]["metrics"]["m3"]
    assert r2["crossed_real"] is True and r2["overshoot"] is True and r2["closer"] is False
    # 未能評分：C1 的 M4 沒有獲利部位
    c1n = _arr(**common, k_pre=30, k_crash=48, trades_crash=40, sells_crash=14, buys_crash=26, dip_val=80, buy_val=100, g_n=0, g_s=0, l_n=100, l_s=5)
    r3 = sv.score_calibration({"C0": c0, "C1": c1n}, targets, n_boot=50, seed=0)["variants"]["C1"]["metrics"]["m4_ratio"]
    assert r3["scored"] is False and r3["closer"] is False and r3["computable"] is False


def test_distance_definitions():
    assert float(sv.distance("ratio", 2.0, 1.0)) == pytest.approx(np.log(2)) == pytest.approx(float(sv.distance("ratio", 0.5, 1.0)))
    assert float(sv.distance("share", 0.4, 0.3)) == pytest.approx(0.1)


# ---------------------------------------------------------------- 校準客群設定

@pytest.fixture(scope="module")
def raw_segments():
    import yaml
    root = Path(__file__).resolve().parents[1] / "configs" / "invest"
    return {n: yaml.safe_load((root / f"{n}.yaml").read_text(encoding="utf-8")) for n in ("segments", "segments_calibrated", "segments_calibrated_q")}


def strip_tendency(cfg: dict) -> dict:
    out = json.loads(json.dumps(cfg))
    for s in out["segments"]:
        s["agent"].pop("tendency", None)
    return out


def test_calibrated_files_differ_from_default_only_in_tendency(raw_segments):
    base = strip_tendency(raw_segments["segments"])
    for name in ("segments_calibrated", "segments_calibrated_q"):
        assert strip_tendency(raw_segments[name]) == base  # 篩選、種子、資金、持股逐字相同 → 同一批人格
        assert all(s["agent"]["tendency"] != o["agent"]["tendency"] for s, o in zip(raw_segments[name]["segments"], raw_segments["segments"]["segments"]))


FORBIDDEN = ["處分", "偏誤", "disposition", "bias", "FAR", "Odean", "2020", "2019", "疫情", "損失趨避", "展望理論"]


def test_tendency_text_has_no_bias_names_dates_or_events(raw_segments):
    for name in ("segments_calibrated", "segments_calibrated_q"):
        for s in raw_segments[name]["segments"]:
            t = s["agent"]["tendency"]
            assert t and not [w for w in FORBIDDEN if w.lower() in t.lower()], (name, s["id"])
            assert len(t) < 260


def test_c2_numbers_match_anchors_and_c1_has_none(raw_segments):
    for s1, s2 in zip(raw_segments["segments_calibrated"]["segments"], raw_segments["segments_calibrated_q"]["segments"]):
        risk = sv.SEG_TO_RISK[s2["id"]]
        a = sv.ANCHORS[risk]
        t1, t2 = s1["agent"]["tendency"], s2["agent"]["tendency"]
        assert not re.search(r"\d", t1)
        assert f"每 {a['n_weeks']} 週" in t2 and f"{a['k']:.1f} 倍" in t2
        # C2 = C1 加上量化句（其餘句子相同）
        assert all(part in t2 for part in t1.replace("。", "。\n").split("\n") if part)


@requires_taiex
def test_tendency_renders_only_with_flag(raw_segments):
    from invest.agents import PromptBuilder
    from invest.ledger import load_costs
    from invest.market import load_market
    from invest.segments import build_agents, load_segments
    from memory.layers import load_layer
    from personas.store import load_persona_set

    meta, segs = load_segments("segments_calibrated_q")
    agents = build_agents(load_persona_set("tw-adult-v2"), load_layer("tw-adult-v2", "life-v2"), segs, 1, int(meta["select_seed"]))
    market = load_market("taiex_replay")
    on = PromptBuilder(market, load_costs(), tendencies=True).profile(agents[0])
    off = PromptBuilder(market, load_costs(), tendencies=False).profile(agents[0])
    assert agents[0].setup["tendency"] in on and "你的習慣" in on and "你的習慣" not in off
    default_ids = [a.agent_id for a in build_agents(load_persona_set("tw-adult-v2"), load_layer("tw-adult-v2", "life-v2"),
                                                    load_segments("segments")[1], 1, int(meta["select_seed"]))]
    assert default_ids == [a.agent_id for a in agents]  # 同一批人格


# ---------------------------------------------------------------- 組成重新加權（4.8）

def _agent_stats(groups_per_unit: dict[str, str], reps: int = 2, seed: int = 0) -> pd.DataFrame:
    """每位人格 reps 個代理人；計數用固定亂數（整數）。欄位：person、unit、group、segment、COUNTS。"""
    rng = np.random.default_rng(seed)
    rows = []
    for u, g in groups_per_unit.items():
        for r in range(reps):
            rows.append({"person": f"{u}-{r}", "unit": u, "group": g, "segment": np.nan,
                         **{k: float(rng.integers(0, 40)) for k in sv.COUNTS}})
    return pd.DataFrame(rows)


def test_risk_mix_excludes_other_and_shares_sum_to_one():
    persons = pd.DataFrame({"person": range(10), "group": ["Income"] * 4 + ["Balanced"] * 3 + ["Aggressive"] * 1 + ["other"] * 2})
    mix = sv.risk_mix(persons)
    assert (mix["customers_total"], mix["customers_4level"], mix["excluded_other"]) == (10, 8, 2)
    assert mix["counts"] == {"Conservative": 0, "Income": 4, "Balanced": 3, "Aggressive": 1}
    assert sum(mix["shares"].values()) == pytest.approx(1.0) and mix["shares"]["Income"] == pytest.approx(0.5)


def test_agent_weights_sum_per_group_and_mean_one():
    st = _agent_stats({"a": "Aggressive", "b": "Aggressive", "c": "Income", "d": "Balanced", "e": "Conservative"})
    shares = {"Conservative": 0.1, "Income": 0.4, "Balanced": 0.3, "Aggressive": 0.2}
    w = sv.agent_weights(st["group"], shares)
    n = len(st)
    assert w.sum() == pytest.approx(n)  # 平均權重 = 1
    for g, sh in shares.items():
        assert w[st["group"] == g].sum() == pytest.approx(sh * n)  # 各等級的權重合計 = share × N
    assert w[st["group"] == "Aggressive"].nunique() == 1  # 同一等級每個代理人權重相同（兩個人格一起）
    with pytest.raises(ValueError):
        sv.agent_weights(pd.Series(["Aggressive", "Unknown"]), shares)


def test_equal_weights_give_bit_identical_metrics():
    # 各等級占比與代理人數成比例 → 全部權重 = 1 → 加權的 derive 與未加權逐位相同
    st = _agent_stats({"a": "Aggressive", "b": "Aggressive", "c": "Income", "d": "Balanced", "e": "Conservative"})
    shares = {"Conservative": 0.2, "Income": 0.2, "Balanced": 0.2, "Aggressive": 0.4}
    w = sv.agent_weights(st["group"], shares)
    assert w.tolist() == pytest.approx([1.0] * len(st))
    w = pd.Series(1.0, index=st.index)
    raw, idx = sv.weighted_unit_array(st)
    wtd, idx_w = sv.weighted_unit_array(st, w)
    assert idx.equals(idx_w) and (raw == wtd).all()
    a, b = sv.derive(raw.sum(0)), sv.derive(wtd.sum(0))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(raw, sv.unit_array(st)[0])  # 與既有的 unit_array 一致


def test_weighted_metrics_hand_example():
    # 兩個等級：Income 1 位（10 筆交易、1 筆賣出），Balanced 3 位（各 10 筆、6 筆賣出）；占比 50/50
    zero = {k: 0.0 for k in sv.COUNTS}
    rows = [{"person": "a", "unit": "ua", "group": "Income", "segment": np.nan, **zero, "trades_crash": 10.0, "sells_crash": 1.0}]
    rows += [{"person": f"b{i}", "unit": f"ub{i}", "group": "Balanced", "segment": np.nan, **zero, "trades_crash": 10.0, "sells_crash": 6.0}
             for i in range(3)]
    st = pd.DataFrame(rows)
    w = sv.agent_weights(st["group"], {"Conservative": 0.0, "Income": 0.5, "Balanced": 0.5, "Aggressive": 0.0})
    assert w.tolist() == pytest.approx([2.0, 2 / 3, 2 / 3, 2 / 3])
    wtd, _ = sv.weighted_unit_array(st, w)
    assert float(sv.derive(wtd.sum(0))["m2"]) == pytest.approx((2 * 1 + 2 * 6) / (2 * 10 + 2 * 10)) == pytest.approx(0.35)
    assert float(sv.derive(sv.weighted_unit_array(st)[0].sum(0))["m2"]) == pytest.approx(19 / 40)  # 未加權 = 0.475


def test_weights_must_be_at_persona_level():
    st = _agent_stats({"a": "Aggressive", "b": "Income"})
    st.loc[0, "group"] = "Balanced"  # 同一人格（a）有兩個等級
    with pytest.raises(ValueError):
        sv.weighted_unit_array(st)


def test_reweight_bootstrap_is_paired():
    st = _agent_stats({f"u{i}": g for i, g in enumerate(["Aggressive"] * 4 + ["Income"] * 2 + ["Balanced"] * 2 + ["Conservative"] * 2)})
    raw, _ = sv.weighted_unit_array(st)
    wtd, _ = sv.weighted_unit_array(st, pd.Series(1.0, index=st.index))
    # 同一個種子與單位數 → 同一批索引：權重全 1 時每次重抽的和都相同，距離差恆為 0
    np.testing.assert_array_equal(sv.boot_sums(raw, 100, 5), sv.boot_sums(wtd, 100, 5))
    targets = {"m1_ratio": 1.6, "m2": 0.33, "m3": 0.97, "m4_ratio": 1.65}
    res = sv.score_calibration({"C0": raw, "RW": wtd}, targets, n_boot=200, seed=0, ok_arrs={"C0": raw, "RW": raw})["variants"]["RW"]
    for e in res["metrics"].values():
        assert e["c0_minus_ck"] == 0 and e["ci"] == [0.0, 0.0] and e["closer"] is False and e["significant"] is False
    assert res["meets_rule"] is False
    # 非常數權重：單位 0 的權重 ×2 → 每次重抽的和多出「單位 0 被抽中的次數」（同一批索引）
    n = len(raw)
    scale = np.ones(n)
    scale[0] = 2.0
    one_hot = np.zeros((n, len(sv.COUNTS)))
    one_hot[:, 0] = 1
    idx = np.random.default_rng(9).integers(0, n, size=(50, n))
    np.testing.assert_array_equal(sv.boot_sums(one_hot * scale[:, None], 50, 9)[:, 0] - sv.boot_sums(one_hot, 50, 9)[:, 0], (idx == 0).sum(1))


def test_score_uses_raw_counts_for_computability():
    targets = {"m1_ratio": 1.6, "m2": 0.33, "m3": 0.97, "m4_ratio": 1.65}
    c0 = _arr(n_pre=300, n_crash=300, k_pre=30, k_crash=15, trades_crash=40, sells_crash=26, buys_crash=14, dip_val=40, buy_val=100, g_n=100, g_s=5, l_n=100, l_s=10)
    shrunk = c0 * 0.05  # 加權後的計數低於 MIN_EVENTS，但原始計數夠
    default = sv.score_calibration({"C0": c0, "RW": shrunk}, targets, n_boot=50, seed=0)["variants"]["RW"]["metrics"]
    raw_ok = sv.score_calibration({"C0": c0, "RW": shrunk}, targets, n_boot=50, seed=0, ok_arrs={"C0": c0, "RW": c0})["variants"]["RW"]["metrics"]
    assert not default["m2"]["computable"] and raw_ok["m2"]["computable"] and raw_ok["m2"]["scored"]


def test_similarity_rule():
    s = sv.similarity({"Conservative": 1.1, "Income": 1.2, "Balanced": 1.1, "Aggressive": None})
    assert s["verdict"] == "similar" and s["groups"] == ["Balanced", "Conservative", "Income"]
    assert sv.similarity({"Income": 0.8, "Balanced": 1.2})["verdict"] == "not_similar"  # 在 1 的兩側
    assert sv.similarity({"Income": 1.1, "Balanced": 1.5})["verdict"] == "not_similar"  # 同側但差距 > 1.25
    assert sv.similarity({"Income": 1.1, "Balanced": None})["verdict"] == "cannot_judge"
    zero = sv.similarity({"Income": 0.0, "Balanced": 0.2, "Aggressive": 1.2})  # 倍數 0 是有效值，差距無限大
    assert zero["verdict"] == "not_similar" and zero["groups"] == ["Aggressive", "Balanced", "Income"] and zero["spread"] is None
