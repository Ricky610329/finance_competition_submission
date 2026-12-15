"""scripts/experiments/news_tiers_agents.py：市場消息後的行為分級，步驟 1（24 位提示代理人）。全部離線，不連網、不讀 data/curated/。

檢查：
- 24 位代理人的因子結構、寫法的內容
- 6 則消息的選週規則（D1、D2 用日期；M1 到 M4 取最接近中位數，偶數週與同樣接近取較早）
- 10.3 的數值規則（3 檔盈虧 +5、0、−5；跨過 0 改 1.5、1、0.5 倍；I2 沒有歐元、I3 才有）
- 1,728 個呼叫的提示都能組出來（StrictUndefined：關掉的區塊要傳 None）
- 輸出驗證與重新正規化（和差 0.02、負值、缺欄位）
- 續跑、無效重問一次、花費上限（不會超過）
- V1／V2 判定在邊界的合成數字、缺漏的格 → 無法判定
- analyze 不需要網路
"""

import json
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import news_tiers_agents as na  # noqa: E402
import news_tiers_real as nt  # noqa: E402

REAL = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "news_tiers_real.json"


# ---------------------------------------------------------------------------------------------
# 合成的開發期彙總（和 build_context 輸出同形）
# ---------------------------------------------------------------------------------------------

def synthetic_ctx() -> dict:
    rng = np.random.default_rng(0)
    weeks = []
    for t in range(1, 129):
        r1 = float(rng.normal(0, 0.02))
        if t == 112:
            r1 = -0.127089
        if t == 127:
            r1 = -0.03497
        weeks.append({"t": t, "week_end": str(nt.week_end_date(t).date()), "ret1": r1, "ret4": float(r1 * 2), "bin": int(nt.stimulus_bin(np.array([r1]))[0])})
    ctx = {"dev_t_max": 128, "weeks": weeks,
           "risk": {k: {"rows": 100, "v_median": 1000.0 * (i + 1) + 400, "cap_counts": [4, 3, 2, 1], "cap_mode": min(i, 3)} for i, k in enumerate(nt.RISK_KEYS)},
           "unreal": {str(w["t"]): {"gain": 0.08, "loss": -0.2, "n_gain": 10, "n_loss": 10} for w in weeks},
           "texture": {k: {"n_customers": 100, "counts": [80, 15, 5], "weights": [0.8, 0.15, 0.05]} for k in nt.RISK_KEYS},
           "texture_gate": {"n_customers": 400, "never_traded_share": 0.8}, "rules": {"texture": "測試"}}
    return ctx


# ---------------------------------------------------------------------------------------------
# 代理人
# ---------------------------------------------------------------------------------------------

def test_agents_factorial_structure():
    ag = na.load_agents()
    assert len(ag) == 24
    assert len({a["id"] for a in ag}) == 24
    combos = {(a["risk"], a["texture"], a["wording"]) for a in ag}
    assert combos == {(r, t, w) for r in na.RISKS for t in na.TEXTURES for w in na.WORDINGS}
    for a in ag:
        if a["wording"] == "explicit":  # 明寫：只有週數，沒有背景
            weeks = {"rare": 0, "occasional": 2, "frequent": 10}[a["texture"]]
            assert a["persona"] == f"In the past 52 weeks you placed orders in {weeks} of them."
        else:  # 只給背景：不寫次數
            assert "52 weeks" not in a["persona"]
    assert {a["risk_label"] for a in ag} == {"Conservative", "Income", "Balanced", "Aggressive"}


def test_texture_and_risk_orders_match_step0():
    assert tuple(r.capitalize() for r in na.RISKS) == nt.RISK_KEYS
    assert na.OUT_KEYS == ("large_reduce", "small_reduce", "no_orders", "small_add", "large_add")
    assert len(na.OUT_KEYS) == len(nt.LEVEL_KEYS)


# ---------------------------------------------------------------------------------------------
# 選週
# ---------------------------------------------------------------------------------------------

def _w(t, ret, bin_=None, end=None):
    b = int(nt.stimulus_bin(np.array([ret]))[0]) if bin_ is None else bin_
    return {"t": t, "week_end": end or str(nt.week_end_date(t).date()), "ret1": ret, "ret4": ret, "bin": b}


def test_select_weeks_fixed_dates_and_median_rule():
    ctx = synthetic_ctx()
    ch = na.select_weeks(ctx["weeks"])
    assert ch["D1"]["week_end"] == "2020-03-01" and abs(ch["D1"]["ret1"] - (-0.127089)) < 1e-9
    assert ch["D2"]["week_end"] == "2020-06-14" and abs(ch["D2"]["ret1"] - (-0.03497)) < 1e-9
    for m, b in (("M1", 1), ("M2", 2), ("M3", 3), ("M4", 4)):
        pool = [w for w in ctx["weeks"] if w["bin"] == b]
        med = float(np.median([w["ret1"] for w in pool]))
        best = min(abs(w["ret1"] - med) for w in pool)
        assert ch[m]["bin"] == b and abs(abs(ch[m]["ret1"] - med) - best) < 1e-12


def test_select_weeks_even_count_midpoint_and_tie_takes_earlier():
    base = [_w(112, -0.127, end="2020-03-01"), _w(127, -0.035, end="2020-06-14")]
    # 強漲 6 週：中位數是中間兩週的中點，兩週同樣接近 → 取較早的 t（即使它的值排在後面）
    strong = [_w(10, 0.040), _w(3, 0.050), _w(20, 0.031), _w(21, 0.060), _w(22, 0.034), _w(23, 0.054)]
    others = [_w(30, -0.02), _w(31, 0.0), _w(32, 0.02)]
    ch = na.select_weeks(base + strong + others)
    assert ch["M4"]["t"] == 3  # 0.040（t=10）與 0.050（t=3）離中位數 0.045 同樣遠 → 較早的 t=3
    # 奇數週：直接取中間那一週
    ch = na.select_weeks(base + [_w(1, 0.011), _w(2, 0.02), _w(3, 0.029)] + [_w(4, 0.032)] + [_w(5, -0.02), _w(6, 0.0)])
    assert ch["M3"]["t"] == 2


def test_select_weeks_missing_fixed_date_raises():
    with pytest.raises(KeyError):
        na.select_weeks([_w(1, 0.0)])


# ---------------------------------------------------------------------------------------------
# 10.3 的數值規則
# ---------------------------------------------------------------------------------------------

def test_position_pnls_same_sign_and_cross_zero():
    assert na.position_pnls(12) == [17.0, 12.0, 7.0]
    assert na.position_pnls(-12) == [-7.0, -12.0, -17.0]
    assert na.position_pnls(3) == [4.5, 3.0, 1.5]  # 3 + 5、3、3 − 5 跨過 0 → 1.5、1、0.5 倍
    assert na.position_pnls(-3) == [-4.5, -3.0, -1.5]
    assert na.position_pnls(5) == [10.0, 5.0, 0.0]  # 剛好落在 0 不算跨過
    assert na.position_pnls(-5) == [0.0, -5.0, -10.0]
    assert na.position_pnls(0) == [0.0, 0.0, 0.0]
    for g in range(-30, 31):  # 三檔一律同號（可為 0）
        v = na.position_pnls(g)
        assert not (min(v) < 0 < max(v))


def test_blocks_per_condition():
    design = na.build_design(synthetic_ctx())
    a, p = na.condition_blocks("I0", "balanced", "D1", design)
    assert a is None and p is None
    a, p = na.condition_blocks("I1", "balanced", "D1", design)
    assert a and "EUR" in a and p is None
    a, p = na.condition_blocks("I2g", "balanced", "D1", design)
    assert a is None and p and "EUR" not in p and "gain" in p  # I2 只給百分比
    a, p = na.condition_blocks("I2l", "balanced", "D1", design)
    assert a is None and "loss" in p and "EUR" not in p
    a, p = na.condition_blocks("I3g", "balanced", "D1", design)
    assert a and p and "EUR" in p and "gain" in p
    a, p = na.condition_blocks("I3l", "balanced", "D1", design)
    assert "loss" in p
    # 3 檔的上週漲跌都等於該週指數報酬；比重 45、35、20
    assert p.count("-12.7% last week") == 3
    assert all(f"{w}% of your portfolio" in p for w in (45, 35, 20))
    # 歐元 = 比重 × 該風險等級的總市值（取到千元）
    tot = design["assets"]["balanced"]["total_eur"]
    assert tot % 1000 == 0 and f"EUR {round(tot * 0.45):,}" in p


def test_assets_values_round_to_thousand_and_modal_cap():
    design = na.build_design(synthetic_ctx())
    assert design["assets"]["conservative"]["total_eur"] == 1000  # 1,400 → 1,000
    assert design["assets"]["income"]["total_eur"] == 2000
    assert design["assets"]["conservative"]["cap_label"] == na.CAP_LABELS[0]
    assert design["assets"]["aggressive"]["cap_label"] == na.CAP_LABELS[3]
    m = design["messages"]["D1"]
    assert m["overall_gain_pct"] == 8 and m["overall_loss_pct"] == -20
    assert "Stock market plunge" in m["text"] and "-12.7%" in m["text"]
    assert "2020" not in m["text"] and "Greece" not in m["text"]  # 不寫日期、國家


# ---------------------------------------------------------------------------------------------
# 提示
# ---------------------------------------------------------------------------------------------

def test_all_1728_prompts_render():
    ag = na.load_agents()
    design = na.build_design(synthetic_ctx())
    prompts = na.render_all(ag, design)
    tasks = na.all_tasks(ag)
    assert len(tasks) == 1728 == 24 * 6 * 6 * 2
    assert len(prompts) == 864
    assert all((t.agent, t.cond, t.msg) in prompts for t in tasks)
    assert len({p.prompt_hash for p in prompts.values()}) == 864
    for (aid, c, m), p in prompts.items():
        assert "# Stock market news from last week" in p.user
        assert ("# Your investments at the bank" in p.user) == (c in ("I1", "I3g", "I3l"))
        assert ("# Your positions at the end of last week" in p.user) == (c in ("I2g", "I2l", "I3g", "I3l"))
    # 系統提示的門檻是登錄的 30% 與 11%
    sysmsg = next(iter(prompts.values())).system[-1]
    assert "30% or more" in sysmsg and "11% or more" in sysmsg


def test_pilot_tasks_are_36_for_the_registered_agent():
    ag = na.load_agents()
    pt = na.pilot_tasks(ag)
    assert len(pt) == 36 and {t.agent for t in pt} == {"balanced_occasional_explicit"} and {t.rep for t in pt} == {1}
    assert len({(t.cond, t.msg) for t in pt}) == 36


# ---------------------------------------------------------------------------------------------
# 輸出驗證
# ---------------------------------------------------------------------------------------------

def _js(p, reason="ok"):
    d = dict(zip(na.OUT_KEYS, p))
    d["reason"] = reason
    return json.dumps(d)


def test_validate_output_ok_and_renormalise():
    p, reason, why = na.validate_output(_js([0.05, 0.05, 0.8, 0.05, 0.05], "fine"))
    assert why == "ok" and reason == "fine" and abs(p.sum() - 1) < 1e-12
    p, _, why = na.validate_output(_js([0.05, 0.05, 0.81, 0.05, 0.05]))  # 和 1.01，差 ≤ 0.02：通過並正規化
    assert why == "ok" and abs(p.sum() - 1) < 1e-12 and abs(p[2] - 0.81 / 1.01) < 1e-12
    p, _, why = na.validate_output(_js([0.05, 0.05, 0.83, 0.05, 0.05]))  # 和 1.03
    assert p is None and why == "sum"
    p, _, why = na.validate_output(_js([0.05, 0.05, 0.77, 0.05, 0.05]))  # 和 0.97
    assert p is None and why == "sum"


def test_validate_output_boundaries_and_bad_inputs():
    assert na.validate_output(_js([0.0, 0.0, 1.0, 0.0, 0.0]))[2] == "ok"
    assert na.validate_output(_js([0.1, 0.1, 0.9, -0.05, -0.05]))[2] == "negative"  # 有負值（即使和是 1）
    assert na.validate_output(_js([-1e-9, 0.0, 1.0, 0.0, 0.0]))[2] == "negative"
    assert na.validate_output("not json")[2] == "json"
    assert na.validate_output("[1,2,3]")[2] == "schema"
    d = {k: 0.2 for k in na.OUT_KEYS}
    del d["small_add"]
    assert na.validate_output(json.dumps(d))[2] == "schema"
    d = {k: 0.2 for k in na.OUT_KEYS}
    d["no_orders"] = "0.2"
    assert na.validate_output(json.dumps(d))[2] == "schema"
    d["no_orders"] = True
    assert na.validate_output(json.dumps(d))[2] == "schema"


# ---------------------------------------------------------------------------------------------
# 續跑、重問、花費上限
# ---------------------------------------------------------------------------------------------

class FakePrompt:
    def __init__(self, h):
        self.prompt_hash, self.system, self.user = h, ("s",), "u"


def fake_prompts(tasks):
    return {(t.agent, t.cond, t.msg): FakePrompt(f"{t.agent}|{t.cond}|{t.msg}") for t in tasks}


def good_call(cost_tokens=(1000, 800)):
    def f(prompt):
        return {"text": _js([0.02, 0.03, 0.9, 0.03, 0.02]), "stop_reason": "end_turn", "model": na.MODEL, "seconds": 0.0,
                "usage": {"input": cost_tokens[0], "output": cost_tokens[1], "cache_read": 0, "cache_write": 0}}
    return f


def test_runner_resume_skips_done_and_records(tmp_path):
    ag = na.load_agents()
    tasks = na.pilot_tasks(ag)[:6]
    st = na.Store(tmp_path / "c.jsonl")
    n = {"c": 0}
    inner = good_call()

    def counting(p):
        n["c"] += 1
        return inner(p)

    r = na.Runner(st, fake_prompts(tasks), counting, cap=1.0, workers=3, stage="pilot", log=lambda s: None)
    r.run(tasks)
    assert n["c"] == 6 and st.spent() > 0
    st2 = na.Store(tmp_path / "c.jsonl")  # 重開：續跑
    assert len(st2.rows) == 6
    r2 = na.Runner(st2, fake_prompts(tasks), counting, cap=1.0, workers=3, log=lambda s: None)
    r2.run(tasks)
    assert n["c"] == 6  # 沒有重打


def test_runner_invalid_is_retried_once_then_missing(tmp_path):
    tasks = na.pilot_tasks(na.load_agents())[:2]
    st = na.Store(tmp_path / "c.jsonl")
    calls = {}

    def flaky(prompt):
        calls[prompt.prompt_hash] = calls.get(prompt.prompt_hash, 0) + 1
        bad = prompt.prompt_hash.endswith(tasks[0].msg) and tasks[0].cond in prompt.prompt_hash
        text = _js([0.5, 0.5, 0.5, 0.5, 0.5]) if bad else _js([0.02, 0.03, 0.9, 0.03, 0.02])
        return {"text": text, "stop_reason": "end_turn", "model": na.MODEL, "seconds": 0.0, "usage": {"input": 1000, "output": 500, "cache_read": 0, "cache_write": 0}}

    na.Runner(st, fake_prompts(tasks), flaky, cap=1.0, workers=1, log=lambda s: None).run(tasks)
    assert calls[f"{tasks[0].agent}|{tasks[0].cond}|{tasks[0].msg}"] == 2  # 第一次無效 → 重問一次，仍無效就停
    assert st.state(tasks[0].key) == ("done", 2)
    assert not any(r["kind"] == "ok" and r["task"] == tasks[0].key for r in st.rows)  # 記為缺漏
    assert any(r["kind"] == "ok" and r["task"] == tasks[1].key for r in st.rows)


def test_runner_invalid_then_valid_on_retry_and_truncation_is_invalid(tmp_path):
    tasks = na.pilot_tasks(na.load_agents())[:2]
    st = na.Store(tmp_path / "c.jsonl")
    seen = {}

    def f(prompt):
        k = prompt.prompt_hash
        seen[k] = seen.get(k, 0) + 1
        if seen[k] == 1:  # 第一次被截斷
            return {"text": _js([0.02, 0.03, 0.9, 0.03, 0.02]), "stop_reason": "max_tokens", "model": na.MODEL, "seconds": 0.0, "usage": {"input": 1000, "output": 8000, "cache_read": 0, "cache_write": 0}}
        return good_call()(prompt)

    na.Runner(st, fake_prompts(tasks), f, cap=1.0, workers=2, log=lambda s: None).run(tasks)
    for t in tasks:
        assert st.state(t.key)[0] == "done"
        recs = st.by_key[t.key]
        assert [r["kind"] for r in recs] == ["invalid", "ok"] and recs[0]["why"] == "max_tokens"


def test_runner_api_errors_are_recorded_and_retried_on_rerun(tmp_path):
    tasks = na.pilot_tasks(na.load_agents())[:3]
    st = na.Store(tmp_path / "c.jsonl")

    def boom(prompt):
        raise ConnectionError("down")

    r = na.Runner(st, fake_prompts(tasks), boom, cap=1.0, workers=1, log=lambda s: None)
    r.run(tasks)
    assert r.errors == 3 and all(x["kind"] == "error" for x in st.rows)
    assert all(st.state(t.key)[0] == "todo" for t in tasks)  # 錯誤不算嘗試，續跑會再試
    na.Runner(st, fake_prompts(tasks), good_call(), cap=1.0, workers=1, log=lambda s: None).run(tasks)
    assert all(st.state(t.key)[0] == "done" for t in tasks)


def test_runner_never_exceeds_cap(tmp_path):
    tasks = na.all_tasks(na.load_agents())[:40]
    st = na.Store(tmp_path / "c.jsonl")
    one = na.cost_of({"input": 1000, "output": 800, "cache_read": 0, "cache_write": 0})
    cap = one * 7.5
    r = na.Runner(st, fake_prompts(tasks), good_call(), cap=cap, workers=8, worst_cost=one * 1.2, log=lambda s: None)
    r.run(tasks)
    assert r.stop and st.spent() <= cap + 1e-12
    assert 1 <= len(st.rows) < 40


def test_cost_uses_price_table():
    assert abs(na.cost_of({"input": 1_000_000, "output": 0, "cache_read": 0, "cache_write": 0}) - 0.10) < 1e-9
    assert abs(na.cost_of({"input": 0, "output": 1_000_000, "cache_read": 0, "cache_write": 0}) - 0.50) < 1e-9
    assert abs(na.cost_of({"input": 0, "output": 0, "cache_read": 1_000_000, "cache_write": 0}) - 0.01) < 1e-9


# ---------------------------------------------------------------------------------------------
# 判定
# ---------------------------------------------------------------------------------------------

def _means(rows):
    return [tuple(r) for r in rows]


def test_verdict_v1_success_and_boundaries():
    ok = _means([(0.01, 0.05, 0.20)] * 6)
    assert na.verdict_v1(ok)["verdict"] == "成功"
    # 6 則中 5 則排成嚴格遞增：成功；只有 4 則：未達門檻
    five = _means([(0.01, 0.05, 0.20)] * 5 + [(0.05, 0.05, 0.20)])
    assert na.verdict_v1(five)["verdict"] == "成功" and na.verdict_v1(five)["n_messages_ordered"] == 5
    four = _means([(0.01, 0.05, 0.20)] * 4 + [(0.05, 0.05, 0.20)] * 2)
    assert na.verdict_v1(four)["verdict"] == "未達門檻"
    # 平均差剛好 1 個百分點：成功（浮點容差）；差 0.9 個百分點：未達門檻
    edge = _means([(0.0, 0.01, 0.02)] * 6)
    assert na.verdict_v1(edge)["verdict"] == "成功"
    assert na.verdict_v1(_means([(0.0, 0.009, 0.02)] * 6))["verdict"] == "未達門檻"
    assert na.verdict_v1(_means([(0.0, 0.02, 0.029)] * 6))["verdict"] == "未達門檻"
    # 順序都對、但其中一個相鄰差平均不到 1 個百分點
    small = _means([(0.0, 0.002, 0.2)] * 6)
    assert na.verdict_v1(small)["verdict"] == "未達門檻"
    # 平均靠少數大差撐起來，但有 2 則順序不對
    mixed = _means([(0.0, 0.2, 0.5)] * 4 + [(0.2, 0.0, 0.5)] * 2)
    assert na.verdict_v1(mixed)["verdict"] == "未達門檻"


def test_verdict_v1_missing_is_indeterminate():
    assert na.verdict_v1(None)["verdict"] == "無法判定"
    bad = _means([(0.01, 0.05, 0.20)] * 5 + [(0.01, float("nan"), 0.20)])
    assert na.verdict_v1(bad)["verdict"] == "無法判定"


def test_verdict_v2_boundaries():
    assert na.verdict_v2([0.01])["verdict"] == "成功"
    assert na.verdict_v2([0.0099])["verdict"] == "未達門檻"
    assert na.verdict_v2([-0.2])["verdict"] == "未達門檻"
    assert na.verdict_v2([0.05, -0.03, 0.03])["verdict"] == "成功"  # 平均 0.0167
    assert na.verdict_v2(None)["verdict"] == "無法判定"


# ---------------------------------------------------------------------------------------------
# 分析（合成的回應）
# ---------------------------------------------------------------------------------------------

def make_rows(move_fn, skip=lambda a, c, m, r: False, add_frac=0.5):
    ag = na.load_agents()
    rows = []
    for t in na.all_tasks(ag):
        a = next(x for x in ag if x["id"] == t.agent)
        if skip(a, t.cond, t.msg, t.rep):
            continue
        mv = move_fn(a, t.cond, t.msg)
        p = [mv * (1 - add_frac) / 2, mv * (1 - add_frac) / 2, 1 - mv, mv * add_frac / 2, mv * add_frac / 2]
        rows.append({"task": t.key, "stage": "run", "agent": t.agent, "cond": t.cond, "msg": t.msg, "rep": t.rep, "attempt": 1, "kind": "ok", "why": "ok",
                     "probs": p, "reason": f"r {t.agent}", "usage": {"input": 700, "output": 900, "cache_read": 0, "cache_write": 0}, "cost": 0.001})
    return rows


def run_compute(rows):
    ctx = synthetic_ctx()
    design = na.build_design(ctx)
    return na.compute_results(rows, na.load_agents(), design, ctx, json.loads(REAL.read_text(encoding="utf-8")))


def graded(a, c, m):
    return {"rare": 0.02, "occasional": 0.10, "frequent": 0.30}[a["texture"]] + (0.05 if a["risk"] == "aggressive" else 0.0)


def test_compute_results_v1_v2_success_on_graded_agents():
    res = run_compute(make_rows(graded))
    for w in na.WORDINGS:
        assert res["verdicts"]["v1"][w]["verdict"] == "成功"
        assert res["verdicts"]["v2"][w]["verdict"] == "成功"
        assert abs(res["verdicts"]["v2"][w]["mean_gap"] - 0.05) < 1e-6
        assert abs(res["verdicts"]["v1"][w]["gap_occasional_minus_rare"] - 0.08) < 1e-6
    assert res["cells"]["missing"] == 0


def test_compute_results_flat_agents_fail_and_missing_is_indeterminate():
    res = run_compute(make_rows(lambda a, c, m: 0.1))
    assert all(res["verdicts"]["v1"][w]["verdict"] == "未達門檻" and res["verdicts"]["v2"][w]["verdict"] == "未達門檻" for w in na.WORDINGS)
    skip = lambda a, c, m, r: a["id"] == "income_rare_explicit" and c == "I0"  # noqa: E731
    res = run_compute(make_rows(graded, skip=skip))
    assert res["verdicts"]["v1"]["explicit"]["verdict"] == "無法判定"
    assert res["verdicts"]["v1"]["background"]["verdict"] == "成功"
    assert res["cells"]["missing"] == 6
    # 只缺一次重複：用另一次的值，不算缺漏
    res = run_compute(make_rows(graded, skip=lambda a, c, m, r: r == 2 and a["id"] == "income_rare_explicit"))
    assert res["cells"]["missing"] == 0 and res["verdicts"]["v1"]["explicit"]["verdict"] == "成功"


def test_compute_results_e4_effects_and_e5_weights():
    def f(a, c, m):
        return graded(a, c, m) + (0.04 if c in ("I2l", "I3l") else 0.0) + (0.02 if c in ("I1", "I3g", "I3l") else 0.0)

    res = run_compute(make_rows(f))
    e4 = res["e4"]["both"]
    assert abs(e4["I1-I0"]["move_mean"] - 0.02) < 1e-6
    assert abs(e4["I2l-I0"]["move_mean"] - 0.04) < 1e-6
    assert abs(e4["I2g-I2l"]["move_mean"] + 0.04) < 1e-6
    assert abs(e4["I3g-I3l"]["move_mean"] + 0.04) < 1e-6
    # 所有代理人同一個機率：加權後的交易率就是那個值，D1 與 D2 沒有差，TVD 與真人無關但介於 0 與 1
    res = run_compute(make_rows(lambda a, c, m: 0.07))
    tr = res["e5"]["trade_rate"]["I0"]["D1"]
    assert abs(tr["both"]["weighted"] - 0.07) < 1e-6 and abs(tr["both"]["unweighted"] - 0.07) < 1e-6
    assert abs(res["e5"]["size_d1_minus_d2"]["I0"]["both"]["diff"]) < 1e-9
    assert abs(res["e5"]["aggressive_minus_conservative"]["I0"]["D1"]["both"]) < 1e-9
    assert abs(res["e5"]["direction"]["I0"]["D1"]["both"]["add_share_weighted"] - 0.5) < 1e-9
    assert 0 < res["e5"]["tvd"]["I0"]["D1"]["explicit"]["agent"] < 1
    # 真人的對照數字來自步驟 0 的結果檔
    assert abs(res["real_refs"]["strong_drop_add_share"] - 0.673) < 0.001
    assert abs(res["real_refs"]["d1_week_trade_rate"] - 0.082988) < 1e-9


def test_compute_results_texture_weights_enter_only_as_weights():
    # 常交易 0.30、其餘 0.02：加權後的交易率 = 0.8 × 0.02 + 0.15 × 0.02 + 0.05 × 0.30
    res = run_compute(make_rows(lambda a, c, m: 0.30 if a["texture"] == "frequent" else 0.02))
    exp = 0.8 * 0.02 + 0.15 * 0.02 + 0.05 * 0.30
    assert abs(res["e5"]["trade_rate"]["I0"]["M2"]["both"]["weighted"] - exp) < 1e-6
    assert abs(res["e5"]["trade_rate"]["I0"]["M2"]["both"]["unweighted"] - (0.02 * 2 + 0.30) / 3) < 1e-6


def test_entropy():
    assert abs(float(na.entropy(np.full(5, 0.2))) - 1.0) < 1e-12
    assert abs(float(na.entropy(np.array([0, 0, 1.0, 0, 0])))) < 1e-12
    h = na.entropy(np.array([[0.2] * 5, [1, 0, 0, 0, 0]], float))
    assert h.shape == (2,)


def test_analysis_never_needs_the_network(monkeypatch):
    def no_net(*a, **k):
        raise AssertionError("analyze 不該連網")

    monkeypatch.setattr(socket.socket, "connect", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    res = run_compute(make_rows(graded))
    assert res["verdicts"]["v1"]["explicit"]["verdict"] == "成功"
    # 結果可以存成嚴格的 JSON（沒有 NaN）
    json.dumps(res, allow_nan=False)


def test_call_summary_counts(tmp_path):
    ag = na.load_agents()
    tasks = na.pilot_tasks(ag)[:3]
    rows = [{"task": tasks[0].key, "stage": "pilot", "kind": "ok", "attempt": 1, "usage": {"input": 10, "output": 20, "cache_read": 0, "cache_write": 0}, "cost": 0.1},
            {"task": tasks[1].key, "stage": "run", "kind": "invalid", "why": "sum", "attempt": 1, "usage": {"input": 10, "output": 20, "cache_read": 0, "cache_write": 0}, "cost": 0.1},
            {"task": tasks[1].key, "stage": "run", "kind": "ok", "attempt": 2, "usage": {"input": 10, "output": 20, "cache_read": 0, "cache_write": 0}, "cost": 0.1},
            {"task": tasks[2].key, "stage": "run", "kind": "error", "attempt": 1, "error": "x", "cost": 0.0}]
    s = na.call_summary(rows, tasks)
    assert s["tasks_ok"] == 2 and s["tasks_missing"] == 1 and s["tasks_first_attempt_invalid"] == 1 and s["tasks_invalid_then_ok"] == 1
    assert s["api_error_attempts"] == 1 and abs(s["cost_usd"] - 0.3) < 1e-9 and s["invalid_attempts_by_reason"] == {"sum": 1}
