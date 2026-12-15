"""scripts/experiments/behavior_profile.py：欄位 schema、前後半段切分（不洩漏）、解析與驗證、評分函數、dry-run 計數、--run（假的 complete_many）。

全部用合成資料與 tmp_path：不呼叫 API、不依賴 data/raw 與 outputs/（沒有真實資料時，只有一個測試會略過）。
"""

import importlib.util
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DIR = _ROOT / "scripts" / "experiments"
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location("behavior_profile_script", _DIR / "behavior_profile.py")
bp = importlib.util.module_from_spec(_spec)
sys.modules["behavior_profile_script"] = bp
_spec.loader.exec_module(bp)
lp = bp.lp

SCHEMA = bp.load_schema()
GROUPS = ("background", "finance", "knowledge", "preference", "habit")

# ---- 合成的步驟 1 資料：3 人；前半段與後半段各放哨兵數字 --------------------------------------------


def _r(t: int) -> int:
    return lp.N_PRACTICE + t - 1


def make_panel() -> "lp.Panel":
    prices = np.full((lp.N_ROUNDS, 6), 20.0)
    prices[_r(4), 1] = 25.0  # B 第 4 期 25
    prices[_r(11):, 2] = 18.0  # C 第 11 期起 18
    prices[_r(12), 0] = 977.0  # 後半段的價格哨兵（A 第 12 期）
    prices[_r(7), 0] = 22.0  # A 第 7 期 22（第二個人在第 7 期賣 A，價高於成本 20）
    trades = [
        {(1, 1): 211, (4, 1): -211, (10, 2): 137, (11, 2): -100},  # 前半段哨兵：買 B 211、賣 B 211；後半段哨兵：買 C 137
        {(2, 0): 100, (7, 0): -50},
        {},
    ]
    n = len(trades)
    pre, buy, sell = (np.zeros((n, lp.N_ROUNDS, 6)) for _ in range(3))
    for i, tr in enumerate(trades):
        for (t, s), q in tr.items():
            (buy if q > 0 else sell)[i, _r(t), s] = abs(q)
    for i in range(n):
        h = np.zeros(6)
        for r in range(lp.N_ROUNDS):
            pre[i, r] = h
            h = h + buy[i, r] - sell[i, r]
    q = pd.DataFrame([
        {"age": 22, "male": 1, "finance": 1, "business": 0, "economics": 0, "experience": 5, "recognize": 0, "hl_safe": 4, "eg_lottery": 7, "coin_accept": 3},
        {"age": 27, "male": 0, "finance": 0, "business": 0, "economics": 1, "experience": 1, "recognize": 0, "hl_safe": 6, "eg_lottery": 2, "coin_accept": 8},
        {"age": 36, "male": 0, "finance": 0, "business": 0, "economics": 0, "experience": 8, "recognize": 0, "hl_safe": 5, "eg_lottery": 5, "coin_accept": 5},
    ], columns=lp.Q_NAMES)
    return lp.Panel(["aaa11111", "bbb22222", "ccc33333"], np.array([0, 1, 0]), ["s"] * n, np.ones(n, int), q, pre, buy, sell, prices, np.zeros((n, lp.N_ROUNDS)))


def sample_args(tmp_path: Path | None = None, **kw) -> "bp.argparse.Namespace":
    args = bp.parse_args(["--reps", "200"])
    for k, v in kw.items():
        setattr(args, k, v)
    return args


# ---- schema ----------------------------------------------------------------------------------------


def test_schema_is_valid():
    assert SCHEMA.groups == GROUPS and len(SCHEMA.fields) == 19
    assert len({f.id for f in SCHEMA.fields}) == 19
    assert all(f.group in GROUPS for f in SCHEMA.fields)
    for g in GROUPS:
        assert SCHEMA.group_fields(g)
    assert SCHEMA.field("info_sources").is_multi and not SCHEMA.field("sex").ordinal
    assert SCHEMA.confidence == ("low", "medium", "high")
    # 不放自由文字欄位：每個欄位都有固定選項
    assert all(len(f.options) >= 2 for f in SCHEMA.fields)


def test_schema_validation_rejects_bad_input():
    f0 = SCHEMA.fields[0]
    with pytest.raises(ValueError, match="重複"):
        bp.validate_schema(replace(SCHEMA, fields=(f0, f0)))
    with pytest.raises(ValueError, match="未知的組"):
        bp.validate_schema(replace(SCHEMA, fields=(replace(f0, group="nope"),)))
    with pytest.raises(ValueError, match="ASCII"):
        bp.validate_schema(replace(SCHEMA, fields=(replace(f0, options=(bp.Option("中文", "a", "a"), bp.Option("b", "b", "b"))),)))


def _all_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _all_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _all_keys(v)


def test_output_schemas_are_plain():
    forbidden = {"maxItems", "minItems", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
    for sch in (bp.infer_output_schema(SCHEMA), bp.predict_output_schema()):
        assert not forbidden & set(_all_keys(sch))
        assert sch["additionalProperties"] is False and set(sch["required"]) == set(sch["properties"])
    a = bp.infer_output_schema(SCHEMA)
    assert set(a["properties"]) == {f.id for f in SCHEMA.fields}
    assert a["properties"]["info_sources"]["properties"]["answer"]["type"] == "array"
    assert a["properties"]["sex"]["properties"]["answer"]["enum"] == ["male", "female"]
    assert set(bp.predict_output_schema()["properties"]) == set(bp.STATS)


# ---- 解析 ------------------------------------------------------------------------------------------


def _profile_json(**override) -> str:
    d = {f.id: {"answer": [f.option_ids[0]] if f.is_multi else f.option_ids[0], "confidence": "medium"} for f in SCHEMA.fields}
    d.update(override)
    return json.dumps(d)


def test_parse_profile_valid_and_invalid_fields():
    ok = bp.parse_profile(_profile_json(), SCHEMA)
    assert len(ok["answers"]) == 19 and not ok["invalid_fields"]
    assert ok["answers"]["sex"] == ("male",) and ok["confidence"]["sex"] == "medium"
    bad = bp.parse_profile(_profile_json(sex={"answer": "robot", "confidence": "high"}, info_sources={"answer": ["video", "video", "nope", "tv_newspaper"], "confidence": "low"},
                                         age_band={"answer": "25_34", "confidence": "certain"}, debt={"answer": []}), SCHEMA)
    assert "sex" in bad["invalid_fields"] and "debt" in bad["invalid_fields"]
    assert bad["answers"]["info_sources"] == ("tv_newspaper", "video")  # 去重、丟掉非選項、依選項順序排
    assert bad["answers"]["age_band"] == ("25_34",) and bad["confidence"]["age_band"] is None
    assert bp.parse_profile("not json", SCHEMA)["answers"] == {} and bp.parse_profile("[1]", SCHEMA)["answers"] == {}
    assert bp.parse_profile(_profile_json(info_sources={"answer": "video", "confidence": "low"}), SCHEMA)["answers"].get("info_sources") is None  # 複選必須是清單


def test_parse_forecast_repairs_and_drops():
    b = {"trade_days": (0, 7), "sells": (0, 42), "buys": (0, 42), "gain_share": (0, 1), "cash_share": (0, 1)}
    good = {s: {"point": 0.5, "low": 0.2, "high": 0.8} for s in bp.STATS}
    out, rep = bp.parse_forecast(json.dumps(good), b)
    assert rep == 0 and out["cash_share"] == (0.5, 0.2, 0.8)
    messy = dict(good)
    messy["trade_days"] = {"point": 9, "low": 8, "high": 20}  # 全部超過上限 7 → 截成 (7, 7, 7)
    messy["sells"] = {"point": 5, "low": 9, "high": 3}  # low > high 對調（point 在對調後的區間內）
    messy["buys"] = {"point": "x", "low": 0, "high": 1}  # 不是數字 → 丟掉
    del messy["gain_share"]
    out, rep = bp.parse_forecast(json.dumps(messy), b)
    assert out["trade_days"] == (7.0, 7.0, 7.0)
    assert out["sells"] == (5.0, 3.0, 9.0) and "buys" not in out and "gain_share" not in out
    assert rep == 2  # trade_days 截尾一次、sells 對調一次
    out, rep = bp.parse_forecast(json.dumps({**good, "sells": {"point": 20, "low": 3, "high": 9}}), b)
    assert out["sells"] == (20.0, 3.0, 20.0) and rep == 1  # point 在區間外 → 區間擴到包含它
    assert bp.parse_forecast("oops", b) == ({}, 0)


# ---- 答案對應 --------------------------------------------------------------------------------------


def test_age_band_boundaries():
    assert [bp.age_band(a) for a in (18, 24, 25, 34, 35, 44, 45, 54, 55, 64, 65, 80)] == [
        "18_24", "18_24", "25_34", "25_34", "35_44", "35_44", "45_54", "45_54", "55_64", "55_64", "65_plus", "65_plus"]


def test_step1_truth_mapping_directions():
    base = {"age": 22, "male": 1, "finance": 0, "business": 0, "economics": 0, "experience": 1, "eg_lottery": 1, "coin_accept": 0}
    t = bp.step1_truth(base)
    assert t["major_field"].value == ("other",) and t["trade_exp"].value == ("exp_1",)
    assert t["risk_tolerance"].value == ("r_0_3",) and t["loss_distress"].value == ("d_7_10",)  # 一個都不接受 = 很怕損失
    t = bp.step1_truth(base | {"finance": 1, "business": 1, "eg_lottery": 9, "coin_accept": 10, "experience": 7, "male": 0})
    assert t["major_field"].value == ("finance",)  # 金融優先
    assert t["risk_tolerance"].value == ("r_7_10",) and t["loss_distress"].value == ("d_0_3",) and t["trade_exp"].value == ("exp_7_10",) and t["sex"].value == ("female",)
    assert bp.step1_truth(base | {"economics": 1})["major_field"].value == ("business",)
    # 風險承受的三組剛好是選號 1-3、4-6、7-9
    got = [bp.step1_truth(base | {"eg_lottery": e})["risk_tolerance"].value[0] for e in range(1, 10)]
    assert got == ["r_0_3"] * 3 + ["r_4_6"] * 3 + ["r_7_10"] * 3
    assert "trade_freq_self" not in t and "education" not in t  # 沒有答案的欄位不給
    assert bp.step1_truth(base | {"eg_lottery": math.nan, "experience": math.nan}).keys() >= {"age_band", "sex"}
    assert "risk_tolerance" not in bp.step1_truth(base | {"eg_lottery": math.nan})


# ---- 步驟 1：統計量與不洩漏 ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def people1():
    return bp.build_step1(make_panel())


def test_step1_back_half_stats(people1):
    p0, p1, p2 = people1
    # p0：第 10 期買 C 137、第 11 期賣 C 100（價 18，平均成本 20 → 虧損）
    assert p0.stats["trade_days"] == 2 and p0.stats["buys"] == 1 and p0.stats["sells"] == 1 and p0.stats["gain_share"] == 0.0
    cash = 10_000 - 211 * 20 + 211 * 25 - 137 * 20 + 100 * 18
    assert p0.stats["cash_share"] == pytest.approx(cash / (cash + 37 * 18))
    # p1：後半段完全沒有買賣 → 賣出比例未定義
    assert p1.stats["trade_days"] == 0 and p1.stats["sells"] == 0 and math.isnan(p1.stats["gain_share"])
    assert p2.stats["cash_share"] == 1.0
    # 前半段統計量：p0 賣 B 211 價 25 高於成本 20 → 賺錢
    assert p0.front_stats["trade_days"] == 2 and p0.front_stats["gain_share"] == 1.0
    assert p1.front_stats["gain_share"] == 1.0 and p1.front_stats["sells"] == 1


def test_step1_tie_is_ignored_in_gain_share():
    tr = bp.Tracker(2, 1000)
    tr.step(np.array([10.0, 10.0]), np.array([5.0, 0.0]), np.zeros(2))
    r = tr.step(np.array([10.0, 10.0]), np.zeros(2), np.array([5.0, 0.0]))  # 價格 = 平均成本
    assert r["sell_tie"] == 1 and r["sell_nontie"] == 0
    assert math.isnan(bp.summarize_stats([r], 1000, 1000)["gain_share"])


def _texts(rp) -> str:
    return "\n".join([*rp.system, rp.user])


def test_infer_prompt_has_no_back_half_and_no_forbidden_words(people1):
    for p in people1:
        text = _texts(bp.render_infer(SCHEMA, p))
        assert "977" not in text and not re.search(r"bought C 137|sold C 100", text)
        assert not re.search(r"Period (8|9|1[0-4]):", text) and not re.search(r"^\| (8|9|1[0-4]) \|", text, re.M)
        assert "Period 7:" in text
        low = text.lower()
        assert not [w for w in bp.FORBIDDEN_IN_INFER if w in low], "A 的 prompt 不得提偏誤、預測或之後"
    assert "bought B 211" in _texts(bp.render_infer(SCHEMA, people1[0]))


def test_predict_prompts_have_no_back_half_orders_and_front_orders_only_in_H(people1):
    p0 = people1[0]
    inferred = {"sex": ("male",), "age_band": ("18_24",), "stop_rules": ("neither",)}
    for cond in ("N", "Q", "I", "H", "IQ", *[f"I-{g}" for g in GROUPS]):
        text = _texts(bp.render_predict(SCHEMA, p0, cond, inferred if bp.needs_inferred(cond) else None))
        assert not re.search(r"bought C 137|sold C 100", text), cond  # 後半段的買賣從不出現
        assert not re.search(r"Period (8|9|1[0-4]):", text), cond
        assert "977" in text, cond  # 後半段行情（價格哨兵）每個條件都有
        assert ("bought B 211" in text) == (cond == "H"), cond  # 前半段的買賣只有 H 看得到（這個迴圈不含 HQ、HI）
        assert ("Period 1:" in text) == (cond == "H"), cond
    # 追加條件（第 15 節）：HQ、HI 同時有前半段紀錄與輪廓；仍不得出現後半段的買賣
    for cond in ("HQ", "HI"):
        text = _texts(bp.render_predict(SCHEMA, p0, cond, inferred if bp.needs_inferred(cond) else None))
        assert "bought B 211" in text and "Period 1:" in text, cond
        assert not re.search(r"bought C 137|sold C 100", text) and not re.search(r"Period (8|9|1[0-4]):", text), cond
    # 後半段開頭的狀態每個條件都給（持股、成本、現金）
    start = _texts(bp.render_predict(SCHEMA, people1[1], "N"))  # 第二個人後半段開頭持有 A 50 股，成本 20
    assert "A 50 (average price paid 20.0)" in start and "Cash:" in start
    # 前半段結尾用第 7 期價格估值，第 8 期價格只出現在 B 的行情表與開頭狀態
    assert "at the period 8 prices" in start


def test_condition_profiles(people1):
    p0 = people1[0]
    inferred = {f.id: (f.option_ids[0],) for f in SCHEMA.fields}
    assert bp.profile_answers("N", p0, None, SCHEMA) == {} and bp.profile_answers("H", p0, None, SCHEMA) == {}
    assert set(bp.profile_answers("Q", p0, None, SCHEMA)) == {"age_band", "sex", "major_field", "trade_exp", "risk_tolerance", "loss_distress"}
    assert len(bp.profile_answers("I", p0, inferred, SCHEMA)) == 19
    for g in GROUPS:
        out = bp.profile_answers(f"I-{g}", p0, inferred, SCHEMA)
        assert not {f.id for f in SCHEMA.group_fields(g)} & set(out) and len(out) == 19 - len(SCHEMA.group_fields(g))
    assert set(bp.profile_answers("IQ", p0, inferred, SCHEMA)) == set(bp.profile_answers("Q", p0, None, SCHEMA))
    assert bp.profile_answers("HQ", p0, None, SCHEMA) == bp.profile_answers("Q", p0, None, SCHEMA)
    assert bp.profile_answers("HI", p0, inferred, SCHEMA) == bp.profile_answers("I", p0, inferred, SCHEMA)
    assert bp.needs_inferred("HI") and not bp.needs_inferred("HQ")
    with pytest.raises(ValueError):
        bp.profile_answers("I", p0, None, SCHEMA)
    # Q 與 I 用同一個版面：題目 + 選項文字，沒有信心
    lines = bp.profile_lines({"sex": ("male",), "info_sources": ("video", "tv_newspaper")}, SCHEMA)
    assert lines == [("Sex", "male"), ("Where the person gets investment information (select all that apply)", "TV or newspapers, video platforms")]
    assert bp.profile_lines({}, SCHEMA) is None


# ---- 步驟 0：合成的 run --------------------------------------------------------------------------


def make_run():
    ids = [("P9001-r0", "mid_dividend"), ("P9002-r0", "social_short")]
    agents = [{"agent_id": a, "persona_id": a.split("-")[0], "segment": s, "rep": 0, "cash": 50_000.0, "inflow": {"amount": 0, "every": 20},
               "positions": {"A": {"shares": 100, "avg_cost": 100.0}}, "capital": 100_000} for a, s in ids]
    market = [{"day": d, "prices": {"A": 100.0 + d, "B": 50.0, "C": 70.0 + (777 if d == 5 else 0)}, "phase": "PHASEWORD",
               "news": [{"channel": "social", "text": "NEWSWORD"}]} for d in range(1, 7)]
    decisions, ledger = [], []
    for a, _ in ids:
        for d in range(1, 7):
            fills = []
            if a == "P9001-r0" and d == 5:  # 後半段：賣 A（價 105 > 成本 100 → 賺錢）
                fills = [{"asset": "A", "side": "sell", "shares": 40, "price": 105.0, "realized": 123.0, "avg_cost_before": 100.0}]
            if a == "P9002-r0" and d == 2:  # 前半段：買 B 333 股（哨兵）
                fills = [{"asset": "B", "side": "buy", "shares": 333, "price": 50.0, "realized": 0.0, "avg_cost_before": 0.0}]
            if a == "P9002-r0" and d == 6:  # 後半段：買 B
                fills = [{"asset": "B", "side": "buy", "shares": 21, "price": 50.0, "realized": 0.0, "avg_cost_before": 50.0}]
            decisions.append({"agent_id": a, "day": d, "reason": "SECRETREASON", "confidence": 77.0, "execution": {"day": d, "fills": fills}})
            cash = 50_000.0 - (16_650 if a == "P9002-r0" and d >= 2 else 0)
            pos = {"A": {"shares": 100, "avg_cost": 100.0, "price": 100.0 + d, "unrealized_pct": float(d)}}
            ledger.append({"agent_id": a, "day": d, "cash": cash, "positions": pos, "nav": cash + 100 * (100 + d), "flows": {"dividends": 0, "inflow": 0}})
    return {"meta": {"days_done": 6, "agents": agents}, "market": market, "ledger": ledger, "decisions": decisions}


PERSONAS = {"P9001": {"persona_id": "P9001", "age": 46, "sex": "男", "education": "大畢"}, "P9002": {"persona_id": "P9002", "age": 31, "sex": "女", "education": "高中畢"}}
LIFE = {"P9001": {"income": "5 到 8 萬元", "mortgage": True, "consumer_debt": False}, "P9002": {"income": "3 萬元以下", "mortgage": False, "consumer_debt": True}}


@pytest.fixture(scope="module")
def people0():
    return bp.build_step0(make_run(), PERSONAS, LIFE)


def test_step0_truth_and_q_fields(people0):
    a, b = people0
    tv = {k: v.value for k, v in a.truth.items()}
    assert tv["age_band"] == ("45_54",) and tv["education"] == ("university",) and tv["income_monthly"] == ("50k_80k",) and tv["debt"] == ("mortgage_only",)
    assert tv["financial_assets"] == ("1m_3m",) and tv["invest_years"] == ("gte_10y",)
    assert a.truth["fin_knowledge"].ok == ("medium", "high") and a.truth["risk_tolerance"].ok == ("r_0_3", "r_4_6")
    assert a.truth["stop_rules"].ok == ("take_profit_only",) and a.truth["loss_distress"].ok == ("d_7_10",)
    assert b.truth["debt"].value == ("consumer_only",) and b.truth["stop_rules"].ok == ("stop_loss_only", "both")
    # Q 不含注入傾向衍生的欄位；也不含沒有答案的欄位
    assert not set(bp.TENDENCY_FIELDS) & set(a.q_fields) and "loss_distress" in a.truth
    assert "major_field" not in a.q_fields and "trade_exp" not in a.q_fields and "trade_freq_self" not in a.q_fields
    assert len(a.q_fields) == 11  # 年齡層、性別、教育、月收入、負債、金融資產、投資年資、金融知識、風險承受、耐心、資訊來源
    assert "loss_distress" not in b.q_fields and "stop_rules" not in b.q_fields and "loss_distress" not in b.truth  # social_short 的虧損困擾沒有答案


def test_step0_stats_and_split(people0):
    a, b = people0
    assert a.stats["trade_days"] == 1 and a.stats["sells"] == 1 and a.stats["buys"] == 0 and a.stats["gain_share"] == 1.0
    assert a.front_stats["trade_days"] == 0 and math.isnan(a.front_stats["gain_share"])
    assert b.stats["trade_days"] == 1 and b.stats["buys"] == 1 and math.isnan(b.stats["gain_share"])
    assert b.front_stats["buys"] == 1
    assert a.stats["cash_share"] == pytest.approx(50_000 / (50_000 + 100 * 106))  # 第 6 天
    assert (a.unit, a.n_units, a.n_assets, a.ranking) == ("day", 3, 3, None)


def test_step0_prompts_have_no_leaks(people0):
    a, b = people0
    forbidden = ("SECRETREASON", "77", "PHASEWORD", "NEWSWORD", "P9001", "P9002", "mid_dividend", "social_short", "tendency", "679")  # 679 = 第 5 天 C 的價格哨兵之一
    inferred = {f.id: (f.option_ids[0],) for f in SCHEMA.fields}
    for p in (a, b):
        a_text = _texts(bp.render_infer(SCHEMA, p))
        assert not re.search(r"Day [4-6]:", a_text) and "Day 3:" in a_text, "A 只看得到前半段（第 1 到 3 天）"
        assert "847" not in a_text  # 後半段第 5 天 C 的價格 70 + 777
        for cond in ("N", "Q", "I", "H", "I-habit"):
            text = _texts(bp.render_predict(SCHEMA, p, cond, inferred if bp.needs_inferred(cond) else None))
            assert "847" in text and not re.search(r"Day [1-3]: closing", text) == (cond != "H")
            assert ("bought B 333 shares" in text) == (cond == "H" and p is b)
            assert "Trades:" not in text or cond == "H"
        for text in (a_text, _texts(bp.render_predict(SCHEMA, p, "Q"))):
            assert not [w for w in forbidden[:-1] if w in text], text
    # Q 不給注入傾向衍生的欄位
    q_text = _texts(bp.render_predict(SCHEMA, a, "Q"))
    assert "stop-loss" not in q_text.split("# Prices")[0] and "bothers" not in q_text
    # 排定入帳與起始狀態都在（環境資訊，所有條件相同）
    assert "No scheduled deposits" in _texts(bp.render_predict(SCHEMA, a, "N"))


def test_select_people_round_robin(people0):
    many = [replace(people0[i % 2], pid=f"x{i}") for i in range(10)]  # 組別交替
    assert bp.select_people(many, None) == list(range(10))
    sel = bp.select_people(many, 4)
    assert len(sel) == 4 and sel == sorted(sel)
    assert {many[i].group for i in sel} == {"mid_dividend", "social_short"} and sum(many[i].group == "mid_dividend" for i in sel) == 2
    assert bp.select_people(many, 4) == sel  # 固定種子


# ---- 評分函數 --------------------------------------------------------------------------------------


def test_interval_score_known_values():
    Y = np.array([[5.0, 5.0, np.nan]])
    L, U = np.array([[3.0, 4.0, 0.0]]), np.array([[4.0, 8.0, 1.0]])
    scale = np.array([2.0, 2.0, 1.0])
    s = bp.interval_score(Y, L, U, scale)  # α = 0.2 → 2/α = 10
    assert s[0, 0] == pytest.approx((1 + 10 * 1) / 2)  # 區間 [3,4]、真值 5 → 寬 1 + 10 × 1
    assert s[0, 1] == pytest.approx(4 / 2)  # 區間涵蓋真值 → 只有寬度
    assert np.isnan(s[0, 2])
    assert bp.interval_score(np.array([[0.0]]), np.array([[1.0]]), np.array([[2.0]]), np.ones(1))[0, 0] == pytest.approx(1 + 10 * 1)  # 低於下界
    assert list(bp.coverage(Y, L, U)[0][:2]) == [0.0, 1.0] and np.isnan(bp.coverage(Y, L, U)[0, 2])
    assert bp.abs_error(Y, np.array([[3.0, 7.0, 0.0]]), scale)[0, 0] == pytest.approx(1.0)
    assert bp.width(Y, L, U, scale)[0, 1] == pytest.approx(2.0)


def test_scales_and_pooling():
    Y = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, 0.2], [2.0, 5.0, 0.6]])
    assert list(bp.scales(Y)) == [2.0, 1.0, pytest.approx(0.4)]  # 範圍 0 → 1
    M = np.array([[1.0, 3.0, np.nan], [np.nan, np.nan, 2.0]])
    assert list(bp.per_person(M)) == [2.0, 2.0]  # 先對人，把有定義的統計量取平均


def test_pop_and_lin_baselines():
    Y = np.array([[1.0], [2.0], [3.0], [100.0]])
    B = np.tile(np.array([[0.0, 1000.0]]), (4, 1, 1))
    P, L, U = bp.pop_baseline(Y, B)
    assert P[3, 0] == 2.0 and P[0, 0] == 3.0  # 留一人：不含自己
    assert L[3, 0] <= P[3, 0] <= U[3, 0]
    rng = np.random.default_rng(0)
    F = rng.normal(size=(40, 5))
    Y = np.column_stack([3 * F[:, 0] + 1, F[:, 1], F[:, 2], F[:, 3], F[:, 4]])
    B = np.tile(np.array([[-1e6, 1e6]]), (40, 5, 1))
    P, L, U = bp.lin_baseline(Y, F, B, lam=0.01)
    assert np.abs(P[:, 0] - Y[:, 0]).max() < 0.3 and (L <= P).all() and (P <= U).all()
    # 前半段沒有賣出（NaN 特徵）不會讓它當掉
    F2 = F.copy()
    F2[:5, 3] = np.nan
    P2, _, _ = bp.lin_baseline(Y, F2, B)
    assert np.isfinite(P2).all()


def test_paired_bootstrap_and_ratio():
    idx = bp.boot_index(30, 500)
    d = np.full(30, 0.1)
    c = bp.ci_dict(d, idx)
    assert c["value"] == pytest.approx(0.1) and c["lo"] == pytest.approx(0.1) and c["hi"] == pytest.approx(0.1)
    rng = np.random.default_rng(1)
    noisy = 0.5 + rng.normal(0, 0.1, 30)
    c = bp.ci_dict(noisy, idx)
    assert c["lo"] < c["value"] < c["hi"] and c["lo"] > 0
    r = bp.ratio_ci(np.full(30, 1.0), np.full(30, 2.0), idx)
    assert r["value"] == pytest.approx(0.5) and r["lo"] == pytest.approx(0.5)
    assert bp.ratio_ci(np.full(30, 1.0), np.full(30, -1.0), idx)["lo"] is None  # 分母不為正：不給區間
    assert bp.boot_index(5, 10).shape == (10, 5) and (bp.boot_index(5, 10) == bp.boot_index(5, 10)).all()


def _fake_forecasts(people, conds, noise):
    """每個條件一組預測：noise[cond] = 偏離真值的程度（0 = 剛好）。"""
    out = {}
    for p in people:
        for cond, (shift, half) in noise.items():
            for k in range(2):
                fc = {}
                for s in bp.STATS:
                    y = p.stats[s]
                    y = 0.5 if math.isnan(y) else y
                    top = bp.bounds_for(p)[s][1]
                    pt = min(max(y + shift * top, 0), top)
                    fc[s] = (pt, max(pt - half * top, 0), min(pt + half * top, top))
                out[(p.pid, cond, k)] = fc
    return out


def test_score_step_ablation_and_criteria():
    rng = np.random.default_rng(3)
    base = bp.build_step1(make_panel())
    people = [replace(base[i % 3], pid=f"p{i:02d}", stats={s: (float(rng.integers(0, 7)) if s in ("trade_days", "sells", "buys") else float(rng.random())) for s in bp.STATS})
              for i in range(24)]
    # I 很準、I-habit 的預測偏很多；其他拿掉一組欄位的和 I 一樣；N 很差
    noise = {"N": (0.4, 0.05), "Q": (0.2, 0.1), "I": (0.0, 0.05), "H": (0.0, 0.05), **{f"I-{g}": (0.0, 0.05) for g in GROUPS}}
    noise["I-habit"] = (0.4, 0.05)
    collected = {"forecasts": _fake_forecasts(people, list(noise), noise), "profiles": {}}
    res = bp.score_step(people, list(range(24)), SCHEMA, list(noise), collected, samples=2, reps=300)
    assert res["methods"]["I"]["interval_score"]["value"] < res["methods"]["N"]["interval_score"]["value"]
    assert res["comparisons"]["I vs N"]["interval_score"]["lo"] > 0 and res["criteria"]["P1_I_beats_N"] is True
    assert res["comparisons"]["Q vs N"]["interval_score"]["lo"] > 0 and res["comparisons"]["I vs Q"]["interval_score"]["lo"] > 0
    assert res["criteria"]["P2_I_better_than_Q"] is True and res["criteria"]["P2_I_not_worse_than_Q"] is True
    assert res["ablation"]["habit"]["importance_interval_score"]["lo"] > 0  # 拿掉「習慣」變差 → 這組有用
    assert abs(res["ablation"]["background"]["importance_interval_score"]["value"]) < 1e-9
    assert res["criteria"]["P5_candidate_groups"] == ["habit"] and res["criteria"]["P5_order_by_point"][0] == "habit"
    assert 0.9 < res["share_of_H_gain_recovered_by_I"]["value"] <= 1.0 + 1e-9
    assert res["methods"]["I"]["coverage_80"]["value"] <= 1.0 and set(res["methods"]["pop"]["per_stat"]) == set(bp.STATS)
    assert set(res["methods"]) >= {"pop", "lin", "N", "Q", "I", "H"}
    json.dumps(res, default=float)  # 可以寫成 JSON


def test_missing_forecasts_fall_back_to_population(people1):
    Y = bp.truth_matrix(people1)
    base = bp.pop_baseline(Y, bp.bounds_matrix(people1))
    fc = {(people1[0].pid, "I", 0): {"trade_days": (3.0, 1.0, 5.0)}}  # 只有一個統計量、一次抽樣
    (P, L, U), q = bp.assemble(people1, fc, "I", 2, base)
    assert (P[0, 0], L[0, 0], U[0, 0]) == (3.0, 1.0, 5.0) and P[0, 1] == base[0][0, 1]
    assert q == {"cells": 15, "replaced_by_population": 14}


def test_recovery_accuracy_and_baseline(people1):
    # 3 人：性別真值 男、女、女；A 兩次抽樣都答「女」→ 準確率 2/3，眾數基準 2/3
    profiles = {(p.pid, k): {"answers": {"sex": ("female",), "age_band": (a,)}, "confidence": {"sex": "high" if k else "low", "age_band": None}}
                for p, a in zip(people1, ("18_24", "25_34", "35_44")) for k in range(2)}
    rec = bp.recovery(people1, [0, 1, 2], profiles, SCHEMA, 2, reps=200)
    sex = rec["sex"]
    assert sex["accuracy"]["value"] == pytest.approx(2 / 3, abs=1e-3) and sex["majority_baseline"]["option"] == "female" and sex["majority_baseline"]["accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert sex["samples_agree"] == 1.0 and sex["by_confidence"]["high"]["n"] == 3
    age = rec["age_band"]  # 真值 18_24、25_34、35_44，答案剛好全對；序位的 Spearman = 1
    assert age["accuracy"]["value"] == 1.0 and age["spearman"]["value"] == pytest.approx(1.0) and age["within_one_level"] == 1.0
    assert "trade_freq_self" not in rec  # 沒有答案的欄位不列


def test_recovery_acceptable_sets_and_multi(people0):
    a, b = people0
    prof = {(a.pid, 0): {"answers": {"fin_knowledge": ("high",), "info_sources": ("tv_newspaper",)}, "confidence": {}},
            (b.pid, 0): {"answers": {"fin_knowledge": ("high",), "info_sources": ("social_forum", "video", "friends_family")}, "confidence": {}}}
    rec = bp.recovery(people0, [0, 1], prof, SCHEMA, 1, reps=100)
    # a：金融知識接受 {中, 高} → 對；b：只接受 {低} → 錯
    assert rec["fin_knowledge"]["accuracy"]["value"] == 0.5
    # 資訊來源用 Jaccard：a 的真集合 {電視報紙, 券商理專}，答 {電視報紙} → 1/2；b 全對 → 1
    assert rec["info_sources"]["accuracy"]["value"] == pytest.approx(0.75) and rec["info_sources"]["metric"] == "Jaccard"


# ---- dry-run 計數 -----------------------------------------------------------------------------------


def test_dry_run_counts_and_cost_order(people1):
    conds = bp.DEFAULT_CONDITIONS.split(",")
    plan = bp.dry_run_plan(people1, SCHEMA, conds, samples=2)
    assert plan["calls"]["A"] == 3 * 2 and plan["calls"]["B"] == 3 * 2 * 9 and plan["total"]["calls"] == 6 + 54
    assert all(v == 6 for v in plan["calls"]["B_by_condition"].values()) and len(plan["calls"]["B_by_condition"]) == 9
    t = plan["total"]
    assert 0 < t["cost_low"] < t["cost_mid"] < t["cost_high"]
    assert plan["A"]["system_tokens"] >= 512 and plan["B"]["system_tokens"] >= 512  # 兩種 system 都夠長，會被快取
    sub = bp.dry_run_plan(people1, SCHEMA, conds, samples=2, subset=[0])
    assert sub["calls"]["A"] == 2 and sub["calls"]["B"] == 18
    assert bp.dry_run_plan(people1, SCHEMA, conds + ["IQ"], samples=2)["calls"]["B"] == 3 * 2 * 10


def test_dry_run_cli_on_real_data_if_available(capsys):
    if not lp.CSV.exists():
        pytest.skip("沒有 data/raw/liu_pelster_2020（不進 git）")
    assert bp.main(["--step", "1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "81 人" in out and "162 次呼叫" in out and "1,458 次呼叫" in out and "1,620 次呼叫" in out


def test_call_ids_are_valid():
    ok = bp.make_call("predict", "P0116-r0", "I-background", 1, SimpleNamespace())
    assert ok.key == "B_P0116-r0_I-background_1" and bp.CALL_ID.fullmatch(ok.key)
    assert bp.make_call("infer", "abc", "", 0, SimpleNamespace()).key == "A_abc_0"
    with pytest.raises(ValueError):
        bp.make_call("infer", "has space", "", 0, SimpleNamespace())
    with pytest.raises(ValueError):
        bp.make_call("infer", "x" * 70, "", 0, SimpleNamespace())


# ---- --run：假的 complete_many ----------------------------------------------------------------------


class FakeLLM:
    """依輸出 schema 回應：A 每欄選第一個選項；B 給固定的預測。bad_infer 內的 key 回傳壞 JSON。"""

    def __init__(self, bad_infer: set[str] = frozenset()):
        self.calls: list[dict] = []
        self.keys: list[str] = []
        self.user: dict[str, str] = {}
        self.bad = set(bad_infer)

    def __call__(self, items, **kw):
        self.calls.append(kw)
        out = {}
        for key, (system, user) in items.items():
            self.keys.append(key)
            self.user[key] = user
            if "age_band" in kw["output_schema"]["properties"]:
                props = kw["output_schema"]["properties"]
                d = {f: {"answer": ([p["properties"]["answer"]["items"]["enum"][0]] if p["properties"]["answer"]["type"] == "array" else p["properties"]["answer"]["enum"][0]),
                         "confidence": "medium"} for f, p in props.items()}
                text = "not json" if key in self.bad else json.dumps(d)
            else:
                text = json.dumps({s: {"point": 0.5, "low": 0.2, "high": 0.8} for s in bp.STATS})
            out[key] = SimpleNamespace(text=text, stop_reason="end_turn", input_tokens=100, output_tokens=50, cache_read_tokens=10, cache_write_tokens=0)
        return out


def test_run_with_fake_complete_many_and_resume(tmp_path, monkeypatch, people1):
    monkeypatch.setattr(bp, "OUTPUTS", tmp_path / "outputs")
    args = sample_args()
    conds = bp.DEFAULT_CONDITIONS.split(",")
    subset = [0, 1, 2]
    fake = FakeLLM(bad_infer={"A_aaa11111_1"})  # 第一個人的 A 第 2 次抽樣壞掉
    res = bp.run_step("1", people1, subset, SCHEMA, conds, args, complete_fn=fake, live=True)

    # 呼叫內容：Haiku、effort high、max_tokens 16000、有傳 batch_state（在 tmp 底下）、不同 schema 分開呼叫
    assert args.model == "claude-haiku-5-5" and args.effort == "high" and args.max_tokens == 16000
    for kw in fake.calls:
        assert kw["model"] == "claude-haiku-5-5" and kw["settings"].anthropic_effort == "high" and kw["max_tokens"] == 16000
        assert Path(kw["batch_state"]).parent.is_relative_to(tmp_path) and kw["provider"] is None
    n_a, n_b_indep = 6, 6 * 3
    n_b_dep = 6 * 6 - 6  # I 與 5 個 I−g，6 個（人 × 抽樣）；A 壞掉的那一個少 6 筆
    assert len(fake.keys) == n_a + n_b_indep + n_b_dep - 0
    assert len(fake.calls) == 3  # A、N/Q/H、I 類
    assert not any(k.startswith("B_aaa11111_") and k.endswith("_1") and "_I" in k for k in fake.keys)  # A 無效 → 依賴它的 B 不執行
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", k) for k in fake.keys)

    # B 的第 k 次抽樣用 A 的第 k 次輪廓；I−background 沒有背景欄位
    i_user = fake.user["B_aaa11111_I_0"]
    assert "Age group: 18-24" in i_user and "Sex: male" in i_user
    assert "Age group" not in fake.user["B_aaa11111_I-background_0"] and "Debt: no debt" in fake.user["B_aaa11111_I-background_0"]
    assert "Debt" not in fake.user["B_aaa11111_I-finance_0"] and "Age group" in fake.user["B_aaa11111_I-finance_0"]
    assert "confidence" not in i_user.lower().replace("# what is known", "")  # 信心不給 B

    # 品質與評分
    q = res["quality"]
    assert q["infer"]["valid"] == 5 and q["infer"]["parse_error"] == 1 and q["predict"]["I"]["skipped_no_profile"] == 1
    assert q["predict"]["N"]["valid"] == 6 and res["methods"]["N"]["replaced"]["replaced_by_population"] == 0
    assert res["methods"]["I"]["replaced"]["replaced_by_population"] == 0  # 另一次抽樣還在，平均即可
    assert res["usage_this_run"]["input"] == 100 * len(fake.keys) and res["cost_usd_this_run"] > 0
    assert (tmp_path / "outputs" / "claude-haiku-5-5_e-high" / "s1" / "infer.jsonl").exists()
    out = tmp_path / "docs" / "behavior_profile_step1.json"
    bp.write_json(out, res)
    assert json.loads(out.read_text(encoding="utf-8"))["step"] == 1

    # 續跑：同一指令不再呼叫；只評分（live=False）也不呼叫
    again = FakeLLM(bad_infer={"A_aaa11111_1"})
    res2 = bp.run_step("1", people1, subset, SCHEMA, conds, args, complete_fn=again, live=True)
    assert again.calls == [] and res2["methods"]["I"] == res["methods"]["I"]

    def boom(*a, **k):
        raise AssertionError("--score 不可呼叫 API")

    res3 = bp.run_step("1", people1, subset, SCHEMA, conds, args, complete_fn=boom, live=False)
    assert res3["methods"]["I"] == res["methods"]["I"]


def test_run_ignores_stale_cache_when_prompt_changes(tmp_path, monkeypatch, people1):
    monkeypatch.setattr(bp, "OUTPUTS", tmp_path / "outputs")
    args = sample_args(samples=1)
    conds = ["N", "I"]
    fake = FakeLLM()
    bp.run_step("1", people1, [0], SCHEMA, conds, args, complete_fn=fake, live=True)
    n_first = len(fake.keys)
    changed = replace(people1[0], start="Cash: 1 Talers")  # 狀態變了 → prompt 雜湊變了
    fake2 = FakeLLM()
    bp.run_step("1", [changed, *people1[1:]], [0], SCHEMA, conds, args, complete_fn=fake2, live=True)
    assert 0 < len(fake2.keys) < n_first  # A 的 prompt 沒變仍沿用；B 要重跑
    assert all(k.startswith("B_") for k in fake2.keys)


def test_score_without_cache_gives_baselines_only(tmp_path, monkeypatch, people1):
    monkeypatch.setattr(bp, "OUTPUTS", tmp_path / "outputs")
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("不可呼叫"))  # noqa: E731
    res = bp.run_step("1", people1, [0, 1, 2], SCHEMA, ["N", "I"], sample_args(), complete_fn=boom, live=False)
    assert set(res["methods"]) == {"pop", "lin"} and res["comparisons"] == {} and res["criteria"]["P1_I_beats_N"] is None
