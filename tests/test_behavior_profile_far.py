"""scripts/experiments/behavior_profile_far.py（步驟 2：FAR-Trans）：合格篩選、切分日的資料列、日曆切分、遮蔽、不洩漏、平均成本與賺賠重建、
MiFID 問卷解析、分層抽樣、dry-run 計數、--run（假的 complete_many）、離線 KYC 分析。全部用合成資料與 tmp_path；沒有真實資料時只略過一個比對測試。
"""

import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

_DIR = Path(__file__).resolve().parents[1] / "scripts" / "experiments"
sys.path.insert(0, str(_DIR))
import behavior_profile as bp  # noqa: E402
import behavior_profile_far as far  # noqa: E402

SCHEMA = bp.load_schema(far.MIFID_PATH)
TS = pd.Timestamp
SENT_BACK, SENT_FRONT = "77,777", "12,300"  # 後半段、前半段的金額哨兵


# ---- 合成資料 ----------------------------------------------------------------------------------

DAYS = pd.date_range("2018-01-01", "2018-12-31")
ASSETS = [  # ISIN, 名稱, 類別, 子類別, 產業
    ("GRS000000001", "ACME REAL BANK SA", "Stock", "Large Cap", "Technology"),
    ("GRS000000002", "SECRET UTILITIES HOLDING", "Stock", "Large Cap", "Utilities"),
    ("GRB000000003", "GREEK GOVERNMENT 2030 BOND", "Bond", "Government", "Sovereign"),
    ("GRF000000004", "DELOS BALANCED FUND", "MTF", "Balanced", None),
]
A, B, C, F = (a[0] for a in ASSETS)


def price(isin: str, d: pd.Timestamp) -> float:
    if isin == A:
        return 10.0 if d < TS("2018-04-01") else 12.0 if d < TS("2018-07-01") else 9.0
    return {B: 10.0, C: 100.0, F: 5.0}[isin]


def make_tables():
    ai = pd.DataFrame([{"ISIN": i, "assetName": n, "assetShortName": n[:6], "assetCategory": c, "assetSubCategory": s, "marketID": "XATH", "sector": sec, "industry": None,
                        "timestamp": TS("2018-01-02")} for i, n, c, s, sec in ASSETS])
    cp = pd.DataFrame([{"ISIN": i, "date": d, "closePrice": price(i, d)} for i, *_ in ASSETS for d in DAYS])
    rows, ci = [], []
    n_tx = [0]

    def add(cid, d, isin, side, units):
        n_tx[0] += 1
        rows.append({"customerID": cid, "ISIN": isin, "transactionID": n_tx[0], "transactionType": side, "date": TS(d), "totalValue": units * price(isin, TS(d)),
                     "units": float(units), "channel": "Internet Banking", "marketID": "XATH"})

    def customer(cid, ctype="Mass", risk="Balanced", cap="CAP_LT30K", qdate="2018-03-01", stamp="2018-01-01"):
        ci.append({"customerID": cid, "customerType": ctype, "riskLevel": risk, "investmentCapacity": cap, "lastQuestionnaireDate": qdate, "timestamp": TS(stamp)})

    def filler(cid, first, n_dates, sides=("Buy", "Sell"), step=5):
        for k in range(n_dates):
            add(cid, TS(first) + pd.Timedelta(days=step * k), F, sides[k % len(sides)], 10)

    # 手算的客戶：第一筆 2018-01-02、資料集最後一天 2018-12-31 → 切分日 2018-07-02
    customer("CUST_A")
    add("CUST_A", "2018-01-02", A, "Buy", 100)
    add("CUST_A", "2018-01-10", A, "Buy", 100)
    add("CUST_A", "2018-02-01", B, "Buy", 5555.5)  # 55,555 歐元
    add("CUST_A", "2018-02-15", C, "Buy", 123)  # 12,300 歐元（前半段哨兵：買了又全賣，不留在持倉）
    add("CUST_A", "2018-03-01", C, "Sell", 123)  # 價格 100 = 平均成本 100 → 平手
    add("CUST_A", "2018-04-10", A, "Sell", 50)  # 價 12，平均成本 10 → 賺
    add("CUST_A", "2018-05-02", A, "Buy", 50)  # 平均成本變 (1500 + 600) / 200 = 10.5
    add("CUST_A", "2018-06-01", A, "Sell", 20)  # 12 > 10.5 → 賺
    add("CUST_A", "2018-06-20", C, "Sell", 10)  # 資料裡沒有買進 → 成本未知
    for k in range(10):
        add("CUST_A", TS("2018-01-15") + pd.Timedelta(days=10 * k), F, "Buy", 10)  # 填充：湊足日數
    add("CUST_A", "2018-08-01", A, "Sell", 50)  # 價 9 < 10.5 → 賠
    add("CUST_A", "2018-08-01", B, "Buy", 7777.7)  # 77,777 歐元（後半段哨兵）
    add("CUST_A", "2018-09-03", C, "Buy", 30)  # 債券 3,000 歐元
    add("CUST_A", "2018-10-01", B, "Sell", 100)  # 價 10 = 平均成本 10 → 平手
    add("CUST_A", "2018-12-31", A, "Sell", 80)  # 賠
    # 其他：各種被排除或要選資料列的情況
    customer("X_PROF", ctype="Professional"); filler("X_PROF", "2018-01-05", 24)
    customer("X_PRED", risk="Predicted_Balanced"); filler("X_PRED", "2018-01-05", 24)
    customer("X_CAPNA", cap="Not_Available"); filler("X_CAPNA", "2018-01-05", 24)
    customer("X_FEW", ); filler("X_FEW", "2018-01-05", 15)
    customer("X_NOSELL"); filler("X_NOSELL", "2018-01-05", 24, sides=("Buy",))
    customer("X_FRONT2"); filler("X_FRONT2", "2018-01-05", 2, step=1); filler("X_FRONT2", "2018-09-01", 22)  # 前半段只有 2 個交易日
    customer("X_ROWS", risk="Balanced", cap="CAP_30K_80K", stamp="2018-03-01")  # 切分日（約 2018-07）以前有效的列
    customer("X_ROWS", risk="Aggressive", cap="CAP_GT300K", stamp="2018-10-01")  # 切分日之後才更新的列：不能用
    filler("X_ROWS", "2018-01-05", 24, step=10)
    customer("X_LATE", risk="Income", cap="CAP_80K_300K", stamp="2018-11-01")  # 只有切分日之後的列：用最早的一列
    filler("X_LATE", "2018-01-05", 24, step=10)
    return pd.DataFrame(ci), pd.DataFrame(rows), ai, cp


@pytest.fixture(scope="module")
def tables():
    return make_tables()


@pytest.fixture(scope="module")
def data(tables):
    return far.build_far(*tables)


def person(data, pid="CUST_A"):
    return next(p for p in data.people if p.pid == pid)


def all_texts(p, inferred=None):
    inferred = inferred or {f.id: (f.option_ids[0],) for f in SCHEMA.fields}
    out = {"A": far.render_infer2(SCHEMA, p)}
    for cond in ("N", "Q", "I", "H", "IQ", *[f"I-{g}" for g in SCHEMA.groups]):
        out[cond] = far.render_predict2(SCHEMA, p, cond, inferred if bp.needs_inferred(cond) else None)
    return {k: "\n".join([*rp.system, rp.user]) for k, rp in out.items()}


# ---- 合格篩選與切分 ---------------------------------------------------------------------------------


def test_split_date_is_calendar_midpoint():
    assert far.split_date(TS("2018-01-02"), TS("2018-12-31")) == TS("2018-07-02")
    assert far.split_date(TS("2018-01-01"), TS("2018-01-04")) == TS("2018-01-02")  # 3 天的一半捨去成 1 天


def test_eligibility_filter_and_funnel(tables):
    ci, tx, _, _ = tables
    elig, funnel = far.eligibility(ci, tx)
    assert set(elig.index) == {"CUST_A", "X_ROWS", "X_LATE"}
    assert funnel == {"customers_with_transactions": 9, "with_profile_row": 9, "type_mass_or_premium": 8, "labels_from_questionnaire": 6,
                      "enough_transactions_and_both_sides": 4,  # 扣掉 X_FEW、X_NOSELL；X_FRONT2 到這一步還在
                      "front_half_at_least_3_dates": 3}  # 再扣掉 X_FRONT2（前半段只有 2 個交易日）
    assert elig.loc["CUST_A", "split"] == TS("2018-07-02") and elig.loc["CUST_A", "front_weeks"] == 26 and elig.loc["CUST_A", "back_weeks"] == 26
    assert bool(elig.loc["CUST_A", "q_before_split"]) is True  # 問卷 2018-03-01 在切分日之前


def test_profile_row_valid_at_split_date(tables):
    ci, tx, _, _ = tables
    elig, _ = far.eligibility(ci, tx)
    assert (elig.loc["X_ROWS", "riskLevel"], elig.loc["X_ROWS", "investmentCapacity"]) == ("Balanced", "CAP_30K_80K")  # 不是之後更新的 Aggressive
    assert (elig.loc["X_LATE", "riskLevel"], elig.loc["X_LATE", "investmentCapacity"]) == ("Income", "CAP_80K_300K")  # 只有之後的列 → 最早的一列
    splits = pd.Series({"X_ROWS": TS("2018-07-01")})
    assert far.profile_rows(ci, splits).loc["X_ROWS", "riskLevel"] == "Balanced"
    assert far.profile_rows(ci, pd.Series({"X_ROWS": TS("2018-12-01")})).loc["X_ROWS", "riskLevel"] == "Aggressive"


def test_chronological_split_and_back_stats(data):
    p = person(data)
    assert p.step == "s2" and p.n_units == 363 - 181  # 後半段的日曆天數
    s = p.stats
    assert s["trade_days"] == 4 and s["buys"] == 2 and s["sells"] == 3
    assert s["stock_buy_share"] == pytest.approx(77777 / 80777)  # 7777.7 單位 × 10 的股票 ÷（股票 + 債券 3,000）
    assert s["size_band"] == 2.0  # 單金額 450、77,777、3,000、1,000、720 → 中位數 1,000 → 第 2 級（≥ 1,000）
    assert s["gain_share"] == 0.0  # 賣 A 兩次都賠；賣 B 平手不計
    f = p.front_stats
    assert f["gain_share"] == 1.0 and f["sells"] == 4  # 前半段 4 個賣單：平手（不計）、賺、賺、成本未知（不計）
    assert f["front_weeks"] == 26 and f["back_weeks"] == 26
    assert math.isnan(person(data, "X_ROWS").stats["gain_share"]) or 0 <= person(data, "X_ROWS").stats["gain_share"] <= 1


def test_average_cost_and_gain_reconstruction(tables):
    _, tx, _, _ = tables
    h = far.build_history(tx[tx["customerID"] == "CUST_A"], TS("2018-07-02"))
    sells = [o for o in h.orders if o.side == "Sell"]
    by_date = {(o.date.strftime("%m-%d"), o.isin): o for o in sells}
    a1 = by_date[("04-10", A)]
    assert a1.gain == 1 and a1.ret == pytest.approx(12 / 10 - 1)
    a2 = by_date[("06-01", A)]
    assert a2.gain == 1 and a2.ret == pytest.approx(12 / 10.5 - 1)  # 賣出不改平均；中間買進 50 股 @12 → 10.5
    c = by_date[("06-20", C)]
    assert c.gain is None and c.ret is None  # 資料裡沒有買進：成本未知
    assert by_date[("08-01", A)].gain == 0
    assert by_date[("10-01", B)].gain is None and by_date[("10-01", B)].ret == pytest.approx(0.0)  # 平手
    # 切分日結束時的持倉：A 180 單位、成本 10.5；B 5555.5、成本 10；基金 100 單位（填充 10 次 × 10）
    units = {k: v[0] for k, v in h.snapshot.items()}
    assert units[A] == pytest.approx(180) and h.snapshot[A][1] == pytest.approx(10.5) and units[B] == pytest.approx(5555.5)
    assert C not in h.snapshot


def test_same_day_sell_uses_start_of_day_cost():
    rows = [("2018-01-02", "X", "Buy", 100, 10.0), ("2018-02-01", "X", "Buy", 100, 30.0), ("2018-02-01", "X", "Sell", 10, 20.0)]
    txc = pd.DataFrame([{"date": TS(d), "ISIN": i, "transactionType": s, "totalValue": u * p, "units": float(u), "channel": "Branch", "transactionID": k}
                        for k, (d, i, s, u, p) in enumerate(rows)])
    h = far.build_history(txc, TS("2018-12-31"))
    sell = next(o for o in h.orders if o.side == "Sell")
    assert sell.ret == pytest.approx(20 / 10 - 1)  # 同一天先賣：用日初的平均成本 10，不是買進後的 20


# ---- 遮蔽與不洩漏 ----------------------------------------------------------------------------------


def test_masking_no_isin_names_or_dates(data, tables):
    names = [a[1] for a in ASSETS] + [a[0] for a in ASSETS]
    iso = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}\d\b")
    date = re.compile(r"\b(19|20)\d\d-\d\d-\d\d\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* 20\d\d\b|\b20[12]\d\b")
    for p in data.people:
        for cond, text in all_texts(p).items():
            assert not iso.search(text) and not date.search(text), (p.pid, cond)
            assert not [n for n in names if n in text], (p.pid, cond)
    t = all_texts(person(data))["H"]
    assert re.search(r"BUY S\d{3} \[stock, Technology\] 1,000 EUR \(internet\)", t) and "Week 1, day 1:" in t
    assert re.search(r"B\d{3} \[bond, Sovereign\]", all_texts(person(data))["I"]) is None  # 後半段的債券買單沒有在 prompt 裡


def test_no_back_half_in_any_prompt_and_front_only_in_A_and_H(data):
    p = person(data)
    for cond, text in all_texts(p).items():
        assert SENT_BACK not in text, cond  # 後半段的買單金額從不出現
        assert not re.search(r"Week (2[7-9]|[3-9]\d), day", text), cond
        assert (SENT_FRONT in text) == (cond in ("A", "H")), cond  # 前半段的訂單只有 A 與 H 看得到
        assert ("Week 1, day 1:" in text) == (cond in ("A", "H")), cond
        if cond != "A":
            assert "# The second part" in text and "Positions at the start of the second part" in text  # B 的行情與起始持倉每個條件都有
    t = all_texts(p)["N"]
    assert "The second part is 26 weeks long" in t and t.count("| Week | Index | Weekly return |") == 1
    assert "Stocks: 2 positions, cost 57,445 EUR, market value 57,175 EUR (-0.5% vs cost)" in t
    # 賣單的報酬用客戶自己的買進重建
    assert "SELL" in all_texts(p)["A"] and "+20% vs average cost" in all_texts(p)["A"]


def test_infer_prompt_has_no_forbidden_words_and_questionnaire_is_complete(data):
    text = all_texts(person(data))["A"].lower()
    assert not [w for w in far.FORBIDDEN_IN_INFER2 if w in text]
    for f in SCHEMA.fields:
        assert f'question "{f.id}"' in text
    assert "## demographics" in text and "## how the bank classifies the customer" in text


def test_conditions_profile_fields(data):
    p = person(data)
    assert set(p.q_fields) == {"customer_type", "risk_level", "investment_capacity"}
    assert p.truth["risk_level"].value == ("balanced",) and p.truth["investment_capacity"].value == ("lt_30k",) and p.truth["customer_type"].value == ("mass",)
    inferred = {f.id: (f.option_ids[0],) for f in SCHEMA.fields}
    assert len(bp.profile_answers("I", p, inferred, SCHEMA)) == 28
    for g in SCHEMA.groups:
        out = bp.profile_answers(f"I-{g}", p, inferred, SCHEMA)
        assert not {f.id for f in SCHEMA.group_fields(g)} & set(out)
    assert set(bp.profile_answers("IQ", p, inferred, SCHEMA)) == set(p.q_fields)
    assert far.render_predict2(SCHEMA, p, "Q").user.count("\n- ") >= 3


def test_front_record_cap_summarizes_older_orders():
    first = TS("2018-01-01")
    orders = [far.Order(first + pd.Timedelta(days=k), A, "Buy", 100.0 + k, 10.0, "internet") for k in range(200)]
    assets = far.Assets({A: "Stock"}, {A: "S001"}, {A: "stock, Technology"})
    text = far.front_orders_text(orders, first, assets, max_orders=150)
    assert text.startswith("Earlier activity, not listed one by one: 50 orders on 50 days")
    assert text.count("BUY S001") == 150 and "Week 1, day 1:" not in text and "day 200:" in text
    assert "Earlier activity" not in far.front_orders_text(orders[:100], first, assets, max_orders=150)


def test_asset_codes_are_stable_and_masked(tables):
    assets = far.build_assets(tables[2])
    assert assets.code[A].startswith("S") and assets.code[C].startswith("B") and assets.code[F].startswith("F")
    assert assets.desc[A] == "stock, Technology" and assets.desc[C] == "bond, Sovereign" and assets.desc[F] == "fund, Balanced"
    assert far.build_assets(tables[2]).code == assets.code  # 決定性
    assert len(set(assets.code.values())) == len(assets.code)


# ---- MiFID 問卷與欄位 -------------------------------------------------------------------------------


MINI = """

Demographics

\t1. What age group do you belong to?
\t\ta. Younger than 35 years old
\t\tb. Between 36 and 50

\t2. Gender:
\t\ta. Woman
\t\tb. Man

Investment Knowledge and Experience

\t6. A question
\tthat wraps onto a second line?
\t\ta. First
\t  \tb. Second
\t\tc. Third option
\t\twhose text wraps
"""


def test_parse_questionnaire_handles_wrapping():
    secs = far.parse_questionnaire(MINI)
    assert [s["title"] for s in secs] == ["Demographics", "Investment Knowledge and Experience"]
    q6 = secs[1]["questions"][0]
    assert q6["no"] == 6 and q6["text"] == "A question that wraps onto a second line?"
    assert [o[0] for o in q6["options"]] == ["a", "b", "c"] and q6["options"][2][1] == "Third option whose text wraps"
    with pytest.raises(ValueError):
        far.parse_questionnaire("1. A question before any section\n")


def test_committed_mifid_yaml_is_valid_and_matches_raw_file():
    assert len(SCHEMA.fields) == 28 and SCHEMA.groups == ("demographics", "knowledge", "finance", "risk", "objectives", "kyc")
    assert [len(SCHEMA.group_fields(g)) for g in SCHEMA.groups] == [5, 3, 7, 7, 3, 3]
    assert [f.id for f in SCHEMA.fields[:3]] == ["q01", "q02", "q03"] and not any(f.is_multi for f in SCHEMA.fields)
    assert SCHEMA.field("risk_level").option_ids == ("conservative", "income", "balanced", "aggressive") and SCHEMA.field("risk_level").ordinal
    assert SCHEMA.field("q20").option_ids == ("a", "b", "c", "d")
    raw = far.RAW_DIR / far.QUESTIONNAIRE
    if not raw.exists():
        pytest.skip("沒有 FAR-Trans 原始檔（data/raw 不進 git）")
    built = far.build_mifid_yaml(far.parse_questionnaire(raw.read_text(encoding="utf-8-sig")))
    committed = yaml.safe_load(far.MIFID_PATH.read_text(encoding="utf-8"))
    assert built == committed


def test_output_schema_for_mifid_is_plain():
    sch = bp.infer_output_schema(SCHEMA)
    # 28 欄太多，用扁平清單格式（巢狀物件會被 API 判為 grammar 太大）
    assert set(sch["properties"]) == {"answers"} and set(sch["properties"]["answers"]["items"]["properties"]) == {"id", "answer", "confidence"}
    ok = json.dumps({"answers": [{"id": f.id, "answer": [f.option_ids[0]], "confidence": "medium"} for f in SCHEMA.fields]})
    parsed = bp.parse_profile(ok, SCHEMA)
    assert len(parsed["answers"]) == len(SCHEMA.fields) and not parsed["invalid_fields"]
    bad = json.dumps({"answers": [{"id": "q01", "answer": ["zz"], "confidence": "medium"}, {"id": "q02", "answer": ["a", "b"], "confidence": "x"}]})
    pb = bp.parse_profile(bad, SCHEMA)
    assert "q01" in pb["invalid_fields"] and "q02" in pb["invalid_fields"]
    text = json.dumps([sch, bp.predict_output_schema(far.STATS2)])
    assert not any(k in text for k in ("maxItems", "minItems", "minimum", "maximum"))
    assert set(bp.predict_output_schema(far.STATS2)["properties"]) == set(far.STATS2)


def test_forecast_bounds_for_step2(data):
    p = person(data)
    b = far.far_bounds(p)
    assert b["trade_days"] == (0.0, 182.0) and b["size_band"] == (0.0, 4.0) and b["buys"][1] == 20000.0
    ok = {s: {"point": 1.0, "low": 0.5, "high": 2.0} for s in far.STATS2}
    out, rep = bp.parse_forecast(json.dumps(ok), b, far.STATS2)
    assert set(out) == set(far.STATS2) and rep == 2  # stock_buy_share、gain_share 的 high = 2.0 超過 1 → 各截尾一次
    assert bp.parse_forecast(json.dumps({s: v for s, v in ok.items() if s != "size_band"}), b, far.STATS2)[0].keys() == set(far.STATS2) - {"size_band"}


# ---- 抽樣 ------------------------------------------------------------------------------------------


def _fake_people(sizes: dict[str, int]):
    return [SimpleNamespace(group=g, pid=f"{g}-{k}") for g, n in sizes.items() for k in range(n)]


def test_stratified_sample_allocation():
    people = _fake_people({"a": 100, "b": 100, "c": 5, "d": 2})
    sel = far.stratified_sample(people, 60)
    by = {g: sum(people[i].group == g for i in sel) for g in "abcd"}
    assert len(sel) == 60 and by["c"] == 5 and by["d"] == 2 and by["a"] + by["b"] == 53 and abs(by["a"] - by["b"]) <= 1  # 小層全取，剩下的平均分（餘 1 人隨機給一層）
    assert sel == sorted(sel) and far.stratified_sample(people, 60) == sel  # 固定種子
    assert far.stratified_sample(people, 60, seed=1) != sel
    assert len(far.stratified_sample(people, 1000)) == 207  # 不夠就全取
    small = far.stratified_sample(people, 3)
    assert len(small) == 3 and len({people[i].group for i in small}) == 3  # 不夠每層一人：隨機挑層


# ---- dry-run、--run、離線 -------------------------------------------------------------------------


def make_big(n=70, seed=0):
    """合成的 n 位合格客戶（供離線分析與端到端測試）：KYC 與交易次數有一點關係。"""
    rng = np.random.default_rng(seed)
    ci, rows = [], []
    k = 0
    for i in range(n):
        premium = rng.random() < 0.5
        cid = f"C{i:03d}"
        ci.append({"customerID": cid, "customerType": "Premium" if premium else "Mass", "riskLevel": rng.choice(["Conservative", "Income", "Balanced", "Aggressive"]),
                   "investmentCapacity": rng.choice(["CAP_LT30K", "CAP_30K_80K", "CAP_80K_300K", "CAP_GT300K"]), "lastQuestionnaireDate": "2018-03-01", "timestamp": TS("2018-01-01")})
        first = TS("2018-01-02") + pd.Timedelta(days=int(rng.integers(0, 60)))
        n_dates = int(rng.integers(22, 45)) + (10 if premium else 0)
        days = sorted(rng.choice(np.arange(0, 360 - 60), n_dates, replace=False))
        for j, d in enumerate(days):
            k += 1
            isin = [A, B, C, F][int(rng.integers(0, 4))]
            side = "Buy" if (j % 2 == 0 or rng.random() < 0.3) else "Sell"
            date = first + pd.Timedelta(days=int(d))
            units = float(rng.integers(5, 60))
            rows.append({"customerID": cid, "ISIN": isin, "transactionID": k, "transactionType": side, "date": date, "totalValue": units * price(isin, date), "units": units,
                         "channel": "Branch", "marketID": "XATH"})
    t = make_tables()
    rows.append({"customerID": "C000", "ISIN": F, "transactionID": 10**6, "transactionType": "Buy", "date": TS("2018-12-31"), "totalValue": 50.0, "units": 10.0, "channel": "Branch", "marketID": "XATH"})
    return far.build_far(pd.DataFrame(ci), pd.DataFrame(rows), t[2], t[3])


@pytest.fixture(scope="module")
def big():
    return make_big()


def test_dry_run_counts_use_the_stratified_sample(big):
    conds = far.DEFAULT_CONDITIONS2.split(",")
    sub = far.stratified_sample(big.people, 20)
    plan = bp.dry_run_plan(big.people, SCHEMA, conds, samples=2, subset=sub, task=far.TASK2)
    assert plan["calls"]["A"] == 40 and plan["calls"]["B"] == 20 * 2 * 9 and plan["total"]["calls"] == 400
    assert 0 < plan["total"]["cost_low"] < plan["total"]["cost_mid"] < plan["total"]["cost_high"]
    assert plan["A"]["system_tokens"] >= 512 and plan["B"]["system_tokens"] >= 512
    assert far.OUT_TOKENS2["mid"] == 932 and far.PILOT["calls"] == 80
    # 預設 500 位 → 10,000 次：9 個條件、每個 2 次抽樣
    assert 500 * 2 + 500 * 2 * 9 == 10_000 and far.SAMPLE_SIZE == 500


def test_cli_dry_run_step2(big, monkeypatch, capsys):
    monkeypatch.setattr(far, "load_far", lambda raw_dir=None: big)
    assert bp.main(["--step", "2", "--dry-run", "--limit", "10"]) == 0
    out = capsys.readouterr().out
    assert "合格 70 位，抽樣 10 位" in out and "A（推論 MiFID 問卷）：20 次呼叫" in out and "B（預測後半段）：180 次呼叫" in out and "合計：200 次呼叫" in out


def test_step_all_still_means_steps_0_and_1_only():
    args = bp.parse_args([])
    assert args.step == "all" and not args.offline
    with pytest.raises(SystemExit):
        bp.main(["--step", "1", "--offline"])


class FakeLLM:
    def __init__(self):
        self.calls, self.keys, self.user = [], [], {}

    def __call__(self, items, **kw):
        self.calls.append(kw)
        out = {}
        for key, (system, user) in items.items():
            self.keys.append(key)
            self.user[key] = user
            props = kw["output_schema"]["properties"]
            if "answers" in props:
                d = {"answers": [{"id": f.id, "answer": [f.option_ids[0]], "confidence": "medium"} for f in SCHEMA.fields]}
            else:
                d = {s: {"point": 0.5, "low": 0.1, "high": 0.9} for s in props}
            out[key] = SimpleNamespace(text=json.dumps(d), stop_reason="end_turn", input_tokens=100, output_tokens=50, cache_read_tokens=0, cache_write_tokens=0)
        return out


def test_run_with_fake_complete_many_step2(big, tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "OUTPUTS", tmp_path / "outputs")
    args = bp.parse_args(["--reps", "100", "--samples", "2"])
    conds = far.DEFAULT_CONDITIONS2.split(",")
    sub = far.stratified_sample(big.people, 6)
    fake = FakeLLM()
    res = bp.run_step("2", big.people, sub, SCHEMA, conds, args, complete_fn=fake, live=True, task=far.TASK2)
    assert len(fake.keys) == 6 * 2 + 6 * 2 * 9 and len(fake.calls) == 3
    for kw in fake.calls:
        assert kw["model"] == "claude-haiku-5-5" and kw["settings"].anthropic_effort == "high" and kw["max_tokens"] == 16000 and "batch_state" in kw
    assert (tmp_path / "outputs" / "claude-haiku-5-5_e-high" / "s2" / "predict.jsonl").exists()
    pid = big.people[sub[0]].pid
    # I 的 B 看到 A 的輪廓（第一個選項 a）；I−risk 沒有風險區段的題目
    assert "What age group do you belong to?: Younger than 35 years old" in fake.user[f"B_{pid}_I_0"]
    assert "appetite" in fake.user[f"B_{pid}_I_0"] and "appetite" not in fake.user[f"B_{pid}_I-risk_0"]
    assert "Information about this customer" in fake.user[f"B_{pid}_Q_0"] and "age group" not in fake.user[f"B_{pid}_Q_0"].lower()
    assert res["step"] == 2 and res["scored_people"] == 6 and set(res["methods"]) >= {"pop", "lin", "N", "Q", "I", "H"}
    assert set(res["normalizer_range"]) == set(far.STATS2) and res["normalizer_range"]["stock_buy_share"] >= 0.1  # 下限
    assert set(res["recovery"]) == {"customer_type", "risk_level", "investment_capacity"}
    # 評分只算抽到的人：缺漏的格子數 = 抽到的人 × 統計量，不含其他 64 位
    assert res["methods"]["N"]["replaced"]["cells"] == 6 * 6
    path = tmp_path / "out" / "behavior_profile_step2.json"
    bp.write_json(path, res)
    assert json.loads(path.read_text(encoding="utf-8"))["step"] == 2
    again = FakeLLM()
    bp.run_step("2", big.people, sub, SCHEMA, conds, args, complete_fn=again, live=True, task=far.TASK2)
    assert again.calls == []  # 續跑：不再呼叫


def test_offline_analysis_runs_and_is_json_safe(big, tmp_path, monkeypatch, capsys):
    res = far.offline_analysis(big, SCHEMA, reps=100)
    assert res["people"] == len(big.people) == 70 and set(res["all_customers"]["methods"]) == {"pop", "len", "kyc", "cell", "front", "front_kyc"}
    assert set(res["criteria"]) == {"O1_kyc_beats_len", "O2_cell_beats_pop", "O3_front_beats_len", "O4_kyc_adds_to_front"}
    assert set(res["spearman_with_stats"]) == {"risk_level", "investment_capacity", "premium"}
    assert res["scale_floor"]["stock_buy_share"] == 0.1 and "scale_without_floor_sensitivity" in res
    for name, m in res["all_customers"]["methods"].items():
        assert 0 <= m["coverage_80"]["value"] <= 1 and m["interval_score"]["lo"] <= m["interval_score"]["value"] <= m["interval_score"]["hi"]
    bp.write_json(tmp_path / "o.json", res)
    # 從 CLI：--offline 寫到 --out-dir，不碰 docs/experiments
    monkeypatch.setattr(far, "load_far", lambda raw_dir=None: big)
    assert bp.main(["--step", "2", "--offline", "--reps", "100", "--out-dir", str(tmp_path / "docs")]) == 0
    assert (tmp_path / "docs" / "behavior_profile_step2_offline.json").exists()
    assert "步驟 2 離線" in capsys.readouterr().out


def test_kyc_matrix_and_cell_baseline(big):
    K, names = far.kyc_matrix(big.people, SCHEMA)
    assert K.shape == (70, len(names)) and names[:3] == ["premium", "risk", "capacity"] and K[:, 1].max() <= 3
    Y = np.arange(40, dtype=float)[:, None]
    B = np.tile(np.array([[0.0, 100.0]]), (40, 1, 1))
    cells = ["x"] * 20 + ["y"] * 20
    pop = bp.pop_baseline(Y, B)
    P, L, U = far.cell_baseline(Y, cells, B, pop, min_n=10)
    assert P[0, 0] == pytest.approx(np.median(np.arange(1, 20))) and P[39, 0] == pytest.approx(np.median(np.arange(20, 39)))  # 同格其他人
    P2, _, _ = far.cell_baseline(Y, cells, B, pop, min_n=30)
    assert (P2 == pop[0]).all()  # 格子太小 → 用 pop


def test_scales_floor_and_robust():
    Y = np.array([[1.0, 0.0]] * 8 + [[1000.0, 1.0]] * 2)
    assert bp.scales(Y)[0] == 999.0 and bp.scales(Y, robust=True)[0] == pytest.approx(np.percentile(Y[:, 0], 90) - np.percentile(Y[:, 0], 10))
    Z = np.column_stack([np.where(np.arange(100) < 99, 1.0, 0.99)])
    assert bp.scales(Z, robust=True, floors=[0.1])[0] == 0.1 and bp.scales(Z, robust=True)[0] > 0 and bp.scales(Z, robust=True)[0] < 0.1
