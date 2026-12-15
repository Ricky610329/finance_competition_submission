"""scripts/experiments/info_ladder.py（資訊梯子，docs/info-ladder.md）的測試。全部用合成資料：不讀真實資料、不依賴 outputs/、不打網路、不花錢。
涵蓋：抽樣規則（資格、每人每年 20 個、有交易最多 12 個、權重、可重現）、日曆（目標週整週在滾動季裡、沒有 2022）、交易習慣摘要、
每一階的提示只含該階允許的區塊、不看未來、提示不依賴實際結果、輸出剖析（含 p_trade）、快取與花費、總分與 G 的算法（手算）、
以客戶為單位的配對重抽、校準只用開發期、判定規則、驗收期的保護、合成資料的整條流程。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_agent as fa  # noqa: E402
import far_agent_export as fx  # noqa: E402
import info_ladder as il  # noqa: E402

ISIN_RE = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}\d\b")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b|(?<![\d,.])(19|20)\d{2}(?![\d,])")


def make_cfgs(final: bool = False) -> dict:
    """測試用的設定：由登錄的 RUNG_BLOCKS 建（不讀 configs/info_ladder.yaml，之後新增一輪設定或把某個設定定稿都不會影響測試）。"""
    return {f"r{r}_v1": il.RungConfig(name=f"r{r}_v1", rung=r, template="info_ladder/forecast_v1", effort="high", max_tokens=16000, blocks=il.RUNG_BLOCKS[r], final=final) for r in range(6)}


def write_cfg_file(path: Path, final: bool) -> Path:
    import yaml

    doc = {"configs": {n: {"rung": c.rung, "template": c.template, "effort": c.effort, "max_tokens": c.max_tokens, "blocks": list(c.blocks), "final": final} for n, c in make_cfgs().items()}}
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


CFG = make_cfgs()


# ---------------------------------------------------------------------------------------------
# 日曆與抽樣
# ---------------------------------------------------------------------------------------------


def test_eligible_target_weeks_are_whole_weeks_inside_a_rolling_quarter():
    for year in (2020, 2021):
        ws = il.eligible_origin_weeks(year)
        assert len(ws) == 48
        for w in ws:
            s, e = il.target_span(w)
            assert (s.year, s.quarter) == (e.year, e.quarter) and s.year == year
            assert e <= il.LAST_ALLOWED
            assert il.target_fold(w) in il.FOLDS
    # 跨年（2019-12-30 到 2020-01-05）、跨季（2020-03-30 到 04-05）、2021 年底（2021-12-27 到 2022-01-02）的週都不能抽
    for start in ("2019-12-30", "2020-03-30", "2021-12-27", "2022-01-03"):
        w = (pd.Timestamp(start) - il.PANEL_START).days // 7 - 1
        assert il.target_span(w)[0] == pd.Timestamp(start)
        assert il.target_fold(w) is None
    assert il.eligible_origin_weeks(2022) == [] and il.eligible_origin_weeks(2019) == []


def make_panel(spec: dict[int, dict], last_week: int = 110):
    """spec[cid] = {"cluster", "risk" (0..3 或 None), "pred", "trade_weeks"(集合), "holds"}。"""
    rows, pos = [], []
    for cid, s in spec.items():
        for w in range(0, last_week + 1):
            rows.append({"cid": cid, "cluster": s.get("cluster", cid), "week": w, "n_tx_1w": 1.0 if w in s.get("trade_weeks", ()) else 0.0, "y_trade": int(w + 1 in s.get("trade_weeks", ())),
                         "kyc_risk": float(s["risk"]) if s.get("risk") is not None else np.nan, "kyc_risk_pred": float(s.get("pred", 0)), "kyc_risk_na": float(s.get("risk") is None),
                         "kyc_clean": float(s.get("clean", 1)), "kyc_fallback": float(s.get("fallback", 0))})
        if s.get("holds", True):
            pos.append({"cid": cid, "week": 103, "units": 5.0, "price": 10.0})
    return pd.DataFrame(rows), pd.DataFrame(pos)


W2019 = il.weeks_within("2019-01-01", "2019-12-31")


def test_eligibility_rules_per_group_use_only_data_before_2020():
    spec = {
        1: {"risk": 0, "trade_weeks": set(W2019[:8])},  # 第 1 群，剛好 8 週
        2: {"risk": 0, "trade_weeks": set(W2019[:7])},  # 7 週：不合格
        3: {"risk": 0, "trade_weeks": set(W2019[:9]), "cluster": 99},  # DH
        4: {"risk": 0, "trade_weeks": set(W2019[:9]), "pred": 1},  # 演算法推估的等級：不合格
        5: {"risk": 0, "trade_weeks": set(W2019[:9]), "holds": False},  # 2019 年底沒有持股
        6: {"risk": 1, "trade_weeks": set(W2019[:10])},  # 第 2 群
        7: {"risk": 3, "trade_weeks": {5, 60}},  # 第 5 群（2018 到 2019 年 2 週）
        8: {"risk": None, "trade_weeks": set()},  # 沒有真實填答的等級：不合格
        9: {"risk": 2, "trade_weeks": {5, 60, 70}},  # 3 週：不是第 5 群，也不到 8 週
        10: {"risk": 0, "trade_weeks": set(W2019[:8]) | set(range(105, 110)), "clean": 0},  # 標籤來自較晚的列（kyc_clean = 0）：不合格
    }
    panel, pos = make_panel(spec)
    s = il.summarise_customers(panel, pos, dh_clusters={99})
    el = il.eligible_by_group(s)
    assert el[1].tolist() == [1] and el[2].tolist() == [6] and el[3].tolist() == [] and el[4].tolist() == [] and el[5].tolist() == [7]
    # 資格只看 2019 年底以前：改掉 2020 年之後的行為，資格不變
    spec2 = {k: {**v, "trade_weeks": set(v["trade_weeks"]) | set(range(105, 111))} for k, v in spec.items()}
    panel2, pos2 = make_panel(spec2)
    s2 = il.summarise_customers(panel2, pos2, dh_clusters={99})
    assert {g: v.tolist() for g, v in il.eligible_by_group(s2).items()} == {g: v.tolist() for g, v in el.items()}


def test_kyc_rule_variants_differ_only_for_labels_without_a_questionnaire_date():
    spec = {1: {"risk": 0, "trade_weeks": set(W2019[:8])},  # 兩種定義都合格
            2: {"risk": 0, "trade_weeks": set(W2019[:8]), "clean": 0},  # 只差問卷日期（kyc_clean = 0、沒有 fallback）：clean 排除、no_fallback 收
            3: {"risk": 0, "trade_weeks": set(W2019[:8]), "clean": 0, "fallback": 1}}  # 標籤來自較晚的列：兩種都排除
    panel, pos = make_panel(spec)
    assert il.eligible_by_group(il.summarise_customers(panel, pos, set()))[1].tolist() == [1]
    assert il.eligible_by_group(il.summarise_customers(panel, pos, set(), "no_fallback"))[1].tolist() == [1, 2]
    with pytest.raises(ValueError):
        il.summarise_customers(panel, pos, set(), "x")


def fake_eligible(n: int = 12):
    return {g: np.arange(g * 100, g * 100 + n) for g in il.GROUPS}


def test_draw_persons_five_per_group_unique_clusters_and_reproducible():
    el = fake_eligible()
    cluster = lambda c: c // 2  # 相鄰兩人同一個關聯戶群  # noqa: E731
    a = il.draw_persons(el, cluster)
    assert len(a) == 25 and [p["pid"] for p in a[:5]] == ["A01", "A02", "A03", "A04", "A05"] and a[-1]["pid"] == "E05"
    assert len({p["cluster"] for p in a}) == 25  # 全部 25 位裡，同一個關聯戶群最多一位
    assert [p["group"] for p in a] == sorted(p["group"] for p in a)
    assert a == il.draw_persons(el, cluster)
    assert a != il.draw_persons(el, cluster, seed=1)
    # 輸入次序不影響
    assert a == il.draw_persons({g: v[::-1] for g, v in el.items()}, cluster)
    with pytest.raises(ValueError):
        il.draw_persons({**el, 1: np.arange(100, 103)}, cluster)


def test_draw_person_year_rules():
    rng = lambda: np.random.default_rng(3)  # noqa: E731
    T, N = list(range(0, 30)), list(range(100, 120))
    d = il.draw_person_year(T, N, rng())
    assert len(d) == 20 and sum(x["trade"] for x in d) == 12 and all(x["week"] in T for x in d if x["trade"]) and all(x["week"] in N for x in d if not x["trade"])
    assert {x["pi"] for x in d if x["trade"]} == {12 / 30} and {x["pi"] for x in d if not x["trade"]} == {8 / 20}
    d = il.draw_person_year(T[:5], N, rng())  # 有交易的不到 12 個：全取
    assert sorted(x["week"] for x in d if x["trade"]) == T[:5] and len(d) == 20 and {x["pi"] for x in d if x["trade"]} == {1.0}
    d = il.draw_person_year([], N, rng())
    assert len(d) == 20 and not any(x["trade"] for x in d)
    d = il.draw_person_year(T, N[:3], rng())  # 沒交易的週不夠補滿：全取，不重複
    assert len(d) == 15 and len({x["week"] for x in d}) == 15
    # 輸入次序不影響、種子可重現
    assert il.draw_person_year(T[::-1], N[::-1], rng()) == il.draw_person_year(T, N, rng())
    assert il.draw_person_year(T, N, np.random.default_rng(4)) != il.draw_person_year(T, N, rng())


def test_weights_are_inverse_probability_normalised_within_customer_year():
    pts = [{"pid": "A01", "year": 2020, "pi": 0.5, "trade": 1}] * 12 + [{"pid": "A01", "year": 2020, "pi": 0.4, "trade": 0}] * 8 + [{"pid": "A01", "year": 2021, "pi": 1.0, "trade": 1}] * 3
    pts = [dict(p) for p in pts]
    il.normalised_weights(pts)
    tot = 12 * 2.0 + 8 * 2.5
    assert pts[0]["weight"] == pytest.approx(2.0 / tot) and pts[-4]["weight"] == pytest.approx(2.5 / tot)
    assert sum(p["weight"] for p in pts if p["year"] == 2020) == pytest.approx(1.0) and sum(p["weight"] for p in pts if p["year"] == 2021) == pytest.approx(1.0)


def synthetic_sample(n_per_group=2):
    persons = [{"pid": f"{il.GROUP_LETTER[g]}{i + 1:02d}", "cid": 1000 * g + i, "cluster": 1000 * g + i, "group": g} for g in il.GROUPS for i in range(n_per_group)]
    rng = np.random.default_rng(0)
    flags = {p["cid"]: {w: int(rng.random() < (0.05 if p["group"] == 5 else 0.5)) for y in (2020, 2021) for w in il.eligible_origin_weeks(y)} for p in persons}
    return il.make_sample(persons, flags), flags


def test_make_sample_quota_quarters_hash_and_tamper_detection():
    doc, flags = synthetic_sample()
    df = pd.DataFrame(doc["points"])
    assert (df.groupby(["pid", "year"]).size() == 20).all() and (df.groupby(["pid", "year"])["trade"].sum() <= 12).all()
    assert df["quarter"].notna().all() and set(df["quarter"]) <= set(il.FOLDS) and df["year"].isin([2020, 2021]).all()
    assert (df.groupby(["pid", "year"])["weight"].sum().round(12) == 1.0).all()
    assert (df.apply(lambda r: flags[r["cid"]][r["week"]] == r["trade"], axis=1)).all()  # 有沒有交易 = 面板的 y_trade
    assert df[df["period"] == "dev"]["year"].eq(2020).all() and df[df["period"] == "exam"]["year"].eq(2021).all()
    il.verify_sample(doc)
    doc2, _ = synthetic_sample()
    assert doc2["sha256"] == doc["sha256"]  # 再執行一次得到相同的結果
    bad = json.loads(json.dumps(doc))
    bad["points"][0]["week"] += 1
    with pytest.raises(AssertionError):
        il.verify_sample(bad)
    s = il.sample_summary(doc)
    assert "cid" not in json.dumps(s) and s["points_by_year"]["2020"]["trade"] + s["points_by_year"]["2020"]["no_trade"] == 200


# ---------------------------------------------------------------------------------------------
# 習慣摘要與「不看未來」
# ---------------------------------------------------------------------------------------------


def L(week, side, asset, cat, eur):
    return {"week": week, "side": side, "asset": asset, "cat": cat, "eur": eur}


def test_habit_summary_hand_computed_and_ignores_future():
    lines = [L(20, "BUY", 1, "stock", 100.0), L(18, "SELL", 1, "stock", 50.0), L(17, "BUY", 2, "fund", 300.0), L(10, "BUY", 1, "stock", 200.0), L(3, "BUY", 3, "bond", 400.0)]
    h = il.habit_summary(lines, 20)
    assert (h["act_4w"], h["act_13w"], h["act_52w"], h["weeks_since_last"], h["n_lines"]) == (3, 4, 5, 0, 5)
    assert h["buy_share"] == pytest.approx(0.8) and h["median_eur"] == 200.0
    assert h["mix"] == {"stock": 0.5, "fund": 0.25, "bond": 0.25}
    assert h["repeat_buy_share"] == pytest.approx(0.25)  # 第 20 週買的資產 1，第 10 週已經買過
    future = lines + [L(21, "BUY", 9, "stock", 9999.0), L(40, "SELL", 1, "stock", 1.0)]
    assert il.habit_summary(future, 20) == h
    e = il.habit_summary([], 20)
    assert e["weeks_since_last"] is None and e["buy_share"] is None and e["mix"] is None and e["median_eur"] is None and e["repeat_buy_share"] is None
    assert il.habit_summary([L(5, "SELL", 1, "stock", 10.0)], 20)["mix"] is None
    # 同一週買兩次同一檔（或不同檔）不算「更早」
    same = il.habit_summary([L(5, "BUY", 1, "stock", 10.0), L(5, "BUY", 2, "stock", 10.0), L(7, "BUY", 2, "stock", 10.0)], 20)
    assert same["repeat_buy_share"] == pytest.approx(1 / 3)


def make_book(variant: str = "base"):
    cid = [0, 0, 0, 0, 0, 1]
    week = [0, 3, 5, 9, 12, 4]
    isin = [1, 2, 1, 2, 3, 3]
    side = [1, 1, 0, 1, 1, 1]
    eur = [100.0, 200.0, 50.0, 300.0, 400.0, 10.0]
    is_open = [True, False, False, False, False, False]
    if variant == "future_changed":  # 第 t = 20 週之後的訂單：新增、改方向、改金額
        cid += [0, 0, 0]
        week += [21, 25, 40]
        isin += [2, 3, 1]
        side += [0, 1, 1]
        eur += [7777.0, 8888.0, 9999.0]
        is_open += [False, False, False]
    elif variant == "future_extra_buy_same_asset":
        cid += [0]
        week += [30]
        isin += [1]
        side += [1]
        eur += [1.0]
        is_open += [False]
    return fx.OrderBook(np.array(cid), np.array(week), np.array(isin), np.array(side, np.int8), np.array(eur), np.array(is_open))


def row_with_book(book, t=20):
    rng = np.random.default_rng(1)
    pt = {"id": 0, "trade": 1, "pid": "A01", "quarter": "2020Q1"}
    row = il.synthetic_row(rng, pt, 4)
    row.update({"trade": 1, "weight": 0.05, "pid": "A01", "week": 100, "period": "dev"})
    row["meta"] = {"bins_eur": [598, 1403, 2972, 7300], "L0": {"S1": 0.05, "S2": [0.45, 0.4, 0.15], "S3": {"q": 0.1, "shares": [0.5, 0.1, 0.4]}, "S4": [0.2] * 5, "S5": {"q": 0.02}, "S6": [0.3, 0.1, 0.6]}, "asset_desc": {c: "stock, Energy" for c in il.SYN_CANDS}}
    codes = ["S000", "S001", "B002", "F003"]
    row["ctx"].update(il.ladder_ctx_from_book(book, 0, t, codes, ["x"] * 4, np.array([0, 0, 2, 1])))
    return row


def test_prompt_does_not_see_orders_after_week_t_at_any_rung():
    base = row_with_book(make_book())
    for variant in ("future_changed", "future_extra_buy_same_asset"):
        other = row_with_book(make_book(variant))
        assert other["ctx"] == base["ctx"]
        for cfg in CFG.values():
            assert il.render_point(other, cfg)[0].prompt_hash == il.render_point(base, cfg)[0].prompt_hash
    assert base["ctx"]["habits"]["n_lines"] == 4  # 期初載入（is_open）不算


def test_prompt_does_not_depend_on_the_outcome_or_on_the_reference_rule():
    row = row_with_book(make_book())
    other = json.loads(json.dumps(row))
    other["truth"] = {"S2": "both", "S3": "S001", "S4": 4, "S5": "OTHER_SELL", "S6": None}
    other["trade"] = 1 - row["trade"]
    other["weight"] = 0.123
    other["tiers"]["R"] = json.loads(json.dumps(row["tiers"]["M"]))  # 簡單規則的向量不進任何提示
    other["s1"]["R"] = 0.77
    for cfg in CFG.values():
        assert il.render_point(other, cfg)[0].prompt_hash == il.render_point(row, cfg)[0].prompt_hash
    # 第 5 階看得到模型（M 層），所以換掉 M 層會改變提示；其他階不會
    other["tiers"]["M"] = json.loads(json.dumps(row["tiers"]["R"]))
    other["s1"]["M"] = 0.77
    for cfg in CFG.values():
        same = il.render_point(other, cfg)[0].prompt_hash == il.render_point(row, cfg)[0].prompt_hash
        assert same == (cfg.rung != 5)


# ---------------------------------------------------------------------------------------------
# 每一階只含該階允許的區塊
# ---------------------------------------------------------------------------------------------


def sentinel_row():
    rng = np.random.default_rng(2)
    row = il.synthetic_row(rng, {"id": 0, "trade": 1, "pid": "A01", "quarter": "2020Q1"}, 3)
    row["meta"] = {"bins_eur": [598, 1403, 2972, 7300], "L0": {"S1": 0.05, "S2": [0.45, 0.4, 0.15], "S3": {"q": 0.1, "shares": [0.5, 0.1, 0.4]}, "S4": [0.2] * 5, "S5": {"q": 0.02}, "S6": [0.3, 0.1, 0.6]}, "asset_desc": {c: "stock, Energy" for c in il.SYN_CANDS}}
    c = row["ctx"]
    hold = row["hold"]
    c["holdings"] = [{"code": h, "desc": "stock, Utilities", "eur": 7771.0 - 1000 * i, "share": 0.4 - 0.1 * i, "ret": 0.0777, "age_wk": 77.0} for i, h in enumerate(sorted(hold, reverse=True))]  # 市值大的代號反而排後面
    c["orders"] = [{"w": -3, "side": "BUY", "code": row["cands"][5], "desc": "stock, Technology", "eur": 8881.0}]
    c["habits"] = {**c["habits"], "median_eur": 9991.0}
    return row


def test_each_rung_shows_only_its_registered_blocks():
    assert {r: list(b) for r, b in il.RUNG_BLOCKS.items()} == {
        0: ["market", "bins", "candidates", "positions_codes"], 1: ["market", "bins", "candidates", "positions_codes", "tags"], 2: ["market", "bins", "candidates", "tags", "positions_full"],
        3: ["market", "bins", "candidates", "tags", "positions_full", "habits"], 4: ["market", "bins", "candidates_own", "tags", "positions_full", "habits", "orders"],
        5: ["market", "bins", "candidates_own", "tags", "positions_full", "habits", "orders", "model"]}
    row = sentinel_row()
    for name, cfg in CFG.items():
        r = cfg.rung
        text = il.render_point(row, cfg)[0].user
        has = lambda s: s in text  # noqa: E731
        assert has("# Market") and has("# Candidate assets") and has("Q3 bins") and has("# Positions at the end of week 0")
        assert has("Customer type") == (r >= 1), name
        assert has("value 7,771 EUR") == (r >= 2) and has("held for 77 weeks") == (r >= 2) and has("return vs cost") == (r >= 2), name
        assert has("# Trading habits") == (r >= 3) and has("9,991 EUR") == (r >= 3), name
        assert has("# Orders in recent weeks") == (r >= 4) and has("8,881 EUR") == (r >= 4), name
        assert has("this customer:") == (r >= 4) and has("Other assets this customer has traded before") == (r >= 4), name
        assert has("A statistical model") == (r == 5) and has("Q0 (any order") == (r == 5), name
        assert not has("The customer placed orders in") and not has("in the record for"), name  # 舊的活動區塊（tenure、近 13 週）不屬於任何一階
        assert not ISIN_RE.search(text) and not DATE_RE.search(text), name
        assert "7,771" not in text or r >= 2
    # 第 0、1 階的持股：只有代號，依代號排序（不依市值），沒有市值、占比、持有多久
    t0 = il.render_point(row, CFG["r0_v1"])[0].user
    codes = re.findall(r"^- ([SFB]\d{3}) \[stock, Utilities\]$", t0, re.M)
    assert codes == sorted(row["hold"]) and codes != [h["code"] for h in row["ctx"]["holdings"]]
    # 第 2 階起：依市值由大到小
    t2 = il.render_point(row, CFG["r2_v1"])[0].user
    assert re.findall(r"^- ([SFB]\d{3}) \[stock, Utilities\]: value", t2, re.M) == [h["code"] for h in row["ctx"]["holdings"]]


def test_allowed_codes_match_what_each_rung_shows_and_candidates_are_not_personal_below_rung4():
    row = sentinel_row()
    pop = {a["code"] for a in row["ctx"]["cands"] if a["pop_rank"]}
    own_only = {a["code"] for a in row["ctx"]["cands"] if not a["pop_rank"]}
    model_top = set(fa.truncate_tier(row, "M")["S3"]["named"])
    for cfg in CFG.values():
        text = il.render_point(row, cfg)[0].user
        shown = set(re.findall(r"^- ([SFB]\d{3}) \[stock, Energy\]: popularity", text, re.M))
        allowed = il.allowed_codes(row, cfg)
        if cfg.rung < 4:
            assert shown == pop and allowed == pop and not (own_only & shown)
        else:
            assert shown == pop | own_only
            assert allowed == (pop | own_only | model_top if cfg.rung == 5 else pop | own_only)
    assert all("this customer:" not in il.render_point(row, CFG[f"r{r}_v1"])[0].user and "traded before" not in il.render_point(row, CFG[f"r{r}_v1"])[0].user for r in range(4))


def test_market_block_v1_has_no_population_base_rate_and_v2_adds_it():
    row = sentinel_row()
    v1 = CFG["r0_v1"]
    v2 = il.RungConfig(**{**v1.__dict__, "name": "r0_v2", "formats": (("market", "v2"),)})
    assert "customer-weeks" not in il.render_point(row, v1)[0].user
    t2 = il.render_point(row, v2)[0].user
    assert "about 5.0% of customer-weeks" in t2 and il.render_point(row, v1)[0].user.replace("# Market", "") != t2.replace("# Market", "")
    assert il.render_point(row, v1)[0].user == il.render_point(row, il.RungConfig(**{**v1.__dict__, "name": "x", "formats": (("market", "v1"),)}))[0].user


def test_tags_are_hidden_when_the_label_comes_from_a_later_row():
    assert il.decode_tags({"kyc_type": 1.0, "kyc_risk": 2.0, "kyc_risk_pred": 0.0, "kyc_cap": 1.0, "kyc_cap_pred": 1.0, "kyc_clean": 0.0}) is None
    t = il.decode_tags({"kyc_type": 1.0, "kyc_risk": 2.0, "kyc_risk_pred": 0.0, "kyc_cap": 1.0, "kyc_cap_pred": 1.0, "kyc_clean": 1.0})
    assert t["type"] == "Premium" and t["risk"] == "Balanced" and t["cap"].startswith("30,000") and t["cap_pred"]
    assert il.decode_tags({"kyc_type": float("nan"), "kyc_risk": float("nan"), "kyc_risk_pred": 0.0, "kyc_cap": float("nan"), "kyc_cap_pred": 0.0, "kyc_clean": 1.0})["risk"] is None
    row = sentinel_row()
    row["ctx"]["tags"] = None
    text = il.render_point(row, CFG["r1_v1"])[0].user
    assert "No labels are recorded" in text and "Premium" not in text


# ---------------------------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------------------------


def test_repo_config_file_validates_and_starting_configs_exist():
    repo = il.load_configs()  # 每個設定都過驗證（區塊必須和登錄的那一階完全一致）；之後新增的每一輪也一樣
    for name, cfg in repo.items():
        assert tuple(b for b in cfg.blocks if b not in il.EXTRA_BLOCKS) == il.RUNG_BLOCKS[cfg.rung] and cfg.digest()  # 登錄的區塊一致，另可有格式區塊
        for kind in ("system", "user"):
            assert (il.ROOT / "prompts" / f"{cfg.template}.{kind}.j2").exists()
    for r in range(6):  # 起始設定永遠在（之後只新增、不改舊的）
        assert repo[f"r{r}_v1"].rung == r and repo[f"r{r}_v1"].template == "info_ladder/forecast_v1" and repo[f"r{r}_v1"].effort == "high"
    # 不管有哪些設定，低階的提示都不含高階的資訊
    row = sentinel_row()
    for cfg in repo.values():
        text = il.render_point(row, cfg)[0].user
        assert ("Customer type" in text) == (cfg.rung >= 1) and ("7,771" in text) == (cfg.rung >= 2) and ("9,991" in text) == (cfg.rung >= 3)
        assert ("8,881" in text) == (cfg.rung >= 4) and ("A statistical model" in text) == (cfg.rung == 5)


def test_config_blocks_cannot_be_changed():
    base = {"configs": {"x": {"rung": 2, "template": "info_ladder/forecast_v1", "blocks": list(il.RUNG_BLOCKS[2])}}}
    assert il.parse_configs(base)["x"].rung == 2
    for patch in ({"blocks": list(il.RUNG_BLOCKS[3])}, {"blocks": list(il.RUNG_BLOCKS[2])[:-1]}, {"rung": 7}, {"extra": 1}, {"formats": {"habits": "v9"}}):
        bad = {"configs": {"x": {**base["configs"]["x"], **patch}}}
        with pytest.raises(ValueError):
            il.parse_configs(bad)


def test_template_files_are_versioned_and_digest_changes_with_the_config():
    from llm import load_prompt

    p = load_prompt("info_ladder/forecast_v1")
    assert all(t.version == 1 for t in p.templates) and set(p.variables) == set(il.TEMPLATE_VARS)
    p2 = load_prompt("info_ladder/forecast_v2")
    assert all(t.version == 1 for t in p2.templates) and set(p2.variables) == set(il.TEMPLATE_VARS_V2)
    p3 = load_prompt("info_ladder/forecast_v3")
    assert all(t.version == 1 for t in p3.templates) and set(p3.variables) == set(il.TEMPLATE_VARS_ALL)
    a = CFG["r0_v1"]
    b = il.RungConfig(**{**a.__dict__, "name": "r0_v2", "effort": "medium"})
    assert a.digest() != b.digest()


# ---------------------------------------------------------------------------------------------
# 輸出剖析與快取
# ---------------------------------------------------------------------------------------------


def test_parse_p_trade_valid_and_invalid():
    ok = lambda v: il.parse_p_trade(json.dumps({"p_trade": v}))  # noqa: E731
    assert ok(0.2) == 0.2 and ok(0) == 0.0 and ok(1) == 1.0
    assert il.parse_p_trade("```json\n{\"p_trade\": 0.3}\n```") == 0.3
    for bad in (1.2, -0.1, "0.3", True, None, [0.2]):
        assert ok(bad) is None
    assert il.parse_p_trade('{"p_trade": NaN}') is None and il.parse_p_trade('{"p_trade": Infinity}') is None
    assert il.parse_p_trade("{}") is None and il.parse_p_trade("not json") is None and il.parse_p_trade("[1]") is None


def test_output_schema_has_p_trade_and_keeps_the_stage_format():
    s = il.output_schema_ladder()
    assert "p_trade" in s["properties"] and "p_trade" in s["required"] and s["additionalProperties"] is False
    assert set(fa.output_schema()["properties"]) <= set(s["properties"]) and "p_trade" not in fa.output_schema()["properties"]  # 沒有動到階段 7 的格式


def dev_rows(tmp_path, n=6, n_per_group=1):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, n_per_group)
    _, _, rows = il.load_points(wd)
    return wd, il.select_stage(rows, "dev")[:n]


def fake_calls(counter, p_trade=0.2, text=None):
    def call(prompt, row, arm, attempt):
        counter.append((row["id"], arm, attempt))
        out = text if text is not None else json.dumps({**fa.mock_json(row, "A", np.random.default_rng(row["id"])), "p_trade": p_trade})
        return {"text": out, "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 1000, "output": 500, "cache_read": 0, "cache_write": 0}}
    return call


def test_cache_prevents_repeat_calls_and_noise_rep_bypasses_it(tmp_path):
    _, rows = dev_rows(tmp_path)
    cache, ledger = fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl")
    calls: list = []
    kw = dict(stage="dev", mock=False, workers=2, cache=cache, ledger=ledger, cap=10.0, call_fn=fake_calls(calls))
    r1 = il.run_points(rows, CFG["r3_v1"], "haiku", **kw)
    n1 = len(calls)
    assert 0 < n1 <= len(rows) and len(r1) == len(rows)
    il.run_points(rows, CFG["r3_v1"], "haiku", **kw)  # 同樣的提示：不重複呼叫
    assert len(calls) == n1
    il.run_points(rows, CFG["r3_v1"], "haiku", **{**kw, "cache": fa.Cache(tmp_path / "c.jsonl")})  # 從檔案重載快取也一樣
    assert len(calls) == n1
    il.run_points(rows, CFG["r3_v1"], "haiku", rep=2, **kw)  # noise 的第二次：不讀第一次的快取
    assert len(calls) == 2 * n1
    il.run_points(rows, CFG["r3_v1"], "sonnet", **kw)  # 換模型：自己的鍵
    assert len(calls) == 3 * n1


def test_invalid_p_trade_falls_back_to_base_rate_and_invalid_json_falls_back_to_l0(tmp_path):
    _, rows = dev_rows(tmp_path, n=3)
    kw = dict(stage="dev", mock=False, workers=1, cap=10.0)
    res = il.run_points(rows, CFG["r0_v1"], "haiku", cache=fa.Cache(tmp_path / "a.jsonl"), ledger=fa.Ledger(tmp_path / "a_l.jsonl"), call_fn=fake_calls([], p_trade=1.5), **kw)
    assert all(r["p_trade_fallback"] and r["p_trade"] == rows[0]["meta"]["L0"]["S1"] and not r["info"]["row_invalid"] for r in res.values())
    calls: list = []
    res = il.run_points(rows, CFG["r0_v1"], "haiku", cache=fa.Cache(tmp_path / "b.jsonl"), ledger=fa.Ledger(tmp_path / "b_l.jsonl"), call_fn=fake_calls(calls, text="not json"), **kw)
    assert len(res) == len(rows) and all(r["info"]["row_invalid"] and r["info"]["fallback_stages"] == list(fa.STAGES5) and r["p_trade_fallback"] for r in res.values())  # 不丟列
    assert {a for _, _, a in calls} == {0, 1}  # 整個不是 JSON：重試一次（自己的鍵）
    ok = il.run_points(rows, CFG["r0_v1"], "haiku", cache=fa.Cache(tmp_path / "c.jsonl"), ledger=fa.Ledger(tmp_path / "c_l.jsonl"), call_fn=fake_calls([], p_trade=0.4), **kw)
    assert all(not r["p_trade_fallback"] and r["p_trade"] == 0.4 for r in ok.values())


def test_spend_cap_stops_and_sonnet_cost_is_the_direct_price(tmp_path):
    _, rows = dev_rows(tmp_path, n=6)
    ledger = fa.Ledger(tmp_path / "l.jsonl")
    with pytest.raises(il.SpendCapReached):
        il.run_points(rows, CFG["r0_v1"], "sonnet", stage="dev", mock=False, workers=1, cache=fa.Cache(tmp_path / "c.jsonl"), ledger=ledger, cap=1e-6, call_fn=fake_calls([]), chunk=2)
    u = {"input": 3000, "output": 700, "cache_read": 2000, "cache_write": 0}
    import far_agent2 as fa2

    assert il.cost_of(u, "sonnet") == pytest.approx(fa2.cost_usd(u, "sonnet", False)) and il.cost_of(u, "sonnet") == pytest.approx(2 * fa2.cost_usd(u, "sonnet", True))
    assert il.cost_of(u, "haiku") == pytest.approx(fa.usage_cost(u)) and il.cost_of(u, "sonnet") > 10 * il.cost_of(u, "haiku")
    assert il.effective_cap("dev", "haiku", None) == 25.0 and il.effective_cap("dev", "haiku", 3.0) == 3.0 and il.effective_cap("dev", "haiku", 99.0) == 25.0
    assert il.effective_cap("dev", "sonnet", None) == 45.0 and il.effective_cap("exam", "sonnet", None) == 45.0 and il.effective_cap("exam", "sonnet", 99.0) == 45.0
    assert il.effective_cap("exam", "haiku", 2.0) == 2.0 and il.effective_cap("exam", "haiku", 20.0) == 6.0  # --spend-cap 只能調低
    assert il.cap_steps("dev", "sonnet") == il.cap_steps("exam", "sonnet") == ("dev|sonnet", "exam|sonnet") and il.cap_steps("dev", "haiku") == ("dev|haiku",)


# ---------------------------------------------------------------------------------------------
# 分數、G、重抽
# ---------------------------------------------------------------------------------------------


def hand_stats():
    # 客戶 0：p1 有交易（權重 0.25，S1 = 1.0，cond = 4.0）、p2 沒交易（0.75，S1 = 0.2）；客戶 1：p3 有交易（0.5，0.5，2.0）、p4 沒交易（0.5，0.1）
    sc = {"s1": np.array([1.0, 0.2, 0.5, 0.1]), "cond": np.array([4.0, np.nan, 2.0, np.nan])}
    w, trade, cust = np.array([0.25, 0.75, 0.5, 0.5]), np.array([1, 0, 1, 0]), np.array([0, 0, 1, 1])
    return sc, w, trade, cust


def test_three_scores_by_hand():
    sc, w, trade, cust = hand_stats()
    st = il.customer_stats(sc, w, trade, cust, 2)
    when, what, total = il.pooled(st)
    assert when == pytest.approx(0.7 / 2) and what == pytest.approx(2.0 / 0.75) and total == pytest.approx(2.7 / 2)
    assert total == pytest.approx(when + (0.75 / 2) * what)  # 總分 = 何時動 + (有交易的權重占比) × 動什麼
    half = il.customer_stats(sc, w, trade, cust, 2, mask=np.array([True, True, False, False]))
    assert il.pooled(half)[2] == pytest.approx((0.25 * 5 + 0.75 * 0.2) / 1.0)


def test_g_uses_pooled_scores_not_the_mean_of_per_customer_ratios():
    assert il.g_value(np.array([2.0]), np.array([1.5]), np.array([1.0]))[0] == pytest.approx(0.5)
    assert np.isnan(il.g_value(np.array([1.0]), np.array([0.5]), np.array([1.0]))[0])  # 規則 − 模型 ≤ 0：沒有定義
    # 兩位客戶，分母（權重）各 1；總分：A 規則 3、模型 1、x 2（G = 0.5）；B 規則 1.1、模型 1.0、x 1.0（G = 1.0）
    mk = lambda v: np.array([[[0, 0], [0, 0], [v, 1.0]]])  # noqa: E731
    st = lambda a, b: np.concatenate([mk(a), mk(b)])  # noqa: E731
    rule, model, x = il.pooled(st(3.0, 1.1))[2], il.pooled(st(1.0, 1.0))[2], il.pooled(st(2.0, 1.0))[2]
    g = il.g_value(np.array([rule]), np.array([x]), np.array([model]))[0]
    assert g == pytest.approx((2.05 - 1.5) / (2.05 - 1.0)) and g != pytest.approx((0.5 + 1.0) / 2)


def test_bootstrap_resamples_customers_and_is_paired():
    rng = np.random.default_rng(0)
    C = 7
    a = np.zeros((C, 3, 2))
    a[:, :, 1] = rng.uniform(0.5, 1.5, (C, 3))
    a[:, :, 0] = a[:, :, 1] * rng.uniform(1, 3, (C, 3))
    b = a.copy()
    b[:, :, 0] *= 1.1
    idx = il.boot_indices(C, 50)
    assert idx.shape == (50, C) and idx.max() < C and np.array_equal(idx, il.boot_indices(C, 50)) and not np.array_equal(idx, il.boot_indices(C, 50, seed=1))
    da, db = il.boot_scores(a, idx), il.boot_scores(b, idx)
    k = 5
    sel = idx[k]
    manual = a[sel, :, 0].sum(0) / a[sel, :, 1].sum(0)  # 第 k 次重抽 = 客戶層級的抽取，合併後算
    assert np.allclose(da[k], manual)
    assert np.allclose(db / da, 1.1)  # 同一批重抽（配對）：每次重抽 b 都剛好是 a 的 1.1 倍
    # 一個客戶的資料全部相同時，區間退化成一點
    iv = il.interval(np.full(100, 0.3), 0.3)
    assert iv["lo"] == iv["hi"] == pytest.approx(0.3)
    assert il.interval(np.array([np.nan] * 100), None)["lo"] is None


def test_calibration_is_fit_on_dev_points_only_and_exam_only_reads_the_file(tmp_path, monkeypatch, capsys):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    cfgf = final_config(tmp_path)
    base = ["--workdir", str(wd), "--config-file", str(cfgf)]
    for stage in ("dev",):
        for r in (0, 4):
            assert il.main([*base, "run", "--stage", stage, "--rung", str(r), "--model", "haiku", "--config", f"r{r}_v1", "--mock"]) == 0
    seen: list[set] = []
    orig = il.fit_calibration_all
    monkeypatch.setattr(il, "fit_calibration_all", lambda rows, fcs, ps: (seen.append({r["period"] for r in rows}), orig(rows, fcs, ps))[1])
    assert il.main([*base, "score", "--mock", "--period", "dev", "--reps", "20"]) == 0
    assert seen and all(s == {"dev"} for s in seen)
    cal = json.loads((wd / "calibration_dev_mock.json").read_text(encoding="utf-8"))
    assert set(cal["agents"]) == {"haiku|r0_v1", "haiku|r4_v1"} and set(cal["ref"]) == {"none", "rule", "model"} and set(cal["agents"]["haiku|r0_v1"]) == set(il.STEPS)
    # 驗收期：不重新擬合（擬合函式一呼叫就失敗），只讀存檔
    for r in (0, 4):
        assert il.main([*base, "run", "--stage", "exam", "--rung", str(r), "--model", "haiku", "--config", f"r{r}_v1", "--mock", "--confirm-exam"]) == 0
    monkeypatch.setattr(il, "fit_calibration_all", lambda *a, **k: (_ for _ in ()).throw(AssertionError("驗收期不得重新擬合")))
    assert il.main([*base, "score", "--mock", "--period", "exam", "--reps", "20"]) == 0
    ex = json.loads((wd / "score_exam_mock.json").read_text(encoding="utf-8"))
    assert ex["arms"]["haiku:rung0"]["calibration"] == {s: list(v) for s, v in cal["agents"]["haiku|r0_v1"].items()}
    # 存檔不見了 → 驗收期不計分（不會悄悄用驗收期的資料擬合）
    (wd / "calibration_dev_mock.json").unlink()
    with pytest.raises(KeyError):
        il.main([*base, "score", "--mock", "--period", "exam", "--reps", "20"])


def test_dev_scoring_does_not_touch_exam_points(tmp_path):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    base = ["--workdir", str(wd), "--config-file", str(write_cfg_file(tmp_path / "cfg.yaml", False))]
    assert il.main([*base, "run", "--stage", "dev", "--rung", "0", "--model", "haiku", "--config", "r0_v1", "--mock"]) == 0
    assert il.main([*base, "score", "--mock", "--period", "both", "--reps", "20"]) == 0  # 沒有驗收的呼叫：驗收期整個跳過（參照也不算）
    assert (wd / "score_dev_mock.json").exists() and not (wd / "score_exam_mock.json").exists()


def test_scoring_references_use_the_same_truncation_and_calibration_path():
    rows = [r for r in (il.synthetic_row(np.random.default_rng(i), {"id": i, "trade": 1, "pid": "A01", "quarter": "2020Q1"}, 3) for i in range(12))]
    for r in rows:
        r.update({"trade": 1, "weight": 1.0 / 12, "meta": {"L0": {"S1": 0.05}}})
    fcs, ps = il.ref_inputs(rows, "R")
    assert all(set(f["S3"]["named"]) <= set(r["cands"]) and len(f["S3"]["named"]) <= 10 for f, r in zip(fcs, rows))  # 截斷：買哪一檔只留前 10 名
    cal = il.fit_calibration_all(rows, fcs, ps)
    assert set(cal) == set(il.STEPS) and all(tau in fa.TAUS and lam in fa.LAMS for tau, lam in cal.values())
    raw, calibrated = il.score_arm(rows, fcs, ps, None), il.score_arm(rows, fcs, ps, cal)
    full = il.score_arm(rows, ["R"] * len(rows), ps, None, full=True)
    for k in ("s1", "cond"):
        assert np.isfinite(raw[k]).all() and np.isfinite(calibrated[k]).all() and np.isfinite(full[k]).all()
    assert calibrated["s1"].mean() <= raw["s1"].mean() + 1e-9  # 樣本內校準：S1 的加權平均不會變差（格點含 (1, 0)）
    assert il.s1_apply(0.3, 1.0, 0.0) == 0.3 and il.s1_apply(0.3, 1.0, 0.2) == pytest.approx(0.8 * 0.3 + 0.1)


# ---------------------------------------------------------------------------------------------
# 判定
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lo,hi,thr,word", [(0.5, 0.9, 0.5, "成功"), (0.6, 0.9, 0.5, "成功"), (0.49, 0.9, 0.5, "無法判定"), (-0.2, 0.4, 0.5, "未達門檻"), (-0.2, 0.5, 0.5, "無法判定"), (None, None, 0.5, "無法判定"),
                                            (0.9, 1.2, 0.9, "成功"), (0.3, 0.89, 0.9, "未達門檻")])
def test_threshold_verdicts(lo, hi, thr, word):
    assert il.verdict_threshold(lo, hi, thr) == word


@pytest.mark.parametrize("lo,hi,word", [(0.01, 0.2, "成功"), (-0.2, -0.01, "較差"), (-0.1, 0.1, "無法判定"), (0.0, 0.2, "無法判定"), (-0.2, 0.0, "無法判定"), (None, 0.1, "無法判定")])
def test_improvement_verdicts(lo, hi, word):
    assert il.verdict_improvement(lo, hi) == word


def fake_exam(g_sonnet4=(0.6, 0.9), g5=(0.95, 1.1), vs_rule4=(0.01, 0.08), vs_model5=(-0.02, 0.03)):
    iv = lambda lo, hi: {"point": None if lo is None else (lo + hi) / 2, "lo": lo, "hi": hi}  # noqa: E731
    arms = {}
    for m in ("haiku", "sonnet"):
        for r in range(6):
            g = g_sonnet4 if (m, r) == ("sonnet", 4) else g5 if r == 5 else (-0.5, -0.1)
            vr = vs_rule4 if (m, r) == ("sonnet", 4) else (-0.1, -0.02)
            vm = vs_model5 if r == 5 else (-0.2, -0.1)
            arms[f"{m}:rung{r}"] = {"G": {"total": iv(*g)}, "vs_rule": {"cal": {"total": iv(*vr)}}, "vs_model": {"cal": {"total": iv(*vm)}}}
    comps = {f"improve|{m}|{k}|{k - 1}": iv(0.01, 0.05) if k == 1 else iv(-0.03, 0.02) for m in ("haiku", "sonnet") for k in range(1, 5)}
    comps.update({f"improve|sonnet_vs_haiku|{k}": iv(-0.05, -0.01) for k in range(6)})
    return {"arms": arms, "comparisons": comps}


def test_undefined_g_replicates_force_an_undetermined_verdict():
    assert il.verdict_threshold(0.7, 0.9, 0.5) == "成功" and il.verdict_threshold(0.7, 0.9, 0.5, n_undefined=1) == "無法判定"
    assert il.verdict_threshold(-0.5, -0.1, 0.5) == "未達門檻" and il.verdict_threshold(-0.5, -0.1, 0.5, n_undefined=3) == "無法判定"
    iv = il.interval(np.array([0.6] * 90 + [np.nan] * 10), 0.6)
    assert iv["n_undefined"] == 10 and iv["n_valid"] == 90 and iv["n_reps"] == 100
    ex = fake_exam()
    ex["arms"]["sonnet:rung4"]["G"]["total"]["n_undefined"] = 2
    ex["arms"]["haiku:rung5"]["G"]["total"]["n_undefined"] = 1
    v = il.compute_verdicts(ex)  # 原登錄的 H1、H3（G）遇到沒有定義的重抽就無法判定；新的 H1、H3 不用 G，不受影響
    assert v["H1_original"]["verdict"] == "無法判定" and "沒有定義" in v["H1_original"]["note"] and v["H3_original"]["haiku"]["verdict"] == "無法判定" and v["H3_original"]["sonnet"]["verdict"] == "成功"
    assert v["H1"]["verdict"] == "成功"
    d = il.g_value(np.array([2.0, 1.0, 3.0]), np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]))
    assert np.isnan(d[1]) and d[0] == pytest.approx(1.0) and d[2] == pytest.approx(1.0)


def test_compute_verdicts_mechanical_original_h1_h3_kept_but_not_primary():
    v = il.compute_verdicts(fake_exam())
    assert v["H1_original"]["verdict"] == "成功" and v["H1_original"]["primary"] is False and v["H1"]["primary"] is True
    assert v["H2"]["haiku|rung1_vs_rung0"]["verdict"] == "成功" and v["H2"]["sonnet|rung3_vs_rung2"]["verdict"] == "無法判定"
    assert v["H3_original"]["haiku"]["verdict"] == "成功" and v["H4"]["rung0"]["verdict"] == "較差" and set(v["H4"]) == {"rung0", "rung4", "rung5"}
    v = il.compute_verdicts(fake_exam(g_sonnet4=(-0.4, -0.1), g5=(0.2, 0.7)))
    assert v["H1_original"]["verdict"] == "未達門檻" and "不如簡單規則" in v["H1_original"]["note"] and v["H3_original"]["sonnet"]["verdict"] == "未達門檻"
    assert il.compute_verdicts(fake_exam(g_sonnet4=(0.3, 0.8)))["H1_original"]["verdict"] == "無法判定"


@pytest.mark.parametrize("vs_rule4,word", [((0.01, 0.08), "成功"), ((-0.08, -0.01), "較差"), ((-0.02, 0.05), "無法判定"), ((0.0, 0.05), "無法判定"), ((None, None), "無法判定")])
def test_new_h1_is_the_paired_difference_against_the_simple_rule(vs_rule4, word):
    v = il.compute_verdicts(fake_exam(vs_rule4=vs_rule4))
    assert v["H1"]["verdict"] == word and v["H1"]["primary"] is True


@pytest.mark.parametrize("vs_model5,word", [((-0.2, -0.05), "未達門檻"), ((-0.05, 0.04), "成功"), ((0.01, 0.08), "成功"), ((-0.1, 0.0), "成功"), ((None, None), "無法判定")])
def test_new_h3_fails_only_when_the_whole_interval_is_worse_than_the_model(vs_model5, word):
    v = il.compute_verdicts(fake_exam(vs_model5=vs_model5))
    assert v["H3"]["haiku"]["verdict"] == word and v["H3"]["sonnet"]["verdict"] == word


def test_verdict_function_for_vs_model():
    assert il.verdict_vs_model(-0.3, -0.01) == "未達門檻" and il.verdict_vs_model(-0.3, 0.0) == "成功" and il.verdict_vs_model(0.1, 0.3) == "成功" and il.verdict_vs_model(None, 0.3) == "無法判定"


def test_h4_only_at_rungs_0_4_5_and_h2_only_where_both_rungs_exist():
    ex = fake_exam()
    ex["comparisons"] = {k: v for k, v in ex["comparisons"].items() if not (k.startswith("improve|sonnet|") or k.startswith("improve|sonnet_vs_haiku") and k[-1] in "123")}
    v = il.compute_verdicts(ex)
    assert set(v["H4"]) == {"rung0", "rung4", "rung5"} and all(k.startswith("haiku") for k in v["H2"]) and len(v["H2"]) == 4


# ---------------------------------------------------------------------------------------------
# none 臂、P、vs_rule、vs_model
# ---------------------------------------------------------------------------------------------


def test_none_arm_is_the_l0_layer_and_p_uses_pooled_scores():
    rows = [il.synthetic_row(np.random.default_rng(i), {"id": i, "trade": 1, "pid": "A01", "quarter": "2020Q1"}, 3) for i in range(12)]
    for r in rows:
        r.update({"trade": 1, "weight": 1.0 / 12, "meta": {"L0": {"S1": 0.05}}})
    fcs, ps = il.ref_inputs(rows, "L0")
    assert ps == [r["s1"]["L0"] for r in rows] and all(f["S2"].tolist() == r["tiers"]["L0"]["S2"] for f, r in zip(fcs, rows))
    assert il.score_arm(rows, fcs, ps, None)["cond"].shape == (12,)
    # P = (none − 這一臂) ÷ (none − 模型)，合併分數：none 3.0、模型 1.0；客戶 A 的 x = 2.0、客戶 B 的 x = 3.0 → 合併 x = 2.5 → P = 0.25（每人各算再平均 = 0.5）
    mk = lambda v: np.array([[[0, 0], [0, 0], [v, 1.0]]])  # noqa: E731
    st = lambda a, b: np.concatenate([mk(a), mk(b)])  # noqa: E731
    pn, pm, px = (il.pooled(st(*v))[2] for v in ((3.0, 3.0), (1.0, 1.0), (2.0, 3.0)))
    assert il.g_value(np.array([pn]), np.array([px]), np.array([pm]))[0] == pytest.approx(0.25)
    # 沒有交易的預測點不進「動什麼」，none 的 P 在自己身上是 0、模型是 1
    assert il.g_value(np.array([3.0]), np.array([3.0]), np.array([1.0]))[0] == 0.0 and il.g_value(np.array([3.0]), np.array([1.0]), np.array([1.0]))[0] == 1.0
    assert np.isnan(il.g_value(np.array([1.0]), np.array([0.5]), np.array([1.0]))[0])  # 分母 ≤ 0 的重抽沒有定義


def eval_arms(tmp_path, tweak=None):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    _, _, rows_all = il.load_points(wd)
    rows = il.select_stage(rows_all, "dev")
    arms = {}
    for name, tier in (("none", "L0"), ("rule", "R"), ("model", "M")):
        f, p = il.ref_inputs(rows, tier)
        arms[name] = {"kind": "ref", "fcs": f, "ps": p, "tier": tier}
    f, p = il.ref_inputs(rows, "M")
    arms["model_full"] = {"kind": "ref", "full": True, "tier": "M", "ps": p}
    f, p = il.ref_inputs(rows, "R")
    arms["same_as_rule"] = {"kind": "agent", "fcs": f, "ps": p, "model": "haiku", "config": "x", "rung": 1}
    f, p = il.ref_inputs(rows, "M")
    arms["same_as_model"] = {"kind": "agent", "fcs": f, "ps": p, "model": "haiku", "config": "y", "rung": 2}
    f, p = il.ref_inputs(rows, "L0")
    arms["same_as_none"] = {"kind": "agent", "fcs": f, "ps": p, "model": "haiku", "config": "z", "rung": 0}
    return il.evaluate_period("dev", rows, [], arms, lambda n, a: il.fit_calibration_all(rows, a["fcs"], a["ps"]), reps=200, crossfit=True)


def test_vs_rule_vs_model_and_p_signs_pairing_and_scale(tmp_path):
    res = eval_arms(tmp_path)
    arms = res["arms"]
    for v in ("raw", "cal", "cal_crossfit"):
        # 配對重抽：和規則一模一樣的臂，vs_rule 的點估計與整個區間都是 0
        for sname in il.SCORE_NAMES:
            iv = arms["same_as_rule"]["vs_rule"][v][sname]
            assert iv["point"] == pytest.approx(0.0, abs=1e-12) and iv["lo"] == pytest.approx(0.0, abs=1e-12) and iv["hi"] == pytest.approx(0.0, abs=1e-12)
            iv = arms["same_as_model"]["vs_model"][v][sname]
            assert iv["hi"] == pytest.approx(0.0, abs=1e-12) and iv["lo"] == pytest.approx(0.0, abs=1e-12)
        # 刻度：none 的 P = 0，模型的 P = 1（區間也是），和 none 一樣的臂 P = 0
        tot = lambda name: arms[name]["P"][v]["total"]  # noqa: E731
        assert tot("model")["point"] == pytest.approx(1.0) and tot("same_as_model")["lo"] == pytest.approx(1.0)
        # 0 點一律用未校準的 none（登錄文件 13.6）：只有未校準那一版，none 與「和 none 一樣的臂」的 P 才是 0
        if v == "raw":
            assert tot("none")["point"] == pytest.approx(0.0) and tot("same_as_none")["hi"] == pytest.approx(0.0, abs=1e-12)
        # 點估計 = 合併分數的算術：vs_* = 參照 − 這一臂（正 = 這一臂較好）；P = (none − 這一臂) ÷ (none − 模型)
        s = lambda name: arms[name][v]["total"]["point"]  # noqa: E731
        assert arms["same_as_none"]["vs_rule"][v]["total"]["point"] == pytest.approx(s("rule") - s("none"))  # 符號：參照 − 這一臂
        assert arms["same_as_none"]["vs_model"][v]["total"]["point"] == pytest.approx(s("model") - s("none"))
        none_raw = arms["none"]["raw"]["total"]["point"]
        assert tot("rule")["point"] == pytest.approx((none_raw - s("rule")) / (none_raw - s("model")))
    # 驗收期（沒有交叉擬合）沒有 cal_crossfit
    assert "cal_crossfit" in arms["model"] and "P" in arms["model_full"] and "vs_rule" not in arms["rule"]
    stripped = il.strip_private(res)
    txt = il.text_table(stripped, "cal")
    assert "vs_rule" in txt and "vs_model" in txt and "P [95%]" in txt and "none" in txt
    assert "same_as_rule" in il.text_table(stripped, "cal_crossfit") and "交叉擬合" in il.text_table(stripped, "cal_crossfit")


def test_p_denominator_not_positive_is_counted(tmp_path):
    res = eval_arms(tmp_path)
    iv = il.interval(il.g_value(np.array([1.0, 1.0, 2.0]), np.array([0.5] * 3), np.array([1.0, 1.0, 1.0])), None)
    assert iv["n_undefined"] == 2 and res["arms"]["model"]["P"]["cal"]["total"]["n_undefined"] == 0


# ---------------------------------------------------------------------------------------------
# Sonnet 的範圍與花費上限
# ---------------------------------------------------------------------------------------------


def test_sonnet_only_rungs_0_4_5_only_final_configs_and_caps_cannot_be_raised(tmp_path, capsys):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    fin = ["--workdir", str(wd), "--config-file", str(write_cfg_file(tmp_path / "fin.yaml", True))]
    nf = ["--workdir", str(wd), "--config-file", str(write_cfg_file(tmp_path / "nf.yaml", False))]
    run = lambda base, rung, model="sonnet", stage="dev", *extra: il.main([*base, "run", "--stage", stage, "--rung", str(rung), "--model", model, "--config", f"r{rung}_v1", "--mock", *extra])  # noqa: E731
    for r in (1, 2, 3):  # 其他階：拒絕（開發期與驗收期一樣）
        assert run(fin, r) == 2 and "13.3" in capsys.readouterr().out
        assert run(fin, r, "sonnet", "exam", "--confirm-exam") == 2
    assert run(nf, 0) == 2 and "定稿" in capsys.readouterr().out  # 沒定稿的設定不能給 Sonnet（不用 Sonnet 來推）
    assert il.main([*nf, "noise", "--config", "r0_v1", "--model", "sonnet", "--mock"]) == 2
    for r in (0, 4, 5):
        assert run(fin, r) == 0
    assert run(nf, 1, "haiku") == 0  # Haiku 不受限
    # 花費上限只能調低
    capsys.readouterr()
    assert run(fin, 0, "haiku", "dev", "--spend-cap", "30") == 2 and "只能調低" in capsys.readouterr().out
    assert run(fin, 0, "sonnet", "dev", "--spend-cap", "50") == 2
    assert run(fin, 0, "haiku", "dev", "--spend-cap", "5") == 0


def test_sonnet_cap_is_shared_between_dev_and_exam(tmp_path):
    _, rows = dev_rows(tmp_path, n=4)
    ledger = fa.Ledger(tmp_path / "l.jsonl")
    ledger.add({"step": "exam|sonnet", "row": 0, "arm": "x", "attempt": 0, "cost": 44.999, "usage": {}, "seconds": 0, "stop_reason": "end_turn"})
    with pytest.raises(il.SpendCapReached):  # 驗收期已經花了 44.999：開發期這一批預估再花會超過合計的 45
        il.run_points(rows, CFG["r0_v1"], "sonnet", stage="dev", mock=False, workers=1, cache=fa.Cache(tmp_path / "c.jsonl"), ledger=ledger, cap=45.0, call_fn=fake_calls([]), chunk=2,
                      cap_steps_=il.cap_steps("dev", "sonnet"))


# ---------------------------------------------------------------------------------------------
# 驗收期的保護與整條流程
# ---------------------------------------------------------------------------------------------


def final_config(tmp_path):
    return write_cfg_file(tmp_path / "cfg.yaml", True)


def test_exam_guards(tmp_path, capsys):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    cfgf = final_config(tmp_path)
    base = ["--workdir", str(wd), "--config-file", str(cfgf)]
    ex = lambda *extra, cfg="r2_v1", rung="2", model="haiku": il.main([*base, "run", "--stage", "exam", "--rung", rung, "--model", model, "--config", cfg, "--mock", *extra])  # noqa: E731
    assert ex() == 2 and "--confirm-exam" in capsys.readouterr().out  # 沒有 --confirm-exam
    assert ex("--confirm-exam") == 2 and "校準" in capsys.readouterr().out  # 沒有開發期的校準存檔
    assert il.main([*base, "run", "--stage", "dev", "--rung", "2", "--model", "haiku", "--config", "r2_v1", "--mock"]) == 0
    assert il.main([*base, "score", "--mock", "--period", "dev", "--reps", "20"]) == 0
    assert ex("--confirm-exam", "--limit", "5") == 2 and "整批" in capsys.readouterr().out
    assert ex("--confirm-exam", "--dry-run") == 2
    assert ex("--confirm-exam", model="sonnet") == 2 and "只跑第" in capsys.readouterr().out  # Sonnet 不跑第 2 階
    assert ex("--confirm-exam", cfg="r4_v1", rung="4", model="sonnet") == 2 and "校準參數裡沒有 sonnet|r4_v1" in capsys.readouterr().out  # Sonnet 沒有自己的開發期呼叫
    # 沒定稿的設定
    nf = ["--workdir", str(wd), "--config-file", str(write_cfg_file(tmp_path / "cfg_nf.yaml", False))]
    assert il.main([*nf, "run", "--stage", "exam", "--rung", "2", "--model", "haiku", "--config", "r2_v1", "--mock", "--confirm-exam"]) == 2 and "定稿" in capsys.readouterr().out
    assert ex("--confirm-exam") == 0  # 通過：整批跑完
    assert (wd / "runs_mock" / "exam" / "haiku" / "rung2" / "results.json").exists() and (wd / "runs_mock" / "exam" / "haiku" / "rung2" / "lock.json").exists()
    capsys.readouterr()
    assert ex("--confirm-exam") == 2 and "只考一次" in capsys.readouterr().out  # 同一個（階、模型）已經有驗收結果：拒絕再跑
    # 中斷後續跑要用同一個設定：改掉鎖檔記錄的設定 → 拒絕
    lock = wd / "runs_mock" / "exam" / "haiku" / "rung2" / "lock.json"
    (lock.parent / "results.json").unlink()
    d = json.loads(lock.read_text(encoding="utf-8"))
    lock.write_text(json.dumps({**d, "digest": "0" * 64}), encoding="utf-8")
    assert ex("--confirm-exam") == 2 and "鎖檔" in capsys.readouterr().out


def test_wrong_rung_for_the_config_is_refused(tmp_path, capsys):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    base = ["--workdir", str(wd), "--config-file", str(write_cfg_file(tmp_path / "cfg.yaml", False))]
    assert il.main([*base, "run", "--stage", "dev", "--rung", "1", "--model", "haiku", "--config", "r0_v1", "--mock"]) == 2


def test_mock_exam_refuses_a_real_export_but_works_on_a_synthetic_one(tmp_path, capsys):
    import gzip

    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    cfgf = final_config(tmp_path)
    base = ["--workdir", str(wd), "--config-file", str(cfgf)]
    assert il.main([*base, "run", "--stage", "dev", "--rung", "0", "--model", "haiku", "--config", "r0_v1", "--mock"]) == 0
    assert il.main([*base, "score", "--mock", "--period", "dev", "--reps", "20"]) == 0
    # 把匯出檔的標頭改成「不是合成的」（真實匯出檔沒有 synthetic 這一欄）
    path = wd / "export.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    head = json.loads(lines[0])
    head["meta"].pop("synthetic")
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join([json.dumps(head), *lines[1:]]) + "\n")
    capsys.readouterr()
    assert il.main([*base, "run", "--stage", "exam", "--rung", "0", "--model", "haiku", "--config", "r0_v1", "--mock", "--confirm-exam"]) == 2
    assert "不能讀真實的驗收期檔" in capsys.readouterr().out
    assert il.main([*base, "score", "--mock", "--period", "exam", "--reps", "20"]) == 2
    assert not (wd / "score_exam_mock.json").exists() and not (wd / "runs_mock" / "exam").exists()
    assert il.main([*base, "score", "--mock", "--period", "dev", "--reps", "20"]) == 0  # 開發期照常


def test_mock_and_real_state_are_isolated(tmp_path):
    p, q = il.wd_paths(tmp_path, False), il.wd_paths(tmp_path, True)
    for k in ("cache", "ledger", "runs", "cal", "noise", "score_dev", "score_exam", "verdicts", "report"):
        assert p[k] != q[k]
    assert p["sample"] == q["sample"] and p["export"] == q["export"]  # 抽樣與匯出不分真假


def test_whole_flow_on_synthetic_data_dev_noise_exam_verdicts_report(tmp_path, capsys):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    cfgf = final_config(tmp_path)
    existed = il.OUT_JSON.exists()
    base = ["--workdir", str(wd), "--config-file", str(cfgf)]
    rungs_of = {"haiku": range(6), "sonnet": il.SONNET_RUNGS}
    for m in ("haiku", "sonnet"):
        for r in rungs_of[m]:
            assert il.main([*base, "run", "--stage", "dev", "--rung", str(r), "--model", m, "--config", f"r{r}_v1", "--mock"]) == 0
    assert il.main([*base, "noise", "--config", "r1_v1", "--model", "haiku", "--mock"]) == 0
    noise = json.loads((wd / "noise_mock" / "haiku__r1_v1.json").read_text(encoding="utf-8"))
    assert set(noise["runs"]) == {"rep1", "rep2"} and abs(noise["diff_total_cal"]) > 0  # 兩次的 p_trade 不同 → 分數不同
    assert il.main([*base, "score", "--mock", "--period", "dev", "--reps", "50"]) == 0
    dev = json.loads((wd / "score_dev_mock.json").read_text(encoding="utf-8"))
    assert len([a for a in dev["arms"] if a.startswith(("haiku:", "sonnet:"))]) == 9 and "cal_crossfit" in dev["arms"]["haiku:r0_v1"] and "best_config_by_rung_model" in dev
    assert {"none", "rule", "model", "model_full"} <= set(dev["arms"]) and dev["arms"]["none"]["P"]["raw"]["total"]["point"] == pytest.approx(0.0)
    assert set(dev["arms"]["sonnet:r4_v1"]["vs_rule"]) == {"raw", "cal", "cal_crossfit"} and set(dev["arms"]["sonnet:r4_v1"]["P"]["cal"]) == set(il.SCORE_NAMES)
    assert il.main([*base, "verdicts", "--mock"]) == 2  # 還沒有驗收期的分數
    for m in ("haiku", "sonnet"):
        for r in rungs_of[m]:
            assert il.main([*base, "run", "--stage", "exam", "--rung", str(r), "--model", m, "--config", f"r{r}_v1", "--mock", "--confirm-exam"]) == 0
    assert il.main([*base, "score", "--mock", "--period", "exam", "--reps", "50"]) == 0
    ex = json.loads((wd / "score_exam_mock.json").read_text(encoding="utf-8"))
    assert set(ex["by_half"]) == {"H1", "H2"} and len(ex["comparisons"]) == 4 + 3 and "cal_crossfit" not in ex["arms"]["haiku:rung0"]
    assert il.main([*base, "verdicts", "--mock"]) == 0
    v = json.loads((wd / "verdicts_mock.json").read_text(encoding="utf-8"))
    assert v["H1"]["verdict"] in il.WORDS and v["H1"]["primary"] is True and v["H1_original"]["primary"] is False
    assert len(v["H2"]) == 4 and len(v["H3"]) == 2 and len(v["H3_original"]) == 2 and set(v["H4"]) == {"rung0", "rung4", "rung5"}
    assert all(x["verdict"] in il.WORDS for h in ("H2", "H3", "H3_original", "H4") for x in v[h].values())
    assert il.main([*base, "report", "--mock"]) == 0
    rep_text = (wd / "report_mock.json").read_text(encoding="utf-8")
    rep = json.loads(rep_text)
    assert rep["mock"] is True and '"cid"' not in rep_text and all(set(p) == {"pid", "group", "group_name"} for p in rep["persons"])  # 只有匿名代號與群，沒有客戶編號
    assert il.OUT_JSON.exists() == existed  # --mock 的報告只寫在 workdir，不動 docs/experiments/info_ladder.json


def test_dry_run_writes_one_full_prompt_per_config_and_reports_lengths(tmp_path, capsys):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    lens = []
    for r in range(6):
        assert il.main(["--workdir", str(wd), "--config-file", str(write_cfg_file(tmp_path / "cfg.yaml", False)), "run", "--stage", "dev", "--rung", str(r), "--model", "haiku", "--config", f"r{r}_v1", "--dry-run"]) == 0
        lens.append(json.loads(capsys.readouterr().out.strip().splitlines()[-1])["chars_mean"])
        txt = (wd / "prompt_samples" / f"r{r}_v1.txt").read_text(encoding="utf-8")
        assert "=== SYSTEM ===" in txt and "=== USER ===" in txt
    assert lens[0] < lens[2] < lens[4] < lens[5]  # 每多一階，提示越長
    assert not (wd / "cache.jsonl").exists() and not (wd / "ledger.jsonl").exists()  # 乾跑：沒有呼叫、沒有帳本


def test_limit_selection_is_deterministic_and_spread_over_customers(tmp_path):
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 2)
    _, _, rows = il.load_points(wd)
    a, b = il.select_stage(rows, "dev", 30), il.select_stage(rows, "dev", 30)
    assert [r["id"] for r in a] == [r["id"] for r in b] and len(a) == 30 and len({r["pid"] for r in a}) > 5
    assert all(r["period"] == "dev" for r in a)


# ---------------------------------------------------------------------------------------------
# 第二輪：priors、own_stats、system v2、v1 不變
# ---------------------------------------------------------------------------------------------

V1_HASHES = {  # 第一輪（改動之前）對 sentinel_row 的 prompt_hash：v1 的提示逐字不變，否則快取與第一輪的結果對不回去
    0: "65f8cbdf26890ae2da0b542e3fca0751ee470e0a02f420d365e9c7894a2ff72d", 1: "bc0d41824b2097e7864419dd34128a7f0ee8234b7c103a1771d5e75b71c6eba8",
    2: "db2cc54846a87bb15f5c0bb086d75066e91224e68c82afc450fdb573c4a7f651", 3: "9019029c9b294c9cdcb10aba6e0385cdbd863ac46a778d579b70a1448f71f78a",
    4: "f6c37057b7bf9b31e854d9b6fde0820cd50f3720faeab6b851b26b10f6b0ff4e", 5: "9ee63fb91339e45a9d94103c8bb0360ca206632cb5d5a6e74a61dfd22f762f03"}


def v2_cfgs() -> dict:
    out = {}
    for r in range(6):
        extra = ("priors", "own_stats") if r >= 4 else ("priors",)
        out[f"r{r}_v2"] = il.RungConfig(name=f"r{r}_v2", rung=r, template="info_ladder/forecast_v2", effort="high", max_tokens=16000, blocks=(*il.RUNG_BLOCKS[r], *extra))
    return out


def test_v1_prompts_are_verbatim_unchanged_by_the_second_round():
    row = sentinel_row()
    repo = il.load_configs()
    for r in range(6):
        assert il.render_point(row, CFG[f"r{r}_v1"])[0].prompt_hash == V1_HASHES[r]
        assert il.render_point(row, repo[f"r{r}_v1"])[0].prompt_hash == V1_HASHES[r]  # 設定檔裡的 v1 也一樣
        assert "Reference proportions" not in il.render_point(row, CFG[f"r{r}_v1"])[0].user and "How to use" not in "".join(il.render_point(row, CFG[f"r{r}_v1"])[0].system)


def test_v2_configs_load_and_have_the_registered_blocks_plus_format_blocks():
    repo = il.load_configs()
    for r in range(6):
        c = repo[f"r{r}_v2"]
        assert c.template == "info_ladder/forecast_v2" and c.effort == "high"  # final 在定稿後是 true（登錄文件 14.7）
        assert c.blocks == (*il.RUNG_BLOCKS[r], *(("priors", "own_stats") if r >= 4 else ("priors",)))
        assert c.blocks == v2_cfgs()[f"r{r}_v2"].blocks
        v1 = repo[f"r{r}_v1"]
        assert c.rung == v1.rung and c.max_tokens == v1.max_tokens and c.fmt("market") == v1.fmt("market")  # 其餘和 v1 相同
    row = sentinel_row()
    for name, cfg in v2_cfgs().items():
        text = il.render_point(row, cfg)[0]
        assert "# Reference proportions for all customers" in text.user and ("# Counts from this customer's own order record" in text.user) == (cfg.rung >= 4)
        assert "How to use the information" in "".join(text.system)
        # 登錄的區塊不變：v2 只多了格式區塊
        base = il.RungConfig(**{**cfg.__dict__, "name": "b", "template": "info_ladder/forecast_v1", "blocks": il.RUNG_BLOCKS[cfg.rung]})
        assert il.allowed_codes(row, cfg) == il.allowed_codes(row, base)


def test_extra_blocks_validation_own_stats_only_at_rungs_4_and_5():
    def doc(rung, blocks, **kw):
        return {"configs": {"x": {"rung": rung, "template": "info_ladder/forecast_v2", "blocks": blocks, **kw}}}

    for r in range(6):
        assert il.parse_configs(doc(r, [*il.RUNG_BLOCKS[r], "priors"]))["x"].rung == r
        if r >= 4:
            assert il.parse_configs(doc(r, [*il.RUNG_BLOCKS[r], "priors", "own_stats"]))["x"].blocks[-1] == "own_stats"
        else:
            with pytest.raises(ValueError):
                il.parse_configs(doc(r, [*il.RUNG_BLOCKS[r], "own_stats"]))
    with pytest.raises(ValueError):
        il.parse_configs(doc(4, [*il.RUNG_BLOCKS[4], "priors", "priors"]))
    with pytest.raises(ValueError):  # 登錄的區塊仍然不能改
        il.parse_configs(doc(2, [*il.RUNG_BLOCKS[3], "priors"]))
    # market 的格式版本可選 v1／v2
    assert il.parse_configs(doc(0, [*il.RUNG_BLOCKS[0]], formats={"market": "v2"}))["x"].fmt("market") == "v2"
    # 模板沒有宣告的區塊（v1 模板 + priors）→ 拒絕渲染
    bad = il.RungConfig(name="b", rung=0, template="info_ladder/forecast_v1", effort="high", max_tokens=100, blocks=(*il.RUNG_BLOCKS[0], "priors"))
    with pytest.raises(ValueError):
        il.render_point(sentinel_row(), bad)


def test_priors_have_no_customer_level_fields_and_no_trade_rate():
    row = sentinel_row()
    cfg = v2_cfgs()["r0_v2"]
    base = il.BLOCK_FORMATS["priors"]["v1"](row)
    other = sentinel_row()
    other.update({"cid": 999999, "pid": "E05", "trade": 0, "hold": [], "tiers": {"R": row["tiers"]["M"], "M": row["tiers"]["R"], "L0": row["tiers"]["L0"]}, "s1": {"R": 0.9, "M": 0.8, "L0": 0.7}})
    other["ctx"] = {**other["ctx"], "tags": None, "habits": {**other["ctx"]["habits"], "median_eur": 1.0}, "own_class": [9, 9, 9], "n_hold": 0, "holdings": [], "orders": []}
    assert il.BLOCK_FORMATS["priors"]["v1"](other) == base  # 同一季、不同客戶：priors 的文字完全相同
    assert "customer-weeks" not in base and "any order" not in base.lower().replace("at least one order", "")  # 沒有全行的交易比例（那是 market v2）
    assert "not about this customer" in base
    # 數字就是該季 L0 層：換一季的 L0，文字才變
    q2 = json.loads(json.dumps(row))
    q2["meta"]["L0"]["S6"] = [0.5, 0.25, 0.25]
    assert il.BLOCK_FORMATS["priors"]["v1"](q2) != base and "lt_half 50.0%" in il.BLOCK_FORMATS["priors"]["v1"](q2)
    assert "buy_only 45.0%" in base and "OTHER_stock 50.0%" in base and "lt_half 30.0%" in base and "bin3" in base
    # priors 和 market v2 可以各自開關
    v2m = il.RungConfig(**{**cfg.__dict__, "name": "m", "formats": (("market", "v2"),)})
    t_all, t_m = il.render_point(row, v2m)[0].user, il.render_point(row, cfg)[0].user
    assert "customer-weeks" in t_all and "customer-weeks" not in t_m and base in t_all and base in t_m


def test_own_stats_text_and_it_does_not_see_the_future():
    # 來自訂單簿的部分（距上次買、賣）：改掉第 t 週之後的訂單，文字與提示都不變
    base = row_with_book(make_book())
    for variant in ("future_changed", "future_extra_buy_same_asset"):
        other = row_with_book(make_book(variant))
        assert other["ctx"]["own_last"] == base["ctx"]["own_last"]
        for cfg in v2_cfgs().values():
            assert il.render_point(other, cfg)[0].prompt_hash == il.render_point(base, cfg)[0].prompt_hash
    assert base["ctx"]["own_last"] == {"buy": 8, "sell": 15}  # 第 12 週最後一次買、第 5 週最後一次賣（t = 20）；期初載入與第 20 週以後的不算
    txt = il.BLOCK_FORMATS["own_stats"]["v1"](base)
    assert "Last purchase: 8 weeks before week 0; last sale: 15 weeks before week 0." in txt and "only purchases 3 weeks, only sales 2 weeks, both 1 weeks" in txt
    assert "bin1 (under 598 EUR) 1 times" in txt and "less than half 1 times" in txt
    never = il.BLOCK_FORMATS["own_stats"]["v1"]({**base, "ctx": {**base["ctx"], "own_last": {"buy": None, "sell": 0}, "own_amount": [0] * 5, "own_frac": [0, 0, 0]}})
    assert "never; last sale: in week 0" in never and "no weeks with purchases yet" in never and "no such sales yet" in never
    with pytest.raises(KeyError):
        il.BLOCK_FORMATS["own_stats"]["v1"]({**base, "ctx": {k: v for k, v in base["ctx"].items() if k != "own_last"}})
    # 面板的累計次數（own_counts）在第 t 週只用第 0 到 t 週：改掉 t 之後的欄位，第 t 週的次數不變
    t = 20
    m = np.full((3, 40), -1, np.int8)
    m[0, [3, 9]], m[1, [5, 30]] = 1, 2
    m2 = m.copy()
    m2[:, t + 1:] = 0
    m2[0, 25] = 4
    a = fa.fj.own_counts(m, 5, np.array([0, 1]), np.array([t, t]))
    assert np.array_equal(a, fa.fj.own_counts(m2, 5, np.array([0, 1]), np.array([t, t]))) and a[0, 1] == 2 and a[1, 2] == 1  # 第 30 週的事件不算


def test_workers_default_and_cache_only_never_calls(tmp_path):
    ap = il.build_parser()
    a = ap.parse_args(["run", "--stage", "dev", "--rung", "0", "--model", "haiku", "--config", "r0_v1"])
    assert a.workers == 16 and ap.parse_args(["noise", "--config", "x"]).workers == 16
    wd = tmp_path / "wd"
    il.synthetic_workdir(wd, 1)
    base = ["--workdir", str(wd), "--config-file", str(write_cfg_file(tmp_path / "cfg.yaml", False))]
    # 快取是空的：--cache-only 以代碼 4 結束，不呼叫 API、不寫快取、不記帳
    assert il.main([*base, "run", "--stage", "dev", "--rung", "0", "--model", "haiku", "--config", "r0_v1", "--cache-only"]) == 4
    assert not (wd / "ledger.jsonl").exists() or (wd / "ledger.jsonl").read_text(encoding="utf-8") == ""
    assert not (wd / "cache.jsonl").exists() or (wd / "cache.jsonl").read_text(encoding="utf-8") == ""


# ---------------------------------------------------------------------------------------------
# 第三輪：system v3、position_history
# ---------------------------------------------------------------------------------------------

V2_HASHES = {  # 第二輪（第三輪改動之前）對 sentinel_row 的 prompt_hash：v2 的提示逐字不變
    0: "bbb9d1462078abf33c25009c57a835215d866045026c2b5363817615ee42869f", 1: "4aeaf0ecc91193d686b447c9de7ac6215c6465303c77041d5b7db6016f2e0477",
    2: "b61b7ee18b2969858d36d065f883b93f5b8a062c3e2041c0cc23eddbd2bec475", 3: "33af31072dea41398d1c99309e71fd96e7a1fded3536e90c2ea4671f10a09070",
    4: "dd13183f1a064a7ab6604117529216d56557baef80e7a43c43878e025e7d1e1d", 5: "e43a237efc6fd699b367b5e319b20a175b04a353c532325eb4b703b16a6bd820"}


def v3_cfgs() -> dict:
    out = {}
    for r in (3, 4, 5):
        extra = ("priors", "own_stats", "position_history") if r >= 4 else ("priors",)
        out[f"r{r}_v3"] = il.RungConfig(name=f"r{r}_v3", rung=r, template="info_ladder/forecast_v3", effort="high", max_tokens=16000, blocks=(*il.RUNG_BLOCKS[r], *extra))
    return out


def test_v1_and_v2_prompts_are_verbatim_unchanged_by_the_third_round():
    row = sentinel_row()
    repo = il.load_configs()
    for r in range(6):
        assert il.render_point(row, CFG[f"r{r}_v1"])[0].prompt_hash == V1_HASHES[r]
        assert il.render_point(row, v2_cfgs()[f"r{r}_v2"])[0].prompt_hash == V2_HASHES[r]
        assert il.render_point(row, repo[f"r{r}_v2"])[0].prompt_hash == V2_HASHES[r]
        assert "past orders in each position" not in il.render_point(row, repo[f"r{r}_v2"])[0].user


def test_v3_configs_load_and_system_v3_adds_two_neutral_sentences():
    repo = il.load_configs()
    assert {"r3_v3", "r4_v3", "r5_v3"} <= set(repo) and "r0_v3" not in repo
    for name, cfg in v3_cfgs().items():
        c = repo[name]
        assert c.template == "info_ladder/forecast_v3" and c.blocks == cfg.blocks and not c.final and c.effort == "high"
        v2 = repo[name.replace("_v3", "_v2")]
        assert tuple(b for b in c.blocks if b != "position_history") == v2.blocks and c.max_tokens == v2.max_tokens  # 其餘同 v2
    sys2 = "".join(il.render_point(sentinel_row(), v2_cfgs()["r4_v2"])[0].system)
    sys3 = "".join(il.render_point(sentinel_row(), v3_cfgs()["r4_v3"])[0].system)
    cut = sys3[sys3.index(" For Q3, if the customer"):sys3.index("\n\nYour answer is scored")]
    assert sys3.replace(cut, "") == sys2 and cut.count("For Q") == 2  # v3 = v2 加兩句
    assert "For Q3" in sys3 and "For Q4" in sys3 and "For Q3" not in sys2


def test_position_history_only_at_rungs_4_and_5_and_text():
    def doc(rung, blocks):
        return {"configs": {"x": {"rung": rung, "template": "info_ladder/forecast_v3", "blocks": blocks}}}

    for r in range(6):
        blocks = [*il.RUNG_BLOCKS[r], "position_history"]
        if r >= 4:
            assert il.parse_configs(doc(r, blocks))["x"].blocks[-1] == "position_history"
        else:
            with pytest.raises(ValueError):
                il.parse_configs(doc(r, blocks))
    row = sentinel_row()
    for name, cfg in v3_cfgs().items():
        t = il.render_point(row, cfg)[0].user
        assert ("# This customer's past orders in each position held" in t) == (cfg.rung >= 4)
    t4 = il.render_point(row, v3_cfgs()["r4_v3"])[0].user
    first = row["ctx"]["holdings"][0]["code"]
    assert f"- {first}: bought in 4 weeks, sold in 1 weeks; last purchase 2 weeks before week 0; last sale never" in t4
    assert [h["code"] for h in row["ctx"]["holdings"]] == re.findall(r"^- ([SFB]\d{3}): bought in", t4, re.M)  # 依持股區塊的次序
    bad = il.RungConfig(name="b", rung=4, template="info_ladder/forecast_v2", effort="high", max_tokens=100, blocks=(*il.RUNG_BLOCKS[4], "position_history"))
    with pytest.raises(ValueError):  # v2 模板沒有宣告這個區塊
        il.render_point(row, bad)
    no_ctx = json.loads(json.dumps(row))
    del no_ctx["ctx"]["pos_hist"]
    with pytest.raises(KeyError):
        il.render_point(no_ctx, v3_cfgs()["r4_v3"])


def test_position_history_hand_computed_and_does_not_see_the_future():
    lines = [L(3, "BUY", 2, "fund", 10.0), L(5, "SELL", 1, "stock", 10.0), L(9, "BUY", 2, "fund", 10.0), L(9, "SELL", 2, "fund", 5.0), L(12, "BUY", 3, "bond", 10.0), L(18, "SELL", 1, "stock", 1.0)]
    assets = {"A": 1, "B": 2, "C": 3, "D": 4}
    h = il.position_history(lines, 20, assets)
    assert h["A"] == {"buy_weeks": 0, "sell_weeks": 2, "last_buy": None, "last_sell": 2}
    assert h["B"] == {"buy_weeks": 2, "sell_weeks": 1, "last_buy": 11, "last_sell": 11}
    assert h["C"] == {"buy_weeks": 1, "sell_weeks": 0, "last_buy": 8, "last_sell": None}
    assert h["D"] == {"buy_weeks": 0, "sell_weeks": 0, "last_buy": None, "last_sell": None}  # 從沒交易過的持股
    assert il.position_history(lines + [L(21, "SELL", 3, "bond", 1.0), L(30, "BUY", 4, "x", 1.0)], 20, assets) == h  # 第 t 週以後的訂單不算
    # 整條：訂單簿改掉 t 之後的訂單，ctx 與提示都不變
    held = ["S001", "B002"]
    mk = lambda variant: il.ladder_ctx_from_book(make_book(variant), 0, 20, ["S000", "S001", "B002", "F003"], ["x"] * 4, np.array([0, 0, 2, 1]), held)  # noqa: E731
    base = mk("base")
    assert base["pos_hist"]["S001"] == {"buy_weeks": 0, "sell_weeks": 1, "last_buy": None, "last_sell": 15} and base["pos_hist"]["B002"]["buy_weeks"] == 2
    for variant in ("future_changed", "future_extra_buy_same_asset"):
        assert mk(variant) == base
    rb, ro = row_with_book(make_book()), row_with_book(make_book("future_changed"))
    rb["ctx"]["pos_hist"] = ro["ctx"]["pos_hist"] = base["pos_hist"]
    rb["ctx"]["holdings"] = ro["ctx"]["holdings"] = [{"code": c, "desc": "x", "eur": 1.0, "share": 0.5, "ret": 0.0, "age_wk": 1.0} for c in held]
    for cfg in v3_cfgs().values():
        assert il.render_point(rb, cfg)[0].prompt_hash == il.render_point(ro, cfg)[0].prompt_hash
