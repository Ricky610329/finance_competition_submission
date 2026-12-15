"""scripts/experiments/far_agent.py 與 far_agent_export.py（FAR-Trans 階段 7：代理人 vs 簡單規則 vs 模型，與整合）的測試。
全部用合成資料，不打網路、不花錢（呼叫端用替身）。
涵蓋：截斷對所有臂一視同仁、備用分數（L0）、剖析規則、地板與正規化、遮蔽（沒有 ISIN、真實日期）、A 臂的 prompt 不含模型輸出、
AM 去掉模型區塊 = A、prompt 不依賴實際結果、抽樣先固定、階段閘、花費上限與快取續跑、校準、判定、匯出端的因果性。
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_agent as fa  # noqa: E402
import far_agent_export as fx  # noqa: E402
import far_joint as fj  # noqa: E402

NC, NH = 15, 4
CAND = [f"{'SFB'[i % 3]}{i:03d}" for i in range(NC)]
HOLD = [CAND[i] for i in (1, 4, 7, 10)]
ISIN_RE = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}\d\b")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b|(?<![\d,.])(19|20)\d{2}(?![\d,])")


def dirichlet(rng, n):
    return rng.dirichlet(np.ones(n)).tolist()


def make_row(seed=0, nc=NC, nh=NH, truth=None, rid=1):
    rng = np.random.default_rng(seed)
    cands, hold = CAND[:nc], HOLD[:nh]

    def tier():
        return {"S2": dirichlet(rng, 3), "S3": dirichlet(rng, nc + 3), "S4": dirichlet(rng, 5), "S5": dirichlet(rng, nh + 1) if nh else [1.0], "S6": [dirichlet(rng, 3) for _ in range(nh)]}

    t = truth or {"S2": "both", "S3": cands[2], "S4": 3, "S5": hold[0] if nh else "OTHER_SELL", "S6": 1 if nh else None}
    ctx = {"tenure_wk": 100 + seed, "weeks_since_last": 2.0, "act_13w": 4, "act_52w": 10, "n_hold": nh,
           "orders": [{"w": -2, "side": "BUY", "code": cands[0], "desc": "stock, Technology", "eur": 2023.0}, {"w": -1, "side": "SELL", "code": cands[1], "desc": "fund, Bond", "eur": 1234.0}], "older": None,
           "holdings": [{"code": c, "desc": "stock, Utilities", "eur": 5000.0 - 100 * i, "share": 0.25, "ret": 0.05, "age_wk": 10.0} for i, c in enumerate(hold)],
           "own_class": [3, 2, 1], "own_amount": [1, 2, 3, 0, 0], "own_frac": [1, 1, 0],
           "market": {"weekly": [0.01] * 13, "ret_4w": 0.04, "ret_13w": 0.13},
           "cands": [{"code": c, "desc": "stock, Energy", "pop4": 10 - i % 5, "pop_rank": i < 8, "own": ({"nbuy": 2, "nsell": 1, "last_w": -3, "held": True} if i == 1 else None)} for i, c in enumerate(cands[:12])], "n_cand": nc}
    return {"id": rid, "cid": 5, "week": 100 + rid, "cluster": rid, "split": 1, "truth": t, "cands": cands, "hold": hold, "tiers": {"R": tier(), "M": tier()}, "ctx": ctx}


def make_meta():
    return {"bins_eur": [598, 1403, 2972, 7300], "L0": {"S2": [0.45, 0.4, 0.15], "S3": {"q": 0.1, "shares": [0.5, 0.1, 0.4]}, "S4": [0.2] * 5, "S5": {"q": 0.02}, "S6": [0.3, 0.1, 0.6]},
            "asset_desc": {c: "stock, Energy" for c in CAND}}


# ---------------------------------------------------------------------------------------------
# 截斷、展開、地板、計分器
# ---------------------------------------------------------------------------------------------


def test_truncate_keeps_mass_other_mass_and_uniform_remainder():
    row = make_row(1)
    fc = fa.truncate_tier(row, "M")
    p3 = np.array(row["tiers"]["M"]["S3"])
    assert len(fc["S3"]["named"]) == fa.K_NAMED
    top = set(np.argsort(-p3[:NC])[:fa.K_NAMED])
    assert {row["cands"][i] for i in top} == set(fc["S3"]["named"])
    assert np.allclose(fc["S3"]["oth"], p3[NC:])
    assert fc["S3"]["other"] == pytest.approx(p3[:NC].sum() - sum(fc["S3"]["named"].values()))
    v = fa.expand_stage("S3", fc, row)
    assert v.sum() == pytest.approx(1.0)
    rest = [i for i, c in enumerate(row["cands"]) if c not in fc["S3"]["named"]]
    assert np.allclose(v[rest], v[rest][0])  # 其餘候選均勻
    assert np.allclose(v[NC:], p3[NC:])
    assert len(v) == NC + 3


def test_truncate_noop_when_fewer_than_ten_and_s5_all_named():
    row = make_row(2, nc=8)
    fc = fa.truncate_tier(row, "R")
    assert len(fc["S3"]["named"]) == 8 and fc["S3"]["other"] == pytest.approx(0.0)
    v = fa.expand_stage("S3", fc, row)
    assert np.allclose(v, row["tiers"]["R"]["S3"])
    assert np.allclose(fa.expand_stage("S5", fa.truncate_tier(row, "R"), row), row["tiers"]["R"]["S5"])


def test_truncate_s5_and_s6_more_than_ten_holdings(monkeypatch):
    codes = [f"S{i:03d}" for i in range(14)]
    rng = np.random.default_rng(3)
    s6 = rng.dirichlet(np.ones(3), size=14)
    row = {"id": 1, "cands": codes[:5], "hold": codes, "truth": {"S2": "sell_only", "S3": None, "S4": None, "S5": codes[12], "S6": 2},
           "tiers": {"M": {"S2": dirichlet(rng, 3), "S3": dirichlet(rng, 8), "S4": dirichlet(rng, 5), "S5": dirichlet(rng, 15), "S6": s6.tolist()}}}
    fc = fa.truncate_tier(row, "M")
    assert len(fc["S5"]["named"]) == 10 and len(fc["S6"]["named"]) == 10
    named = set(fc["S5"]["named"])
    rest = [i for i, c in enumerate(codes) if c not in named]
    assert np.allclose(fc["S6"]["other"], s6[rest].mean(0))
    v5 = fa.expand_stage("S5", fc, row)
    assert v5.sum() == pytest.approx(1.0) and np.allclose(v5[rest], v5[rest][0])
    v6 = fa.expand_stage("S6", fc, row)
    assert v6.shape == (14, 3) and np.allclose(v6[rest[0]], fc["S6"]["other"])


def test_tie_break_is_by_list_position():
    p = np.array([0.1, 0.3, 0.3, 0.3, 0.0])
    assert fa.top_order(p, 2).tolist() == [1, 2]


def test_finalize_floor_sum_and_zero_probability():
    v = fa.finalize(np.array([0.0, 0.5, 0.5]))
    assert sum(v) == pytest.approx(1.0, abs=1e-12) and min(v) >= fa.fj.EPS_FLOOR * 0.99
    w = fa.finalize(np.array([2.0, 1.0, 1.0]))  # 沒正規化的輸入也處理
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert fa.finalize(np.array([1.0])) == [pytest.approx(1.0)]


def test_all_arms_use_same_scorer_and_floor():
    """四個臂都走 expand_forecast → finalize → fj.score_record；同一個預測不管從哪個臂來，分數相同。"""
    row = make_row(4)
    m_fc = fa.truncate_tier(row, "M")
    a = fa.score_vectors(row, fa.expand_forecast(m_fc, row))
    b = fa.tier_scores(row, "M", truncated=True)
    assert a == b
    # 手算：S3 實際結果的對數機率
    v = fa.finalize(fa.expand_stage("S3", m_fc, row))
    assert a["S3"] == pytest.approx(math.log(v[fa.choices3(row).index(row["truth"]["S3"])]))
    # cond = S2..S6 依序加總
    cond = 0.0
    for s in fa.STAGES5:
        cond = cond + a[s]
    assert a["cond"] == cond


def test_scorer_skips_inapplicable_stages_and_handles_zero_holdings():
    row = make_row(5, nh=0, truth={"S2": "buy_only", "S3": CAND[3], "S4": 2, "S5": None, "S6": None})
    sc = fa.tier_scores(row, "R")
    assert set(sc) == {"S2", "S3", "S4", "cond"}
    row2 = make_row(6, nh=0, truth={"S2": "sell_only", "S3": None, "S4": None, "S5": "OTHER_SELL", "S6": None})
    sc2 = fa.tier_scores(row2, "M")
    assert sc2["S5"] == pytest.approx(0.0, abs=1e-9)  # 沒有持股：確定 OTHER_SELL，分數 0
    assert "S6" not in sc2


def test_truncated_vs_full_differs_only_through_truncation():
    row = make_row(7, nc=8)  # 少於 10 個候選：截斷不改變任何東西
    assert fa.tier_scores(row, "M", truncated=True)["cond"] == pytest.approx(fa.tier_scores(row, "M", truncated=False)["cond"], abs=1e-9)


def test_l0_forecast_matches_phase6_formula():
    row = make_row(8)
    meta = make_meta()
    fc = fa.l0_forecast(row, meta)
    v3 = fa.expand_stage("S3", fc, row)
    assert np.allclose(v3[:NC], 0.9 / NC) and np.allclose(v3[NC:], 0.1 * np.array([0.5, 0.1, 0.4]))
    v5 = fa.expand_stage("S5", fc, row)
    assert np.allclose(v5[:NH], 0.98 / NH) and v5[NH] == pytest.approx(0.02)
    v6 = fa.expand_stage("S6", fc, row)
    assert np.allclose(v6, [0.3, 0.1, 0.6])
    z = make_row(9, nh=0)
    assert fa.expand_stage("S5", fa.l0_forecast(z, meta), z).tolist() == [1.0]


def test_kl_zero_when_am_equals_model():
    row = make_row(10)
    assert all(v == pytest.approx(0.0, abs=1e-12) for v in fa.kl_movement(row, fa.truncate_tier(row, "M")).values())
    other = fa.truncate_tier(row, "R")
    assert fa.kl_movement(row, other)["S3"] > 0


# ---------------------------------------------------------------------------------------------
# 剖析
# ---------------------------------------------------------------------------------------------


def good_json(row, scale=1.0):
    return fa.mock_json(row, "A", np.random.default_rng(0))


def test_parse_valid_response():
    row = make_row(11)
    parsed, info = fa.parse_response(json.dumps(good_json(row)), row, {c["code"] for c in row["ctx"]["cands"]})
    assert info["json_ok"] and not info["stages_invalid"] and not info["renormalised"]
    assert set(parsed) == set(fa.STAGES5) and all(parsed[s] is not None for s in fa.STAGES5)
    fc, fb = fa.assemble_forecast(parsed, row, make_meta())
    assert fb == []
    v = fa.expand_stage("S3", fc, row)
    assert v.sum() == pytest.approx(1.0)


def test_parse_fenced_and_garbage():
    row = make_row(12)
    allowed = {c["code"] for c in row["ctx"]["cands"]}
    txt = "```json\n" + json.dumps(good_json(row)) + "\n```"
    _, info = fa.parse_response(txt, row, allowed)
    assert info["json_ok"] and info["fence"]
    for bad in ("", "not json", "[1,2,3]", '{"S2": '):
        parsed, info = fa.parse_response(bad, row, allowed)
        assert not info["json_ok"] and all(parsed[s] is None for s in fa.STAGES5)


def test_parse_renormalises_and_rejects():
    row = make_row(13)
    allowed = {c["code"] for c in row["ctx"]["cands"]}
    j = good_json(row)
    j["S2"] = {"buy_only": 0.6, "sell_only": 0.6, "both": 0.6}  # 總和 1.8：在可接受範圍 → 正規化並記錄
    j["S4"] = {"bin1": 5, "bin2": 5, "bin3": 5, "bin4": 5, "bin5": 5}  # 總和 25：無效
    j["S6"]["other_holdings"]["full"] = -0.1  # 負值：S6 無效
    parsed, info = fa.parse_response(json.dumps(j), row, allowed)
    assert "S2" in info["renormalised"] and np.allclose(parsed["S2"], 1 / 3)
    assert parsed["S4"] is None and "S4" in info["stages_invalid"]
    assert parsed["S6"] is None and "S6" in info["stages_invalid"]


def test_parse_unknown_duplicate_and_excess_codes():
    row = make_row(14)
    allowed = {c["code"] for c in row["ctx"]["cands"]}
    j = good_json(row)
    j["S3"]["assets"] = [{"code": "ZZZ999", "p": 0.2}, {"code": CAND[0], "p": 0.2}, {"code": CAND[0], "p": 0.1}] + [{"code": c, "p": 0.01} for c in CAND[1:12]]
    j["S3"]["other_candidates"] = 0.1
    parsed, info = fa.parse_response(json.dumps(j), row, allowed)
    assert info["unknown_codes"] >= 1 and info["duplicate_codes"] == 1 and info["excess_named"] >= 1
    s3 = parsed["S3"]
    assert len(s3["named"]) <= fa.K_NAMED and "ZZZ999" not in s3["named"]
    assert s3["other"] + sum(s3["named"].values()) + s3["oth"].sum() == pytest.approx(1.0)


def test_parse_zero_holdings_is_deterministic():
    row = make_row(15, nh=0, truth={"S2": "buy_only", "S3": CAND[1], "S4": 1, "S5": None, "S6": None})
    j = good_json(row)
    parsed, info = fa.parse_response(json.dumps(j), row, {c["code"] for c in row["ctx"]["cands"]})
    assert parsed["S5"] == {"named": {}, "other": 0.0, "sell": 1.0} and parsed["S6"] is None
    fc, fb = fa.assemble_forecast(parsed, row, make_meta())
    assert fb == [] and fc["S6"] is None


def test_assemble_replaces_invalid_stage_with_l0():
    row = make_row(16)
    j = good_json(row)
    j["S2"] = {"buy_only": 0, "sell_only": 0, "both": 0}
    parsed, info = fa.parse_response(json.dumps(j), row, {c["code"] for c in row["ctx"]["cands"]})
    fc, fb = fa.assemble_forecast(parsed, row, make_meta())
    assert fb == ["S2"] and np.allclose(fc["S2"], [0.45, 0.4, 0.15])


def test_output_schema_is_strict_object():
    sc = fa.output_schema()
    assert sc["additionalProperties"] is False and set(sc["required"]) == set(fa.STAGES5)
    json.dumps(sc)


# ---------------------------------------------------------------------------------------------
# prompt：遮蔽、A 不含模型輸出、AM 去掉模型區塊 = A、不依賴實際結果
# ---------------------------------------------------------------------------------------------


def test_prompt_has_no_isin_and_no_real_dates():
    row = make_row(17)
    meta = make_meta()
    for arm in ("A", "AM"):
        p = fa.render_prompt(row, arm, meta)
        text = "\n".join(p.system) + "\n" + p.user
        assert not ISIN_RE.search(text), arm
        assert not DATE_RE.search(text), arm
    # 金額 "2,023" 不被誤判成年份，真正的年份會被抓到
    assert "2,023" in fa.render_prompt(row, "A", meta).user
    assert not DATE_RE.search("amount 2,023 EUR") and DATE_RE.search("in 2023") and DATE_RE.search("2022-03-14")


def test_arm_a_prompt_has_no_model_output():
    row = make_row(18)
    meta = make_meta()
    a = fa.render_prompt(row, "A", meta)
    assert "statistical model" not in a.user and "statistical model" not in "\n".join(a.system)
    other = json.loads(json.dumps(row))
    rng = np.random.default_rng(99)
    for t in ("R", "M"):
        other["tiers"][t] = {"S2": dirichlet(rng, 3), "S3": dirichlet(rng, NC + 3), "S4": dirichlet(rng, 5), "S5": dirichlet(rng, NH + 1), "S6": [dirichlet(rng, 3) for _ in range(NH)]}
    assert fa.render_prompt(other, "A", meta).prompt_hash == a.prompt_hash  # 換掉 R、M 的向量，A 的 prompt 不變
    assert fa.render_prompt(other, "AM", meta).prompt_hash != fa.render_prompt(row, "AM", meta).prompt_hash  # AM 會跟著模型走


def test_am_minus_model_block_equals_a():
    row = make_row(19)
    meta = make_meta()
    a, am = fa.render_prompt(row, "A", meta), fa.render_prompt(row, "AM", meta)
    block = fa.block_model(row, fa.truncate_tier(row, "M"), meta["asset_desc"])
    assert am.system == a.system
    assert am.user.replace("# A statistical model's estimate\n\n" + block + "\n\n", "") == a.user


def test_prompt_does_not_depend_on_outcomes():
    row = make_row(20)
    meta = make_meta()
    scrambled = json.loads(json.dumps(row))
    scrambled["truth"] = {"S2": "buy_only", "S3": CAND[9], "S4": 0, "S5": "OTHER_SELL", "S6": None}
    for arm in ("A", "AM"):
        assert fa.render_prompt(row, arm, meta).prompt_hash == fa.render_prompt(scrambled, arm, meta).prompt_hash


def test_every_row_gets_all_five_questions_regardless_of_truth():
    """prompt 對每一列都問 Q1 到 Q5（不因為實際沒買／沒賣而少問），所以區塊的有無不洩漏結果。"""
    meta = make_meta()
    for tr in ({"S2": "buy_only", "S3": CAND[1], "S4": 1, "S5": None, "S6": None}, {"S2": "sell_only", "S3": None, "S4": None, "S5": HOLD[0], "S6": 0}):
        row = make_row(21, truth=tr)
        p = fa.render_prompt(row, "AM", meta)
        for q in ("Q1:", "Q2 (main purchase", "Q3 (amount", "Q4 (main sale", "Q5 (share sold"):
            assert q in p.user


def test_template_digest_and_versions():
    assert len(fa.template_digest()) == 64
    p = fa.render_prompt(make_row(22), "A", make_meta())
    assert set(p.versions) == {"far_agent/forecast.system", "far_agent/forecast.user"}


def test_allowed_codes_include_model_top10_only_for_am():
    row = make_row(23)
    a, am = fa.allowed_codes(row, "A"), fa.allowed_codes(row, "AM")
    assert a <= am and am - a <= set(fa.truncate_tier(row, "M")["S3"]["named"])


# ---------------------------------------------------------------------------------------------
# 抽樣、階段閘、花費上限、快取
# ---------------------------------------------------------------------------------------------


def test_draw_sample_one_per_cluster_deterministic_and_prefix():
    ids = np.arange(100)
    cl = ids // 4  # 25 群，每群 4 列
    s1, s2 = fa.draw_sample(ids, cl, 7), fa.draw_sample(ids, cl, 7)
    assert s1 == s2 and len(s1) == 25 and len({cl[i] for i in s1}) == 25
    assert fa.draw_sample(ids, cl, 7, 10) == s1[:10]  # N 較小 = 取前綴
    assert fa.draw_sample(ids, cl, 8) != s1


def test_draw_sample_is_size_biased_towards_big_clusters():
    ids = np.arange(1010)
    cl = np.r_[np.zeros(1000, int), np.arange(1, 11)]  # 一個很大的群與 10 個單列群
    firsts = [fa.draw_sample(ids, cl, s, 1)[0] for s in range(200)]
    assert np.mean([cl[i] == 0 for i in firsts]) > 0.9


def test_sha256_json_stable():
    assert fa.sha256_json({"seed": 1, "ids": [1, 2]}) == fa.sha256_json({"ids": [1, 2], "seed": 1})


def test_check_pinned_refuses_when_unset_or_mismatch(tmp_path, monkeypatch):
    import gzip

    exp = tmp_path / "e.gz"
    with gzip.open(exp, "wb") as f:
        f.write(b"x")
    smp = {"seed": 1, "n": 2, "ids": [1, 2], "sha256": fa.sha256_json({"seed": 1, "ids": [1, 2]})}
    monkeypatch.setattr(fa, "PINNED", None)
    assert fa.check_pinned(smp, exp)
    good = {"template_digest": fa.template_digest(), "model": fa.MODEL, "effort": fa.EFFORT, "prompt_id": fa.PROMPT_ID, "n": 2, "seed": 1, "sample_sha256": smp["sha256"], "export_test_sha256": fa.sha256_gz(exp)}
    monkeypatch.setattr(fa, "PINNED", good)
    assert fa.check_pinned(smp, exp) == []
    monkeypatch.setattr(fa, "PINNED", {**good, "n": 3})
    assert fa.check_pinned(smp, exp)
    monkeypatch.setattr(fa, "PINNED", good)
    assert fa.check_pinned({**smp, "ids": [1, 3]}, exp)  # 樣本被改過


def test_stage_test_refuses_without_confirm_or_with_quick(monkeypatch):
    for argv in (["--stage", "test"], ["--stage", "test", "--confirm-final", "--quick"]):
        monkeypatch.setattr(sys, "argv", ["far_agent.py", *argv])
        with pytest.raises(SystemExit):
            fa.main()


def test_stage_test_refuses_when_not_pinned_and_makes_no_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    monkeypatch.setattr(fa, "PINNED", None)
    import gzip

    with gzip.open(tmp_path / "export_test.jsonl.gz", "wb") as f:
        f.write(b"x")
    (tmp_path / "sample_test.json").write_text(json.dumps({"seed": 1, "n": 1, "ids": [1], "sha256": "x"}), encoding="utf-8")
    monkeypatch.setattr(fa, "live_call", lambda *a, **k: pytest.fail("不該呼叫 API"))
    monkeypatch.setattr(sys, "argv", ["far_agent.py", "--stage", "test", "--confirm-final"])
    assert fa.main() == 2
    assert "拒絕" in capsys.readouterr().out


def write_fake_export(path_dir: Path, split: int, n=3, pre=""):
    import gzip

    rows = []
    for i in range(n):
        r = make_row(100 + i, rid=i + 1)
        r["split"] = split
        ctx = r.pop("ctx")
        rows.append((r, ctx))
    with gzip.open(path_dir / f"{pre}export_val.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"meta": make_meta()}) + "\n")
        for r, _ in rows:
            f.write(json.dumps(r) + "\n")
    (path_dir / f"{pre}ctx_val.json").write_text(json.dumps({str(r["id"]): c for r, c in rows}), encoding="utf-8")
    (path_dir / f"{pre}sample_val.json").write_text(json.dumps({"seed": 1, "ids": [r["id"] for r, _ in rows]}), encoding="utf-8")


def test_pilot_and_val_assert_never_touch_split2(tmp_path, monkeypatch):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    write_fake_export(tmp_path, split=1)
    meta, rows, smp = fa.select_rows("pilot", 3, False)
    assert len(rows) == 3
    write_fake_export(tmp_path, split=2)
    for stage in ("pilot", "val"):
        with pytest.raises(AssertionError):
            fa.select_rows(stage, 3, False)


def fake_live(calls, valid=True):
    def f(prompt):
        calls.append(prompt.prompt_hash)
        return {"text": json.dumps(good_json(None_row)) if valid else "not json", "stop_reason": "end_turn", "seconds": 0.1, "usage": {"input": 1000, "output": 2000, "cache_read": 0, "cache_write": 0}}
    return f


None_row = make_row(30)


def test_cache_resume_does_not_rebill_and_cap_stops(tmp_path, monkeypatch):
    rows = [make_row(40 + i, rid=i + 1) for i in range(4)]
    meta = make_meta()
    calls: list[str] = []

    def live(prompt):
        calls.append(prompt.prompt_hash)
        row = next(r for r in rows if fa.render_prompt(r, "A", meta).prompt_hash == prompt.prompt_hash)
        return {"text": json.dumps(fa.mock_json(row, "A", np.random.default_rng(1))), "stop_reason": "end_turn", "seconds": 0.1, "usage": {"input": 1000, "output": 2000, "cache_read": 0, "cache_write": 0}}

    monkeypatch.setattr(fa, "live_call", live)
    ledger, cache = fa.Ledger(tmp_path / "l.jsonl"), fa.Cache(tmp_path / "c.jsonl")
    res = fa.run_arm_rows(rows, "A", meta, cache, ledger, "step1", mock=False, workers=2, chunk=2)
    assert len(calls) == 4 and all(not r.info["row_invalid"] for r in res.values())
    spent = ledger.spent("step1")
    assert spent == pytest.approx(4 * (1000 * 0.10 + 2000 * 0.50) / 1e6)
    # 重跑：新的 Ledger／Cache 物件從檔案讀回，完全不再呼叫、不再計費
    ledger2, cache2 = fa.Ledger(tmp_path / "l.jsonl"), fa.Cache(tmp_path / "c.jsonl")
    fa.run_arm_rows(rows, "A", meta, cache2, ledger2, "step1", mock=False, workers=2, chunk=2)
    assert len(calls) == 4 and ledger2.spent("step1") == pytest.approx(spent)
    # 上限：把上限壓到剛好用完，下一批預估會超過 → 拒絕送出
    monkeypatch.setitem(fa.CAP, "step1", spent)
    more = [make_row(60 + i, rid=10 + i) for i in range(2)]
    with pytest.raises(fa.SpendCapReached):
        fa.run_arm_rows(more, "A", meta, cache2, ledger2, "step1", mock=False, workers=2, chunk=2)
    assert len(calls) == 4


def test_invalid_twice_falls_back_to_l0_and_never_drops_rows(tmp_path, monkeypatch):
    rows = [make_row(70 + i, rid=i + 1) for i in range(3)]
    meta = make_meta()
    n_calls = []

    def live(prompt):
        n_calls.append(1)
        return {"text": "oops", "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 10, "output": 10, "cache_read": 0, "cache_write": 0}}

    monkeypatch.setattr(fa, "live_call", live)
    ledger, cache = fa.Ledger(tmp_path / "l.jsonl"), fa.Cache(tmp_path / "c.jsonl")
    res = fa.run_arm_rows(rows, "A", meta, cache, ledger, "step1", mock=False, workers=2)
    assert len(res) == 3 and len(n_calls) == 6  # 每列一次嘗試加一次重試
    for r in rows:
        x = res[r["id"]]
        assert x.info["row_invalid"] and x.info["attempts"] == 2 and x.info["fallback_stages"] == list(fa.STAGES5)
        assert fa.score_vectors(r, fa.expand_forecast(x.forecast, r))["cond"] == pytest.approx(fa.score_vectors(r, fa.expand_forecast(fa.l0_forecast(r, meta), r))["cond"])
    # 重試用自己的快取鍵：重跑不會再呼叫
    fa.run_arm_rows(rows, "A", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "step1", mock=False, workers=2)
    assert len(n_calls) == 6


def test_retry_succeeds_second_time(tmp_path, monkeypatch):
    rows = [make_row(80, rid=1)]
    meta = make_meta()
    seen = []

    def live(prompt):
        seen.append(1)
        txt = "bad" if len(seen) == 1 else json.dumps(fa.mock_json(rows[0], "A", np.random.default_rng(2)))
        return {"text": txt, "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 10, "output": 10, "cache_read": 0, "cache_write": 0}}

    monkeypatch.setattr(fa, "live_call", live)
    res = fa.run_arm_rows(rows, "A", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "step1", mock=False, workers=1)
    assert not res[1].info["row_invalid"] and res[1].info["attempts"] == 2 and len(seen) == 2


def test_mock_run_end_to_end_report(tmp_path):
    rows = [make_row(90 + i, rid=i + 1) for i in range(12)]
    for i, r in enumerate(rows):
        r["week"] = 100 + i
    meta = make_meta()
    cache, ledger = fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl")
    results = {a: fa.run_arm_rows(rows, a, meta, cache, ledger, "step1", mock=True, workers=2) for a in fa.ARMS}
    rep = fa.build_report(rows, results, None, reps=200, crossfit=True)
    assert rep["n_rows"] == 12 and set(rep["comparisons"]["calibrated"]) == {"H1_A_vs_R", "H2a_AM_vs_M", "H2b_AM_vs_Mfull", "H3_AM_vs_A", "interpretation_H2"}
    assert rep["comparisons"]["calibrated"]["H1_A_vs_R"]["verdict"]["verdict"] in {"成功", "未達門檻", "無法判定", "較差"}
    json.dumps(fa.jf(rep))


# ---------------------------------------------------------------------------------------------
# 校準、比較、判定
# ---------------------------------------------------------------------------------------------


def test_calibration_identity_when_already_calibrated_and_flattens_overconfidence():
    rng = np.random.default_rng(0)
    rows, fcs = [], []
    for i in range(300):
        row = make_row(1000 + i, rid=i + 1)
        true_p = np.array(row["tiers"]["M"]["S2"])
        y = int(rng.choice(3, p=true_p))
        row["truth"] = {"S2": fa.S2_NAMES[y], "S3": None, "S4": None, "S5": None, "S6": None}
        row["week"] = i
        sharp = true_p ** 3
        sharp /= sharp.sum()  # 過度自信的預測
        rows.append(row)
        fcs.append({"S2": sharp})
        rows[-1]["_true"] = true_p
    cal = fa.fit_calibration(rows, [{**f} for f in fcs])
    assert cal["S2"][0] < 1.0  # τ < 1：把過度自信拉回
    ok = fa.fit_calibration(rows, [{"S2": r["_true"]} for r in rows])
    assert ok["S2"][0] >= 0.9


def test_crossfit_uses_other_parity_only():
    rows = [make_row(2000 + i, rid=i + 1) for i in range(20)]
    for i, r in enumerate(rows):
        r["week"] = i
        r["truth"] = {"S2": "both", "S3": None, "S4": None, "S5": None, "S6": None}
    fcs = [{"S2": np.array([0.2, 0.2, 0.6])} for _ in rows]
    cs = fa.crossfit_calibration(rows, fcs)
    assert len(cs) == 20 and all(set(c) == set(fa.STAGES5) for c in cs)


def test_boot_rel_and_verdicts():
    rng = np.random.default_rng(1)
    ref = rng.normal(4.0, 1.0, 400)
    new = ref - 0.3 + rng.normal(0, 0.2, 400)
    c = fa.boot_rel(ref, new, reps=500)
    assert c["diff"] == pytest.approx(0.3, abs=0.05) and c["rel_ci"][0] > 0
    assert fa.verdict_superiority(c)["verdict"] == "成功" and fa.verdict_integration(c)["verdict"] == "成功"
    same = fa.boot_rel(ref, ref + rng.normal(0, 0.05, 400), reps=500)
    assert fa.verdict_superiority(same)["verdict"] == "未達門檻" and fa.verdict_integration(same)["verdict"] == "未達門檻"
    worse = fa.boot_rel(ref, ref + 1.0 + rng.normal(0, 0.2, 400), reps=500)
    assert fa.verdict_superiority(worse)["verdict"] == "較差" and fa.verdict_integration(worse)["verdict"] == "較差"
    wide = fa.boot_rel(ref[:8], ref[:8] + rng.normal(0, 3, 8), reps=500)
    assert fa.verdict_integration(wide)["verdict"] in {"無法判定", "較差", "未達門檻", "成功"}
    assert {fa.verdict_superiority({"rel": 0.01, "rel_ci": [-0.05, 0.07]})["verdict"]} == {"無法判定"}


def test_boot_rel_is_paired_and_seeded():
    a = np.arange(50, dtype=float) + 5
    b = a - 0.1
    x, y = fa.boot_rel(a, b, reps=300), fa.boot_rel(a, b, reps=300)
    assert x == y and x["diff_ci"][0] > 0 and x["diff_ci"][1] < 0.11


def test_sample_size_formula():
    assert fa.n_for_half_width(2.0, 0.10) == math.ceil((1.96 * 2.0 / 0.1) ** 2)
    assert fa.half_width(2.0, 1537) == pytest.approx(0.1, abs=0.001)


def test_cost_uses_repo_prices():
    u = {"input": 1_000_000, "output": 1_000_000, "cache_read": 0, "cache_write": 0}
    assert fa.usage_cost(u) == pytest.approx(0.10 + 0.50)


# ---------------------------------------------------------------------------------------------
# 匯出端
# ---------------------------------------------------------------------------------------------


def test_unfloor_inverts_floor_mix():
    p = np.array([0.0, 0.2, 0.8])
    assert np.allclose(fx.unfloor(fj.floor_mix(p)), p, atol=1e-9)


def test_seg_softmax_sums_to_one_per_unit():
    s = np.array([1.0, 2.0, 3.0, 0.5, 0.5])
    u = np.array([0, 0, 0, 2, 2])
    p = fx.seg_softmax(s, u, 3, 1.0)
    assert p[:3].sum() == pytest.approx(1.0) and p[3:].sum() == pytest.approx(1.0) and p[3] == pytest.approx(0.5)


def test_pair_bg_matches_rank_prep_in_original_order():
    import far_next as fn

    u = np.array([0, 0, 0, 1, 1])
    key = np.array([1.0, 3.0, 3.0, 2.0, 5.0])
    prep = fn.RankPrep(u, [key], 2)
    b, g = fx.pair_bg(prep, 5)
    assert b.tolist() == [2, 0, 0, 1, 0] and g.tolist() == [1, 2, 2, 1, 1]


def make_book():
    # 客戶 0：第 3、5、9 週有交易；第 9 週是「未來」
    cid = np.array([0, 0, 0, 0, 1])
    week = np.array([0, 3, 5, 9, 4])
    isin = np.array([1, 2, 1, 2, 3])
    side = np.array([1, 1, 0, 1, 1], np.int8)
    eur = np.array([100.0, 200.0, 50.0, 999.0, 10.0])
    is_open = np.array([True, False, False, False, False])
    return fx.OrderBook(cid, week, isin, side, eur, is_open)


def test_order_history_is_causal_and_masked():
    book = make_book()
    codes = ["S000", "S001", "B002", "F003"]
    desc = ["x"] * 4
    cat_of = np.array([0, 0, 2, 1])
    a = fx.build_orders_ctx(book, 0, 6, codes, desc, cat_of)
    assert [(o["w"], o["code"]) for o in a["orders"]] == [(-3, "B002"), (-1, "S001")]  # 期初載入（is_open）不算訂單；第 9 週看不到
    # 未來的訂單不改變結果
    cid, week = np.append(book.cid, 0), np.append(book.week, 40)
    b2 = fx.OrderBook(cid, week, np.append(book.isin, 1), np.append(book.side, 1).astype(np.int8), np.append(book.eur, 5.0), np.append(book.is_open, False))
    assert fx.build_orders_ctx(b2, 0, 6, codes, desc, cat_of) == a
    assert all(not ISIN_RE.search(json.dumps(a)) for _ in [0])


def test_candidates_ctx_uses_only_past_and_candidate_set():
    d = pd.DataFrame({"week": [3, 5, 9], "isin": [1, 2, 7], "side": [1, 0, 1], "eur": [1.0, 1.0, 1.0], "is_open": [False, False, False]})
    d_past = d[d["week"] <= 6]
    codes = [f"S{i:03d}" for i in range(10)]
    pop = np.arange(10, dtype=float)
    out = fx.build_candidates_ctx(d_past, {2}, np.array([1, 2, 3, 4]), pop, codes, ["d"] * 10, 6)
    shown = [c["code"] for c in out["cands"]]
    assert shown[:4] == ["S004", "S003", "S002", "S001"]  # 人氣由高到低（只有 4 個候選）
    assert out["n_cand"] == 4 and "S007" not in shown  # 第 9 週才買的、不在候選集的資產看不到
    own = {c["code"]: c["own"] for c in out["cands"]}
    assert own["S001"]["nbuy"] == 1 and own["S002"]["held"] and own["S003"] is None


def test_stock_index_returns_ignore_crazy_moves():
    price = np.array([[10.0, 11.0, 5.0], [10.0, 10.0, 10.0], [1.0, 1.0, 1.0]])
    cat = np.array([0, 0, 2])
    r = fx.weekly_stock_index_returns(price, cat)
    assert r[0] == 0.0 and r[1] == pytest.approx(0.05) and r[2] == pytest.approx(0.0)  # 第 2 週的 −55% 被排除


# ---------------------------------------------------------------------------------------------
# 第二步的路徑（用假資料；絕不讀真實的 2022 檔）
# ---------------------------------------------------------------------------------------------


def write_fake_test_files(d: Path, n=6):
    import gzip

    rows, ctxs = [], {}
    for i in range(n):
        r = make_row(300 + i, rid=i + 1)
        r["split"] = 2
        r["week"] = 200 + i
        ctxs[str(r["id"])] = r.pop("ctx")
        rows.append(r)
    with gzip.open(d / "export_test.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"meta": make_meta()}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (d / "ctx_test.json").write_text(json.dumps(ctxs), encoding="utf-8")
    ids = [r["id"] for r in rows]
    (d / "sample_test.json").write_text(json.dumps({"seed": 1, "n": n, "ids": ids, "sha256": fa.sha256_json({"seed": 1, "ids": ids})}), encoding="utf-8")


def test_stage_test_mock_end_to_end_writes_tmp_and_not_docs(tmp_path, monkeypatch):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    monkeypatch.setattr(fa, "OUT_JSON", tmp_path / "docs_far_agent.json")
    write_fake_test_files(tmp_path)
    monkeypatch.setattr(sys, "argv", ["far_agent.py", "--stage", "test", "--confirm-final", "--mock", "--reps", "100", "--workers", "2"])
    assert fa.main() == 0
    tmp = tmp_path / "far_agent_test_mock.tmp.json"
    assert tmp.exists() and not (tmp_path / "docs_far_agent.json").exists()  # mock 不搬到 docs
    rep = json.loads(tmp.read_text(encoding="utf-8"))
    assert rep["stage"] == "test" and rep["n_rows"] == 6 and "population" in rep


def test_stage_test_refuses_real_run_when_sample_hash_tampered(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    write_fake_test_files(tmp_path)
    smp = json.loads((tmp_path / "sample_test.json").read_text(encoding="utf-8"))
    smp["ids"] = smp["ids"][:-1]  # 動過樣本
    (tmp_path / "sample_test.json").write_text(json.dumps(smp), encoding="utf-8")
    monkeypatch.setattr(fa, "live_call", lambda *a, **k: pytest.fail("不該呼叫 API"))
    monkeypatch.setattr(sys, "argv", ["far_agent.py", "--stage", "test", "--confirm-final"])
    assert fa.main() == 2
    assert "拒絕" in capsys.readouterr().out


def test_pinned_constants_are_consistent_with_repo_files():
    assert fa.PINNED is not None
    assert fa.PINNED["template_digest"] == fa.template_digest()
    assert fa.PINNED["model"] == fa.MODEL and fa.PINNED["effort"] == fa.EFFORT and fa.PINNED["prompt_id"] == fa.PROMPT_ID
    assert set(fa.PINNED["calibration"]) == {"A", "AM", "R", "M"}
    for arm in fa.PINNED["calibration"].values():
        assert set(arm) == set(fa.STAGES5) and all(t in fa.TAUS and l in fa.LAMS for t, l in arm.values())
    sp = fa.OUT_DIR / "sample_test.json"
    if sp.exists():  # 只讀列編號與雜湊（沒有任何結果）
        smp = json.loads(sp.read_text(encoding="utf-8"))
        assert smp["sha256"] == fa.PINNED["sample_sha256"] == fa.sha256_json({"seed": smp["seed"], "ids": smp["ids"]})
        assert smp["n"] == fa.PINNED["n"] == len(smp["ids"]) and smp["seed"] == fa.PINNED["seed"]


def test_pinned_ctx_hash_matches_file_if_present():
    cp = fa.OUT_DIR / "ctx_test.json"
    if cp.exists():  # 只比雜湊，不讀內容
        assert fa.sha256_file(cp) == fa.PINNED["ctx_test_sha256"]


def test_mock_refuses_real_2022_files(monkeypatch):
    monkeypatch.setattr(fa, "OUT_DIR", fa.DEFAULT_OUT_DIR)
    monkeypatch.setattr(sys, "argv", ["far_agent.py", "--stage", "test", "--confirm-final", "--mock"])
    with pytest.raises(SystemExit):
        fa.main()


def test_check_pinned_detects_changed_ctx_file(tmp_path, monkeypatch):
    import gzip

    exp, ctx = tmp_path / "e.gz", tmp_path / "ctx.json"
    with gzip.open(exp, "wb") as f:
        f.write(b"x")
    ctx.write_text("{}", encoding="utf-8")
    smp = {"seed": 1, "n": 2, "ids": [1, 2], "sha256": fa.sha256_json({"seed": 1, "ids": [1, 2]})}
    good = {"template_digest": fa.template_digest(), "model": fa.MODEL, "effort": fa.EFFORT, "prompt_id": fa.PROMPT_ID, "n": 2, "seed": 1, "sample_sha256": smp["sha256"],
            "export_test_sha256": fa.sha256_gz(exp), "ctx_test_sha256": fa.sha256_file(ctx)}
    monkeypatch.setattr(fa, "PINNED", good)
    assert fa.check_pinned(smp, exp, ctx) == []
    ctx.write_text('{"1": {}}', encoding="utf-8")
    assert fa.check_pinned(smp, exp, ctx)


def test_api_error_keeps_paid_results_and_resume_does_not_rebill(tmp_path, monkeypatch):
    rows = [make_row(500 + i, rid=i + 1) for i in range(4)]
    meta = make_meta()
    bad_hash = fa.render_prompt(rows[2], "A", meta).prompt_hash
    calls = []

    def live(prompt):
        calls.append(prompt.prompt_hash)
        if prompt.prompt_hash == bad_hash:
            raise ConnectionError("boom")
        row = next(r for r in rows if fa.render_prompt(r, "A", meta).prompt_hash == prompt.prompt_hash)
        return {"text": json.dumps(fa.mock_json(row, "A", np.random.default_rng(1))), "stop_reason": "end_turn", "seconds": 0.1, "usage": {"input": 100, "output": 100, "cache_read": 0, "cache_write": 0}}

    monkeypatch.setattr(fa, "live_call", live)
    ledger, cache = fa.Ledger(tmp_path / "l.jsonl"), fa.Cache(tmp_path / "c.jsonl")
    with pytest.raises(fa.CallFailures):
        fa.run_arm_rows(rows, "A", meta, cache, ledger, "step1", mock=False, workers=2, chunk=4)
    assert len(ledger.rows) == 3 and len(cache.data) == 3  # 三個成功的都已記帳、已快取
    n_before = len(calls)
    def live_ok(prompt):
        calls.append(prompt.prompt_hash)
        row = next(r for r in rows if fa.render_prompt(r, "A", meta).prompt_hash == prompt.prompt_hash)
        return {"text": json.dumps(fa.mock_json(row, "A", np.random.default_rng(1))), "stop_reason": "end_turn", "seconds": 0.1, "usage": {"input": 100, "output": 100, "cache_read": 0, "cache_write": 0}}

    monkeypatch.setattr(fa, "live_call", live_ok)
    res = fa.run_arm_rows(rows, "A", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "step1", mock=False, workers=2, chunk=4)
    assert len(calls) - n_before == 1 and len(res) == 4  # 續跑只重送失敗的那一個


def test_refusal_is_an_invalid_attempt_then_falls_back_to_l0(tmp_path, monkeypatch):
    import llm

    def refuse(*a, **k):
        raise llm.RefusalError("refused")

    monkeypatch.setattr(llm, "complete", refuse)
    rows = [make_row(600, rid=1)]
    meta = make_meta()
    res = fa.run_arm_rows(rows, "A", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "step1", mock=False, workers=1)
    x = res[1]
    assert x.info["row_invalid"] and x.info["attempts"] == 2 and x.info["fallback_stages"] == list(fa.STAGES5) and x.info["stop_reason"] == "refusal"


def test_identical_prompts_share_one_call(tmp_path, monkeypatch):
    rows = [make_row(700, rid=1), make_row(700, rid=2), make_row(701, rid=3)]  # 前兩列的 ctx 完全相同 → A 的 prompt 相同
    meta = make_meta()
    assert fa.render_prompt(rows[0], "A", meta).prompt_hash == fa.render_prompt(rows[1], "A", meta).prompt_hash
    calls = []

    def live(prompt):
        calls.append(prompt.prompt_hash)
        return {"text": json.dumps(fa.mock_json(rows[0], "A", np.random.default_rng(len(calls)))), "stop_reason": "end_turn", "seconds": 0.1, "usage": {"input": 10, "output": 10, "cache_read": 0, "cache_write": 0}}

    monkeypatch.setattr(fa, "live_call", live)
    res = fa.run_arm_rows(rows, "A", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "step1", mock=False, workers=2, chunk=8)
    assert len(calls) == 2 and set(res) == {1, 2, 3}
    assert np.allclose(res[1].forecast["S2"], res[2].forecast["S2"])  # 共用同一個回應


# ---------------------------------------------------------------------------------------------
# 修訂 A1、A2：標題對稱校準；H2 拆成 H2a（格式相同）與 H2b（對未截斷的 M）
# ---------------------------------------------------------------------------------------------


def mock_report(tmp_path, cal_final=None, crossfit=True, n=14):
    rows = [make_row(800 + i, rid=i + 1) for i in range(n)]
    for i, r in enumerate(rows):
        r["week"] = 100 + i
    meta = make_meta()
    cache, ledger = fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl")
    results = {a: fa.run_arm_rows(rows, a, meta, cache, ledger, "step1", mock=True, workers=2) for a in fa.ARMS}
    return rows, results, fa.build_report(rows, results, cal_final, reps=100, crossfit=crossfit)


def test_headline_h1_h2a_use_recalibrated_tiers_in_test_path(tmp_path):
    cal_final = {k: {s: (1.0, 0.0) for s in fa.STAGES5} for k in ("A", "AM", "R", "M")}
    cal_final["R"] = {s: (0.8, 0.05) for s in fa.STAGES5}
    cal_final["M"] = {s: (1.3, 0.02) for s in fa.STAGES5}
    rows, results, rep = mock_report(tmp_path, cal_final, crossfit=False)
    exp_r = float(fa.cond_nll(fa.scores_of(rows, [fa.truncate_tier(r, "R") for r in rows], cal_final["R"])).mean())
    exp_m = float(fa.cond_nll(fa.scores_of(rows, [fa.truncate_tier(r, "M") for r in rows], cal_final["M"])).mean())
    raw_r = float(fa.cond_nll(fa.scores_of(rows, [fa.truncate_tier(r, "R") for r in rows])).mean())
    assert abs(exp_r - raw_r) > 1e-6  # 校準真的改變了 R
    assert rep["cond_nll"]["calibrated"]["R_cal"] == pytest.approx(exp_r) and rep["cond_nll"]["calibrated"]["M_cal"] == pytest.approx(exp_m)
    c = rep["comparisons"]["calibrated"]
    assert c["H1_A_vs_R"]["cond"]["ref_mean"] == pytest.approx(exp_r)  # H1 的參照 = R+cal
    assert c["H2a_AM_vs_M"]["cond"]["ref_mean"] == pytest.approx(exp_m)  # H2a 的參照 = M+cal
    # 未校準那一邊用沒校準的 R、M
    assert rep["comparisons"]["raw"]["H1_A_vs_R"]["cond"]["ref_mean"] == pytest.approx(raw_r)
    assert rep["comparisons"]["secondary"]["A_vs_Rraw_calibrated"]["ref_mean"] == pytest.approx(raw_r)


def test_h2b_reference_is_untruncated_uncalibrated_model(tmp_path):
    rows, results, rep = mock_report(tmp_path)
    full = float(fa.cond_nll([fa.tier_scores(r, "M", truncated=False) for r in rows]).mean())
    for tag in ("calibrated", "raw"):
        h2b = rep["comparisons"][tag]["H2b_AM_vs_Mfull"]
        assert h2b["cond"]["ref_mean"] == pytest.approx(full)
        assert h2b["verdict"]["verdict"] in {"成功", "未達門檻", "無法判定", "較差"}
    assert rep["comparisons"]["calibrated"]["H2b_AM_vs_Mfull"]["cond"]["new_mean"] == pytest.approx(rep["cond_nll"]["calibrated"]["AM"])


def verdict_cmp(rel, lo, hi):
    c = {"cond": {"rel": rel, "rel_ci": [lo, hi]}}
    return {**c, "verdict": fa.verdict_integration(c["cond"])}


def test_h2b_four_category_verdicts_and_interpretation_rule():
    better, noninf = verdict_cmp(0.03, 0.01, 0.05), verdict_cmp(0.0, -0.01, 0.01)
    worse, incon = verdict_cmp(-0.05, -0.08, -0.03), verdict_cmp(-0.015, -0.028, -0.002)
    assert [x["verdict"]["verdict"] for x in (better, noninf, worse, incon)] == ["成功", "未達門檻", "較差", "無法判定"]
    kl_big = {"S2": 0.02, "S3": 0.12}
    # H2b 成功或未達門檻 → 對銀行有價值
    assert fa.interpret_integration(better, better, kl_big)["adds_value_for_bank"]
    assert fa.interpret_integration(better, noninf, kl_big)["adds_value_for_bank"]
    # H2a 成功、H2b 較差或無法判定 → 只補回格式
    for h2b in (worse, incon):
        r = fa.interpret_integration(better, h2b, kl_big)
        assert not r["adds_value_for_bank"] and r["text"] == "代理人只補回輸出格式的限制，沒有超過模型本身"
    # KL 接近 0 且 H2a 平手 = 抄
    r = fa.interpret_integration(noninf, incon, {"S2": 0.01, "S3": 0.02})
    assert r["copied"] and "抄" in r["text"] and not r["adds_value_for_bank"]
    assert not fa.interpret_integration(better, incon, {"S2": 0.01, "S3": 0.02})["copied"]  # H2a 成功就不是抄
    assert not fa.interpret_integration(noninf, incon, kl_big)["copied"]


def test_pinned_r_m_calibration_matches_validation_report_if_present():
    rp = fa.OUT_DIR / "report_val.json"
    if rp.exists():
        pin = json.loads(rp.read_text(encoding="utf-8"))["pinned_calibration"]
        for arm in ("A", "AM", "R", "M"):
            assert {s: list(v) for s, v in fa.PINNED["calibration"][arm].items()} == pin[arm]
