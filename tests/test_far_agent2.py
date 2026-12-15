"""scripts/experiments/far_agent2.py（FAR-Trans 階段 8：AE 臂與 Sonnet 跨模型一致性）的測試。
全部用合成資料，不打網路、不花錢（呼叫端用替身）。
涵蓋：「無修改」精確等於 M_full、修改的語意（含「其他」群組）、剖析規則、輸出 schema 的限制、prompt（遮蔽、不依賴結果、客戶區塊和 A 相同）、
快取鍵含模型、花費函式與上限、替身代理人的端到端、Batch 路徑（拒答、失敗、強制 Batch）、子樣本、N 的階梯、階段閘、判定與報告。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts" / "experiments"))
sys.path.insert(0, str(HERE))
import far_agent as fa  # noqa: E402
import far_agent2 as f2  # noqa: E402
import test_far_agent as tfa  # noqa: E402  （合成列、meta、假的 2022 檔）

STAGES = fa.STAGES5


def big_row(monkeypatch, seed=1, nc=30, nh=14, rid=1, truth=None):
    """候選 30 檔、持股 14 檔：超過顯示的 15 檔與 10 檔，才有「其他」群組可以測。"""
    codes = [f"{'SFB'[i % 3]}{i:03d}" for i in range(60)]
    monkeypatch.setattr(tfa, "CAND", codes)
    monkeypatch.setattr(tfa, "HOLD", [codes[i] for i in range(1, 1 + 2 * nh, 2)])
    return tfa.make_row(seed, nc=nc, nh=nh, rid=rid, truth=truth)


def assert_scores_equal(a, b):
    assert set(a) == set(b) and all(a[k] == b[k] for k in a)  # 精確相等（==），不是 approx


# ---------------------------------------------------------------------------------------------
# 「無修改」= M_full（精確）、修改的語意
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nh", [0, 4])
def test_no_edits_reproduces_m_full_exactly(nh):
    truth = {"S2": "both", "S3": tfa.CAND[2], "S4": 3, "S5": tfa.HOLD[0], "S6": 1} if nh else {"S2": "buy_only", "S3": tfa.CAND[3], "S4": 2, "S5": None, "S6": None}
    row = tfa.make_row(3, nh=nh, truth=truth)
    base = fa.tier_scores(row, "M", truncated=False)
    assert_scores_equal(f2.edit_scores(row, f2.empty_edits()), base)
    vecs = f2.apply_edits(row, f2.empty_edits())
    full = fa.full_vecs(row, "M")
    assert all(vecs[s] is full[s] or np.array_equal(vecs[s], full[s]) for s in ("S2", "S3", "S4", "S5"))
    # 回應是空陣列的 JSON，經過剖析也一樣
    txt = json.dumps({f2.QKEY[s]: [] for s in STAGES})
    edits, info = f2.parse_edit_response(txt, row)
    assert info["json_ok"] and edits == f2.empty_edits()
    assert_scores_equal(f2.edit_scores(row, edits), base)


def test_lam_zero_equals_m_full_and_lam_one_applies_factor():
    row = tfa.make_row(4)
    ed = f2.empty_edits()
    ed["S2"] = [("both", None, "x2")]
    assert_scores_equal(f2.edit_scores(row, ed, 0.0), fa.tier_scores(row, "M", truncated=False))
    base = np.array(fa.full_vecs(row, "M")["S2"])
    v1 = f2.apply_edits(row, ed, 1.0)["S2"]
    want = base * np.array([1, 1, 2.0])
    assert np.allclose(v1, want / want.sum())
    vh = f2.apply_edits(row, ed, 0.5)["S2"]
    wh = base * np.array([1, 1, 2.0 ** 0.5])
    assert np.allclose(vh, wh / wh.sum())


def test_s2_s4_edit_renormalises_and_leaves_other_stages_untouched():
    row = tfa.make_row(5)
    ed = f2.empty_edits()
    ed["S2"] = [("buy_only", None, "x0.25"), ("sell_only", None, "x4")]
    ed["S4"] = [("bin3", None, "x2")]
    out, full = f2.apply_edits(row, ed), fa.full_vecs(row, "M")
    assert out["S2"].sum() == pytest.approx(1.0) and out["S4"].sum() == pytest.approx(1.0)
    assert all(np.array_equal(out[k], full[k]) for k in ("S3", "S5", "S6"))  # 沒修改的階段逐位元相同
    assert out["S4"][2] / out["S4"][0] == pytest.approx(2 * full["S4"][2] / full["S4"][0])


def test_s3_other_candidates_group_keeps_shape_and_skips_shown_and_named(monkeypatch):
    row = big_row(monkeypatch)
    nc = len(row["cands"])
    shown = f2.shown_s3(row)
    assert len(shown) == f2.DISPLAY_TOP["S3"] < nc
    rest = [i for i in range(nc) if i not in shown]
    named_rest = row["cands"][rest[0]]  # 被單獨點名的未顯示候選：不屬於群組
    ed = f2.empty_edits()
    ed["S3"] = [("other_candidates", None, "x2"), (named_rest, None, "x4"), ("OTHER_bond", None, "x0.5")]
    base = np.array(fa.full_vecs(row, "M")["S3"], np.float64)
    out = f2.apply_edits(row, ed)["S3"]
    z = (base * np.array([2.0 if (i in rest and i != rest[0]) else 4.0 if i == rest[0] else 1.0 for i in range(nc)] + [1, 1, 0.5])).sum()
    mult = out * z / base
    for i in range(nc):
        want = 4.0 if i == rest[0] else 2.0 if i in rest else 1.0
        assert mult[i] == pytest.approx(want)
    assert mult[nc + 2] == pytest.approx(0.5) and out.sum() == pytest.approx(1.0)
    # 尾部的相對形狀不變
    r2 = [i for i in rest if i != rest[0]]
    assert np.allclose(out[r2] / out[r2].sum(), base[r2] / base[r2].sum())


def test_s5_and_s6_edits(monkeypatch):
    row = big_row(monkeypatch)
    nh = len(row["hold"])
    sh5 = f2.shown_s5(row)
    assert len(sh5) == f2.DISPLAY_TOP["S5"] < nh
    full = fa.full_vecs(row, "M")
    ed = f2.empty_edits()
    ed["S5"] = [(row["hold"][sh5[0]], None, "x0.5"), ("OTHER_SELL", None, "x4"), ("other_holdings", None, "x1.5")]
    ed["S6"] = [(row["hold"][sh5[1]], "full", "x2"), ("other_holdings", "lt_half", "x0.25")]
    out = f2.apply_edits(row, ed)
    assert out["S5"].sum() == pytest.approx(1.0) and out["S5"].shape == np.shape(full["S5"])
    assert out["S6"].shape == (nh, 3) and np.allclose(out["S6"].sum(1)[[sh5[1]]], 1.0)
    rest = [i for i in range(nh) if i not in set(sh5)]
    untouched = [i for i in sh5 if i != sh5[1]]
    assert np.allclose(out["S6"][untouched], np.asarray(full["S6"])[untouched])  # 沒被點名的顯示持股：三個比例不變
    i0 = rest[0]
    assert out["S6"][i0, 0] / out["S6"][i0, 1] == pytest.approx(0.25 * full["S6"][i0][0] / full["S6"][i0][1])
    j = sh5[1]
    assert out["S6"][j, 2] / out["S6"][j, 0] == pytest.approx(2 * full["S6"][j][2] / full["S6"][j][0])


def test_zero_holdings_ignores_s5_s6_edits():
    row = tfa.make_row(6, nh=0, truth={"S2": "sell_only", "S3": None, "S4": None, "S5": "OTHER_SELL", "S6": None})
    txt = json.dumps({"Q1": [], "Q2": [], "Q3": [], "Q4": [{"item": "OTHER_SELL", "factor": "x2"}], "Q5": [{"item": "other_holdings", "share": "full", "factor": "x2"}]})
    edits, info = f2.parse_edit_response(txt, row)
    assert edits["S5"] == [] and edits["S6"] == [] and info["ignored_no_holdings"] == 2
    assert_scores_equal(f2.edit_scores(row, edits), fa.tier_scores(row, "M", truncated=False))


# ---------------------------------------------------------------------------------------------
# 剖析
# ---------------------------------------------------------------------------------------------


def good_text(**over):
    base = {f2.QKEY[s]: [] for s in STAGES}
    base.update(over)
    return json.dumps(base)


def test_parse_valid_unknown_bad_factor_duplicates_and_cap(monkeypatch):
    row = big_row(monkeypatch)
    ctx_code = row["ctx"]["cands"][0]["code"]
    other_code = "S999"  # 不在候選集：未知
    assert other_code not in f2.allowed_items(row)["S3"]
    q2 = [{"item": ctx_code, "factor": "x2"}, {"item": ctx_code, "factor": "x4"}, {"item": other_code, "factor": "x2"}, {"item": "OTHER_stock", "factor": "x9"}]
    q2 += [{"item": c, "factor": "x1.5"} for c in sorted(f2.allowed_items(row)["S3"] - {ctx_code, "other_candidates"}, key=str)[:8]]
    q5 = [{"item": "other_holdings", "share": "weird", "factor": "x2"}, {"item": "other_holdings", "share": "full", "factor": "x2"}, {"item": "other_holdings", "share": "full", "factor": "x4"}]
    edits, info = f2.parse_edit_response(good_text(Q2=q2, Q5=q5, Q1=[{"item": "both", "factor": "x2"}, "junk"]), row)
    assert info["json_ok"] and info["duplicate_items"] == 2 and info["unknown_items"] == 1 and info["bad_factor"] == 1 and info["bad_share"] == 1 and info["malformed"] == 1
    assert edits["S2"] == [("both", None, "x2")]
    assert len(edits["S3"]) == f2.MAX_EDITS["S3"] == 5 and edits["S3"][0] == (ctx_code, None, "x2")  # 第一個算、依列出次序取前面的
    assert info["excess_edits"] >= 1
    assert edits["S6"] == [("other_holdings", "full", "x2")]


def test_parse_fenced_garbage_and_stage_invalid():
    row = tfa.make_row(7)
    _, info = f2.parse_edit_response("```json\n" + good_text() + "\n```", row)
    assert info["json_ok"] and info["fence"]
    for bad in ("", "oops", "[1]", '{"Q1": '):
        edits, info = f2.parse_edit_response(bad, row)
        assert edits is None and not info["json_ok"]
    edits, info = f2.parse_edit_response(json.dumps({"Q1": "no", "Q2": []}), row)  # 部分階段不是陣列：該階段無修改，其餘照常
    assert edits is not None and set(info["stages_invalid"]) == {"S2", "S4", "S5", "S6"}
    edits, info = f2.parse_edit_response(json.dumps({"Q1": 1}), row)  # 五個階段都不是陣列：整列無效
    assert edits is None and info["json_ok"] and len(info["stages_invalid"]) == 5


# ---------------------------------------------------------------------------------------------
# schema、prompt、釘死的常數
# ---------------------------------------------------------------------------------------------


def walk(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def test_edit_schema_uses_only_supported_keywords_and_is_strict():
    sc = f2.edit_schema()
    json.dumps(sc)
    allowed_keys = {"type", "properties", "required", "additionalProperties", "items", "enum"}
    names = {"Q1", "Q2", "Q3", "Q4", "Q5", "item", "factor", "share"}
    seen = set(walk(sc))
    assert not (seen - allowed_keys - names - set(f2.FACTORS) - set(f2.S6_NAMES) - {"object", "array", "string"}), seen
    for bad in ("maxItems", "minItems", "minimum", "maximum", "pattern", "format", "minLength", "maxLength", "oneOf", "$ref"):
        assert bad not in seen
    assert sc["additionalProperties"] is False and sc["required"] == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    e = sc["properties"]["Q2"]["items"]
    assert e["additionalProperties"] is False and e["properties"]["factor"]["enum"] == list(f2.FACTORS)
    assert sc["properties"]["Q5"]["items"]["required"] == ["item", "share", "factor"]
    assert f2.schema_for("A") == fa.output_schema()


def test_prompt_masking_and_customer_blocks_equal_a():
    row, meta = tfa.make_row(8), tfa.make_meta()
    pa, pe = f2.render_prompt2(row, "A", meta), f2.render_prompt2(row, "AE", meta)
    for p in (pa, pe):
        txt = "\n".join(p.system) + "\n" + p.user
        assert not tfa.ISIN_RE.search(txt) and not tfa.DATE_RE.search(txt)
    assert pa.prompt_hash == fa.render_prompt(row, "A", meta).prompt_hash  # A 臂 = 階段 7 的 A 臂，原封不動
    c = row["ctx"]
    for blk in (fa.block_activity(c), fa.block_orders(c), fa.block_holdings(c), fa.block_own_history(c, meta["bins_eur"]), fa.block_market(c)):
        assert blk in pe.user and blk in pa.user  # AE 的客戶資料和 A、AM 完全相同
    # 候選清單：逐檔的行逐位元相同，只有標頭不同（階段 7 的標頭「只能點名這些」和 AE 的規則矛盾）
    head_a, body = fa.block_candidates(c).split("\n", 1)
    assert body in pe.user and body in pa.user and head_a in pa.user and head_a not in pe.user
    assert "only ones you may name" not in pe.user and "can only be covered by" not in pe.user
    assert f2.block_candidates_ae(c).split("\n", 1)[1] == body
    assert f"{c['n_cand']} candidate assets in total" in pe.user
    assert pe.versions == {"far_agent/edit.system": 1, "far_agent/edit.user": 1}


def test_edit_prompt_depends_on_m_tier_only_not_on_truth_or_r_tier():
    meta = tfa.make_meta()
    row = tfa.make_row(9)
    h0 = f2.render_prompt2(row, "AE", meta).prompt_hash
    row2 = {**row, "truth": {"S2": "sell_only", "S3": tfa.CAND[5], "S4": 0, "S5": tfa.HOLD[1], "S6": 2}}
    assert f2.render_prompt2(row2, "AE", meta).prompt_hash == h0
    row3 = {**row, "tiers": {"R": tfa.make_row(99)["tiers"]["R"], "M": row["tiers"]["M"]}}
    assert f2.render_prompt2(row3, "AE", meta).prompt_hash == h0
    row4 = {**row, "tiers": {"R": row["tiers"]["R"], "M": tfa.make_row(98)["tiers"]["M"]}}
    assert f2.render_prompt2(row4, "AE", meta).prompt_hash != h0


def test_model_block_shows_top_items_and_rest_mass(monkeypatch):
    row, meta = big_row(monkeypatch), tfa.make_meta()
    blk = f2.block_model_full(row, meta["asset_desc"])
    nc, nh = len(row["cands"]), len(row["hold"])
    assert f"{nc - f2.DISPLAY_TOP['S3']} further candidate assets" in blk and f"{nh - f2.DISPLAY_TOP['S5']} further positions" in blk
    pc = np.array(row["tiers"]["M"]["S3"][:nc])
    top = row["cands"][int(np.argmax(pc))]
    assert top in blk and f"{pc[np.argmax(pc)]:.3f}" in blk
    z = tfa.make_row(10, nh=0, truth={"S2": "buy_only", "S3": tfa.CAND[0], "S4": 0, "S5": None, "S6": None})
    assert "cannot be edited" in f2.block_model_full(z, meta["asset_desc"])


def test_pinned2_digests_are_consistent():
    assert f2.PINNED2["edit_template_digest"] == f2.edit_template_digest()
    assert f2.PINNED2["spec_digest"] == f2.spec_digest()
    assert fa.PINNED["template_digest"] == fa.template_digest()  # 階段 7 的模板沒被動過
    assert f2.check_pinned2() == []
    errs = f2.check_pinned2(None, for_haiku_test=True)
    assert (f2.PINNED2["shrink_lambda"] is None) == bool(errs)


def test_pinned_subset_file_consistent_with_phase7_sample_if_present():
    sp, tp = f2.OUT_DIR2 / "subset_sonnet.json", fa.DEFAULT_OUT_DIR / "sample_test.json"
    if sp.exists() and tp.exists():  # 只讀列編號與雜湊
        sub, smp = json.loads(sp.read_text(encoding="utf-8")), json.loads(tp.read_text(encoding="utf-8"))
        assert sub["parent_sample_sha256"] == smp["sha256"] == fa.PINNED["sample_sha256"]
        assert sub["ids"] == f2.draw_subset(smp["ids"]) and set(sub["ids"]) <= set(smp["ids"]) and len(set(sub["ids"])) == len(sub["ids"]) == max(f2.SUBSET_LADDER)
        assert sub["sha256"] == fa.sha256_json({"seed": sub["seed"], "ids": sub["ids"], "parent": sub["parent_sample_sha256"]}) == f2.PINNED2["subset_sha256"]


# ---------------------------------------------------------------------------------------------
# 花費、快取鍵、上限
# ---------------------------------------------------------------------------------------------


def test_cost_usd_matches_phase7_for_haiku_and_sonnet_batch_is_20x_over_2():
    u = {"input": 5000, "cache_read": 2000, "cache_write": 300, "output": 2300}
    assert f2.cost_usd(u, "haiku", False) == pytest.approx(fa.usage_cost(u))
    plain = f2.cost_usd({"input": 1_000_000, "cache_read": 0, "cache_write": 0, "output": 0}, "sonnet", False)
    assert plain == pytest.approx(2.0) and f2.cost_usd({"input": 1_000_000, "cache_read": 0, "cache_write": 0, "output": 1_000_000}, "sonnet", True) == pytest.approx(6.0)
    assert f2.cost_usd({"input": 0, "cache_read": 1_000_000, "cache_write": 0, "output": 0}, "sonnet", True) == pytest.approx(0.05)
    assert f2.cost_usd({"input": 0, "cache_read": 0, "cache_write": 1_000_000, "output": 0}, "sonnet", True) == pytest.approx(2.0)  # 1 小時 TTL：2 倍輸入價 × 五折 = 2.0


def test_cache_key_contains_model():
    assert f2.ckey("haiku", "h", "A", 0) != f2.ckey("sonnet", "h", "A", 0) != fa.call_key("h", "A", 0)


def test_check_cap_step_and_part(tmp_path, monkeypatch):
    led = fa.Ledger(tmp_path / "l.jsonl")
    led.add({"step": "s_step1", "cost": 0.4})
    led.add({"step": "s_step2", "cost": 7.8})
    f2.check_cap(led, "s_step1", 0.05)
    with pytest.raises(f2.SpendCapReached):
        f2.check_cap(led, "s_step1", 0.2)  # 步驟上限 0.5
    with pytest.raises(f2.SpendCapReached):
        f2.check_cap(led, "s_step2", 0.3)  # 步驟上限 8.0（7.8 + 0.3）
    monkeypatch.setitem(f2.CAPS, "h_step2", 10.0)  # 步驟上限放寬，單獨驗證模型的總上限
    led.add({"step": "h_step1", "cost": 2.9})
    f2.check_cap(led, "h_step2", 0.05)
    with pytest.raises(f2.SpendCapReached):
        f2.check_cap(led, "h_step2", 0.2)  # Haiku 總上限 3.0（2.9 + 0.2）


# ---------------------------------------------------------------------------------------------
# 替身代理人的端到端
# ---------------------------------------------------------------------------------------------


def rows_for(monkeypatch, n=10, big=True):
    rows = []
    for i in range(n):
        r = big_row(monkeypatch, 50 + i, rid=i + 1) if big else tfa.make_row(50 + i, rid=i + 1)
        r["week"], r["cluster"] = 100 + i, i + 1
        rows.append(r)
    return rows


def test_mock_no_edit_agent_equals_m_full_everywhere_and_report_says_so(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch), tfa.make_meta()
    cache, ledger = fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl")
    res = f2.run_arm2(rows, "AE", "haiku", meta, cache, ledger, "h_step1", "mock", 2, mock_agent="none")
    for r in rows:
        assert_scores_equal(f2.edit_scores(r, res[r["id"]].payload), fa.tier_scores(r, "M", truncated=False))
    rep = f2.build_report_ae(rows, res, 1.0, None, reps=100)
    c = rep["comparisons"]["HE1_AE_vs_Mfull"]
    assert c["cond"]["diff"] == 0.0 and c["cond"]["rel_ci"] == [0.0, 0.0] and c["verdict"]["verdict"] == "未達門檻"
    assert rep["edit_stats"]["any_stage"]["rows_with_any_edit"] == 0 and rep["invalid"]["row_invalid_rate"] == 0.0
    assert all(v["mean"] == 0.0 for v in rep["edit_stats"]["kl_from_Mfull"].values())
    assert "只有 0.0%" in c["interpretation"]["text"]
    json.dumps(fa.jf(rep))


def test_mock_random_and_junk_agents_score_end_to_end(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 12), tfa.make_meta()
    for agent in ("random", "junk"):
        cache, ledger = fa.Cache(tmp_path / f"c_{agent}.jsonl"), fa.Ledger(tmp_path / f"l_{agent}.jsonl")
        res = f2.run_arm2(rows, "AE", "haiku", meta, cache, ledger, "h_step1", "mock", 2, mock_agent=agent)
        rep = f2.build_report_ae(rows, res, 0.5, None, reps=100)
        assert rep["edit_stats"]["any_stage"]["rows_with_any_edit"] > 0
        assert rep["comparisons"]["HE1_AE_vs_Mfull"]["cond"]["diff"] != 0.0 and "AEshrunk_vs_Mfull" in rep["secondary"]
        assert rep["comparisons"]["HE1_AE_vs_Mfull"]["verdict"]["verdict"] in {"成功", "未達門檻", "無法判定", "較差"}
        json.dumps(fa.jf(rep))
        if agent == "junk":
            inv = rep["invalid"]
            assert inv["unknown_items_total"] > 0 and inv["bad_factor_total"] > 0 and inv["duplicate_items_total"] > 0
        for r in rows:  # 每個階段的修改數都不超過登錄的上限
            assert all(len(res[r["id"]].payload[s]) <= f2.MAX_EDITS[s] for s in STAGES)


def test_mock_a_arm_matches_phase7_pipeline(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 6, big=False), tfa.make_meta()
    cache, ledger = fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl")
    res = f2.run_arm2(rows, "A", "haiku", meta, cache, ledger, "h_step1", "mock", 2)
    assert all(not r.info["row_invalid"] for r in res.values())
    sc = fa.scores_of(rows, [res[r["id"]].payload for r in rows])
    assert all(np.isfinite(s["cond"]) for s in sc)


def calls_counter(monkeypatch, text_fn):
    calls = []

    def live(prompt, arm, model_key):
        calls.append((arm, model_key, prompt.prompt_hash))
        return {"text": text_fn(len(calls)), "stop_reason": "end_turn", "seconds": 0.1, "usage": {"input": 1000, "output": 2000, "cache_read": 0, "cache_write": 0}}
    monkeypatch.setattr(f2, "live_call2", live)
    return calls


def test_direct_resume_no_rebill_and_cap_stops(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 4), tfa.make_meta()
    calls = calls_counter(monkeypatch, lambda i: good_text())
    ledger, cache = fa.Ledger(tmp_path / "l.jsonl"), fa.Cache(tmp_path / "c.jsonl")
    res = f2.run_arm2(rows, "AE", "haiku", meta, cache, ledger, "h_step1", "direct", 2, chunk=2)
    assert len(calls) == 4 and all(not r.info["row_invalid"] for r in res.values())
    spent = ledger.spent("h_step1")
    assert spent == pytest.approx(4 * (1000 * 0.10 + 2000 * 0.50) / 1e6)
    ledger2, cache2 = fa.Ledger(tmp_path / "l.jsonl"), fa.Cache(tmp_path / "c.jsonl")
    f2.run_arm2(rows, "AE", "haiku", meta, cache2, ledger2, "h_step1", "direct", 2, chunk=2)
    assert len(calls) == 4 and ledger2.spent("h_step1") == pytest.approx(spent)
    monkeypatch.setitem(f2.CAPS, "h_step1", spent)
    more = [big_row(monkeypatch, 70 + i, rid=20 + i) for i in range(2)]
    with pytest.raises(f2.SpendCapReached):
        f2.run_arm2(more, "AE", "haiku", meta, cache2, ledger2, "h_step1", "direct", 2, chunk=2)
    assert len(calls) == 4


def test_invalid_twice_falls_back_to_no_edit_and_retry_can_succeed(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 3), tfa.make_meta()
    calls = calls_counter(monkeypatch, lambda i: "oops")
    ledger, cache = fa.Ledger(tmp_path / "l.jsonl"), fa.Cache(tmp_path / "c.jsonl")
    res = f2.run_arm2(rows, "AE", "haiku", meta, cache, ledger, "h_step1", "direct", 1)
    assert len(calls) == 6 and all(r.info["row_invalid"] and r.info["attempts"] == 2 for r in res.values())
    for r in rows:  # 無效 → 無修改 = M_full，永遠不丟列
        assert res[r["id"]].payload == f2.empty_edits() and res[r["id"]].info["fallback_stages"] == list(STAGES)
        assert_scores_equal(f2.edit_scores(r, res[r["id"]].payload), fa.tier_scores(r, "M", truncated=False))
    # 第一次無效、重試成功
    calls2 = calls_counter(monkeypatch, lambda i: "oops" if i <= 3 else good_text())
    led2, cache2 = fa.Ledger(tmp_path / "l2.jsonl"), fa.Cache(tmp_path / "c2.jsonl")
    res2 = f2.run_arm2(rows, "AE", "haiku", meta, cache2, led2, "h_step1", "direct", 1)
    assert len(calls2) == 6 and all(not r.info["row_invalid"] and r.info["attempts"] == 2 for r in res2.values())


def test_identical_prompts_share_one_call(tmp_path, monkeypatch):
    r1 = tfa.make_row(31, rid=1)
    r2 = {**r1, "id": 2, "cluster": 2}
    meta = tfa.make_meta()
    calls = calls_counter(monkeypatch, lambda i: good_text())
    res = f2.run_arm2([r1, r2], "AE", "haiku", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "h_step1", "direct", 2)
    assert len(calls) == 1 and res[1].payload == res[2].payload


def test_api_error_keeps_paid_results(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 4), tfa.make_meta()
    n = {"k": 0}

    def live(prompt, arm, model_key):
        n["k"] += 1
        if n["k"] == 3:
            raise ConnectionError("boom")
        return {"text": good_text(), "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 10, "output": 10, "cache_read": 0, "cache_write": 0}}
    monkeypatch.setattr(f2, "live_call2", live)
    ledger, cache = fa.Ledger(tmp_path / "l.jsonl"), fa.Cache(tmp_path / "c.jsonl")
    with pytest.raises(fa.CallFailures):
        f2.run_arm2(rows, "AE", "haiku", meta, cache, ledger, "h_step1", "direct", 1, chunk=4)
    assert len(ledger.rows) == 3  # 成功的三次已寫進帳本與快取
    f2.run_arm2(rows, "AE", "haiku", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "h_step1", "direct", 1, chunk=4)
    assert n["k"] == 5  # 續跑只重送失敗的那一個（4 次 + 1 次）


def test_models_do_not_share_cache(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 2), tfa.make_meta()
    cache = fa.Cache(tmp_path / "c.jsonl")
    calls = calls_counter(monkeypatch, lambda i: good_text())
    f2.run_arm2(rows, "AE", "haiku", meta, cache, fa.Ledger(tmp_path / "lh.jsonl"), "h_step1", "direct", 1)
    n_h = len(calls)

    def fake_batch(items, arm, state_path):
        calls.append(("batch", len(items)))
        return {cid: {"text": good_text(), "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 1000, "output": 1000, "cache_read": 0, "cache_write": 0}} for cid in items}, {}
    monkeypatch.setattr(f2, "live_batch", fake_batch)
    led = fa.Ledger(tmp_path / "ls.jsonl")
    f2.run_arm2(rows, "AE", "sonnet", meta, cache, led, "s_step1", "batch", 1, est_call=0.01, batch_dir=tmp_path)
    assert len(calls) == n_h + 1  # 同樣的 prompt，Sonnet 沒有拿到 Haiku 的快取
    assert led.spent("s_step1") == pytest.approx(2 * (1000 * 1.0 + 1000 * 5.0) / 1e6)  # Batch 五折


def test_batch_refusal_is_invalid_attempt_and_other_failures_raise_after_caching(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 3), tfa.make_meta()
    cache, led = fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl")
    seq = {"n": 0}

    def fake_batch(items, arm, state_path):
        seq["n"] += 1
        if seq["n"] > 1:  # 續跑與重試：全部成功
            return {cid: {"text": good_text(), "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 10, "output": 10, "cache_read": 0, "cache_write": 0}} for cid in items}, {}
        ids = list(items)
        ok = {ids[0]: {"text": good_text(), "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 10, "output": 10, "cache_read": 0, "cache_write": 0}}}
        fails = {ids[1]: "claude-sonnet-5-5 拒答：x", ids[2]: "errored: overloaded_error: x"}
        return ok, fails
    monkeypatch.setattr(f2, "live_batch", fake_batch)
    with pytest.raises(fa.CallFailures):
        f2.run_arm2(rows, "AE", "sonnet", meta, cache, led, "s_step1", "batch", 1, est_call=0.01, batch_dir=tmp_path)
    assert len(led.rows) == 2  # 成功的與拒答的（用量 0）已記帳；errored 的沒有
    assert {r["stop_reason"] for r in led.rows} == {"end_turn", "refusal"}
    res = f2.run_arm2(rows, "AE", "sonnet", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "s_step1", "batch", 1, est_call=0.01, batch_dir=tmp_path)
    assert all(not r.info["row_invalid"] for r in res.values())  # 拒答那列重試後成功


def test_batch_cap_checked_before_submission(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 3), tfa.make_meta()
    monkeypatch.setattr(f2, "live_batch", lambda *a, **k: pytest.fail("不該送出"))
    with pytest.raises(f2.SpendCapReached):
        f2.run_arm2(rows, "AE", "sonnet", meta, fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl"), "s_step1", "batch", 1, est_call=1.0, batch_dir=tmp_path)


def test_batch_settings_force_batch_even_if_env_disables(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BATCH_LARGE", "false")
    s = f2.batch_settings()
    assert s.anthropic_batch_large is True and s.anthropic_effort == "high"


# ---------------------------------------------------------------------------------------------
# 階段 7 結果的唯讀重建
# ---------------------------------------------------------------------------------------------


def test_load_phase7_is_read_only_and_errors_on_missing(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 3, big=False), tfa.make_meta()
    cp = tmp_path / "cache.jsonl"
    with pytest.raises(RuntimeError, match="缺"):
        f2.load_phase7(rows, "A", meta, cp)
    monkeypatch.setattr(fa, "live_call", lambda *a, **k: pytest.fail("不該呼叫 API"))
    cache, ledger = fa.Cache(cp), fa.Ledger(tmp_path / "l.jsonl")
    fa.run_arm_rows(rows, "A", meta, cache, ledger, "step1", mock=True, workers=1)
    res = f2.load_phase7(rows, "A", meta, cp)
    assert set(res) == {r["id"] for r in rows}
    assert not (tmp_path / "l.jsonl").read_text(encoding="utf-8").count("\n") == 0  # 只有上面那次 mock 寫過帳；重建沒有再寫


# ---------------------------------------------------------------------------------------------
# 校準（收縮）、子樣本、N 的階梯、判定、解讀
# ---------------------------------------------------------------------------------------------


def test_fit_shrink_picks_zero_when_edits_hurt_and_one_when_they_help(tmp_path, monkeypatch):
    rows = [tfa.make_row(200 + i, rid=i + 1, truth={"S2": "both", "S3": tfa.CAND[2], "S4": 3, "S5": tfa.HOLD[0], "S6": 1}) for i in range(10)]
    hurt = {r["id"]: f2.Result({**f2.empty_edits(), "S2": [("both", None, "x0.25")]}, {}) for r in rows}
    helped = {r["id"]: f2.Result({**f2.empty_edits(), "S2": [("both", None, "x4")]}, {}) for r in rows}
    for r in rows:
        r["tiers"]["M"]["S2"] = [0.3, 0.1, 0.6]
    assert f2.fit_shrink(rows, hurt)["lambda"] == 0.0
    assert f2.fit_shrink(rows, helped)["lambda"] == 1.0
    none = {r["id"]: f2.Result(f2.empty_edits(), {}) for r in rows}
    assert f2.fit_shrink(rows, none)["lambda"] == 1.0  # 平手取格點裡先出現的


def test_subset_deterministic_prefix_unique_and_hash():
    ids = list(range(1000, 2000))
    a, b = f2.draw_subset(ids), f2.draw_subset(list(reversed(ids)))
    assert a == b and len(a) == 400 and len(set(a)) == 400 and set(a) <= set(ids)
    assert f2.draw_subset(ids, n=150) == a[:150] and f2.draw_subset(ids, n=200) == a[:200]
    p = f2.subset_payload(ids, "abc")
    assert p["sha256"] == fa.sha256_json({"seed": f2.SUBSET_SEED, "ids": a, "parent": "abc"})
    assert f2.draw_subset(ids, seed=1) != a


def test_amended_400_subset_extends_the_originally_pinned_200_exactly():
    """修訂 B1：前 200 個必須和原本釘死的 200 個相同（同一個種子的同一個排列的前綴）；原本的子樣本雜湊 295c2d66… 仍能重算出來。"""
    sp, tp = fa.DEFAULT_OUT_DIR / "sample_test.json", f2.OUT_DIR2 / "subset_sonnet.json"
    assert f2.SUBSET_LADDER == (400, 300, 200, 150) and f2.CAPS["s_step2"] == 8.0 and f2.PART_CAP["sonnet"] == 8.5
    ids = list(range(1000, 2000))
    assert f2.draw_subset(ids)[:200] == f2.draw_subset(ids, n=200)
    if sp.exists():  # 只讀列編號與雜湊
        smp = json.loads(sp.read_text(encoding="utf-8"))
        first200 = f2.draw_subset(smp["ids"])[:200]
        assert fa.sha256_json({"seed": f2.SUBSET_SEED, "ids": first200, "parent": smp["sha256"]}) == "295c2d66a178fe9d0df91e4699da0b8c375d65a90222f96e89339701661533bb"
        if tp.exists():
            sub = json.loads(tp.read_text(encoding="utf-8"))
            assert sub["ids"][:200] == first200 and len(sub["ids"]) == 400 and sub["sha256"] == f2.PINNED2["subset_sha256"]


def test_choose_n_ladder():
    # 修訂 B1 的階梯 400／300／200／150；1.2 × N × 每列花費 + pilot 已花 ≤ 8.5
    assert f2.choose_n(0.0161, 0.0806) == 400  # pilot 實測：400 列約 7.8 美元
    assert f2.choose_n(0.020, 0.2) == 300
    assert f2.choose_n(0.030, 0.2) == 200
    assert f2.choose_n(0.045, 0.2) == 150
    assert f2.choose_n(0.050, 0.2) is None


def test_verdict_equivalence_and_interpret_ae():
    ci = lambda rel, lo, hi: {"rel": rel, "rel_ci": [lo, hi]}  # noqa: E731
    assert f2.verdict_equivalence(ci(0.0, -0.03, 0.03))["label"] == "一致"
    assert f2.verdict_equivalence(ci(0.1, 0.06, 0.14))["label"] == "不一致"
    assert f2.verdict_equivalence(ci(-0.1, -0.14, -0.06))["label"] == "不一致"
    assert f2.verdict_equivalence(ci(0.0, -0.08, 0.08))["label"] == "無法判定"
    assert f2.verdict_equivalence(ci(0.03, 0.01, 0.07))["label"] == "無法判定"  # 上界超出 +5% 但下界不到：不是不一致
    r = f2.interpret_ae(ci(0.03, 0.01, 0.05))
    assert r["verdict"] == "成功" and r["material"] and "實質" in r["text"]
    r = f2.interpret_ae(ci(0.008, 0.002, 0.015))
    assert r["verdict"] == "成功" and not r["material"] and "小於 2%" in r["text"]
    assert f2.interpret_ae(ci(0.0, -0.01, 0.01))["verdict"] == "未達門檻"
    assert f2.interpret_ae(ci(-0.015, -0.028, -0.002))["verdict"] == "無法判定"
    r = f2.interpret_ae(ci(-0.05, -0.08, -0.03))
    assert r["verdict"] == "較差" and "改壞" in r["text"]
    assert "極少數" in f2.interpret_ae(ci(0.0, -0.01, 0.01), 0.04)["text"]


# ---------------------------------------------------------------------------------------------
# Part 2 報告與階段閘（假資料；絕不讀真實的 2022 檔）
# ---------------------------------------------------------------------------------------------


def test_build_report_sonnet_mock(tmp_path, monkeypatch):
    rows, meta = rows_for(monkeypatch, 14), tfa.make_meta()
    cache, ledger = fa.Cache(tmp_path / "c.jsonl"), fa.Ledger(tmp_path / "l.jsonl")
    s_a = f2.run_arm2(rows, "A", "sonnet", meta, cache, ledger, "s_step1", "mock", 1)
    s_ae = f2.run_arm2(rows, "AE", "sonnet", meta, cache, ledger, "s_step1", "mock", 1, mock_agent="random")
    h_a = f2.run_arm2(rows, "A", "haiku", meta, cache, ledger, "h_step1", "mock", 1)
    h_ae = f2.run_arm2(rows, "AE", "haiku", meta, cache, ledger, "h_step1", "mock", 1, mock_agent="none")
    rep = f2.build_report_sonnet(rows, s_a, s_ae, h_a, h_ae, 0.5, reps=100)
    assert set(rep["comparisons"]) == {"P1_SonnetA_vs_R", "P2_SonnetAE_vs_Mfull", "P3_SonnetA_vs_HaikuA", "P4_SonnetAE_vs_HaikuAE"}
    assert rep["comparisons"]["P3_SonnetA_vs_HaikuA"]["equivalence"]["label"] in {"一致", "不一致", "無法判定"}
    assert rep["haiku_replication_same_rows"]["HaikuAE_vs_Mfull"]["cond"]["diff"] == 0.0  # Haiku 的替身「無修改」
    assert set(rep["same_sign_as_haiku"]) == {"A_vs_R", "AE_vs_Mfull"} and "SonnetAEshrunk_vs_Mfull" in rep["secondary"]
    json.dumps(fa.jf(rep))


def run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["far_agent2.py", *argv])
    return f2.main()


def test_stage_test_requires_confirm_and_refuses_mock_on_real_files(monkeypatch):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, ["--stage", "test"])
    monkeypatch.setattr(fa, "OUT_DIR", fa.DEFAULT_OUT_DIR)
    with pytest.raises(SystemExit):
        run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--mock"])
    with pytest.raises(SystemExit):
        run_main(monkeypatch, ["--stage", "val", "--model", "sonnet"])


def test_stage_test_refuses_when_unpinned_and_makes_no_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    monkeypatch.setattr(f2, "OUT_DIR2", tmp_path / "o2")
    tfa.write_fake_test_files(tmp_path)
    monkeypatch.setattr(f2, "live_call2", lambda *a, **k: pytest.fail("不該呼叫 API"))
    monkeypatch.setattr(f2, "live_batch", lambda *a, **k: pytest.fail("不該送出 batch"))
    for model in ("haiku", "sonnet"):
        assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--model", model]) == 2
        assert "拒絕" in capsys.readouterr().out


def test_sonnet_test_refuses_without_pilot_even_if_pinned(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    monkeypatch.setattr(f2, "OUT_DIR2", tmp_path / "o2")
    tfa.write_fake_test_files(tmp_path)
    smp = json.loads((tmp_path / "sample_test.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(fa, "check_pinned", lambda *a, **k: [])
    monkeypatch.setattr(f2, "check_pinned2", lambda *a, **k: [])
    sub = f2.subset_payload(smp["ids"], smp["sha256"])
    (tmp_path / "o2").mkdir()
    (tmp_path / "o2" / "subset_sonnet.json").write_text(json.dumps(sub), encoding="utf-8")
    monkeypatch.setattr(f2, "live_batch", lambda *a, **k: pytest.fail("不該送出 batch"))
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--model", "sonnet"]) == 2
    assert "pilot" in capsys.readouterr().out


def test_pilot_and_val_never_touch_split2_through_f2(tmp_path, monkeypatch):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    monkeypatch.setattr(f2, "OUT_DIR2", tmp_path / "o2")
    tfa.write_fake_export(tmp_path, split=2)
    for stage in ("pilot", "val"):
        with pytest.raises(AssertionError):
            run_main(monkeypatch, ["--stage", stage, "--mock", "--n", "3"])


def test_haiku_pilot_val_and_test_mock_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    monkeypatch.setattr(f2, "OUT_DIR2", tmp_path / "o2")
    monkeypatch.setattr(f2, "OUT_JSON_H", tmp_path / "docs_h.json")
    monkeypatch.setattr(f2, "OUT_JSON_S", tmp_path / "docs_s.json")
    monkeypatch.setattr(f2, "_NO_LEDGER", tmp_path / "o2" / "_unused.jsonl")
    tfa.write_fake_export(tmp_path, split=1, n=6)
    assert run_main(monkeypatch, ["--stage", "val", "--mock", "--mock-agent", "random", "--n", "6", "--reps", "50", "--workers", "1"]) == 0
    rep = json.loads((tmp_path / "o2" / "report_h_val_mock.json").read_text(encoding="utf-8"))
    assert rep["n_rows"] == 6 and rep["shrink_fit"]["lambda"] in f2.SHRINK_GRID and rep["not_evidence"]
    tfa.write_fake_test_files(tmp_path, n=6)
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--mock", "--mock-agent", "junk", "--reps", "50", "--workers", "1"]) == 0
    assert (tmp_path / "o2" / "far_agent2_haiku_test_mock.tmp.json").exists() and not (tmp_path / "docs_h.json").exists()  # mock 不搬到 docs
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--model", "sonnet", "--mock", "--mock-agent", "random", "--reps", "50", "--workers", "1"]) == 0
    srep = json.loads((tmp_path / "o2" / "far_agent2_sonnet_test_mock.tmp.json").read_text(encoding="utf-8"))
    assert srep["n_rows"] == 6 and not (tmp_path / "docs_s.json").exists()


def test_subset_stage_writes_file_from_ids_only(tmp_path, monkeypatch):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    monkeypatch.setattr(f2, "OUT_DIR2", tmp_path / "o2")
    ids = list(range(5000, 6000))
    (tmp_path / "sample_test.json").write_text(json.dumps({"seed": 1, "n": 1000, "ids": ids, "sha256": "p"}), encoding="utf-8")
    assert run_main(monkeypatch, ["--stage", "subset"]) == 0
    sub = json.loads((tmp_path / "o2" / "subset_sonnet.json").read_text(encoding="utf-8"))
    assert sub["ids"] == f2.draw_subset(ids) and sub["parent_sample_sha256"] == "p"


def test_interpret_ae_notes_high_invalid_rate_and_lam_zero_is_bit_identical():
    c = {"rel": 0.0, "rel_ci": [-0.01, 0.01]}
    assert "無效率" not in f2.interpret_ae(c, 0.5, 0.05)["text"] and "無效率 12.0%" in f2.interpret_ae(c, 0.5, 0.12)["text"]
    row = tfa.make_row(12)
    ed = f2.empty_edits()
    ed["S2"], ed["S4"] = [("both", None, "x4")], [("bin1", None, "x0.25")]
    out, base = f2.apply_edits(row, ed, 0.0), fa.full_vecs(row, "M")
    assert all(np.array_equal(out[k], base[k]) for k in ("S2", "S3", "S4", "S5", "S6"))


# ---------------------------------------------------------------------------------------------
# 用「假的付費呼叫」跑 main()：N 的階梯、續跑零呼叫、搬到 docs 路徑、缺 Haiku 輸入時在花錢之前拒絕
# ---------------------------------------------------------------------------------------------


def live_env(tmp_path, monkeypatch, n=6):
    monkeypatch.setattr(fa, "OUT_DIR", tmp_path)
    monkeypatch.setattr(f2, "OUT_DIR2", tmp_path / "o2")
    monkeypatch.setattr(f2, "OUT_JSON_H", tmp_path / "docs_h.json")
    monkeypatch.setattr(f2, "OUT_JSON_S", tmp_path / "docs_s.json")
    monkeypatch.setattr(f2, "_NO_LEDGER", tmp_path / "o2" / "_unused.jsonl")
    monkeypatch.setattr(fa, "check_pinned", lambda *a, **k: [])
    monkeypatch.setattr(f2, "check_pinned2", lambda *a, **k: [])
    (tmp_path / "o2").mkdir(exist_ok=True)
    tfa.write_fake_test_files(tmp_path, n=n)
    smp = json.loads((tmp_path / "sample_test.json").read_text(encoding="utf-8"))
    (tmp_path / "o2" / "subset_sonnet.json").write_text(json.dumps(f2.subset_payload(smp["ids"], smp["sha256"])), encoding="utf-8")
    return smp


def seed_pilot_ledger(tmp_path, pair=0.03):
    rows = [{"step": "s_step1", "row": 900 + i, "arm": a, "model": "sonnet", "attempt": 0, "cost": pair / 2, "usage": {"input": 1, "output": 1, "cache_read": 0, "cache_write": 0}, "seconds": 0.0, "stop_reason": "end_turn"}
            for i in range(3) for a in ("A", "AE")]
    (tmp_path / "o2" / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def seed_phase7_a(tmp_path):
    meta, rows, _ = fa.select_rows("test", 0, False)
    fa.run_arm_rows(rows, "A", meta, fa.Cache(tmp_path / "cache.jsonl"), fa.Ledger(tmp_path / "ledger_ph7.jsonl"), "step2", mock=True, workers=1)


def test_haiku_test_fake_live_resume_makes_no_calls_and_moves_report(tmp_path, monkeypatch):
    live_env(tmp_path, monkeypatch)
    calls = calls_counter(monkeypatch, lambda i: good_text())
    monkeypatch.setattr(f2, "live_batch", lambda *a, **k: pytest.fail("Haiku 不走 Batch"))
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--reps", "50", "--workers", "1"]) == 0
    n1 = len(calls)
    assert n1 >= 1 and (tmp_path / "docs_h.json").exists() and not (tmp_path / "o2" / "far_agent2_haiku_test.tmp.json").exists()  # 暫存檔已搬到 docs 路徑
    rep = json.loads((tmp_path / "docs_h.json").read_text(encoding="utf-8"))
    assert rep["n_rows"] == 6 and rep["stage"] == "test" and rep["comparisons"]["HE1_AE_vs_Mfull"]["cond"]["diff"] == 0.0
    (tmp_path / "docs_h.json").unlink()
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--reps", "50", "--workers", "1"]) == 0  # 續跑
    assert len(calls) == n1 and (tmp_path / "docs_h.json").exists()  # 零呼叫，報告照寫
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--n", "10"]) == 2  # 正式測試不接受任意 --n


def test_sonnet_test_fake_live_ladder_resume_and_report(tmp_path, monkeypatch, capsys):
    live_env(tmp_path, monkeypatch)
    seed_pilot_ledger(tmp_path, pair=0.03)  # 1.2 × 300 × 0.03 + 0.09 > 8.5 → 階梯的 200
    seed_phase7_a(tmp_path)
    calls = calls_counter(monkeypatch, lambda i: good_text())
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--reps", "50", "--workers", "1"]) == 0  # 先跑 Haiku 的 AE（Sonnet 測試的輸入）
    assert f2.choose_n(0.03, 0.09) == 200
    batches = []

    def fake_batch(items, arm, state_path):
        batches.append((arm, len(items)))
        txt = good_text() if arm == "AE" else json.dumps(fa.mock_json(tfa.make_row(1), "A", np.random.default_rng(0)))
        return {cid: {"text": txt, "stop_reason": "end_turn", "seconds": 0.0, "usage": {"input": 5000, "output": 2000, "cache_read": 0, "cache_write": 0}} for cid in items}, {}
    monkeypatch.setattr(f2, "live_batch", fake_batch)
    n_direct = len(calls)
    argv = ["--stage", "test", "--confirm-final", "--model", "sonnet", "--reps", "50"]
    assert run_main(monkeypatch, argv) == 0
    assert (tmp_path / "docs_s.json").exists() and not (tmp_path / "o2" / "far_agent2_sonnet_test.tmp.json").exists() and len(calls) == n_direct  # Sonnet 不走直接呼叫
    srep = json.loads((tmp_path / "docs_s.json").read_text(encoding="utf-8"))
    assert srep["n_rows"] == 6 and srep["n_chosen"] == 6 and set(srep["comparisons"]) >= {"P1_SonnetA_vs_R", "P4_SonnetAE_vs_HaikuAE"}
    nb = len(batches)
    assert nb >= 2 and {a for a, _ in batches} == {"A", "AE"}
    led = fa.Ledger(tmp_path / "o2" / "ledger.jsonl")
    assert led.spent("s_step2") == pytest.approx(sum(1 for r in led.rows if r["step"] == "s_step2") * (5000 * 1.0 + 2000 * 5.0) / 1e6)  # Sonnet Batch 的單價
    (tmp_path / "docs_s.json").unlink()
    assert run_main(monkeypatch, argv) == 0  # 續跑：零個新的 Batch，報告照寫
    assert len(batches) == nb and (tmp_path / "docs_s.json").exists()
    assert run_main(monkeypatch, [*argv, "--n", "77"]) == 2 and "階梯" in capsys.readouterr().out  # 只接受階梯的值


def test_sonnet_test_refuses_before_any_batch_when_haiku_inputs_missing(tmp_path, monkeypatch, capsys):
    live_env(tmp_path, monkeypatch)
    seed_pilot_ledger(tmp_path)
    monkeypatch.setattr(f2, "live_batch", lambda *a, **k: pytest.fail("不該送出 batch"))
    monkeypatch.setattr(f2, "live_call2", lambda *a, **k: pytest.fail("不該呼叫 API"))
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--model", "sonnet"]) == 2  # 沒有 Haiku 的 AE、沒有階段 7 的 A
    assert "拒絕" in capsys.readouterr().out
    assert not (tmp_path / "o2" / "batch").exists()


def sonnet_chunk_env(tmp_path, monkeypatch, usage):
    live_env(tmp_path, monkeypatch, n=30)
    seed_pilot_ledger(tmp_path, pair=0.03)
    seed_phase7_a(tmp_path)
    calls_counter(monkeypatch, lambda i: good_text())
    assert run_main(monkeypatch, ["--stage", "test", "--confirm-final", "--reps", "50", "--workers", "1"]) == 0  # Haiku 的 AE
    batches = []

    def fake_batch(items, arm, state_path):
        batches.append(len(items))
        txt = good_text() if arm == "AE" else json.dumps(fa.mock_json(tfa.make_row(1), "A", np.random.default_rng(0)))
        return {cid: {"text": txt, "stop_reason": "end_turn", "seconds": 0.0, "usage": usage} for cid in items}, {}
    monkeypatch.setattr(f2, "live_batch", fake_batch)
    return ["--stage", "test", "--confirm-final", "--model", "sonnet", "--reps", "50"], batches


def test_sonnet_test_stops_after_chunk0_with_next_ladder_rung(tmp_path, monkeypatch, capsys):
    argv, batches = sonnet_chunk_env(tmp_path, monkeypatch, {"input": 150_000, "output": 0, "cache_read": 0, "cache_write": 0})  # 每次呼叫 0.15 美元：前 25 列 7.5，預估 7.5 ÷ 25 × 30 × 1.1 = 9.9 > 8.0
    capsys.readouterr()
    assert run_main(monkeypatch, argv) == 3
    out = capsys.readouterr().out
    assert "--n" in out and len(batches) == 2  # 只送了第一批（A、AE 各一個 Batch）
    assert not (tmp_path / "docs_s.json").exists()


def test_sonnet_test_rerun_projection_uses_only_chunk0_rows(tmp_path, monkeypatch):
    """每次呼叫 0.015 美元：前 25 列 0.75、全部 30 列 0.90；步驟上限 1.1。只看第一批的列：預估 0.99 ≤ 1.1；
    若誤用整本帳本（0.90 ÷ 25 × 30 × 1.1 = 1.19），續跑時會被誤判超過上限。"""
    argv, batches = sonnet_chunk_env(tmp_path, monkeypatch, {"input": 15_000, "output": 0, "cache_read": 0, "cache_write": 0})
    monkeypatch.setitem(f2.CAPS, "s_step2", 1.1)
    assert run_main(monkeypatch, argv) == 0
    nb = len(batches)
    (tmp_path / "docs_s.json").unlink()
    assert run_main(monkeypatch, argv) == 0 and len(batches) == nb and (tmp_path / "docs_s.json").exists()
