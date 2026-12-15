"""scripts/experiments/twin_individual.py：資料讀取、評分、基準、bootstrap、prompt（不呼叫 API）。"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "twin_individual.py"
_spec = importlib.util.spec_from_file_location("twin_individual_script", _PATH)
tw = importlib.util.module_from_spec(_spec)
sys.modules["twin_individual_script"] = tw
_spec.loader.exec_module(tw)

needs_data = pytest.mark.skipif(not (tw.RAW / "wave_split" / "chunks").exists(), reason="需要 Twin-2K-500 原始資料")


def block(name, *questions):
    return {"ElementType": "Block", "BlockName": name, "BlockType": "Standard", "Questions": list(questions)}


def mc(qid, options, pos, text="Pick one."):
    return {"QuestionID": qid, "QuestionText": text, "QuestionType": "MC", "Options": options, "Answers": {"SelectedByPosition": pos, "SelectedText": ""}}


def matrix(qid, rows, cols, positions):
    return {
        "QuestionID": qid, "QuestionText": "Rate.", "QuestionType": "Matrix", "Rows": rows, "RowsID": [str(i + 1) for i in range(len(rows))],
        "Columns": cols, "Answers": {"SelectedByPosition": positions, "SelectedText": []},
    }


def slider(qid, values, statements=("",), ids=None):
    q = {"QuestionID": qid, "QuestionText": "Slide.", "QuestionType": "Slider", "Statements": list(statements), "Range": {"Min": 0, "Max": 100},
         "Answers": {"Values": values}}
    if ids:
        q["StatementsID"] = ids
    return q


def te(qid, text, stem="How many?"):
    return {"QuestionID": qid, "QuestionText": stem, "QuestionType": "TE", "Answers": {"Text": text}}


def make_person(pid=1, scale=0):
    """wave 4 與第 1-3 波的答案差 scale 個位置 / 單位。"""
    w4 = [
        block("Allais Form 1", mc("QID192", ["sure", "gamble"], 1)),
        block("Anchoring", mc("QID165", ["more", "fewer"], 2), te("QID166", "$1,500 or so")),
        block("Framing", mc("QID158", [f"o{i}" for i in range(1, 7)], 4)),
        block("Sunk", te("QID182", "12", "How many of your next 20 purchases? Enter a number between 0 and 20.")),
        block("Base rate", slider("QID154", ["70"])),
        block("False consensus", slider("QID290", ["10", "90"], ["a", "b"], ["1", "2"]), matrix("QID287", ["r1", "r2"], list("abcde"), [2, 5])),
        block("Pricing", {"QuestionID": "QID8", "QuestionText": "intro", "QuestionType": "DB", "is_descriptive": True}, mc("QID9_1", ["Yes", "No"], 1)),
    ]
    w13 = json.loads(json.dumps(w4))
    if scale:
        w13[2]["Questions"][0]["Answers"]["SelectedByPosition"] = 4 - scale
        w13[4]["Questions"][0]["Answers"]["Values"] = [str(70 - 10 * scale)]
    return tw.parse_person(pid, json.dumps(w4), json.dumps(w13))


# ---- 資料讀取 ----


def test_parse_person_items_kinds_and_truth():
    p = make_person(scale=1)
    ents = {e.id: (g, e) for g, e in p.entries}
    assert set(ents) == {"QID192", "QID165", "QID166_TEXT", "QID158", "QID182_TEXT", "QID154", "QID290_1", "QID290_2", "QID287_1", "QID287_2", "QID9_1"}
    assert [g.qid for g in p.groups].count("QID8") == 0  # 說明文字不是題目
    g, e = ents["QID158"]
    assert (g.kind, g.lo, g.hi, e.truth, e.prior) == ("choice", 1, 6, 4.0, 3.0)
    g, e = ents["QID154"]  # 單支滑桿：id 不帶 _ 後綴
    assert (g.kind, g.hi, e.truth, e.prior) == ("slider", 100.0, 70.0, 60.0)
    assert ents["QID290_2"][1].label == "b" and ents["QID290_2"][1].truth == 90.0
    assert ents["QID287_2"][1].truth == 5.0 and ents["QID287_2"][1].label == "r2"
    g, e = ents["QID166_TEXT"]  # 開放式數字題：從文字取出數字，沒有明確上限
    assert (g.kind, g.hi, e.truth) == ("number", None, 1500.0)
    g, e = ents["QID182_TEXT"]  # 題幹寫了 between 0 and 20
    assert (g.lo, g.hi, e.truth) == (0.0, 20.0, 12.0)
    assert tw.task_of("QID9_1") == "pricing" and ents["QID9_1"][0].task == "pricing"


def test_parse_person_bad_answers_become_none():
    w4 = [block("b", mc("QID192", ["a", "b"], 7), te("QID166", "no idea"), matrix("QID287", ["r1", "r2"], list("abc"), [2, None]))]
    p = tw.parse_person(5, w4, w4)
    truths = {e.id: e.truth for _, e in p.entries}
    assert truths == {"QID192": None, "QID166_TEXT": None, "QID287_1": 2.0, "QID287_2": None}


def test_every_task_qid_maps_once_and_has_17_tasks():
    qids = [q for qs in tw.TASKS.values() for q in qs]
    assert len(qids) == len(set(qids)) == 44
    assert len(tw.TASKS) + 1 == 17  # 加上 pricing
    with pytest.raises(KeyError):
        tw.task_of("QID99999")


def test_demographics_of_takes_section_only():
    summary = "The following is a description of a person.\n\nThe person's demographics are the following...\nGender: Male\nAge: 18-29\n\nThe person's Big 5 scores are the following:\nscore_extraversion = 3.5\n"
    assert tw.demographics_of(summary) == "Gender: Male\nAge: 18-29"
    with pytest.raises(ValueError):
        tw.demographics_of("nothing here")


# ---- 評分 ----


def test_item_accuracy_scale_and_clipping():
    assert tw.item_accuracy(3, 3, 1, 6) == 1.0
    assert tw.item_accuracy(1, 6, 1, 6) == 0.0
    assert tw.item_accuracy(2, 1, 1, 2) == 0.0  # 二選一：只有完全一致才算對
    assert tw.item_accuracy(50, 100, 0, 100) == pytest.approx(0.5)
    assert tw.item_accuracy(5000, 20, 0, 20) == 1.0 - 0.0  # 先截尾：預測 5000 當成 20


def test_open_caps_percentile_and_scale():
    people = []
    for pid, v in enumerate([10, 20, 30, 40, 1000], start=1):
        w = [block("b", te("QID166", str(v)), te("QID182", "5", "Enter a number between 0 and 20."))]
        people.append(tw.parse_person(pid, w, w))
    caps = tw.open_caps(people)
    assert set(caps) == {"QID166_TEXT"}  # 有明確上限的不用估
    assert caps["QID166_TEXT"] == pytest.approx(np.percentile([10, 20, 30, 40, 1000] * 2, 95))
    g, e = next((g, e) for g, e in people[0].entries if e.id == "QID166_TEXT")
    assert tw.scale_of(g, e, caps) == (0.0, caps["QID166_TEXT"])
    g, e = next((g, e) for g, e in people[0].entries if e.id == "QID182_TEXT")
    assert tw.scale_of(g, e, caps) == (0.0, 20.0)


def test_score_person_equal_task_weights_and_exact_match():
    p = make_person()
    caps = {"QID166_TEXT": 2000.0}
    truth = {e.id: e.truth for _, e in p.entries}
    perfect = tw.score_person(p, truth, caps)
    assert perfect.task_score == 1.0 and perfect.exact == 1.0 and perfect.n_items == 11
    # QID158 差 1 個位置（量尺 5）；framing 只有這一題，任務分數 0.8
    off = dict(truth, QID158=truth["QID158"] + 1)
    s = tw.score_person(p, off, caps)
    assert s.by_task["framing"] == pytest.approx(0.8)
    n_tasks = len(s.by_task)
    assert s.task_score == pytest.approx(1 - 0.2 / n_tasks)  # 任務等權，不是題項等權
    assert s.item_score == pytest.approx(1 - 0.2 / 11)
    assert s.exact == pytest.approx(1 - 1 / 6)  # 6 個選擇題項（含矩陣兩列），錯 1 個
    # 預測缺的題項不計
    partial = tw.score_person(p, {"QID158": truth["QID158"]}, caps)
    assert partial.n_items == 1 and partial.task_score == 1.0
    assert math.isnan(tw.score_person(p, {}, caps).task_score)


def test_retest_scores_other_wave_and_prior_only():
    p = make_person(scale=1)
    caps = {"QID166_TEXT": 2000.0}
    s = tw.score_person(p, tw.retest_predictions(p), caps)  # 第 1-3 波當預測、第 4 波當真實
    assert s.by_task["framing"] == pytest.approx(1 - 1 / 5)
    assert s.by_task["base rate"] == pytest.approx(1 - 10 / 100)
    flipped = tw.score_person(p, tw.retest_predictions(p, "prior"), caps, truth="prior")
    assert flipped.task_score == pytest.approx(s.task_score)  # 對稱
    # 一邊缺答案的題項不進任何序列
    p2 = make_person(scale=1)
    next(e for _, e in p2.entries if e.id == "QID158").prior = None
    assert "framing" not in tw.score_person(p2, {"QID158": 4.0}, caps).by_task


def test_baselines_pool_mode_median_and_random():
    people = {pid: make_person(pid) for pid in range(1, 6)}
    for pid, v in zip(range(1, 6), [1, 1, 2, 2, 2]):  # QID192 的第 4 波答案
        next(e for _, e in people[pid].entries if e.id == "QID192").truth = float(v)
    pop = tw.population_values(people, [1, 2, 3, 4, 5])
    assert tw.mode_of(np.array([1.0, 1.0, 2.0, 2.0])) == 1.0  # 同票取小
    b = tw.baseline_predictions(people[1], pop, np.random.default_rng(0))
    assert b["baseline_majority"]["QID192"] == 2.0 and b["baseline_median"]["QID192"] == 2.0
    assert b["baseline_random"]["QID192"] in (1.0, 2.0)
    assert b["baseline_majority"]["QID154"] == 70.0  # 滑桿取中位數
    # 隨機基準可重現
    again = tw.baseline_predictions(people[1], pop, np.random.default_rng(0))
    assert again["baseline_random"] == b["baseline_random"]
    # 評分的人不進母體
    assert len(tw.population_values(people, [4, 5])["QID192"]) == 2


# ---- 模型輸出 ----


def test_parse_answers_validates_and_clips():
    p = make_person()
    text = json.dumps({"answers": [
        {"id": "QID192", "value": 2},
        {"id": "QID158", "value": 9},  # 超出選項
        {"id": "QID165", "value": 1.0},
        {"id": "QID154", "value": 130},  # 滑桿截到 100
        {"id": "QID166_TEXT", "value": 80000},  # 開放式數字不截（評分時才截）
        {"id": "QID182_TEXT", "value": 55},  # 有明確上限：截到 20
        {"id": "QID287_1", "value": 4.4},  # 非整數選項不算
        {"id": "QID287_2", "value": 3},
        {"id": "QID287_2", "value": 5},  # 重複的 id 取第一個
        {"id": "NOPE", "value": 1},
    ]})
    got = tw.parse_answers(text, p)
    assert got == {"QID192": 2.0, "QID165": 1.0, "QID154": 100.0, "QID166_TEXT": 80000.0, "QID182_TEXT": 20.0, "QID287_2": 3.0}
    assert tw.parse_answers("not json", p) == {}
    assert tw.parse_answers('{"answers": 3}', p) == {}


# ---- bootstrap 與彙整 ----


def test_boot_is_paired_and_deterministic():
    x = np.linspace(0.5, 0.9, 50)
    b1, b2 = tw.Boot.make(50, 500, 3), tw.Boot.make(50, 500, 3)
    assert np.array_equal(b1.idx, b2.idx)
    d = b1.mean(x + 0.05) - b1.mean(x)
    assert np.allclose(d, 0.05)  # 同一批重抽：恆定差距沒有雜訊
    ci = tw.interval(b1.mean(x), float(x.mean()))
    assert ci["lo"] < ci["value"] < ci["hi"]
    assert np.allclose(b1.ratio(x, x), 1.0)


def test_summarize_ranks_better_predictions_higher_with_ci():
    people = {pid: make_person(pid, scale=1) for pid in range(1, 41)}
    pids = list(people)
    caps = {"QID166_TEXT": 2000.0}
    truth = {pid: {e.id: e.truth for _, e in people[pid].entries} for pid in pids}
    exact = truth
    noisy = {pid: {k: (v + 1 if k == "QID158" else v) for k, v in truth[pid].items()} for pid in pids}
    series = {"retest": {pid: tw.retest_predictions(people[pid]) for pid in pids}, "A": noisy, "B": exact}
    out = tw.summarize(people, pids, series, caps, "truth", reps=200, seed=0, pairs=[("B", "A")])
    assert out["n_persons"] == 40 and out["dropped_pids"] == []
    s = out["series"]
    assert s["B"]["accuracy"]["value"] == 1.0 and s["B"]["normalized"]["value"] > s["A"]["normalized"]["value"] > 0
    d = out["paired"]["B - A"]["accuracy"]
    assert d["value"] > 0 and d["lo"] > 0  # 每個人都是 B 比較好 → 區間不含 0
    assert "framing" in s["A"]["by_task"] and s["A"]["by_task"]["framing"]["accuracy"] == pytest.approx(0.8)
    assert "B - A" in tw.format_table(out)
    # 缺預測的人被排除，不是當成 0 分
    series["A"] = {pid: ({} if pid == 1 else noisy[pid]) for pid in pids}
    out2 = tw.summarize(people, pids, series, caps, "truth", reps=50, seed=0, pairs=[])
    assert out2["n_persons"] == 39 and out2["dropped_pids"] == [1]


def test_pairs_for_covers_conditions_and_authors():
    pairs = tw.pairs_for(["A", "B", "C"], ["gpt41mini_demographics", "gpt41mini_summary"])
    assert ("B", "A") in pairs and ("C", "B") in pairs and ("C", "A") in pairs
    assert ("A", "gpt41mini_demographics") in pairs and ("C", "gpt41mini_text") not in pairs


# ---- 花費與 prompt ----


def test_estimate_cost_caching_and_short_system():
    cost = tw.estimate_cost(1000, [1000] * 11, 2000)
    in_expected = (1000 * (0.10 * 1.25 + 10 * 0.10 * 0.10) + 11 * 1000 * 0.10) / 1e6
    assert cost["input"] == pytest.approx(in_expected) and cost["output"] == pytest.approx(11 * 2000 * 0.50 / 1e6)
    short = tw.estimate_cost(300, [1000] * 11, 0)  # 不到 512 tokens 不快取
    assert short["input"] == pytest.approx(11 * 1300 * 0.10 / 1e6)
    assert tw.estimate_cost(1000, [], 100)["total"] == 0.0
    assert tw.usage_cost({"input": 1_000_000, "output": 1_000_000, "cache_read": 1_000_000, "cache_write": 0}) == pytest.approx(0.10 + 0.50 + 0.01)


def test_prompt_renders_person_questions_without_answers():
    p = make_person(scale=1)
    rp = tw.build_prompt(p, "B", "SUMMARY-TEXT-XYZ")
    assert "SUMMARY-TEXT-XYZ" in rp.user and "profile summary" in rp.user
    for _, e in p.entries:
        assert f"id: {e.id}" in rp.user
    assert "3 = o3" in rp.user and "Give a number from 0 to 100 for each item." in rp.user
    assert "Give a number from 0 to 20." in rp.user and "r2" in rp.user
    assert "intro" not in rp.user  # 說明文字（DB）不送
    assert len(rp.system) == 1 and "SUMMARY" not in rp.system[0]  # 個人資料不進 system
    assert tw.build_prompt(p, "B", "SUMMARY-TEXT-XYZ").prompt_hash == rp.prompt_hash
    assert tw.build_prompt(p, "A", "other").prompt_hash != rp.prompt_hash


# ---- 原始資料（沒有下載就略過）----


@needs_data
def test_real_data_first_persons_match_catalog_and_authors_csv():
    people = tw.load_people()
    assert len(people) == 2058
    pids = sorted(people)[:5]
    assert pids == [1, 2, 3, 4, 5]
    ids = {e.id for p in people.values() for _, e in p.entries}
    mapping = json.loads(tw.MAPPING.read_text(encoding="utf-8"))
    assert ids == {m["catalog_csv_column"] for m in mapping}  # 126 個題項，和作者的對照表一致
    assert all(94 <= sum(1 for _ in people[p].entries) <= 98 for p in pids)
    assert {g.task for g in people[1].groups} == set(tw.TASKS) | {tw.PRICING}
    caps = tw.open_caps(people.values())
    assert set(caps) == {"QID164_TEXT", "QID166_TEXT", "QID168_TEXT", "QID170_TEXT"}
    s = tw.score_person(people[1], tw.retest_predictions(people[1]), caps)
    assert 0.5 < s.task_score < 1.0 and s.n_items >= 94
    summaries = tw.load_summaries()
    assert set(summaries) == set(people)
    assert tw.demographics_of(summaries[1]).startswith("Geographic region:")
    texts = tw.load_full_texts([1])
    assert "Jack is a 45-year-old" not in texts[1]  # 第 4 波的題目不在第 1-3 波的問答裡（沒有洩漏）
    author = tw.load_author_predictions("Text Persona - GPT4.1-mini", [1, 2])
    assert set(author) == {1, 2} and set(author[1]) <= ids and len(author[1]) >= 90


@needs_data
def test_end_to_end_with_fake_model(tmp_path, monkeypatch):
    """用假的模型（回答 = 該人第 1-3 波答案）跑完整流程：寫檔、續跑不重打、評分、輸出 JSON。"""
    from llm import LLMResult

    monkeypatch.setattr(tw, "OUTPUTS", tmp_path / "outputs")
    people = tw.load_people()
    calls = []

    def fake_call(items, args):
        calls.append(sorted(items))
        results = {}
        for pid in items:
            answers = [{"id": k, "value": v} for k, v in tw.retest_predictions(people[pid]).items()]
            results[pid] = LLMResult(json.dumps({"answers": answers}), "fake", "end_turn", 100, 50, 10, 0)
        return results, {}

    monkeypatch.setattr(tw, "call_model", fake_call)
    out = tmp_path / "result.json"
    argv = ["twin_individual.py", "--n", "12", "--chunk", "5", "--reps", "50", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(tw, "ROOT", Path("/"))  # --out 用絕對路徑
    assert tw.main() == 0
    assert [len(c) for c in calls] == [5, 5, 2, 5, 5, 2]  # A、B 各分三批
    result = json.loads(out.read_text(encoding="utf-8"))
    series = result["primary_wave4"]["series"]
    assert result["primary_wave4"]["n_persons"] == 12
    # 假模型 = 重答一致率 → 正規化準確度 1.0
    assert series["A"]["normalized"]["value"] == pytest.approx(1.0) and series["B"]["normalized"]["value"] == pytest.approx(1.0)
    assert "B - A" in result["primary_wave4"]["paired"] and "A - gpt41mini_demographics" in result["primary_wave4"]["paired"]
    assert result["usage"]["output"] == 50 * 24 and result["responses"]["A"]["mean_item_coverage"] > 0.99
    # 再跑一次：全部沿用，不再呼叫
    calls.clear()
    assert tw.main() == 0 and calls == []


# ---- dist 模式：機率、conformal 集合、切分 ----


def dist_people(n=40):
    """每人 3 個選擇題項（二選一、5 選項、6 選項）加一個滑桿；答案由 pid 決定，讓基準有訊號。"""
    people = {}
    for pid in range(1, n + 1):
        w4 = [
            block("a", mc("QID192", ["sure", "gamble"], 1 + pid % 2)),
            block("b", mc("QID158", [f"o{i}" for i in range(1, 7)], 1 + pid % 6), matrix("QID287", ["r1"], list("abcde"), [1 + pid % 5])),
            block("c", slider("QID154", ["70"])),
        ]
        people[pid] = tw.parse_person(pid, w4, w4)
    return people


def test_build_rows_only_choice_items_and_buckets():
    people = dist_people(6)
    rows = tw.build_rows(people, [1, 2, 3])
    assert len(rows.y) == 9 and rows.n_persons == 3
    assert "QID154" not in rows.item_ids  # 滑桿不在 dist 模式
    by_item = {rows.item_ids[i]: (int(k), int(b)) for i, k, b in zip(rows.item, rows.k, rows.bucket)}
    assert by_item == {"QID192": (2, 0), "QID158": (6, 2), "QID287_1": (5, 1)}
    assert [tw.bucket_index(k) for k in (2, 3, 5, 6, 10)] == [0, 1, 1, 2, 2]
    assert rows.y[0] == 1 and rows.keys[0] == (1, "QID192")  # pid 1 → 選項 2，從 0 算起
    part = rows.take(np.array([key[0] != 2 for key in rows.keys]))
    assert part.n_persons == 2 and set(part.pid.tolist()) == {1, 3} and part.pid_idx.max() == 1
    dist = tw.option_distribution(rows)
    assert dist["items_by_option_count"] == {"2": 1, "5": 1, "6": 1} and dist["by_type"]["binary"]["rows"] == 3


def test_parse_dist_validates_and_normalizes():
    p = dist_people(1)[1]
    text = json.dumps({"answers": [
        {"id": "QID192", "probs": [30, 70]},
        {"id": "QID158", "probs": [10, 10, 10, 10, 10]},  # 長度不對
        {"id": "QID287_1", "probs": [0, 0, 0, 0, 0]},  # 全 0
        {"id": "QID154", "probs": [1, 2]},  # 不是選擇題
    ]})
    got = tw.parse_dist(text, p)
    assert list(got) == ["QID192"] and got["QID192"] == pytest.approx([0.3, 0.7])
    ok = json.dumps({"answers": [{"id": "QID158", "probs": [1, 1, 1, 1, 1, 5]}, {"id": "QID158", "probs": [100, 0, 0, 0, 0, 0]}]})
    assert tw.parse_dist(ok, p)["QID158"] == pytest.approx([0.1, 0.1, 0.1, 0.1, 0.1, 0.5])  # 重複 id 取第一個
    assert tw.parse_dist(json.dumps({"answers": [{"id": "QID192", "probs": [-1, 101]}]}), p) == {}
    assert tw.parse_dist(json.dumps({"answers": [{"id": "QID192", "probs": ["a", 1]}]}), p) == {}
    assert tw.parse_dist("nope", p) == {} and tw.parse_dist('{"answers": 1}', p) == {}


def test_prob_matrix_floor_uniform():
    people = dist_people(3)
    rows = tw.build_rows(people, [1, 2, 3])
    preds = {1: {"QID192": np.array([0.0, 1.0])}}
    P = tw.prob_matrix(rows, preds)
    assert P.shape == (9, 6) and np.isnan(P[3]).all() and P[0, :2].tolist() == [0.0, 1.0] and P[0, 2:].tolist() == [0.0] * 4
    q = tw.floor_probs(P[:1], rows.k[:1], 0.01)
    assert q[0, 0] == pytest.approx(0.01 / 1.01) and q[0].sum() == pytest.approx(1.0) and q[0, 2:].sum() == 0
    u = tw.uniform_probs(np.array([2, 5]), 6)
    assert u[0].tolist() == [0.5, 0.5, 0, 0, 0, 0] and u[1, :5].tolist() == [0.2] * 5


def test_population_probs_leave_one_out_and_unseen_items():
    people = dist_people(4)
    rows = tw.build_rows(people, [1, 2, 3, 4])
    calib = np.array([pid in (1, 2, 3) for pid in rows.pid.tolist()])
    pop = tw.population_probs(rows, calib)

    def row_of(pid, item):
        return next(i for i, key in enumerate(rows.keys) if key == (pid, item))

    # QID192：pid 1、3 選第 2 個，pid 2 選第 1 個。測試的人 4 → 用 3 個校正者的 [1/3, 2/3]
    assert pop[row_of(4, "QID192"), :2].tolist() == pytest.approx([1 / 3, 2 / 3])
    # 校正者 1 自己：扣掉自己（選第 2 個）→ 剩 pid 2、3 → [1/2, 1/2]
    assert pop[row_of(1, "QID192"), :2].tolist() == pytest.approx([0.5, 0.5])
    # 只有一個校正者答過的題項：自己扣掉後沒人 → 均勻
    only = np.array([pid == 1 for pid in rows.pid.tolist()])
    alone = tw.population_probs(rows, only)
    assert alone[row_of(1, "QID158"), :6].tolist() == pytest.approx([1 / 6] * 6)
    assert alone.sum(axis=1) == pytest.approx(np.ones(len(rows.y)))


def test_conformal_qhat_and_sets():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    assert tw.conformal_qhat(scores, 0.2) == 0.8  # ceil(10 * 0.8) = 8 → 第 8 小
    assert tw.conformal_qhat(scores, 0.5) == 0.5  # ceil(10 * 0.5) = 5 → 第 5 小
    assert tw.conformal_qhat(scores[::-1], 0.1) == 0.9  # 與順序無關；ceil(10 * 0.9) = 9 = n 還夠
    assert math.isinf(tw.conformal_qhat(scores[:3], 0.05)) and math.isinf(tw.conformal_qhat(np.array([]), 0.1))
    P = np.array([[0.7, 0.2, 0.1, 0.0], [0.4, 0.4, 0.2, 0.0]])
    k = np.array([3, 3])
    S = tw.make_sets(P, k, np.array([0.5, 0.0]))
    assert S.tolist() == [[True, False, False, False], [True, False, False, False]]  # 第二列門檻 0：只剩機率最高的（平手取第一個）
    S = tw.make_sets(P, k, np.array([0.85, math.inf]))
    assert S.tolist() == [[True, True, False, False], [True, True, True, False]]  # 第 4 欄是填充，不會進集合


def test_folds_fixed_seed_balanced_each_person_once():
    pids = np.repeat(np.arange(1, 11), 3)
    f1, f2 = tw.make_folds(pids, 7), tw.make_folds(pids, 7)
    assert f1 == f2 and sorted(f1.values()) == [0] * 5 + [1] * 5
    assert tw.make_folds(pids, 8) != f1
    assert sum(tw.make_folds(np.arange(1, 8), 0).values()) == 4  # 奇數人：3 + 4


def test_set_and_prob_metrics_formulas():
    people = dist_people(2)
    rows = tw.build_rows(people, [1, 2])
    K = int(rows.k.max())
    P = tw.uniform_probs(rows.k, K)
    m = tw.prob_metrics(P, rows)
    k = rows.k.astype(float)
    assert m["p_true"] == pytest.approx(1 / k) and m["logloss"] == pytest.approx(np.log(k))
    assert m["brier"] == pytest.approx((1 - 1 / k) ** 2 + (k - 1) / k**2)
    S = np.zeros((len(rows.y), K), dtype=bool)
    S[np.arange(len(rows.y)), rows.y] = True
    s = tw.set_metrics(S, rows)
    assert s["coverage"].min() == 1 and s["size"].max() == 1 and s["single"].min() == 1
    assert s["excluded"] == pytest.approx(k - 1) and s["uninformative"].max() == 0


def test_person_stat_weights_by_rows_and_bootstrap_ci():
    people = dist_people(30)
    rows = tw.build_rows(people, list(range(1, 31)))
    stat = tw.PersonStat(rows, tw.Boot.make(rows.n_persons, 300, 1))
    v = np.where(rows.k == 2, 1.0, 0.0)
    point, draws = stat(v, np.ones(len(v), dtype=bool))
    assert point == pytest.approx(1 / 3) and draws.shape == (300,) and np.nanmin(draws) <= point <= np.nanmax(draws)
    p_bin, _ = stat(v, rows.bucket == 0)
    assert p_bin == 1.0


def test_dist_evaluate_informative_model_beats_population_and_coverage_near_nominal():
    """合成資料：模型的機率有訊號（真實答案 70% 是它的傾向選項），基準只有分布；涵蓋率接近目標，模型的集合比較小。"""
    rng = np.random.default_rng(0)
    n, n_items = 400, 12
    keys = [(pid, f"Q{i}") for pid in range(1, n + 1) for i in range(n_items)]
    pref = rng.integers(0, 4, len(keys))
    y = np.where(rng.random(len(keys)) < 0.7, pref, rng.integers(0, 4, len(keys)))
    ids = sorted({key[1] for key in keys})
    pid_arr = np.array([key[0] for key in keys])
    rows = tw.Rows(pid_arr, pid_arr - 1, np.array([ids.index(key[1]) for key in keys]), ids, np.full(len(keys), 4), y,
                   np.ones(len(keys), dtype=int), keys)
    P = rng.gamma(1.0, size=(len(keys), 4))  # 連續的機率（分數有很多不同的值），傾向選項分到比較多
    P[np.arange(len(keys)), pref] += 4.0
    P /= P.sum(axis=1, keepdims=True)
    res = tw.dist_evaluate(rows, {"A": P}, [0.1], 0.01, reps=100, seed=3, split_reps=3)
    cov = res["conformal"]["0.1"]["A"]["global"]["all"]["coverage"]["value"]
    assert 0.87 < cov < 0.93
    assert res["conformal_paired"]["0.1"]["A - population"]["global"]["all"]["size"]["hi"] < 0  # 同樣涵蓋率，模型的集合顯著比較小
    assert res["probability_paired"]["A - population"]["all"]["logloss"]["hi"] < 0
    assert res["probability"]["population"]["all"]["p_true"]["value"] == pytest.approx(0.25, abs=0.02)  # 基準沒有個人訊號
    assert set(res["split_stability"]["0.1"]) == {"A", "population"}
    assert "只剩1個" in tw.format_dist({**res, "options": tw.option_distribution(rows)})


def test_dist_evaluate_without_models_runs_baseline_only():
    people = dist_people(20)
    rows = tw.build_rows(people, list(range(1, 21)))
    res = tw.dist_evaluate(rows, {}, [0.2], 0.01, reps=20, seed=0, split_reps=0)
    assert list(res["conformal"]["0.2"]) == ["population"] and res["split_stability"] == {}
    assert res["conformal_paired"]["0.2"] == {}


def test_dist_prompt_only_choice_groups_and_option_count():
    p = make_person()
    groups = tw.choice_groups(p)
    assert all(g.kind == "choice" for g in groups) and len(groups) == 5
    rp = tw.build_prompt(p, "A", "Gender: Female", tw.DIST_PROMPT_ID, groups)
    assert "Gender: Female" in rp.user and "exactly 6 numbers" in rp.user and "id: QID158" in rp.user
    assert "QID154" not in rp.user and "QID290" not in rp.user and "QID166" not in rp.user  # 滑桿與數字題不問
    assert "probs" in rp.system[0] and "Gender" not in rp.system[0]
    assert rp.prompt_hash != tw.build_prompt(p, "A", "Gender: Female").prompt_hash
    assert tw.dist_output_tokens(p) > tw.DIST_THINKING_ALLOWANCE


@needs_data
def test_end_to_end_dist_with_fake_model(tmp_path, monkeypatch):
    """假模型：90% 放在該人第 1-3 波的選項、其餘均分。跑完整流程：寫檔、續跑不重打、輸出 JSON。"""
    from llm import LLMResult

    monkeypatch.setattr(tw, "OUTPUTS", tmp_path / "outputs")
    people = tw.load_people()
    calls = []

    def fake_call(items, args):
        assert args.schema is tw.DIST_SCHEMA
        calls.append(len(items))
        results = {}
        for pid in items:
            answers = []
            for g in tw.choice_groups(people[pid]):
                for e in g.entries:
                    k = len(g.options)
                    probs = [10.0 / (k - 1)] * k
                    probs[int(e.prior or 1) - 1] = 90.0
                    answers.append({"id": e.id, "probs": probs})
            results[pid] = LLMResult(json.dumps({"answers": answers}), "fake", "end_turn", 100, 50, 10, 0)
        return results, {}

    monkeypatch.setattr(tw, "call_model", fake_call)
    out = tmp_path / "dist.json"
    monkeypatch.setattr(tw, "ROOT", Path("/"))
    monkeypatch.setattr(sys, "argv", ["twin_individual.py", "--mode", "dist", "--n", "20", "--chunk", "8", "--reps", "50",
                                      "--split-reps", "2", "--alphas", "0.2", "--out", str(out)])
    assert tw.main() == 0
    assert calls == [8, 8, 4, 8, 8, 4]
    result = json.loads(out.read_text(encoding="utf-8"))
    res = result["result"]
    assert result["experiment"] == "twin_individual_dist" and result["rows_dropped_for_invalid_output"] == 0
    assert res["options"]["persons"] == 20 and set(res["conformal"]["0.2"]) == {"A", "B", "population"}
    assert res["probability"]["A"]["all"]["p_true"]["value"] > res["probability"]["population"]["all"]["p_true"]["value"]
    assert result["responses"]["A"]["item_coverage_of_responding_persons"] == 1.0
    calls.clear()
    assert tw.main() == 0 and calls == []
    # dist 的回應檔和 point 模式分開
    assert (tmp_path / "outputs" / f"{tw.MODEL}_e-medium" / "dist_A.jsonl").exists()
