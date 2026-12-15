"""scripts/experiments/ability_loading.py：計分、能力負荷、斜率、題目類型（不呼叫 API）。"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_DIR = Path(__file__).resolve().parents[1] / "scripts" / "experiments"
sys.path.insert(0, str(_DIR))
_spec = importlib.util.spec_from_file_location("ability_loading_script", _DIR / "ability_loading.py")
al = importlib.util.module_from_spec(_spec)
sys.modules["ability_loading_script"] = al
_spec.loader.exec_module(al)
tw = al.tw

needs_data = pytest.mark.skipif(not (al.RAW / "raw_data" / "wave 1 scores.csv").exists(), reason="需要 Twin-2K-500 原始資料")


# ---- 計分 ----


def test_rescore_crt2_lenient_on_case_and_float_format():
    r = pd.DataFrame({
        "QID52_TEXT": ["Emily", "emily", "June", "Emily."],
        "QID53_TEXT": ["0.0", "0", "27", "None"],
        "QID54_TEXT": ["2.0", "second", "1", "2nd"],
        "QID55_TEXT": ["8.0", "8", "7", "8"],
    }, dtype=object)
    assert al.rescore_crt2(r).tolist() == [4.0, 4.0, 0.0, 4.0]


def test_rescore_numeracy_and_finliteracy_keys():
    r = pd.DataFrame({
        "QID44_TEXT": ["500", "50"], "QID45_TEXT": ["10", "100"], "QID46_TEXT": ["20", "20.0"], "QID47_TEXT": ["0.1", "1"],
        "QID48_TEXT": ["100", "10"], "QID49_TEXT": ["5", "100"], "QID50_TEXT": ["0.05", "10 cents"], "QID51_TEXT": ["47", "24"],
    }, dtype=object)
    assert al.rescore_numeracy(r).tolist() == [8.0, 1.0]
    fin = pd.DataFrame({**{q: [a, 4] for q, a in al.FINLIT_KEY.items()}, "QID43_TEXT": ["Never", "12"]})
    assert al.rescore_finliteracy(fin).tolist() == [8.0, 0.0]
    five_cents = pd.DataFrame({f"QID{i}_TEXT": ["x"] for i in range(44, 52)}, dtype=object)
    five_cents["QID50_TEXT"] = "5 cents"
    assert al.rescore_numeracy(five_cents).tolist() == [1.0]


def test_zscores_composite_alpha_and_missing():
    rng = np.random.default_rng(0)
    g = rng.normal(size=500)
    scores = pd.DataFrame({"a": g + rng.normal(size=500), "b": g + rng.normal(size=500), "c": g + rng.normal(size=500), "const": np.ones(500)},
                          index=range(1, 501))
    z = al.zscores(scores)
    assert z["a"].mean() == pytest.approx(0, abs=1e-9) and z["a"].std(ddof=0) == pytest.approx(1) and (z["const"] == 0).all()
    c = al.composite(scores, ("a", "b", "c"))
    assert c.mean() == pytest.approx(0, abs=1e-9) and c.std(ddof=0) == pytest.approx(1)
    assert np.corrcoef(c, g)[0, 1] > 0.8
    assert 0.5 < al.cronbach_alpha(al.zscores(scores[["a", "b", "c"]])) < 0.9
    # 缺的測驗不算，其他測驗照算
    holes = scores.copy()
    holes.loc[1, "a"] = np.nan
    assert not np.isnan(al.composite(holes, ("a", "b", "c")).loc[1])


def test_item_type_rule_is_fixed_before_results():
    assert al.item_type("QID156") == "ability" and al.item_type("QID160") == "ability" and al.item_type("QID198") == "ability"
    assert al.item_type("QID166") == "ability" and al.item_type("QID196") == "ability"
    assert {al.item_type(q) for q in ("QID288", "QID289", "QID290")} == {"perception"}
    assert al.item_type("QID9_7") == "preference" and al.item_type("QID192") == "preference" and al.item_type("QID287") == "preference"
    assert al.item_type("QID182") == "preference"  # sunk cost：有規範答案，但仍歸偏好


# ---- 統計 ----


def test_spearman_ties_and_rows():
    x = np.array([1.0, 2, 3, 4, 5])
    assert al.spearman(x, x**3) == pytest.approx(1.0) and al.spearman(x, -x) == pytest.approx(-1.0)
    assert math.isnan(al.spearman(x, np.ones(5))) and math.isnan(al.spearman(x[:2], x[:2]))
    y = np.array([1.0, 1, 2, 2, 3])  # 同值用平均排名
    assert al.spearman(x, y) == pytest.approx(np.corrcoef(x, [1.5, 1.5, 3.5, 3.5, 5])[0, 1])
    X = np.vstack([x, x[::-1]])
    assert al.spearman_rows(X, np.vstack([x, x])).tolist() == pytest.approx([1.0, -1.0])
    assert al.spearman(np.array([1.0, np.nan, 3, 4]), np.array([2.0, 5, 6, 8])) == pytest.approx(1.0)  # 缺值略過


def test_item_boot_paired_and_ci_contains_point():
    rng = np.random.default_rng(1)
    x = rng.normal(size=80)
    y = x + rng.normal(size=80)
    b1, b2 = al.ItemBoot.make(80, 400, 3), al.ItemBoot.make(80, 400, 3)
    assert np.array_equal(b1.idx, b2.idx)
    c = b1.corr(x, y)
    assert c["lo"] < c["value"] < c["hi"] and c["lo"] > 0
    assert b1.mean(x)["lo"] < x.mean() < b1.mean(x)["hi"]
    assert al.ItemBoot.make(5, 10, 0).corr(np.ones(5), np.arange(5.0))["value"] is None  # 沒有變異


def _people_for_loading(n=60):
    """每人 3 個選擇題項：QID192 的答案隨能力變（高能力選 2），QID158 與能力無關，QID9_1 全部相同。"""
    people, z = {}, {}
    rng = np.random.default_rng(0)
    for pid in range(1, n + 1):
        ability = float(rng.normal())
        z[pid] = ability
        pick = 2 if ability > 0 else 1
        w = [
            {"ElementType": "Block", "BlockName": "a", "Questions": [{"QuestionID": "QID192", "QuestionText": "x", "QuestionType": "MC", "Options": ["s", "g"],
                                                                      "Answers": {"SelectedByPosition": pick}}]},
            {"ElementType": "Block", "BlockName": "b", "Questions": [{"QuestionID": "QID158", "QuestionText": "x", "QuestionType": "MC", "Options": ["1", "2", "3"],
                                                                      "Answers": {"SelectedByPosition": int(rng.integers(1, 4))}}]},
            {"ElementType": "Block", "BlockName": "c", "Questions": [{"QuestionID": "QID9_1", "QuestionText": "x", "QuestionType": "MC", "Options": ["y", "n"],
                                                                      "Answers": {"SelectedByPosition": 1}}]},
        ]
        people[pid] = tw.parse_person(pid, w, w)
    return people, pd.Series(z)


def test_loadings_pick_out_ability_item_and_min_n():
    people, z = _people_for_loading()
    table = al.human_table(people, list(people), {})
    L = al.loadings(table, z)
    assert L.loc["QID192", "rho"] > 0.7 and L.loc["QID192", "load"] == L.loc["QID192", "rho"]
    assert abs(L.loc["QID158", "rho"]) < 0.4 and np.isnan(L.loc["QID9_1", "rho"])  # 全部相同 → 沒有相關
    assert al.loadings(table.head(20), z, min_n=30)["rho"].isna().all()
    # 負相關保留正負號，load 取絕對值
    flipped = al.loadings(table, -z)
    assert flipped.loc["QID192", "rho"] < 0 and flipped.loc["QID192", "load"] > 0.7


def test_slope_units_and_flat_ai():
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    human = 0.5 * z + rng.normal(size=400) * 0.5
    sd = human.std()
    s_h = al.slope(human, z, sd)
    assert s_h == pytest.approx(0.5 / sd, rel=0.15)  # 單位：真人答案的標準差 / 認知 1 SD
    assert abs(al.slope(np.full(400, 3.0), z, sd)) < 1e-12  # 完全不隨能力變
    assert al.slope(human * 0.1, z, sd) == pytest.approx(s_h * 0.1)  # AI 答案的變動縮小 → 斜率縮小
    assert math.isnan(al.slope(human, z, 0.0)) and math.isnan(al.slope(human[:2], z[:2], 1.0))


def _synthetic_items(n=40, seed=0):
    rng = np.random.default_rng(seed)
    load = rng.uniform(0, 0.4, n)
    acc_ret = 0.85 - 0.1 * load + rng.normal(0, 0.01, n)
    acc_med = 0.75 + rng.normal(0, 0.02, n)
    acc_A = acc_med - 0.3 * load + rng.normal(0, 0.01, n)  # 能力負荷越高，AI 比基準越差
    acc_B = acc_A + 0.01
    items = pd.DataFrame({"acc_ret": acc_ret, "acc_med": acc_med, "acc_A": acc_A, "acc_B": acc_B, "n": 100,
                          "task": "t", "type": "preference", "kind": "choice", "qid": "Q"}, index=[f"Q{i}" for i in range(n)])
    for c in "AB":
        items[f"err_{c}"] = 1 - items[f"acc_{c}"]
        items[f"vs_med_{c}"] = items[f"acc_{c}"] - items["acc_med"]
        items[f"vs_ret_{c}"] = items[f"acc_{c}"] - items["acc_ret"]
    items["B_minus_A"] = items["acc_B"] - items["acc_A"]
    return items, load


def test_h1_h3_split_on_synthetic_items():
    items, load = _synthetic_items()
    boot = al.ItemBoot.make(len(items), 300, 0)
    h1 = al.h1_tests(items, load, ["A", "B"], boot)
    assert h1["A"]["load_vs_AI_minus_median(accuracy)"]["hi"] < -0.5  # 設計成負相關
    assert h1["controls"]["load_vs_retest_error"]["lo"] > 0
    sp = al.split_groups(items, load, ["A", "B"], 0, 300)
    assert sp["n_high"] + sp["n_low"] == len(items) and sp["median_load"] == pytest.approx(np.median(load), abs=1e-4)
    assert sp["high"]["A_minus_median"]["value"] < sp["low"]["A_minus_median"]["value"]
    assert sp["high_minus_low"]["A_minus_median"]["hi"] < 0
    assert sp["high"]["B_minus_A"]["value"] == pytest.approx(0.01)
    bt = al.by_type_table(items, pd.Series(load, index=items.index), ["A", "B"], 0, 100)
    assert bt["preference"]["n_items"] == 40 and bt["preference"]["load_vs_B_minus_A"] is not None


def test_slope_comparison_ratio_with_independent_sign():
    rng = np.random.default_rng(2)
    rows = []
    for item, sgn in (("I1", 1), ("I2", -1)):
        for pid in range(200):
            z = rng.normal()
            truth = sgn * z + rng.normal() * 0.5
            rows.append({"pid": pid, "item": item, "truth": truth, "z": z, "pred_A": 0.05 * sgn * z, "pred_B": 0.5 * sgn * z})
    pi = pd.DataFrame(rows)
    items = pd.DataFrame(index=["I1", "I2"])
    sign_out = pd.Series({"I1": 0.5, "I2": -0.5})  # 方向來自另一批人
    res = al.slope_comparison(pi, items, sign_out, pd.Series({"I1": 0.4, "I2": 0.3}), ["A", "B"], al.ItemBoot.make(2, 200, 0))
    assert res["n_items_high"] >= 1
    allr = res["all"]
    assert allr["A_over_human"]["value"] == pytest.approx(0.05 / 1.0, abs=0.04) and allr["B_over_human"]["value"] == pytest.approx(0.5, abs=0.2)
    assert allr["human_slope"]["value"] > 0.5  # 方向校正後兩題都是正的


# ---- 原始資料（沒有下載就略過）----


@needs_data
def test_real_scores_and_numeracy_rescore_matches_authors():
    scores = al.load_scores()
    assert scores.shape == (2058, 8) and scores.notna().all().all()
    assert (scores.max() <= pd.Series({k: v["max"] for k, v in al.COGNITIVE_TESTS.items()})).all() and (scores.min() >= 0).all()
    mine = al.rescored_scores(scores.index)
    assert (mine["numeracy"] == scores["numeracy"]).all()  # 我們重算的數學能力和作者的計分檔完全一致
    assert np.corrcoef(mine["crt2"], scores["crt2"])[0, 1] > 0.7 and np.corrcoef(mine["finliteracy"], scores["finliteracy"])[0, 1] > 0.8
    z = al.composite(scores)
    assert z.index.tolist() == list(range(1, 2059)) and abs(z.mean()) < 1e-9
    assert 0.6 < al.cronbach_alpha(al.zscores(scores)) < 0.85


@needs_data
def test_real_main_runs_offline_with_existing_responses(tmp_path, monkeypatch):
    if not (tw.OUTPUTS / f"{tw.MODEL}_e-medium" / "B.jsonl").exists():
        pytest.skip("需要已完成的 Haiku 回應")
    monkeypatch.setattr(al, "ROOT", Path("/"))
    out = tmp_path / "ability.json"
    monkeypatch.setattr(sys, "argv", ["ability_loading.py", "--reps", "50", "--out", str(out)])
    assert al.main() == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["api_calls"] == 0 and res["design"]["n_items"] > 100
    assert set(res["by_type"]) == {"ability", "perception", "preference"}
    assert all(0 <= i["load_300"] <= 1 for i in res["items"])
