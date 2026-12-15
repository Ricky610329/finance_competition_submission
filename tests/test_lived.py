from memory.lived import latest_known, level_of, lived_lines, measure
from survey.runner import RunConfig

RULES = {
    "version": "lived-test", "cutoff_day": 17,
    "items": {
        "food": {"who": "all", "series": ["food"], "measure": "yoy", "levels": [[0.0, "便宜"], [3.0, "差不多"], [None, "漲"]]},
        "stock": {"who": "investing", "series": ["taiex"], "measure": "taiex_1m", "levels": [[-5.0, "賠"], [5.0, None], [None, "賺"]]},
        "job": {"who": "employed", "series": ["hours_{industry}"], "measure": "pct12", "levels": [[-10.0, "閒"], [10.0, None], [None, "忙"]]},
    },
    "industry_series": {"electronics": "elec"},
}
PHRASES = {"food": {"便宜": ["a"], "差不多": ["b"], "漲": ["c"]}, "stock": {"賠": ["d"], "賺": ["e"]}, "job": {"閒": ["f"], "忙": ["g"]}}
MONTHLY = {
    "food": {"2026-07": (4.0, "2026-08-05"), "2026-08": (1.0, "2026-09-05")},  # 8 月的資料 9/5 才公布
    "hours_elec": {"2025-06": (10.0, "2025-08-20"), "2026-06": (12.0, "2026-08-10")},
}
TAIEX = (("2026-07-17", 100.0), ("2026-08-14", 110.0), ("2026-08-18", 90.0))
P = {"persona_id": "p1"}


def test_only_released_data_is_used():
    assert latest_known(MONTHLY["food"], "2026-08-17") == "2026-07"
    assert measure(RULES["items"]["food"], ["food"], "2026-08-17", MONTHLY, TAIEX) == 4.0


def test_levels_and_skipped_level():
    assert level_of(RULES["items"]["food"]["levels"], -1) == "便宜"
    assert level_of(RULES["items"]["food"]["levels"], 3.0) == "漲"
    assert level_of(RULES["items"]["stock"]["levels"], 0.0) is None  # 中間不提


def test_who_filters_and_measures():
    args = dict(rules=RULES, phrases=PHRASES, monthly=MONTHLY, taiex=TAIEX)
    # 股價：8/17 以前最後收盤 110，對 7/17 的 100 → +10% → 賺；工時 +20% → 忙
    assert lived_lines(P, {"investing": True}, "electronics", "2026-08", **args) == ["c", "e", "g"]
    assert lived_lines(P, {"investing": False}, "not_employed", "2026-08", **args) == ["c"]
    assert lived_lines(P, None, "education", "2026-08", **args) == ["c"]  # 沒有對應的行業資料就不給工作項目


def test_run_id():
    assert "X-lived-v1" in RunConfig(indicator="i", persona_set="s", lived="lived-v1").run_id
    assert "X-" not in RunConfig(indicator="i", persona_set="s").run_id
