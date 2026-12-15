import pytest

from memory.events import parse_spec, select_events
from survey.runner import RunConfig


EVENTS = [
    {"id": "a", "date": "2026-07-10", "scope": "national", "title": "A", "facts": ["fa"], "salience": 3},
    {"id": "b", "date": "2026-09-20", "scope": "national", "title": "B", "facts": ["fb"], "salience": 3},  # 調查月中旬之後
    {"id": "c", "date": "2026-05-01", "scope": "national", "title": "C", "facts": ["fc"], "salience": 3},  # 超出 3 個月
    {"id": "d", "date": "2026-08-01", "scope": "regional", "regions": ["花蓮縣"], "title": "D", "facts": [], "salience": 3},
    {"id": "e", "date": "2026-08-05", "scope": "national", "title": "E", "facts": [], "salience": 1},
]
PERSON = {"persona_id": "p1", "age": 40, "labor_status": "就業", "county": "臺北市"}


def test_window_region_and_notice_all():
    got = select_events(PERSON, {"information_exposure": 50}, EVENTS, "2026-09", months=3, notice_all=True)
    assert [e["text"] for e in got] == ["A：fa", "E"]
    hualien = select_events({**PERSON, "county": "花蓮縣"}, {"information_exposure": 50}, EVENTS, "2026-09", notice_all=True)
    assert "D" in [e["text"] for e in hualien]


def test_notice_probability_depends_on_exposure():
    people = [{**PERSON, "persona_id": f"p{i}"} for i in range(2000)]
    share = lambda x: sum(any(e["text"] == "E" for e in select_events(p, {"information_exposure": x}, EVENTS, "2026-09"))
                          for p in people) / len(people)
    assert share(10) < share(90)
    assert 0.2 < share(50) < 0.5  # salience 1 的基準 0.35


def test_spec_and_run_id():
    assert parse_spec("life_events@x+y") == ("life_events", ("x", "y"))
    cfg = RunConfig(indicator="i", persona_set="s", events="life_events@x", events_months=2, events_all=True, state="drunk")
    assert "E-life_events@x-2m-all" in cfg.run_id and "S-drunk" in cfg.run_id
    assert "E-" not in RunConfig(indicator="i", persona_set="s").run_id


PERCEPTION = {
    "a": {"household_salience": 1, "audiences": ["有投資股票或基金的人"],
          "versions": [{"channel": "電視新聞", "text": "v1"}, {"channel": "LINE 群組轉傳", "text": "v2"}, {"channel": "親友同事聊天", "text": "v3"}]},
    "e": {"household_salience": 3, "audiences": [], "versions": [{"channel": "電視新聞", "text": "e1"}] * 3},
}


def test_perception_text_and_household_attention():
    got = select_events(PERSON, {"information_exposure": 50}, EVENTS, "2026-09", notice_all=True, perception=PERCEPTION)
    assert got[0]["text"] in {"（電視新聞）v1", "（LINE 群組轉傳）v2", "（親友同事聊天）v3"}  # 沒有原始標題與數字
    people = [{**PERSON, "persona_id": f"p{i}"} for i in range(2000)]
    share = lambda life: sum(any(e["month"] == "2026-07" for e in select_events(p, {"information_exposure": 50}, EVENTS, "2026-09",
                                                                                  perception=PERCEPTION, life=life))
                             for p in people) / len(people)
    assert 0.25 < share({"investing": False}) < 0.45  # 家庭注意度 1
    assert 0.55 < share({"investing": True}) < 0.75  # 特別對象加一級
    versions = {select_events({**PERSON, "persona_id": f"p{i}"}, {"information_exposure": 50}, EVENTS, "2026-09", notice_all=True,
                              perception=PERCEPTION)[0]["text"] for i in range(50)}
    assert len(versions) == 3


def test_perception_missing_event_and_run_id():
    with pytest.raises(KeyError):
        select_events(PERSON, {"information_exposure": 50}, EVENTS, "2026-09", notice_all=True, perception={"a": PERCEPTION["a"]})
    cfg = RunConfig(indicator="i", persona_set="s", events="x", events_perception="perceived-v1")
    assert "E-x-3m-Pperceived-v1" in cfg.run_id
    assert "-P" not in RunConfig(indicator="i", persona_set="s", events_perception="perceived-v1").run_id


def test_respondents_life_filter():
    from types import SimpleNamespace

    from survey.runner import respondents
    people = [{"persona_id": f"p{i}"} for i in range(4)]
    life = {"p0": {"mortgage": True}, "p1": {"mortgage": False}, "p2": {"mortgage": True}}
    ind = SimpleNamespace(id="x", survey={"life_filter": {"mortgage": True}}, eligible=lambda p: True)
    assert [p["persona_id"] for p in respondents(people, ind, None, life)] == ["p0", "p2"]
    with pytest.raises(ValueError):
        respondents(people, ind, None)
