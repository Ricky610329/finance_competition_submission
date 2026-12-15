import numpy as np
import yaml

from survey.bootstrap import RunMatrix
from survey.indicators import load_indicator
from survey.scenarios import arc_elasticity, expand, mean_ci, option_share

SCENARIO = {
    "id": "toy",
    "prefix": "sc_toy",
    "title": "玩具情境",
    "domain": "insurance",
    "survey": {"mode": "web", "population": "成年人", "age_min": 20, "period": "2026-11"},
    "factors": {"price": [300, 1500], "billing": ["monthly", "annual"]},
    "questions": [{
        "key": "buy",
        "text": '保費是{% if billing == "monthly" %}每月 {{ "{:,}".format(price) }} 元{% else %}每年 {{ "{:,}".format(price * 12) }} 元{% endif %}。\n您會買嗎？',
        "options": ["會", "不會"],
    }],
}


def test_expand_renders_each_factor_combination(tmp_path):
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "scenario.yaml").write_text(yaml.safe_dump(SCENARIO, allow_unicode=True, sort_keys=False), encoding="utf-8")
    conditions = expand("toy", tmp_path)
    assert [c.id for c in conditions] == ["sc_toy_p0300_monthly", "sc_toy_p0300_annual", "sc_toy_p1500_monthly", "sc_toy_p1500_annual"]
    ind = load_indicator("sc_toy_p1500_annual", tmp_path / "toy" / "conditions")
    assert ind.questions[0].text == "保費是每年 18,000 元。您會買嗎？"
    assert ind.survey["period"] == "2026-11"
    before = (tmp_path / "toy" / "conditions" / "sc_toy_p0300_monthly" / "spec.yaml").stat().st_mtime_ns
    expand("toy", tmp_path)  # 內容沒變就不重寫
    assert (tmp_path / "toy" / "conditions" / "sc_toy_p0300_monthly" / "spec.yaml").stat().st_mtime_ns == before


def test_share_ci_and_elasticity(tmp_path):
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "scenario.yaml").write_text(yaml.safe_dump(SCENARIO, allow_unicode=True, sort_keys=False), encoding="utf-8")
    expand("toy", tmp_path)
    ind = load_indicator("sc_toy_p0300_monthly", tmp_path / "toy" / "conditions")
    m = RunMatrix(["P1", "P2"], {"buy": np.array([[0.8, 0.2], [0.4, 0.6]])}, {})
    assert option_share(m, ind, "buy", ["會"]) == {"P1": 0.8, "P2": 0.4}
    mean, lo, hi = mean_ci([0.5] * 10)
    assert mean == lo == hi == 0.5
    # 價格 +1 倍（中點 +66.7%）、接受度從 0.6 降到 0.3（中點 −66.7%）→ 彈性 −1
    assert abs(arc_elasticity(100, 200, 0.6, 0.3) + 1.0) < 1e-9
