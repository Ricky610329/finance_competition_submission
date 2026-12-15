import itertools

import pandas as pd
import pytest

from personas.sampler import SamplerConfig, age_range, cci_age_group, sample_personas, systematic_pps
from personas.store import PersonaSetError, freeze, load_persona_set
from personas.validate import target_population, validate_personas

COUNTIES = ["臺北市", "新北市", "花蓮縣"]
AGE5 = ["15-19", "20-24", "25-29", "30-34", "60-64", "65-69"]
MARITAL = ["未婚", "有偶"]
EDU = ["國小畢以下", "高中畢", "大畢", "碩畢"]


@pytest.fixture
def tables():
    rows = []
    for i, (c, s, a, m, e) in enumerate(itertools.product(COUNTIES, ["男", "女"], AGE5, MARITAL, EDU)):
        rows.append({"county": c, "sex": s, "age5": a, "marital": m, "education": e, "count": (i * 37) % 101 + 5})
    joint = pd.DataFrame(rows)
    single_age = pd.DataFrame(
        [{"county": c, "sex": s, "age": age, "count": 10 + age % 7} for c in COUNTIES for s in ["男", "女"] for age in range(15, 101)]
    )
    labor = pd.DataFrame(
        [
            {"sex": s, "age_group": g, "status": st, "share": sh}
            for s in ["男", "女"]
            for g, shares in {"15-24": (0.3, 0.05, 0.65), "25-64": (0.75, 0.03, 0.22), "65+": (0.1, 0.0, 0.9)}.items()
            for st, sh in zip(["就業", "失業", "非勞動力"], shares)
        ]
    )
    return joint, single_age, labor


def test_age_helpers():
    assert age_range("20-24") == (20, 24)
    assert age_range("100+") == (100, 200)
    assert age_range("65歲以上") == (65, 200)
    assert cci_age_group(29) == "20-29"
    assert cci_age_group(73) == "60+"


def test_systematic_pps_proportional():
    import numpy as np

    idx = systematic_pps(np.array([1.0, 3.0, 6.0]), 10, np.random.default_rng(0))
    assert list(np.bincount(idx, minlength=3)) == [1, 3, 6]


def test_sampling_reproducible_and_valid(tables):
    joint, single_age, labor = tables
    config = SamplerConfig(n=2000, seed=7)
    a = sample_personas(joint, single_age, labor, config)
    b = sample_personas(joint, single_age, labor, config)
    pd.testing.assert_frame_equal(a, b)
    assert a["age"].min() >= 20
    assert a["persona_id"].iloc[0] == "P0001"

    report = validate_personas(a, target_population(joint, labor))
    assert report["violations"] == []
    assert report["passed"], report


def test_validation_detects_bias(tables):
    joint, single_age, labor = tables
    personas = sample_personas(joint, single_age, labor, SamplerConfig(n=500, seed=1))
    skewed = personas.assign(sex="男")
    report = validate_personas(skewed, target_population(joint, labor))
    assert not report["passed"]
    assert report["marginals"]["sex"] > 0.3


def test_freeze_and_load_roundtrip(tmp_path):
    records = [{"persona_id": "P0002", "sex": "女"}, {"persona_id": "P0001", "sex": "男"}]
    folder = freeze("t1", records, manifest={"seed": 1}, validation={"passed": True}, base_dir=tmp_path)
    loaded = load_persona_set("t1", base_dir=tmp_path)
    assert [r["persona_id"] for r in loaded] == ["P0001", "P0002"]

    # CRLF checkout 不影響 hash
    path = folder / "personas.jsonl"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert load_persona_set("t1", base_dir=tmp_path) == loaded

    # 內容被改就報錯
    path.write_text(path.read_text(encoding="utf-8").replace("女", "男"), encoding="utf-8")
    with pytest.raises(PersonaSetError):
        load_persona_set("t1", base_dir=tmp_path)

    with pytest.raises(PersonaSetError):
        freeze("t1", records, manifest={}, validation={"passed": True}, base_dir=tmp_path)
    with pytest.raises(PersonaSetError):
        freeze("t2", records, manifest={}, validation={"passed": False}, base_dir=tmp_path)
