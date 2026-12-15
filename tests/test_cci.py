import re
from pathlib import Path

import pandas as pd
import pytest

from ingest import cci
from ingest.cci import COLUMNS, compute_indices, parse_report, published_indices, validate, write_curated
from survey.cci_questions import CORE_KEYS, GROUPS, QUESTION_BY_KEY, QUESTIONS, compute_index

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "cci"


def _dist(n: int) -> list[float]:
    """n 個選項、加總剛好 100 的分布（0.1 為單位）。"""
    base = [round(100 / n, 1)] * n
    base[0] = round(100 - sum(base[1:]), 1)
    return base


def _frame() -> pd.DataFrame:
    rows = []
    for q in QUESTIONS:
        for gt, groups in GROUPS.items():
            for g in groups:
                for o, p in zip(q.options, _dist(len(q.options))):
                    rows.append(("2026-10", q.key, gt, g, o, p))
    return pd.DataFrame(rows, columns=COLUMNS)


def _published(df: pd.DataFrame) -> dict:
    return {k: v for k, v in compute_indices(df).items() if k[1] in ("total", "sex")}


def test_good_frame_passes():
    df = _frame()
    assert validate(df, _published(df)) == []


def test_row_sum_failure_detected():
    df = _frame()
    mask = (df["question"] == "stock") & (df["group"] == "男") & (df["option"] == "是")
    df.loc[mask, "pct"] += 1.0
    problems = validate(df, {})
    assert any("stock sex/男" in p and "加總" in p for p in problems)


def test_index_mismatch_detected():
    df = _frame()
    published = _published(df)
    published[("price", "total", "總計")] += 0.5
    problems = validate(df, published)
    assert len(problems) == 1 and "price total/總計" in problems[0]


def test_small_index_difference_tolerated():
    df = _frame()
    published = _published(df)
    published[("price", "sex", "女")] += 0.1
    assert validate(df, published) == []


def test_missing_group_and_option_detected():
    df = _frame()
    no_group = df[~((df["question"] == "family") & (df["group"] == "60+"))]
    assert any("family: 缺少組別 age/60+" in p for p in validate(no_group, {}))
    no_option = df[~((df["question"] == "stock") & (df["group"] == "總計") & (df["option"] == "不知道"))]
    assert any("stock total/總計: 選項" in p for p in validate(no_option, {}))


def test_missing_published_total_reported():
    df = _frame()
    published = _published(df)
    del published[("cci", "total", "總計")]
    assert any("cci" in p and "未公布" in p for p in validate(df, published))


def test_index_formula():
    stock = QUESTION_BY_KEY["stock"]
    assert compute_index(stock, {"是": 13.6, "不是": 77.7, "不知道": 8.7}) == pytest.approx(35.9)
    family = QUESTION_BY_KEY["family"]
    pcts = {"好很多": 0.8, "稍好": 8.3, "不變": 48.3, "稍壞": 37.0, "壞很多": 5.6, "不知道": 0.0}
    assert compute_index(family, pcts) == pytest.approx(100 + 0.8 + 4.15 - 18.5 - 5.6)
    price = QUESTION_BY_KEY["price"]
    assert compute_index(price, {"下跌": 0.8, "維持穩定": 7.5, "小幅上漲": 42.3, "大幅上漲": 45.9, "不知道": 3.5}) == pytest.approx(37.5)
    # 全部不變 -> 中立 100
    assert compute_index(QUESTION_BY_KEY["durable"], {"不變": 100.0}) == pytest.approx(100.0)


def test_cci_is_mean_of_core_indices():
    df = _frame()
    comp = compute_indices(df)
    expected = sum(comp[(k, "total", "總計")] for k in CORE_KEYS) / 6
    assert comp[("cci", "total", "總計")] == pytest.approx(expected)
    assert len(CORE_KEYS) == 6


def test_write_curated_utf8_lf(tmp_path):
    out = write_curated(_frame(), tmp_path)
    assert out.name == "cci_202610.csv"
    raw = out.read_bytes()
    assert b"\r" not in raw
    assert "總計" in raw.decode("utf-8")


def _need(name: str) -> Path:
    path = RAW / name
    if not path.exists():
        pytest.skip(f"missing {path}")
    return path


@pytest.fixture(scope="module")
def oct_pdf() -> Path:
    return _need("cci_1151027.pdf")


@pytest.fixture(scope="module")
def oct_df(oct_pdf) -> pd.DataFrame:
    return parse_report(oct_pdf)


def test_real_oct_stock_numbers(oct_df):
    def pct(group, option):
        row = oct_df[(oct_df["question"] == "stock") & (oct_df["group"] == group) & (oct_df["option"] == option)]
        return row["pct"].item()

    assert oct_df["period"].unique().tolist() == ["2026-10"]
    assert [pct("總計", o) for o in ("是", "不是", "不知道")] == [13.6, 77.7, 8.7]
    assert [pct("男", o) for o in ("是", "不是", "不知道")] == [11.0, 80.6, 8.5]
    assert [pct("女", o) for o in ("是", "不是", "不知道")] == [15.2, 75.9, 8.9]
    assert [pct("20-29", o) for o in ("是", "不是", "不知道")] == [11.8, 82.6, 5.6]
    assert [pct("國小及以下", o) for o in ("是", "不是", "不知道")] == [23.0, 70.9, 6.1]


def test_real_oct_validates(oct_pdf, oct_df):
    indices = published_indices(oct_pdf)
    assert indices[("cci", "total", "總計")] == 66.27
    assert indices[("stock", "sex", "男")] == 30.4
    assert validate(oct_df, indices) == []
    assert len(oct_df) == sum(len(q.options) for q in QUESTIONS) * 13


def test_real_oct_question_wording_matches_pdf(oct_pdf):
    text = "".join(re.sub(r"\s+", "", t) for t in cci._pages(str(oct_pdf)))
    for q in QUESTIONS:
        assert q.text in text, q.key


def test_real_sep_validates():
    pdf = _need("cci_1150929.pdf")
    df = parse_report(pdf)
    assert df["period"].unique().tolist() == ["2026-09"]
    assert validate(df, published_indices(pdf)) == []
