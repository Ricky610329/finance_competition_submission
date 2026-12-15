"""scripts/check_claims.py：結論登錄表的驗證、舊說法掃描、總表產生（只讀檔，不呼叫 API）。

除了最後一個測試，全部用 tmp_path 的小型假 repo，不依賴真實 repo 的內容。
"""

from __future__ import annotations

import copy
import importlib.util
import io
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_claims", ROOT / "scripts" / "check_claims.py")
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

X_MD = "# 文件\n\n結果：差 +3.24% [3.04, 3.45]；另一個數字 +7.77。\n"
R_JSON = (
    '{"a": {"b": 3.2412, "lo": 3.04, "hi": 3.45, "frac": 0.0324, "neg": -4.1, "c": 9.99,'
    ' "items": [{"name": "p", "v": 1.5}, {"name": "q", "v": 2.5}]}, "s": "text"}'
)


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """假 root：docs/x.md 與 docs/experiments/r.json（沒有 registry.yaml，也不是 git repo）。"""
    (tmp_path / "docs" / "experiments").mkdir(parents=True)
    (tmp_path / "docs" / "x.md").write_text(X_MD, encoding="utf-8")
    (tmp_path / "docs" / "experiments" / "r.json").write_text(R_JSON, encoding="utf-8")
    return tmp_path


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def value(**over) -> dict:
    v = {
        "label": "差", "show": "+3.24", "unit": "%", "ci": ["3.04", "3.45"],
        "source": {"file": "docs/experiments/r.json", "path": "a.b", "ci_path": ["a.lo", "a.hi"]},
    }
    v.update(over)
    return v


def claim(**over) -> dict:
    c = {
        "id": "t-a", "status": "現行", "verdict": "成功", "statement": "一句話",
        "values": [value()], "source_doc": "docs/x.md", "cited_in": [], "date": "2026-11-26",
    }
    c.update(over)
    return c


def topic(claims: list[dict], tid: str = "t", docs: list[str] | None = None) -> dict:
    return {"id": tid, "title": f"主題 {tid}", "order": 1, "docs": ["docs/x.md"] if docs is None else docs,
            "claims": claims, "file": f"{tid}.yaml"}


def errs(root: Path, claims: list[dict], rules: dict | None = None) -> list[str]:
    return cc.validate([topic(copy.deepcopy(claims))], rules or {}, root)


def has(errors: list[str], *words: str) -> bool:
    return any(all(w in e for w in words) for e in errors)


# ------------------------------------------------------------------ normalize / number_pattern


def test_normalize_symbols_and_thousands() -> None:
    assert cc.normalize("−3.24") == "-3.24"
    assert cc.normalize("12.5％") == "12.5%"
    assert cc.normalize("29,090") == "29090"
    assert cc.normalize("1,234,567") == "1234567"
    assert cc.normalize("[3.04, 3.45]") == "[3.04, 3.45]"


def hit(show: str, text: str, any_sign: bool = False) -> bool:
    return bool(cc.number_pattern(show, any_sign).search(cc.normalize(text)))


def test_number_pattern_not_part_of_longer_number() -> None:
    assert hit("0.91", "值 0.91。")
    assert not hit("0.91", "值 10.91")
    assert not hit("0.91", "值 0.915")
    assert not hit("0.91", "值 3.0.91")


def test_number_pattern_unsigned_excludes_negative() -> None:
    assert hit("3.24", "差 3.24%")
    assert not hit("3.24", "差 -3.24%")
    assert not hit("3.24", "差 −3.24%")
    assert not hit("3.24", "差 − 3.24%")


def test_number_pattern_plus_matches_both() -> None:
    assert hit("+3.24", "差 3.24%")
    assert hit("+3.24", "差 +3.24%")
    assert not hit("+3.24", "差 −3.24%")


def test_number_pattern_negative_only_negative() -> None:
    assert hit("-1.31", "差 −1.31")
    assert hit("-1.31", "差 -1.31")
    assert not hit("-1.31", "差 1.31")
    assert not hit("-1.31", "差 +1.31")


def test_number_pattern_any_sign() -> None:
    assert hit("3.24", "差 3.24", any_sign=True)
    assert hit("3.24", "差 −3.24", any_sign=True)
    assert hit("-3.24", "差 3.24", any_sign=True)
    assert not hit("3.24", "差 13.24", any_sign=True)


def test_number_pattern_integer() -> None:
    assert hit("11", "共 11 人")
    assert hit("11", "共 11。")
    assert not hit("11", "共 110 人")
    assert not hit("11", "共 11.5 人")


def test_number_pattern_rejects_bad_show() -> None:
    with pytest.raises(ValueError):
        cc.number_pattern("約3")


# ------------------------------------------------------------------ resolve


def test_resolve_dotted_and_list_index() -> None:
    data = {"a": {"b": [10, 20, {"c": 5}]}}
    assert cc.resolve(data, "a.b.1") == 20
    assert cc.resolve(data, "a.b.2.c") == 5
    assert cc.resolve(data, ["a", "b", 0]) == 10


def test_resolve_key_value_selects_element() -> None:
    data = {"items": [{"name": "p", "v": 1.5}, {"name": "q", "v": 2.5}]}
    assert cc.resolve(data, "items.name=q.v") == 2.5
    assert cc.resolve({"items": [{"n": 3, "v": 9}]}, "items.n=3.v") == 9  # 比對時轉成字串


@pytest.mark.parametrize("path", ["a.zzz", "a.b.5", "a.b.x", "a.b.name=q", "a.b.0.deeper"])
def test_resolve_missing_raises_keyerror(path: str) -> None:
    with pytest.raises(KeyError):
        cc.resolve({"a": {"b": [1, 2]}}, path)


# ------------------------------------------------------------------ validate：數字


def test_validate_clean_claim_passes(root: Path) -> None:
    assert errs(root, [claim()]) == []


def test_validate_value_mismatch(root: Path) -> None:
    errors = errs(root, [claim(values=[value(show="+3.30", ci=None, source={"file": "docs/experiments/r.json", "path": "a.b"})])])
    assert has(errors, "t-a", "+3.30", "結果檔是")


def test_validate_rounding_by_show_decimals(root: Path) -> None:
    # 3.2412 依兩位小數是 3.24；一位小數是 3.2
    src = {"file": "docs/experiments/r.json", "path": "a.b"}
    write(root, "docs/x.md", "差 3.2。\n")
    assert errs(root, [claim(values=[value(show="3.2", ci=None, source=src)])]) == []


def test_validate_scale(root: Path) -> None:
    src = {"file": "docs/experiments/r.json", "path": "a.frac", "scale": 100}
    assert errs(root, [claim(values=[value(ci=None, source=src)])]) == []
    src_bad = {"file": "docs/experiments/r.json", "path": "a.frac"}
    assert has(errs(root, [claim(values=[value(ci=None, source=src_bad)])]), "結果檔是")


def test_validate_sign_any(root: Path) -> None:
    write(root, "docs/x.md", "差 4.1%。\n")
    src = {"file": "docs/experiments/r.json", "path": "a.neg"}
    assert errs(root, [claim(values=[value(show="4.1", ci=None, source=src, sign="any")])]) == []
    # 沒有 sign: any 時，結果檔 −4.1 與 show 4.1 不一致
    assert has(errs(root, [claim(values=[value(show="4.1", ci=None, source=src)])]), "結果檔是")


def test_validate_sign_must_be_any(root: Path) -> None:
    assert has(errs(root, [claim(values=[value(sign="both")])]), "sign 只能是 any")


def test_validate_ci_path_mismatch(root: Path) -> None:
    write(root, "docs/x.md", "差 +3.24% [3.04, 3.50]\n")
    errors = errs(root, [claim(values=[value(ci=["3.04", "3.50"])])])
    assert has(errors, "區間上界")
    assert not has(errors, "區間下界")


def test_validate_ci_path_needs_ci(root: Path) -> None:
    assert has(errs(root, [claim(values=[value(ci=None)])]), "ci_path", "ci")


def test_validate_path_not_resolvable(root: Path) -> None:
    src = {"file": "docs/experiments/r.json", "path": "a.zzz"}
    assert has(errs(root, [claim(values=[value(ci=None, source=src)])]), "路徑解不到")


def test_validate_path_not_number(root: Path) -> None:
    src = {"file": "docs/experiments/r.json", "path": "s"}
    assert has(errs(root, [claim(values=[value(ci=None, source=src)])]), "不是數字")


def test_validate_key_value_path(root: Path) -> None:
    write(root, "docs/x.md", "差 2.5。\n")
    src = {"file": "docs/experiments/r.json", "path": "a.items.name=q.v"}
    assert errs(root, [claim(values=[value(show="2.5", ci=None, source=src)])]) == []


def test_validate_result_file_missing(root: Path) -> None:
    src = {"file": "docs/experiments/nope.json", "path": "a.b"}
    assert has(errs(root, [claim(values=[value(ci=None, source=src)])]), "結果檔不存在")


@pytest.mark.parametrize("show", [3.24, "約3", "", None, "3.2.4"])
def test_validate_bad_show(root: Path, show) -> None:
    errors = errs(root, [claim(values=[value(show=show, ci=None)])])
    assert has(errors, "show")


def test_validate_bad_ci_format(root: Path) -> None:
    assert has(errs(root, [claim(values=[value(ci=["3.04"], source={"doc": "docs/x.md"})])]), "ci 要是兩個")


def test_validate_source_needs_exactly_one_of_file_doc(root: Path) -> None:
    assert has(errs(root, [claim(values=[value(source={})])]), "source 要有 file")
    both = {"file": "docs/experiments/r.json", "path": "a.b", "doc": "docs/x.md"}
    assert has(errs(root, [claim(values=[value(source=both)])]), "source 要有 file")
    assert has(errs(root, [claim(values=[value(source={"file": "docs/experiments/r.json"})])]), "要有 path")


def test_validate_source_unknown_key(root: Path) -> None:
    src = {"file": "docs/experiments/r.json", "path": "a.b", "foo": 1}
    assert has(errs(root, [claim(values=[value(ci=None, source=src)])]), "source 有不認得的欄位 foo")


def test_validate_value_unknown_key_and_missing_label(root: Path) -> None:
    errors = errs(root, [claim(values=[value(ci=None, extra=1, label="")])])
    assert has(errors, "不認得的欄位 extra")
    assert has(errors, "沒有 label")


# ------------------------------------------------------------------ validate：source doc

def test_validate_source_doc_form_passes(root: Path) -> None:
    assert errs(root, [claim(values=[value(ci=None, source={"doc": "docs/x.md"})])]) == []


def test_validate_source_doc_form_number_missing(root: Path) -> None:
    errors = errs(root, [claim(values=[value(show="+5.55", ci=None, source={"doc": "docs/x.md"})])])
    assert has(errors, "在來源文件 docs/x.md 找不到")


def test_validate_source_doc_form_file_missing(root: Path) -> None:
    errors = errs(root, [claim(values=[value(ci=None, source={"doc": "docs/none.md"})])])
    assert has(errors, "來源文件不存在")


def test_validate_number_not_in_source_doc(root: Path) -> None:
    # 結果檔 a.c = 9.99 對得上，但 docs/x.md 沒有這個數字
    src = {"file": "docs/experiments/r.json", "path": "a.c"}
    errors = errs(root, [claim(values=[value(show="9.99", ci=None, source=src)])])
    assert has(errors, "source_doc docs/x.md 找不到")


def test_validate_source_doc_missing_or_absent(root: Path) -> None:
    assert has(errs(root, [claim(source_doc="docs/none.md", values=[])]), "source_doc 不存在")
    c = claim(values=[])
    del c["source_doc"]
    assert has(errs(root, [c]), "要有 source_doc")


# ------------------------------------------------------------------ validate：cited_in 與主要數字

def two_value_claim(**over) -> dict:
    vals = [value(label="第一", show="+3.24", ci=None, source={"doc": "docs/x.md"}),
            value(label="第二", show="+7.77", ci=None, source={"doc": "docs/x.md"})]
    return claim(values=vals, **over)


def test_validate_first_value_is_key_when_no_key(root: Path) -> None:
    write(root, "docs/y.md", "只有第二個數字 +7.77。\n")
    errors = errs(root, [two_value_claim(cited_in=["docs/y.md"])])
    assert has(errors, "docs/y.md", "第一", "找不到")


def test_validate_non_key_value_not_required_in_cited(root: Path) -> None:
    write(root, "docs/y.md", "只有第一個數字 +3.24。\n")
    assert errs(root, [two_value_claim(cited_in=["docs/y.md"])]) == []


def test_validate_key_true_overrides_first(root: Path) -> None:
    write(root, "docs/y.md", "只有第一個數字 +3.24。\n")
    c = two_value_claim(cited_in=["docs/y.md"])
    c["values"][1]["key"] = True
    errors = errs(root, [c])
    assert has(errors, "docs/y.md", "第二", "找不到")
    assert not has(errors, "第一")


def test_validate_cited_doc_missing(root: Path) -> None:
    assert has(errs(root, [two_value_claim(cited_in=["docs/none.md"])]), "cited_in 的文件不存在")


def test_validate_cited_in_bad_type(root: Path) -> None:
    assert has(errs(root, [two_value_claim(cited_in="docs/x.md")]), "cited_in 要是文件路徑的清單")


def test_validate_topic_docs_missing(root: Path) -> None:
    errors = cc.validate([topic([claim(values=[])], docs=["docs/nope.md"])], {}, root)
    assert has(errors, "topic.docs 的文件不存在")


# ------------------------------------------------------------------ validate：status / verdict / id

def test_validate_current_needs_verdict(root: Path) -> None:
    c = claim(values=[])
    del c["verdict"]
    assert has(errs(root, [c]), "現行的結論要有 verdict")
    assert has(errs(root, [claim(values=[], verdict="贏了")]), "verdict")


def test_validate_description_must_not_have_verdict(root: Path) -> None:
    assert has(errs(root, [claim(values=[], status="描述")]), "描述不填 verdict")
    c = claim(values=[], status="描述")
    del c["verdict"]
    assert errs(root, [c]) == []


def test_validate_unknown_status(root: Path) -> None:
    assert has(errs(root, [claim(values=[], status="過時")]), "status 要是")


def test_validate_unknown_claim_key(root: Path) -> None:
    assert has(errs(root, [claim(values=[], foo="bar")]), "不認得的欄位 foo")


def test_validate_id_must_start_with_topic_id(root: Path) -> None:
    assert has(errs(root, [claim(values=[], id="other-a")]), "要以主題 id")
    assert errs(root, [claim(values=[], id="t")]) == []  # 等於主題 id 也可以
    assert has(errs(root, [claim(values=[], id="tx-a")]), "要以主題 id")  # 只是字首相同不算


def test_validate_id_format(root: Path) -> None:
    assert has(errs(root, [claim(values=[], id="T_a")]), "id 要是小寫英數加連字號")


def test_validate_duplicate_id(root: Path) -> None:
    errors = errs(root, [claim(values=[]), claim(values=[])])
    assert has(errors, "t-a", "id 重複")


@pytest.mark.parametrize("statement", ["我們贏了對照", "他輸了", ""])
def test_validate_statement_rules(root: Path, statement: str) -> None:
    assert errs(root, [claim(values=[], statement=statement)]) != []


def test_validate_statement_allows_input_words(root: Path) -> None:
    assert errs(root, [claim(values=[], statement="輸入與輸出的差異")]) == []


def test_validate_statement_no_pipe(root: Path) -> None:
    assert has(errs(root, [claim(values=[], statement="a|b")]), "不能有 | 或換行")


def test_validate_date_format(root: Path) -> None:
    assert has(errs(root, [claim(values=[], date="2026/11/26")]), "date 要是")


# ------------------------------------------------------------------ validate：已被取代

def old(**over) -> dict:
    c = claim(id="t-old", status="已被取代", verdict="較差", values=[], reason="更正", superseded_by="t-a")
    c.update(over)
    return c


def test_validate_superseded_ok(root: Path) -> None:
    assert errs(root, [claim(values=[]), old()]) == []
    assert errs(root, [old(superseded_by=None)]) == []  # 沒有對應的現行結論


def test_validate_superseded_needs_reason(root: Path) -> None:
    assert has(errs(root, [claim(values=[]), old(reason="")]), "要寫 reason")
    c = old()
    del c["reason"]
    assert has(errs(root, [claim(values=[]), c]), "要寫 reason")


def test_validate_superseded_needs_key(root: Path) -> None:
    c = old()
    del c["superseded_by"]
    assert has(errs(root, [claim(values=[]), c]), "要寫 superseded_by")


def test_validate_superseded_target_missing(root: Path) -> None:
    assert has(errs(root, [old(superseded_by="t-nope")]), "指到不存在的結論")


def test_validate_superseded_target_also_superseded(root: Path) -> None:
    other = old(id="t-old2", superseded_by=None)
    assert has(errs(root, [other, old(superseded_by="t-old2")]), "也已被取代")


def test_validate_superseded_stale_needs_forms(root: Path) -> None:
    assert has(errs(root, [claim(values=[]), old(stale={"forms": []})]), "stale 要有 forms")
    assert has(errs(root, [claim(values=[]), old(stale={"forms": ["x"], "foo": 1})]), "stale 有不認得的欄位 foo")


@pytest.mark.parametrize("extra", [{"reason": "r"}, {"superseded_by": None}, {"stale": {"forms": ["x"]}}])
def test_validate_non_superseded_must_not_have_old_fields(root: Path, extra: dict) -> None:
    assert has(errs(root, [claim(values=[], **extra)]), "只有已被取代的結論才有")


# ------------------------------------------------------------------ validate：section

def test_validate_section_against_registry(root: Path) -> None:
    write(root, "docs/experiments/registry.yaml", yaml.safe_dump({"entries": [{"section": "5.1"}, {"section": "5.2"}]}))
    assert errs(root, [claim(values=[], section="5.1")]) == []
    assert has(errs(root, [claim(values=[], section="5.9")]), "section", "不在 registry.yaml")


def test_validate_section_ignored_without_registry(root: Path) -> None:
    assert errs(root, [claim(values=[], section="5.9")]) == []


# ------------------------------------------------------------------ check_stale

def stale_topic(forms: list[str], **stale_extra) -> list[dict]:
    c = claim(id="t-old", status="已被取代", verdict="較差", values=[], reason="更正", superseded_by="t-a",
              stale={"forms": forms, **stale_extra})
    return [topic([claim(values=[]), c])]


def test_stale_numeric_form_reports_file_and_line(root: Path) -> None:
    write(root, "docs/old.md", "# 標題\n\n報酬 −6.8%\n")
    errors = cc.check_stale(stale_topic(["−6.8%"]), {}, root)
    assert len(errors) == 1
    assert "docs/old.md:3" in errors[0]
    assert "t-old" in errors[0] and "t-a" in errors[0]


def test_stale_numeric_form_respects_sign_and_boundary(root: Path) -> None:
    write(root, "docs/old.md", "報酬 6.8%\n報酬 −16.8%\n報酬 −6.85%\n報酬 −6.8 個點\n")
    assert cc.check_stale(stale_topic(["−6.8%"]), {}, root) == []


def test_stale_keywords(root: Path) -> None:
    topics = stale_topic(["−6.8%"], keywords=["市場"])
    write(root, "docs/old.md", "報酬 −6.8%\n")
    assert cc.check_stale(topics, {}, root) == []
    write(root, "docs/old.md", "報酬 −6.8%\n市場報酬 −6.8%\n")
    errors = cc.check_stale(topics, {}, root)
    assert len(errors) == 1 and "docs/old.md:2" in errors[0]


def test_stale_sentence_split(root: Path) -> None:
    # 關鍵詞在另一句（以「。」分隔）不算同一句
    write(root, "docs/old.md", "市場很重要。報酬 −6.8%\n")
    assert cc.check_stale(stale_topic(["−6.8%"], keywords=["市場"]), {}, root) == []


def test_stale_correction_marker(root: Path) -> None:
    write(root, "docs/old.md", "勘誤：以前寫 −6.8%\n報酬 −6.8%\n")
    errors = cc.check_stale(stale_topic(["−6.8%"]), {"correction_markers": ["勘誤", "更正"]}, root)
    assert len(errors) == 1 and "docs/old.md:2" in errors[0]


def test_stale_exempt_allow_and_claims_page(root: Path) -> None:
    for rel in ("docs/old.md", "docs/exempt.md", "docs/allowed.md", "docs/claims.md"):
        write(root, rel, "報酬 −6.8%\n")
    topics = stale_topic(["−6.8%"], allow=["docs/allowed.md"])
    errors = cc.check_stale(topics, {"exempt_docs": ["docs/exempt.md"]}, root)
    assert len(errors) == 1 and "docs/old.md:1" in errors[0]


def test_stale_allow_is_per_claim(root: Path) -> None:
    write(root, "docs/old.md", "報酬 −6.8%\n")
    topics = stale_topic(["−6.8%"], allow=["docs/other.md"])
    assert len(cc.check_stale(topics, {}, root)) == 1


def test_stale_text_form_ignores_whitespace(root: Path) -> None:
    write(root, "docs/old.md", "# 標題\n這個模型 沒有 用到\n市場 資訊。\n沒有用到市場資訊\n")
    errors = cc.check_stale(stale_topic(["沒有用到市場資訊"]), {}, root)
    assert len(errors) == 1 and "docs/old.md:4" in errors[0]
    write(root, "docs/old.md", "沒有 用到 市場 資訊\n")
    errors = cc.check_stale(stale_topic(["沒有用到市場資訊"]), {}, root)
    assert len(errors) == 1 and "docs/old.md:1" in errors[0]


def test_stale_ignores_non_md_and_no_stale(root: Path) -> None:
    write(root, "docs/old.txt", "報酬 −6.8%\n")
    assert cc.check_stale(stale_topic(["−6.8%"]), {}, root) == []
    assert cc.check_stale([topic([claim(values=[])])], {}, root) == []


def test_stale_scans_root_level_md(root: Path) -> None:
    write(root, "README.md", "報酬 −6.8%\n")
    errors = cc.check_stale(stale_topic(["−6.8%"]), {}, root)
    assert len(errors) == 1 and "README.md:1" in errors[0]


def test_scanned_docs_fallback_without_git(root: Path) -> None:
    write(root, "docs/sub/z.md", "z")
    write(root, "scripts/ignored.md", "z")
    docs = cc.scanned_docs(root)
    assert "docs/x.md" in docs and "docs/sub/z.md" in docs
    assert "scripts/ignored.md" not in docs


# ------------------------------------------------------------------ check_sections

def test_sections_missing_both(root: Path) -> None:
    write(root, "docs/e.md", "# 實驗\n\n## 結果\n")
    errors = cc.check_sections([topic([], docs=["docs/e.md"])], {}, root)
    assert len(errors) == 2
    assert all("docs/e.md" in e for e in errors)


def test_sections_present_passes(root: Path) -> None:
    write(root, "docs/e.md", "# 實驗\n\n## 試過但沒有用的做法\n\n## 這次改變了什麼看法\n")
    assert cc.check_sections([topic([], docs=["docs/e.md"])], {}, root) == []


def test_sections_only_one_missing(root: Path) -> None:
    write(root, "docs/e.md", "# 實驗\n\n## 試過但沒有用的做法\n")
    errors = cc.check_sections([topic([], docs=["docs/e.md"])], {}, root)
    assert len(errors) == 1 and "改變" in errors[0]


def test_sections_legacy_not_checked(root: Path) -> None:
    write(root, "docs/e.md", "# 實驗\n")
    assert cc.check_sections([topic([], docs=["docs/e.md"])], {"legacy_docs": ["docs/e.md"]}, root) == []


def test_sections_heading_needs_all_words(root: Path) -> None:
    # 只有「試過」沒有「沒」，不算
    write(root, "docs/e.md", "## 試過的做法\n\n## 改變看法\n")
    errors = cc.check_sections([topic([], docs=["docs/e.md"])], {}, root)
    assert len(errors) == 1 and "試過" in errors[0]


# ------------------------------------------------------------------ load

def write_topic(d: Path, name: str, data: dict) -> None:
    write(d, name, yaml.safe_dump(data, allow_unicode=True))


def test_load_topics_and_rules(tmp_path: Path) -> None:
    d = tmp_path / "claims"
    write_topic(d, "b.yaml", {"topic": {"id": "b", "title": "乙", "order": 2, "docs": []}, "claims": []})
    write_topic(d, "a.yaml", {"topic": {"id": "a", "title": "甲", "order": 1, "docs": ["docs/x.md"]}, "claims": [{"id": "a-1"}]})
    write_topic(d, "_rules.yaml", {"exempt_docs": ["docs/e.md"]})
    topics, rules, errors = cc.load(d)
    assert errors == []
    assert [t["id"] for t in topics] == ["a", "b"]  # 依 order 排序
    assert rules == {"exempt_docs": ["docs/e.md"]}
    assert topics[0]["claims"] == [{"id": "a-1"}] and topics[0]["file"] == "a.yaml"


def test_load_rules_file_is_not_a_topic(tmp_path: Path) -> None:
    d = tmp_path / "claims"
    write_topic(d, "_rules.yaml", {"legacy_docs": []})
    topics, rules, errors = cc.load(d)
    assert topics == [] and errors == [] and rules == {"legacy_docs": []}


def test_load_topic_id_must_match_filename(tmp_path: Path) -> None:
    d = tmp_path / "claims"
    write_topic(d, "a.yaml", {"topic": {"id": "zzz", "title": "甲", "order": 1}, "claims": []})
    _, _, errors = cc.load(d)
    assert has(errors, "a.yaml", "topic.id 要和檔名相同")


def test_load_missing_claims_or_topic(tmp_path: Path) -> None:
    d = tmp_path / "claims"
    write_topic(d, "a.yaml", {"topic": {"id": "a", "title": "甲", "order": 1}})
    write_topic(d, "b.yaml", {"claims": []})
    topics, _, errors = cc.load(d)
    assert topics == []
    assert has(errors, "a.yaml", "claims") and has(errors, "b.yaml", "topic")


def test_load_topic_field_errors(tmp_path: Path) -> None:
    d = tmp_path / "claims"
    write_topic(d, "a.yaml", {"topic": {"id": "a", "title": " ", "order": "1", "foo": 1}, "claims": []})
    _, _, errors = cc.load(d)
    assert has(errors, "不認得的欄位 foo") and has(errors, "title 空白") and has(errors, "order 要是整數")


def test_load_bad_yaml(tmp_path: Path) -> None:
    d = tmp_path / "claims"
    write(d, "a.yaml", "topic: [unclosed\n")
    _, _, errors = cc.load(d)
    assert has(errors, "a.yaml", "YAML 讀不進來")


# ------------------------------------------------------------------ render

def render_topics() -> list[dict]:
    t1 = {"id": "t", "title": "主題甲", "order": 1, "docs": ["docs/x.md"], "file": "t.yaml", "claims": [
        claim(statement="現在的說法", values=[value(label="差", show="-1.31", unit="%", ci=["-2.00", "-0.50"])]),
        claim(id="t-old", status="已被取代", verdict="較差", statement="舊結論句", reason="更正", superseded_by="t-a",
              values=[]),
        claim(id="t-d", status="描述", verdict=None, statement="只是描述", values=[]),
    ]}
    t2 = {"id": "u", "title": "主題乙", "order": 2, "docs": [], "file": "u.yaml", "claims": [
        claim(id="u-a", statement="乙的結論", values=[])]}
    return [t1, t2]


def test_render_contains_titles_and_superseded_section() -> None:
    page = cc.render(render_topics(), {})
    assert "## 主題甲" in page and "## 主題乙" in page
    assert "## 已被取代的說法" in page
    row = next(line for line in page.splitlines() if "舊結論句" in line)
    assert "現在的說法" in row  # 帶出取代它的結論
    assert "更正" in row


def test_render_minus_sign_and_ci() -> None:
    page = cc.render(render_topics(), {})
    assert "−1.31%" in page
    assert "[−2.00, −0.50]" in page
    assert "-1.31" not in page


def test_render_deterministic() -> None:
    assert cc.render(render_topics(), {}) == cc.render(copy.deepcopy(render_topics()), {})


def test_render_description_row_and_counts() -> None:
    page = cc.render(render_topics(), {})
    row = next(line for line in page.splitlines() if "只是描述" in line)
    assert "| 描述 |" in row
    assert "共 4 筆（現行 2、描述 1、已被取代 1）" in page


def test_render_superseded_without_target_and_empty() -> None:
    t = render_topics()
    t[0]["claims"][1]["superseded_by"] = None
    row = next(line for line in cc.render(t, {}).splitlines() if "舊結論句" in line)
    assert "| — |" in row
    only_current = [topic([claim(values=[])])]
    assert "目前沒有。" in cc.render(only_current, {})


def test_render_escapes_pipe_in_cells() -> None:
    page = cc._cell("a|b\nc")
    assert page == "a\\|b c"


def test_render_coverage_section() -> None:
    topics = [topic([claim(values=[])])]
    page = cc.render(topics, {"not_experiment_docs": ["docs/skip.md"]},
                     ["docs/x.md", "docs/other.md", "docs/skip.md", "docs/README.md", "docs/claims.md"])
    assert "[other.md](other.md)" in page
    assert "skip.md" not in page and "claims.md)" not in page.split("## 涵蓋範圍")[1]


# ------------------------------------------------------------------ suggest

def test_suggest_lists_uncited_doc(root: Path) -> None:
    write(root, "docs/y.md", "別處也引用 +12.83\n")
    write(root, "docs/x.md", "主文件 +12.83\n")
    c = claim(values=[value(show="+12.83", ci=None, source={"doc": "docs/x.md"})])
    lines = cc.suggest([topic([c])], root)
    assert lines == ["t-a（+12.83）：docs/y.md"]


def test_suggest_skips_listed_and_superseded(root: Path) -> None:
    write(root, "docs/y.md", "別處也引用 +12.83\n")
    write(root, "docs/x.md", "主文件 +12.83\n")
    v = [value(show="+12.83", ci=None, source={"doc": "docs/x.md"})]
    assert cc.suggest([topic([claim(values=v, cited_in=["docs/y.md"])])], root) == []
    assert cc.suggest([topic([claim(values=v, status="已被取代", verdict=None)])], root) == []


def test_suggest_skips_low_significant_digits(root: Path) -> None:
    write(root, "docs/y.md", "數字 3 與 0.05 與 12\n")
    v = [value(show="+3", ci=None, source={"doc": "docs/x.md"})]
    assert cc.suggest([topic([claim(values=v)])], root) == []
    v = [value(show="+0.05", ci=None, source={"doc": "docs/x.md"})]
    assert cc.suggest([topic([claim(values=v)])], root) == []
    v = [value(show="+12", ci=None, source={"doc": "docs/x.md"})]
    assert cc.suggest([topic([claim(values=v)])], root) == []
    # 放寬門檻就會列出
    assert cc.suggest([topic([claim(values=v)])], root, min_digits=2) == ["t-a（+12）：docs/y.md"]


def test_suggest_ignores_claims_page(root: Path) -> None:
    write(root, "docs/claims.md", "總表 +12.83\n")
    write(root, "docs/x.md", "主文件 +12.83\n")
    c = claim(values=[value(show="+12.83", ci=None, source={"doc": "docs/x.md"})])
    assert cc.suggest([topic([c])], root) == []


# ------------------------------------------------------------------ run

@pytest.fixture()
def fake_repo(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """可以整個跑 run 的假 repo：ROOT 指到這裡，登錄表放在 docs/experiments/claims/。"""
    monkeypatch.setattr(cc, "ROOT", root)
    d = root / "docs" / "experiments" / "claims"
    write_topic(d, "t.yaml", {"topic": {"id": "t", "title": "主題甲", "order": 1, "docs": ["docs/x.md"]},
                              "claims": [claim()]})
    write_topic(d, "_rules.yaml", {"legacy_docs": ["docs/x.md"], "correction_markers": ["勘誤"]})
    return root


def run(root: Path, **kw) -> tuple[int, str]:
    out = io.StringIO()
    code = cc.run(root, out=out, **kw)
    return code, out.getvalue()


def test_run_writes_page_then_check_passes(fake_repo: Path) -> None:
    page = fake_repo / "docs" / "claims.md"
    assert not page.exists()
    code, out = run(fake_repo)
    assert code == 0 and page.is_file()
    assert "已更新 docs/claims.md" in out
    assert "## 主題甲" in page.read_text(encoding="utf-8")
    code, out = run(fake_repo, check=True)
    assert code == 0 and "同步" in out


def test_run_check_without_page_fails(fake_repo: Path) -> None:
    code, out = run(fake_repo, check=True)
    assert code == 1 and "不同步" in out
    assert not (fake_repo / "docs" / "claims.md").exists()  # --check 不寫檔


def test_run_check_detects_registry_change(fake_repo: Path) -> None:
    assert run(fake_repo)[0] == 0
    f = fake_repo / "docs" / "experiments" / "claims" / "t.yaml"
    f.write_text(f.read_text(encoding="utf-8").replace("一句話", "改過的一句話"), encoding="utf-8")
    code, out = run(fake_repo, check=True)
    assert code == 1 and "不同步" in out
    # 重新產生後又同步
    assert run(fake_repo)[0] == 0
    assert run(fake_repo, check=True)[0] == 0


def test_run_validation_errors_return_1(fake_repo: Path) -> None:
    f = fake_repo / "docs" / "experiments" / "claims" / "t.yaml"
    f.write_text(f.read_text(encoding="utf-8").replace("3.24", "3.99", 1), encoding="utf-8")
    code, out = run(fake_repo)
    assert code == 1
    assert "結論登錄表有" in out and "t-a" in out
    assert not (fake_repo / "docs" / "claims.md").exists()


def test_run_load_errors_return_1(fake_repo: Path) -> None:
    write(fake_repo, "docs/experiments/claims/bad.yaml", "topic: [unclosed\n")
    code, out = run(fake_repo)
    assert code == 1 and "bad.yaml" in out


def test_run_reports_stale_and_sections(fake_repo: Path) -> None:
    d = fake_repo / "docs" / "experiments" / "claims"
    data = yaml.safe_load((d / "t.yaml").read_text(encoding="utf-8"))
    data["claims"].append(claim(id="t-old", status="已被取代", verdict="較差", values=[], reason="更正",
                                superseded_by="t-a", stale={"forms": ["沒有用到市場資訊"]}))
    write_topic(d, "t.yaml", data)
    write(fake_repo, "docs/old.md", "模型沒有用到市場資訊\n")
    code, out = run(fake_repo)
    assert code == 1 and "docs/old.md:1" in out
    # 拿掉 legacy_docs 後，x.md 缺必備章節
    write_topic(d, "_rules.yaml", {"legacy_docs": []})
    write(fake_repo, "docs/old.md", "乾淨\n")
    code, out = run(fake_repo)
    assert code == 1 and "缺少標題" in out


def test_run_other_root_does_not_write_page(fake_repo: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    # 檢查另一份工作樹：登錄表用這份，數字檔也用這份，只讀文件，不寫總表
    other = tmp_path_factory.mktemp("other")
    write(other, "docs/x.md", X_MD)
    code, out = run(other)
    assert code == 0 and "通過" in out
    assert not (other / "docs" / "claims.md").exists()


# ------------------------------------------------------------------ 真實 repo

def test_real_repo_claims_pass() -> None:
    """真實登錄表要通過（含 docs/claims.md 同步）；登錄表填寫中時會失敗。"""
    out = io.StringIO()
    code = cc.run(ROOT, check=True, out=out)
    assert code == 0, out.getvalue()


# ------------------------------------------------------------------ 後來加的例外與比對規則

def _stale_topics(stale: dict) -> list[dict]:
    claim = {"id": "t-old", "status": "已被取代", "statement": "舊", "reason": "r", "superseded_by": None,
             "stale": stale, "source_doc": "docs/x.md"}
    return [{"id": "t", "title": "T", "order": 1, "docs": [], "claims": [claim], "file": "t.yaml"}]


def test_stale_unless_words_skip_the_sentence(tmp_path: Path) -> None:
    """stale.unless：同一句有這些詞（否定、補充說明）就不算引用舊說法。"""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("模型有沒有用到市場資訊？\n結論：模型沒有用到市場資訊。\n", encoding="utf-8")
    topics = _stale_topics({"forms": ["沒有用到市場資訊"], "unless": ["有沒有"]})
    errors = cc.check_stale(topics, {}, tmp_path)
    assert len(errors) == 1 and "docs/a.md:2 " in errors[0]


def test_stale_ignores_struck_out_text(tmp_path: Path) -> None:
    """用 <del> 劃掉的是刻意保留的舊文字，不算引用；沒劃掉的照報。"""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("學習式閘整體好 <del>+2.4%</del>，正確是 +2.65%\n學習式閘 +2.4%\n", encoding="utf-8")
    topics = _stale_topics({"forms": ["+2.4%"], "keywords": ["閘"]})
    errors = cc.check_stale(topics, {}, tmp_path)
    assert len(errors) == 1 and "docs/a.md:2 " in errors[0]


def test_stale_form_with_text_after_a_number_is_literal(tmp_path: Path) -> None:
    """「1 到 1.6 個百分點」這種開頭是數字、後面還有字的舊說法，用字面比對（忽略空白），不當成數字加單位。"""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("效果只有 1 到 1.6 個百分點\n效果是 11 到 1.6 個百分點以外的 2 個百分點\n", encoding="utf-8")
    errors = cc.check_stale(_stale_topics({"forms": ["1 到 1.6 個百分點"]}), {}, tmp_path)
    assert [e.split(" ")[0] for e in errors] == ["docs/a.md:1", "docs/a.md:2"]  # 字面比對不看數字邊界
    # 純「數字＋單位」仍然看正負號與邊界
    (tmp_path / "docs" / "a.md").write_text("變差 -6.8%\n是 6.8% 或 16.8%\n", encoding="utf-8")
    errors = cc.check_stale(_stale_topics({"forms": ["-6.8%"]}), {}, tmp_path)
    assert len(errors) == 1 and "docs/a.md:1 " in errors[0]
