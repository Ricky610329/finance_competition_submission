"""scripts/check_docs.py：連結、路徑、章節引用、索引與「贏／輸」用詞的檢查。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_docs", ROOT / "scripts" / "check_docs.py")
cd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cd)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "docs" / "sub" / "b.md").write_text("x", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run.py").write_text("", encoding="utf-8")
    return tmp_path


def test_links_existing_missing_external_and_untracked(repo: Path) -> None:
    text = ("[ok](a.md) [ok2](sub/b.md#節) [web](https://x.org/y.md) [錨點](#top)\n"
            "[壞](missing.md)\n[私](../outputs/run/x.json)")
    errors = cd.check_links(Path("docs/README.md"), text, repo)
    assert errors == ["docs/README.md:2 連結不存在（或沒進 git）：missing.md"]


def test_paths_resolve_from_root_folder_or_tracked_suffix(repo: Path) -> None:
    tracked = ["docs/a.md", "docs/sub/b.md", "scripts/run.py", "docs/submission/figures/f.svg"]
    text = ("`uv run python scripts/run.py --x` `sub/b.md` `figures/f.svg`\n"
            "`scripts/gone.py` `mem0/memory/main.py` `outputs/survey/x.json` `scripts/<名稱>.py`")
    errors = cd.check_paths(Path("docs/memo.md"), text, repo, tracked)
    assert errors == ["docs/memo.md:2 路徑不存在（或沒進 git）：scripts/gone.py"]


def test_files_that_exist_only_locally_are_flagged_but_generated_pdfs_are_not(repo: Path) -> None:
    """別人 clone 下來就沒有的檔案（沒進 git）要被抓出來；文件指令產生、刻意不進 git 的 PDF 不算錯。"""
    (repo / "docs" / "local.json").write_text("{}", encoding="utf-8")  # 磁碟上有，但不在追蹤清單
    tracked = ["docs/a.md", "docs/sub/b.md", "scripts/run.py"]
    links = "[本機](local.json) [報告](submission/report.pdf) [有](a.md)"
    errors = cd.check_links(Path("docs/README.md"), links, repo, cd.Repo(repo, tracked))
    assert errors == ["docs/README.md:1 連結不存在（或沒進 git）：local.json"]
    paths = cd.check_paths(Path("docs/memo.md"), "`docs/local.json` `docs/a.md`", repo, tracked)
    assert paths == ["docs/memo.md:1 路徑不存在（或沒進 git）：docs/local.json"]


def test_section_reference_with_wrong_number_is_caught() -> None:
    text = ("### 5.8 個人層級的預測\n### 5.9 準確度承諾\n### 5.10 應用示範：銀行\n"
            "見 5.9 準確度承諾與 5.10 應用示範。\n錯：5.8 準確度承諾、5.9 應用示範。\n"
            "敘述：5.8 也沒有可靠的結果。")
    errors = cd.check_section_refs(Path("docs/submission/report.md"), text)
    assert len(errors) == 2
    assert errors[0].startswith("docs/submission/report.md:5 章節引用「5.8 準確度承諾")
    assert "可能是 5.9" in errors[0] and "可能是 5.10" in errors[1]


def test_index_accepts_sibling_or_parent_doc_and_flags_missing() -> None:
    index = "[a](a.md) [r](real-vs-sim/README.md) [d](far-derived.md)"
    docs = [Path(p) for p in ("docs/README.md", "docs/a.md", "docs/real-vs-sim/findings.md",
                              "docs/far-derived/tables.md", "docs/archive/old.md", "docs/new.md")]
    assert cd.check_index(index, docs) == ["docs/README.md 沒有列出 docs/new.md"]


@pytest.mark.parametrize(("text", "flagged"), [
    ("模型輸規則 −7.6 [−23.0, 7.6]", True),
    ("規則沒贏亂猜 +6.2 [−0.6, 14.2]；另一句 [1.0, 2.0]", True),
    ("Sonnet 贏簡單規則 +4.7% [+2.2, +7.1]", False),
    ("差 −3.0% [−5.9, −0.3]，無法判定", False),           # 沒有「贏／輸」
    ("輸入特徵 [−1.0, 1.0]", False),                       # 「輸入」不算
    ("模型贏了。區間 [−1.0, 1.0] 在下一句", False),         # 不同句
])
def test_win_lose_words_next_to_an_interval_containing_zero(text: str, flagged: bool) -> None:
    assert bool(cd.check_verdict_words(Path("docs/x.md"), text)) is flagged


def test_repository_docs_pass_all_checks() -> None:
    """整個 repo 的文件要零問題；新增文件、改章節或改用詞時，這個測試會提醒同步。"""
    assert cd.run() == []
