"""檢查文件的連結、檔案路徑、章節引用、索引與「贏／輸」用詞（只讀檔，不呼叫 API、不改檔）。

用法：
    uv run python scripts/check_docs.py                     # 全部檢查，有錯誤時結束碼為 1
    uv run python scripts/check_docs.py --only links,refs   # 只跑部分檢查

檢查項目（只看 git 追蹤中的 .md 檔）：
- links：Markdown 相對連結 `[文字](路徑)` 指到的檔案存在。
- paths：反引號裡的 repo 路徑（例如 `scripts/foo.py`）存在；含 `<`、`*`、`{` 的樣板路徑與不進 git 的資料夾不檢查。
- refs：繳交版報告裡「5.9 準確度承諾」這類「編號＋標題」的引用，標題要對得上該編號；引用的章節編號要存在。
- index：`docs/` 底下每份 .md 都要列在 `docs/README.md`（子資料夾的檔案，列了同資料夾的其他檔或同名的上層文件就算）。
- verdict：同一句裡有「贏／輸」又有含 0 的區間，就是違反判定用語規則（區間含 0 只能寫無法判定或未達門檻）。
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("docs/submission/report.md")
INDEX = Path("docs/README.md")
# 不進 git 的資料夾：外部人員本來就拿不到，路徑出現在文件裡是說明位置，不檢查存在與否
UNTRACKED_PREFIXES = ("outputs/", "data/raw/", "data/curated/", "data/real/", ".venv/", ".env", "logs/")
CHECKS = ("links", "paths", "refs", "index", "verdict")

LINK = re.compile(r"!?\[[^\]\n]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
CODE_SPAN = re.compile(r"`([^`\n]+)`")
PATH_LIKE = re.compile(r"^[A-Za-z0-9_.\-/]+\.(?:py|md|ya?ml|json|html|csv|svg|toml|j2|jinja|txt|zip|pdf|npz)$")
HEADING = re.compile(r"^#{2,4} (\d{1,2}\.\d{1,2}) (.+)$", re.M)
SECTION_REF = re.compile(r"(?<![\d.\w])(\d{1,2}\.\d{1,2})(?![\d.])\s?([一-鿿]{3,})")
# 「贏／輸」：排除「輸入、輸出」這類和比較無關的詞
WIN_LOSE = re.compile(r"贏|輸(?![入出送])")
NUM = r"[+\-−]?\d[\d,]*(?:\.\d+)?"
INTERVAL = re.compile(rf"\[\s*({NUM})\s*%?\s*[,，、]\s*({NUM})\s*%?\s*\]")
SENTENCE_SPLIT = re.compile(r"[。；;\n|]")


def tracked_markdown(root: Path = ROOT) -> list[Path]:
    """git 追蹤中的 .md 檔（相對路徑）；不在 git 裡時退回掃資料夾。"""
    try:
        out = subprocess.run(["git", "ls-files", "*.md"], cwd=root, capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout
        return sorted(Path(p) for p in out.splitlines() if p)
    except (OSError, subprocess.CalledProcessError):
        return sorted(p.relative_to(root) for p in root.rglob("*.md")
                      if not any(p.relative_to(root).as_posix().startswith(x) for x in UNTRACKED_PREFIXES))


def _line(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _untracked(posix: str) -> bool:
    return posix.startswith(UNTRACKED_PREFIXES)


# 由文件裡的指令產生、刻意不進 git 的檔案（例如 PDF）：連結指到它們不算錯
GENERATED = ("paper/*.pdf", "docs/report/*.pdf", "docs/submission/*.pdf", "docs/submission/**/*.pdf")


def _norm(path: Path, root: Path) -> str:
    """相對於 repo 根目錄的 posix 路徑（處理 ..）；不在 repo 裡回傳空字串。"""
    rel = os.path.relpath(os.path.normpath(str(path)), os.path.normpath(str(root)))
    return "" if rel.startswith("..") else Path(rel).as_posix()


class Repo:
    """判斷一個路徑「在 repo 裡」：以 git 追蹤的檔案為準（只存在本機、沒進 git 的檔案不算），沒有 git 時退回看磁碟。"""

    def __init__(self, root: Path, tracked: list[str] | None = None):
        self.root = root
        self.tracked = set(tracked if tracked is not None else tracked_files(root))
        self.dirs = {Path(t).parent.as_posix() for t in self.tracked}
        self.dirs |= {Path(d).parents[i].as_posix() for d in list(self.dirs) for i in range(len(Path(d).parents))}

    def has(self, path: Path) -> bool:
        if not self.tracked:
            return path.exists()
        posix = _norm(path, self.root)
        if not posix:
            return path.exists()
        return posix in self.tracked or posix in self.dirs or any(fnmatch.fnmatch(posix, g) for g in GENERATED)


def check_links(rel: Path, text: str, root: Path = ROOT, repo: Repo | None = None) -> list[str]:
    repo = repo or Repo(root)
    errors = []
    for m in LINK.finditer(text):
        target = m.group(1)
        if re.match(r"^[a-z][a-z0-9+.\-]*:", target) or target.startswith("#"):
            continue
        target = unquote(target.split("#", 1)[0].split("?", 1)[0])
        if not target:
            continue
        resolved = (root / target.lstrip("/")) if target.startswith("/") else (root / rel.parent / target)
        posix = _norm(resolved, root)
        if posix and _untracked(posix):
            continue
        if not repo.has(resolved):
            errors.append(f"{rel.as_posix()}:{_line(text, m.start())} 連結不存在（或沒進 git）：{m.group(1)}")
    return errors


def tracked_files(root: Path = ROOT) -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout
        return [p for p in out.splitlines() if p]
    except (OSError, subprocess.CalledProcessError):
        return []


def check_paths(rel: Path, text: str, root: Path = ROOT, tracked: list[str] | None = None) -> list[str]:
    """反引號裡的路徑要找得到：依序試 repo 根目錄、文件所在資料夾與其上層，或是某個 git 追蹤檔的結尾。

    以 git 追蹤的檔案為準（只存在本機的檔案不算）。第一段資料夾名稱不是 repo 裡的資料夾
    （例如外部套件 `mem0/...`、原始資料 `twse/...`）就不檢查。
    """
    tracked = tracked if tracked is not None else tracked_files(root)
    repo = Repo(root, tracked)
    dirs = {part for p in tracked for part in Path(p).parts[:-1]}
    errors = []
    for m in CODE_SPAN.finditer(text):
        span = m.group(1).strip()
        # 指令裡的路徑：取每個像路徑的片段
        for token in re.split(r"\s+", span):
            token = token.strip("'\"(),，。：:")
            if "/" not in token or not PATH_LIKE.match(token) or _untracked(token):
                continue
            if token.startswith(("http", "//", "../")) or token.split("/", 1)[0] not in dirs:
                continue
            bases = [root, *(root / a for a in [rel.parent, *rel.parent.parents])]
            if any(repo.has(b / token) for b in bases) or any(t.endswith("/" + token) for t in tracked):
                continue
            errors.append(f"{rel.as_posix()}:{_line(text, m.start())} 路徑不存在（或沒進 git）：{token}")
    return errors


def report_headings(text: str) -> dict[str, str]:
    return {m.group(1): m.group(2).strip() for m in HEADING.finditer(text)}


def check_section_refs(rel: Path, text: str) -> list[str]:
    """「編號＋標題」的引用要和標題對得上：引用文字是別節標題的開頭、卻不在本節標題裡，就是編號錯了。"""
    heads = report_headings(text)
    errors = []
    for m in SECTION_REF.finditer(text):
        num, words = m.group(1), m.group(2)
        own = heads.get(num)
        if own is None or words[:3] in own:
            continue
        others = [n for n, h in heads.items() if n != num and h.startswith(words[:3])]
        if others:
            errors.append(f"{rel.as_posix()}:{_line(text, m.start())} 章節引用「{num} {words[:8]}」對不上標題"
                          f"「{own[:20]}」；可能是 {'、'.join(others)}")
    return errors


def check_index(index_text: str, docs: list[Path]) -> list[str]:
    """docs/ 底下的 .md 要出現在索引裡（寫相對於 docs/ 的路徑）。"""
    listed = set(re.findall(r"[A-Za-z0-9_.\-/]+\.md", index_text))
    errors = []
    for p in docs:
        sub = p.relative_to("docs").as_posix()
        if sub == "README.md" or sub.startswith("archive/"):
            continue
        if sub in listed:
            continue
        parts = sub.split("/")
        if len(parts) > 1:
            folder = "/".join(parts[:-1])
            if any(x.startswith(folder + "/") for x in listed) or f"{folder}.md" in listed:
                continue
        errors.append(f"{INDEX.as_posix()} 沒有列出 docs/{sub}")
    return errors


def _to_float(s: str) -> float:
    return float(s.replace("−", "-").replace(",", ""))


def check_verdict_words(rel: Path, text: str) -> list[str]:
    errors = []
    pos = 0
    for seg in SENTENCE_SPLIT.split(text):
        start = text.find(seg, pos) if seg else pos
        pos = start + len(seg)
        if not WIN_LOSE.search(seg):
            continue
        for m in INTERVAL.finditer(seg):
            lo, hi = sorted((_to_float(m.group(1)), _to_float(m.group(2))))
            if lo <= 0 <= hi:
                errors.append(f"{rel.as_posix()}:{_line(text, start)} 區間 {m.group(0)} 含 0，同一句卻用「贏／輸」："
                              f"{seg.strip()[:40]}")
                break
    return errors


def run(checks: tuple[str, ...] = CHECKS, root: Path = ROOT) -> list[str]:
    files = tracked_markdown(root)
    tracked = tracked_files(root)
    repo = Repo(root, tracked)
    errors: list[str] = []
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8")
        if "links" in checks:
            errors += check_links(rel, text, root, repo)
        if "paths" in checks:
            errors += check_paths(rel, text, root, tracked)
        if "refs" in checks and rel == REPORT:
            errors += check_section_refs(rel, text)
        if "verdict" in checks:
            errors += check_verdict_words(rel, text)
    if "index" in checks and (root / INDEX).exists():
        docs = [p for p in files if p.parts[0] == "docs"]
        errors += check_index((root / INDEX).read_text(encoding="utf-8"), docs)
    return errors


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default=",".join(CHECKS), help=f"逗號分隔，可選 {','.join(CHECKS)}")
    args = parser.parse_args()
    checks = tuple(c.strip() for c in args.only.split(",") if c.strip())
    unknown = set(checks) - set(CHECKS)
    if unknown:
        parser.error(f"不認得的檢查：{', '.join(sorted(unknown))}")
    errors = run(checks)
    for e in errors:
        print(e)
    print(f"{len(errors)} 個問題（檢查：{', '.join(checks)}）")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
