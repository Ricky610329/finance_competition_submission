"""結論登錄表：驗證 docs/experiments/claims/*.yaml，並產生總表 docs/claims.md（只讀檔，不呼叫 API）。

實驗登錄表（docs/experiments/registry.yaml）是「報告第 5 章每一節一筆」；這裡往下細分到
「每個結論一筆」，並記錄狀態：現行、描述、已被取代。規則是「先改登錄表，再改文件」。

用法：
    uv run python scripts/check_claims.py                # 驗證，並寫出（或更新）docs/claims.md
    uv run python scripts/check_claims.py --check        # 只檢查：有問題或總表不同步時結束碼為 1
    uv run python scripts/check_claims.py --suggest      # 列出「文件裡有這個數字、cited_in 卻沒列」的地方（不寫檔）
    uv run python scripts/check_claims.py --root <資料夾>  # 檢查另一份工作樹的文件（登錄表仍用這一份）

檔案
    docs/experiments/claims/<主題>.yaml   一個主題一檔：topic（id、title、order、docs）＋ claims 清單
    docs/experiments/claims/_rules.yaml   全域規則：不檢查舊說法的文件、更正用語、舊文件清單

每一筆結論的欄位
    id            全專案唯一，以主題 id 開頭（例如 far-market-s1-index）
    status        現行／描述／已被取代
    verdict       現行必填：成功／未達門檻／無法判定／較差。描述不填。已被取代可填當時的判定
    statement     一句白話，不用「贏／輸」
    values        數字清單（可空）。每個數字：
                    label   這個數字是什麼（含對照基準與期間）
                    show    文件裡的寫法，只寫符號與數字，例如 "+12.83"、"-1.31"、"0.914"；單位寫在 unit
                    unit    "%"、"個百分點"、"倍"……（顯示用）
                    ci      [下界, 上界]，寫法同 show（選填）
                    sign    any = 比對時不看正負號（文件寫「差 4.1%」而結果檔是 −4.1 時用）
                    key     true = 主要數字；cited_in 的每份文件都要有。沒有任何 key 時，第一個就是主要數字
                    source  {file: 結果檔, path: 路徑, scale: 倍數, ci_path: [下界路徑, 上界路徑]}
                            或 {doc: 文件}（沒有結果檔可對，只能確認文件裡有這個數字）
                            path 用 . 分段；清單用數字索引，或 key=value 選出第一個符合的元素
    source_doc    主要文件；values 的每個數字都要在裡面找得到
    cited_in      其他引用這個結論的文件；主要數字要在每一份裡找得到
    section       對應報告的節號（選填，要在 registry.yaml 裡）
    date          結論寫定或最後修訂的日期
    note          補充
  已被取代另外要有
    reason        為什麼被取代
    superseded_by 取代它的結論 id（沒有對應的現行結論時寫 null）
    stale         {forms: [舊說法或舊數字], keywords: [同一句要出現的詞，任一],
                   unless: [同一句有這些詞就不算，例如否定或補充說明], allow: [可以保留舊說法的文件]}

檢查
    1. 欄位、id、狀態與判定用詞。
    2. source 的結果檔存在、路徑解得到、數字和 show（依 show 的小數位數四捨五入）一致。
    3. 每個數字在 source_doc 找得到；主要數字在 cited_in 的每份文件找得到。
    4. 已被取代的舊說法（stale.forms）不能再出現在文件裡。例外：_rules.yaml 的 exempt_docs、
       該筆的 stale.allow、同一句有更正用語（勘誤、更正……）或該筆 stale.unless 的詞、以及用 <del> 劃掉的文字。
    5. section 在 registry.yaml 裡；superseded_by 指到存在、且沒有被取代的結論。
    6. 新的實驗文件（不在 _rules.yaml 的 legacy_docs）要有「試過但沒有用」和「改變了什麼看法」兩節。
    7. docs/claims.md 和重新產生的一致。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLAIMS_DIR = Path("docs/experiments/claims")
RULES = "_rules.yaml"
PAGE = Path("docs/claims.md")
REGISTRY = Path("docs/experiments/registry.yaml")

STATUSES = ("現行", "描述", "已被取代")
VERDICTS = ("成功", "未達門檻", "無法判定", "較差")
CLAIM_KEYS = {
    "id", "status", "verdict", "statement", "values", "source_doc", "cited_in", "section", "date", "note",
    "reason", "superseded_by", "stale",
}
VALUE_KEYS = {"label", "show", "unit", "ci", "sign", "key", "source"}
SOURCE_KEYS = {"file", "path", "scale", "ci_path", "doc"}
STALE_KEYS = {"forms", "keywords", "unless", "allow"}
TOPIC_KEYS = {"id", "title", "order", "docs"}
ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SHOW = re.compile(r"^([+\-]?)(\d+(?:\.\d+)?)$")
SENTENCE_SPLIT = re.compile(r"[。；;]")
HEADING_LINE = re.compile(r"^#{1,6} .*$", re.M)
STRUCK = re.compile(r"<del>.*?</del>")
# 新實驗文件必備的兩節：標題同時含每一組裡的所有字
REQUIRED_SECTIONS = (("試過", "沒"), ("改變", "看法"))
_TRANS = str.maketrans({"−": "-", "＋": "+", "％": "%", "，": ","})


# ---------------------------------------------------------------- 文字與數字比對

def normalize(text: str) -> str:
    """統一負號、全形符號，拿掉千分位逗號，方便比對數字。"""
    text = text.translate(_TRANS)
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)


def parse_show(show) -> tuple[str, str] | None:
    """"+12.83" → ("+", "12.83")；不合格式回傳 None。"""
    if not isinstance(show, str):
        return None
    m = SHOW.match(normalize(show).strip())
    return (m.group(1), m.group(2)) if m else None


def number_pattern(show: str, any_sign: bool = False) -> re.Pattern:
    """在（normalize 過的）文件裡找這個數字：不會把 10.91 當成 0.91，也不會把 −3.24 當成 3.24。"""
    parsed = parse_show(show)
    if parsed is None:
        raise ValueError(f"show 要是符號加數字：{show!r}")
    sign, digits = parsed
    body, tail = re.escape(digits), r"(?!\d|\.\d)"
    if any_sign:
        return re.compile(r"(?<![\d.])" + body + tail)
    if sign == "-":
        return re.compile(r"-\s?" + body + tail)
    return re.compile(r"(?<![\d.\-])(?<!-\s)\+?\s?" + body + tail)


def decimals(show: str) -> int:
    digits = parse_show(show)[1]
    return len(digits.split(".")[1]) if "." in digits else 0


def to_number(show: str) -> float:
    sign, digits = parse_show(show)
    return float(("-" if sign == "-" else "") + digits)


def resolve(data, path):
    """依路徑取值。path 是用 . 分段的字串或清單；清單元素用數字索引或 key=value。"""
    parts = path if isinstance(path, list) else str(path).split(".")
    cur = data
    for raw in parts:
        part = str(raw)
        if isinstance(cur, list):
            if "=" in part:
                k, v = part.split("=", 1)
                hits = [x for x in cur if isinstance(x, dict) and str(x.get(k)) == v]
                if not hits:
                    raise KeyError(f"清單裡沒有 {k}={v}")
                cur = hits[0]
            else:
                try:
                    cur = cur[int(part)]
                except (ValueError, IndexError) as exc:
                    raise KeyError(f"清單索引不對：{part}") from exc
        elif isinstance(cur, dict):
            if part in cur:
                cur = cur[part]
            elif raw in cur:
                cur = cur[raw]
            else:
                raise KeyError(f"沒有這個鍵：{part}")
        else:
            raise KeyError(f"走到 {part} 之前已經不是清單或對照表")
    return cur


_FILE_CACHE: dict[Path, object] = {}


def load_data(path: Path):
    if path not in _FILE_CACHE:
        text = path.read_text(encoding="utf-8")
        _FILE_CACHE[path] = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    return _FILE_CACHE[path]


# ---------------------------------------------------------------- 讀登錄表

def load(claims_dir: Path) -> tuple[list[dict], dict, list[str]]:
    """回傳（主題清單，規則，錯誤）。每個主題是 {id, title, order, docs, claims, file}。"""
    errors: list[str] = []
    topics: list[dict] = []
    rules: dict = {}
    claims_dir = Path(claims_dir)
    for f in sorted(claims_dir.glob("*.yaml")):
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            errors.append(f"{f.name}: YAML 讀不進來：{exc}")
            continue
        if f.name == RULES:
            rules = data
            continue
        topic = data.get("topic")
        if not isinstance(topic, dict) or not isinstance(data.get("claims"), list):
            errors.append(f"{f.name}: 要有 topic 對照表和 claims 清單")
            continue
        for k in topic:
            if k not in TOPIC_KEYS:
                errors.append(f"{f.name}: topic 有不認得的欄位 {k}")
        if topic.get("id") != f.stem:
            errors.append(f"{f.name}: topic.id 要和檔名相同：{topic.get('id')!r}")
        if not isinstance(topic.get("title"), str) or not topic["title"].strip():
            errors.append(f"{f.name}: topic.title 空白")
        if not isinstance(topic.get("order"), int):
            errors.append(f"{f.name}: topic.order 要是整數")
        topics.append({"id": f.stem, "title": topic.get("title", f.stem), "order": topic.get("order", 999),
                       "docs": topic.get("docs") or [], "claims": data["claims"], "file": f.name})
    topics.sort(key=lambda t: (t["order"], t["id"]))
    return topics, rules, errors


def all_claims(topics: list[dict]) -> list[tuple[dict, dict]]:
    return [(t, c) for t in topics for c in t["claims"] if isinstance(c, dict)]


def key_values(claim: dict) -> list[dict]:
    values = [v for v in (claim.get("values") or []) if isinstance(v, dict)]
    keyed = [v for v in values if v.get("key")]
    return keyed or values[:1]


# ---------------------------------------------------------------- 驗證

def _doc_text(root: Path, rel: str, cache: dict[str, str | None]) -> str | None:
    if rel not in cache:
        p = root / rel
        cache[rel] = normalize(p.read_text(encoding="utf-8")) if p.is_file() else None
    return cache[rel]


def _has(text: str, value: dict) -> bool:
    return bool(number_pattern(value["show"], value.get("sign") == "any").search(text))


def _check_number(cid: str, label: str, show: str, any_sign: bool, src: dict, path, data, errors: list[str]) -> None:
    try:
        raw = resolve(data, path)
    except KeyError as exc:
        errors.append(f"{cid}: 「{label}」的路徑解不到（{src['file']} → {path}）：{exc.args[0]}")
        return
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        errors.append(f"{cid}: 「{label}」的路徑指到的不是數字（{src['file']} → {path}）：{raw!r}")
        return
    actual = raw * float(src.get("scale", 1))
    expected = to_number(show)
    if any_sign:
        actual, expected = abs(actual), abs(expected)
    tol = 0.5 * 10 ** -decimals(show) + 1e-9
    if abs(actual - expected) > tol:
        errors.append(f"{cid}: 「{label}」登錄 {show}，結果檔是 {actual:.6g}（{src['file']} → {path}）")


def validate(topics: list[dict], rules: dict, root: Path = ROOT, data_root: Path | None = None) -> list[str]:
    """回傳錯誤清單。root 是放文件的工作樹；data_root 是放結果檔的地方（預設同 root）。"""
    root = Path(root)
    data_root = Path(data_root) if data_root else root
    skip_missing = bool(rules.get("skip_missing_docs"))
    errors: list[str] = []
    docs: dict[str, str | None] = {}
    seen: dict[str, str] = {}
    by_id = {c.get("id"): c for _, c in all_claims(topics) if isinstance(c.get("id"), str)}
    sections = registry_sections(data_root)

    for t in topics:
        for d in t["docs"]:
            if not (root / d).is_file() and not skip_missing:
                errors.append(f"{t['file']}: topic.docs 的文件不存在：{d}")
        for i, c in enumerate(t["claims"]):
            if not isinstance(c, dict):
                errors.append(f"{t['file']}: 第 {i + 1} 筆不是對照表")
                continue
            cid = c.get("id")
            if not isinstance(cid, str) or not ID.match(cid):
                errors.append(f"{t['file']}: 第 {i + 1} 筆的 id 要是小寫英數加連字號：{cid!r}")
                continue
            if cid in seen:
                errors.append(f"{cid}: id 重複（{seen[cid]} 與 {t['file']}）")
            seen[cid] = t["file"]
            if not (cid == t["id"] or cid.startswith(t["id"] + "-")):
                errors.append(f"{cid}: id 要以主題 id「{t['id']}」開頭")
            for k in c:
                if k not in CLAIM_KEYS:
                    errors.append(f"{cid}: 不認得的欄位 {k}")

            status, verdict = c.get("status"), c.get("verdict")
            if status not in STATUSES:
                errors.append(f"{cid}: status 要是 {'／'.join(STATUSES)}：{status!r}")
            if status == "現行" and verdict not in VERDICTS:
                errors.append(f"{cid}: 現行的結論要有 verdict（{'／'.join(VERDICTS)}）：{verdict!r}")
            if status == "描述" and verdict is not None:
                errors.append(f"{cid}: 描述不填 verdict")
            if status == "已被取代" and verdict is not None and verdict not in VERDICTS:
                errors.append(f"{cid}: verdict 要是 {'／'.join(VERDICTS)}：{verdict!r}")

            st = c.get("statement")
            if not isinstance(st, str) or not st.strip():
                errors.append(f"{cid}: statement 空白")
            elif "|" in st or "\n" in st.strip():
                errors.append(f"{cid}: statement 不能有 | 或換行")
            elif re.search(r"贏|輸(?![入出送])", st):
                errors.append(f"{cid}: statement 不用「贏／輸」")
            if "date" in c and not (isinstance(c["date"], str) and DATE.match(c["date"])):
                errors.append(f"{cid}: date 要是加引號的 YYYY-MM-DD：{c['date']!r}")
            if c.get("section") is not None and sections is not None and c["section"] not in sections:
                errors.append(f"{cid}: section {c['section']!r} 不在 registry.yaml 裡")

            src_doc = c.get("source_doc")
            src_text = None
            if not isinstance(src_doc, str) or not src_doc:
                errors.append(f"{cid}: 要有 source_doc")
            else:
                src_text = _doc_text(root, src_doc, docs)
                if src_text is None and not skip_missing:
                    errors.append(f"{cid}: source_doc 不存在：{src_doc}")
            cited = c.get("cited_in") or []
            if not isinstance(cited, list) or any(not isinstance(x, str) for x in cited):
                errors.append(f"{cid}: cited_in 要是文件路徑的清單")
                cited = []

            values = c.get("values") or []
            if not isinstance(values, list):
                errors.append(f"{cid}: values 要是清單")
                values = []
            good: list[dict] = []
            for j, v in enumerate(values):
                where = f"{cid}: 第 {j + 1} 個數字"
                if not isinstance(v, dict):
                    errors.append(f"{where}不是對照表")
                    continue
                for k in v:
                    if k not in VALUE_KEYS:
                        errors.append(f"{where}有不認得的欄位 {k}")
                label = v.get("label")
                if not isinstance(label, str) or not label.strip():
                    errors.append(f"{where}沒有 label")
                    label = f"第 {j + 1} 個數字"
                if parse_show(v.get("show")) is None:
                    errors.append(f"{cid}: 「{label}」的 show 要是加引號的符號加數字（例如 \"+12.83\"）：{v.get('show')!r}")
                    continue
                if v.get("sign") not in (None, "any"):
                    errors.append(f"{cid}: 「{label}」的 sign 只能是 any")
                ci = v.get("ci")
                if ci is not None and not (isinstance(ci, list) and len(ci) == 2 and all(parse_show(x) for x in ci)):
                    errors.append(f"{cid}: 「{label}」的 ci 要是兩個加引號的數字：{ci!r}")
                    ci = None
                good.append(v)
                any_sign = v.get("sign") == "any"
                src = v.get("source")
                if not isinstance(src, dict) or not (("file" in src) ^ ("doc" in src)):
                    errors.append(f"{cid}: 「{label}」的 source 要有 file（加 path）或 doc 其中之一")
                    continue
                for k in src:
                    if k not in SOURCE_KEYS:
                        errors.append(f"{cid}: 「{label}」的 source 有不認得的欄位 {k}")
                if "doc" in src:
                    text = _doc_text(root, src["doc"], docs)
                    if text is None:
                        if not skip_missing:
                            errors.append(f"{cid}: 「{label}」的來源文件不存在：{src['doc']}")
                    elif not _has(text, v):
                        errors.append(f"{cid}: 「{label}」的 {v['show']} 在來源文件 {src['doc']} 找不到")
                    continue
                fpath = data_root / src["file"]
                if not fpath.is_file():
                    errors.append(f"{cid}: 「{label}」的結果檔不存在：{src['file']}")
                    continue
                if "path" not in src:
                    errors.append(f"{cid}: 「{label}」的 source 有 file 就要有 path")
                    continue
                try:
                    data = load_data(fpath)
                except (ValueError, yaml.YAMLError) as exc:
                    errors.append(f"{cid}: 結果檔讀不進來：{src['file']}（{exc}）")
                    continue
                _check_number(cid, label, v["show"], any_sign, src, src["path"], data, errors)
                cp = src.get("ci_path")
                if cp is not None:
                    if ci is None or not (isinstance(cp, list) and len(cp) == 2):
                        errors.append(f"{cid}: 「{label}」有 ci_path 就要有 ci，而且各兩個")
                    else:
                        for bound, p, name in ((ci[0], cp[0], "下界"), (ci[1], cp[1], "上界")):
                            _check_number(cid, f"{label}（區間{name}）", bound, any_sign, src, p, data, errors)

            # 文件裡找得到數字
            if src_text is not None:
                for v in good:
                    if not _has(src_text, v):
                        errors.append(f"{cid}: 「{v.get('label')}」的 {v['show']} 在 source_doc {src_doc} 找不到")
            keys = key_values({"values": good})
            for d in cited:
                text = _doc_text(root, d, docs)
                if text is None:
                    errors.append(f"{cid}: cited_in 的文件不存在：{d}")
                    continue
                for v in keys:
                    if not _has(text, v):
                        errors.append(f"{cid}: {d} 應該引用「{v.get('label')}」{v['show']}，但找不到"
                                      f"（數字被改了就改回來；不再引用就從 cited_in 拿掉）")

            # 已被取代
            if status == "已被取代":
                if not isinstance(c.get("reason"), str) or not c["reason"].strip():
                    errors.append(f"{cid}: 已被取代要寫 reason")
                if "superseded_by" not in c:
                    errors.append(f"{cid}: 已被取代要寫 superseded_by（沒有對應的現行結論就寫 null）")
                elif c["superseded_by"] is not None:
                    target = by_id.get(c["superseded_by"])
                    if target is None:
                        errors.append(f"{cid}: superseded_by 指到不存在的結論：{c['superseded_by']}")
                    elif target.get("status") == "已被取代":
                        errors.append(f"{cid}: superseded_by 指到的 {c['superseded_by']} 也已被取代，請指到現行的那一筆")
                stale = c.get("stale")
                if stale is not None:
                    if not isinstance(stale, dict) or not isinstance(stale.get("forms"), list) or not stale["forms"]:
                        errors.append(f"{cid}: stale 要有 forms 清單")
                    else:
                        for k in stale:
                            if k not in STALE_KEYS:
                                errors.append(f"{cid}: stale 有不認得的欄位 {k}")
            else:
                for k in ("reason", "superseded_by", "stale"):
                    if k in c:
                        errors.append(f"{cid}: 只有已被取代的結論才有 {k}")
    return errors


def registry_sections(root: Path) -> set[str] | None:
    p = Path(root) / REGISTRY
    if not p.is_file():
        return None
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {e.get("section") for e in data.get("entries", []) if isinstance(e, dict)}


# ---------------------------------------------------------------- 舊說法與必備章節

def scanned_docs(root: Path) -> list[str]:
    """要掃舊說法的文件：git 追蹤中的 docs/**/*.md 與根目錄的 .md；沒有 git 時退回掃資料夾。"""
    root = Path(root)
    try:
        out = subprocess.run(["git", "ls-files", "*.md"], cwd=root, capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout
        files = [p for p in out.splitlines() if p]
    except (OSError, subprocess.CalledProcessError):
        files = []
    if not files:
        files = [p.relative_to(root).as_posix() for p in list(root.glob("*.md")) + list((root / "docs").rglob("*.md"))]
    return sorted(p for p in files if p.startswith("docs/") or "/" not in p)


def _form_matcher(form: str):
    """「數字＋單位」的舊說法用數字比對（看正負號與邊界），其他用字面比對（忽略空白）。"""
    norm = normalize(form).strip()
    m = re.match(r"^([+\-]?\d+(?:\.\d+)?)\s?(%|個百分點|倍|美元)?$", norm)
    if m:
        pat = number_pattern(m.group(1))
        if m.group(2):
            pat = re.compile(pat.pattern.replace(r"(?!\d|\.\d)", "") + r"\s?" + re.escape(m.group(2)))
        return lambda seg: bool(pat.search(seg))
    literal = re.sub(r"\s+", "", norm)
    return lambda seg: literal in re.sub(r"\s+", "", seg)


def check_stale(topics: list[dict], rules: dict, root: Path = ROOT) -> list[str]:
    root = Path(root)
    exempt = set(rules.get("exempt_docs") or []) | {PAGE.as_posix()}
    markers = tuple(rules.get("correction_markers") or ())
    stale = [(c["id"], c["stale"], c.get("superseded_by")) for _, c in all_claims(topics)
             if c.get("status") == "已被取代" and isinstance(c.get("stale"), dict) and c["stale"].get("forms")]
    if not stale:
        return []
    matchers = {(cid, str(form)): _form_matcher(str(form)) for cid, s, _ in stale for form in s["forms"]}
    errors = []
    for rel in scanned_docs(root):
        if rel in exempt or not (root / rel).is_file():
            continue
        text = normalize((root / rel).read_text(encoding="utf-8"))
        for lineno, line in enumerate(text.splitlines(), 1):
            # 用 <del> 劃掉的是刻意保留的舊文字，不算引用
            for seg in SENTENCE_SPLIT.split(STRUCK.sub("", line)):
                if not seg.strip() or any(m in seg for m in markers):
                    continue
                for cid, s, by in stale:
                    if rel in (s.get("allow") or []):
                        continue
                    kws = s.get("keywords") or []
                    if kws and not any(k in seg for k in kws):
                        continue
                    if any(u in seg for u in (s.get("unless") or [])):
                        continue
                    for form in s["forms"]:
                        if matchers[(cid, str(form))](seg):
                            now = f"，現行結論見 {by}" if by else ""
                            errors.append(f"{rel}:{lineno} 出現已被取代的說法「{form}」（{cid}{now}）：{seg.strip()[:40]}")
                            break
    return errors


def check_sections(topics: list[dict], rules: dict, root: Path = ROOT) -> list[str]:
    """新的實驗文件要有「試過但沒有用」「改變了什麼看法」兩節；legacy_docs 裡的舊文件不檢查。"""
    root = Path(root)
    legacy = set(rules.get("legacy_docs") or [])
    docs = {d for t in topics for d in t["docs"]}
    errors = []
    for d in sorted(docs - legacy):
        p = root / d
        if not p.is_file():
            continue
        heads = HEADING_LINE.findall(p.read_text(encoding="utf-8"))
        for words in REQUIRED_SECTIONS:
            if not any(all(w in h for w in words) for h in heads):
                errors.append(f"{d}: 缺少標題含「{'…'.join(words)}」的一節（新實驗文件必備；舊文件列在 _rules.yaml 的 legacy_docs）")
    return errors


def suggest(topics: list[dict], root: Path = ROOT, min_digits: int = 3) -> list[str]:
    """列出文件裡有主要數字、cited_in 卻沒列的地方。只看有效位數夠多的數字，避免巧合。"""
    root = Path(root)
    lines = []
    texts = {rel: normalize((root / rel).read_text(encoding="utf-8")) for rel in scanned_docs(root)
             if rel != PAGE.as_posix() and (root / rel).is_file()}
    for _, c in all_claims(topics):
        if c.get("status") == "已被取代":
            continue
        listed = set(c.get("cited_in") or []) | {c.get("source_doc")}
        for v in key_values(c):
            if parse_show(v.get("show")) is None:
                continue
            if len(parse_show(v["show"])[1].replace(".", "").lstrip("0")) < min_digits:
                continue
            hits = [rel for rel, text in texts.items() if rel not in listed and _has(text, v)]
            if hits:
                lines.append(f"{c['id']}（{v['show']}）：{'、'.join(hits)}")
    return lines


# ---------------------------------------------------------------- 產生總表

def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _value_text(v: dict) -> str:
    unit = v.get("unit", "")
    s = v["show"].replace("-", "−") + (unit if unit in ("", "%", "倍") else f" {unit}")
    if v.get("ci"):
        s += f" [{v['ci'][0].replace('-', '−')}, {v['ci'][1].replace('-', '−')}]"
    return f"{v.get('label', '')} {s}".strip()


def _values_cell(c: dict) -> str:
    values = [v for v in (c.get("values") or []) if isinstance(v, dict) and parse_show(v.get("show"))]
    return "<br>".join(_cell(_value_text(v)) for v in values) if values else "—"


def _link(path: str) -> str:
    """總表在 docs/ 底下，連結要相對於 docs/。"""
    name = Path(path).name if path.startswith("docs/") else path
    target = path[len("docs/"):] if path.startswith("docs/") else "../" + path
    return f"[{name}]({target})"


def _source_cell(c: dict, root: Path = ROOT) -> str:
    sd = c.get("source_doc")
    if isinstance(sd, str) and (root / sd).is_file():
        out = [_link(sd)]
    elif isinstance(sd, str):
        out = [f"歸檔紀錄（{Path(sd).name}）"]
    else:
        out = []
    files = sorted({v["source"]["file"] for v in (c.get("values") or [])
                    if isinstance(v, dict) and isinstance(v.get("source"), dict) and "file" in v["source"]})
    out += [f"`{Path(f).name}`" for f in files]
    if c.get("section"):
        out.append(f"報告 {c['section']}")
    return "<br>".join(out) if out else "—"


def counts(topics: list[dict]) -> dict:
    claims = [c for _, c in all_claims(topics)]
    values = [v for c in claims if c.get("status") != "已被取代" for v in (c.get("values") or []) if isinstance(v, dict)]
    return {
        "claims": len(claims),
        **{s: sum(1 for c in claims if c.get("status") == s) for s in STATUSES},
        "values": len(values),
        "from_file": sum(1 for v in values if isinstance(v.get("source"), dict) and "file" in v["source"]),
        "from_doc": sum(1 for v in values if isinstance(v.get("source"), dict) and "doc" in v["source"]),
    }


def render(topics: list[dict], rules: dict, all_docs: list[str] | None = None, root: Path = ROOT) -> str:
    """docs/claims.md 的內容。只由登錄表（和 docs/ 的檔名清單）決定，不放時間，所以 --check 穩定。"""
    n = counts(topics)
    by_id = {c["id"]: c for _, c in all_claims(topics) if isinstance(c.get("id"), str)}
    lines = [
        "# 結論總表：現行的結論與已被取代的說法",
        "",
        "> 這一頁由 `scripts/check_claims.py` 從 `docs/experiments/claims/` 產生，**不要直接改**。",
        "> 要改結論：先改 `docs/experiments/claims/` 登錄表，再改文件，最後執行 `python scripts/check_claims.py` 重新產生這一頁。",
        "",
        "## 怎麼讀",
        "",
        "| 項目 | 說明 |",
        "|---|---|",
        "| 現行 | 目前成立的結論，附判定（成功／未達門檻／無法判定／較差） |",
        "| 描述 | 只是描述數字，沒有事先的標準，不下判定 |",
        "| 已被取代 | 以前寫過、後來更正的說法；列在最後一節，文件裡不應該再出現 |",
        "| 數字的來源 | 有結果檔的，程式會拿登錄的數字去對結果檔；沒有結果檔的，只確認來源文件裡有這個數字 |",
        "",
        f"**目前**：共 {n['claims']} 筆（現行 {n['現行']}、描述 {n['描述']}、已被取代 {n['已被取代']}）。"
        f"現行與描述共 {n['values']} 個數字，其中 {n['from_file']} 個對過結果檔，"
        f"{n['from_doc']} 個沒有結果檔、只對過來源文件。",
        "",
    ]
    for t in topics:
        current = [c for c in t["claims"] if isinstance(c, dict) and c.get("status") in ("現行", "描述")]
        if not current:
            continue
        lines += [f"## {t['title']}", ""]
        if t["docs"]:
            lines += ["主要文件：" + "、".join(_link(d) for d in t["docs"]), ""]
        lines += ["| 結論 | 判定 | 數字（95% 區間） | 來源 |", "|---|---|---|---|"]
        for c in current:
            verdict = c.get("verdict") or "描述"
            lines.append(f"| {_cell(c.get('statement', ''))} | {verdict} | {_values_cell(c)} | {_source_cell(c, root)} |")
        lines.append("")

    old = [(t, c) for t, c in all_claims(topics) if c.get("status") == "已被取代"]
    lines += ["## 已被取代的說法", ""]
    if old:
        lines += ["| 以前的說法 | 為什麼被取代 | 現在的說法 | 日期 |", "|---|---|---|---|"]
        for _, c in old:
            target = by_id.get(c.get("superseded_by") or "")
            now = _cell(target.get("statement", "")) if target else "—"
            lines.append(f"| {_cell(c.get('statement', ''))} | {_cell(c.get('reason', ''))} | {now} | {c.get('date', '—')} |")
    else:
        lines.append("目前沒有。")
    lines.append("")

    covered = {d for t in topics for d in t["docs"]} | {c.get("source_doc") for _, c in all_claims(topics)}
    if all_docs is not None:
        skip = set(rules.get("not_experiment_docs") or []) | {PAGE.as_posix(), "docs/README.md"}
        missing = [d for d in all_docs if d.startswith("docs/") and d not in covered and d not in skip
                   and not d.startswith("docs/archive/")]
        lines += ["## 涵蓋範圍", "",
                  f"登錄表目前涵蓋 {len([d for d in covered if d])} 份文件的結論。"
                  "下面這些 `docs/` 的文件還沒有任何一筆結論登錄（不代表有錯，只是沒有被這張表檢查）："
                  if missing else "`docs/` 底下的實驗文件都至少有一筆結論登錄。", ""]
        lines += [f"- [{d[len('docs/'):]}]({d[len('docs/'):]})" for d in missing]
        if missing:
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


# ---------------------------------------------------------------- 主程式

def run(root: Path = ROOT, check: bool = False, claims_dir: Path | None = None, out=sys.stdout) -> int:
    """root：要檢查的工作樹。claims_dir：登錄表資料夾（預設用這份程式所在 repo 的）。"""
    root = Path(root)
    own = claims_dir is None and root == ROOT
    claims_dir = Path(claims_dir) if claims_dir else ROOT / CLAIMS_DIR
    topics, rules, errors = load(claims_dir)
    if not errors:
        errors += validate(topics, rules, root, data_root=ROOT if not own else root)
        errors += check_stale(topics, rules, root)
        errors += check_sections(topics, rules, root)
    if errors:
        print(f"結論登錄表有 {len(errors)} 個問題：", file=out)
        for e in errors:
            print(f"  - {e}", file=out)
        return 1
    n = counts(topics)
    summary = (f"結論登錄表 {n['claims']} 筆通過（現行 {n['現行']}、描述 {n['描述']}、已被取代 {n['已被取代']}；"
               f"{n['from_file']} 個數字對過結果檔，{n['from_doc']} 個只對過文件）")
    if not own:
        print(summary, file=out)
        return 0
    page = render(topics, rules, scanned_docs(root))
    path = root / PAGE
    current = path.read_text(encoding="utf-8").replace("\r\n", "\n") if path.is_file() else None
    if check:
        if current != page:
            print(f"{PAGE.as_posix()} 和登錄表不同步；請執行 scripts/check_claims.py", file=out)
            return 1
        print(summary + f"；{PAGE.as_posix()} 同步", file=out)
        return 0
    if current != page:
        path.write_text(page, encoding="utf-8", newline="\n")
        print(f"已更新 {PAGE.as_posix()}", file=out)
    print(summary, file=out)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--check", action="store_true", help="只檢查，不寫檔")
    ap.add_argument("--suggest", action="store_true", help="列出文件裡有主要數字、cited_in 卻沒列的地方")
    ap.add_argument("--root", type=Path, default=ROOT, help="要檢查的工作樹（預設是這個 repo）")
    args = ap.parse_args(argv)
    if args.suggest:
        topics, _, errors = load(ROOT / CLAIMS_DIR)
        for e in errors:
            print(e)
        for line in suggest(topics, args.root):
            print(line)
        return 1 if errors else 0
    return run(args.root.resolve(), check=args.check)


if __name__ == "__main__":
    sys.exit(main())
