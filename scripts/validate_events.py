"""驗證 data/events/life_events.yaml（獨立腳本，不依賴 src/）。

用法：
    uv run python scripts/validate_events.py                 # 驗證預設檔案並印出統計
    uv run python scripts/validate_events.py path/to/file.yaml
    uv run python scripts/validate_events.py path/to/file.yaml --max-date 2026-10-31

檢查項目：必要欄位、id 唯一且為 ascii snake_case、日期為 ISO 且落在 1990-01-01..2026-06-30、end 不早於 date、
category / domain / scope 列舉值、regions 為 22 縣市（臺 spelling）的子集、scope 與 regions / groups 一致、
facts / title 非空、至少一個 http(s) 來源、檔案為 UTF-8 + LF。有任何錯誤時結束碼為 1。
日期上限預設 2026-06-30，可用 --max-date 調整；選填欄位 salience 需為整數 1–3（1 次要、2 值得注意、3 全國重大）。
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data" / "events" / "life_events.yaml"

DATE_MIN = dt.date(1990, 1, 1)
DATE_MAX = dt.date(2026, 6, 30)

REQUIRED = ("id", "date", "category", "domain", "scope", "regions", "groups", "title", "facts", "sources")
OPTIONAL = ("end", "salience")
CATEGORIES = {"financial", "general"}
DOMAINS = {"markets", "banking", "prices", "jobs", "housing", "policy", "pension", "insurance",
           "disaster", "health", "politics", "technology", "other"}
SCOPES = {"national", "regional", "group"}
COUNTIES = {
    "新北市", "臺北市", "桃園市", "臺中市", "臺南市", "高雄市", "基隆市", "新竹市", "嘉義市",
    "新竹縣", "苗栗縣", "彰化縣", "南投縣", "雲林縣", "嘉義縣", "屏東縣", "宜蘭縣", "花蓮縣",
    "臺東縣", "澎湖縣", "金門縣", "連江縣",
}
ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
URL_RE = re.compile(r"^https?://\S+$")


def parse_date(value, label: str, errors: list[str], where: str, date_max: dt.date = DATE_MAX) -> dt.date | None:
    if isinstance(value, dt.datetime):
        errors.append(f"{where}: {label} 不可含時間：{value!r}")
        return None
    if isinstance(value, dt.date):
        d = value
    elif isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            d = dt.date.fromisoformat(value)
        except ValueError:
            errors.append(f"{where}: {label} 不是合法日期：{value!r}")
            return None
    else:
        errors.append(f"{where}: {label} 需為 YYYY-MM-DD：{value!r}")
        return None
    if not (DATE_MIN <= d <= date_max):
        errors.append(f"{where}: {label} {d} 超出 {DATE_MIN}..{date_max}")
    return d


def check_event(i: int, ev, seen: set[str], errors: list[str], date_max: dt.date = DATE_MAX) -> None:
    where = f"#{i}"
    if not isinstance(ev, dict):
        errors.append(f"{where}: 條目必須是 mapping")
        return
    eid = ev.get("id")
    if isinstance(eid, str):
        where = f"#{i} ({eid})"
    for k in REQUIRED:
        if k not in ev:
            errors.append(f"{where}: 缺少欄位 {k}")
    for k in ev:
        if k not in REQUIRED and k not in OPTIONAL:
            errors.append(f"{where}: 未知欄位 {k}")

    if "id" in ev:
        if not isinstance(eid, str) or not ID_RE.match(eid):
            errors.append(f"{where}: id 需為 ascii snake_case：{eid!r}")
        elif eid in seen:
            errors.append(f"{where}: id 重複")
        else:
            seen.add(eid)

    start = parse_date(ev["date"], "date", errors, where, date_max) if "date" in ev else None
    if "end" in ev:
        end = parse_date(ev["end"], "end", errors, where, date_max)
        if start and end and end < start:
            errors.append(f"{where}: end {end} 早於 date {start}")

    if "salience" in ev:
        sal = ev["salience"]
        if isinstance(sal, bool) or not isinstance(sal, int) or not 1 <= sal <= 3:
            errors.append(f"{where}: salience 需為整數 1–3：{sal!r}")

    if ev.get("category") not in CATEGORIES:
        errors.append(f"{where}: category 不合法：{ev.get('category')!r}")
    if ev.get("domain") not in DOMAINS:
        errors.append(f"{where}: domain 不合法：{ev.get('domain')!r}")
    scope = ev.get("scope")
    if scope not in SCOPES:
        errors.append(f"{where}: scope 不合法：{scope!r}")

    regions, groups = ev.get("regions"), ev.get("groups")
    if not isinstance(regions, list):
        errors.append(f"{where}: regions 需為 list")
        regions = []
    if not isinstance(groups, list):
        errors.append(f"{where}: groups 需為 list")
        groups = []
    bad = [r for r in regions if r not in COUNTIES]
    if bad:
        errors.append(f"{where}: regions 含非 22 縣市名稱：{bad}")
    if len(set(regions)) != len(regions):
        errors.append(f"{where}: regions 有重複")
    if any(not isinstance(g, str) or not g.strip() for g in groups):
        errors.append(f"{where}: groups 需為非空字串")
    if scope == "regional" and not regions:
        errors.append(f"{where}: scope=regional 需至少一個 region")
    if scope == "group" and not groups:
        errors.append(f"{where}: scope=group 需至少一個 group")
    if scope in ("national", "group") and regions:
        errors.append(f"{where}: scope={scope} 不應有 regions")
    if scope in ("national", "regional") and groups:
        errors.append(f"{where}: scope={scope} 不應有 groups")

    for k in ("title", "facts"):
        v = ev.get(k)
        if k in ev and (not isinstance(v, str) or not v.strip()):
            errors.append(f"{where}: {k} 不可為空")

    sources = ev.get("sources")
    if not isinstance(sources, list) or not sources:
        errors.append(f"{where}: sources 需至少一筆")
    else:
        for s in sources:
            if not isinstance(s, str) or not URL_RE.match(s):
                errors.append(f"{where}: 來源不是 http(s) URL：{s!r}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="驗證事件 YAML")
    ap.add_argument("path", nargs="?", default=str(DEFAULT_PATH), help="YAML 檔案路徑")
    ap.add_argument("--max-date", default=DATE_MAX.isoformat(), metavar="YYYY-MM-DD",
                    help=f"日期上限（預設 {DATE_MAX}）")
    args = ap.parse_args(argv[1:])
    path = Path(args.path)
    try:
        date_max = dt.date.fromisoformat(args.max_date)
    except ValueError:
        ap.error(f"--max-date 不是合法日期：{args.max_date!r}")
    errors: list[str] = []
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        print(f"ERROR 檔案不是 UTF-8：{e}")
        return 1
    if b"\r" in raw:
        errors.append("檔案含 CR（需為 LF 換行）")
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("檔案含 BOM（需為無 BOM 的 UTF-8）")

    data = yaml.safe_load(text)
    if not isinstance(data, list) or not data:
        print("ERROR 頂層必須是非空 list")
        return 1

    seen: set[str] = set()
    for i, ev in enumerate(data, 1):
        check_event(i, ev, seen, errors, date_max)

    if errors:
        for e in errors:
            print("ERROR", e)
        print(f"\n驗證失敗：{len(errors)} 個錯誤（{len(data)} 筆事件）")
        return 1

    print(f"OK：{len(data)} 筆事件通過驗證（{path}）")
    by_cat = Counter(e["category"] for e in data)
    by_domain = Counter(e["domain"] for e in data)
    by_scope = Counter(e["scope"] for e in data)
    by_decade = Counter(f"{str(e['date'])[:3]}0s" for e in data)
    print("category:", dict(sorted(by_cat.items())))
    print("domain:  ", dict(sorted(by_domain.items())))
    print("scope:   ", dict(sorted(by_scope.items())))
    print("decade:  ", dict(sorted(by_decade.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
