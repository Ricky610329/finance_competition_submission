"""驗證 data/indicators/<id>/{spec.yaml,targets.csv}（獨立腳本，不依賴 src/survey/indicators.py）。

用法：
    uv run python scripts/validate_indicators.py             # 驗證全部指標
    uv run python scripts/validate_indicators.py party_id_2025 nhis_health_2021
    uv run python scripts/validate_indicators.py --strict    # 警告也視為錯誤

檢查項目：必要欄位、選項在每個（題目, 組別）完整且無重複、加總 100 ± 0.5、組別標籤與 spec 的 groups 完全一致、
教育 / 性別 / 年齡 / 縣市 / 勞動狀態 對應值合法（教育、性別對應值需為合法子集）、年齡區間為整數且互不重疊並涵蓋 age_min 以上、檔案為 UTF-8 + LF。
有任何錯誤時結束碼為 1。
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
INDICATORS_DIR = ROOT / "data" / "indicators"

TOL = 0.5
DOMAINS = {"behavioral_econ", "economy", "politics", "insurance", "savings", "debt", "investing", "health", "digital",
           "work", "life", "transport", "other"}
MODES = {"phone", "face_to_face", "web", "mixed", "self_administered"}
WORDINGS = {"verbatim", "paraphrased", "translated", "adapted"}  # adapted：改寫表面細節的變體（例如去熟悉化）
EDUCATION = {"國小畢以下", "國中畢", "高中畢", "專畢", "大畢", "碩畢", "博畢"}
SEX = {"男", "女"}
LABOR = {"就業", "失業", "非勞動力"}
COUNTIES = {"新北市", "臺北市", "桃園市", "臺中市", "臺南市", "高雄市", "基隆市", "新竹市", "嘉義市", "新竹縣", "苗栗縣",
            "彰化縣", "南投縣", "雲林縣", "嘉義縣", "屏東縣", "宜蘭縣", "花蓮縣", "臺東縣", "澎湖縣", "金門縣", "連江縣"}
MAP_DOMAINS = {"sex": SEX, "education": EDUCATION, "county": COUNTIES, "labor_status": LABOR}
KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
MAX_AGE = 120
CSV_COLUMNS = ["question", "group_type", "group", "option", "pct"]


class Report:
    def __init__(self, ind_id: str):
        self.id = ind_id
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_spec(spec: dict, folder: str, rep: Report) -> tuple[list[dict], dict[str, dict]]:
    """回傳（questions, groups）；結構有誤時可能回傳空集合。"""
    if not isinstance(spec, dict):
        rep.err("spec.yaml 不是 mapping")
        return [], {}
    for k in ("id", "title", "domain", "source", "survey", "questions"):
        if k not in spec:
            rep.err(f"spec 缺少必要欄位 {k}")
    if spec.get("id") != folder:
        rep.err(f"spec id {spec.get('id')!r} 與資料夾名稱 {folder!r} 不符")
    if spec.get("domain") not in DOMAINS:
        rep.err(f"domain {spec.get('domain')!r} 不在 {sorted(DOMAINS)}")
    if not spec.get("notes"):
        rep.warn("缺少 notes")

    src = spec.get("source") or {}
    for k in ("organization", "url", "license"):
        if not src.get(k):
            rep.err(f"source.{k} 缺少")
    for k in ("document", "retrieved"):
        if not src.get(k):
            rep.warn(f"source.{k} 缺少")

    sv = spec.get("survey") or {}
    for k in ("mode", "population", "age_min", "period", "weighted"):
        if k not in sv:
            rep.err(f"survey.{k} 缺少")
    for k in ("fieldwork", "n", "population_filter"):
        if k not in sv:
            rep.warn(f"survey.{k} 缺少")
    if sv.get("mode") not in MODES:
        rep.err(f"survey.mode {sv.get('mode')!r} 不在 {sorted(MODES)}")
    if "age_min" in sv and not _is_int(sv["age_min"]):
        rep.err("survey.age_min 必須是整數")
    if "age_max" in sv and not _is_int(sv["age_max"]):
        rep.err("survey.age_max 必須是整數")
    if "n" in sv and not (_is_int(sv["n"]) and sv["n"] > 0):
        rep.err("survey.n 必須是正整數")
    if "weighted" in sv and not isinstance(sv["weighted"], bool):
        rep.err("survey.weighted 必須是 true/false")
    if not re.fullmatch(r"\d{4}(-\d{2})?", str(sv.get("period", ""))):
        rep.err(f"survey.period {sv.get('period')!r} 必須是 YYYY 或 YYYY-MM")
    pf = sv.get("population_filter") or {}
    if not isinstance(pf, dict):
        rep.err("survey.population_filter 必須是 mapping")
        pf = {}
    for field, values in pf.items():
        if not isinstance(values, list) or not values:
            rep.err(f"population_filter.{field} 必須是非空 list")
        elif field == "labor_status" and not set(values) <= LABOR:
            rep.err(f"population_filter.labor_status 含未知值 {sorted(set(values) - LABOR)}")

    questions = spec.get("questions")
    if not isinstance(questions, list) or not questions:
        rep.err("questions 必須是非空 list")
        questions = []
    seen_keys: set[str] = set()
    for i, q in enumerate(questions):
        tag = f"questions[{i}]"
        if not isinstance(q, dict):
            rep.err(f"{tag} 不是 mapping")
            continue
        for k in ("key", "text", "wording", "options", "dont_know", "ordinal"):
            if k not in q:
                rep.err(f"{tag} 缺少 {k}")
        key = str(q.get("key", ""))
        tag = f"question {key!r}"
        if not KEY_RE.match(key):
            rep.err(f"{tag}: key 必須是 ascii snake_case")
        if key in seen_keys:
            rep.err(f"{tag}: key 重複")
        seen_keys.add(key)
        if q.get("wording") not in WORDINGS:
            rep.err(f"{tag}: wording 必須是 {sorted(WORDINGS)}")
        if not isinstance(q.get("ordinal"), bool):
            rep.err(f"{tag}: ordinal 必須是 true/false")
        opts = q.get("options")
        if not isinstance(opts, list) or len(opts) < 2:
            rep.err(f"{tag}: options 至少需要 2 個")
            continue
        opts = [str(o) for o in opts]
        if len(set(opts)) != len(opts):
            rep.err(f"{tag}: options 有重複")
        dk = q.get("dont_know") or []
        if not isinstance(dk, list) or not {str(o) for o in dk} <= set(opts):
            rep.err(f"{tag}: dont_know 必須是 options 的子集")
        ask = q.get("ask_options")
        if ask is not None and (not isinstance(ask, list) or not {str(o) for o in ask} <= set(opts)):
            rep.err(f"{tag}: ask_options 必須是 options 的子集")

    groups = spec.get("groups") or {}
    if not isinstance(groups, dict):
        rep.err("groups 必須是 mapping")
        return questions, {}
    age_min = sv.get("age_min") if _is_int(sv.get("age_min")) else 0
    age_max = sv.get("age_max") if _is_int(sv.get("age_max")) else MAX_AGE
    for gt, g in groups.items():
        if gt in ("total",):
            rep.err("groups 不可使用保留名稱 total")
        if not isinstance(g, dict) or "field" not in g:
            rep.err(f"groups.{gt}: 需要 field")
            continue
        if ("map" in g) == ("bins" in g):
            rep.err(f"groups.{gt}: 必須恰有 map 或 bins 其中之一")
            continue
        if "bins" in g:
            if g["field"] != "age":
                rep.err(f"groups.{gt}: bins 只能用於 field=age")
            check_bins(gt, g["bins"], age_min, age_max, rep)
        else:
            check_map(gt, g, rep)
    return questions, groups


def check_bins(gt: str, bins, age_min: int, age_max: int, rep: Report) -> None:
    if not isinstance(bins, dict) or not bins:
        rep.err(f"groups.{gt}.bins 必須是非空 mapping")
        return
    ranges = []
    for label, rng in bins.items():
        if not (isinstance(rng, list) and len(rng) == 2 and all(_is_int(x) for x in rng)):
            rep.err(f"groups.{gt}.bins[{label!r}] 必須是 [low, high] 兩個整數")
            continue
        lo, hi = rng
        if lo > hi:
            rep.err(f"groups.{gt}.bins[{label!r}] low > high")
            continue
        ranges.append((lo, hi, label))
    ranges.sort()
    for (lo1, hi1, l1), (lo2, hi2, l2) in zip(ranges, ranges[1:]):
        if lo2 <= hi1:
            rep.err(f"groups.{gt}.bins 重疊：{l1!r} 與 {l2!r}")
    covered = set()
    for lo, hi, _ in ranges:
        covered.update(range(lo, min(hi, MAX_AGE) + 1))
    missing = [a for a in range(age_min, min(age_max, MAX_AGE) + 1) if a not in covered]
    if missing:
        rep.err(f"groups.{gt}.bins 未涵蓋年齡 {missing[0]}..{missing[-1]}（共 {len(missing)} 歲）")


def check_map(gt: str, g: dict, rep: Report) -> None:
    mp = g["map"]
    if not isinstance(mp, dict) or not mp:
        rep.err(f"groups.{gt}.map 必須是非空 mapping")
        return
    used: dict[str, str] = {}
    legal = MAP_DOMAINS.get(g["field"])
    for label, values in mp.items():
        if not isinstance(values, list) or not values:
            rep.err(f"groups.{gt}.map[{label!r}] 必須是非空 list")
            continue
        for v in values:
            if v in used:
                rep.err(f"groups.{gt}.map：值 {v!r} 同時屬於 {used[v]!r} 與 {label!r}")
            used[v] = label
            if legal is not None and v not in legal:
                rep.err(f"groups.{gt}.map[{label!r}] 含不合法的 {g['field']} 值 {v!r}")
    if g["field"] == "education" and not set(used) <= EDUCATION:
        rep.err(f"groups.{gt}: education 值必須屬於 {sorted(EDUCATION)}")
    if g["field"] == "sex" and not set(used) <= SEX:
        rep.err(f"groups.{gt}: sex 值必須屬於 {sorted(SEX)}")


def read_targets(path: Path, rep: Report):
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        rep.err("targets.csv 含 UTF-8 BOM")
    if b"\r" in raw:
        rep.err("targets.csv 含 CR（必須 LF 換行）")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        rep.err(f"targets.csv 不是 UTF-8：{e}")
        return None
    reader = csv.reader(text.splitlines())
    try:
        header = next(reader)
    except StopIteration:
        rep.err("targets.csv 是空的")
        return None
    if header != CSV_COLUMNS:
        rep.err(f"targets.csv 欄位必須是 {CSV_COLUMNS}，實際 {header}")
        return None
    rows = []
    for ln, r in enumerate(reader, start=2):
        if len(r) != 5:
            rep.err(f"targets.csv 第 {ln} 列欄位數 {len(r)} != 5")
            continue
        q, gt, g, o, p = r
        try:
            pct = float(p)
        except ValueError:
            rep.err(f"targets.csv 第 {ln} 列 pct {p!r} 不是數字")
            continue
        if not (0.0 <= pct <= 100.0):
            rep.err(f"targets.csv 第 {ln} 列 pct {pct} 超出 0-100")
        rows.append((q, gt, g, o, pct, ln))
    return rows


def check_targets(rows, questions, groups, rep: Report) -> None:
    qmap = {str(q["key"]): [str(o) for o in q["options"]] for q in questions if isinstance(q, dict) and "key" in q
            and isinstance(q.get("options"), list)}
    expected_groups: list[tuple[str, str]] = [("total", "總計")]
    for gt, g in groups.items():
        if not isinstance(g, dict):
            continue
        labels = g.get("bins") or g.get("map") or {}
        expected_groups += [(gt, str(label)) for label in labels]

    table: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for q, gt, g, o, pct, ln in rows:
        if q not in qmap:
            rep.err(f"targets.csv 第 {ln} 列：未知題目 {q!r}")
            continue
        if o not in qmap[q]:
            rep.err(f"targets.csv 第 {ln} 列：題目 {q!r} 沒有選項 {o!r}")
            continue
        if o in table[(q, gt, g)]:
            rep.err(f"targets.csv 第 {ln} 列：重複 ({q}, {gt}, {g}, {o})")
        table[(q, gt, g)][o] = pct

    expected = set()
    for q, opts in qmap.items():
        for gt, g in expected_groups:
            expected.add((q, gt, g))
            dist = table.get((q, gt, g))
            if dist is None:
                rep.err(f"缺少 ({q}, {gt}, {g})")
                continue
            missing = [o for o in opts if o not in dist]
            if missing:
                rep.err(f"({q}, {gt}, {g}) 缺少選項 {missing}")
                continue
            s = sum(dist.values())
            if abs(s - 100.0) > TOL:
                rep.err(f"({q}, {gt}, {g}) 加總 {s:.2f}，需 100 ± {TOL}")
    for key in sorted(set(table) - expected):
        rep.err(f"targets.csv 的組別 {key[1:]} （題目 {key[0]}）不在 spec 的 groups 內")


def validate_one(folder: Path) -> Report:
    rep = Report(folder.name)
    spec_path, tgt_path = folder / "spec.yaml", folder / "targets.csv"
    for p in (spec_path, tgt_path):
        if not p.exists():
            rep.err(f"缺少檔案 {p.name}")
    if rep.errors:
        return rep
    raw = spec_path.read_bytes()
    if b"\r" in raw:
        rep.err("spec.yaml 含 CR（必須 LF 換行）")
    try:
        spec = yaml.safe_load(raw.decode("utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        rep.err(f"spec.yaml 解析失敗：{e}")
        return rep
    questions, groups = check_spec(spec, folder.name, rep)
    rows = read_targets(tgt_path, rep)
    if rows is not None:
        check_targets(rows, questions, groups, rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="驗證 data/indicators 下的指標規格與目標分布")
    ap.add_argument("ids", nargs="*", help="只驗證這些 id（預設全部）")
    ap.add_argument("--dir", type=Path, default=INDICATORS_DIR)
    ap.add_argument("--strict", action="store_true", help="警告也視為錯誤")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # 避免 cp950 等主控台遇到無法編碼的字元時中斷
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    if args.ids:
        folders = [args.dir / i for i in args.ids]
    else:
        folders = sorted(p for p in args.dir.iterdir() if p.is_dir()) if args.dir.exists() else []
    if not folders:
        print(f"找不到任何指標資料夾（{args.dir}）", file=sys.stderr)
        return 1

    bad = 0
    for folder in folders:
        rep = validate_one(folder)
        failed = bool(rep.errors) or (args.strict and bool(rep.warnings))
        status = "FAIL" if failed else "ok"
        print(f"[{status}] {rep.id}")
        for m in rep.errors:
            print(f"    ERROR   {m}")
        for m in rep.warnings:
            print(f"    warning {m}")
        bad += failed
    print(f"\n{len(folders) - bad}/{len(folders)} 個指標通過")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
