"""由原始資料建立人口邊際分布表（data/curated）。"""

from __future__ import annotations

import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

MIN_AGE = 20
COUNTIES = (
    "新北市", "臺北市", "桃園市", "臺中市", "臺南市", "高雄市", "基隆市", "新竹市",
    "嘉義市", "新竹縣", "苗栗縣", "彰化縣", "南投縣", "雲林縣", "嘉義縣", "屏東縣",
    "宜蘭縣", "花蓮縣", "臺東縣", "澎湖縣", "金門縣", "連江縣",
)  # fmt: skip
SEXES = ("男", "女")
STATUSES = ("就業", "失業", "非勞動力")
JOINT_COLS = ["county", "sex", "age5", "marital", "education"]

ODRP053_ZIP = ("ris_odrp053_114", "opendata114Y051.zip")
ODRP014_JSON = ("ris_odrp014", "ris_odrp014.json")
DGBAS = {
    "pop": ("dgbas_pop15_age", "mp04016.xml"),
    "emp": ("dgbas_emp_age", "mp04023.xml"),
    "unemp": ("dgbas_unemp_age", "mp04030.xml"),
}


def _age5_label(raw: str) -> tuple[int, str]:
    """'20~24歲' -> (20, '20-24')；'100歲以上' -> (100, '100+')。"""
    m = re.match(r"(\d+)(?:~(\d+))?歲(以上)?$", raw.strip())
    if not m:
        raise ValueError(f"無法解析年齡組：{raw!r}")
    lo, hi, up = int(m.group(1)), m.group(2), m.group(3)
    return lo, f"{lo}+" if up else f"{lo}-{hi}"


def joint_from_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """ODRP053 的一個 chunk（原始欄名）轉成 county/sex/age5/marital/education 加總。"""
    ages = {a: _age5_label(a) for a in chunk["age"].unique()}
    start = chunk["age"].map(lambda a: ages[a][0])
    chunk = chunk[start >= MIN_AGE]
    out = pd.DataFrame(
        {
            "county": chunk["site_id"].str[:3],
            "sex": chunk["sex"],
            "age5": chunk["age"].map(lambda a: ages[a][1]),
            "marital": chunk["marital_status"],
            "education": chunk["edu"],
            "count": chunk["population"].astype("int64"),
        }
    )
    return out.groupby(JOINT_COLS, as_index=False, sort=True)["count"].sum()


def build_joint(chunks: Iterable[pd.DataFrame]) -> pd.DataFrame:
    parts = [joint_from_chunk(c) for c in chunks]
    df = pd.concat(parts, ignore_index=True)
    df = df.groupby(JOINT_COLS, as_index=False, sort=True)["count"].sum()
    unknown = set(df["county"]) - set(COUNTIES)
    if unknown:
        raise ValueError(f"無法辨識的縣市：{sorted(unknown)}")
    return df


def read_odrp053(zip_path: Path, chunksize: int = 2_000_000) -> Iterable[pd.DataFrame]:
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(name) as f:
            # 第二列是中文欄名；資料列開頭偶有 BOM，會留在 statistic_yyy，不影響使用欄位
            yield from pd.read_csv(
                f,
                encoding="utf-8-sig",
                dtype=str,
                skiprows=[1],
                usecols=["site_id", "sex", "age", "marital_status", "edu", "population"],
                chunksize=chunksize,
            )


def build_single_age(rows: list[dict]) -> pd.DataFrame:
    """ODRP014 村里列 -> county, sex, age(20..100), count；100 代表 100 歲以上。"""
    df = pd.DataFrame(rows)
    df["county"] = df["site_id"].str[:3]
    value_cols = [c for c in df.columns if re.fullmatch(r"people_age_\d{3}(up)?_[mf]", c)]
    long = df.melt(id_vars="county", value_vars=value_cols, var_name="col", value_name="count")
    parts = long["col"].str.extract(r"people_age_(\d{3})(?:up)?_([mf])")
    long["age"] = parts[0].astype(int)
    long["sex"] = parts[1].map({"m": "男", "f": "女"})
    long["count"] = long["count"].astype("int64")
    long = long[long["age"] >= MIN_AGE]
    out = long.groupby(["county", "sex", "age"], as_index=False, sort=True)["count"].sum()
    unknown = set(out["county"]) - set(COUNTIES)
    if unknown:
        raise ValueError(f"無法辨識的縣市：{sorted(unknown)}")
    return out


_AGE_TAG = re.compile(r"^年齡\d+-\d+歲_(\d+-\d+)歲_(男|女)_.*千人$")
_AGE_TAG_TOP = re.compile(r"^年齡65歲以上_(男|女)_.*千人$")


def parse_dgbas_latest_year(xml_bytes: bytes) -> tuple[int, dict[tuple[str, str], float]]:
    """取最新一個「年平均」列，回傳 (西元年, {(sex, age_group): 千人})。"""
    root = ET.fromstring(xml_bytes)
    latest = None
    for rec in root:
        label = unicodedata.normalize("NFKC", rec[0].text or "")
        m = re.search(r"年平均\s*Ave\.,\s*(\d{4})", label)
        if m:
            latest = (int(m.group(1)), rec)
    if latest is None:
        raise ValueError("找不到年平均列")
    year, rec = latest
    values: dict[tuple[str, str], float] = {}
    for el in rec:
        m = _AGE_TAG.match(el.tag)
        if m:
            values[(m.group(2), m.group(1))] = float(el.text)
            continue
        m = _AGE_TAG_TOP.match(el.tag)
        if m:
            values[(m.group(1), "65+")] = float(el.text)
    return year, values


def build_labor_status(pop: bytes, emp: bytes, unemp: bytes) -> pd.DataFrame:
    """非勞動力 = 民間人口 - 就業 - 失業；以千人為單位計算分群占比。"""
    (y_p, p), (y_e, e), (y_u, u) = (parse_dgbas_latest_year(b) for b in (pop, emp, unemp))
    if not (y_p == y_e == y_u):
        raise ValueError(f"三張表的最新年度不一致：{y_p}, {y_e}, {y_u}")
    rows = []
    for key in sorted(p, key=lambda k: (k[0] != "男", int(k[1].rstrip("+").split("-")[0]))):
        sex, group = key
        nlf = p[key] - e[key] - u[key]
        if nlf < 0:
            raise ValueError(f"非勞動力為負：{key}")
        for status, v in zip(STATUSES, (e[key], u[key], nlf)):
            rows.append(
                {"sex": sex, "age_group": group, "status": status, "share": v / p[key], "year": y_p}
            )
    return pd.DataFrame(rows)


def _distinct(df: pd.DataFrame, cols: Iterable[str]) -> dict[str, list]:
    return {c: sorted(df[c].unique().tolist()) for c in cols}


def build_curated(raw_dir: Path, out_dir: Path, lock: dict[str, dict] | None = None) -> dict:
    """建立 data/curated 下四個檔案，回傳 meta。"""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joint = build_joint(read_odrp053(raw_dir / ODRP053_ZIP[0] / ODRP053_ZIP[1]))
    joint.to_parquet(out_dir / "joint_20plus.parquet", index=False)

    rows = json.loads((raw_dir / ODRP014_JSON[0] / ODRP014_JSON[1]).read_text(encoding="utf-8"))
    single = build_single_age(rows)
    single.to_parquet(out_dir / "single_age.parquet", index=False)

    xmls = {k: (raw_dir / d / f).read_bytes() for k, (d, f) in DGBAS.items()}
    labor = build_labor_status(xmls["pop"], xmls["emp"], xmls["unemp"])
    labor.to_parquet(out_dir / "labor_status.parquet", index=False)

    if lock is None:
        from ingest.sources import load_lock

        lock = load_lock()
    used = [ODRP053_ZIP[0], ODRP014_JSON[0], *(d for d, _ in DGBAS.values())]
    meta = {
        "total_20plus_population": int(joint["count"].sum()),
        "single_age_total_20plus": int(single["count"].sum()),
        "distinct": {
            "joint_20plus": _distinct(joint, JOINT_COLS),
            "single_age": _distinct(single, ["county", "sex"]),
            "labor_status": _distinct(labor, ["sex", "age_group", "status", "year"]),
        },
        "sources": {
            i: {k: lock[i].get(k) for k in ("sha256", "revision", "retrieved_at") if k in lock[i]}
            for i in used
            if i in lock
        },
    }
    text = json.dumps(meta, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    with (out_dir / "marginals_meta.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return meta
