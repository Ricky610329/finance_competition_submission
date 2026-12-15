import json
from pathlib import Path

import pandas as pd
import pytest

from ingest import sources as S
from ingest.marginals import (
    COUNTIES,
    SEXES,
    STATUSES,
    build_joint,
    build_labor_status,
    build_single_age,
    joint_from_chunk,
)

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data" / "curated"


def _src(id_="x", type_="http") -> S.Source:
    return S.Source(
        id=id_, kind="marginal", type=type_, license="L", use="deliverable",
        approx_size_mb=1, url="https://example.invalid/a.csv",
    )  # fmt: skip


def _fake_http(content: bytes, calls: list):
    def fake(src, out_dir, session):
        calls.append(src.id)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "a.csv").write_bytes(content)
        return S._entry(
            src, sha256=S.hashlib.sha256(content).hexdigest(), size_bytes=len(content), file="a.csv"
        )

    return fake


def test_fetch_skips_when_lock_matches(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(S, "download_http", _fake_http(b"hello", calls))
    lock: dict = {}
    assert S.fetch_source(_src(), lock, tmp_path, session=object()) == "downloaded"
    assert S.fetch_source(_src(), lock, tmp_path, session=object()) == "verified"
    assert calls == ["x"]
    assert lock["x"]["size_bytes"] == 5


def test_fetch_mismatch_raises(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(S, "download_http", _fake_http(b"hello", calls))
    lock: dict = {}
    S.fetch_source(_src(), lock, tmp_path, session=object())
    (tmp_path / "x" / "a.csv").write_bytes(b"HELLO")
    with pytest.raises(S.VerificationError):
        S.fetch_source(_src(), lock, tmp_path, session=object())
    with pytest.raises(S.VerificationError):
        S.fetch_source(_src(), lock, tmp_path, verify_only=True)
    assert calls == ["x"]


def test_fetch_upstream_change_raises(tmp_path, monkeypatch):
    lock = {"x": {"sha256": "0" * 64, "size_bytes": 5, "file": "a.csv"}}
    monkeypatch.setattr(S, "download_http", _fake_http(b"hello", []))
    with pytest.raises(S.VerificationError):
        S.fetch_source(_src(), lock, tmp_path, session=object())


def test_verify_only_without_lock_is_missing(tmp_path):
    assert S.fetch_source(_src(), {}, tmp_path, verify_only=True) == "missing"


def test_lock_format(tmp_path):
    path = tmp_path / "lock.json"
    S.save_lock({"b": {"z": 1, "a": "中"}, "a": {}}, path)
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    assert "中" in raw.decode("utf-8")
    assert list(json.loads(raw)) == ["a", "b"]


def test_encode_url():
    assert S.encode_url("https://a.b/路徑/x.csv?q=中") == (
        "https://a.b/%E8%B7%AF%E5%BE%91/x.csv?q=%E4%B8%AD"
    )
    assert S.encode_url("https://a.b/x%20y") == "https://a.b/x%20y"


def test_registry_loads():
    srcs = S.load_sources()
    ids = [s.id for s in srcs]
    assert len(ids) == len(set(ids))
    assert {"twin2k500", "ris_odrp053_114", "ris_odrp014"} <= set(ids)
    assert all(s.origin for s in srcs)


def _chunk() -> pd.DataFrame:
    rows = [
        ("新北市板橋區", "男", "15~19歲", "未婚", "高中畢", "10"),
        ("新北市板橋區", "男", "20~24歲", "未婚", "高中畢", "7"),
        ("新北市中和區", "男", "20~24歲", "未婚", "高中畢", "3"),
        ("臺北市大安區", "女", "100歲以上", "喪偶_不同性別", "國小畢以下", "2"),
        ("連江縣東引鄉", "女", "95~99歲", "有偶_不同性別", "大畢", "1"),
    ]
    return pd.DataFrame(
        rows, columns=["site_id", "sex", "age", "marital_status", "edu", "population"]
    )


def test_joint_filters_age_and_preserves_sums():
    out = joint_from_chunk(_chunk())
    assert out["count"].sum() == 13
    assert "15-19" not in set(out["age5"])
    assert set(out["age5"]) == {"20-24", "100+", "95-99"}
    row = out[(out["county"] == "新北市") & (out["age5"] == "20-24")]
    assert row["count"].iloc[0] == 10  # 兩個行政區合併成縣市


def test_joint_across_chunks_and_whitelist():
    df = build_joint([_chunk(), _chunk()])
    assert df["count"].sum() == 26
    assert set(df["county"]) <= set(COUNTIES)
    assert set(df["sex"]) <= set(SEXES)
    bad = _chunk()
    bad.loc[1, "site_id"] = "火星市某區"
    with pytest.raises(ValueError):
        build_joint([bad])


def test_single_age_builder():
    row = {"site_id": "臺北市大安區", "village": "a"}
    for age in list(range(0, 100)) + ["100up"]:
        key = f"{age:03d}" if isinstance(age, int) else age
        row[f"people_age_{key}_m"] = "1"
        row[f"people_age_{key}_f"] = "2"
    out = build_single_age([row, {**row, "site_id": "臺北市士林區"}])
    assert out["age"].min() == 20 and out["age"].max() == 100
    assert len(out) == 81 * 2
    assert out["count"].sum() == 2 * 81 * 3


def _dgbas_xml(label_tag: str, values: dict[str, int]) -> bytes:
    cells = "".join(
        f"<年齡15-24歲_{g}歲_{s}_x_千人>{values[(s, g)]}</年齡15-24歲_{g}歲_{s}_x_千人>"
        for (s, g) in values
        if g != "65+"
    )
    cells += "".join(
        f"<年齡65歲以上_{s}_x_千人>{v}</年齡65歲以上_{s}_x_千人>"
        for (s, g), v in values.items()
        if g == "65+"
    )
    old = "<R><L>６７年平均 Ave., 1978</L><年齡15-24歲_15-19歲_男_x_千人>1</年齡15-24歲_15-19歲_男_x_千人></R>"
    new = f"<R><L>１１４年平均 Ave., 2025</L>{cells}</R>"
    tail = "<R><L>１ 月 Jan.</L></R>"
    return f"<D>{old}{new}{tail}</D>".replace("<L>", "<label>").replace("</L>", "</label>").encode()


def test_labor_status_shares():
    keys = [(s, g) for s in SEXES for g in ("15-19", "20-24", "65+")]
    pop = {k: 100 for k in keys}
    emp = {k: 50 for k in keys}
    unemp = {k: 5 for k in keys}
    # 解析器只取年平均列的最後一筆，tail 列沒有年平均字樣所以會被忽略
    df = build_labor_status(_dgbas_xml("pop", pop), _dgbas_xml("e", emp), _dgbas_xml("u", unemp))
    assert set(df["status"]) == set(STATUSES)
    assert (df["year"] == 2025).all()
    sums = df.groupby(["sex", "age_group"])["share"].sum()
    assert sums.round(9).eq(1).all()
    nlf = df[(df["status"] == "非勞動力")]["share"]
    assert nlf.round(6).eq(0.45).all()


def test_labor_status_rejects_negative_nlf():
    keys = [(s, "15-19") for s in SEXES]
    with pytest.raises(ValueError):
        build_labor_status(
            _dgbas_xml("p", {k: 10 for k in keys}),
            _dgbas_xml("e", {k: 9 for k in keys}),
            _dgbas_xml("u", {k: 5 for k in keys}),
        )


@pytest.mark.skipif(not (CURATED / "joint_20plus.parquet").exists(), reason="no curated data")
def test_real_curated_files():
    joint = pd.read_parquet(CURATED / "joint_20plus.parquet")
    single = pd.read_parquet(CURATED / "single_age.parquet")
    labor = pd.read_parquet(CURATED / "labor_status.parquet")
    assert joint["county"].nunique() == 22
    assert set(joint["sex"]) == set(SEXES)
    total = int(joint["count"].sum())
    print("total 20+ population:", total)
    assert 19.5e6 * 0.95 <= total <= 20.5e6 * 1.05
    assert single["age"].min() == 20 and single["age"].max() == 100
    assert abs(int(single["count"].sum()) - total) / total < 0.05
    assert labor.groupby(["sex", "age_group"])["share"].sum().round(9).eq(1).all()
