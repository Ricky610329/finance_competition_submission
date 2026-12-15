"""資料來源登錄表、下載與 lock 檔驗證。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
SOURCES_PATH = ROOT / "configs" / "sources.yaml"
LOCK_PATH = ROOT / "configs" / "sources.lock.json"
RAW_DIR = ROOT / "data" / "raw"

LARGE_MB = 500
TIMEOUT = 120
CHUNK = 1 << 20


class VerificationError(RuntimeError):
    """本機檔案與 lock 記錄不符。"""


@dataclass(frozen=True)
class Source:
    id: str
    kind: str
    type: str
    license: str
    use: str
    approx_size_mb: float
    notes: str = ""
    repo: str = ""
    url: str = ""

    @property
    def origin(self) -> str:
        return self.repo or self.url


def load_sources(path: Path = SOURCES_PATH) -> list[Source]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [Source(**item) for item in data["sources"]]


def load_lock(path: Path = LOCK_PATH) -> dict[str, dict]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_lock(lock: dict[str, dict], path: Path = LOCK_PATH) -> None:
    text = json.dumps(lock, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def encode_url(url: str) -> str:
    """只對非 ASCII 與空白字元做 percent-encode，已編碼的 % 保留。"""
    p = urlsplit(url)
    return urlunsplit(
        (p.scheme, p.netloc, quote(p.path, safe="/%"), quote(p.query, safe="=&%"), "")
    )


def make_session() -> requests.Session:
    retry = Retry(total=5, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _target_name(src: Source) -> str:
    if src.type == "ris_api":
        return f"{src.id}.json"
    return Path(urlsplit(src.url).path).name


def _entry(src: Source, **extra: object) -> dict:
    return {"url_or_repo": src.origin, "retrieved_at": date.today().isoformat(), **extra}


def download_http(src: Source, out_dir: Path, session: requests.Session) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / _target_name(src)
    tmp = target.with_suffix(target.suffix + ".part")
    h = hashlib.sha256()
    size = 0
    with session.get(encode_url(src.url), stream=True, timeout=TIMEOUT) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
                h.update(chunk)
                size += len(chunk)
    tmp.replace(target)
    return _entry(src, sha256=h.hexdigest(), size_bytes=size, file=target.name)


def download_ris_api(src: Source, out_dir: Path, session: requests.Session) -> dict:
    """依序抓取所有分頁並合併成單一 JSON（鍵排序，輸出可重現）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    page, total = 1, 1
    while page <= total:
        r = session.get(encode_url(f"{src.url}?PAGE={page}"), timeout=TIMEOUT)
        r.raise_for_status()
        body = r.json()
        total = int(body["totalPage"])
        rows.extend(body["responseData"])
        page += 1
    target = out_dir / _target_name(src)
    text = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    with target.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return _entry(
        src, sha256=file_sha256(target), size_bytes=target.stat().st_size, file=target.name
    )


def download_hf(src: Source, out_dir: Path, revision: str | None = None) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    out_dir.mkdir(parents=True, exist_ok=True)
    sha = HfApi().dataset_info(src.repo, revision=revision).sha
    snapshot_download(
        repo_id=src.repo, repo_type="dataset", revision=revision or sha, local_dir=out_dir
    )
    return _entry(src, revision=sha, size_bytes=_hf_size(out_dir))


def _hf_size(out_dir: Path) -> int:
    return sum(
        p.stat().st_size
        for p in out_dir.rglob("*")
        if p.is_file() and ".cache" not in p.relative_to(out_dir).parts
    )


def verify_local(src: Source, entry: dict, out_dir: Path) -> str | None:
    """回傳錯誤訊息；None 代表本機狀態與 lock 相符。"""
    if not out_dir.exists():
        return "本機檔案不存在"
    if src.type == "hf":
        if _hf_size(out_dir) != entry["size_bytes"]:
            return "本機檔案總大小與 lock 不符"
        return None
    target = out_dir / entry.get("file", _target_name(src))
    if not target.exists():
        return f"缺少檔案 {target.name}"
    if target.stat().st_size != entry["size_bytes"]:
        return f"大小不符：{target.stat().st_size} != {entry['size_bytes']}"
    if file_sha256(target) != entry["sha256"]:
        return "sha256 不符"
    return None


def fetch_source(
    src: Source,
    lock: dict[str, dict],
    raw_dir: Path = RAW_DIR,
    *,
    verify_only: bool = False,
    session: requests.Session | None = None,
) -> str:
    """下載單一來源並更新 lock，回傳 'verified'、'downloaded' 或 'missing'。

    lock 已有記錄且本機相符就略過；本機存在但與 lock 不符時拋出
    VerificationError，不會悄悄覆蓋。
    """
    out_dir = raw_dir / src.id
    entry = lock.get(src.id)
    if entry is not None:
        error = verify_local(src, entry, out_dir)
        if error is None:
            return "verified"
        if verify_only:
            raise VerificationError(f"{src.id}: {error}")
        if out_dir.exists() and any(out_dir.iterdir()) and src.type != "hf":
            raise VerificationError(f"{src.id}: {error}（刪除 {out_dir} 後再重跑以重新下載）")
    elif verify_only:
        return "missing"

    session = session or make_session()
    revision = entry.get("revision") if entry else None
    if src.type == "hf":
        new = download_hf(src, out_dir, revision)
    elif src.type == "http":
        new = download_http(src, out_dir, session)
    elif src.type == "ris_api":
        new = download_ris_api(src, out_dir, session)
    else:
        raise ValueError(f"未知的來源類型：{src.type}")
    if entry and "sha256" in entry and new["sha256"] != entry["sha256"]:
        raise VerificationError(f"{src.id}: 重新下載的 sha256 與 lock 不同（上游資料可能已更新）")
    lock[src.id] = new
    return "downloaded"
