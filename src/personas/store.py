"""凍結與載入人格集：每次實驗都讀同一份，並以 sha256 確認沒有被改動。

data/personas/<set_id>/
  personas.jsonl   一行一位人格，依 persona_id 排序，LF 換行
  manifest.json    抽樣設定、來源 lock 的 hash、git commit、personas.jsonl 的 sha256
  validation.json  validate_personas() 的報告
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
PERSONAS_DIR = ROOT / "data" / "personas"
CONFIG_PATH = ROOT / "configs" / "persona_set.yaml"


class PersonaSetError(RuntimeError):
    pass


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dump_jsonl(records: list[dict[str, Any]]) -> str:
    rows = sorted(records, key=lambda r: r["persona_id"])
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def freeze(
    set_id: str,
    records: list[dict[str, Any]],
    *,
    manifest: dict[str, Any],
    validation: dict[str, Any],
    base_dir: Path = PERSONAS_DIR,
    overwrite: bool = False,
) -> Path:
    """寫出凍結的人格集；驗證沒過或目錄已存在（且未指定 overwrite）時拒絕。"""
    if not validation.get("passed"):
        raise PersonaSetError(f"{set_id} 驗證未通過，不能凍結：{validation}")
    out = base_dir / set_id
    if out.exists() and not overwrite:
        raise PersonaSetError(f"{out} 已存在；人格集凍結後不應覆寫")
    out.mkdir(parents=True, exist_ok=True)
    text = _dump_jsonl(records)
    (out / "personas.jsonl").write_text(text, encoding="utf-8", newline="\n")
    _write_json(out / "validation.json", validation)
    _write_json(
        out / "manifest.json",
        {**manifest, "set_id": set_id, "n": len(records), "git_commit": _git_commit(), "personas_sha256": _sha256(text)},
    )
    return out


def active_set_id(config_path: Path = CONFIG_PATH) -> str:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))["active"]


def load_persona_set(set_id: str | None = None, base_dir: Path = PERSONAS_DIR) -> list[dict[str, Any]]:
    """載入人格集並驗證 sha256；未指定 set_id 時讀 configs/persona_set.yaml 的 active。"""
    set_id = set_id or active_set_id()
    folder = base_dir / set_id
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    # Windows checkout 可能把 LF 換成 CRLF，先正規化再算 hash
    text = (folder / "personas.jsonl").read_text(encoding="utf-8").replace("\r\n", "\n")
    if _sha256(text) != manifest["personas_sha256"]:
        raise PersonaSetError(f"{set_id} 的 personas.jsonl 與 manifest 的 sha256 不符，人格集被改動過")
    return [json.loads(line) for line in text.splitlines() if line]
