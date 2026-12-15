"""人格之上的可開關資料層（特質、記憶、近況）：凍結成 data/layers/<persona_set>/<layer_id>/，以 sha256 驗證。

每一層都由 LLM 依凍結的人格生成，人格資料本身不動。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LAYERS_DIR = ROOT / "data" / "layers"


class LayerError(RuntimeError):
    pass


def _dump(records: dict[str, Any]) -> str:
    return "".join(json.dumps({"persona_id": pid, **rec}, ensure_ascii=False, sort_keys=True) + "\n" for pid, rec in sorted(records.items()))


def freeze_layer(persona_set: str, layer_id: str, records: dict[str, Any], manifest: dict[str, Any],
                 base_dir: Path = LAYERS_DIR, overwrite: bool = False) -> Path:
    out = base_dir / persona_set / layer_id
    if out.exists() and not overwrite:
        raise LayerError(f"{out} 已存在；資料層凍結後不應覆寫")
    out.mkdir(parents=True, exist_ok=True)
    text = _dump(records)
    (out / "records.jsonl").write_text(text, encoding="utf-8", newline="\n")
    meta = {**manifest, "persona_set": persona_set, "layer_id": layer_id, "n": len(records),
            "records_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return out


def load_layer(persona_set: str, layer_id: str, base_dir: Path = LAYERS_DIR) -> dict[str, dict[str, Any]]:
    folder = base_dir / persona_set / layer_id
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    text = (folder / "records.jsonl").read_text(encoding="utf-8").replace("\r\n", "\n")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != manifest["records_sha256"]:
        raise LayerError(f"{persona_set}/{layer_id} 的內容與 manifest 不符")
    records = {}
    for line in text.splitlines():
        if line:
            row = json.loads(line)
            records[row.pop("persona_id")] = row
    return records
