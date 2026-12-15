"""載入並渲染 prompts/ 底下的 Jinja2 模板。

每個 prompt 由 `<id>.system.j2`（固定、可快取）與 `<id>.user.j2`（每次變動）組成，兩者至少要有一個。
檔頭是 YAML front matter：version（必填）、description、variables、system_prefix（只限 system 檔）。
規則細節見 prompts/README.md。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, StrictUndefined, meta

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
_ENV = Environment(undefined=StrictUndefined, autoescape=False, trim_blocks=True, lstrip_blocks=True)


@lru_cache(maxsize=None)
def _compiled(source: str):
    """同一份模板原文只編譯一次（大量人格逐一渲染時，重複編譯佔掉大部分時間）。"""
    return _ENV.from_string(source)


@dataclass(frozen=True)
class Template:
    id: str  # 相對 prompts/ 的路徑，不含 .j2，例如 "smoke/cache_probe.system"
    version: int
    description: str
    variables: frozenset[str]
    system_prefix: tuple[str, ...]
    source: str

    def render(self, variables: Mapping[str, Any]) -> str:
        return _compiled(self.source).render(variables).strip()


@dataclass(frozen=True)
class RenderedPrompt:
    id: str
    system: tuple[str, ...]  # system_prefix 各段在前，本身的 system 在最後；可直接傳給 complete()
    user: str
    versions: Mapping[str, int]
    prompt_hash: str


@dataclass(frozen=True)
class Prompt:
    id: str
    system: tuple[Template, ...]
    user: Template | None

    @property
    def templates(self) -> tuple[Template, ...]:
        return self.system + ((self.user,) if self.user else ())

    @property
    def variables(self) -> frozenset[str]:
        return frozenset().union(*(t.variables for t in self.templates))

    def render(self, **variables: Any) -> RenderedPrompt:
        unknown = set(variables) - self.variables
        if unknown:
            raise TypeError(f"{self.id} 沒有宣告這些變數：{sorted(unknown)}")
        system = tuple(text for t in self.system if (text := t.render(variables)))
        user = self.user.render(variables) if self.user else ""
        versions = {t.id: t.version for t in self.templates}
        payload = json.dumps(
            {"id": self.id, "versions": versions, "system": system, "user": user},
            ensure_ascii=False,
            sort_keys=True,
        )
        return RenderedPrompt(
            id=self.id,
            system=system,
            user=user,
            versions=versions,
            prompt_hash=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        )


def _read_template(file_id: str, prompts_dir: Path) -> Template:
    path = prompts_dir / f"{file_id}.j2"
    # 統一成 LF：Windows checkout 的 CRLF 會讓 hash 與快取前綴跟其他機器不一樣
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = _FRONT_MATTER.match(text)
    if not match:
        raise ValueError(f"{path} 缺少 YAML front matter")
    front = yaml.safe_load(match.group(1)) or {}
    source = text[match.end() :]

    version = front.get("version")
    if not isinstance(version, int):
        raise ValueError(f"{path} 的 version 必須是整數")
    declared = frozenset(front.get("variables") or ())
    used = frozenset(meta.find_undeclared_variables(_ENV.parse(source)))
    if declared != used:
        raise ValueError(f"{path} 的 variables 宣告 {sorted(declared)}，模板實際使用 {sorted(used)}")
    system_prefix = tuple(front.get("system_prefix") or ())
    if system_prefix and not file_id.endswith(".system"):
        raise ValueError(f"{path}：system_prefix 只能寫在 .system.j2")
    return Template(
        id=file_id,
        version=version,
        description=front.get("description", ""),
        variables=declared,
        system_prefix=system_prefix,
        source=source,
    )


def load_prompt(prompt_id: str, prompts_dir: Path = PROMPTS_DIR) -> Prompt:
    """載入 prompts/<prompt_id>.system.j2 與 .user.j2（例如 "smoke/cache_probe"）。"""
    has_system = (prompts_dir / f"{prompt_id}.system.j2").exists()
    has_user = (prompts_dir / f"{prompt_id}.user.j2").exists()
    if not (has_system or has_user):
        raise FileNotFoundError(f"找不到 {prompts_dir / prompt_id}.system.j2 或 .user.j2")

    system: list[Template] = []
    if has_system:
        own = _read_template(f"{prompt_id}.system", prompts_dir)
        for prefix_id in own.system_prefix:
            prefix = _read_template(f"{prefix_id}.system", prompts_dir)
            if prefix.system_prefix:
                raise ValueError(f"{prefix.id} 不能再有 system_prefix（不支援巢狀）")
            system.append(prefix)
        system.append(own)
    user = _read_template(f"{prompt_id}.user", prompts_dir) if has_user else None
    return Prompt(id=prompt_id, system=tuple(system), user=user)
