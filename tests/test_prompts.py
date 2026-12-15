from pathlib import Path

import pytest
from jinja2 import UndefinedError

from llm.prompts import load_prompt


def _write(root: Path, file_id: str, front: str, body: str, newline: str = "\n") -> None:
    path = root / f"{file_id}.j2"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"---\n{front}\n---\n{body}"
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))


@pytest.fixture
def prompts_dir(tmp_path: Path) -> Path:
    _write(tmp_path, "shared/bg.system", "version: 2\nvariables: []", "共用背景\n")
    _write(
        tmp_path,
        "decision/event.system",
        "version: 1\nvariables: [persona]\nsystem_prefix: [shared/bg]",
        "人格：{{ persona }}\n",
    )
    _write(
        tmp_path,
        "decision/event.user",
        "version: 3\nvariables: [event, memory]",
        "事件：{{ event }}\n{% if memory %}\n記憶：{{ memory }}\n{% endif %}\n",
    )
    return tmp_path


def test_system_prefix_order_and_versions(prompts_dir):
    rp = load_prompt("decision/event", prompts_dir).render(persona="A", event="升息", memory=None)
    assert rp.system == ("共用背景", "人格：A")
    assert rp.user == "事件：升息"
    assert rp.versions == {"shared/bg.system": 2, "decision/event.system": 1, "decision/event.user": 3}


def test_ablation_switch(prompts_dir):
    prompt = load_prompt("decision/event", prompts_dir)
    assert "記憶：" in prompt.render(persona="A", event="升息", memory="上次虧損").user
    assert "記憶：" not in prompt.render(persona="A", event="升息", memory=None).user


def test_missing_and_unknown_variables(prompts_dir):
    prompt = load_prompt("decision/event", prompts_dir)
    with pytest.raises(UndefinedError):
        prompt.render(persona="A", event="升息")
    with pytest.raises(TypeError):
        prompt.render(persona="A", event="升息", memory=None, typo=1)


def test_hash_stable_and_sensitive(prompts_dir):
    prompt = load_prompt("decision/event", prompts_dir)
    a = prompt.render(persona="A", event="升息", memory=None)
    assert a.prompt_hash == prompt.render(persona="A", event="升息", memory=None).prompt_hash
    assert a.prompt_hash != prompt.render(persona="B", event="升息", memory=None).prompt_hash


def test_crlf_gives_same_hash(prompts_dir, tmp_path_factory):
    crlf_dir = tmp_path_factory.mktemp("crlf")
    for path in prompts_dir.rglob("*.j2"):
        target = crlf_dir / path.relative_to(prompts_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    kwargs = dict(persona="A", event="升息", memory="m")
    lf = load_prompt("decision/event", prompts_dir).render(**kwargs)
    crlf = load_prompt("decision/event", crlf_dir).render(**kwargs)
    assert crlf.prompt_hash == lf.prompt_hash


def test_declared_variables_must_match(tmp_path):
    _write(tmp_path, "bad/x.user", "version: 1\nvariables: [a]", "{{ a }} {{ b }}\n")
    with pytest.raises(ValueError, match="variables"):
        load_prompt("bad/x", tmp_path)


def test_missing_front_matter_or_files(tmp_path):
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "y.user.j2").write_text("沒有檔頭", encoding="utf-8")
    with pytest.raises(ValueError, match="front matter"):
        load_prompt("bad/y", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_prompt("nope/z", tmp_path)


def test_real_smoke_prompt_loads():
    rp = load_prompt("smoke/cache_probe").render(n=2)
    assert len(rp.system) == 2
    assert rp.system[0].startswith("你在協助進行一項角色扮演")
    assert "工程建議" in rp.system[1]
    assert "第 2 點" in rp.user
