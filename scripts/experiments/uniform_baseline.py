"""「每個選項都猜一樣的比例」的誤差：給 26 組題目的平均絕對誤差一個最低基準（不呼叫 API）。

用法：
    uv run python scripts/experiments/uniform_baseline.py     # → docs/experiments/uniform_baseline.json

範圍和 docs/real-vs-sim/README.md 的總表相同：該表列出的題組、每題的主要題目、全體受訪者、
只在實際提供給受訪者的選項上比較（真實分布排除其他選項後重新正規化，同 survey.evaluate._offered）。
AI 的對照數字（6.4 個百分點，239 個選項）來自同一張表。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from survey.evaluate import _offered  # noqa: E402
from survey.indicators import load_indicator  # noqa: E402

README = ROOT / "docs" / "real-vs-sim" / "README.md"
SURVEY_BASELINES = ROOT / "docs" / "experiments" / "survey_baselines.json"
OUT = ROOT / "docs" / "experiments" / "uniform_baseline.json"


def indicator_ids(readme: Path = README) -> list[str]:
    if readme.exists():
        return sorted(set(re.findall(r"\]\(#([a-z0-9_]+)\)", readme.read_text(encoding="utf-8"))))
    payload = json.loads(SURVEY_BASELINES.read_text(encoding="utf-8"))
    return sorted({item["id"] for item in payload["items"]})


def uniform_errors(ids: list[str]) -> list[float]:
    """每個選項 |1/k − 真實比例|（百分點），主要題目、全體受訪者。"""
    errors: list[float] = []
    for i in ids:
        ind = load_indicator(i)
        for q in ind.questions:
            if not q.primary:
                continue
            totals = [v for (qk, gt, _g), v in ind.targets.items() if qk == q.key and gt == "total"]
            if not totals:
                continue
            real = _offered(totals[0], q.ask_options)
            k = len(q.ask_options)
            errors += [abs(100.0 / k - real[o]) for o in q.ask_options]
    return errors


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ids = indicator_ids()
    errors = uniform_errors(ids)
    out = {"indicators": len(ids), "options": len(errors), "uniform_mae_pp": round(sum(errors) / len(errors), 2),
           "note": "每個選項都猜 1/k 的平均絕對誤差（百分點）；範圍同 docs/real-vs-sim/README.md 的總表"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{out['indicators']} 個題組、{out['options']} 個選項：每個選項都猜一樣時平均差 {out['uniform_mae_pp']} 個百分點 → {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
