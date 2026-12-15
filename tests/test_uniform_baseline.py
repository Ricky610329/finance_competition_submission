"""scripts/experiments/uniform_baseline.py：「每個選項都猜一樣」的基準和 real-vs-sim 總表同範圍。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("uniform_baseline", ROOT / "scripts" / "experiments" / "uniform_baseline.py")
ub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ub)


def test_same_scope_as_the_real_vs_sim_table_and_matches_the_saved_result() -> None:
    ids = ub.indicator_ids()
    errors = ub.uniform_errors(ids)
    assert len(ids) == 26 and len(errors) == 239  # 和總表的 26 個題組、239 個選項相同
    saved = json.loads(ub.OUT.read_text(encoding="utf-8"))
    assert saved["options"] == 239 and abs(saved["uniform_mae_pp"] - sum(errors) / len(errors)) < 0.01
