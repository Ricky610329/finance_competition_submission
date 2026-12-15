"""研究圖表（scripts/paper_figures.py）離線重現測試（不呼叫 API）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper_figures as pf  # noqa: E402

COMMITTED = ROOT / "figures"
FIGS = [
    "fig1_system_agents",
    "fig2_survey_items",
    "fig3_change_scatter",
    "fig4_disposition",
    "fig5_info_ladder",
    "fig6_dose_response",
    "figB1_equivalent_n",
    "figB2_knobs",
    "figC1_pnl",
    "figD1_recommended",
]


def test_regenerated_numbers_match_committed_data(tmp_path, monkeypatch):
    png_out = tmp_path / "png"
    monkeypatch.setattr(pf, "OUT", tmp_path)
    monkeypatch.setattr(pf, "DATA", {})
    assert pf.main(["--png-dir", str(png_out), "--dpi", "100"]) == 0
    for name in FIGS:
        assert (tmp_path / f"{name}.svg").is_file(), name
        assert (png_out / f"{name}.png").is_file(), name
        assert (COMMITTED / f"{name}.svg").is_file(), f"{name}.svg 未進版控"
    fresh = json.loads((tmp_path / "data.json").read_text(encoding="utf-8"))
    committed = json.loads((COMMITTED / "data.json").read_text(encoding="utf-8"))
    assert fresh == committed, "圖的數字與已提交 data.json 不符，請重跑 scripts/paper_figures.py"

    c1_svg = (COMMITTED / "figC1_pnl.svg").read_text(encoding="utf-8").lower()
    for legacy_hex in ("#2563eb", "#7c3aed", "#be185d"):
        assert legacy_hex not in c1_svg, f"figC1_pnl.svg 仍殘留舊配色 {legacy_hex}"
    fig5_svg = (COMMITTED / "fig5_info_ladder.svg").read_text(encoding="utf-8")
    assert "簡單規則" not in fig5_svg


def test_claim_lookup_rejects_unknown_or_wrong_value():
    with pytest.raises(SystemExit):
        pf.claim_value("nonexistent-claim", "1")
    with pytest.raises(SystemExit):
        pf.claim_value("numeric-checks-g2b-p1", "999")
