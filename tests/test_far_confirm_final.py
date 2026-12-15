"""2022 測試期保護：舊腳本沒有 --confirm-final 就要在載入資料前拒絕（離線，不碰真實資料）。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import far_events as fe  # noqa: E402
import far_horizon as fh  # noqa: E402
import far_models as fm  # noqa: E402
import far_next as fn  # noqa: E402


def _boom(*_a, **_k):
    raise AssertionError("拒絕應該發生在載入資料之前")


def _block_data(monkeypatch, *modules):
    """資料入口一律改成會丟錯：若有人先載入資料，測試會失敗。"""
    import pandas as pd

    monkeypatch.setattr(pd, "read_parquet", _boom)
    for mod in modules:
        for name in ("load_panel", "load_ctx"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, _boom)
    monkeypatch.setattr(fm.fp, "load_raw", _boom)


def _run(monkeypatch, mod, name, *argv):
    monkeypatch.setattr(sys, "argv", [name, *argv])
    return mod.main()


@pytest.mark.parametrize("argv", [(), ("--quick",)])
def test_models_refuses_without_confirm_final(monkeypatch, argv):
    _block_data(monkeypatch, fm)
    with pytest.raises(SystemExit) as e:
        _run(monkeypatch, fm, "far_models.py", *argv)
    assert e.value.code == 2


@pytest.mark.parametrize("argv", [(), ("--quick",)])
def test_events_refuses_without_confirm_final(monkeypatch, argv):
    _block_data(monkeypatch, fe)
    with pytest.raises(SystemExit) as e:
        _run(monkeypatch, fe, "far_events.py", *argv)
    assert e.value.code == 2


def test_horizon_refuses_full_run_without_confirm_final(monkeypatch):
    _block_data(monkeypatch, fh)
    with pytest.raises(SystemExit) as e:
        _run(monkeypatch, fh, "far_horizon.py")
    assert e.value.code == 2


def test_horizon_quick_does_not_need_confirm_final(monkeypatch):
    """--quick 評估驗證期，不需要旗標：會走到載入資料（這裡被攔下）。"""
    _block_data(monkeypatch, fh)
    with pytest.raises(AssertionError, match="載入資料"):
        _run(monkeypatch, fh, "far_horizon.py", "--quick")


def test_next_test_stage_refuses_without_confirm_final(monkeypatch):
    _block_data(monkeypatch, fn)
    monkeypatch.setattr(fn, "LOCKED", {"p1": {"N": 1}})  # 即使 LOCKED 已填，也要旗標
    with pytest.raises(SystemExit) as e:
        _run(monkeypatch, fn, "far_next.py", "--stage", "test")
    assert e.value.code == 2


def test_next_val_stage_does_not_need_confirm_final(monkeypatch):
    _block_data(monkeypatch, fn)
    with pytest.raises(AssertionError, match="載入資料"):
        _run(monkeypatch, fn, "far_next.py", "--stage", "val")


@pytest.mark.parametrize("stage", ["final", "all"])
def test_seq_final_refuses_without_confirm_final(monkeypatch, stage):
    pytest.importorskip("torch")
    import far_seq as fs

    _block_data(monkeypatch, fs)
    with pytest.raises(SystemExit) as e:
        _run(monkeypatch, fs, "far_seq.py", "--stage", stage)
    assert e.value.code == 2


def test_seq_tune_does_not_need_confirm_final(monkeypatch):
    pytest.importorskip("torch")
    import far_seq as fs

    _block_data(monkeypatch, fs)
    with pytest.raises(AssertionError, match="載入資料"):
        _run(monkeypatch, fs, "far_seq.py", "--stage", "tune", "--device", "cpu")
