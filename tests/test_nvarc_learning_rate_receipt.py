from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_nvarc_notebook_local import _effective_learning_rate


def test_modern_receipt_uses_solver_training_args(monkeypatch):
    monkeypatch.setenv("NVARC_LEARNING_RATE", "2e-5")
    solver = SimpleNamespace(make_train_args=lambda: {"learning_rate": 5e-5})
    assert _effective_learning_rate(solver, True) == ("5e-05", "solver.make_train_args")


def test_legacy_receipt_uses_environment(monkeypatch):
    monkeypatch.setenv("NVARC_LEARNING_RATE", "2e-5")
    assert _effective_learning_rate(None, False) == ("2e-5", "legacy_environment")
