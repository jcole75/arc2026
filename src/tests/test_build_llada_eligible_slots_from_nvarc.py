from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def load_module() -> ModuleType:
    path = Path(__file__).parents[2] / "scripts/build_llada_eligible_slots_from_nvarc.py"
    spec = importlib.util.spec_from_file_location("build_llada_eligible_slots", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def details(reason: str, keep: bool) -> dict:
    return {"reason": reason, "keep": keep}


def test_builds_only_hard_missing_slots() -> None:
    challenges = {
        "a": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}, {"input": [[4]]}],
        }
    }
    report = {
        "slots": {
            "a": [
                {
                    "attempt_1": details("placeholder", False),
                    "attempt_2": details("low_occurrence", False),
                },
                {
                    "attempt_1": details("kept", True),
                    "attempt_2": details("copy_input", False),
                },
            ]
        }
    }

    assert MODULE.build_eligible_slots(report, challenges) == {
        "a": [
            {"attempt_1": True, "attempt_2": False},
            {"attempt_1": False, "attempt_2": True},
        ]
    }


def test_rejects_challenge_test_labels() -> None:
    challenges = {"a": {"train": [], "test": [{"input": [[1]], "output": [[2]]}]}}
    report = {
        "slots": {
            "a": [
                {
                    "attempt_1": details("placeholder", False),
                    "attempt_2": details("placeholder", False),
                }
            ]
        }
    }
    with pytest.raises(ValueError, match="test label"):
        MODULE.build_eligible_slots(report, challenges)
