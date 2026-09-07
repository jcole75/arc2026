from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def load_module() -> ModuleType:
    path = (
        Path(__file__).parents[2]
        / "scripts"
        / "audit_qwen38_opencode_stateful_reveal_gate_v1.py"
    )
    spec = importlib.util.spec_from_file_location(
        "audit_qwen38_opencode_stateful_reveal_gate_v1", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def test_intentional_step_cap_is_a_successful_model_stage() -> None:
    assert MODULE.model_stage_succeeded(
        {
            "returncode": -15,
            "events": 63,
            "stopped_after_step_cap": True,
            "stop_reason": "step_cap",
            "timed_out": False,
        }
    )


def test_timeout_is_not_a_successful_model_stage() -> None:
    assert not MODULE.model_stage_succeeded(
        {
            "returncode": -1,
            "events": 63,
            "stopped_after_step_cap": True,
            "stop_reason": "step_cap",
            "timed_out": True,
        }
    )


def test_zero_events_are_not_a_successful_model_stage() -> None:
    assert not MODULE.model_stage_succeeded(
        {
            "returncode": 0,
            "events": 0,
            "timed_out": False,
        }
    )
