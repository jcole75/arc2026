"""Behavior tests for the frozen mutation-watchdog ``run_stage``.

These tests intentionally load the exact prepared evaluator used by the
watchdog pilot.  The model runner and the training verifier are replaced with
small fakes, but literal-tool parsing, replay, candidate detection, session
resume bookkeeping, and the step counters all execute from the frozen bundle.
No ARC labels or test inputs are used.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest


FROZEN_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_rescue_mutation_watchdog_halfbudget_random15_20260910_prepared/bundle"
)
FROZEN_EVALUATOR = FROZEN_BUNDLE / "scripts/eval_opencode_precommit_reconcile_arc2.py"


if not FROZEN_EVALUATOR.is_file():
    pytest.skip("the frozen watchdog bundle is not mounted", allow_module_level=True)


def _load_frozen_evaluator() -> Any:
    """Import the prepared evaluator with its own bundle modules first."""
    for path in (FROZEN_BUNDLE, FROZEN_BUNDLE / "scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location(
        "frozen_rlm27_watchdog_evaluator",
        FROZEN_EVALUATOR,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _args() -> SimpleNamespace:
    """Minimal runner namespace accepted by the frozen ``run_stage``."""
    return SimpleNamespace(
        stage_timeout=30.0,
        max_agent_steps=0,
        max_unmodified_solver_steps=0,
        raw_tool_recovery_rounds=4,
        atomic_commit_tool=False,
        native_mutation_auto_verify=False,
        rlm_training_context=False,
        native_compaction_continue=False,
        rlm_native_repl_tool=False,
        autonomous_artifact_contract=False,
        early_runnable_hypothesis=False,
        opencode_sandbox=False,
        sandbox_network_mode="isolated",
        bwrap_bin="/usr/bin/bwrap",
        base_url="http://127.0.0.1:1",
        model_id="synthetic-watchdog-model",
        opencode_bin="opencode",
        opencode_variant="xhigh",
        proot_bin="/usr/bin/proot",
        proot_lib_dir=None,
        proot_allow_bash=False,
        proot_native_tools_verified=False,
        sandbox_python_bin=None,
        sandbox_python_prefix=None,
        context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
    )


def _seed_workspace(module: Any, root: Path) -> dict[str, Any]:
    root.mkdir(parents=True)
    (root / ".sandbox").mkdir()
    (root / "solver.py").write_text(
        "def transform(grid):\n    raise NotImplementedError\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("synthetic training-only fixture\n", encoding="utf-8")
    (root / "arc_data.json").write_text(
        json.dumps({"train": [], "test": []}), encoding="utf-8"
    )
    (root / "tests.py").write_text(
        "print('TRAINING_ONLY_VERIFICATION=true')\n", encoding="utf-8"
    )
    (root / "opencode.json").write_text("{}\n", encoding="utf-8")
    return module.create_host_fixture(root)


def _event_and_stderr(scratch: Path, index: int) -> tuple[Path, Path]:
    event = scratch / ".sandbox" / f"fake-{index}.events.jsonl"
    stderr = scratch / ".sandbox" / f"fake-{index}.stderr.log"
    event.write_text(
        json.dumps({"sessionID": "synthetic-same-session"}) + "\n",
        encoding="utf-8",
    )
    stderr.write_text("synthetic runner\n", encoding="utf-8")
    return event, stderr


def _model_result(event: Path, stderr: Path, *, steps: int, stop_reason: str | None) -> dict[str, Any]:
    return {
        "backend": "synthetic",
        "returncode": 0,
        "timed_out": False,
        "stop_reason": stop_reason,
        "usage": {"steps": steps, "input_tokens": 11, "output_tokens": 7},
        "event_log": str(event),
        "stderr_log": str(stderr),
    }


_LITERAL_WRITE = """<tool_call>
<function=write>
<parameter=filePath>solver.py</parameter>
<parameter=content>def transform(grid):
    return [[1]]
</parameter>
</function>
</tool_call>"""

_LITERAL_READ = """<tool_call>
<function=read>
<parameter=filePath>solver.py</parameter>
</function>
</tool_call>"""


def test_literal_step_cap_replays_and_captures_first_candidate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A literal write in the capped response is captured before a new model turn."""
    module = _load_frozen_evaluator()
    scratch = tmp_path / "literal-candidate"
    host_fixture = _seed_workspace(module, scratch)
    args = _args()
    calls: list[dict[str, Any]] = []
    captured: list[bytes] = []

    def fake_run_opencode_agent(scratch_dir: Path, **kwargs: Any) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
        calls.append(kwargs)
        event, stderr = _event_and_stderr(Path(scratch_dir), len(calls))
        return _model_result(event, stderr, steps=2, stop_reason="step_cap"), _LITERAL_WRITE, []

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_opencode_agent)
    monkeypatch.setattr(
        module,
        "_run_solver_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[1] if len(args) > 1 else [],
            0,
            stdout="TRAINING_ONLY_VERIFICATION=true\n",
            stderr="",
        ),
    )

    result = module.run_stage(
        scratch,
        name="literal-candidate",
        prompt="synthetic prompt",
        session_id=None,
        stop_path=None,
        args=args,
        host_fixture=host_fixture,
        max_agent_steps_override=2,
        max_unmodified_solver_steps_override=0,
        source_snapshot_sink=lambda source, event: captured.append(bytes(source)),
        stop_after_first_nonstub=True,
    )

    model_result = result["model_result"]
    assert len(calls) == 1, "literal replay must avoid an ordinary fallback model turn"
    assert calls[0]["max_steps"] == 2
    assert result["session_id"] == "synthetic-same-session"
    assert model_result["stop_reason"] == "literal_replay_first_candidate"
    assert model_result["literal_tool_replays"] == 1
    assert model_result["segments"] == 1
    assert model_result["first_candidate_stop"]["captured"] is True
    assert model_result["first_candidate_stop"]["training_passed"] is True
    # The frozen literal parser intentionally strips whitespace adjacent to
    # the closing parameter tag, so the replayed file has no final newline.
    expected = b"def transform(grid):\n    return [[1]]"
    assert (scratch / "solver.py").read_bytes() == expected
    assert captured == [expected]


def test_mutation_resets_unmodified_counter_but_keeps_two_step_agent_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A solver mutation clears only the no-write bound; the total cap remains two steps."""
    module = _load_frozen_evaluator()
    scratch = tmp_path / "mutation-reset"
    _seed_workspace(module, scratch)
    args = _args()
    calls: list[dict[str, Any]] = []

    def fake_run_opencode_agent(scratch_dir: Path, **kwargs: Any) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
        calls.append(kwargs)
        event, stderr = _event_and_stderr(Path(scratch_dir), len(calls))
        if len(calls) == 1:
            # A mutation that is still a stub: this should reset the
            # unmodified-solver watchdog without becoming a candidate.
            (Path(scratch_dir) / "solver.py").write_text(
                "def transform(grid):\n    # model touched the file\n    raise NotImplementedError\n",
                encoding="utf-8",
            )
            return _model_result(event, stderr, steps=1, stop_reason=None), _LITERAL_READ, []
        return _model_result(event, stderr, steps=1, stop_reason="step_cap"), "", []

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_opencode_agent)
    result = module.run_stage(
        scratch,
        name="mutation-reset",
        prompt="synthetic prompt",
        session_id="synthetic-same-session",
        stop_path=None,
        args=args,
        max_agent_steps_override=2,
        max_unmodified_solver_steps_override=1,
    )

    assert len(calls) == 2
    assert [call["max_steps"] for call in calls] == [2, 1]
    assert calls[0]["max_unmodified_steps"] == 1
    assert calls[1]["max_unmodified_steps"] is None
    assert result["model_result"]["segments"] == 2
    assert result["model_result"]["usage"]["steps"] == 2
