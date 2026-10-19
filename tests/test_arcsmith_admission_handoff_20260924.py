"""Exercise the notebook's actual handoff, runner admission, and merge on CPU."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import create_readable_opencode_l4_notebooks_20260922 as builder


@pytest.fixture
def embedded(monkeypatch):
    notebook, _ = builder.readable_notebook("ensemble")
    sources = [builder.source(c) for c in notebook["cells"]]

    def module_source(suffix):
        return next(s.split("\n", 1)[1] for s in sources
                    if s.startswith("%%writefile ") and s.splitlines()[0].endswith(suffix))

    helper = ModuleType("src.modules.nvarc_opencode_ensemble")
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    exec(compile(module_source("/nvarc_opencode_ensemble.py"), "inline-helper", "exec"), helper.__dict__)
    runner = ast.parse(module_source("/run_nvarc_opencode_fallback.py"))
    runtime = ast.parse(sources[-1])
    scope = dict(helper.__dict__, Path=Path, json=json)
    functions = [n for n in runner.body if isinstance(n, ast.FunctionDef) and
                 n.name in {"_load_json", "_load_saved_slot_report", "order_jobs"}]
    functions += [n for n in runtime.body if isinstance(n, ast.FunctionDef) and
                  n.name in {"runner_command", "_retained_primary_slots"}]
    exec(compile(ast.Module(body=functions, type_ignores=[]), "inline-admission", "exec"), scope)
    return helper, scope, runner


def test_saved_report_survives_actual_runner_admission_and_merge(embedded, tmp_path):
    helper, scope, runner = embedded
    challenges = {
        "copy": {"test": [{"input": [[1, 2], [3, 4]]}]},
        "zero": {"test": [{"input": [[5]]}]},
        "multi": {"test": [{"input": [[6]]}, {"input": [[7]]}]},
    }
    primary = {
        "copy": [{"attempt_1": [[1, 2], [3, 4]], "attempt_2": [[0]]}],
        "zero": [{"attempt_1": [[0]], "attempt_2": [[8]]}],
        "multi": [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in range(2)],
    }
    slots = helper.classify_nvarc_slots(
        primary, challenges, occurrence_counts={"zero_0": {((0,),): 1}},
        preserve_all_valid_candidates=True,
    )
    report_path = tmp_path / "nvarc_slot_report.json"
    report_path.write_text(json.dumps({"format_version": 2, "slots": slots}))
    scope.update(
        STATE={"bundle": {"path": str(tmp_path)}, "runtime": {"binaries": {
            "opencode": "opencode", "bwrap": "bwrap", "proot": "proot"}}},
        sys=sys, SERVER_PORT=8042, MODEL_ID="test-model", STARTED=0,
        MAX_SECONDS=1000, ARCHIVE_RESERVE=10, now=lambda: 0,
        publication_deadline=lambda *args: 900,
        SETTINGS={"agent_context_tokens": 65536, "agent_output_tokens": 32768},
    )
    command = scope["runner_command"](tmp_path / "challenges.json", tmp_path / "primary.json",
                                      tmp_path / "out", ["multi", "copy"], 16, 900)
    assert command[command.index("--slot-report") + 1] == "/kaggle/working/nvarc_slot_report.json"
    args = SimpleNamespace(slot_report=report_path, nvarc_output_dir=None,
                           job_order="challenge", job_order_manifest=None, max_items=0)

    # Run the actual embedded main's admission block; model execution is absent.
    main = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    start = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == "slot_report")
    end = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Assign)
               and ast.unparse(n.targets[0]) == "planned_jobs")
    scope.update(args=args, challenges=challenges, nvarc_submission=primary,
                 allowed_task_ids=["multi", "copy"])

    def no_reclassification(*args, **kwargs):
        raise AssertionError("the frozen handoff must remain authoritative")

    scope["classify_nvarc_slots"] = no_reclassification
    exec(compile(ast.Module(body=main.body[start:end + 1], type_ignores=[]), "runner-plan", "exec"), scope)
    assert [j["task_id"] for j in scope["jobs"]] == ["multi", "copy"]
    assert scope["slot_report"] == slots
    assert scope["jobs"][1]["queries"] == [{"test_index": 0, "empty_slots": ["attempt_2"]}]

    records = []
    for task_id, grids in {"copy": [[[9]]], "multi": [[[2]], [[3]]]}.items():
        for index, grid in enumerate(grids):
            records.append({"task_id": task_id, "test_index": index,
                "code_candidate_final": grid, "code_candidate_source": "final_code",
                "training_ok_final": True, "audit": {"protocol_clean": True,
                    "task_grouped": True, "shared_solver_across_test_inputs": True}})
    merged, stats = helper.merge_nvarc_with_opencode(primary, records, challenges, scope["slot_report"])
    assert merged["copy"][0] == {"attempt_1": primary["copy"][0]["attempt_1"], "attempt_2": [[9]]}
    assert merged["zero"] == primary["zero"]
    assert [row["attempt_1"] for row in merged["multi"]] == [[[2]], [[3]]]
    assert stats["filled_attempt_1"] == 2 and stats["filled_attempt_2"] == 1
    assert scope["_retained_primary_slots"](primary, merged, {"slots": slots}) == 3


@pytest.mark.parametrize("payload", [None, [], {"slots": []}, "broken-json"])
def test_explicit_report_never_silently_reclassifies(embedded, tmp_path, payload):
    _, scope, _ = embedded
    path = tmp_path / "report.json"
    if payload is not None:
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    with pytest.raises((OSError, ValueError)):
        scope["_load_saved_slot_report"](path)
    assert scope["_load_saved_slot_report"](None) is None


def test_report_cannot_preserve_a_different_primary_grid(embedded):
    helper, _, _ = embedded
    challenges = {"a": {"test": [{"input": [[1]]}]}}
    primary = {"a": [{"attempt_1": [[2]], "attempt_2": [[0]]}]}
    report = helper.classify_nvarc_slots(primary, challenges, preserve_all_valid_candidates=True)
    primary["a"][0]["attempt_1"] = [[3]]
    with pytest.raises(ValueError):
        helper.validate_slot_report(report, challenges, baseline_submission=primary)
