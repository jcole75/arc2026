"""Focused CPU checks for the public KGMon routing canary notebook.

These tests do not launch Kaggle, a model server, or a GPU.  They bind the
synthetic canary to the real label-free admission and merge code, then inspect
the generated notebook for hidden-run isolation and immutable source
provenance.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_arcsmith_kgmon_gpu_validation_20260927 as gpu_builder  # noqa: E402
from repair_arcsmith_nvarc_runtime_20260925 import source, writefiles  # noqa: E402


BASE = ROOT / "work/arcsmith_kgmon_routing_20260927/upload/size_repair/uploaded_source.ipynb"


@pytest.fixture(scope="module")
def notebook():
    """Generate the candidate in memory so the test does not mutate outputs."""
    return gpu_builder.build()


def _files(notebook):
    return writefiles(notebook)


def _suffix_file(files, suffix: str) -> tuple[str, str]:
    matches = [(name, text) for name, text in files.items() if name.endswith(suffix)]
    assert len(matches) == 1, f"expected one embedded {suffix}, got {len(matches)}"
    return matches[0]


def _runtime_source(notebook: dict) -> str:
    return next(
        source(cell)
        for cell in notebook["cells"]
        if "def run_public_routing_canary" in source(cell)
    )


@lru_cache(maxsize=1)
def _frozen_getter():
    """Execute the uploaded decoder's actual getter, including score direction."""
    decoder = _files(json.loads(BASE.read_text()))['arc_decoder.py']
    nodes = [n for n in ast.parse(decoder).body if isinstance(n, ast.FunctionDef)
             and n.name in {'getter_kgmon', '_score_aug_values'}]
    scope = {'np': np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'frozen-kgmon', 'exec'), scope)
    return scope['getter_kgmon']


def _getter(samples):
    return _frozen_getter()(samples)


def test_canary_admission_selects_novel_and_duplicate_before_missing(tmp_path):
    from scripts.arcsmith_kgmon_gpu_canary_20260927 import (
        DUPLICATE_ID,
        MISSING_ID,
        NOVEL_ID,
        prepare_canary,
    )

    info = prepare_canary(tmp_path, _getter)
    selected = set(info["admission"]["selected_query_ids"])
    assert selected == {f"{NOVEL_ID}_0", f"{DUPLICATE_ID}_0"}
    assert info["admission"]["existing_hole_order_after_selected"] == [f"{MISSING_ID}_0"]
    jobs = {job["task_id"]: job for job in info["jobs"]}
    assert set(jobs) == {NOVEL_ID, DUPLICATE_ID, MISSING_ID}
    assert jobs[NOVEL_ID]["kgmon_score"] < jobs[DUPLICATE_ID]["kgmon_score"]
    assert "kgmon_score" not in jobs[MISSING_ID]


def test_canary_has_no_test_outputs_or_saved_solver(tmp_path):
    from scripts.arcsmith_kgmon_gpu_canary_20260927 import prepare_canary

    info = prepare_canary(tmp_path, _getter)
    assert info["test_outputs_supplied"] is False
    assert info["saved_solver_supplied"] is False
    for task in info["challenges"].values():
        assert all("output" not in row for row in task["test"])


def test_live_canary_is_public_only_and_uses_same_runner_command(notebook):
    runtime = _runtime_source(notebook)
    tree = ast.parse(runtime)
    canary = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "run_public_routing_canary"
    )
    guard = next(node for node in canary.body if isinstance(node, ast.If))
    guard_text = ast.unparse(guard.test)
    assert "HIDDEN_RERUN" in guard_text
    assert "INLINE_VALIDATION_INFO" in guard_text
    assert any(isinstance(node, ast.Return) for node in guard.body)

    main = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]
    admission_line = next(node.lineno for node in calls if isinstance(node.func, ast.Name)
                          and node.func.id == "model_admission_request")
    canary_line = next(node.lineno for node in calls if isinstance(node.func, ast.Name)
                       and node.func.id == "run_public_routing_canary")
    assert canary_line > admission_line
    assert "runner_command" in {node.func.id for node in ast.walk(canary) if isinstance(node, ast.Call)
                                 and isinstance(node.func, ast.Name)}
    assert "nvarc_submission.json" in ast.unparse(canary)
    assert "nvarc_slot_report.json" in ast.unparse(canary)


def test_hidden_recipe_does_not_require_canary(notebook):
    runtime = _runtime_source(notebook)
    tree = ast.parse(runtime)
    canary = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "run_public_routing_canary")
    source_text = ast.get_source_segment(runtime, canary)
    assert source_text is not None
    assert "if HIDDEN_RERUN or not INLINE_VALIDATION_INFO.get(\"enabled\")" in source_text

    acceptance = next(source(cell) for cell in notebook["cells"] if "def finish_inline_acceptance(" in source(cell))
    acceptance_tree = ast.parse(acceptance)
    acceptance_fn = next(node for node in ast.walk(acceptance_tree)
                         if isinstance(node, ast.FunctionDef) and node.name == "finish_inline_acceptance")
    first_if = next(node for node in acceptance_fn.body if isinstance(node, ast.If))
    assert "hidden_rerun" in ast.unparse(first_if.test)
    assert "not info.get('enabled')" in ast.unparse(first_if.test)

    # Execute the actual function with no filesystem/process/import globals:
    # hidden mode must return before it can touch any canary dependencies.
    scope = {'HIDDEN_RERUN': True, 'INLINE_VALIDATION_INFO': {'enabled': True}}
    exec(compile(ast.Module(body=[canary], type_ignores=[]), 'hidden-canary', 'exec'), scope)
    assert scope['run_public_routing_canary']() is None
    scope['HIDDEN_RERUN'] = False
    scope['INLINE_VALIDATION_INFO'] = {'enabled': False}
    assert scope['run_public_routing_canary']() is None


def test_embedded_nvarc_source_ast_is_immutable(notebook):
    base = json.loads(BASE.read_text())
    base_files = _files(base)
    candidate_files = _files(notebook)
    module_name, candidate_module = _suffix_file(candidate_files, "src/modules/opencode_arc_runner.py")
    _, base_module = _suffix_file(base_files, "src/modules/opencode_arc_runner.py")
    assert module_name.endswith("/src/modules/opencode_arc_runner.py")
    assert ast.dump(ast.parse(candidate_module), include_attributes=False) == ast.dump(
        ast.parse(base_module), include_attributes=False
    )

    allowed = {
        "src/modules/opencode_arc_runner.py",
        "scripts/arcsmith_kgmon_gpu_canary_20260927.py",
    }
    for name, text in base_files.items():
        relative = name.split("/bundle/", 1)[-1]
        if relative in allowed:
            continue
        assert candidate_files[name] == text, relative


def test_live_controller_does_not_turn_a_failed_audit_into_pass(notebook, tmp_path, monkeypatch):
    import scripts.arcsmith_kgmon_gpu_canary_20260927 as helper

    monkeypatch.setitem(sys.modules, 'arc_decoder', SimpleNamespace(getter_kgmon=_getter))
    monkeypatch.setattr(helper, 'audit_canary', lambda _: {'passed': False, 'checks': {}, 'error': 'missing records'})
    process = SimpleNamespace(poll=lambda: 0, returncode=0)
    calls, receipts = [], {}

    def popen(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return process

    tree = ast.parse(_runtime_source(notebook))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'run_public_routing_canary')
    scope = {
        'HIDDEN_RERUN': False, 'INLINE_VALIDATION_INFO': {'enabled': True},
        'WORK': tmp_path, 'Path': Path, 'digest': lambda _: 'unchanged',
        'remaining': lambda: 4000, 'ARCHIVE_RESERVE': 120,
        'SETTINGS': {'concurrency': 16}, 'now': lambda: 100,
        'runner_command': lambda *args: ['python', 'runner.py', '--slot-report', 'original'],
        'STATE': {'bundle': {'path': '/fake-bundle'}, 'phases': {}},
        'os': __import__('os'), 'subprocess': SimpleNamespace(Popen=popen, STDOUT=-2),
        'terminate_process': lambda *args, **kwargs: None,
        'write_json': lambda name, data: receipts.update({name: data}), 'json': json,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'live-canary-controller', 'exec'), scope)
    scope['run_public_routing_canary']()
    report = receipts['KGMON_GPU_CANARY.json']
    assert report['passed'] is False
    assert report['checks']['canary_artifact_audit_passed'] is False
    assert calls[0][0][-1] == str(tmp_path / 'routing_canary/slots.json')
    assert scope['RUNNER'] is None
    assert report['phase']['budget_seconds'] == 600


def test_canary_audit_accepts_novel_duplicate_and_barrier(tmp_path):
    from scripts.arcsmith_kgmon_gpu_canary_20260927 import (
        DUPLICATE_ID,
        MISSING_ID,
        NOVEL_ID,
        audit_canary,
        prepare_canary,
    )

    from src.modules.nvarc_opencode_ensemble import merge_nvarc_with_opencode

    info = prepare_canary(tmp_path, _getter)

    def record(task_id: str, candidate):
        return {
            "task_id": task_id,
            "task_group_id": task_id,
            "test_index": 0,
            "code_candidate_final": candidate,
            "code_candidate_source": "final_code",
            "attempt_1_source": "final_code",
            "source_written": True,
            "training_ok_final": True,
            "status": "completed",
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }

    records = [record(NOVEL_ID, [[3]]), record(DUPLICATE_ID, [[3]]), record(MISSING_ID, [[3]])]
    merged, _ = merge_nvarc_with_opencode(info["baseline"], records, info["challenges"], info["slots"])
    payload = {
        "records": records,
        "metadata": {
            "job_dispatch_phases": [
                {
                    "phase": "selected_kgmon",
                    "planned_task_ids": [NOVEL_ID, DUPLICATE_ID],
                    "dispatched_task_ids": [NOVEL_ID, DUPLICATE_ID],
                    "completed_task_ids": [NOVEL_ID, DUPLICATE_ID],
                    "started_unix": 1,
                    "finished_unix": 2,
                    "exhausted": True,
                },
                {
                    "phase": "missing_answers",
                    "planned_task_ids": [MISSING_ID],
                    "dispatched_task_ids": [MISSING_ID],
                    "completed_task_ids": [MISSING_ID],
                    "started_unix": 2,
                    "finished_unix": 3,
                    "exhausted": True,
                },
            ],
            "concurrency": 16,
            "job_order": "kgmon",
        },
    }
    (tmp_path / "records.json").write_text(json.dumps(payload) + "\n")
    (tmp_path / "submission.json").write_text(json.dumps(merged) + "\n")
    report = audit_canary(tmp_path)
    assert report["passed"] is True, report
    assert report["checks"]["novel_attempt2"] is True
    assert report["checks"]["duplicate_preserved"] is True
    assert report["checks"]["phase_barrier"] is True
