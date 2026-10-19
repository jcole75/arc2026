"""CPU tests for the KGMon selected-before-missing dispatch barrier.

The KGMon candidate has two different notions of priority: an item with a
finite score is selected for the safer replacement attempt, while a task with
only missing answers is a fallback queue.  The latter must not be submitted
to a freed worker while a selected task is still running.  These tests load
the runner embedded by the notebook builder and exercise its ordinary
ThreadPoolExecutor branch with a fake evaluator.  No model, Kaggle service,
or ARC test labels are used.
"""
from __future__ import annotations

import ast
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import copy
import json
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_arcsmith_kgmon_targeting_20260927 as builder  # noqa: E402
from repair_arcsmith_nvarc_runtime_20260925 import writefiles  # noqa: E402


def _embedded_runner():
    """Build the current candidate and return its embedded runner source."""
    notebook = builder.build()
    files = writefiles(notebook)
    matches = [
        value
        for key, value in files.items()
        if key.endswith("/scripts/run_nvarc_opencode_fallback.py")
    ]
    assert len(matches) == 1
    return matches[0]


@pytest.fixture(scope="module")
def runner_source():
    return _embedded_runner()


def _function_node(text, name):
    tree = ast.parse(text)
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _phase_loop_node(text):
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        iterator = node.iter
        if not isinstance(iterator, ast.Call):
            continue
        if isinstance(iterator.func, ast.Name) and iterator.func.id == "job_dispatch_phases":
            return node
    raise AssertionError("ordinary scheduler has no job_dispatch_phases barrier")


def _load_dispatch_api(text):
    """Compile only the embedded phase helper, independent of runner imports."""
    helper = _function_node(text, "job_dispatch_phases")
    module = ast.Module(body=[helper], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"__name__": "embedded_dispatch_api"}
    exec(compile(module, "embedded/runner.py", "exec"), namespace)
    return namespace["job_dispatch_phases"]


def _job(task_id, score):
    return {
        "task_id": task_id,
        "task_order": len(task_id),
        "kgmon_score": score,
        "priority": 1,
        "queries": [{"test_index": 0, "empty_slots": []}],
        "all_test_indices": [0],
    }


def test_kgmon_phases_partition_finite_scores_before_missing_answers(runner_source):
    dispatch = _load_dispatch_api(runner_source)
    selected_a = _job("selected-a", 0.4)
    selected_b = _job("selected-b", 0.1)
    missing = _job("missing", None)

    phases = dispatch([selected_a, missing, selected_b], "kgmon")

    assert [name for name, _jobs in phases] == ["selected_kgmon", "missing_answers"]
    assert [[job["task_id"] for job in jobs] for _name, jobs in phases] == [
        ["selected-a", "selected-b"],
        ["missing"],
    ]
    # The phase helper must not mutate or regroup a task's atomic job payload.
    assert phases[0][1] == [selected_a, selected_b]
    assert phases[1][1] == [missing]


def test_mixed_task_stays_atomic_in_selected_phase(runner_source):
    dispatch = _load_dispatch_api(runner_source)
    mixed = _job("mixed", 0.1)
    mixed["queries"] = [
        {"test_index": 0, "empty_slots": []},
        {"test_index": 1, "empty_slots": ["attempt_2"]},
    ]
    missing = _job("missing-only", None)

    phases = dispatch([missing, mixed], "kgmon")

    assert [name for name, _jobs in phases] == ["selected_kgmon", "missing_answers"]
    assert [job["task_id"] for job in phases[0][1]] == ["mixed"]
    assert phases[0][1][0]["queries"] == mixed["queries"]
    assert [job["task_id"] for job in phases[1][1]] == ["missing-only"]


def test_nonfinite_kgmon_scores_are_deferred_with_missing_answers(runner_source):
    dispatch = _load_dispatch_api(runner_source)
    finite = _job("finite", 0.1)
    missing = _job("missing", None)
    nan_score = _job("nan", float("nan"))
    inf_score = _job("inf", math.inf)

    phases = dispatch([nan_score, finite, inf_score, missing], "kgmon")

    assert [job["task_id"] for job in phases[0][1]] == ["finite"]
    assert [job["task_id"] for job in phases[1][1]] == [
        "nan",
        "inf",
        "missing",
    ]


@pytest.mark.parametrize("policy", ["challenge", "visible-sjf", "explicit"])
def test_non_kgmon_policies_remain_one_phase(runner_source, policy):
    dispatch = _load_dispatch_api(runner_source)
    jobs = [_job("a", 0.1), _job("b", None)]
    phases = dispatch(jobs, policy)
    assert phases == [("all_tasks", jobs)]


def _run_scheduler(
    runner_source,
    jobs,
    *,
    stop_at=float("inf"),
    delays=None,
    failures=None,
):
    """Execute the generated ordinary scheduler loop with real worker threads."""
    loop = _phase_loop_node(runner_source)
    helper = _function_node(runner_source, "job_dispatch_phases")
    module = ast.Module(body=[helper, loop], type_ignores=[])
    ast.fix_missing_locations(module)

    delays = dict(delays or {})
    failures = set(failures or ())
    lock = threading.Lock()
    events = {"starts": [], "ends": []}

    def evaluate(job, _challenges, _args, _endpoint):
        task_id = str(job["task_id"])
        started = time.monotonic()
        with lock:
            events["starts"].append((task_id, started))
        delay = float(delays.get(task_id, 0.0))
        if delay:
            time.sleep(delay)
        finished = time.monotonic()
        with lock:
            events["ends"].append((task_id, finished))
        if task_id in failures:
            raise RuntimeError(f"synthetic failure for {task_id}")
        return [
            {
                "task_id": task_id,
                "task_group_id": task_id,
                "test_index": 0,
                "attempt_1": [[1]],
                "attempt_2": None,
                "seconds": delay,
                "error": None,
            }
        ]

    metadata = {"checkpoint_sequence": 0}
    metadata["job_dispatch_phases"] = []
    args = SimpleNamespace(
        job_order="kgmon",
        # Keep spare workers available.  Without a phase barrier the original
        # scheduler would submit a missing task as soon as a selected worker
        # finished, even though another selected task was still running.
        concurrency=16,
        allow_unclean_protocol=False,
        output=Path("/tmp/arcsmith-phase-test-submission.json"),
    )
    namespace = {
        "__name__": "embedded_scheduler_test",
        "jobs": copy.deepcopy(jobs),
        "args": args,
        "stop_at": stop_at,
        "metadata": metadata,
        "records": [],
        "nvarc_submission": {},
        "challenges": {},
        "slot_report": {},
        "records_path": Path("/tmp/arcsmith-phase-test-records.json"),
        "worker_endpoints": [f"endpoint-{index}" for index in range(16)],
        "_evaluate_job": evaluate,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "Future": Future,
        "wait": wait,
        "FIRST_COMPLETED": FIRST_COMPLETED,
        "time": time,
        "json": json,
        "passive_coordinator": None,
        "passive_publication_kwargs": lambda: {},
        "publish_progress": lambda **_kwargs: {"remaining_empty_slots": 0},
        "merge_stats": {"remaining_empty_slots": 0},
    }
    errors = []

    def execute():
        try:
            exec(compile(module, "embedded/runner.py", "exec"), namespace)
        except BaseException as exc:  # re-raised in the caller for clear output
            errors.append(exc)

    thread = threading.Thread(target=execute, daemon=True)
    thread.start()
    thread.join(timeout=5.0)
    if thread.is_alive():
        raise AssertionError("embedded scheduler did not finish within CPU test timeout")
    if errors:
        raise errors[0]
    return events, metadata


def test_slow_selected_task_blocks_missing_task_despite_free_worker(runner_source):
    jobs = [_job("selected-slow", 0.1), _job("selected-fast", 0.2), _job("missing", None)]
    events, metadata = _run_scheduler(
        runner_source,
        jobs,
        delays={"selected-slow": 0.25, "selected-fast": 0.02},
    )

    starts = {task_id: started for task_id, started in events["starts"]}
    ends = {task_id: finished for task_id, finished in events["ends"]}
    assert starts["missing"] >= max(ends["selected-slow"], ends["selected-fast"])
    # A free worker after selected-fast must not dispatch the second phase.
    assert metadata["job_dispatch_phases"][0]["phase"] == "selected_kgmon"
    assert metadata["job_dispatch_phases"][0]["completed_task_ids"] == [
        "selected-fast",
        "selected-slow",
    ]


def test_all_selected_tasks_finish_before_missing_phase_starts(runner_source):
    jobs = [_job("selected-a", 0.1), _job("selected-b", 0.2), _job("missing", None)]
    events, metadata = _run_scheduler(
        runner_source,
        jobs,
        delays={"selected-a": 0.06, "selected-b": 0.12},
    )
    starts = dict(events["starts"])
    ends = dict(events["ends"])
    assert "missing" in starts
    assert ends["selected-a"] <= starts["missing"]
    assert ends["selected-b"] <= starts["missing"]
    assert [receipt["phase"] for receipt in metadata["job_dispatch_phases"]] == [
        "selected_kgmon",
        "missing_answers",
    ]


def test_failed_selected_task_is_consumed_before_missing_phase(runner_source):
    jobs = [_job("selected-error", 0.1), _job("selected-slow", 0.2), _job("missing", None)]
    events, metadata = _run_scheduler(
        runner_source,
        jobs,
        delays={"selected-error": 0.06, "selected-slow": 0.12},
        failures={"selected-error"},
    )
    starts = dict(events["starts"])
    ends = dict(events["ends"])
    assert "missing" in starts
    assert ends["selected-error"] <= starts["missing"]
    assert ends["selected-slow"] <= starts["missing"]
    assert metadata["job_dispatch_phases"][0]["exhausted"] is True


def test_deadline_after_selected_phase_skips_missing_phase(runner_source):
    jobs = [_job("selected", 0.1), _job("missing", None)]
    events, metadata = _run_scheduler(
        runner_source,
        jobs,
        stop_at=time.time() + 0.10,
        delays={"selected": 0.30},
    )
    assert [task_id for task_id, _started in events["starts"]] == ["selected"]
    assert [receipt["phase"] for receipt in metadata["job_dispatch_phases"]] == [
        "selected_kgmon",
    ]
    assert metadata["job_dispatch_phases"][0]["exhausted"] is True


def test_missing_only_jobs_run_when_there_is_no_selected_phase(runner_source):
    jobs = [_job("missing-a", None), _job("missing-b", None)]
    events, metadata = _run_scheduler(runner_source, jobs)
    assert {task_id for task_id, _started in events["starts"]} == {"missing-a", "missing-b"}
    assert [receipt["phase"] for receipt in metadata["job_dispatch_phases"]] == [
        "missing_answers",
    ]


def test_no_missing_phase_is_created_when_all_jobs_are_selected(runner_source):
    jobs = [_job("selected-a", 0.1), _job("selected-b", 0.2)]
    events, metadata = _run_scheduler(runner_source, jobs)
    assert {task_id for task_id, _started in events["starts"]} == {"selected-a", "selected-b"}
    assert [receipt["phase"] for receipt in metadata["job_dispatch_phases"]] == [
        "selected_kgmon",
    ]


def test_phase_receipts_record_planned_dispatched_completed_and_exhausted(runner_source):
    jobs = [_job("selected", 0.1), _job("missing", None)]
    _events, metadata = _run_scheduler(runner_source, jobs)
    receipts = metadata["job_dispatch_phases"]
    assert len(receipts) == 2
    for receipt in receipts:
        assert set(receipt) >= {
            "phase",
            "planned_task_ids",
            "dispatched_task_ids",
            "completed_task_ids",
            "started_unix",
            "finished_unix",
            "exhausted",
        }
        assert receipt["planned_task_ids"] == receipt["dispatched_task_ids"]
        assert receipt["completed_task_ids"] == receipt["planned_task_ids"]
        assert receipt["started_unix"] <= receipt["finished_unix"]
        assert receipt["exhausted"] is True
