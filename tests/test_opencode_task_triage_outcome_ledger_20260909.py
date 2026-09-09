"""Synthetic, host-only tests for the triage outcome-ledger producer."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "opencode_task_triage_outcome_ledger",
    ROOT / "scripts/produce_opencode_task_triage_outcome_ledger_20260909.py",
)
PRODUCER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(PRODUCER)


TASKS = ["task-a", "task-b", "task-c"]
SEED = 20260909
BUDGET = 10.0
CHALLENGE_SHA = "a" * 64


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _panel(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    path = tmp_path / "PANEL_MANIFEST.json"
    value = {
        "schema": PRODUCER.PANEL_SCHEMA,
        "task_ids": TASKS,
        "task_count": 3,
        "expected_queries": 4,
        "challenge_sha256": CHALLENGE_SHA,
    }
    _write(path, value)
    return path, {
        **value,
        "manifest_sha256": PRODUCER.sha256_file(path),
    }


def _plan(panel: dict[str, object], run_id: str, seed: int, *, model: str = "qwen-test") -> dict[str, object]:
    return {
        "schema": PRODUCER.PLAN_SCHEMA,
        "run_id": run_id,
        "seed": seed,
        "task_ids": TASKS,
        "task_count": 3,
        "query_count": 4,
        "panel_manifest_sha256": panel["manifest_sha256"],
        "challenge_sha256": CHALLENGE_SHA,
        "solver_budget_seconds": BUDGET,
        "model": model,
        "model_id": "qwen-test-id",
        "source_container": "test-container",
        "source_driver_sha256": "b" * 64,
        "source_bundle_sums_sha256": "c" * 64,
        "source_runtime_receipt_sha256": "d" * 64,
        "root_context_size": 65536,
        "root_output_limit": 32768,
        "concurrency": 1,
    }


def _run(tmp_path: Path, panel: dict[str, object], *, seed: int = SEED, model: str = "qwen-test") -> tuple[Path, Path]:
    run = tmp_path / f"run-{seed}"
    plan_path = run / "PLAN.json"
    _write(plan_path, _plan(panel, f"run-{seed}", seed, model=model))
    return run, run / "pilot"


def _admission(pilot: Path, task_id: str, *, seed: int = SEED, admitted: float = 100.0, run_id: str | None = None) -> None:
    value = {
        "schema": PRODUCER.ADMISSION_SCHEMA,
        "task_id": task_id,
        "admitted_unix": admitted,
        "seed": seed,
        "endpoint": "http://synthetic",
    }
    if run_id is not None:
        value["run_id"] = run_id
    _write(pilot / "host_admissions" / f"{task_id}.json", value)


def _checkpoint(
    pilot: Path,
    task_id: str,
    *,
    sequence: int,
    published: float,
    admitted: float = 100.0,
    seed: int = SEED,
    run_id: str = "run-20260909",
    attempt_1: object = None,
    attempt_2: object = None,
    tamper_submission_hash: bool = False,
) -> None:
    checkpoint_root = pilot / "host_checkpoints"
    snapshot_name = f"{task_id}-{sequence:08d}"
    snapshot = checkpoint_root / snapshot_name
    submission = {task_id: [{"attempt_1": attempt_1, "attempt_2": attempt_2}]}
    records = [{
        "task_id": task_id,
        "test_index": 0,
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "audit": {"protocol_clean": True},
    }]
    _write(snapshot / "submission.json", submission)
    _write(snapshot / "task_records.json", records)
    marker = {
        "schema": PRODUCER.PUBLICATION_SCHEMA,
        "task_id": task_id,
        "run_id": run_id,
        "seed": seed,
        "checkpoint_sequence": sequence,
        "admitted_unix": admitted,
        "published_unix": published,
        "submission_sha256": PRODUCER.canonical_sha256(submission),
        "records_sha256": PRODUCER.canonical_sha256(records),
        "record_count": len(records),
        "snapshot_directory": snapshot_name,
    }
    if tamper_submission_hash:
        marker["submission_sha256"] = "f" * 64
    _write(checkpoint_root / f"{task_id}-{sequence:08d}.json", marker)


def _solutions(tmp_path: Path) -> Path:
    path = tmp_path / "host-only-solutions.json"
    _write(path, {
        "task-a": [[[9]]],
        "task-b": [[[8]], [[7]]],
        "task-c": [[[6]]],
    })
    return path


def _records(result: dict[str, object]) -> dict[tuple[str, int], dict[str, object]]:
    return {(row["task_id"], row["seed"]): row for row in result["records"]}


def _capture_setup(tmp_path: Path, panel: dict[str, object]) -> tuple[Path, Path, Path, Path]:
    """Create a bound registered-capture execution with two snapshots."""
    panel_path = tmp_path / "PANEL_MANIFEST.json"
    challenge_path = tmp_path / "capture-challenges.json"
    challenge_path.write_text("capture-input-only\n", encoding="utf-8")
    challenge_sha = PRODUCER.sha256_file(challenge_path)
    panel_value = json.loads(panel_path.read_text(encoding="utf-8"))
    panel_value["challenge_sha256"] = challenge_sha
    _write(panel_path, panel_value)
    panel["challenge_sha256"] = challenge_sha
    panel["manifest_sha256"] = PRODUCER.sha256_file(panel_path)

    run, _pilot = _run(tmp_path, panel)
    _admission(_pilot, "task-a", run_id="run-20260909")
    plan_value = json.loads((run / "PLAN.json").read_text(encoding="utf-8"))
    plan_value["panel_manifest_sha256"] = panel["manifest_sha256"]
    plan_value["challenge_sha256"] = challenge_sha
    _write(run / "PLAN.json", plan_value)

    capture_root = tmp_path / "registered-capture"
    execution_root = capture_root / "executions" / "v1"
    snapshot_root = execution_root / "predictions" / "snapshots"
    config_path = capture_root / "CONFIG.json"
    config = {
        "run_id": "run-20260909",
        "stage": "text",
        "execution_id": "v1",
        "plan_path": str((run / "PLAN.json").resolve()),
        "plan_sha256": PRODUCER.sha256_file(run / "PLAN.json"),
        "challenges_path": str(challenge_path.resolve()),
        "challenge_sha256": challenge_sha,
        "output_root": str(capture_root.resolve()),
    }
    _write(config_path, config)
    execution = {
        "schema_version": PRODUCER.CAPTURE_EXECUTION_SCHEMA,
        "run_id": "run-20260909",
        "stage": "text",
        "execution_id": "v1",
        "config_path": str(config_path.resolve()),
        "config_sha256": PRODUCER.sha256_file(config_path),
        "plan_path": str((run / "PLAN.json").resolve()),
        "plan_sha256": PRODUCER.sha256_file(run / "PLAN.json"),
        "challenges_path": str(challenge_path.resolve()),
        "challenge_sha256": challenge_sha,
        "archive_root": str(run.resolve()),
        "output_root": str(capture_root.resolve()),
        "remote_scratch_root": "/synthetic/scratch",
        "remote_records_path": "/synthetic/records.json",
        "ssh_host": "synthetic",
        "ssh_key_path": "/synthetic/key",
        "start_marker": "/synthetic/STARTED",
        "terminal_marker": "/synthetic/TERMINAL",
        "teacher_seconds_charged_separately": 0.0,
        "worker_config": {},
        "task_count": 3,
        "query_labels_read": False,
        "remote_writes": False,
        "scoring_performed": False,
        "model_feedback_sent": False,
    }
    _write(execution_root / "EXECUTION.json", execution)

    def write_snapshot(snapshot_id: str, published: float, task_a_attempt: object) -> None:
        snapshot = snapshot_root / snapshot_id
        submission = {
            "task-a": [{"attempt_1": task_a_attempt, "attempt_2": []}],
            "task-b": [{"attempt_1": [], "attempt_2": []}, {"attempt_1": [], "attempt_2": []}],
            "task-c": [{"attempt_1": [], "attempt_2": []}],
        }
        submission_path = snapshot / "submission.json"
        _write(submission_path, submission)
        manifest = {
            "schema_version": PRODUCER.CAPTURE_MANIFEST_SCHEMA,
            "run_id": "run-20260909",
            "challenge_sha256": challenge_sha,
            "expected_tasks": 3,
            "expected_queries": 4,
            "selection_uses_query_labels": False,
            "selection": {task_id: {"selected_candidate_ids": []} for task_id in TASKS},
            "submission_sha256": PRODUCER.canonical_sha256(submission),
        }
        manifest_path = snapshot / "manifest.json"
        _write(manifest_path, manifest)
        receipt = {
            "schema_version": PRODUCER.CAPTURE_RECEIPT_SCHEMA,
            "snapshot_id": snapshot_id,
            "run_id": "run-20260909",
            "submission_durable_unix": published,
            "submission_path": str(submission_path.resolve()),
            "manifest_path": str(manifest_path.resolve()),
            "scoring_performed": False,
            "query_labels_or_solutions_loaded": False,
            "model_feedback_sent": False,
        }
        receipt_path = snapshot / "receipt.json"
        _write(receipt_path, receipt)
        _write(snapshot / "COMPLETE.json", {
            "schema_version": PRODUCER.CAPTURE_COMPLETE_SCHEMA,
            "status": "complete",
            "snapshot_id": snapshot_id,
            "submission_sha256": PRODUCER.canonical_sha256(submission),
            "manifest_sha256": PRODUCER.sha256_file(manifest_path),
            "receipt_sha256": PRODUCER.sha256_file(receipt_path),
            "published_unix": published + 0.1,
        })

    # The later snapshot is intentionally wrong.  The horizon test must pick
    # the earlier durable snapshot by timestamp, never by host-scored value.
    write_snapshot("early", 109.0, [[9]])
    write_snapshot("late", 120.0, [[1]])
    _write(execution_root / "HOST_SCORE_CURVE.json", {
        "curve": [{"snapshot_id": "late", "top2_points": 99}],
        "query_labels_read": True,
    })
    clock_path = tmp_path / "CAPTURE_CLOCK.json"
    source_observation_path = tmp_path / "CLOCK_OBSERVATION.json"
    _write(source_observation_path, {
        "schema": "arc-remote-clock-observations-v1",
        "samples": [{"remote_minus_host_lower_seconds": -0.1,
                      "remote_minus_host_upper_seconds": 0.1}],
    })
    _write(clock_path, {
        "schema": PRODUCER.CAPTURE_CLOCK_SCHEMA,
        "status": "complete",
        "run_id": "run-20260909",
        "seed": SEED,
        "execution_id": "v1",
        "execution_sha256": PRODUCER.sha256_file(execution_root / "EXECUTION.json"),
        "plan_sha256": PRODUCER.sha256_file(run / "PLAN.json"),
        "challenge_sha256": challenge_sha,
        "source_observation_path": str(source_observation_path.resolve()),
        "source_observation_sha256": PRODUCER.sha256_file(source_observation_path),
        "host_valid_from_unix": 0.0,
        "host_valid_until_unix": 1000.0,
        "remote_minus_host_lower_seconds": -0.1,
        "remote_minus_host_upper_seconds": 0.1,
        "extrapolation_allowed": False,
        "evidence": "synthetic bounded remote-minus-host interval",
        "query_labels_read": False,
        "remote_writes": False,
        "scoring_performed": False,
        "model_feedback_sent": False,
    })
    return panel_path, run, execution_root / "EXECUTION.json", clock_path


def _capture_ack(
    tmp_path: Path,
    execution_path: Path,
    *,
    snapshot_id: str,
    remote_ack: float,
    host: str = "synthetic",
) -> Path:
    """Write one receipt matching acknowledge_arc_early_snapshot_remote_clock.py."""
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    snapshot = execution_path.parent / "predictions" / "snapshots" / snapshot_id
    complete_path = snapshot / "COMPLETE.json"
    manifest_path = snapshot / "manifest.json"
    submission_path = snapshot / "submission.json"
    receipt_path = snapshot / "receipt.json"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    input_snapshot = {
        "snapshot_id": snapshot_id,
        "run_id": execution["run_id"],
        "snapshot_directory": str(snapshot.resolve()),
        "complete_path": str(complete_path.resolve()),
        "complete_sha256": PRODUCER.sha256_file(complete_path),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": complete["manifest_sha256"],
        "submission_path": str(submission_path.resolve()),
        "submission_sha256": complete["submission_sha256"],
        "receipt_path": str(receipt_path.resolve()),
        "receipt_sha256": complete["receipt_sha256"],
        "query_labels_read_by_ack": False,
    }
    clock = {
        "ssh_host": host,
        "remote_ack_unix": remote_ack,
        "remote_time_read_completed": True,
        "remote_writes": False,
    }
    value = {
        "schema_version": "arc-early-snapshot-remote-clock-ack-v1",
        "status": "complete",
        "input_snapshot": input_snapshot,
        "remote_clock_sample": clock,
        "availability": {
            "snapshot_available_by_remote_unix": remote_ack,
            "bound": "upper_bound",
            "wallclock_offset_assumed": False,
            "exact_snapshot_publication_time": False,
        },
        "query_labels_read": False,
        "model_requests": 0,
        "remote_writes": False,
    }
    value["ack_sha256"] = PRODUCER._sha256_bytes(PRODUCER._capture_ack_json_bytes(value))
    directory = tmp_path / "capture-acks"
    _write(directory / f"{snapshot_id}.json", value)
    return directory


def test_scores_only_pre_horizon_immutable_checkpoint_and_preserves_unknowns(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    run, pilot = _run(tmp_path, panel)
    _admission(pilot, "task-a", run_id="run-20260909")
    _admission(pilot, "task-b", run_id="run-20260909")
    # task-a is a valid observed positive.  task-b's correct candidate is late
    # and must not be backdated to B.  task-c has no admission marker.
    _checkpoint(pilot, "task-a", sequence=1, published=109.0, attempt_1=[[9]])
    _checkpoint(pilot, "task-b", sequence=1, published=120.0, attempt_1=[[8]], run_id="run-20260909")

    output = tmp_path / "HOST_OUTCOME_LEDGER.json"
    result = PRODUCER.produce_ledger(
        run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path), output=output,
    )
    records = _records(result)
    assert records[("task-a", SEED)]["observed_through_budget"] is True
    assert records[("task-a", SEED)]["fractional_top2_credit"] == 1.0
    assert records[("task-a", SEED)]["outcome_class"] == "solved_within_budget"
    assert records[("task-b", SEED)]["observed_through_budget"] is False
    assert records[("task-b", SEED)]["fractional_top2_credit"] is None
    assert records[("task-b", SEED)]["outcome_class"] == "censored_or_insufficient_evidence"
    assert records[("task-c", SEED)]["outcome_class"] == "unknown"
    assert output.is_file()
    assert "registered_capture_bindings" not in result
    assert "registered_capture_enabled" not in result["producer"]
    # Candidate grids and host labels are not copied into the ledger.
    serialized = output.read_text(encoding="utf-8")
    assert "[[9]]" not in serialized
    assert result["producer"]["solutions_sha256"] == PRODUCER.sha256_file(_solutions(tmp_path))


def test_corrupt_pre_horizon_checkpoint_is_infrastructure_invalid_not_zero(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    run, pilot = _run(tmp_path, panel)
    _admission(pilot, "task-a", run_id="run-20260909")
    _checkpoint(
        pilot, "task-a", sequence=1, published=109.0, attempt_1=[[9]],
        tamper_submission_hash=True,
    )
    result = PRODUCER.produce_ledger(
        run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
    )
    row = _records(result)[("task-a", SEED)]
    assert row["observed_through_budget"] is False
    assert row["fractional_top2_credit"] is None
    assert row["outcome_class"] == "infrastructure_invalid"


def test_binding_rejects_mismatched_paired_model_or_source(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    first, first_pilot = _run(tmp_path, panel, seed=20260909)
    second, second_pilot = _run(tmp_path, panel, seed=20260910)
    second_plan = json.loads((second / "PLAN.json").read_text(encoding="utf-8"))
    second_plan["model"] = "different-model"
    _write(second / "PLAN.json", second_plan)
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="different model/runtime"):
        PRODUCER.produce_ledger(
            run_roots=[first, second], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
        )


def test_produced_schema_is_accepted_by_forecast_evaluator(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    run, pilot = _run(tmp_path, panel)
    _admission(pilot, "task-a", run_id="run-20260909")
    _checkpoint(pilot, "task-a", sequence=1, published=109.0, attempt_1=[[9]])
    output = tmp_path / "HOST_OUTCOME_LEDGER.json"
    result = PRODUCER.produce_ledger(
        run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path), output=output,
    )
    # The producer's required public schema fields are exactly the evaluator's
    # input contract; this also catches accidental schema/field drift.
    assert result["schema"] == "arc2-shadow-screen-outcome-ledger-v1"
    assert result["panel_sha256"] == CHALLENGE_SHA
    assert result["panel_manifest_sha256"] == panel["manifest_sha256"]
    assert result["solver_budget_seconds"] == BUDGET
    assert len(result["records"]) == 3
    evaluator_spec = importlib.util.spec_from_file_location(
        "triage_forecast_evaluator_for_ledger_test",
        ROOT / "scripts/evaluate_opencode_task_triage_forecast_20260909.py",
    )
    evaluator = importlib.util.module_from_spec(evaluator_spec)
    assert evaluator_spec.loader is not None
    evaluator_spec.loader.exec_module(evaluator)
    loaded_panel = evaluator.load_panel_manifest(panel_path)
    loaded = evaluator.load_outcome_ledger(output, loaded_panel, [SEED], expected_budget=BUDGET)
    assert loaded[("task-a", SEED)]["fractional_top2_credit"] == 1.0
    assert loaded[("task-b", SEED)]["outcome_class"] == "unknown"


def _observation_receipt(
    tmp_path: Path,
    panel: dict[str, object],
    run: Path,
    *,
    task_id: str = "task-b",
    active_through: float = 111.0,
) -> Path:
    value = {
        "schema": PRODUCER.OBSERVATION_SCHEMA,
        "status": "complete",
        "run_id": "run-20260909",
        "seed": SEED,
        "plan_sha256": PRODUCER.sha256_file(run / "PLAN.json"),
        "panel_manifest_sha256": panel["manifest_sha256"],
        "challenge_sha256": CHALLENGE_SHA,
        "query_solutions_read": False,
        "routing_or_selection_performed": False,
        "tasks": {
            task_id: {
                "status": "active_through_budget",
                "active_through_unix": active_through,
                "evidence": "synthetic durable task observation",
            }
        },
    }
    path = tmp_path / "HOST_OBSERVATION.json"
    _write(path, value)
    return path


def test_canonical_terminal_policy_banks_only_authoritative_observed_zero(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    run, pilot = _run(tmp_path, panel)
    _admission(pilot, "task-b", run_id="run-20260909")
    # The only candidate arrives after B.  It must be retained as late
    # evidence, never used as a score at B.
    _checkpoint(pilot, "task-b", sequence=1, published=120.0, attempt_1=[[8]])
    observation = _observation_receipt(tmp_path, panel, run, task_id="task-b")
    result = PRODUCER.produce_ledger(
        run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
        observation_receipts=[observation], observation_policy="canonical_terminal",
    )
    row = _records(result)[("task-b", SEED)]
    assert row["observed_through_budget"] is True
    assert row["fractional_top2_credit"] == 0.0
    assert row["outcome_class"] == "not_solved_after_adequate_budget"
    assert row["canonical_terminal_policy"] is True
    assert row["late_checkpoint_count"] == 1


def test_canonical_terminal_requires_bound_observation_receipt(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    run, pilot = _run(tmp_path, panel)
    _admission(pilot, "task-a", run_id="run-20260909")
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="requires one observation receipt"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            observation_policy="canonical_terminal",
        )


def test_observation_receipt_binding_mismatch_is_rejected(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    run, pilot = _run(tmp_path, panel)
    _admission(pilot, "task-a", run_id="run-20260909")
    receipt = _observation_receipt(tmp_path, panel, run, task_id="task-a")
    value = json.loads(receipt.read_text(encoding="utf-8"))
    value["plan_sha256"] = "e" * 64
    _write(receipt, value)
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="plan binding mismatch"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            observation_receipts=[receipt], observation_policy="canonical_terminal",
        )


def test_registered_capture_uses_latest_snapshot_at_horizon_not_late_host_score(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, clock_path = _capture_setup(tmp_path, panel)
    result = PRODUCER.produce_ledger(
        run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
        registered_capture_executions=[execution_path], capture_clock_receipts=[clock_path],
    )
    row = _records(result)[("task-a", SEED)]
    assert row["outcome_class"] == "solved_within_budget"
    assert row["registered_capture_snapshot"]["snapshot_id"] == "early"
    assert row["capture_late_snapshot_count"] == 1
    assert result["producer"]["registered_capture_enabled"] is True
    assert "[[9]]" not in json.dumps(result, sort_keys=True)


def test_registered_capture_rejects_wrong_execution_or_clock_binding(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, clock_path = _capture_setup(tmp_path, panel)
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    execution["run_id"] = "wrong-run"
    _write(execution_path, execution)
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="capture run binding"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            registered_capture_executions=[execution_path], capture_clock_receipts=[clock_path],
        )


def test_registered_capture_rejects_clock_receipt_for_another_execution(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, clock_path = _capture_setup(tmp_path, panel)
    clock = json.loads(clock_path.read_text(encoding="utf-8"))
    clock["execution_sha256"] = "f" * 64
    _write(clock_path, clock)
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="clock binding mismatch"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            registered_capture_executions=[execution_path], capture_clock_receipts=[clock_path],
        )


def test_registered_capture_refuses_clock_interval_overlapping_budget_boundary(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, clock_path = _capture_setup(tmp_path, panel)
    clock = json.loads(clock_path.read_text(encoding="utf-8"))
    clock["remote_minus_host_lower_seconds"] = -5.0
    clock["remote_minus_host_upper_seconds"] = 5.0
    _write(clock_path, clock)
    result = PRODUCER.produce_ledger(
        run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
        registered_capture_executions=[execution_path], capture_clock_receipts=[clock_path],
    )
    row = _records(result)[("task-a", SEED)]
    assert row["outcome_class"] == "infrastructure_invalid"
    assert "clock_boundary_ambiguous" in row["outcome_reason"]


def test_registered_capture_requires_bounded_clock_receipt(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, clock_path = _capture_setup(tmp_path, panel)
    clock = json.loads(clock_path.read_text(encoding="utf-8"))
    del clock["host_valid_until_unix"]
    _write(clock_path, clock)
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="validity"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            registered_capture_executions=[execution_path], capture_clock_receipts=[clock_path],
        )


def test_capture_ack_banks_separate_policy_credit_without_claiming_final_score(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, _clock_path = _capture_setup(tmp_path, panel)
    ack_directory = _capture_ack(
        tmp_path, execution_path, snapshot_id="early", remote_ack=109.5,
    )
    _capture_ack(
        tmp_path, execution_path, snapshot_id="late", remote_ack=120.5,
    )
    ack_bytes_before = {
        path.name: path.read_bytes()
        for path in ack_directory.glob("*.json")
    }
    result = PRODUCER.produce_ledger(
        run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
        registered_capture_executions=[execution_path],
        capture_ack_directories=[ack_directory], capture_ack_host="synthetic",
    )
    row = _records(result)[("task-a", SEED)]
    assert row["fractional_top2_credit"] is None
    assert row["observed_through_budget"] is False
    assert row["outcome_class"] == "censored_or_insufficient_evidence"
    assert row["ack_banked_fractional_top2_credit"] == 1.0
    assert row["capture_ack_snapshot"]["snapshot_id"] == "early"
    assert row["capture_ack_snapshot"]["remote_ack_unix"] == 109.5
    assert row["capture_ack_missing_or_late_count"] == 1
    assert result["producer"]["capture_ack_enabled"] is True
    assert "capture_ack_bindings" in result
    assert "registered_capture_bindings" not in result
    assert result["ack_banking_policy"]["ack_banking_policy_top2_score"] == pytest.approx(1 / 3)
    assert result["ack_banking_policy"]["full_denominator"] == 3
    assert {
        path.name: path.read_bytes()
        for path in ack_directory.glob("*.json")
    } == ack_bytes_before


def test_capture_ack_missing_snapshot_remains_unknown_or_censored(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, _clock_path = _capture_setup(tmp_path, panel)
    ack_directory = _capture_ack(
        tmp_path, execution_path, snapshot_id="early", remote_ack=109.5,
    )
    # The later snapshot is deliberately unacknowledged.  Its absence from
    # the ACK directory cannot be treated as proof that it was unavailable.
    result = PRODUCER.produce_ledger(
        run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
        registered_capture_executions=[execution_path],
        capture_ack_directories=[ack_directory], capture_ack_host="synthetic",
    )
    row = _records(result)[("task-a", SEED)]
    assert row["fractional_top2_credit"] is None
    assert row["ack_banked_fractional_top2_credit"] == 1.0
    assert row["outcome_class"] == "censored_or_insufficient_evidence"
    assert row["capture_ack_missing_or_late_count"] == 1
    # The later unacknowledged snapshot is wrong in this synthetic fixture,
    # so the original latest-publication-by-B score could be zero.  The ACK
    # policy credit is deliberately not described as its lower bound.
    assert result["ack_banking_policy"]["ack_banking_policy_top2_score"] == pytest.approx(1 / 3)
    assert result["ack_banking_policy"]["original_latest_publication_by_budget_score"] is None


def test_capture_ack_rejects_hash_and_host_mismatch(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, _clock_path = _capture_setup(tmp_path, panel)
    ack_directory = _capture_ack(
        tmp_path, execution_path, snapshot_id="early", remote_ack=109.5,
    )
    ack_path = ack_directory / "early.json"
    value = json.loads(ack_path.read_text(encoding="utf-8"))
    value["input_snapshot"]["submission_sha256"] = "f" * 64
    # Recompute the receipt hash so the test reaches artifact binding rather
    # than merely exercising the ACK self-hash check.
    unhashed = dict(value)
    unhashed.pop("ack_sha256", None)
    value["ack_sha256"] = PRODUCER._sha256_bytes(PRODUCER._capture_ack_json_bytes(unhashed))
    _write(ack_path, value)
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="submission_sha256 binding mismatch"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            registered_capture_executions=[execution_path],
            capture_ack_directories=[ack_directory], capture_ack_host="synthetic",
        )

    # Restore a valid ACK and verify that an unexpected SSH identity is also
    # rejected before any ledger is produced.
    ack_directory = _capture_ack(
        tmp_path, execution_path, snapshot_id="early", remote_ack=109.5,
    )
    value = json.loads((ack_directory / "early.json").read_text(encoding="utf-8"))
    value["remote_clock_sample"]["ssh_host"] = "other-host"
    unhashed = dict(value)
    unhashed.pop("ack_sha256", None)
    value["ack_sha256"] = PRODUCER._sha256_bytes(PRODUCER._capture_ack_json_bytes(unhashed))
    _write(ack_directory / "early.json", value)
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="SSH host mismatch"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            registered_capture_executions=[execution_path],
            capture_ack_directories=[ack_directory], capture_ack_host="synthetic",
        )


def test_capture_ack_mode_rejects_offset_receipt_and_requires_explicit_host(tmp_path: Path):
    panel_path, panel = _panel(tmp_path)
    panel_path, run, execution_path, clock_path = _capture_setup(tmp_path, panel)
    ack_directory = _capture_ack(
        tmp_path, execution_path, snapshot_id="early", remote_ack=109.5,
    )
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="requires --capture-ack-host"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            registered_capture_executions=[execution_path],
            capture_ack_directories=[ack_directory],
        )
    with pytest.raises(PRODUCER.OutcomeLedgerError, match="cannot be combined"):
        PRODUCER.produce_ledger(
            run_roots=[run], panel_manifest=panel_path, solutions_path=_solutions(tmp_path),
            registered_capture_executions=[execution_path], capture_clock_receipts=[clock_path],
            capture_ack_directories=[ack_directory], capture_ack_host="synthetic",
        )
