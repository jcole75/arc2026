"""CPU-only tests for the prepare-only pseudocode handoff ablation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pytest
from scripts.prepare_opencode_pseudocode_handoff_ablation import (
    EXCLUDED_SENTINEL,
    EXCLUDED_TASK_ID,
    RUNTIME_TARGET_SECONDS,
    TEACHER_CHARGE_SECONDS,
    actual_command,
    build_full_handoff,
    normalize_command,
    patch_driver,
    sha256_file,
    verify_manifest,
)


ARCHIVE_ROOT = Path("/media/jcole75/8T/arc2026-runs")
PAIR_ROOT = ARCHIVE_ROOT / "opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909"
CONTROL_ID = "opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909_control"
HANDOFF_ID = "opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909_handoff"


def _prepared_bundle(run_id: str) -> Path:
    path = ARCHIVE_ROOT / run_id / "bundle"
    if not path.is_dir():
        pytest.skip(f"prepare-only 8T bundle is unavailable: {path}")
    return path


def _synthetic_panel(tmp_path: Path) -> tuple[Path, Path]:
    panel = {}
    eligible = [f"task{i:02d}" for i in range(14)]
    for index, task_id in enumerate(eligible):
        test_count = 2 if index < 7 else 1
        panel[task_id] = {
            "train": [{"input": [[1]], "output": [[1]]}],
            "test": [{"input": [[0]]} for _ in range(test_count)],
        }
    panel[EXCLUDED_TASK_ID] = {
        "train": [{"input": [[1]], "output": [[1]]}],
        "test": [{"input": [[0]]}, {"input": [[0]]}],
    }
    panel_path = tmp_path / "challenges.json"
    panel_path.write_text(json.dumps(panel, sort_keys=True), encoding="utf-8")
    entries = [
        {
            "task_id": task_id,
            "pseudocode": "Move each nonzero cell one position to the right.",
            "pseudocode_sha256": hashlib.sha256(
                b"Move each nonzero cell one position to the right."
            ).hexdigest(),
        }
        for task_id in sorted(eligible)
    ]
    handoff = {
        "schema": "opencode-rlm-pseudocode-handoff-v1",
        "version": 1,
        "panel_sha256": "0" * 64,
        "task_digest": "1" * 64,
        "coverage": 14,
        "teacher": {
            "model_family": "test",
            "model_id": "test",
            "endpoint": "http://127.0.0.1:8007",
            "seed": 20260910,
            "prompt_sha256": "2" * 64,
            "rlm_config_sha256": "3" * 64,
            "helper_journal_sha256": ["4" * 64],
            "teacher_records_sha256": "5" * 64,
        },
        "query_inputs_visible_to_teacher": True,
        "handoff_contains_query_inputs": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "entries": entries,
    }
    handoff_path = tmp_path / "handoff.json"
    handoff_path.write_text(json.dumps(handoff), encoding="utf-8")
    return panel_path, handoff_path


def test_full_handoff_preserves_full_denominator_and_adds_only_sentinel(tmp_path):
    panel, cohort = _synthetic_panel(tmp_path)
    _payload, raw, meta = build_full_handoff(panel, cohort)
    payload = json.loads(raw)
    assert payload["coverage"] == 15
    assert [entry["task_id"] for entry in payload["entries"]] == sorted(
        json.loads(panel.read_text())
    )
    sentinel = next(row for row in payload["entries"] if row["task_id"] == EXCLUDED_TASK_ID)
    assert sentinel["pseudocode"] == EXCLUDED_SENTINEL
    assert meta["real_entry_count"] == 14
    assert meta["sentinel_entry_count"] == 1
    assert meta["full_handoff_sha256"] == hashlib.sha256(raw).hexdigest()


def test_driver_patch_is_strict_and_adds_one_common_filter_and_treatment_flag(tmp_path):
    source = (
        Path("/media/jcole75/8T/arc2026-runs")
        / "opencode_rlm_27b_autonomous_random15_20260908/bundle_dispatch/scripts/run_rlm_vision_pair.py"
    )
    if not source.is_file():
        pytest.skip(f"frozen source is unavailable: {source}")
    patched = tmp_path / "run_rlm_vision_pair.py"
    shutil.copy2(source, patched)
    receipt = patch_driver(patched)
    text = patched.read_text()
    assert receipt["baseline_sha256"] == "5c86a97833eddbb99a90b2ca229b6cf36114da171cea851db8205ddb6496c4a1"
    assert text.count("def pseudocode_handoff_ablation_arguments") == 1
    assert text.count("run.extend(pseudocode_handoff_ablation_arguments(plan, arm, bundle))") == 3
    assert "pseudocode_handoff_ablation_arguments" in text


def test_prepared_pair_commands_and_manifests_are_frozen():
    control = _prepared_bundle(CONTROL_ID)
    treatment = _prepared_bundle(HANDOFF_ID)
    cp = json.loads((control / "PLAN.json").read_text())
    tp = json.loads((treatment / "PLAN.json").read_text())
    cc = json.loads((control / "COMMANDS.json").read_text())
    tc = json.loads((treatment / "COMMANDS.json").read_text())

    assert cp["status_at_freeze"] == tp["status_at_freeze"] == "prepared_not_dispatched"
    assert cp["predecessor"] is None and tp["predecessor"] is None
    assert cp["original_task_denominator"] == tp["original_task_denominator"] == 15
    assert cp["eligible_task_count"] == tp["eligible_task_count"] == 14
    assert cp["eligible_query_count"] == tp["eligible_query_count"] == 21
    assert cp["excluded_task_ids"] == tp["excluded_task_ids"] == [EXCLUDED_TASK_ID]
    assert cp["pseudocode_handoff_sha256"] == tp["pseudocode_handoff_sha256"]
    assert cp["arms"][0]["pseudocode_handoff"] is False
    assert tp["arms"][0]["pseudocode_handoff"] is True
    assert "--pseudocode-handoff" not in cc["argv"]
    assert tc["argv"].count("--pseudocode-handoff") == 1
    assert cc["argv"].count("--allowed-task-ids") == 1
    assert tc["argv"].count("--allowed-task-ids") == 1
    assert cp["runtime_target_reachable"] is False
    assert cp["dispatch_recommendation"] == "do_not_dispatch_for_runtime_target"
    assert TEACHER_CHARGE_SECONDS > RUNTIME_TARGET_SECONDS
    assert actual_command(control) == cc["argv"]
    assert actual_command(treatment) == tc["argv"]
    assert normalize_command(cc["argv"], cp) == normalize_command(
        tc["argv"], tp, drop_handoff=True
    )
    assert len(verify_manifest(control)) == len(verify_manifest(treatment))
    assert sha256_file(control / "handoff_full15.json") == cp["pseudocode_handoff_sha256"]
    assert all(
        not (root / marker).exists()
        for root in (control.parent, treatment.parent)
        for marker in ("QUEUED", "STARTED", "DISPATCH_RECEIPT.json", "TERMINAL", "COMPLETED")
    )


def test_runtime_instrumentation_is_present_without_payload_emission():
    bundle = _prepared_bundle(CONTROL_ID)
    observer = bundle / "scripts/analyze_opencode_source_delivery_timing.py"
    assert observer.is_file()
    plan = json.loads((bundle / "PLAN.json").read_text())
    assert plan["first_solver_write_instrumentation"]["payloads_emitted"] is False
    assert plan["first_solver_write_instrumentation"]["event_relative_path"].endswith(
        "solver.events.jsonl"
    )
