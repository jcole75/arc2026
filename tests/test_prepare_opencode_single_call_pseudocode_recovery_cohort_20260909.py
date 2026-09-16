import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import prepare_opencode_single_call_pseudocode_recovery_cohort_20260909 as recovery
from scripts.opencode_rlm_pseudocode_handoff import load_handoff
from scripts.run_rlm_pseudocode_crossmodel_queue import validate_plan
from scripts.validate_rlm_recovered_handoff import validate_recovery


SOURCE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_single_call_teacher_coders_random15_20260909_importfix2/bundle"
)


pytestmark = pytest.mark.skipif(not SOURCE.is_dir(), reason="frozen importfix2 bundle is unavailable")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _teacher_fixture(tmp_path: Path, *, accepted: tuple[str, ...] = ("16b78196", "2d0172a1")):
    source = tmp_path / "source"
    shutil.copytree(SOURCE, source)
    panel_path = source / "challenges.json"
    panel = json.loads(panel_path.read_text())
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    records = {}
    for index, task_id in enumerate(sorted(panel)):
        task_root = teacher / task_id
        (task_root / "workspace").mkdir(parents=True)
        started = 100.0 + index
        finished = 200.0 + index
        pseudo = "Apply the same general transformation to every grid while preserving dimensions.\n"
        if task_id in accepted:
            artifact = task_root / "workspace" / "pseudocode.txt"
            artifact.write_text(pseudo, encoding="utf-8")
            (task_root / "response.raw.json").write_text("{}\n", encoding="utf-8")
            record = {
                "schema": "opencode-single-call-pseudocode-teacher-task-v1",
                "task_id": task_id,
                "status": "complete",
                "request_started_unix": started,
                "response_received_unix": finished,
                "seconds": finished - started,
                "endpoint": "http://127.0.0.1:8007",
                "model_id": "qwen38-nvfp4",
                "seed": 20260910,
                "request": {"thinking_token_budget": None},
                "response": {
                    "raw_path": str(task_root / "response.raw.json"),
                    "raw_sha256": _sha(task_root / "response.raw.json"),
                    "finish_reason": "stop",
                    "content": pseudo,
                    "usage": {"prompt_tokens": 10 + index, "completion_tokens": 5},
                },
                "teacher_artifact": {
                    "path": str(artifact),
                    "sha256": _sha(artifact),
                    "validated": True,
                },
                "query_labels_deployed": False,
                "query_outputs_available": False,
                "error": None,
            }
        else:
            record = {
                "schema": "opencode-single-call-pseudocode-teacher-task-v1",
                "task_id": task_id,
                "status": "rejected",
                "request_started_unix": started,
                "response_received_unix": finished,
                "seconds": finished - started,
                "endpoint": "http://127.0.0.1:8007",
                "model_id": "qwen38-nvfp4",
                "seed": 20260910,
                "request": {"thinking_token_budget": None},
                "response": {
                    "finish_reason": "length",
                    "content": "truncated content must never enter a handoff",
                    "usage": {"prompt_tokens": 10 + index, "completion_tokens": 32768},
                },
                "teacher_artifact": None,
                "query_labels_deployed": False,
                "query_outputs_available": False,
                "error": "non-natural finish_reason='length'",
            }
        records[task_id] = record
        (task_root / "result.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    panel_sha = _sha(panel_path)
    digest = hashlib.sha256(
        json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    record_file = {
        "schema": "opencode-single-call-pseudocode-teacher-panel-v1",
        "panel_sha256": panel_sha,
        "task_digest": digest,
        "task_count": len(panel),
        "tasks": records,
        "query_labels_deployed": False,
        "query_outputs_available": False,
    }
    (teacher / "records.json").write_text(json.dumps(record_file) + "\n", encoding="utf-8")
    final = {
        "schema": "opencode-single-call-pseudocode-teacher-panel-v1",
        "status": "failed" if len(accepted) < len(panel) else "complete",
        "panel_sha256": panel_sha,
        "task_digest": digest,
        "task_count": len(panel),
        "model_id": "qwen38-nvfp4",
        "model_family": "Qwen3.8-27B NVFP4",
        "endpoint": "http://127.0.0.1:8007",
        "seed": 20260910,
        "context_size": 65536,
        "output_limit": 32768,
        "query_labels_deployed": False,
        "query_outputs_available": False,
    }
    (teacher / "RESULT.json").write_text(json.dumps(final) + "\n", encoding="utf-8")
    clock = teacher / "teacher_clock.json"
    clock.write_text(
        json.dumps(
            {
                "stage": "teacher27",
                "container_create_invoked_unix": 90.0,
                "generation_started_unix": 95.0,
                "generation_finished_unix": 250.0,
                "terminal_unix": 260.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return source, teacher, clock, panel


def _args(source, teacher, clock, output, **overrides):
    values = {
        "source_bundle": source,
        "teacher_output": teacher,
        "teacher_clock": clock,
        "output": output,
        "run_id": "single_call_recovery_fixture",
        "remote_output": "/lambda/nfs/east-3/arc2026-drm/runs/single_call_recovery_fixture",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_prepare_builds_strict_subset_bundle_and_full_denominator(tmp_path):
    source, teacher, clock, panel = _teacher_fixture(tmp_path)
    source_manifest_before = _sha(source / "SHA256SUMS")
    output = tmp_path / "prepared"
    receipt = recovery.prepare(_args(source, teacher, clock, output))

    assert receipt["status"] == "prepared_not_run"
    assert receipt["included_task_ids"] == ["16b78196", "2d0172a1"]
    assert len(receipt["excluded_task_reasons"]) == 13
    assert receipt["original_task_denominator"] == 15
    assert receipt["teacher_charge"]["task_count"] == 15
    assert set(receipt["teacher_charge"]["task_ids"]) == set(panel)
    assert receipt["preserved_seed"] == 20260910
    assert receipt["preserved_import_fix_revision"] == "importfix2"
    assert _sha(source / "SHA256SUMS") == source_manifest_before

    bundle = output / "bundle"
    plan = json.loads((bundle / "PLAN.json").read_text())
    assert "teacher_mode" not in plan
    assert plan["stage_order"] == ["coder27", "coder9"]
    assert plan["task_count"] == 2
    assert plan["query_count"] == sum(len(panel[key]["test"]) for key in receipt["included_task_ids"])
    assert plan["host_scoring"]["original_task_denominator"] == 15
    assert plan["host_scoring"]["excluded_task_ids"] == sorted(receipt["excluded_task_reasons"])
    assert plan["seed"] == 20260910
    assert plan["import_fix_revision"] == "importfix2"
    validate_plan(plan)

    subset = json.loads((bundle / "challenges.json").read_text())
    assert set(subset) == set(receipt["included_task_ids"])
    baseline = json.loads((bundle / "empty_baseline.json").read_text())
    assert set(baseline) == set(subset)
    handoff = load_handoff(bundle / "handoff.json", bundle / "challenges.json")
    assert handoff["coverage"] == len(subset)
    handoff_text = (bundle / "handoff.json").read_text()
    assert "truncated content must never enter" not in handoff_text

    recovery_spec = plan["recovery_cohort"]
    recovery_plan = {"_bundle": str(bundle), "challenges": "challenges.json", "recovery_cohort": recovery_spec}
    validated = validate_recovery(recovery_plan)
    assert validated["original_task_denominator"] == 15
    assert validated["coder_cohort_tasks"] == 2
    assert len(validated["excluded_task_ids"]) == 13


def test_zero_eligible_is_terminal_without_empty_coder_bundle(tmp_path):
    source, teacher, clock, panel = _teacher_fixture(tmp_path, accepted=())
    output = tmp_path / "zero"
    receipt = recovery.prepare(_args(source, teacher, clock, output, run_id="zero_recovery_fixture"))

    assert receipt["status"] == "zero_coverage_terminal"
    assert receipt["included_task_ids"] == []
    assert receipt["teacher_charge"]["task_count"] == 15
    assert (output / "ZERO_COVERAGE.json").is_file()
    assert not (output / "bundle").exists()
    assert not list(output.rglob("empty_baseline.json"))


def test_completed_status_with_length_finish_is_excluded(tmp_path):
    source, teacher, clock, _panel = _teacher_fixture(tmp_path, accepted=("16b78196",))
    records_path = teacher / "records.json"
    records = json.loads(records_path.read_text())
    bad = records["tasks"]["16b78196"]
    bad["status"] = "complete"
    bad["response"]["finish_reason"] = "length"
    records_path.write_text(json.dumps(records) + "\n")
    output = tmp_path / "length"
    receipt = recovery.prepare(_args(source, teacher, clock, output, run_id="length_recovery_fixture"))
    assert "16b78196" in receipt["excluded_task_reasons"]
    assert receipt["included_task_ids"] == []
    assert receipt["status"] == "zero_coverage_terminal"


def test_direct_script_subprocess_builds_recovery_bundle(tmp_path):
    source, teacher, clock, _panel = _teacher_fixture(tmp_path, accepted=("16b78196",))
    output = tmp_path / "subprocess"
    script = Path(__file__).resolve().parents[1] / "scripts" / (
        "prepare_opencode_single_call_pseudocode_recovery_cohort_20260909.py"
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--source-bundle",
            str(source),
            "--teacher-output",
            str(teacher),
            "--teacher-clock",
            str(clock),
            "--output",
            str(output),
            "--run-id",
            "subprocess_recovery_fixture",
        ],
        cwd=script.parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    receipt = json.loads(completed.stdout)
    assert receipt["status"] == "prepared_not_run"
    assert receipt["included_task_ids"] == ["16b78196"]
    plan = json.loads((output / "bundle" / "PLAN.json").read_text())
    assert plan["stage_order"] == ["coder27", "coder9"]
    assert "teacher_mode" not in plan
