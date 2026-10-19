from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_nvarc_opencode_l4_audit_20260922 as analyzer  # noqa: E402


def _write_json(root: Path, relative: str, value: object) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def _make_complete_artifacts(root: Path) -> None:
    original = {
        "0934a4d8": [{"attempt_1": [[1]], "attempt_2": [[2]]}],
        "981571dc": [{"attempt_1": [[3]], "attempt_2": [[4]]}],
        "36a08778": [
            {"attempt_1": [[5]], "attempt_2": [[6]]},
            {"attempt_1": [[7]], "attempt_2": [[8]]},
        ],
    }
    original_bytes = (json.dumps(original, sort_keys=True) + "\n").encode()
    raw_sha = hashlib.sha256(original_bytes).hexdigest()
    (root / "nvarc_primary_submission_original.json").write_bytes(original_bytes)

    baseline = {
        "0934a4d8": [{"attempt_1": [[0]], "attempt_2": [[2]]}],
        "981571dc": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
        "36a08778": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[7]], "attempt_2": [[8]]},
        ],
    }
    final = {
        "0934a4d8": [{"attempt_1": [[9]], "attempt_2": [[2]]}],
        "981571dc": [{"attempt_1": [[10]], "attempt_2": [[0]]}],
        "36a08778": [
            {"attempt_1": [[11]], "attempt_2": [[0]]},
            {"attempt_1": [[7]], "attempt_2": [[8]]},
        ],
    }
    _write_json(root, "nvarc_submission.json", baseline)
    _write_json(root, "submission.json", final)

    forced = {
        "mode": "forced_holes_public_panel_execution_check",
        "score_claim": False,
        "original_primary_bytes_sha256": raw_sha,
        "one_slot": {
            "task_id": "0934a4d8",
            "test_index": 0,
            "empty_slots": ["attempt_1"],
            "retained_slots": ["attempt_2"],
        },
        "both_slots": {
            "task_id": "981571dc",
            "test_index": 0,
            "empty_slots": ["attempt_1", "attempt_2"],
        },
        "multi_test_sibling": {
            "task_id": "36a08778",
            "forced_test_index": 0,
            "sibling_test_indices": [1],
            "sibling_test_1_sha256": analyzer._canonical_sha256(original["36a08778"][1]),
        },
    }
    _write_json(root, "nvarc_validation_forced_holes.json", forced)
    _write_json(
        root,
        "nvarc_primary_process_receipt.json",
        {
            "status": "success",
            "process_returncode": 0,
            "starter_returncode": 0,
            "usable_nonzero_grid_count": 6,
            "submission_sha256": raw_sha,
        },
    )

    def slot_row(*, kept: list[str], empty: list[str], values: dict[str, object]) -> dict[str, object]:
        return {
            "kept": kept,
            "empty": empty,
            **{
                attempt: {"grid": values[attempt], "keep": attempt in kept, "occurrences": 1}
                for attempt in ("attempt_1", "attempt_2")
            },
        }

    slots = {
        "0934a4d8": [
            slot_row(kept=["attempt_2"], empty=["attempt_1"], values={"attempt_1": [[0]], "attempt_2": [[2]]})
        ],
        "981571dc": [
            slot_row(kept=[], empty=["attempt_1", "attempt_2"], values={"attempt_1": [[0]], "attempt_2": [[0]]})
        ],
        "36a08778": [
            slot_row(kept=[], empty=["attempt_1", "attempt_2"], values={"attempt_1": [[0]], "attempt_2": [[0]]}),
            slot_row(kept=["attempt_1", "attempt_2"], empty=[], values={"attempt_1": [[7]], "attempt_2": [[8]]}),
        ],
    }
    _write_json(root, "nvarc_slot_report.json", {"slots": slots})
    _write_json(
        root,
        "opencode_fallback_plan.json",
        {
            "jobs": [
                {
                    "task_id": "0934a4d8",
                    "queries": [{"test_index": 0, "empty_slots": ["attempt_1"]}],
                    "all_test_indices": [0],
                },
                {
                    "task_id": "981571dc",
                    "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
                    "all_test_indices": [0],
                },
                {
                    "task_id": "36a08778",
                    "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
                    "all_test_indices": [0, 1],
                },
            ]
        },
    )

    def record(task_id: str, index: int, attempt_1: object, attempt_2: object) -> dict[str, object]:
        return {
            "task_id": task_id,
            "task_group_id": task_id,
            "test_index": index,
            "attempt_1": attempt_1,
            "attempt_2": attempt_2,
            "error": None,
            "backend": "opencode-code-only-task-group",
            "stages": [
                {
                    "name": "solver",
                    "model_result": {
                        "backend": "opencode",
                        "event_log": "scratch/opencode.events.jsonl",
                        "usage": {"input_tokens": 8, "output_tokens": 3, "reasoning_tokens": 0},
                    },
                    "tool_trace": [{"name": "arc_training_repl"}],
                }
            ],
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
                "task_test_count": 2 if task_id == "36a08778" else 1,
            },
        }

    records = [
        record("0934a4d8", 0, [[9]], [[2]]),
        record("981571dc", 0, [[10]], [[0]]),
        record("36a08778", 0, [[11]], [[0]]),
    ]
    _write_json(
        root,
        "competition/records.json",
        {
            "protocol": "nvarc-primary-task-grouped-opencode-fallback-v5-airv",
            "metadata": {"protocol": "nvarc-opencode-adaptive-two-pass-v1"},
            "merge_stats": {
                "records_used": 3,
                "filled_attempt_1": 3,
                "filled_attempt_2": 0,
                "remaining_empty_slots": 2,
                "retained_nvarc_slots": 3,
                "retained_nvarc_preserved": True,
                "retained_output_sha256": "a" * 64,
            },
            "records": records,
        },
    )

    _write_json(
        root,
        "nvarc_flash_attention_fallback_canary.json",
        {
            "native_available": True,
            "shim_copy_available": True,
            "fallback_max_abs_error": 0.0,
            "shim_copy_max_abs_error": 0.0,
            "all_false_row_max_abs_error": 0.0,
            "native_max_abs_error": 0.0,
            "device": "cuda:0",
        },
    )
    _write_json(root, "PROOT_CPU_PROBE.json", {"returncode": 0, "stdout": '{"path_denials": {"outside": "denied"}}'})
    _write_json(
        root, "PROOT_PYTHON_PROBE.json", {"returncode": 0, "stdout": "PROOT_PYTHON_RUNTIME_WRITE_DENIED=true\n"}
    )
    _write_json(
        root,
        "PROOT_NATIVE_TOOLS_PROBE.json",
        {
            "probe": {
                "returncode": 0,
                "timed_out": False,
                "validation": {
                    "bash_read_after_start": True,
                    "bash_read_observed_existing_content": True,
                    "native_write_followed_bash": True,
                    "native_write_did_not_require_native_read": True,
                    "native_write_replaced_existing_file": True,
                    "native_write_metadata_exists": True,
                    "native_read_or_edit_used": False,
                },
            }
        },
    )
    _write_json(
        root,
        "PROOT_RLM_BRIDGE_CPU_PROBE.json",
        {
            "returncode": 0,
            "stdout": "PROOT_RLM_BRIDGE_CPU_SMOKE=true\n",
            "stderr": "",
            "rlm_budget_value": "1",
            "network_policy": "outer-offline-loopback-only",
            "query_labels_deployed": False,
        },
    )
    for rank in range(4):
        (root / f"worker{rank}").write_text("Ok\n")

    _write_json(
        root,
        "SERVER_READY.json",
        {"ready_unix": 1.0, "models": {"data": [{"id": "qwen38-l4-tp4-context262144-v2"}]}},
    )
    _write_json(root, "COMPETITION_PHASE.json", {"returncode": 0, "outcome_class": "runner_completed"})
    _write_json(
        root,
        "FINAL_RECEIPT.json",
        {
            "status": "competition_predictions_banked",
            "elapsed_seconds": 120.0,
            "gpu_rows": [{"name": "NVIDIA L4", "index": index} for index in range(4)],
            "server": {"ready_unix": 1.0, "tensor_parallel_size": 4},
            "sandbox": {
                "proot_rlm_bridge_cpu_probe": {
                    "passed": True,
                    "returncode": 0,
                    "rlm_budget_value": "1",
                    "network_policy": "outer-offline-loopback-only",
                    "query_labels_deployed": False,
                }
            },
            "nvarc_primary_original": {
                "path": "/kaggle/working/nvarc_primary_submission_original.json",
                "sha256": raw_sha,
                "score_claim": False,
            },
        },
    )


def test_analyzer_requires_evidence_beyond_notebook_exit(tmp_path):
    _write_json(tmp_path, "FINAL_RECEIPT.json", {"status": "error", "elapsed_seconds": 1.0})
    report = analyzer.analyze(tmp_path)
    assert report["status"] == "pending"
    assert report["complete_gpu_execution"] is False
    assert report["checks"]["notebook_exit"]["status"] == "pass"
    assert report["checks"]["actual_opencode_launches"]["status"] == "missing"


def test_analyzer_accepts_complete_forced_hole_evidence(tmp_path):
    _make_complete_artifacts(tmp_path)
    report = analyzer.analyze(tmp_path)
    assert report["status"] == "complete"
    assert report["complete_gpu_execution"] is True
    assert report["score_claim"] is False
    assert report["checks"]["forced_slot_merge"]["status"] == "pass"
    assert report["checks"]["four_worker_evidence"]["status"] == "pass"


def test_analyzer_rejects_placeholder_as_retained_nvarc_candidate(tmp_path):
    _make_complete_artifacts(tmp_path)
    raw_path = tmp_path / "nvarc_primary_submission_original.json"
    raw = json.loads(raw_path.read_text())
    raw["0934a4d8"][0]["attempt_2"] = [[0]]
    _write_json(tmp_path, raw_path.name, raw)
    report = analyzer.analyze(tmp_path)
    check = report["checks"]["forced_slot_merge"]
    assert check["status"] == "fail"
    assert check["details"]["retained_ok"] is False


def test_analyzer_accepts_saved_kaggle_rank_logs_when_worker_files_are_outside_output(tmp_path):
    _make_complete_artifacts(tmp_path)
    for rank in range(4):
        (tmp_path / f"worker{rank}").unlink()
    log = [
        {"stream_name": "stdout", "data": f"[Rank {rank}] finished group [task{rank}]\n"}
        for rank in range(4)
    ] + [
        {"stream_name": "stdout", "data": f"[Rank {rank}] done!\n"}
        for rank in range(4)
    ]
    _write_json(tmp_path, "nvarc-opencode-l4-audit-20260922.log", log)
    report = analyzer.analyze(tmp_path)
    assert report["status"] == "complete"
    check = report["checks"]["four_worker_evidence"]
    assert check["status"] == "pass"
    assert check["details"]["source"] == "kernel-log-and-primary-receipt"

    log.pop()
    _write_json(tmp_path, "nvarc-opencode-l4-audit-20260922.log", log)
    incomplete = analyzer.analyze(tmp_path)
    assert incomplete["checks"]["four_worker_evidence"]["status"] == "missing"


def test_analyzer_rejects_plan_without_actual_opencode_records(tmp_path):
    _make_complete_artifacts(tmp_path)
    records = tmp_path / "competition/records.json"
    payload = json.loads(records.read_text())
    payload["records"] = []
    records.write_text(json.dumps(payload) + "\n")
    report = analyzer.analyze(tmp_path)
    assert report["status"] == "pending"
    assert report["complete_gpu_execution"] is False
    assert report["checks"]["actual_opencode_launches"]["status"] == "pending"


def test_analyzer_accepts_handoff_root_raw_receipt_with_distinct_run_workdir(tmp_path):
    _make_complete_artifacts(tmp_path)
    (tmp_path / analyzer.RUN_ID).mkdir()
    report = analyzer.analyze(tmp_path)
    assert report["status"] == "complete"
    raw_check = report["checks"]["raw_nvarc_receipt"]
    assert raw_check["status"] == "pass"
    assert raw_check["details"]["path_name_match"] is True
    assert raw_check["details"]["receipt_mapping_ok"] is True


def test_analyzer_rejects_raw_receipt_path_or_sha_mismatch(tmp_path):
    _make_complete_artifacts(tmp_path)
    final_path = tmp_path / "FINAL_RECEIPT.json"
    final = json.loads(final_path.read_text())
    final["nvarc_primary_original"]["path"] = "/kaggle/working/wrong-primary.json"
    final_path.write_text(json.dumps(final) + "\n")
    report = analyzer.analyze(tmp_path)
    assert report["checks"]["raw_nvarc_receipt"]["status"] == "fail"
    assert report["checks"]["raw_nvarc_receipt"]["details"]["path_name_match"] is False


def test_analyzer_requires_positive_generation_usage(tmp_path):
    _make_complete_artifacts(tmp_path)
    records_path = tmp_path / "competition/records.json"
    payload = json.loads(records_path.read_text())
    for record in payload["records"]:
        for stage in record["stages"]:
            stage["model_result"]["usage"] = {"input_tokens": 42, "output_tokens": 0, "reasoning_tokens": 0}
    records_path.write_text(json.dumps(payload) + "\n")
    report = analyzer.analyze(tmp_path)
    assert report["status"] == "pending"
    check = report["checks"]["actual_opencode_launches"]
    assert check["status"] == "pending"
    assert check["details"]["no_generation_tasks"] == list(analyzer.FORCED_TASK_IDS)
