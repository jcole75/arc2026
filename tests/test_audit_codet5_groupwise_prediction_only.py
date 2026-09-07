from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_codet5_groupwise_prediction_only import audit  # noqa: E402
from model_artifact_manifest import create_manifest  # noqa: E402
from run_codet5_large_holdout_ttt import sha256  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def completed_fixture(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / "model"
    model.mkdir()
    for name, data in {
        "config.json": b"{}",
        "pytorch_model.bin": b"weights",
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
    }.items():
        (model / name).write_bytes(data)
    manifest = create_manifest(model)
    manifest_path = tmp_path / "model-manifest.json"
    write_json(manifest_path, manifest)
    challenges = {
        "task": {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[3]], "output": [[4]]},
            ],
            "test": [{"input": [[5]]}],
        }
    }
    challenge_path = tmp_path / "challenges.json"
    write_json(challenge_path, challenges)
    run = tmp_path / "run"
    run.mkdir()
    snapshot = run / "source_snapshot" / "scripts" / "runner.py"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("# frozen\n")
    config = {
        "schema": "arc2026.codet5-groupwise-input-only-task-id.v1",
        "model": str(model.resolve()),
        "model_manifest": str(manifest_path.resolve()),
        "model_manifest_sha256": sha256(manifest_path),
        "verified_model_files": manifest["files"],
        "source_receipt": {
            "scripts/runner.py": {
                "source": "/original/runner.py",
                "snapshot": "source_snapshot/scripts/runner.py",
                "bytes": snapshot.stat().st_size,
                "sha256": sha256(snapshot),
            }
        },
        "challenges": str(challenge_path.resolve()),
        "challenge_sha256": sha256(challenge_path),
        "task_ids": ["task"],
        "support_counts": {"task": 2},
        "label_safety": {
            "solutions_argument_supported": False,
            "solution_environment_names_removed": [],
            "test_outputs_rejected": True,
            "predictions_scored_externally_after_completion": True,
        },
    }
    write_json(run / "config.json", config)
    write_json(
        run / "submission.json",
        {"task": [{"attempt_1": [[1]], "attempt_2": [[2]]}]},
    )
    result = {
        "schema": config["schema"],
        "status": "complete",
        "task_ids": ["task"],
        "challenge_sha256": sha256(challenge_path),
        "config_sha256": sha256(run / "config.json"),
        "model_manifest_sha256": sha256(manifest_path),
        "submission_sha256": sha256(run / "submission.json"),
        "score": None,
        "score_receipt": None,
        "label_safety": config["label_safety"],
        "task_count": 1,
        "query_count": 1,
        "decode_view_count": 2,
        "group_reports": [
            {
                "group_index": 0,
                "task_ids": ["task"],
                "optimizer_steps": 2,
                "physical_batch_size": 2,
                "training_examples": 4,
                "training_examples_per_task": 4,
                "ttt_seconds": 1.0,
                "decode_seconds": 1.0,
                "ttt_peak_allocated_bytes": 1,
                "decode_peak_allocated_bytes": 1,
                "task_view_pair_example_counts": {
                    "task": {
                        "0": {"0": 1, "1": 1},
                        "1": {"0": 1, "1": 1},
                    }
                },
                "requested_decode_attempts": 2,
                "valid_decode_attempts": 1,
                "tasks": [
                    {
                        "task_id": "task",
                        "query_count": 1,
                        "requested_views": 2,
                        "valid_views": 1,
                        "decode_tokens_sha256": "a" * 64,
                    }
                ],
            }
        ],
    }
    write_json(run / "result.json", result)
    (run / "COMPLETE").write_text("complete\n")
    return run, challenge_path


def test_positive_prediction_only_audit(tmp_path: Path) -> None:
    run, challenges = completed_fixture(tmp_path)
    receipt = audit(run, challenges)
    assert receipt["status"] == "verified_prediction_only"
    assert receipt["total_training_examples"] == 4
    assert receipt["requested_decode_attempts"] == 2
    assert receipt["score_state"] is None


def test_audit_rejects_scored_result(tmp_path: Path) -> None:
    run, challenges = completed_fixture(tmp_path)
    result_path = run / "result.json"
    result = json.loads(result_path.read_text())
    result["score"] = {"exact": 1}
    write_json(result_path, result)
    with pytest.raises(ValueError, match="scored"):
        audit(run, challenges)


def test_audit_rejects_challenge_test_label(tmp_path: Path) -> None:
    run, challenges = completed_fixture(tmp_path)
    payload = json.loads(challenges.read_text())
    payload["task"]["test"][0]["output"] = [[9]]
    write_json(challenges, payload)
    with pytest.raises(ValueError, match="challenge hash mismatch"):
        audit(run, challenges)
