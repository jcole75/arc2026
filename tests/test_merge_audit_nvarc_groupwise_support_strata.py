from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import merge_audit_nvarc_groupwise_support_strata as merger  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def make_stratum(
    root: Path,
    challenges_path: Path,
    support_count: int,
    task_ids: list[str],
) -> None:
    run = root / f"support_{support_count}"
    common = {
        "model": "/model",
        "challenge_sha256": merger.sha256(challenges_path),
        "task_ids": task_ids,
        "task_group_size": len(task_ids),
        "mode": "factorized",
        "prompt_enabled": True,
        "injection": "additive",
        "decode_view_count": 128,
        "training_view_count": 4,
        "virtual_tokens": 1,
        "steps_per_group": 8,
        "prompt_learning_rate": 0.01,
        "prompt_steps": 4,
        "lora_learning_rate": 0.002,
        "lora_r": 16,
        "lora_alpha": 16,
        "decode_batch_size": 64,
        "max_new_tokens": 920,
        "seed": 42,
        "conditioning_checkpoint_sha256": "a" * 64,
        "conditioning_reuse_contract": "fresh zero low-rank rows",
        "conditioning_projection_trainable": False,
        "base_groupwise_evaluator_sha256": "b" * 64,
        "projected_groupwise_wrapper_sha256": "c" * 64,
        "label_safety": {
            "solutions_argument_supported": False,
            "test_outputs_read": False,
            "grouping_uses_labels": False,
            "predictions_finalized_before_external_scoring": True,
        },
    }
    config = dict(common)
    result = {
        **common,
        "status": "complete",
        "score": None,
        "score_receipt": None,
        "group_reports": [
            {
                "task_ids": task_ids,
                "physical_batch_size": len(task_ids),
                "optimizer_steps": 8,
                "training_examples": 8 * len(task_ids),
                "ttt_seconds": 10.0,
                "decode_seconds": 20.0,
                "ttt_peak_allocated_bytes": 100,
                "decode_peak_allocated_bytes": 200,
            }
        ],
    }
    submission = {task_id: [{"attempt_1": [[1]], "attempt_2": [[2]]}] for task_id in task_ids}
    write_json(run / "config.json", config)
    write_json(run / "submission.json", submission)
    result["submission_sha256"] = merger.sha256(run / "submission.json")
    write_json(run / "result.json", result)
    write_json(
        run / "prediction_audit.json",
        {
            "status": "verified_prediction_only",
            "score_state": None,
            "config_sha256": merger.sha256(run / "config.json"),
            "result_sha256": merger.sha256(run / "result.json"),
            "submission_sha256": merger.sha256(run / "submission.json"),
        },
    )
    (run / "COMPLETE").touch()


def fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    challenges = {
        "a": {"train": [{}, {}], "test": [{"input": [[0]]}]},
        "b": {"train": [{}, {}], "test": [{"input": [[0]]}]},
        "c": {"train": [{}, {}, {}], "test": [{"input": [[0]]}]},
    }
    challenge_path = tmp_path / "challenges.json"
    write_json(challenge_path, challenges)
    run_root, output = tmp_path / "runs", tmp_path / "merged"
    make_stratum(run_root, challenge_path, 2, ["a", "b"])
    make_stratum(run_root, challenge_path, 3, ["c"])
    return run_root, challenge_path, output


def test_merges_complete_label_safe_partition(tmp_path: Path) -> None:
    run_root, challenges, output = fixture(tmp_path)
    audit = merger.merge(run_root, challenges, output)
    result = json.loads((output / "result.json").read_text())
    assert audit["status"] == "verified_prediction_only"
    assert audit["support_counts"] == {"2": 2, "3": 1}
    assert result["global_optimizer_updates"] == 16
    assert result["task_update_contributions"] == 24
    assert result["training_examples"] == 24
    assert set(json.loads((output / "submission.json").read_text())) == {"a", "b", "c"}
    assert (output / "COMPLETE").is_file()


def test_rejects_support_count_partition_drift(tmp_path: Path) -> None:
    run_root, challenges, output = fixture(tmp_path)
    config = json.loads((run_root / "support_2/config.json").read_text())
    config["task_ids"] = ["b", "a"]
    write_json(run_root / "support_2/config.json", config)
    audit = json.loads((run_root / "support_2/prediction_audit.json").read_text())
    audit["config_sha256"] = merger.sha256(run_root / "support_2/config.json")
    write_json(run_root / "support_2/prediction_audit.json", audit)
    with pytest.raises(ValueError, match="config task drift"):
        merger.merge(run_root, challenges, output)


def test_rejects_recipe_drift_across_strata(tmp_path: Path) -> None:
    run_root, challenges, output = fixture(tmp_path)
    result = json.loads((run_root / "support_3/result.json").read_text())
    result["prompt_steps"] = 5
    write_json(run_root / "support_3/result.json", result)
    audit = json.loads((run_root / "support_3/prediction_audit.json").read_text())
    audit["result_sha256"] = merger.sha256(run_root / "support_3/result.json")
    write_json(run_root / "support_3/prediction_audit.json", audit)
    with pytest.raises(ValueError, match="recipe drift"):
        merger.merge(run_root, challenges, output)


def test_records_group_scaled_learning_rates(tmp_path: Path) -> None:
    run_root, challenges, output = fixture(tmp_path)
    for name in ("config.json", "result.json"):
        path = run_root / f"support_3/{name}"
        payload = json.loads(path.read_text())
        payload["prompt_learning_rate"] = 0.003
        payload["lora_learning_rate"] = 0.0002
        write_json(path, payload)
    audit_path = run_root / "support_3/prediction_audit.json"
    audit = json.loads(audit_path.read_text())
    audit["config_sha256"] = merger.sha256(run_root / "support_3/config.json")
    audit["result_sha256"] = merger.sha256(run_root / "support_3/result.json")
    write_json(audit_path, audit)
    merger.merge(run_root, challenges, output)
    result = json.loads((output / "result.json").read_text())
    assert result["stratum_learning_rates"]["3"] == {
        "prompt_learning_rate": 0.003,
        "lora_learning_rate": 0.0002,
    }


def test_rejects_challenge_test_labels(tmp_path: Path) -> None:
    run_root, challenges, output = fixture(tmp_path)
    payload = json.loads(challenges.read_text())
    payload["a"]["test"][0]["output"] = [[1]]
    write_json(challenges, payload)
    with pytest.raises(ValueError, match="test output"):
        merger.merge(run_root, challenges, output)
