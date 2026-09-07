from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_nvarc_groupwise_support_strata_frontier import (  # noqa: E402
    EXPECTED_ARMS,
    candidate_accuracy,
    score,
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def test_expected_frontier_separates_weight_and_id_effects() -> None:
    assert {
        "original_no_id",
        "continued_no_id",
        "continued_factorized_model_no_id",
        "continued_factorized_fresh_projected_ids",
    } == EXPECTED_ARMS


def test_independent_cell_accuracy_rejects_shape_mismatch() -> None:
    assert candidate_accuracy([[1, 2]], [[1, 0]]) == (0.5, True)
    assert candidate_accuracy([[1], [2]], [[1, 0]]) == (0.0, False)


def test_independent_score_uses_best_of_two() -> None:
    submission = {
        "a": [{"attempt_1": [[0]], "attempt_2": [[1]]}],
        "b": [{"attempt_1": [[1, 0]], "attempt_2": [[0, 0]]}],
    }
    solutions = {"a": [[[1]]], "b": [[[1, 1]]]}
    result = score(submission, solutions, ["a", "b"])
    assert result["exact_tasks"] == ["a"]
    assert result["exact_task_count"] == 1
    assert result["macro_best_attempt_cell_accuracy"] == pytest.approx(0.75)
    assert result["valid_shape_attempts"] == 4


def test_full_verifier_recomputes_frozen_frontier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import verify_nvarc_groupwise_support_strata_frontier as verifier

    root = tmp_path / "frontier"
    challenges = tmp_path / "challenges.json"
    solutions = tmp_path / "solutions.json"
    selection = tmp_path / "selection.json"
    long_verification = tmp_path / "long_verification.json"
    projection = tmp_path / "projection.pt"
    write_json(
        challenges,
        {
            "a": {"train": [{}, {}], "test": [{"input": [[0]]}]},
            "b": {"train": [{}, {}], "test": [{"input": [[0]]}]},
        },
    )
    write_json(solutions, {"a": [[[1]]], "b": [[[1]]]})
    write_json(selection, {
        "status": "verified",
        "no_id": {"steps": 256, "lora_learning_rate": 0.002},
        "fresh_id": {
            "steps": 128,
            "prompt_steps": 8,
            "lora_learning_rate": 0.002,
            "prompt_learning_rate": 0.03,
        },
    })
    write_json(long_verification, {"status": "verified"})
    projection.write_bytes(b"projection")
    models = {}
    for key in ("MODEL_ORIGINAL", "MODEL_NO_ID", "MODEL_FACTORIZED"):
        model = tmp_path / key
        write_json(model / "config.json", {"model": key})
        weights = model / "model.safetensors"
        weights.write_bytes(key.encode())
        write_json(
            model / "SHA256_MANIFEST.json",
            [{"path": weights.name, "bytes": weights.stat().st_size, "sha256": verifier.sha256(weights)}],
        )
        models[key] = {
            "path": str(model),
            "config_sha256": verifier.sha256(model / "config.json"),
            "manifest_path": str(model / "SHA256_MANIFEST.json"),
            "manifest_sha256": verifier.sha256(model / "SHA256_MANIFEST.json"),
        }
    inputs = {}
    for key in ("EVALUATOR", "PROJECTED_EVALUATOR", "AUDITOR", "MERGER", "ANALYZER", "VERIFIER"):
        path = tmp_path / f"{key}.py"
        path.write_text(f"{key}\n", encoding="utf-8")
        inputs[key] = {"path": str(path), "sha256": verifier.sha256(path)}
    prereg = {
        "schema": "nvarc-qwen2b-groupwise-support-strata-preregistration-v1",
        "recipes": {arm: {} for arm in EXPECTED_ARMS},
        "solutions_not_opened_or_hashed": True,
        "grouping_uses": "visible len(task.train) only",
        "selection_path": str(selection),
        "selection_sha256": verifier.sha256(selection),
        "verified_long_run_path": str(long_verification),
        "verified_long_run_sha256": verifier.sha256(long_verification),
        "projection_path": str(projection),
        "projection_sha256": verifier.sha256(projection),
        "models": models,
        "inputs": inputs,
        "challenges_path": str(challenges),
        "challenge_sha256": verifier.sha256(challenges),
        "support_strata": {"2": ["a", "b"]},
        "independent_horizons": {
            "no_id": {"steps": 256, "lora_learning_rate_group30": 0.002},
            "fresh_id": {
                "steps": 128,
                "prompt_steps": 8,
                "lora_learning_rate_group30": 0.002,
                "prompt_learning_rate_group30": 0.03,
            },
        },
    }
    write_json(root / "frontier_config.json", prereg)
    records = []
    for arm in sorted(EXPECTED_ARMS):
        projected = arm == "continued_factorized_fresh_projected_ids"
        submission = {task: [{"attempt_1": [[1 if projected else 0]], "attempt_2": [[0]]}] for task in ("a", "b")}
        arm_root = root / arm
        write_json(arm_root / "submission.json", submission)
        expected_steps = 128 if projected else 256
        prompt_lr = 0.002 if projected else 0.0
        result = {
            "schema": "nvarc-groupwise-support-strata-merged-v1",
            "status": "complete",
            "task_ids": ["a", "b"],
            "score": None,
            "score_receipt": None,
            "submission_sha256": verifier.sha256(arm_root / "submission.json"),
            "global_optimizer_updates": expected_steps,
            "task_update_contributions": expected_steps * 2,
            "training_examples": expected_steps * 2,
            "ttt_seconds": 20.0 if projected else 10.0,
            "decode_seconds": 30.0,
            "stratum_learning_rates": {
                "2": {
                    "prompt_learning_rate": prompt_lr,
                    "lora_learning_rate": 0.00013333333333333334,
                }
            },
            "matched_recipe": {
                "prompt_enabled": projected,
                "conditioning_checkpoint_sha256": verifier.sha256(projection) if projected else None,
                "prompt_steps": 8 if projected else 0,
                "steps_per_group": expected_steps,
                "conditioning_projection_trainable": False if projected else None,
            },
        }
        write_json(arm_root / "result.json", result)
        write_json(
            arm_root / "strata/support_2/result.json",
            {
                "group_reports": [{
                    "optimizer_steps": expected_steps,
                    "task_view_pair_example_counts": {
                        task: {str(view): {"0": 1, "1": 1} for view in range(4)}
                        for task in ("a", "b")
                    },
                }]
            },
        )
        write_json(
            arm_root / "prediction_audit.json",
            {
                "status": "verified_prediction_only",
                "score_state": None,
                "result_sha256": verifier.sha256(arm_root / "result.json"),
                "submission_sha256": verifier.sha256(arm_root / "submission.json"),
            },
        )
        (arm_root / "COMPLETE").touch()
        records.append(
            {
                "arm": arm,
                "ttt_seconds": result["ttt_seconds"],
                "score": verifier.score(submission, json.loads(solutions.read_text()), ["a", "b"]),
            }
        )
    analysis = {
        "status": "complete",
        "solutions_opened_after_frontier_complete": True,
        "prediction_only_required": True,
        "preregistration_sha256": verifier.sha256(root / "frontier_config.json"),
        "solutions_sha256": verifier.sha256(solutions),
        "task_ids": ["a", "b"],
        "selected_arm": "continued_factorized_fresh_projected_ids",
        "records": records,
    }
    write_json(root / "analysis.json", analysis)
    (root / "FRONTIER_COMPLETE").touch()
    (root / "ANALYSIS_COMPLETE").touch()
    output = root / "verification/final_verification.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify", "--root", str(root), "--solutions", str(solutions), "--output", str(output)],
    )
    assert verifier.main() == 0
    verified = json.loads(output.read_text())
    assert verified["status"] == "verified"
    assert verified["selected_arm"] == "continued_factorized_fresh_projected_ids"
    assert verified["scores"][verified["selected_arm"]]["exact_task_count"] == 2
