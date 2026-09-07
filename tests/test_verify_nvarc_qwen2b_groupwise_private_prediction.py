from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_nvarc_qwen2b_groupwise_private_prediction as verifier  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def build_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "private"
    challenges = tmp_path / "private_challenges.json"
    write_json(
        challenges,
        {
            task: {
                "train": [
                    {"input": [[0]], "output": [[1]]},
                    {"input": [[2]], "output": [[3]]},
                ],
                "test": [{"input": [[4]]}],
            }
            for task in ("a", "b")
        },
    )
    model = tmp_path / "model"
    write_json(model / "config.json", {"model": "factorized"})
    weights = model / "model.safetensors"
    weights.write_bytes(b"weights")
    write_json(
        model / "SHA256_MANIFEST.json",
        [{"path": weights.name, "bytes": weights.stat().st_size, "sha256": verifier.sha256(weights)}],
    )
    projection = tmp_path / "projection.pt"
    projection.write_bytes(b"projection")
    frontier = tmp_path / "frontier" / "frontier_config.json"
    frontier_payload = {
        "models": {
            key: {
                "path": str(model),
                "config_sha256": verifier.sha256(model / "config.json"),
                "manifest_path": str(model / "SHA256_MANIFEST.json"),
                "manifest_sha256": verifier.sha256(model / "SHA256_MANIFEST.json"),
            }
            for key in ("MODEL_ORIGINAL", "MODEL_NO_ID", "MODEL_FACTORIZED")
        },
        "projection_path": str(projection),
        "projection_sha256": verifier.sha256(projection),
    }
    write_json(frontier, frontier_payload)
    final = frontier.parent / "verification" / "final_verification.json"
    write_json(
        final,
        {
            "status": "verified",
            "selected_arm": "continued_factorized_fresh_projected_ids",
            "preregistration_sha256": verifier.sha256(frontier),
            "independent_horizons": {
                "no_id": {"steps": 16, "lora_learning_rate_group30": 0.03},
                "fresh_id": {
                    "steps": 8,
                    "prompt_steps": 4,
                    "lora_learning_rate_group30": 0.03,
                    "prompt_learning_rate_group30": 0.3,
                },
            },
        },
    )
    code_inputs = {}
    for key in ("EVALUATOR", "PROJECTED_EVALUATOR", "AUDITOR", "MERGER", "RUNNER"):
        path = tmp_path / f"{key}.py"
        path.write_text(f"{key}\n")
        code_inputs[key] = {"path": str(path), "sha256": verifier.sha256(path)}
    code_inputs["VERIFIER"] = {
        "path": str(Path(verifier.__file__).resolve()),
        "sha256": verifier.sha256(Path(verifier.__file__).resolve()),
    }
    strata = {"2": ["a", "b"]}
    write_json(root / "support_strata.json", strata)
    private = {
        "schema": "nvarc-qwen2b-groupwise-private-prediction-v1",
        "status": "preregistered_label_free",
        "selected_arm": "continued_factorized_fresh_projected_ids",
        "model": str(model),
        "model_config_sha256": verifier.sha256(model / "config.json"),
        "model_manifest_path": str(model / "SHA256_MANIFEST.json"),
        "model_manifest_sha256": verifier.sha256(model / "SHA256_MANIFEST.json"),
        "conditioning_mode": "projected",
        "projection": str(projection),
        "projection_sha256": verifier.sha256(projection),
        "steps": 8,
        "prompt_steps": 4,
        "lora_learning_rate_group30": 0.03,
        "prompt_learning_rate_group30": 0.3,
        "views": 128,
        "training_views": 4,
        "decode_batch_size": 64,
        "max_new_tokens": 920,
        "seed": 42,
        "support_strata": strata,
        "grouping_contract": "visible len(task.train) only",
        "challenge_path": str(challenges),
        "challenge_sha256": verifier.sha256(challenges),
        "final_verification_path": str(final),
        "final_verification_sha256": verifier.sha256(final),
        "frontier_config_path": str(frontier),
        "frontier_config_sha256": verifier.sha256(frontier),
        "solutions_argument_supported": False,
        "solutions_environment_unset": True,
        "fresh_private_task_and_view_ids": True,
        "inputs": code_inputs,
    }
    write_json(root / "private_config.json", private)

    stratum = root / "strata" / "support_2"
    submission = {task: [{"attempt_1": [[1]], "attempt_2": [[0]]}] for task in ("a", "b")}
    write_json(stratum / "submission.json", submission)
    common = {
        "model": str(model.resolve()),
        "challenges": str(challenges.resolve()),
        "challenge_sha256": verifier.sha256(challenges),
        "task_ids": ["a", "b"],
        "task_group_size": 2,
        "mode": "factorized",
        "prompt_enabled": True,
        "training_view_count": 4,
        "decode_view_count": 128,
        "virtual_tokens": 1,
        "steps_per_group": 8,
        "prompt_steps": 4,
        "lora_learning_rate": 0.002,
        "prompt_learning_rate": 0.02,
        "lora_r": 16,
        "lora_alpha": 16,
        "decode_batch_size": 64,
        "max_new_tokens": 920,
        "seed": 42,
        "conditioning_checkpoint_sha256": verifier.sha256(projection),
        "conditioning_projection_trainable": False,
        "conditioning_reuse_contract": "reuse frozen projection only; create fresh zero low-rank task and task/view rows for every evaluation group",
    }
    write_json(stratum / "config.json", common)
    result = {
        **common,
        "status": "complete",
        "score": None,
        "score_receipt": None,
        "prompt_trainable_parameters": 10,
        "group_reports": [
            {
                "task_ids": ["a", "b"],
                "physical_batch_size": 2,
                "optimizer_steps": 8,
                "training_examples": 16,
                "task_view_pair_example_counts": {
                    task: {str(view): {"0": 1, "1": 1} for view in range(4)}
                    for task in ("a", "b")
                },
            }
        ],
    }
    write_json(stratum / "result.json", result)
    write_json(
        stratum / "prediction_audit.json",
        {
            "status": "verified_prediction_only",
            "score_state": None,
            "config_sha256": verifier.sha256(stratum / "config.json"),
            "result_sha256": verifier.sha256(stratum / "result.json"),
            "submission_sha256": verifier.sha256(stratum / "submission.json"),
        },
    )
    (stratum / "COMPLETE").touch()

    prediction = root / "prediction"
    write_json(prediction / "submission.json", submission)
    write_json(
        prediction / "result.json",
        {
            "status": "complete",
            "score": None,
            "score_receipt": None,
            "task_ids": ["a", "b"],
            "global_optimizer_updates": 8,
            "training_examples": 16,
        },
    )
    write_json(
        prediction / "prediction_audit.json",
        {
            "status": "verified_prediction_only",
            "score_state": None,
            "result_sha256": verifier.sha256(prediction / "result.json"),
            "submission_sha256": verifier.sha256(prediction / "submission.json"),
        },
    )
    (prediction / "COMPLETE").touch()
    return root


def test_full_verifier_accepts_fresh_projected_label_free_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_fixture(tmp_path)
    monkeypatch.setattr(sys, "argv", ["verify", "--root", str(root)])
    assert verifier.main() == 0
    receipt = json.loads((root / "private_prediction_verification.json").read_text())
    assert receipt["status"] == "verified_private_prediction"
    assert receipt["task_count"] == 2
    assert receipt["query_count"] == 2
    assert receipt["score_state"] is None
    assert (root / "PRIVATE_VERIFY_COMPLETE").is_file()


def test_verifier_rejects_private_test_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build_fixture(tmp_path)
    private = json.loads((root / "private_config.json").read_text())
    challenges_path = Path(private["challenge_path"])
    challenges = json.loads(challenges_path.read_text())
    challenges["a"]["test"][0]["output"] = [[1]]
    write_json(challenges_path, challenges)
    private["challenge_sha256"] = verifier.sha256(challenges_path)
    write_json(root / "private_config.json", private)
    monkeypatch.setattr(sys, "argv", ["verify", "--root", str(root)])
    with pytest.raises(ValueError, match="private test label"):
        verifier.main()
    assert not (root / "PRIVATE_VERIFY_COMPLETE").exists()
