import argparse
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_nvarc_qwen2b_private_prediction as verifier  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def make_complete_run(tmp_path: Path) -> Path:
    root = tmp_path / "private"
    prediction = root / "prediction"
    model = tmp_path / "model"
    model.mkdir()
    weights = model / "weights.bin"
    weights.write_bytes(b"model")
    manifest = [
        {"path": "weights.bin", "bytes": weights.stat().st_size, "sha256": verifier.digest(weights)}
    ]
    manifest_path = model / "SHA256_MANIFEST.json"
    write_json(manifest_path, manifest)

    challenges_path = tmp_path / "private_challenges.json"
    challenges = {
        "private_task": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        }
    }
    write_json(challenges_path, challenges)
    cache = root / "adaptation_cache" / "private_task.pt"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"adaptation")
    submission_path = prediction / "submission.json"
    submission = {
        "private_task": [{"attempt_1": [[2]], "attempt_2": [[3]]}]
    }
    write_json(submission_path, submission)

    common = {
        "model": str(model.resolve()),
        "challenges": str(challenges_path.resolve()),
        "challenge_sha256": verifier.digest(challenges_path),
        "task_ids": ["private_task"],
        "mode": "factorized",
        "steps": 64,
        "train_examples": 64,
        "train_batch_size": 16,
        "decode_batch_size": 64,
        "views": verifier.expected_view_descriptors(128, 42),
        "virtual_tokens": 1,
        "max_new_tokens": 920,
        "adaptation_cache_role": "write",
        "adaptation_cache_root": str((root / "adaptation_cache").resolve()),
        "conditioning_checkpoint": None,
        "conditioning_checkpoint_sha256": None,
        "conditioning_reuse_contract": "fresh direct-width task and task-view rows per task",
        "prompt_learning_rate": 1e-4,
        "prompt_steps": 4,
        "lora_learning_rate": 5e-5,
        "lora_r": 16,
        "lora_alpha": 16,
        "seed": 42,
        "task_rng_scope": verifier.TASK_RNG_SCOPE,
        "task_seed_algorithm": verifier.TASK_SEED_ALGORITHM,
        "prompt_contract": verifier.INPUT_ONLY_PROMPT_CONTRACT,
        "ttt_contract": verifier.TASK_VIEW_ID_CONTRACT,
        "prompt_enabled": True,
        "injection": "additive",
    }
    write_json(prediction / "config.json", common)
    result = {
        **common,
        "status": "complete",
        "score": None,
        "score_receipt": None,
        "prompt_trainable_parameters": 1024,
        "lora_trainable_parameters": 2048,
        "submission_sha256": verifier.digest(submission_path),
        "task_reports": [
            {
                "task_id": "private_task",
                "task_seed": verifier.expected_task_seed(42, "private_task"),
                "support_pairs": 1,
                "support_examples_consumed": 64,
                "support_pair_example_counts": [64],
                "all_support_pairs_consumed": True,
                "training_examples": 64,
                "train_batch_size": 16,
                "optimizer_steps": 4,
                "prompt_optimizer_steps": 4,
                "adaptation_cache_path": str(cache),
                "adaptation_cache_sha256": verifier.digest(cache),
                "decode_batch_size": 64,
                "requested_views": 128,
            }
        ],
    }
    write_json(prediction / "result.json", result)
    (prediction / "COMPLETE").touch()

    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text("# frozen evaluator\n")
    runner = ROOT / "scripts" / "run_nvarc_qwen2b_private_prediction.sh"
    shared_contract = ROOT / "scripts" / "verify_nvarc_qwen2b_taskid_long_continue.py"
    wrapper = {
        "schema": "nvarc_qwen2b_private_prediction_v1",
        "challenges": str(challenges_path),
        "challenges_sha256": verifier.digest(challenges_path),
        "task_ids": ["private_task"],
        "model": str(model),
        "model_manifest_sha256": verifier.digest(manifest_path),
        "conditioning_mode": "fresh-direct",
        "conditioning_projection": None,
        "conditioning_projection_sha256": None,
        "train_batch_size": 16,
        "lora_learning_rate": 5e-5,
        "prompt_learning_rate": 1e-4,
        "prompt_steps": 4,
        "views": 128,
        "decode_batch_size": 64,
        "max_new_tokens": 920,
        "seed": 42,
        "evaluator": str(evaluator),
        "evaluator_sha256": verifier.digest(evaluator),
        "runner": str(runner),
        "runner_sha256": verifier.digest(runner),
        "shared_contract_verifier": str(shared_contract),
        "shared_contract_verifier_sha256": verifier.digest(shared_contract),
        "verifier_sha256": verifier.digest(Path(verifier.__file__)),
        "solutions_argument_supported_by_wrapper": False,
        "solutions_environment_variable_unset": True,
        "fresh_private_task_ids": True,
    }
    write_json(root / "private_run_config.json", wrapper)
    return root


def run_verifier(monkeypatch: pytest.MonkeyPatch, root: Path) -> int:
    monkeypatch.setattr(
        verifier, "parse_args", lambda: argparse.Namespace(root=root)
    )
    return verifier.main()


def test_private_prediction_receipt_is_label_free_and_hash_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_complete_run(tmp_path)
    assert run_verifier(monkeypatch, root) == 0
    receipt = verifier.load(root / "private_prediction_receipt.json")
    assert receipt["status"] == "verified_private_prediction"
    assert receipt["task_count"] == 1
    assert (root / "PRIVATE_PREDICTION_COMPLETE").is_file()


def test_private_prediction_binds_selected_recipe_and_outer_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_complete_run(tmp_path)
    wrapper_path = root / "private_run_config.json"
    wrapper = verifier.load(wrapper_path)
    selection_runner = ROOT / "scripts" / "run_selected_nvarc_qwen2b_private_prediction.sh"
    selection_path = tmp_path / "long_final_verification.json"
    selection = {
        "status": "verified",
        "private_selection": {
            "selection_uses_private_labels": False,
            "implementation": {
                "runner_sha256": wrapper["runner_sha256"],
                "selection_runner_sha256": verifier.digest(selection_runner),
            },
            "recipe": {
                "model": wrapper["model"],
                "model_manifest_sha256": wrapper["model_manifest_sha256"],
                "conditioning_mode": wrapper["conditioning_mode"],
                "conditioning_projection": wrapper["conditioning_projection"],
                "conditioning_projection_sha256": wrapper[
                    "conditioning_projection_sha256"
                ],
                "train_batch_size": wrapper["train_batch_size"],
                "decode_batch_size": wrapper["decode_batch_size"],
                "lora_learning_rate": wrapper["lora_learning_rate"],
                "prompt_learning_rate": wrapper["prompt_learning_rate"],
                "prompt_steps": wrapper["prompt_steps"],
            },
        },
    }
    write_json(selection_path, selection)
    wrapper.update(
        {
            "selection_verification": str(selection_path),
            "selection_verification_sha256": verifier.digest(selection_path),
            "selection_runner": str(selection_runner),
            "selection_runner_sha256": verifier.digest(selection_runner),
        }
    )
    write_json(wrapper_path, wrapper)

    assert run_verifier(monkeypatch, root) == 0
    receipt = verifier.load(root / "private_prediction_receipt.json")
    assert receipt["selection_verification_sha256"] == verifier.digest(selection_path)
    assert receipt["selection_runner_sha256"] == verifier.digest(selection_runner)
    assert receipt["recipe"]["decode_batch_size"] == 64


def test_private_prediction_rejects_selected_recipe_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_complete_run(tmp_path)
    wrapper_path = root / "private_run_config.json"
    wrapper = verifier.load(wrapper_path)
    selection_runner = ROOT / "scripts" / "run_selected_nvarc_qwen2b_private_prediction.sh"
    selection_path = tmp_path / "long_final_verification.json"
    write_json(
        selection_path,
        {
            "status": "verified",
            "private_selection": {
                "selection_uses_private_labels": False,
                "implementation": {
                    "runner_sha256": wrapper["runner_sha256"],
                    "selection_runner_sha256": verifier.digest(selection_runner),
                },
                "recipe": {
                    "model": wrapper["model"],
                    "model_manifest_sha256": wrapper["model_manifest_sha256"],
                    "conditioning_mode": wrapper["conditioning_mode"],
                    "conditioning_projection": None,
                    "conditioning_projection_sha256": None,
                    "train_batch_size": wrapper["train_batch_size"],
                    "decode_batch_size": 32,
                    "lora_learning_rate": wrapper["lora_learning_rate"],
                    "prompt_learning_rate": wrapper["prompt_learning_rate"],
                    "prompt_steps": wrapper["prompt_steps"],
                },
            },
        },
    )
    wrapper.update(
        {
            "selection_verification": str(selection_path),
            "selection_verification_sha256": verifier.digest(selection_path),
            "selection_runner": str(selection_runner),
            "selection_runner_sha256": verifier.digest(selection_runner),
        }
    )
    write_json(wrapper_path, wrapper)

    with pytest.raises(ValueError, match="selected recipe does not match"):
        run_verifier(monkeypatch, root)
    assert not (root / "PRIVATE_PREDICTION_COMPLETE").exists()


def test_private_prediction_rejects_view_schedule_drift_before_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_complete_run(tmp_path)
    config_path = root / "prediction" / "config.json"
    config = verifier.load(config_path)
    config["views"][1]["dihedral"] = 7
    write_json(config_path, config)
    with pytest.raises(ValueError, match="recipe drift"):
        run_verifier(monkeypatch, root)
    assert not (root / "PRIVATE_PREDICTION_COMPLETE").exists()


def test_private_prediction_rejects_inline_score_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_complete_run(tmp_path)
    result_path = root / "prediction" / "result.json"
    result = verifier.load(result_path)
    result["score"] = {"task_hits": 1}
    write_json(result_path, result)
    with pytest.raises(ValueError, match="label-derived state"):
        run_verifier(monkeypatch, root)
    assert not (root / "PRIVATE_PREDICTION_COMPLETE").exists()


def test_private_prediction_accepts_no_id_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_complete_run(tmp_path)
    wrapper_path = root / "private_run_config.json"
    wrapper = verifier.load(wrapper_path)
    wrapper["conditioning_mode"] = "no-id"
    write_json(wrapper_path, wrapper)
    for name in ("config.json", "result.json"):
        path = root / "prediction" / name
        value = verifier.load(path)
        value["prompt_enabled"] = False
        if name == "result.json":
            value["prompt_trainable_parameters"] = 0
            value["task_reports"][0]["prompt_optimizer_steps"] = 0
        write_json(path, value)
    assert run_verifier(monkeypatch, root) == 0


def test_private_prediction_accepts_projection_only_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_complete_run(tmp_path)
    projection = tmp_path / "conditioning_projection.pt"
    projection.write_bytes(b"shared projection only")
    projection_sha = verifier.digest(projection)
    wrapper_path = root / "private_run_config.json"
    wrapper = verifier.load(wrapper_path)
    wrapper.update(
        {
            "conditioning_mode": "fresh-projected",
            "conditioning_projection": str(projection),
            "conditioning_projection_sha256": projection_sha,
        }
    )
    write_json(wrapper_path, wrapper)
    for name in ("config.json", "result.json"):
        path = root / "prediction" / name
        value = verifier.load(path)
        value.update(
            {
                "conditioning_checkpoint": str(projection),
                "conditioning_checkpoint_sha256": projection_sha,
                "conditioning_reuse_contract": (
                    "shared projection only; fresh zero task and task-view rows per task"
                ),
            }
        )
        write_json(path, value)
    assert run_verifier(monkeypatch, root) == 0
