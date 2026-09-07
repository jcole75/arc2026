from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_nvarc_qwen2b_checkpoint_freshid_dev10 as verifier  # noqa: E402
from verify_nvarc_qwen2b_checkpoint_freshid_dev10 import verify_manifest  # noqa: E402


def test_generic_gate_is_checkpoint_parameterized_and_label_safe() -> None:
    runner = (ROOT / "scripts/run_gh200b_nvarc_qwen2b_checkpoint_freshid_dev10.sh").read_text()
    assert "CHECKPOINT_STEP=$1" in runner
    assert "checkpoint-step-${CHECKPOINT_PADDED}" in runner
    assert "TASKS=task_3,task_4,task_5,task_7,task_8,task_15,task_20,task_24,task_29,task_30" in runner
    assert "--task-group-size 10 --views 128 --train-views 4" in runner
    assert "STEPS=256" in runner and "PROMPT_STEPS=128" in runner
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in runner
    assert "solutions_not_opened_or_hashed':True" in runner
    assert "holdout30_challenges" not in runner
    assert "str(Path(os.environ['MODEL_NO_ID']).parent)" in runner
    assert "str(Path(os.environ['MODEL_FACTORIZED']).parent)" in runner
    assert "for model in (os.environ['MODEL_ORIGINAL'],os.environ['MODEL_NO_ID'],os.environ['MODEL_FACTORIZED'])" in runner


def test_model_manifest_verifier_detects_weight_drift(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    weight = model / "model.safetensors"
    weight.write_bytes(b"frozen")
    manifest = tmp_path / "SHA256_MANIFEST.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "path": weight.name,
                    "bytes": weight.stat().st_size,
                    "sha256": "ffb304816a1090313e833215c08dae3d209cfad1ffd1f674f0909a2ae99e1394",
                }
            ]
        )
    )
    verify_manifest(model, manifest)
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="size drift|hash drift"):
        verify_manifest(model, manifest)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def test_full_checkpoint2000_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "gate"
    task_ids = [f"task_{index}" for index in range(10)]
    challenges = tmp_path / "challenges.json"
    solutions = tmp_path / "solutions.json"
    write_json(
        challenges,
        {
            task: {
                "train": [{"input": [[pair]], "output": [[pair]]} for pair in range(4)],
                "test": [{"input": [[0]]}],
            }
            for task in task_ids
        },
    )
    write_json(solutions, {task: [[[1]]] for task in task_ids})
    projection = tmp_path / "projection.pt"
    projection.write_bytes(b"projection")
    models = {}
    for name in ("original", "continued_no_id", "continued_factorized"):
        model = tmp_path / name
        model.mkdir()
        weight = model / "model.safetensors"
        weight.write_bytes(name.encode())
        manifest = model / "SHA256_MANIFEST.json"
        write_json(
            manifest,
            [{"path": weight.name, "bytes": weight.stat().st_size, "sha256": verifier.sha256(weight)}],
        )
        models[name] = {
            "path": str(model),
            "manifest_path": str(manifest),
            "manifest_sha256": verifier.sha256(manifest),
        }
    inputs = {}
    for name in ("EVALUATOR", "BASE_EVALUATOR", "DEPENDENCY", "PROJECTED_EVALUATOR", "BASE_PROJECTED_EVALUATOR", "AUDITOR", "ANALYZER", "RUNNER"):
        path = tmp_path / name
        path.write_text(name)
        inputs[name] = {"path": str(path), "sha256": verifier.sha256(path)}
    inputs["VERIFIER"] = {
        "path": str(Path(verifier.__file__).resolve()),
        "sha256": verifier.sha256(Path(verifier.__file__).resolve()),
    }
    arms = (
        "original_step17800_no_id",
        "checkpoint2000_continued_no_id",
        "checkpoint2000_factorized_model_no_id",
        "checkpoint2000_factorized_model_fresh_projected_ids",
    )
    fixed = {"decode_batch_size":64,"decode_views":128,"lora_alpha":16,"lora_learning_rate":0.0006666666666666666,"lora_r":16,"max_new_tokens":256,"physical_batch_size":10,"prompt_learning_rate":0.01,"prompt_steps":128,"seed":42,"steps":256,"task_group_size":10,"training_views":4,"virtual_tokens":1}
    prereg = {
        "schema": "nvarc-qwen2b-checkpoint-freshid-dev10-v1",
        "checkpoint_step": 2000,
        "solutions_not_opened_or_hashed": True,
        "task_ids": task_ids,
        "arms": list(arms),
        "fixed": fixed,
        "input_hashes": inputs,
        "models": models,
        "challenge_path": str(challenges),
        "challenge_sha256": verifier.sha256(challenges),
        "projection_sha256": verifier.sha256(projection),
    }
    write_json(root / "preregistration.json", prereg)
    records = []
    usage = {
        task: {str(view): {str(pair): 1 for pair in range(4)} for view in range(4)}
        for task in task_ids
    }
    for index, arm in enumerate(arms):
        projected = arm.endswith("fresh_projected_ids")
        arm_root = root / arm
        submission = {task: [{"attempt_1": [[1]], "attempt_2": [[0]]}] for task in task_ids}
        config = {"task_ids": task_ids}
        result = {
            "task_ids": task_ids,
            "steps_per_group": 256,
            "task_group_size": 10,
            "decode_view_count": 128,
            "decode_batch_size": 64,
            "prompt_enabled": projected,
            "prompt_steps": 128 if projected else 0,
            "prompt_trainable_parameters": 10 if projected else 0,
            "conditioning_checkpoint_sha256": verifier.sha256(projection) if projected else None,
            "conditioning_projection_trainable": False if projected else None,
            "conditioning_reuse_contract": "reuse frozen projection only; create fresh zero low-rank rows" if projected else None,
            "score": None,
            "score_receipt": None,
            "group_reports": [{"task_view_pair_example_counts": usage, "ttt_seconds": float(index + 1)}],
        }
        write_json(arm_root / "config.json", config)
        write_json(arm_root / "result.json", result)
        write_json(arm_root / "submission.json", submission)
        write_json(
            arm_root / "prediction_audit.json",
            {
                "status": "verified_prediction_only",
                "score_state": None,
                "config_sha256": verifier.sha256(arm_root / "config.json"),
                "result_sha256": verifier.sha256(arm_root / "result.json"),
                "submission_sha256": verifier.sha256(arm_root / "submission.json"),
            },
        )
        (arm_root / "COMPLETE").touch()
        records.append({"arm": arm, "score": verifier.score_submission(submission, json.loads(solutions.read_text()), task_ids)})
    write_json(
        root / "analysis.json",
        {
            "status": "complete",
            "solutions_opened_after_frontier_complete": True,
            "solutions_sha256": verifier.sha256(solutions),
            "records": records,
        },
    )
    (root / "FRONTIER_COMPLETE").touch()
    output = root / "verification.json"
    monkeypatch.setattr(sys, "argv", ["verify", "--root", str(root), "--solutions", str(solutions), "--output", str(output)])
    assert verifier.main() == 0
    receipt = json.loads(output.read_text())
    assert receipt["status"] == "verified"
    assert receipt["checkpoint_step"] == 2000
    assert receipt["selected_arm"] == "original_step17800_no_id"
