import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_nvarc_qwen2b_groupwise_shared_airv128_fresh10 import (  # noqa: E402
    TASK_IDS,
    competitive,
    select_no_id,
    usage_for_steps,
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(arm, mode, exact, macro, steps, seconds):
    return {
        "arm": arm,
        "mode": mode,
        "score": {
            "exact_task_count": exact,
            "macro_best_attempt_cell_accuracy": macro,
        },
        "global_optimizer_updates": steps,
        "ttt_seconds": seconds,
    }


def test_fresh_panel_is_tasks_31_through_40():
    assert [f"task_{index}" for index in range(31, 41)] == TASK_IDS


def test_no_id_selection_and_competitiveness_gate():
    no_id = select_no_id([
        row("short", "none", 2, 0.60, 64, 100.0),
        row("long", "none", 3, 0.55, 128, 200.0),
    ])
    assert no_id["arm"] == "long"
    passed, reasons = competitive(row("shared", "shared", 2, 0.54, 64, 100.0), no_id)
    assert passed
    assert reasons == {"quality_match": False, "efficient_near_match": True}
    failed, _ = competitive(row("bad", "shared", 1, 0.50, 64, 100.0), no_id)
    assert not failed


def test_stream_accounting_supports_independent_horizons():
    usage64 = usage_for_steps(64)
    usage128 = usage_for_steps(128)
    assert sum(sum(row.values()) for row in usage64.values()) == 64
    assert sum(sum(row.values()) for row in usage128.values()) == 128
    assert all(value == 4 for row in usage64.values() for value in row.values())
    assert all(value == 8 for row in usage128.values() for value in row.values())


def test_synthetic_fresh_frontier_analyzes_and_verifies(tmp_path):
    run_root = tmp_path / "fresh"
    run_root.mkdir()
    challenges = tmp_path / "challenges.json"
    solutions = tmp_path / "solutions.json"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"hidden_size": 2048}\n', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"weights")
    challenge_data = {
        task_id: {
            "train": [{"input": [[0]], "output": [[1]]} for _ in range(4)],
            "test": [{"input": [[0]]}],
        }
        for task_id in TASK_IDS
    }
    write_json(challenges, challenge_data)
    write_json(solutions, {task_id: [[[1]]] for task_id in TASK_IDS})

    no_id = {
        **row("no_id_lora1e3_s128", "none", 1, 0.60, 128, 200.0),
        "lora_learning_rate": 1e-3,
        "prompt_learning_rate": 1e-2,
        "prompt_steps": 0,
    }
    shared = {
        **row("shared_lora1e3_plr1e2_ps8", "shared", 1, 0.59, 64, 100.0),
        "lora_learning_rate": 1e-3,
        "prompt_learning_rate": 1e-2,
        "prompt_steps": 8,
    }
    selection = tmp_path / "selection.json"
    write_json(
        selection,
        {
            "schema": "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-verification-v1",
            "status": "verified_complete",
            "records": [no_id, shared],
            "best_shared_id": shared,
        },
    )
    recipes = {
        "selected_no_id": {
            "mode": "none",
            "total_steps": 128,
            "lora_learning_rate": 1e-3,
            "prompt_learning_rate": 1e-2,
            "prompt_steps": 0,
        },
        "selected_shared": {
            "mode": "shared",
            "total_steps": 64,
            "lora_learning_rate": 1e-3,
            "prompt_learning_rate": 1e-2,
            "prompt_steps": 8,
        },
    }
    code = {
        "evaluator_sha256": ROOT
        / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "groupwise_dependency_sha256": ROOT
        / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": ROOT
        / "scripts/analyze_nvarc_qwen2b_groupwise_shared_airv128_fresh10.py",
        "verifier_sha256": ROOT
        / "scripts/verify_nvarc_qwen2b_groupwise_shared_airv128_fresh10.py",
        "runner_sha256": ROOT
        / "scripts/run_local_nvarc_qwen2b_groupwise_shared_airv128_fresh10.sh",
    }
    write_json(
        run_root / "frontier_config.json",
        {
            "schema": "nvarc-qwen2b-groupwise-shared-airv128-fresh10-preregistration-v1",
            "repo": str(ROOT),
            "model": str(model),
            "challenges": str(challenges),
            "solutions_not_opened_or_hashed": True,
            "selection_source": str(selection),
            "selection_source_sha256": digest(selection),
            "selection_records": {"selected_no_id": no_id, "selected_shared": shared},
            "competitive": True,
            "competitive_reasons": {"quality_match": True, "efficient_near_match": True},
            "excluded_task_ids": [f"task_{index}" for index in range(1, 31)],
            "task_ids": TASK_IDS,
            "selected_recipes": recipes,
            "label_safety": {
                "evaluator_accepts_solutions": False,
                "evaluator_environment_solution_variables_unset": True,
                "predictions_finalize_before_solution_file_is_opened": True,
                "scoring_is_host_side_after_frontier_marker": True,
                "fresh_task_ids_created_locally": True,
            },
            **{key: digest(path) for key, path in code.items()},
            "challenge_sha256": digest(challenges),
            "model_config_sha256": digest(model / "config.json"),
            "model_weights_sha256": digest(model / "model.safetensors"),
        },
    )

    views = list(range(128))
    label_safety = {
        "solutions_argument_supported": False,
        "test_outputs_read": False,
        "grouping_uses_labels": False,
        "predictions_finalized_before_external_scoring": True,
    }
    submission = {
        task_id: [{"attempt_1": [[1]], "attempt_2": [[0]]}]
        for task_id in TASK_IDS
    }
    for arm, recipe in recipes.items():
        steps = recipe["total_steps"]
        prompt = arm == "selected_shared"
        arm_root = run_root / arm
        write_json(arm_root / "submission.json", submission)
        config = {
            "task_ids": TASK_IDS,
            "task_group_size": 10,
            "physical_batch_size_full_group": 10,
            "mode": "shared" if prompt else "factorized",
            "prompt_enabled": prompt,
            "injection": "additive",
            "prompt_contract": "fresh soft task+task/view ID; visible input board only",
            "views": views,
            "training_views": views[:4],
            "training_view_count": 4,
            "decode_view_count": 128,
            "steps_per_group": steps,
            "training_examples_per_task": steps,
            "prompt_learning_rate": recipe["prompt_learning_rate"],
            "prompt_steps": recipe["prompt_steps"],
            "lora_learning_rate": recipe["lora_learning_rate"],
            "decode_batch_size": 64,
            "label_safety": label_safety,
        }
        write_json(arm_root / "config.json", config)
        result = {
            **config,
            "status": "complete",
            "prompt_trainable_parameters": 81920 if prompt else 0,
            "group_reports": [
                {
                    "task_ids": TASK_IDS,
                    "group_seed": derive_group_seed_for_test(TASK_IDS),
                    "optimizer_steps": steps,
                    "prompt_optimizer_steps": recipe["prompt_steps"],
                    "training_examples": steps * 10,
                    "task_view_pair_example_counts": {
                        task_id: usage_for_steps(steps) for task_id in TASK_IDS
                    },
                    "tasks": [
                        {"task_id": task_id, "requested_views": 128}
                        for task_id in TASK_IDS
                    ],
                    "initial_loss": 0.1,
                    "ttt_seconds": 1.0,
                    "decode_seconds": 2.0,
                    "ttt_peak_allocated_bytes": 3,
                    "decode_peak_allocated_bytes": 4,
                }
            ],
            "score": None,
            "score_receipt": None,
            "submission_sha256": digest(arm_root / "submission.json"),
        }
        write_json(arm_root / "result.json", result)
        (arm_root / "COMPLETE").touch()

    (run_root / "FRONTIER_COMPLETE").touch()
    subprocess.run(
        [
            sys.executable,
            str(code["analyzer_sha256"]),
            "--run-root",
            str(run_root),
            "--solutions",
            str(solutions),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(code["verifier_sha256"]),
            "--root",
            str(run_root),
            "--solutions",
            str(solutions),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    verification = json.loads((run_root / "verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "verified_complete"
    assert (run_root / "VERIFY_COMPLETE").is_file()


def derive_group_seed_for_test(task_ids):
    from nvarc_qwen_groupwise_task_id_lora_ttt import derive_group_seed

    return derive_group_seed(42, task_ids)
