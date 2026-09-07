from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_nvarc_qwen2b_groupwise_shared_airv128_disjoint10 as analyze  # noqa: E402
from nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split import (  # noqa: E402
    SCHEMA,
    SUPPORT_CONTRACT,
    pair_view_for_update,
)
from nvarc_qwen_groupwise_task_id_lora_ttt import (  # noqa: E402
    GROUPING_CONTRACT,
    derive_group_seed,
)
from nvarc_qwen_task_aug_embedding_ttt import make_views  # noqa: E402
import verify_nvarc_qwen2b_groupwise_shared_airv128_disjoint10 as verify  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_frontier(tmp_path: Path) -> tuple[Path, Path]:
    run_root = tmp_path / "frontier"
    run_root.mkdir()
    challenges = tmp_path / "challenges.json"
    solutions = tmp_path / "solutions.json"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"weights")
    challenge_data = {
        task_id: {
            "train": [{"input": [[0]], "output": [[1]]} for _ in range(4)],
            "test": [{"input": [[0]]}],
        }
        for task_id in verify.TASK_IDS
    }
    write_json(challenges, challenge_data)
    write_json(solutions, {task_id: [[[1]]] for task_id in verify.TASK_IDS})
    expected_recipes = {
        name: {
            "mode": mode,
            "lora_learning_rate": lora_lr,
            "prompt_learning_rate": prompt_lr,
            "prompt_steps": prompt_steps,
            "lora_steps": lora_steps,
        }
        for name, (mode, lora_lr, prompt_lr, prompt_steps, lora_steps) in verify.RECIPES.items()
    }
    write_json(
        run_root / "frontier_config.json",
        {
            "schema": "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-preregistration-v1",
            "repo": str(ROOT),
            "model": str(model),
            "challenges": str(challenges),
            "solutions_path_recorded_but_unread": str(solutions),
            "solutions_not_opened_or_hashed": True,
            "development_task_ids": sorted(verify.DEVELOPMENT_TASK_IDS),
            "task_ids": verify.TASK_IDS,
            "recipes": expected_recipes,
            "task_group_size": verify.GROUP_SIZE,
            "physical_batch_size": verify.GROUP_SIZE,
            "id_steps_per_group": 64,
            "no_id_steps_per_group": [64, 128],
            "training_view_count": verify.TRAIN_VIEWS,
            "decode_view_count": verify.DECODE_VIEWS,
            "decode_batch_size": 64,
            "seed": verify.SEED,
            "evaluator_sha256": digest(
                ROOT / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py"
            ),
            "groupwise_dependency_sha256": digest(
                ROOT / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py"
            ),
            "analyzer_sha256": digest(
                ROOT / "scripts/analyze_nvarc_qwen2b_groupwise_shared_airv128_disjoint10.py"
            ),
            "verifier_sha256": digest(
                ROOT / "scripts/verify_nvarc_qwen2b_groupwise_shared_airv128_disjoint10.py"
            ),
            "runner_sha256": digest(
                ROOT / "scripts/run_local_nvarc_qwen2b_groupwise_shared_airv128_disjoint10.sh"
            ),
            "challenge_sha256": digest(challenges),
            "model_config_sha256": digest(model / "config.json"),
            "model_weights_sha256": digest(model / "model.safetensors"),
        },
    )
    views = make_views(verify.DECODE_VIEWS, verify.SEED)
    training_views = views[: verify.TRAIN_VIEWS]
    submission = {
        task_id: [{"attempt_1": [[1]], "attempt_2": [[0]]}]
        for task_id in verify.TASK_IDS
    }
    for arm, (
        declared_mode,
        lora_lr,
        prompt_lr,
        prompt_steps,
        lora_steps,
    ) in verify.RECIPES.items():
        arm_root = run_root / arm
        prompt_enabled = declared_mode != "none"
        actual_mode = "factorized" if declared_mode == "none" else declared_mode
        receipt = {
            "schema": SCHEMA,
            "model": str(model),
            "challenges": str(challenges),
            "challenge_sha256": digest(challenges),
            "task_ids": verify.TASK_IDS,
            "task_group_size": verify.GROUP_SIZE,
            "groups": [verify.TASK_IDS],
            "grouping_contract": GROUPING_CONTRACT,
            "mode": actual_mode,
            "prompt_enabled": prompt_enabled,
            "injection": "additive",
            "views": views,
            "training_views": training_views,
            "training_view_count": verify.TRAIN_VIEWS,
            "decode_view_count": verify.DECODE_VIEWS,
            "virtual_tokens": 4,
            "steps_per_group": lora_steps,
            "support_pairs_per_task": 4,
            "examples_per_task_per_update": 1,
            "training_examples_per_task": lora_steps,
            "physical_batch_size_full_group": verify.GROUP_SIZE,
            "support_contract": SUPPORT_CONTRACT,
            "prompt_contract": "fresh soft task+task/view ID; visible input board only",
            "prompt_learning_rate": prompt_lr,
            "prompt_steps": prompt_steps if prompt_enabled else 0,
            "lora_learning_rate": lora_lr,
            "lora_r": 16,
            "lora_alpha": 16,
            "decode_batch_size": 64,
            "max_new_tokens": 256,
            "seed": verify.SEED,
            "label_safety": analyze.LABEL_SAFETY,
        }
        write_json(arm_root / "config.json", receipt)
        write_json(arm_root / "submission.json", submission)
        group = {
            "group_index": 0,
            "task_ids": verify.TASK_IDS,
            "group_seed": derive_group_seed(verify.SEED, verify.TASK_IDS),
            "group_size": verify.GROUP_SIZE,
            "physical_batch_size": verify.GROUP_SIZE,
            "optimizer_steps": lora_steps,
            "prompt_optimizer_steps": prompt_steps if prompt_enabled else 0,
            "training_examples": lora_steps * verify.GROUP_SIZE,
            "training_examples_per_task": lora_steps,
            "task_view_pair_example_counts": {
                task_id: {
                    str(view): {
                        str(pair): lora_steps // 16 for pair in range(4)
                    }
                    for view in range(verify.TRAIN_VIEWS)
                }
                for task_id in verify.TASK_IDS
            },
            "initial_loss": 0.5,
            "final_loss": 0.25,
            "mean_loss": 0.375,
            "losses": [0.5] * lora_steps,
            "ttt_seconds": 10.0,
            "ttt_peak_allocated_bytes": 1024,
            "decode_seconds": 2.0,
            "decode_peak_allocated_bytes": 512,
            "tasks": [
                {
                    "task_id": task_id,
                    "valid_views": verify.DECODE_VIEWS,
                    "requested_views": verify.DECODE_VIEWS,
                    "decode_tokens_sha256": "0" * 64,
                }
                for task_id in verify.TASK_IDS
            ],
            "seconds": 12.0,
        }
        result = {
            **receipt,
            "status": "complete",
            "group_reports": [group],
            "prompt_trainable_parameters": int(prompt_enabled),
            "lora_trainable_parameters": 1,
            "elapsed_seconds": 12.0,
            "score": None,
            "score_receipt": None,
            "submission_sha256": digest(arm_root / "submission.json"),
        }
        write_json(arm_root / "result.json", result)
        (arm_root / "COMPLETE").touch()
    (run_root / "FRONTIER_COMPLETE").touch()
    return run_root, solutions


def test_training_stream_cycles_over_training_views_only() -> None:
    pairs = [{"pair": value} for value in range(4)]
    views = [{"id": value} for value in range(4)]
    observed = [
        (pair["pair"], view["id"], pair_index)
        for update in range(20)
        for pair, view, pair_index in [pair_view_for_update(update, pairs, views)]
    ]
    assert observed[:4] == [(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 0, 3)]
    assert observed[16:] == observed[:4]


def test_analysis_and_verifier_accept_group10_only_frontier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root, solutions = make_frontier(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["analyze", "--run-root", str(run_root), "--solutions", str(solutions)],
    )
    assert analyze.main() == 0
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify", "--root", str(run_root), "--solutions", str(solutions)],
    )
    assert verify.main() == 0
    result = json.loads((run_root / "verification.json").read_text(encoding="utf-8"))
    assert result["status"] == "verified_complete"
    assert len(result["records"]) == len(verify.RECIPES)
    assert result["best_shared_id"]["prompt_steps"] == 4
    assert all(row["score"]["exact_task_count"] == 10 for row in result["records"])


def test_analyzer_refuses_labels_before_frontier_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root, solutions = make_frontier(tmp_path)
    (run_root / "FRONTIER_COMPLETE").unlink()
    monkeypatch.setattr(
        sys,
        "argv",
        ["analyze", "--run-root", str(run_root), "--solutions", str(solutions)],
    )
    with pytest.raises(FileNotFoundError, match="refusing to open labels"):
        analyze.main()
