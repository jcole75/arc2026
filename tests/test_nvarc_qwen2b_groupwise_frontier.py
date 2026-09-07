from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_nvarc_qwen2b_groupwise_frontier as analyze  # noqa: E402
from nvarc_qwen_groupwise_task_id_lora_ttt import (  # noqa: E402
    GROUPING_CONTRACT,
    SUPPORT_CONTRACT,
    consecutive_groups,
    derive_group_seed,
)
from nvarc_qwen_task_aug_embedding_ttt import make_views  # noqa: E402
import verify_nvarc_qwen2b_groupwise_frontier as verify  # noqa: E402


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
    write_json(
        challenges,
        {
            task_id: {
                "train": [{"input": [[0]], "output": [[1]]} for _ in range(4)],
                "test": [{"input": [[0]]}],
            }
            for task_id in verify.TASK_IDS
        },
    )
    write_json(solutions, {task_id: [[[1]]] for task_id in verify.TASK_IDS})
    preregistration = {
        "schema": "nvarc-qwen2b-groupwise-frontier-preregistration-v1",
        "repo": str(ROOT),
        "model": str(model),
        "challenges": str(challenges),
        "solutions_path_recorded_but_unread": str(solutions),
        "solutions_not_opened_or_hashed": True,
        "task_ids": verify.TASK_IDS,
        "group_sizes": list(verify.GROUP_SIZES),
        "support_pairs_per_task": verify.SUPPORT_PAIRS,
        "steps_per_group": verify.STEPS,
        "training_examples_per_task": verify.STEPS * verify.SUPPORT_PAIRS,
        "total_training_examples_per_arm": (
            verify.STEPS * verify.SUPPORT_PAIRS * len(verify.TASK_IDS)
        ),
        "task_update_contributions_per_arm": verify.STEPS * len(verify.TASK_IDS),
        "views": verify.VIEWS,
        "lora_learning_rate": verify.LORA_LR,
        "base_prompt_learning_rate": verify.BASE_PROMPT_LR,
        "prompt_optimizer_steps": verify.PROMPT_STEPS,
        "decode_batch_size": 64,
        "seed": verify.SEED,
        "evaluator_sha256": digest(
            ROOT / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py"
        ),
        "analyzer_sha256": digest(
            ROOT / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py"
        ),
        "verifier_sha256": digest(
            ROOT / "scripts/verify_nvarc_qwen2b_groupwise_frontier.py"
        ),
        "runner_sha256": digest(
            ROOT / "scripts/run_local_nvarc_qwen2b_groupwise_frontier.sh"
        ),
        "challenge_sha256": digest(challenges),
        "model_config_sha256": digest(model / "config.json"),
        "model_weights_sha256": digest(model / "model.safetensors"),
    }
    write_json(run_root / "frontier_config.json", preregistration)
    views = make_views(verify.VIEWS, verify.SEED)
    submission = {
        task_id: [{"attempt_1": [[1]], "attempt_2": [[0]]}]
        for task_id in verify.TASK_IDS
    }
    for arm, (group_size, prompt_enabled) in verify.expected_arms().items():
        arm_root = run_root / arm
        groups = consecutive_groups(verify.TASK_IDS, group_size)
        receipt = {
            "schema": "nvarc-qwen2b-groupwise-task-id-ttt-v1",
            "model": str(model),
            "challenges": str(challenges),
            "challenge_sha256": digest(challenges),
            "task_ids": verify.TASK_IDS,
            "task_group_size": group_size,
            "groups": groups,
            "grouping_contract": GROUPING_CONTRACT,
            "mode": "factorized",
            "prompt_enabled": prompt_enabled,
            "injection": "additive",
            "views": views,
            "virtual_tokens": 4,
            "steps_per_group": verify.STEPS,
            "support_pairs_per_task": verify.SUPPORT_PAIRS,
            "training_examples_per_task": verify.STEPS * verify.SUPPORT_PAIRS,
            "physical_batch_size_full_group": group_size * verify.SUPPORT_PAIRS,
            "support_contract": SUPPORT_CONTRACT,
            "prompt_contract": "fresh soft task+task/view ID; visible input board only",
            "prompt_learning_rate": (
                verify.BASE_PROMPT_LR * group_size
                if prompt_enabled
                else verify.BASE_PROMPT_LR
            ),
            "prompt_steps": verify.PROMPT_STEPS if prompt_enabled else 0,
            "prompt_lr_scaling_contract": (
                "runner scales task-local ID LR by group size to offset mean-loss dilution"
                if prompt_enabled
                else "not applicable"
            ),
            "lora_learning_rate": verify.LORA_LR,
            "lora_r": 16,
            "lora_alpha": 16,
            "decode_batch_size": 64,
            "max_new_tokens": 256,
            "seed": verify.SEED,
            "label_safety": verify.LABEL_SAFETY,
        }
        reports = []
        for group_index, group in enumerate(groups):
            reports.append(
                {
                    "group_index": group_index,
                    "task_ids": group,
                    "group_seed": derive_group_seed(verify.SEED, group),
                    "group_size": len(group),
                    "physical_batch_size": len(group) * verify.SUPPORT_PAIRS,
                    "optimizer_steps": verify.STEPS,
                    "prompt_optimizer_steps": (
                        verify.PROMPT_STEPS if prompt_enabled else 0
                    ),
                    "training_examples": (
                        verify.STEPS * len(group) * verify.SUPPORT_PAIRS
                    ),
                    "training_examples_per_task": (
                        verify.STEPS * verify.SUPPORT_PAIRS
                    ),
                    "task_view_example_counts": {
                        task_id: {
                            str(view): verify.STEPS
                            for view in range(verify.VIEWS)
                        }
                        for task_id in group
                    },
                    "initial_loss": 0.5 + 0.001 * group_index,
                    "final_loss": 0.25,
                    "mean_loss": 0.375,
                    "losses": [0.5] * verify.STEPS,
                    "ttt_seconds": 10.0,
                    "ttt_peak_allocated_bytes": 1024,
                    "decode_seconds": 1.0,
                    "decode_peak_allocated_bytes": 512,
                    "tasks": [
                        {
                            "task_id": task_id,
                            "valid_views": verify.VIEWS,
                            "requested_views": verify.VIEWS,
                            "decode_tokens_sha256": "0" * 64,
                        }
                        for task_id in group
                    ],
                    "seconds": 11.0,
                }
            )
        write_json(arm_root / "config.json", receipt)
        write_json(arm_root / "submission.json", submission)
        result = {
            **receipt,
            "status": "complete",
            "group_reports": reports,
            "prompt_trainable_parameters": 1 if prompt_enabled else 0,
            "lora_trainable_parameters": 1,
            "elapsed_seconds": 11.0 * len(groups),
            "score": None,
            "score_receipt": None,
            "submission_sha256": digest(arm_root / "submission.json"),
        }
        write_json(arm_root / "result.json", result)
        (arm_root / "COMPLETE").touch()
    (run_root / "FRONTIER_COMPLETE").touch()
    return run_root, solutions


def test_analysis_and_independent_verifier(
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
    assert len(result["records"]) == 8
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
