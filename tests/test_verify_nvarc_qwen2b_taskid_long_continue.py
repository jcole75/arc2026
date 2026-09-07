from pathlib import Path
import json
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
RUNNER = (ROOT / "scripts/run_gh200_nvarc_qwen2b_taskid_long_continue.sh").read_text(
    encoding="utf-8"
)

import verify_nvarc_qwen2b_taskid_long_continue as verifier  # noqa: E402


def test_final_runner_separates_pretraining_retention_from_unseen_task_ttt() -> None:
    assert 'RETENTION_ROOT="${RUN_ROOT}/pretraining_seen_task_holdout30_airv128"' in RUNNER
    assert '--challenges "${RETENTION_CHALLENGES}"' in RUNNER
    assert '--task-ids "${RETENTION_TASKS}"' in RUNNER
    assert 'local output="${RETENTION_ROOT}/${label}"' in RUNNER
    assert 'touch "${RETENTION_ROOT}/FRONTIER_COMPLETE"' in RUNNER
    assert '--solutions "${RETENTION_SOLUTIONS}"' in RUNNER
    assert '"RETENTION_PANEL_VERIFICATION"' in RUNNER
    assert 'local output="${EVAL_ROOT}/${label}"' in RUNNER
    assert '--challenges "${CHALLENGES}"' in RUNNER
    assert '--task-ids "${TASKS}"' in RUNNER
    assert '"holdout30_ttt_arms":[' in RUNNER
    assert '"retention_zero_support_arms":[' in RUNNER
    assert '"final_holdout_evaluation_mode":"deferred_groupwise_independent_horizons_v1"' in RUNNER
    assert '"holdout30_ttt_arms":[]' in RUNNER
    assert 'touch "${RUN_ROOT}/HOLDOUT30_DEFERRED_TO_GROUPWISE_INDEPENDENT_HORIZONS"' in RUNNER
    assert 'eval_arm original_no_id_b1' not in RUNNER
    assert 'HOLDOUT_SUPPORT_COUNTS="$(${PYTHON}' in RUNNER
    assert 'all(1 <= count <= 64 for count in counts.values())' in RUNNER
    source = (ROOT / "scripts/verify_nvarc_qwen2b_taskid_long_continue.py").read_text(
        encoding="utf-8"
    )
    assert 'retention_root = root / "pretraining_seen_task_holdout30_airv128"' in source
    assert "actual_retention_arms != zero_support_arms" in source
    assert 'top_config.get("holdout30_ttt_arms", [])' in source
    assert 'top_config.get("retention_zero_support_arms", [])' in source
    assert 'top_config.get("holdout30_support_pair_counts")' in source
    assert "arm_task_ids = retention_task_ids if arm in zero_support_arms else task_ids" in source
    assert 'retention_panel_verification.get("sampled_pair_count_replayed") != 640000' in source


def phase_config() -> dict:
    fields = {
        "schema": "nvarc_qwen2b_taskid_long_continue_v1",
        "base_model": "/model",
        "train_steps_per_arm": 5000,
        "matched_physical_batch_size": 128,
        "pairs_per_task_augmentation_instance": 4,
        "model_learning_rate": 1e-5,
        "id_learning_rate": 1e-4,
        "confirm_task_ids": ["task_1"],
        "evaluation_panel": "panel",
        "evaluation_arms": ["arm"],
        "private_test_contract": "fresh zero task/task-view IDs",
    }
    fields["input_hashes"] = {
        "RUNNER": {"sha256": "current-runner"},
        "LONG_VERIFIER": {"sha256": "current-verifier"},
    }
    return fields


def test_phase_provenance_accepts_single_runner() -> None:
    config = phase_config()
    config["phase_provenance"] = {
        "transition_recorded_before_labels_opened": True,
        "no_id_training": {
            "launch_config_path": None,
            "launch_config_sha256": None,
            "runner_sha256": "current-runner",
            "verifier_sha256": "current-verifier",
        },
        "factorized_training_and_evaluation": {
            "runner_sha256": "current-runner",
            "verifier_sha256": "current-verifier",
        },
    }
    assert verifier.verify_phase_provenance(config) == config["phase_provenance"]


def test_phase_provenance_accepts_preserved_no_id_launch(tmp_path: Path) -> None:
    config = phase_config()
    launch = {**config, "input_hashes": {
        "RUNNER": {"sha256": "original-runner"},
        "LONG_VERIFIER": {"sha256": "original-verifier"},
    }}
    launch_path = tmp_path / "config.no_id_launch.json"
    launch_path.write_text(json.dumps(launch), encoding="utf-8")
    config["phase_provenance"] = {
        "transition_recorded_before_labels_opened": True,
        "no_id_training": {
            "launch_config_path": str(launch_path),
            "launch_config_sha256": verifier.digest(launch_path),
            "runner_sha256": "original-runner",
            "verifier_sha256": "original-verifier",
        },
        "factorized_training_and_evaluation": {
            "runner_sha256": "current-runner",
            "verifier_sha256": "current-verifier",
        },
    }
    assert verifier.verify_phase_provenance(config) == config["phase_provenance"]
    launch_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="launch-config hash mismatch"):
        verifier.verify_phase_provenance(config)


def test_independent_score_uses_best_attempt_and_requires_whole_task() -> None:
    solutions = {"task_1": [[[1]], [[2, 2]]]}
    submission = {
        "task_1": [
            {"attempt_1": [[0]], "attempt_2": [[1]]},
            {"attempt_1": [[2, 0]], "attempt_2": [[2, 1]]},
        ]
    }

    score = verifier.independent_score(submission, solutions, ["task_1"])

    assert score["query_hits"] == 1
    assert score["task_hits"] == 0
    assert score["macro_best_attempt_cell_accuracy"] == 0.75


def test_input_only_contract_checks_fixed_examples_and_batch_derived_updates() -> None:
    payload = {
        "prompt_contract": verifier.INPUT_ONLY_PROMPT_CONTRACT,
        "ttt_contract": verifier.TASK_VIEW_ID_CONTRACT,
        "task_rng_scope": verifier.TASK_RNG_SCOPE,
        "task_seed_algorithm": verifier.TASK_SEED_ALGORITHM,
        "seed": 42,
        "steps": 64,
        "train_examples": 64,
        "views": verifier.expected_view_descriptors(128, 42),
        "decode_batch_size": 128,
        "max_new_tokens": 920,
        "train_batch_size": 16,
        "task_ids": ["task_1"],
        "task_reports": [
            {
                "task_id": "task_1",
                "training_examples": 64,
                "train_batch_size": 16,
                "optimizer_steps": 4,
                "task_seed": verifier.expected_task_seed(42, "task_1"),
            }
        ],
    }
    verifier.verify_input_only_eval_contract(
        payload,
        dict(payload),
        expected_views=128,
        expected_decode_batch_size=128,
        expected_max_new_tokens=920,
    )

    payload["task_reports"][0]["optimizer_steps"] = 64
    with pytest.raises(ValueError, match="example/update/seed accounting drift"):
        verifier.verify_input_only_eval_contract(
            payload,
            dict(payload),
            expected_views=128,
            expected_decode_batch_size=128,
            expected_max_new_tokens=920,
        )


def test_matched_stream_support_pair_coverage_is_complete() -> None:
    from nvarc_qwen_task_aug_embedding_lora_ttt import support_pair_example_counts

    assert support_pair_example_counts(3, 4, 8) == [3, 3, 2]
    assert support_pair_example_counts(6, 128, 64) == [11, 11, 11, 11, 10, 10]


def test_zero_support_contract_requires_no_examples_and_no_updates() -> None:
    payload = {
        "prompt_contract": verifier.INPUT_ONLY_PROMPT_CONTRACT,
        "ttt_contract": verifier.ZERO_SUPPORT_CONTRACT,
        "task_rng_scope": verifier.TASK_RNG_SCOPE,
        "task_seed_algorithm": verifier.TASK_SEED_ALGORITHM,
        "seed": 42,
        "steps": 0,
        "train_examples": None,
        "views": verifier.expected_view_descriptors(128, 42),
        "decode_batch_size": 32,
        "max_new_tokens": 920,
        "prompt_enabled": False,
        "task_ids": ["task_1"],
        "task_reports": [
            {
                "task_id": "task_1",
                "training_examples": 0,
                "support_examples_consumed": 0,
                "optimizer_steps": 0,
                "prompt_optimizer_steps": 0,
                "initial_loss": None,
                "final_loss": None,
                "task_seed": verifier.expected_task_seed(42, "task_1"),
            }
        ],
    }
    verifier.verify_zero_support_eval_contract(
        payload,
        dict(payload),
        expected_views=128,
        expected_decode_batch_size=32,
        expected_max_new_tokens=920,
    )

    payload["task_reports"][0]["support_examples_consumed"] = 1
    with pytest.raises(ValueError, match="zero-support accounting drift"):
        verifier.verify_zero_support_eval_contract(
            payload,
            dict(payload),
            expected_views=128,
            expected_decode_batch_size=32,
            expected_max_new_tokens=920,
        )


def test_augmentation_instance_reuse_matches_preregistered_stream() -> None:
    short = verifier.augmentation_instance_reuse(
        seed=42, steps=500, batch_size=128, pairs_per_instance=4, row_count=3_000_000
    )
    long = verifier.augmentation_instance_reuse(
        seed=42, steps=5000, batch_size=128, pairs_per_instance=4, row_count=3_989_387
    )

    assert short["episode_draws"] == 16_000
    assert short["unique_episode_ids"] == 15_957
    assert short["repeat_draws"] == 43
    assert long["episode_draws"] == 160_000
    assert long["unique_episode_ids"] == 156_826
    assert long["repeat_draws"] == 3_174


def test_private_candidate_selection_prioritizes_quality_then_runtime() -> None:
    records = [
        {
            "arm": "zero_zero_support",
            "task_hits": 30,
            "macro_best_attempt_cell_accuracy": 1.0,
            "ttt_seconds": 0.0,
            "decode_seconds": 1.0,
        },
        {
            "arm": "fast",
            "task_hits": 2,
            "macro_best_attempt_cell_accuracy": 0.55,
            "ttt_seconds": 10.0,
            "decode_seconds": 2.0,
        },
        {
            "arm": "accurate",
            "task_hits": 2,
            "macro_best_attempt_cell_accuracy": 0.60,
            "ttt_seconds": 20.0,
            "decode_seconds": 3.0,
        },
    ]
    selected = verifier.select_private_candidate(records)
    assert selected["arm"] == "accurate"

    records[1]["macro_best_attempt_cell_accuracy"] = 0.60
    selected = verifier.select_private_candidate(records)
    assert selected["arm"] == "fast"


def test_conditioning_parameter_count_includes_both_tables_and_projection() -> None:
    result = {
        "family_count": 10,
        "augmentation_instance_count": 100,
        "id_dim": 4,
        "virtual_tokens": 2,
    }
    assert verifier.conditioning_parameter_count(result, hidden_size=16) == 568
