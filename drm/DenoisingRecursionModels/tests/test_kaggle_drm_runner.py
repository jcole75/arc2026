from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

from dataset.build_arc_submission_dataset import build_submission_dataset, select_tasks
from drm_runtime_retention import cleanup_completed_cohort_storage
import kaggle_drm_runner
from kaggle_drm_runner import (
    Cohort,
    CommandProgress,
    _adapt_resume_arguments,
    _adaptation_budget_arguments,
    _adapted_checkpoint_sequence,
    _base_worker_env,
    _cohort_data_paths,
    _estimate_run_plan,
    _estimated_eval_batches,
    _estimated_optimizer_steps,
    _find_nested_submission,
    _load_cached_cohort_submission,
    _prepare_cohort_data,
    _progress_message,
    _progress_snapshot,
    _resolve_warmup_steps,
    _salvage_airv_submission,
    _training_prior_overrides,
    fallback_submission,
    parse_args,
    parse_group_size,
    parse_task_id_list,
    partition_balanced_task_ids,
    partition_task_ids,
    repair_submission,
    resolve_challenges_path,
    resolve_cohort_airv_task_ids,
    resolve_cohort_max_steps,
    resolve_solutions_path,
    score_submission,
    validate_submission,
)
from models.adam_atan2_fallback import AdamATan2Fallback
import pytest
import torch


def _challenges() -> dict:
    return {
        "task_a": {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[2]], "output": [[3]]},
            ],
            "test": [{"input": [[4]]}, {"input": [[5, 5]]}],
        },
        "task_b": {
            "train": [
                {"input": [[0, 1]], "output": [[1, 0]]},
                {"input": [[2, 3]], "output": [[3, 2]]},
            ],
            "test": [{"input": [[4, 6]]}],
        },
    }


def test_group_size_modes_and_parent_task_partitioning() -> None:
    task_ids = [f"task_{index}" for index in range(9)]
    assert parse_group_size("all", task_count=9, gpu_count=4) == 9
    assert parse_group_size("0", task_count=9, gpu_count=4) == 9
    assert parse_group_size("auto", task_count=9, gpu_count=4) == 3
    assert (
        parse_group_size(
            "auto",
            task_count=9,
            gpu_count=4,
            auto_cohorts_per_gpu=1,
        )
        == 3
    )
    assert parse_group_size("1", task_count=9, gpu_count=4) == 1
    assert (
        parse_group_size(
            "auto",
            task_count=240,
            gpu_count=4,
            auto_cohorts_per_gpu=1,
            max_group_size=30,
        )
        == 30
    )
    assert parse_group_size("all", task_count=120, gpu_count=4, max_group_size=30) == 30
    assert parse_group_size("all", task_count=4, gpu_count=4, max_group_size=30) == 4
    assert partition_task_ids(task_ids, 3) == [
        ("task_0", "task_1", "task_2"),
        ("task_3", "task_4", "task_5"),
        ("task_6", "task_7", "task_8"),
    ]


def test_cost_balancing_keeps_parent_tasks_whole_and_spreads_multi_query_work() -> None:
    challenges = {
        task_id: {
            "train": [{"input": [[0]], "output": [[0]]}],
            "test": [{"input": [[0]]} for _ in range(query_count)],
        }
        for task_id, query_count in (
            ("heavy_a", 3),
            ("heavy_b", 3),
            ("light_a", 1),
            ("light_b", 1),
        )
    }
    balanced = partition_balanced_task_ids(
        challenges,
        2,
        ttt_task_epochs_per_parent=1,
        airv_augmentations_per_test_item=10,
    )
    assert len(balanced) == 2
    assert all(len(cohort) == 2 for cohort in balanced)
    assert {task_id for cohort in balanced for task_id in cohort} == set(challenges)
    assert all(
        sum(len(challenges[task_id]["test"]) for task_id in cohort) == 4
        for cohort in balanced
    )


def test_run_plan_reports_work_and_fixed_queue_critical_path(tmp_path: Path) -> None:
    challenges = {
        "task_a": {
            "train": [
                {"input": [[0]], "output": [[0]]},
                {"input": [[1]], "output": [[1]]},
            ],
            "test": [{"input": [[2]]}, {"input": [[3]]}],
        },
        "task_b": {
            "train": [{"input": [[0]], "output": [[0]]}],
            "test": [{"input": [[1]]}],
        },
    }
    cohorts = [
        Cohort(0, ("task_a",), tmp_path / "cohort_0000"),
        Cohort(1, ("task_b",), tmp_path / "cohort_0001"),
    ]
    estimate = _estimate_run_plan(
        challenges,
        cohorts,
        gpu_count=2,
        ttt_task_epochs_per_parent=250,
        ttt_batch_size=24,
        airv_augmentations_per_test_item=500,
        cohort_max_steps={cohort.label: 0 for cohort in cohorts},
    )

    assert estimate["wave_count"] == 1
    assert estimate["total_ttt_steps"] == 30
    assert estimate["total_airv_views_upper_bound"] == 1503
    assert estimate["critical_path_ttt_seconds"] == 50
    assert estimate["critical_path_airv_seconds"] == pytest.approx(1002 / 1.1)
    assert estimate["critical_path_seconds"] == pytest.approx(50 + 1002 / 1.1)

    snapshot_estimate = _estimate_run_plan(
        challenges,
        cohorts,
        gpu_count=2,
        ttt_task_epochs_per_parent=250,
        ttt_batch_size=24,
        airv_augmentations_per_test_item=500,
        cohort_max_steps={cohort.label: 0 for cohort in cohorts},
        ema_snapshot_every=15,
    )
    assert snapshot_estimate["total_airv_views_upper_bound"] == 2505
    assert snapshot_estimate["cohorts"][0]["airv_checkpoint_count_estimate"] == 2


def test_default_kaggle_budget_is_per_parent_and_per_test_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "DRM_AIRV_AUGMENTATIONS",
        "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM",
        "DRM_TTT_AUGMENTATION_POOL_PER_PARENT",
        "DRM_TTT_TASK_EPOCHS_PER_PARENT",
        "DRM_TTT_ADAPT_EPOCHS",
        "DRM_TTT_MAX_STEPS",
        "DRM_TTT_SAMPLING_MODE",
        "DRM_TTT_GRADIENT_ACCUMULATION_STEPS",
        "DRM_CONFIG_NAME",
        "DRM_SUPPORT_AUX",
        "DRM_TTT_EMA_RATE",
        "DRM_EVAL_SEED",
        "DRM_LR_WARMUP_FRACTION",
        "DRM_TTT_DETERMINISTIC",
        "DRM_TTT_DETERMINISTIC_SDPA_BACKEND",
        "DRM_SOLUTIONS_PATH",
        "DRM_SCORE_REPORT_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    args = parse_args(["--checkpoint", str(tmp_path / "step_100000")])
    assert args.config_name == "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"
    assert args.ttt_task_epochs_per_parent == 3500
    assert args.ttt_num_aug == 300
    assert args.airv_num_aug == 64
    assert args.ttt_max_steps == 3500
    assert args.ttt_sampling_mode == "materialized_epochs"
    assert args.ttt_gradient_accumulation_steps == 1
    assert args.support_aux == "none"
    assert args.ema_rate == pytest.approx(0.999)
    assert args.eval_seed == 20260803
    assert args.lr_warmup_fraction == pytest.approx(500 / 3500)
    assert args.adapt_epochs is None
    assert args.progress_interval_seconds == 120
    assert args.deterministic_ttt is False
    assert args.deterministic_sdpa_backend == "flash"


def test_ttt_gradient_accumulation_env_sets_optimizer_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DRM_TTT_BATCH_SIZE", "12")
    monkeypatch.setenv("DRM_TTT_GRADIENT_ACCUMULATION_STEPS", "3")
    args = parse_args(["--checkpoint", str(tmp_path / "step_100000")])

    assert args.ttt_batch_size == 12
    assert args.ttt_gradient_accumulation_steps == 3


def test_online_complete_puzzle_ttt_uses_an_exact_step_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DRM_TTT_ADAPT_EPOCHS", raising=False)
    args = parse_args(
        [
            "--checkpoint",
            str(tmp_path / "step_100000"),
            "--ttt-sampling-mode",
            "online_complete_puzzles",
            "--ttt-num-aug",
            "0",
            "--ttt-max-steps",
            "3500",
        ]
    )
    assert _adaptation_budget_arguments(
        args,
        effective_max_steps=3500,
        adapt_epochs=None,
    ) == ["--online-steps", "3500"]

    args.ttt_num_aug = 1
    with pytest.raises(ValueError, match="ttt-num-aug=0"):
        _adaptation_budget_arguments(
            args,
            effective_max_steps=3500,
            adapt_epochs=None,
        )


def test_online_complete_puzzle_plan_is_batch_size_independent() -> None:
    challenges = _challenges()
    cohorts = [
        Cohort(index=0, task_ids=tuple(challenges), root=Path("/tmp/cohort"))
    ]
    estimates = [
        _estimate_run_plan(
            challenges,
            cohorts,
            gpu_count=1,
            ttt_task_epochs_per_parent=3500,
            ttt_batch_size=batch_size,
            airv_augmentations_per_test_item=8,
            cohort_max_steps={"cohort_0000": 3500},
            ttt_sampling_mode="online_complete_puzzles",
        )
        for batch_size in (6, 12, 24)
    ]

    assert [estimate["total_ttt_steps"] for estimate in estimates] == [
        3500,
        3500,
        3500,
    ]
    assert all(
        estimate["ttt_sampling_mode"] == "online_complete_puzzles"
        for estimate in estimates
    )


def test_online_complete_puzzle_ttt_rejects_legacy_epoch_overrides(
    tmp_path: Path,
) -> None:
    args = parse_args(
        [
            "--checkpoint",
            str(tmp_path / "step_100000"),
            "--ttt-sampling-mode",
            "online_complete_puzzles",
            "--ttt-num-aug",
            "0",
            "--adapt-epochs",
            "100",
        ]
    )
    with pytest.raises(ValueError, match="adapt-epochs"):
        _adaptation_budget_arguments(
            args,
            effective_max_steps=3500,
            adapt_epochs=100,
        )


def test_adapt_resume_flag_tracks_the_live_recovery_file(tmp_path: Path) -> None:
    state = tmp_path / "latest_training_state.json"
    assert _adapt_resume_arguments(True, tmp_path) == []
    state.write_text("{}", encoding="utf-8")
    assert _adapt_resume_arguments(True, tmp_path) == ["--resume"]
    state.unlink()
    assert _adapt_resume_arguments(True, tmp_path) == []
    assert _adapt_resume_arguments(False, tmp_path) == []


def test_ttt_progress_snapshot_and_eta_use_fresh_stage_baseline(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "ttt.log"
    log_path.write_text(
        "\n".join(
            (
                "[finetune] resumed full-weight stage source_step=100000 "
                "fresh_step=100 target_steps=500 epochs=250 batch=24 ema=0.999",
                "[finetune] epoch_chunk=2/10 epochs_per_chunk=25 step=125/500",
                "[finetune] set=train step=150/500 lm_loss=0.1 accuracy=0.9 lr=1e-5",
            )
        ),
        encoding="utf-8",
    )
    progress = CommandProgress("ttt", 500, "optimizer_steps")
    snapshot = _progress_snapshot(log_path, progress)

    assert snapshot.completed_units == 150
    assert snapshot.total_units == 500
    assert snapshot.baseline_units == 100
    message = _progress_message(
        label="cohort_0000/gpu0/ttt/b24",
        progress=progress,
        snapshot=snapshot,
        elapsed_seconds=100,
        deadline_seconds=10_000,
    )
    assert "progress=150/500 optimizer_steps (30.0%)" in message
    assert "rate=0.5 optimizer_steps/s" in message
    assert "stage_ETA=11m40s" in message


def test_airv_progress_counts_completed_batches_and_views_across_checkpoints(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "airv.log"
    log_path.write_text(
        "\n".join(
            (
                "[eval] plan batches=2 views=300 batch_size=256",
                "[eval] completed test batch 1/2 | views=256/300",
                "[eval] completed test batch 2/2 | views=300/300",
                "[eval] plan batches=2 views=300 batch_size=256",
                "[eval] completed test batch 1/2 | views=256/300",
            )
        ),
        encoding="utf-8",
    )
    progress = CommandProgress("airv", 4, "batches", total_views=600)
    snapshot = _progress_snapshot(log_path, progress)

    assert snapshot.completed_units == 3
    assert snapshot.total_units == 4
    assert snapshot.completed_views == 556
    assert snapshot.total_views == 600
    message = _progress_message(
        label="cohort_0000/gpu0/airv/b256",
        progress=progress,
        snapshot=snapshot,
        elapsed_seconds=60,
        deadline_seconds=10_000,
    )
    assert "progress=3/4 batches (75.0%); views=556/600" in message
    assert "rate=9.27 views/s" in message
    assert "stage_ETA=5s" in message


def test_estimated_eval_batches_use_realized_test_examples(tmp_path: Path) -> None:
    test_dir = tmp_path / "test"
    test_dir.mkdir(parents=True)
    (test_dir / "dataset.json").write_text(
        json.dumps({"total_puzzles": 3, "mean_puzzle_examples": 100.0}),
        encoding="utf-8",
    )

    assert _estimated_eval_batches(data_path=tmp_path, batch_size=256) == 2
    assert (
        _estimated_eval_batches(
            data_path=tmp_path,
            batch_size=128,
            checkpoint_count=2,
        )
        == 6
    )


def test_visible_task_limit_defaults_to_full_and_reads_explicit_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DRM_PUBLIC_MAX_TASKS", raising=False)
    monkeypatch.delenv("DRM_MAX_TASKS", raising=False)
    args = parse_args(["--checkpoint", str(tmp_path / "step_100000")])
    assert args.public_max_tasks == 0
    assert args.max_tasks == 0

    monkeypatch.setenv("DRM_PUBLIC_MAX_TASKS", "7")
    args = parse_args(["--checkpoint", str(tmp_path / "step_100000")])
    assert args.public_max_tasks == 7

    monkeypatch.setenv("DRM_MAX_TASKS", "3")
    args = parse_args(["--checkpoint", str(tmp_path / "step_100000")])
    assert args.max_tasks == 3


def test_per_task_budget_normalizes_compute_across_group_sizes() -> None:
    assert resolve_cohort_max_steps(
        2000,
        cohort_task_count=30,
        reference_group_size=30,
        budget_mode="per-task",
    ) == 2000
    assert resolve_cohort_max_steps(
        2000,
        cohort_task_count=15,
        reference_group_size=30,
        budget_mode="per-task",
    ) == 1000
    assert resolve_cohort_max_steps(
        2000,
        cohort_task_count=1,
        reference_group_size=30,
        budget_mode="per-task",
    ) == 67
    assert resolve_cohort_max_steps(
        2000,
        cohort_task_count=1,
        reference_group_size=30,
        budget_mode="per-cohort",
    ) == 2000


def test_task_epoch_budget_scales_with_parent_tasks_and_survives_batch_backoff(
    tmp_path: Path,
) -> None:
    visible = tmp_path / "visible"
    hidden = tmp_path / "hidden"
    for root, task_count in ((visible, 15), (hidden, 30)):
        train = root / "train"
        train.mkdir(parents=True)
        (train / "dataset.json").write_text(
            json.dumps(
                {
                    "total_groups": task_count,
                    "mean_puzzle_examples": 3.0,
                }
            ),
            encoding="utf-8",
        )

    assert _estimated_optimizer_steps(
        data_path=visible,
        adapt_epochs=250,
        batch_size=24,
        max_steps=0,
    ) == 468
    assert _estimated_optimizer_steps(
        data_path=hidden,
        adapt_epochs=250,
        batch_size=24,
        max_steps=0,
    ) == 937
    # The parent-task epoch count remains 250 after an OOM retry; the smaller
    # optimizer batch produces more steps rather than halving example exposure.
    assert _estimated_optimizer_steps(
        data_path=visible,
        adapt_epochs=250,
        batch_size=12,
        max_steps=0,
    ) == 937


def test_fractional_warmups_follow_each_cohort_schedule() -> None:
    assert _resolve_warmup_steps(
        total_steps=468,
        absolute_steps=None,
        fraction=0.10,
    ) == 47
    assert _resolve_warmup_steps(
        total_steps=937,
        absolute_steps=None,
        fraction=0.10,
    ) == 94
    assert _resolve_warmup_steps(
        total_steps=468,
        absolute_steps=2000,
        fraction=0.10,
    ) == 468


def test_combined_adamatan2_schedule_scales_with_cohort_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DRM_TTT_EMA_RATE", "0.9994")
    monkeypatch.setenv("DRM_EVAL_SEED", "4242")
    monkeypatch.setenv("DRM_ADVERSARIAL_WARMUP_FRACTION", "0.05")
    monkeypatch.setenv("DRM_WEIGHT_NOISE_WARMUP_FRACTION", "0.02")
    monkeypatch.setenv("DRM_WEIGHT_NOISE_ANNEAL_START_FRACTION", "0.60")
    monkeypatch.setenv("DRM_WEIGHT_NOISE_ANNEAL_END_FRACTION", "0.80")
    args = parse_args(["--checkpoint", str(tmp_path / "step_900000")])

    overrides, schedule = _training_prior_overrides(args, total_steps=8334)

    assert args.ema_rate == pytest.approx(0.9994)
    assert args.eval_seed == 4242
    assert schedule == {
        "adversarial_assistant_warmup_steps": 417,
        "training_recurrent_weight_noise_warmup_steps": 167,
        "training_recurrent_weight_noise_anneal_start_step": 5000,
        "training_recurrent_weight_noise_anneal_end_step": 6667,
    }
    assert "arch.adversarial_assistant_warmup_steps=417" in overrides
    assert "arch.training_recurrent_weight_noise_anneal_end_step=6667" in overrides


def test_parse_and_resolve_airv_task_ids() -> None:
    assert parse_task_id_list("") is None
    assert parse_task_id_list("  ") is None
    assert parse_task_id_list("a, b  c") == ("a", "b", "c")
    assert resolve_cohort_airv_task_ids(("t1", "t2", "t3"), None) == ("t1", "t2", "t3")
    assert resolve_cohort_airv_task_ids(("t1", "t2", "t3"), ("t3", "t1")) == ("t1", "t3")
    assert resolve_cohort_airv_task_ids(("t1", "t2"), ("t9",), available=("t1", "t2", "t9")) == ()
    try:
        resolve_cohort_airv_task_ids(("t1",), ("missing",))
    except ValueError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("expected unknown AIRV ids to fail")


def test_airv_subset_splits_shared_dataset_and_shrinks_eval_plan(
    tmp_path: Path,
) -> None:
    cohort = Cohort(
        index=0,
        task_ids=("task_a", "task_b"),
        root=tmp_path / "cohort",
        airv_task_ids=("task_a",),
    )
    paths = _cohort_data_paths(
        cohort,
        args=SimpleNamespace(ttt_num_aug=8, airv_num_aug=8),
    )
    assert paths.ttt != paths.airv

    plan = _estimate_run_plan(
        _challenges(),
        [cohort],
        gpu_count=1,
        ttt_task_epochs_per_parent=10,
        ttt_batch_size=2,
        airv_augmentations_per_test_item=3,
        cohort_max_steps={"cohort_0000": 100},
    )
    assert plan["cohorts"][0]["task_count"] == 2
    assert plan["total_airv_views_upper_bound"] == 4 * 2


def test_ttt_and_airv_datasets_share_storage_only_for_matching_view_counts(
    tmp_path: Path,
) -> None:
    cohort = Cohort(index=0, task_ids=("task_a",), root=tmp_path / "cohort")
    shared = _cohort_data_paths(
        cohort,
        args=SimpleNamespace(ttt_num_aug=1000, airv_num_aug=1000),
    )
    assert shared.ttt == shared.airv == cohort.root / "data" / "shared"

    split = _cohort_data_paths(
        cohort,
        args=SimpleNamespace(ttt_num_aug=500, airv_num_aug=1000),
    )
    assert split.ttt == cohort.root / "data" / "ttt"
    assert split.airv == cohort.root / "data" / "airv"


def test_completed_cohort_cleanup_reclaims_payloads_and_keeps_audit_outputs(
    tmp_path: Path,
) -> None:
    root = tmp_path / "cohort_0000"
    data_payload = root / "data" / "ttt" / "train" / "all__inputs.npy"
    final_checkpoint = root / "runs" / "fingerprint" / "adapt" / "step_1750"
    recovery_checkpoint = (
        root
        / "runs"
        / "fingerprint"
        / "adapt"
        / "training_state_step_1500.pt"
    )
    cache_payload = root / "cache" / "numba" / "kernel.nbc"
    for path in (data_payload, final_checkpoint, recovery_checkpoint, cache_payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 32)

    run_root = root / "runs" / "fingerprint"
    (run_root / "run_spec.json").write_text("{}\n", encoding="utf-8")
    (run_root / "adapt" / "finetune_report.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (run_root / "adapt" / "latest_checkpoint.json").write_text(
        '{"checkpoint":"step_1750"}\n', encoding="utf-8"
    )
    (run_root / "adapt" / "step_1750.json").write_text(
        '{"checkpoint":"step_1750"}\n', encoding="utf-8"
    )
    inference_output = run_root / "eval" / "evaluators" / "submission.json"
    inference_output.parent.mkdir(parents=True, exist_ok=True)
    inference_output.write_text("{}\n", encoding="utf-8")
    (root / "logs" / "ttt.log").parent.mkdir(parents=True, exist_ok=True)
    (root / "logs" / "ttt.log").write_text("completed\n", encoding="utf-8")
    cache_metadata = root / "cache" / "numba" / "metadata.json"
    cache_metadata.write_text("{}\n", encoding="utf-8")

    result = cleanup_completed_cohort_storage(
        root,
        status="complete",
        enabled=True,
    )

    assert result["status"] == "cleaned"
    assert result["removed_file_count"] == 4
    assert result["removed_bytes"] == 4 * 32
    assert not data_payload.exists()
    assert not final_checkpoint.exists()
    assert not recovery_checkpoint.exists()
    assert not cache_payload.exists()
    assert (run_root / "run_spec.json").is_file()
    assert (run_root / "adapt" / "finetune_report.json").is_file()
    assert (run_root / "adapt" / "latest_checkpoint.json").is_file()
    assert (run_root / "adapt" / "step_1750.json").is_file()
    assert inference_output.is_file()
    assert (root / "logs" / "ttt.log").is_file()
    assert cache_metadata.is_file()


def test_multiwave_cleanup_bounds_success_storage_and_preserves_failures(
    tmp_path: Path,
) -> None:
    successful_payload_bytes = 0
    failed_root = tmp_path / "cohort_0007"
    for index in range(12):
        root = tmp_path / f"cohort_{index:04d}"
        checkpoint = root / "runs" / "fingerprint" / "adapt" / f"step_{index + 1}"
        array = root / "data" / "ttt" / "train" / "all__inputs.npy"
        for path in (checkpoint, array):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"p" * 64)
        (root / "runs" / "fingerprint" / "submission.json").write_text(
            "{}\n", encoding="utf-8"
        )
        status = "failed" if index == 7 else "complete"
        result = cleanup_completed_cohort_storage(
            root,
            status=status,
            enabled=True,
        )
        if status == "complete":
            successful_payload_bytes += 128
            assert result["status"] == "cleaned"
            assert result["removed_bytes"] == 128
            assert not checkpoint.exists()
            assert not array.exists()
        else:
            failed_root = root
            assert result["status"] == "skipped"
            assert checkpoint.is_file()
            assert array.is_file()

    retained_payload_bytes = sum(
        path.stat().st_size
        for path in failed_root.rglob("*")
        if path.is_file()
        and (
            path.name.startswith("step_")
            or path.name.endswith(".npy")
        )
    )
    assert successful_payload_bytes == 11 * 128
    assert retained_payload_bytes == 128


def test_cleanup_unlink_failure_is_reported_without_touching_commit_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "cohort_0000"
    blocked = root / "runs" / "fingerprint" / "adapt" / "step_2"
    removable = root / "runs" / "fingerprint" / "adapt" / "step_1"
    marker = root / "runs" / "fingerprint" / "submission.json"
    for path in (blocked, removable, marker):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 8)

    original_unlink = Path.unlink

    def flaky_unlink(path: Path, *args: object, **kwargs: object) -> None:
        if path == blocked:
            raise OSError("simulated low-space unlink failure")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    result = cleanup_completed_cohort_storage(
        root,
        status="complete",
        enabled=True,
    )

    assert result["status"] == "error"
    assert result["removed_bytes"] == 8
    assert blocked.is_file()
    assert not removable.exists()
    assert marker.is_file()


def test_cleanup_flag_defaults_off_and_can_be_enabled_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DRM_CLEANUP_COMPLETED_COHORTS", raising=False)
    assert parse_args(["--checkpoint", "/tmp/checkpoint"]).cleanup_completed_cohorts is False
    monkeypatch.setenv("DRM_CLEANUP_COMPLETED_COHORTS", "true")
    assert parse_args(["--checkpoint", "/tmp/checkpoint"]).cleanup_completed_cohorts is True


def test_distinct_ttt_and_airv_view_budgets_build_matched_datasets(
    tmp_path: Path,
) -> None:
    challenges_path = tmp_path / "arc-agi_evaluation_challenges.json"
    challenges_path.write_text(json.dumps(_challenges()), encoding="utf-8")
    cohort = Cohort(index=0, task_ids=("task_a",), root=tmp_path / "cohort")
    manifest = _prepare_cohort_data(
        cohort,
        challenges_path=challenges_path,
        source_sha256=kaggle_drm_runner._sha256(challenges_path),
        args=SimpleNamespace(
            rebuild_data=False,
            ttt_num_aug=1,
            airv_num_aug=2,
            seed=7,
        ),
    )

    assert manifest["shared_dataset"] is False
    assert manifest["ttt"]["num_aug"] == 1
    assert manifest["airv"]["num_aug"] == 2
    assert Path(manifest["ttt_data_path"], "train", "dataset.json").is_file()
    assert Path(manifest["airv_data_path"], "test", "dataset.json").is_file()


def test_worker_preserves_parent_visible_gpu_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-alpha,GPU-beta")
    cohort = Cohort(index=0, task_ids=("task_a",), root=tmp_path / "cohort")
    env = _base_worker_env(
        root=tmp_path,
        cohort=cohort,
        gpu_index=1,
        compile_enabled=False,
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-beta"


def test_kaggle_directory_archive_extracts_to_expected_drm_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = Path(__file__).resolve().parents[3]
    notebook_path = project_root / "notebooks" / "arc-2026-drm-kaggle.py"
    monkeypatch.delenv("DRM_PUBLIC_MAX_TASKS", raising=False)
    monkeypatch.delenv("DRM_MAX_TASKS", raising=False)
    monkeypatch.delenv("DRM_CONFIG_NAME", raising=False)
    monkeypatch.delenv("DRM_SUPPORT_AUX", raising=False)
    monkeypatch.delenv("DRM_TTT_EMA_RATE", raising=False)
    monkeypatch.delenv("DRM_TTT_TASK_EPOCHS_PER_PARENT", raising=False)
    monkeypatch.delenv("DRM_TTT_AUGMENTATION_POOL_PER_PARENT", raising=False)
    monkeypatch.delenv("DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM", raising=False)
    monkeypatch.delenv("DRM_TTT_BATCH_SIZE", raising=False)
    monkeypatch.delenv("DRM_TTT_SAMPLING_MODE", raising=False)
    monkeypatch.delenv("DRM_SCORE_REPORT_PATH", raising=False)
    spec = importlib.util.spec_from_file_location("arc_2026_drm_kaggle", notebook_path)
    assert spec is not None and spec.loader is not None
    notebook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook)
    assert os.environ["DRM_PUBLIC_MAX_TASKS"] == "0"
    assert "DRM_MAX_TASKS" not in os.environ
    assert os.environ["DRM_CONFIG_NAME"] == (
        "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"
    )
    assert os.environ["DRM_SUPPORT_AUX"] == "none"
    assert os.environ["DRM_TTT_EMA_RATE"] == "0.999"
    assert os.environ["DRM_TTT_TASK_EPOCHS_PER_PARENT"] == "3500"
    assert os.environ["DRM_TTT_AUGMENTATION_POOL_PER_PARENT"] == "300"
    assert os.environ["DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM"] == "64"
    assert os.environ["DRM_TTT_BATCH_SIZE"] == "12"
    assert os.environ["DRM_TTT_SAMPLING_MODE"] == "materialized_epochs"
    assert os.environ["DRM_SCORE_REPORT_PATH"] == "/kaggle/working/score_report.json"

    archive_source = tmp_path / "archive_source" / "drm"
    runner = archive_source / "DenoisingRecursionModels" / "kaggle_drm_runner.py"
    runner.parent.mkdir(parents=True)
    runner.write_text("# packaged runner\n", encoding="utf-8")
    dataset_root = tmp_path / "mounted_dataset"
    dataset_root.mkdir()
    shutil.make_archive(
        str(dataset_root / "drm"),
        "zip",
        root_dir=archive_source,
    )

    working_root = tmp_path / "working"
    runtime_root = working_root / "drm-runtime"
    output_root = working_root / "drm-output"
    output_root.mkdir(parents=True)
    resume_marker = output_root / "resume-state.json"
    resume_marker.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(notebook, "WORKING_ROOT", working_root)
    monkeypatch.setattr(notebook, "RUNTIME_ROOT", runtime_root)
    monkeypatch.setenv("DRM_OUTPUT_DIR", str(output_root))
    monkeypatch.setattr(notebook, "resolve_dataset", lambda *_args, **_kwargs: dataset_root)
    notebook.copy_code_dataset()

    assert (
        runtime_root / "DenoisingRecursionModels" / "kaggle_drm_runner.py"
    ).is_file()
    assert resume_marker.is_file()
    assert runtime_root.resolve() != Path(os.environ["DRM_OUTPUT_DIR"]).resolve()


def test_copy_code_dataset_accepts_extracted_dir_mode_zip_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = Path(__file__).resolve().parents[3]
    notebook_path = project_root / "notebooks" / "arc-2026-drm-kaggle.py"
    spec = importlib.util.spec_from_file_location("arc_2026_drm_kaggle_extracted", notebook_path)
    assert spec is not None and spec.loader is not None
    notebook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook)

    dataset_root = tmp_path / "mounted_dataset"
    runner = dataset_root / "DenoisingRecursionModels" / "kaggle_drm_runner.py"
    runner.parent.mkdir(parents=True)
    runner.write_text("# extracted runner\n", encoding="utf-8")

    working_root = tmp_path / "working"
    runtime_root = working_root / "drm-runtime"
    monkeypatch.setattr(notebook, "WORKING_ROOT", working_root)
    monkeypatch.setattr(notebook, "RUNTIME_ROOT", runtime_root)
    monkeypatch.setattr(notebook, "resolve_dataset", lambda *_args, **_kwargs: dataset_root)

    drm_root = notebook.copy_code_dataset()
    assert (drm_root / "kaggle_drm_runner.py").is_file()
    assert drm_root == runtime_root / "DenoisingRecursionModels"


def test_drm_notebook_and_exporter_always_set_python_kernelspec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = Path(__file__).resolve().parents[3]
    notebook_path = project_root / "notebooks" / "arc-2026-drm-kaggle.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"

    script_path = project_root / "scripts" / "export_kaggle_notebook.py"
    monkeypatch.syspath_prepend(str(project_root / "scripts"))
    spec = importlib.util.spec_from_file_location("export_kaggle_notebook_test", script_path)
    assert spec is not None and spec.loader is not None
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    bare_notebook = tmp_path / "bare.ipynb"
    bare_notebook.write_text(
        json.dumps(
            {
                "cells": [],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    exported = exporter.strip_notebook_outputs(bare_notebook)
    assert exported["metadata"]["kernelspec"] == {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }


def test_drm_asset_staging_keeps_wheels_and_checkpoint_at_dataset_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(project_root / "scripts"))
    script_path = project_root / "scripts" / "upload_drm_asset_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("upload_drm_asset", script_path)
    assert spec is not None and spec.loader is not None
    uploader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(uploader)

    wheel_source = tmp_path / "wheels"
    wheel_source.mkdir()
    (wheel_source / "example-1.0-py3-none-any.whl").write_bytes(b"wheel")
    wheel_payload = tmp_path / "wheel_payload"
    wheel_payload.mkdir()
    uploader._stage_wheelhouse(
        wheel_source,
        wheel_payload,
        "jcole75/test-wheelhouse",
    )
    assert (wheel_payload / "example-1.0-py3-none-any.whl").is_file()
    assert not (wheel_payload / "wheelhouse").exists()

    checkpoint = tmp_path / "step_123"
    checkpoint.write_bytes(b"x" * (1024 * 1024 + 1))
    checkpoint_payload = tmp_path / "checkpoint_payload"
    checkpoint_payload.mkdir()
    uploader._stage_checkpoint(
        checkpoint,
        checkpoint_payload,
        "jcole75/test-model",
        config_name="cfg_test_vicreg",
    )
    assert (checkpoint_payload / "step_123").stat().st_size == 1024 * 1024 + 1
    manifest = json.loads(
        (checkpoint_payload / "checkpoint_manifest.json").read_text()
    )
    assert manifest["checkpoint"] == "step_123"
    assert manifest["kaggle_config_name"] == "cfg_test_vicreg"


def test_checkpoint_manifest_rejects_kernel_config_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = Path(__file__).resolve().parents[3]
    notebook_path = project_root / "notebooks" / "arc-2026-drm-kaggle.py"
    monkeypatch.setenv("DRM_CONFIG_NAME", "cfg_expected")
    spec = importlib.util.spec_from_file_location(
        "arc_2026_drm_kaggle_manifest",
        notebook_path,
    )
    assert spec is not None and spec.loader is not None
    notebook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook)

    model_root = tmp_path / "model"
    model_root.mkdir()
    checkpoint = model_root / "step_456"
    checkpoint.write_bytes(b"x" * (1024 * 1024 + 1))
    manifest_path = model_root / "checkpoint_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "checkpoint": checkpoint.name,
                "kaggle_config_name": "cfg_expected",
                "bytes": checkpoint.stat().st_size,
                "sha256": notebook.sha256_file(checkpoint),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        notebook,
        "resolve_dataset",
        lambda *_args, **_kwargs: model_root,
    )
    staging_root = tmp_path / "staging"
    staging_root.mkdir()
    staged_checkpoint = staging_root / checkpoint.name
    staged_checkpoint.write_bytes(b"y" * checkpoint.stat().st_size)
    monkeypatch.setattr(notebook, "CHECKPOINT_STAGING_ROOT", staging_root)
    assert notebook.resolve_checkpoint() == staged_checkpoint.resolve()
    assert staged_checkpoint.read_bytes() == checkpoint.read_bytes()

    manifest_path.write_text(
        json.dumps(
            {
                "checkpoint": checkpoint.name,
                "kaggle_config_name": "cfg_wrong_arch",
                "bytes": checkpoint.stat().st_size,
                "sha256": notebook.sha256_file(checkpoint),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="declares config"):
        notebook.resolve_checkpoint()


def test_checkpoint_manifest_rejects_size_and_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = Path(__file__).resolve().parents[3]
    notebook_path = project_root / "notebooks" / "arc-2026-drm-kaggle.py"
    monkeypatch.setenv("DRM_CONFIG_NAME", "cfg_expected")
    spec = importlib.util.spec_from_file_location(
        "arc_2026_drm_kaggle_manifest_integrity",
        notebook_path,
    )
    assert spec is not None and spec.loader is not None
    notebook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook)

    model_root = tmp_path / "model"
    model_root.mkdir()
    checkpoint = model_root / "step_789"
    checkpoint.write_bytes(b"x" * (1024 * 1024 + 1))
    manifest_path = model_root / "checkpoint_manifest.json"
    monkeypatch.setattr(
        notebook,
        "resolve_dataset",
        lambda *_args, **_kwargs: model_root,
    )

    manifest = {
        "checkpoint": checkpoint.name,
        "kaggle_config_name": "cfg_expected",
        "bytes": checkpoint.stat().st_size + 1,
        "sha256": notebook.sha256_file(checkpoint),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="size does not match"):
        notebook.resolve_checkpoint()

    manifest["bytes"] = checkpoint.stat().st_size
    manifest["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sha256 does not match"):
        notebook.resolve_checkpoint()


def test_checkpoint_manifest_accepts_known_width2048_config_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = Path(__file__).resolve().parents[3]
    notebook_path = project_root / "notebooks" / "arc-2026-drm-kaggle.py"
    monkeypatch.setenv(
        "DRM_CONFIG_NAME",
        "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval",
    )
    spec = importlib.util.spec_from_file_location(
        "arc_2026_drm_kaggle_manifest_alias",
        notebook_path,
    )
    assert spec is not None and spec.loader is not None
    notebook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notebook)

    model_root = tmp_path / "model"
    model_root.mkdir()
    checkpoint = model_root / "step_456"
    checkpoint.write_bytes(b"x" * (1024 * 1024 + 1))
    (model_root / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "checkpoint": checkpoint.name,
                "kaggle_config_name": (
                    "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_"
                    "attack_weight001_adamatan2_kaggle_eval"
                ),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        notebook,
        "resolve_dataset",
        lambda *_args, **_kwargs: model_root,
    )
    monkeypatch.setattr(notebook, "CHECKPOINT_STAGING_ROOT", tmp_path / "staging")

    assert notebook.resolve_checkpoint().name == checkpoint.name


def test_cached_submission_is_scoped_by_run_fingerprint(tmp_path: Path) -> None:
    challenges = _challenges()
    cohort = Cohort(
        index=0,
        task_ids=("task_a",),
        root=tmp_path / "cohort",
    )
    run_spec = {"checkpoint_sha256": "checkpoint-a", "max_steps": 10}
    run_root = cohort.root / "runs" / kaggle_drm_runner._json_sha256(run_spec)
    run_root.mkdir(parents=True)
    cached = {"task_a": fallback_submission(challenges)["task_a"]}
    (run_root / "submission.json").write_text(json.dumps(cached), encoding="utf-8")
    args = SimpleNamespace(resume=True, compile=False, python=str(tmp_path / "missing-python"))

    reused, details = kaggle_drm_runner.run_cohort(
        cohort,
        run_spec=run_spec,
        effective_max_steps=10,
        gpu_index=0,
        root=tmp_path,
        checkpoint=tmp_path / "checkpoint",
        challenges=challenges,
        args=args,
        deadline=None,
    )
    assert reused == cached
    assert details["status"] == "reused_submission"

    with pytest.raises(FileNotFoundError, match="missing-python"):
        kaggle_drm_runner.run_cohort(
            cohort,
            run_spec={"checkpoint_sha256": "checkpoint-b", "max_steps": 10},
            effective_max_steps=10,
            gpu_index=0,
            root=tmp_path,
            checkpoint=tmp_path / "checkpoint",
            challenges=challenges,
            args=args,
            deadline=None,
        )


def test_load_cached_cohort_submission_requires_matching_valid_rows(
    tmp_path: Path,
) -> None:
    challenges = _challenges()
    cohort = Cohort(
        index=0,
        task_ids=("task_a",),
        root=tmp_path / "cohort",
    )
    run_spec = {"checkpoint_sha256": "checkpoint-a", "max_steps": 10}
    cached_path = (
        cohort.root
        / "runs"
        / kaggle_drm_runner._json_sha256(run_spec)
        / "submission.json"
    )
    cached_path.parent.mkdir(parents=True)
    cached = {"task_a": fallback_submission(challenges)["task_a"]}
    cached_path.write_text(json.dumps(cached), encoding="utf-8")

    assert _load_cached_cohort_submission(
        cohort,
        run_spec=run_spec,
        challenges=challenges,
    ) == cached
    assert (
        _load_cached_cohort_submission(
            cohort,
            run_spec={"checkpoint_sha256": "checkpoint-b", "max_steps": 10},
            challenges=challenges,
        )
        is None
    )

    cached_path.write_text(
        json.dumps({"task_a": cached["task_a"][:1]}), encoding="utf-8"
    )
    assert (
        _load_cached_cohort_submission(
            cohort,
            run_spec=run_spec,
            challenges=challenges,
        )
        is None
    )

    cached_path.write_text("{not-json", encoding="utf-8")
    assert (
        _load_cached_cohort_submission(
            cohort,
            run_spec=run_spec,
            challenges=challenges,
        )
        is None
    )


def test_main_prehydrates_cached_rows_before_deadline_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    challenges = _challenges()
    challenges_path = tmp_path / "arc-agi_evaluation_challenges.json"
    challenges_path.write_text(json.dumps(challenges), encoding="utf-8")
    solutions_path = tmp_path / "arc-agi_evaluation_solutions.json"
    solutions_path.write_text(
        json.dumps(
            {
                "task_a": [[[9]], [[6]]],
                "task_b": [[[4, 6]]],
            }
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "step_10"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "run"
    submission_path = tmp_path / "submission.json"
    score_report_path = tmp_path / "score_report.json"
    run_spec = {"fixed": "fingerprint"}
    cohort = Cohort(
        index=0,
        task_ids=("task_a",),
        root=output_dir / "cohorts" / "cohort_0000",
    )
    cached_path = (
        cohort.root
        / "runs"
        / kaggle_drm_runner._json_sha256(run_spec)
        / "submission.json"
    )
    cached_path.parent.mkdir(parents=True)
    cached = {
        "task_a": [
            {"attempt_1": [[9]], "attempt_2": [[8]]},
            {"attempt_1": [[7]], "attempt_2": [[6]]},
        ]
    }
    cached_path.write_text(json.dumps(cached), encoding="utf-8")

    monkeypatch.setattr(kaggle_drm_runner, "detect_gpu_count", lambda: 1)
    monkeypatch.setattr(
        kaggle_drm_runner,
        "_cohort_run_spec",
        lambda *_args, **_kwargs: run_spec,
    )
    monkeypatch.setattr(
        kaggle_drm_runner,
        "_prepare_cohort_data",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cached cohort should not rebuild data")
        ),
    )
    monkeypatch.setattr(
        kaggle_drm_runner,
        "run_cohort",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("cached cohort should not rerun")
        ),
    )

    result = kaggle_drm_runner.main(
        [
            "--challenges",
            str(challenges_path),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output_dir),
            "--submission-path",
            str(submission_path),
            "--score-report-path",
            str(score_report_path),
            "--group-size",
            "all",
            "--num-gpus",
            "1",
            "--public-max-tasks",
            "1",
            "--deadline-seconds",
            "1",
            "--deadline-buffer-seconds",
            "60",
            "--minimum-group-seconds",
            "60",
        ]
    )

    assert result == 0
    submission = json.loads(submission_path.read_text())
    assert submission["task_a"] == cached["task_a"]
    assert submission["task_b"] == fallback_submission(challenges)["task_b"]
    validate_submission(submission, challenges)
    report = json.loads((output_dir / "run_report.json").read_text())
    assert report["status"] == "complete"
    assert report["completed_task_count"] == 1
    assert report["fallback_task_count"] == 1
    assert report["public_limit_fallback_task_count"] == 1
    assert report["source_task_count"] == 2
    assert report["task_count"] == 1
    assert report["cohorts"]["cohort_0000"]["status"] == "reused_submission"
    score = json.loads(score_report_path.read_text())
    assert score["status"] == "scored"
    assert score["solutions_path"] == str(solutions_path.resolve())
    assert score["query_count"] == 3
    assert score["attempt_1_query_hits"] == 2
    assert score["top_2_query_hits"] == 3
    assert score["attempt_1_task_hits"] == 1
    assert score["top_2_task_hits"] == 2
    assert report["scoring"] == score


def test_fallback_is_written_before_checkpoint_validation(tmp_path: Path) -> None:
    challenges = _challenges()
    challenges_path = tmp_path / "arc-agi_evaluation_challenges.json"
    challenges_path.write_text(json.dumps(challenges), encoding="utf-8")
    submission_path = tmp_path / "submission.json"

    with pytest.raises(FileNotFoundError):
        kaggle_drm_runner.main(
            [
                "--challenges",
                str(challenges_path),
                "--checkpoint",
                str(tmp_path / "missing-checkpoint"),
                "--output-dir",
                str(tmp_path / "run"),
                "--submission-path",
                str(submission_path),
            ]
        )

    submission = json.loads(submission_path.read_text())
    validate_submission(submission, challenges)


def test_visible_task_limit_keeps_full_public_fallback_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    challenges_path = tmp_path / "arc-agi_evaluation_challenges.json"
    challenges_path.write_text(json.dumps(_challenges()), encoding="utf-8")
    submission_path = tmp_path / "submission.json"
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "false")

    with pytest.raises(FileNotFoundError):
        kaggle_drm_runner.main(
            [
                "--challenges",
                str(challenges_path),
                "--checkpoint",
                str(tmp_path / "missing-checkpoint"),
                "--output-dir",
                str(tmp_path / "run"),
                "--submission-path",
                str(submission_path),
                "--public-max-tasks",
                "1",
            ]
        )

    submission = json.loads(submission_path.read_text())
    assert list(submission) == ["task_a", "task_b"]
    validate_submission(submission, _challenges())
    assert submission["task_b"] == fallback_submission(_challenges())["task_b"]


def test_hidden_rerun_ignores_public_task_limit_and_keeps_full_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    challenges = _challenges()
    challenges_path = tmp_path / "arc-agi_test_challenges.json"
    challenges_path.write_text(json.dumps(challenges), encoding="utf-8")
    submission_path = tmp_path / "submission.json"
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")
    monkeypatch.setenv("DRM_PUBLIC_MAX_TASKS", "1")
    monkeypatch.delenv("DRM_MAX_TASKS", raising=False)

    with pytest.raises(FileNotFoundError):
        kaggle_drm_runner.main(
            [
                "--challenges",
                str(challenges_path),
                "--checkpoint",
                str(tmp_path / "missing-checkpoint"),
                "--output-dir",
                str(tmp_path / "run"),
                "--submission-path",
                str(submission_path),
            ]
        )

    submission = json.loads(submission_path.read_text())
    assert list(submission) == ["task_a", "task_b"]
    validate_submission(submission, challenges)


def test_hidden_rerun_rejects_any_nonzero_task_limit_before_writing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    challenges_path = tmp_path / "arc-agi_test_challenges.json"
    challenges_path.write_text(json.dumps(_challenges()), encoding="utf-8")
    submission_path = tmp_path / "submission.json"
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")

    with pytest.raises(ValueError, match=r"max-tasks.*forbidden"):
        kaggle_drm_runner.main(
            [
                "--challenges",
                str(challenges_path),
                "--checkpoint",
                str(tmp_path / "missing-checkpoint"),
                "--output-dir",
                str(tmp_path / "run"),
                "--submission-path",
                str(submission_path),
                "--max-tasks",
                "1",
            ]
        )

    assert not submission_path.exists()


def test_hidden_rerun_only_accepts_hidden_test_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hidden = tmp_path / "arc-agi_test_challenges.json"
    visible = tmp_path / "arc-agi_evaluation_challenges.json"
    hidden.write_text("{}", encoding="utf-8")
    visible.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")

    assert resolve_challenges_path(hidden) == hidden.resolve()
    with pytest.raises(ValueError, match="competition rerun"):
        resolve_challenges_path(visible)

    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "false")
    assert resolve_challenges_path(visible) == visible.resolve()
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "not-a-boolean")
    with pytest.raises(ValueError, match="must be a boolean"):
        resolve_challenges_path(hidden)


def test_hidden_rerun_never_resolves_even_an_explicit_solutions_path(
    tmp_path: Path,
) -> None:
    hidden = tmp_path / "arc-agi_test_challenges.json"
    missing_labels = tmp_path / "must-not-be-opened.json"
    assert (
        resolve_solutions_path(
            hidden,
            missing_labels,
            competition_rerun=True,
        )
        is None
    )


def test_score_submission_reports_query_and_whole_task_exact_match() -> None:
    submission = {
        "multi": [
            {"attempt_1": [[1]], "attempt_2": [[9]]},
            {"attempt_1": [[0]], "attempt_2": [[2]]},
        ],
        "single": [
            {"attempt_1": [[3]], "attempt_2": [[8]]},
        ],
    }
    score = score_submission(
        submission,
        {
            "multi": [[[1]], [[2]]],
            "single": [[[3]]],
        },
    )

    assert score["query_count"] == 3
    assert score["attempt_1_query_hits"] == 2
    assert score["top_2_query_hits"] == 3
    assert score["attempt_1_task_hits"] == 1
    assert score["top_2_task_hits"] == 2
    assert score["attempt_1_query_accuracy"] == pytest.approx(2 / 3)
    assert score["top_2_query_accuracy"] == 1.0
    assert score["attempt_1_task_accuracy"] == 0.5
    assert score["top_2_task_accuracy"] == 1.0
    assert score["task_results"]["multi"]["attempt_1_task_solved"] is False
    assert score["task_results"]["multi"]["top_2_task_solved"] is True


def test_complete_fallback_keeps_every_query_row() -> None:
    challenges = _challenges()
    submission = fallback_submission(challenges)
    validate_submission(submission, challenges)
    assert list(submission) == ["task_a", "task_b"]
    assert len(submission["task_a"]) == 2
    assert submission["task_a"][1] == {
        "attempt_1": [[5, 5]],
        "attempt_2": [[5, 5]],
    }


def test_submission_validation_rejects_missing_hidden_task() -> None:
    challenges = _challenges()
    submission = fallback_submission(challenges)
    del submission["task_b"]
    with pytest.raises(ValueError, match="task mismatch"):
        validate_submission(submission, challenges)


def test_submission_repair_is_query_local_and_promotes_valid_sibling() -> None:
    challenges = _challenges()
    raw_submission = {
        "task_a": [
            {"attempt_1": [], "attempt_2": [[9]]},
            {"attempt_1": [[8, 8]], "attempt_2": [[7, 7]]},
        ],
        # task_b is intentionally missing and must receive only its own
        # input-copy fallback rather than invalidating task_a.
        "unexpected_task": [],
    }

    repaired, report = repair_submission(raw_submission, challenges)

    validate_submission(repaired, challenges)
    assert repaired["task_a"][0] == {
        "attempt_1": [[9]],
        "attempt_2": [[9]],
    }
    assert repaired["task_a"][1] == raw_submission["task_a"][1]
    assert repaired["task_b"] == fallback_submission(challenges)["task_b"]
    assert report == {
        "status": "repaired",
        "repaired_task_count": 2,
        "repaired_query_count": 2,
        "repaired_attempt_count": 3,
        "copied_sibling_attempt_count": 1,
        "fallback_attempt_count": 2,
        "missing_task_count": 1,
        "extra_task_count": 1,
    }


def test_challenge_only_builder_preserves_subset_and_uses_dummy_query_labels(
    tmp_path: Path,
) -> None:
    challenges_path = tmp_path / "arc-agi_test_challenges.json"
    challenges_path.write_text(json.dumps(_challenges()), encoding="utf-8")
    output_dir = tmp_path / "drm_data"

    manifest = build_submission_dataset(
        challenges_path=challenges_path,
        output_dir=output_dir,
        task_ids=["task_a"],
        num_aug=0,
        seed=7,
    )

    assert manifest["task_ids"] == ["task_a"]
    assert manifest["query_count"] == 2
    assert manifest["requested_augmentations_per_parent"] == 0
    assert manifest["realized_parent_views"] == 1
    assert manifest["realized_support_view_examples"] == 2
    assert manifest["realized_query_view_examples"] == 2
    assert manifest["query_labels_available"] is False
    assert (output_dir / "train" / "dataset.json").is_file()
    assert (output_dir / "test" / "dataset.json").is_file()
    test_puzzles = json.loads((output_dir / "test_puzzles.json").read_text())
    assert list(test_puzzles) == ["task_a"]
    assert [row["output"] for row in test_puzzles["task_a"]["test"]] == [
        [[0]],
        [[0]],
    ]


def test_select_tasks_rejects_unknown_or_duplicate_ids() -> None:
    challenges = _challenges()
    with pytest.raises(KeyError):
        select_tasks(challenges, ["missing"])
    with pytest.raises(ValueError, match="duplicates"):
        select_tasks(challenges, ["task_a", "task_a"])


def test_salvage_airv_keeps_finished_queries(tmp_path: Path) -> None:
    challenges = _challenges()
    nested = tmp_path / "step_1" / "evaluators" / "ARC" / "submission.json"
    nested.parent.mkdir(parents=True)
    nested.write_text(
        json.dumps(
            {
                "task_a": [
                    {"attempt_1": [[9]], "attempt_2": [[8]]},
                ]
            }
        ),
        encoding="utf-8",
    )
    salvaged = _salvage_airv_submission(tmp_path, challenges, ("task_a", "task_b"))
    assert salvaged is not None
    submission, report = salvaged
    assert submission["task_a"][0]["attempt_1"] == [[9]]
    assert submission["task_b"][0]["attempt_1"] == challenges["task_b"]["test"][0]["input"]
    assert report["salvaged_query_count"] == 1


def test_nested_evaluator_submission_discovery(tmp_path: Path) -> None:
    expected = tmp_path / "step_12" / "evaluators" / "ARC" / "submission.json"
    expected.parent.mkdir(parents=True)
    expected.write_text("{}\n", encoding="utf-8")
    assert _find_nested_submission(tmp_path) == expected


def test_adapted_checkpoint_sequence_uses_report_order_and_final(tmp_path: Path) -> None:
    first = tmp_path / "step_10"
    final = tmp_path / "step_20"
    first.write_bytes(b"first")
    final.write_bytes(b"final")
    (tmp_path / "finetune_report.json").write_text(
        json.dumps(
            {
                "adaptation": {
                    "snapshots": [
                        {"checkpoint": str(first)},
                        {"checkpoint": str(final)},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert _adapted_checkpoint_sequence(tmp_path, final) == [
        first.resolve(),
        final.resolve(),
    ]


def test_latest_adapted_checkpoint_rejects_intermediate_snapshot(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "step_10"
    checkpoint.write_bytes(b"snapshot")
    metadata_path = tmp_path / "latest_checkpoint.json"
    metadata_path.write_text(
        json.dumps({"checkpoint": checkpoint.name, "is_final": False}),
        encoding="utf-8",
    )

    assert kaggle_drm_runner._latest_adapted_checkpoint(tmp_path) is None

    metadata_path.write_text(
        json.dumps({"checkpoint": checkpoint.name, "is_final": True}),
        encoding="utf-8",
    )
    assert kaggle_drm_runner._latest_adapted_checkpoint(tmp_path) == checkpoint.resolve()


def test_oom_backoff_batch_is_persisted_for_ttt_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = Cohort(index=0, task_ids=("task_a",), root=tmp_path / "cohort")
    adapt_dir = cohort.root / "adapt"
    adapt_dir.mkdir(parents=True)
    attempts: list[int] = []

    def fake_run_logged_command(
        _command: list[str], *, log_path: Path, **_kwargs: object
    ) -> None:
        attempt_state = json.loads(
            (adapt_dir / kaggle_drm_runner.STAGE_ATTEMPT_STATE_FILENAME).read_text()
        )
        attempts.append(attempt_state["batch_size"])
        if len(attempts) == 1:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("CUDA out of memory", encoding="utf-8")
            raise kaggle_drm_runner.CommandFailure(
                "simulated OOM", returncode=1, log_path=log_path
            )

    monkeypatch.setattr(
        kaggle_drm_runner,
        "run_logged_command",
        fake_run_logged_command,
    )
    effective_batch = kaggle_drm_runner._run_stage_with_oom_backoff(
        stage="ttt",
        initial_batch_size=24,
        retries=1,
        build_command=lambda batch_size: ["fake", str(batch_size)],
        reset_dir=adapt_dir,
        cohort=cohort,
        cwd=tmp_path,
        env={"CUDA_VISIBLE_DEVICES": "0"},
        deadline=None,
        deadline_buffer_seconds=0,
    )

    assert effective_batch == 12
    assert attempts == [24, 12]
    assert kaggle_drm_runner._resume_ttt_batch_size(adapt_dir, 24) == 24
    (adapt_dir / "latest_training_state.json").write_text("{}", encoding="utf-8")
    assert kaggle_drm_runner._resume_ttt_batch_size(adapt_dir, 24) == 12


def test_runtime_fingerprint_covers_runner_and_ensemble_entrypoints(
    tmp_path: Path,
) -> None:
    runner = tmp_path / "kaggle_drm_runner.py"
    ensemble = tmp_path / "evaluate_checkpoint_ensemble.py"
    runner.write_text("runner-v1\n", encoding="utf-8")
    ensemble.write_text("ensemble-v1\n", encoding="utf-8")
    initial = kaggle_drm_runner._runtime_source_sha256(tmp_path)

    runner.write_text("runner-v2\n", encoding="utf-8")
    runner_changed = kaggle_drm_runner._runtime_source_sha256(tmp_path)
    ensemble.write_text("ensemble-v2\n", encoding="utf-8")
    ensemble_changed = kaggle_drm_runner._runtime_source_sha256(tmp_path)

    assert runner_changed != initial
    assert ensemble_changed != runner_changed


def test_portable_adam_atan2_matches_one_step_equation() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    parameter.grad = torch.tensor([2.0])
    optimizer = AdamATan2Fallback(
        [parameter], lr=0.1, betas=(0.9, 0.999), weight_decay=0.01
    )

    optimizer.step()

    expected = 1.0 * (1.0 - 0.1 * 0.01) - math.atan2(0.2, 2.0)
    torch.testing.assert_close(parameter, torch.tensor([expected]))
    state = optimizer.state[parameter]
    torch.testing.assert_close(state["exp_avg"], torch.tensor([0.2]))
    torch.testing.assert_close(state["exp_avg_sq"], torch.tensor([0.004]))
    assert state["step"] == 1


def test_partial_worker_failure_preserves_full_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    challenges = _challenges()
    challenges_path = tmp_path / "arc-agi_evaluation_challenges.json"
    challenges_path.write_text(json.dumps(challenges), encoding="utf-8")
    checkpoint = tmp_path / "step_10"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "run"
    submission_path = tmp_path / "submission.json"

    monkeypatch.setattr(kaggle_drm_runner, "detect_gpu_count", lambda: 2)
    monkeypatch.setattr(
        kaggle_drm_runner,
        "_prepare_cohort_data",
        lambda cohort, **_kwargs: {"task_ids": list(cohort.task_ids)},
    )

    def fake_run(cohort, **_kwargs):
        adapt_dir = cohort.root / "runs" / "fake" / "adapt"
        adapt_dir.mkdir(parents=True, exist_ok=True)
        (adapt_dir / "step_1").write_bytes(b"checkpoint")
        data_dir = cohort.root / "data" / "ttt" / "train"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "all__inputs.npy").write_bytes(b"array")
        if cohort.task_ids == ("task_b",):
            raise RuntimeError("simulated worker crash")
        return {
            "task_a": [
                {"attempt_1": [[9]], "attempt_2": [[8]]},
                {"attempt_1": [[7]], "attempt_2": [[6]]},
            ]
        }, {"status": "complete", "gpu": 0, "seconds": 0.01}

    monkeypatch.setattr(kaggle_drm_runner, "run_cohort", fake_run)
    result = kaggle_drm_runner.main(
        [
            "--challenges",
            str(challenges_path),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output_dir),
            "--submission-path",
            str(submission_path),
            "--group-size",
            "1",
            "--num-gpus",
            "2",
            "--deadline-seconds",
            "60",
            "--deadline-buffer-seconds",
            "0",
            "--minimum-group-seconds",
            "0",
            "--cleanup-completed-cohorts",
        ]
    )

    assert result == 0
    submission = json.loads(submission_path.read_text())
    validate_submission(submission, challenges)
    assert submission["task_a"][0]["attempt_1"] == [[9]]
    assert submission["task_b"][0]["attempt_1"] == [[4, 6]]
    report = json.loads((output_dir / "run_report.json").read_text())
    assert report["status"] == "partial"
    assert report["completed_task_count"] == 1
    assert report["fallback_task_count"] == 1
    completed_root = output_dir / "cohorts" / "cohort_0000"
    failed_root = output_dir / "cohorts" / "cohort_0001"
    assert not (completed_root / "runs" / "fake" / "adapt" / "step_1").exists()
    assert not (
        completed_root / "data" / "ttt" / "train" / "all__inputs.npy"
    ).exists()
    assert (failed_root / "runs" / "fake" / "adapt" / "step_1").is_file()
    assert (
        failed_root / "data" / "ttt" / "train" / "all__inputs.npy"
    ).is_file()
    assert report["cohorts"]["cohort_0000"]["storage_cleanup"]["status"] == (
        "cleaned"
    )
    assert report["cohorts"]["cohort_0001"]["status"] == "failed"


def test_cleanup_exception_does_not_reclassify_committed_cohort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    challenges = _challenges()
    challenges_path = tmp_path / "arc-agi_evaluation_challenges.json"
    challenges_path.write_text(json.dumps(challenges), encoding="utf-8")
    checkpoint = tmp_path / "step_10"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "run"
    submission_path = tmp_path / "submission.json"

    monkeypatch.setattr(kaggle_drm_runner, "detect_gpu_count", lambda: 1)
    monkeypatch.setattr(
        kaggle_drm_runner,
        "_prepare_cohort_data",
        lambda cohort, **_kwargs: {"task_ids": list(cohort.task_ids)},
    )

    def fake_run(cohort, **_kwargs):
        selected = {task_id: challenges[task_id] for task_id in cohort.task_ids}
        return fallback_submission(selected), {
            "status": "complete",
            "gpu": 0,
            "seconds": 0.01,
        }

    def fail_cleanup(*_args, **_kwargs):
        raise OSError("simulated unlink failure")

    monkeypatch.setattr(kaggle_drm_runner, "run_cohort", fake_run)
    monkeypatch.setattr(
        kaggle_drm_runner,
        "cleanup_completed_cohort_storage",
        fail_cleanup,
    )
    result = kaggle_drm_runner.main(
        [
            "--challenges",
            str(challenges_path),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output_dir),
            "--submission-path",
            str(submission_path),
            "--group-size",
            "1",
            "--num-gpus",
            "1",
            "--deadline-seconds",
            "60",
            "--deadline-buffer-seconds",
            "0",
            "--minimum-group-seconds",
            "0",
            "--cleanup-completed-cohorts",
        ]
    )

    assert result == 0
    report = json.loads((output_dir / "run_report.json").read_text())
    assert report["status"] == "complete"
    assert all(
        details["status"] == "complete"
        and details["storage_cleanup"]["status"] == "error"
        for details in report["cohorts"].values()
    )
    validate_submission(json.loads(submission_path.read_text()), challenges)


def test_all_non_deadline_failures_return_error_but_keep_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    challenges = _challenges()
    challenges_path = tmp_path / "arc-agi_evaluation_challenges.json"
    challenges_path.write_text(json.dumps(challenges), encoding="utf-8")
    checkpoint = tmp_path / "step_10"
    checkpoint.write_bytes(b"checkpoint")
    submission_path = tmp_path / "submission.json"

    monkeypatch.setattr(kaggle_drm_runner, "detect_gpu_count", lambda: 2)
    monkeypatch.setattr(
        kaggle_drm_runner,
        "_prepare_cohort_data",
        lambda cohort, **_kwargs: {"task_ids": list(cohort.task_ids)},
    )
    monkeypatch.setattr(
        kaggle_drm_runner,
        "run_cohort",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("incompatible checkpoint")
        ),
    )
    result = kaggle_drm_runner.main(
        [
            "--challenges",
            str(challenges_path),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(tmp_path / "run"),
            "--submission-path",
            str(submission_path),
            "--group-size",
            "1",
            "--num-gpus",
            "2",
            "--deadline-seconds",
            "60",
            "--deadline-buffer-seconds",
            "0",
            "--minimum-group-seconds",
            "0",
        ]
    )

    assert result == 1
    validate_submission(json.loads(submission_path.read_text()), challenges)
