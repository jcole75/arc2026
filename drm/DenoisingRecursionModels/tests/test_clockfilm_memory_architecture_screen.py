from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _metrics(accuracy: float) -> dict[str, object]:
    return {
        "metrics": {
            "all": {
                "accuracy": accuracy,
                "lm_loss": 1.0 - accuracy,
            },
            "ARC/pass@1": 1,
            "ARC/pass@2": 2,
            "ARC/pass@32": 3,
        }
    }


def test_dense_only_protocol_uses_no_clock_source_and_summarizes_live_weights(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    launcher = repo_root / "scripts" / "run_clockfilm_memory_architecture_screen.sh"
    dense_source = tmp_path / "dense.pt"
    dense_source.write_bytes(b"dense")
    data_root = tmp_path / "data"
    (data_root / "train").mkdir(parents=True)
    (data_root / "train" / "dataset.json").write_text(
        '{"sets": []}\n',
        encoding="utf-8",
    )
    output_root = tmp_path / "output"
    arm_root = (
        output_root
        / "mechanics"
        / "dense_only"
        / "dense"
    )
    (arm_root / "step_250").parent.mkdir(parents=True)
    (arm_root / "step_250").write_bytes(b"ema")
    (arm_root / "training_state_step_250.pt").write_bytes(b"live")
    _write_json(
        arm_root / "reports" / "finetune_report_step_250.json",
        {
            "adaptation": {
                "fresh_stage_initial_step": 0,
                "optimizer_steps": 250,
                "recovery_snapshots": [
                    {"optimizer_step": 100, "save_seconds": 2.0},
                    {"optimizer_step": 250, "save_seconds": 1.0},
                ],
            },
            "timing_window": {"seconds": 20.0},
            "runtime_seconds": {
                "training_loop_including_interval_saves": 21.0,
            },
            "memory": {"cuda_peak_allocated_gib": 10.0},
        },
    )
    _write_json(
        arm_root / "eval_step_250" / "step_250" / "metrics.json",
        _metrics(0.4),
    )
    _write_json(
        arm_root / "eval_live_step_250" / "step_250" / "metrics.json",
        _metrics(0.5),
    )
    missing_clock_source = tmp_path / "does-not-exist.pt"
    environment = {
        **os.environ,
        "ROOT_DIR": str(repo_root),
        "PYTHON_BIN": sys.executable,
        "DRM_MEMORY_ARMS": "dense",
        "DRM_MEMORY_DENSE_SOURCE_CHECKPOINT": str(dense_source),
        "DRM_MEMORY_DENSE_SOURCE_SHA256": hashlib.sha256(
            dense_source.read_bytes()
        ).hexdigest(),
        "DRM_MEMORY_CLOCK_SOURCE_CHECKPOINT": str(missing_clock_source),
        "DRM_MEMORY_CLOCK_SOURCE_SHA256": "unused",
        "DRM_MEMORY_DATA_PATH": str(data_root),
        "DRM_MEMORY_OUTPUT_ROOT": str(output_root),
        "DRM_MEMORY_EXPERIMENT_ID": "dense_only",
        "DRM_MEMORY_RUN_EVAL": "1",
        "DRM_MEMORY_RUN_LIVE_EVAL": "1",
        "DRM_WANDB_MODE": "disabled",
    }
    result = subprocess.run(
        [str(launcher), "mechanics250"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    protocol = json.loads(
        (
            output_root
            / "mechanics"
            / "dense_only"
            / "protocol.json"
        ).read_text(encoding="utf-8")
    )
    assert protocol["source_families"] == ["dense"]
    assert protocol["dense_source_checkpoint"] == str(dense_source.resolve())
    assert protocol["clock_source_checkpoint"] is None
    assert protocol["clock_source_sha256"] is None
    assert protocol["run_eval"] is True
    assert protocol["run_live_eval"] is True
    assert protocol["runtime_fingerprint"]["muon"]["module_sha256"]

    summary = json.loads(
        (
            output_root
            / "mechanics"
            / "dense_only"
            / "summary.json"
        ).read_text(encoding="utf-8")
    )
    assert [row["weight_view"] for row in summary] == ["ema", "live"]
    assert [row["accuracy"] for row in summary] == [0.4, 0.5]
    assert summary[0]["primary_historical_comparison"] is True
    assert summary[1]["primary_historical_comparison"] is False
    assert summary[0]["timing_window_seconds"] == pytest.approx(20.0)
    assert summary[0]["intermediate_recovery_save_seconds"] == pytest.approx(
        2.0
    )
    assert summary[0]["compute_seconds"] == pytest.approx(18.0)
    assert summary[0]["training_loop_seconds"] == pytest.approx(21.0)
    assert (
        arm_root / "milestones" / "training_state_step_250.pt"
    ).read_bytes() == b"live"


def test_dry_run_evaluates_ema_and_live_training_state(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    launcher = repo_root / "scripts" / "run_clockfilm_memory_architecture_screen.sh"
    output_root = tmp_path / "output"
    environment = {
        **os.environ,
        "ROOT_DIR": str(repo_root),
        "PYTHON_BIN": sys.executable,
        "DRM_MEMORY_ARMS": "dense",
        "DRM_MEMORY_OUTPUT_ROOT": str(output_root),
        "DRM_MEMORY_EXPERIMENT_ID": "dry_live",
        "DRM_MEMORY_RUN_EVAL": "1",
        "DRM_MEMORY_RUN_LIVE_EVAL": "1",
    }
    result = subprocess.run(
        [str(launcher), "--dry-run", "mechanics250"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "--checkpoint" in result.stdout
    assert str(
        output_root
        / "mechanics"
        / "dry_live"
        / "dense"
        / "step_250"
    ) in result.stdout
    assert str(
        output_root
        / "mechanics"
        / "dry_live"
        / "dense"
        / "training_state_step_250.pt"
    ) in result.stdout
    assert "eval_live_step_250" in result.stdout
    assert not output_root.exists()


def test_long_target_scales_default_adaptation_epoch_budget(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    launcher = repo_root / "scripts" / "run_clockfilm_memory_architecture_screen.sh"
    environment = {
        **os.environ,
        "ROOT_DIR": str(repo_root),
        "PYTHON_BIN": sys.executable,
        "DRM_MEMORY_ARMS": "dense",
        "DRM_MEMORY_OUTPUT_ROOT": str(tmp_path / "output"),
        "DRM_MEMORY_EXPERIMENT_ID": "long_target",
        "DRM_MEMORY_STAGE1_STEPS": "1000",
        "DRM_MEMORY_STAGE2_STEPS": "4000",
    }
    result = subprocess.run(
        [str(launcher), "--dry-run", "mechanics250"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "--adapt-epochs 20000" in result.stdout


def test_nested_layer_recurrence_arms_resolve_in_dry_run(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    launcher = repo_root / "scripts" / "run_clockfilm_memory_architecture_screen.sh"
    environment = {
        **os.environ,
        "ROOT_DIR": str(repo_root),
        "PYTHON_BIN": sys.executable,
        "DRM_MEMORY_ARMS": (
            "deep_phase deep_phase_micro_last2 deep_phase_micro_all2"
        ),
        "DRM_MEMORY_BATCHES": "64",
        "DRM_MEMORY_OUTPUT_ROOT": str(tmp_path / "output"),
        "DRM_MEMORY_SPEED_TAG": "nested_dry",
    }
    result = subprocess.run(
        [str(launcher), "--dry-run", "speed"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert (
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_halt_detached_eval"
        in result.stdout
    )
    assert (
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_micro_last2_"
        "halt_detached_eval"
        in result.stdout
    )
    assert (
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_micro_all2_"
        "halt_detached_eval"
        in result.stdout
    )


def test_recurrence_grammar_and_harder_next24_arms_resolve(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    launcher = repo_root / "scripts" / "run_clockfilm_memory_architecture_screen.sh"
    arms = (
        "reversive_pairs reversive_pairs_edit "
        "staggered_single_pair staggered_single_pair_edit "
        "permutative3_pairs permutative3_pairs_edit "
        "next_deep_shared next_deep_shared_edit "
        "next_reversive_pairs next_reversive_pairs_edit "
        "next_staggered_single_pair next_staggered_single_pair_edit "
        "next_permutative3_pairs next_permutative3_pairs_edit"
    )
    result = subprocess.run(
        [str(launcher), "--dry-run", "speed"],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "ROOT_DIR": str(repo_root),
            "PYTHON_BIN": sys.executable,
            "DRM_MEMORY_ARMS": arms,
            "DRM_MEMORY_BATCHES": "64",
            "DRM_MEMORY_OUTPUT_ROOT": str(tmp_path / "output"),
            "DRM_MEMORY_SPEED_TAG": "grammar_dry",
        },
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    for fragment in (
        "c4_reversive_pairs_halt_detached_eval",
        "c6_staggered_single_pair_halt_detached_eval",
        "c4_permutative3_pairs_halt_detached_eval",
        "easy_next_support_w1024_c4_reversive_pairs",
        "easy_next_support_w1024_c6_staggered_single_pair",
        "easy_next_support_w1024_c4_permutative3_pairs",
    ):
        assert fragment in result.stdout
