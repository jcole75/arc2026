from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import pytest

from scripts.run_rma_arc1_short_screen import (
    ARMS,
    CONFIG_DIR,
    HISTORICAL_SOURCE_CELL_ACCURACY,
    HISTORICAL_SOURCE_TASK_RANKS,
    _candidate_row,
    _candidate_set_comparison,
    _evaluation_specs,
    _paired_exact_comparison,
    _source_reproduction_audit,
)


def test_arc1_rma_config_composes_with_historical_exact_protocol() -> None:
    with initialize_config_dir(
        config_dir=str(CONFIG_DIR),
        version_base=None,
    ):
        config = compose(
            config_name="cfg_rma_arc1_short_screen",
            overrides=["arch=drm_support_w256_c4_rma_static_carrier"],
        )

    assert config.data_paths == ["data/arc1_smallest20_aug4"]
    assert config.data_paths_test == ["data/arc1_smallest20_aug4"]
    assert config.arch.hidden_size == 256
    assert config.arch.num_heads == 8
    assert config.arch.L_cycles == 4
    assert config.arch.halt_max_steps == 16
    assert config.arch.diffusion_num_inference_steps == 16
    assert config.arch.refinement_memory_atoms is True
    assert config.arch.refinement_memory_support_prefix_dropout == 0.8
    assert config.support_max_examples == 8
    assert config.eval_seed == 4242
    assert config.evaluators[0].pass_Ks == [1, 2, 4, 8, 16, 32]


def test_arc1_static_specs_include_compact_and_completion_controls() -> None:
    args = SimpleNamespace(
        source_checkpoint=Path("source"),
        source_step=5610,
        steps=1000,
        skip_ablations=False,
    )
    specs = {
        spec.name: spec
        for spec in _evaluation_specs(
            args,
            [ARMS["b0"], ARMS["m0"]],
            {"b0": Path("b0"), "m0": Path("m0")},
        )
    }

    assert set(specs) == {
        "source",
        "b0",
        "m0",
        "m0_c0_only",
        "m0_c0_shuffled",
        "m0_c0_no_read",
        "m0_energy_refine",
        "m0_c0_one_support",
        "m0_energy_one_to_full",
    }
    assert set(specs["m0_c0_only"].overrides) == {
        "arch.num_heads=8",
        "arch.refinement_memory_freeze_updates_at_eval=true",
        "arch.refinement_memory_suppress_support_prefix=true",
    }
    assert set(specs["m0_energy_one_to_full"].overrides) == {
        "arch.num_heads=8",
        "arch.refinement_memory_update_mode=carrier_grounded",
        "arch.refinement_memory_suppress_support_prefix=true",
        "arch.refinement_memory_c0_support_limit_at_eval=1",
        "arch.refinement_memory_grounded_step_scale=0.2",
    }


def test_arc1_joint_memory_spec_keeps_strict_c0_control() -> None:
    args = SimpleNamespace(
        source_checkpoint=Path("source"),
        source_step=5610,
        steps=1000,
        skip_ablations=False,
    )
    specs = {
        spec.name: spec
        for spec in _evaluation_specs(
            args,
            [ARMS["m0_joint"]],
            {"m0_joint": Path("m0_joint")},
        )
    }

    assert set(specs) == {
        "source",
        "m0_joint",
        "m0_joint_c0_only",
        "m0_joint_c0_shuffled",
        "m0_joint_c0_no_read",
    }
    assert specs["m0_joint"].overrides == ("arch.num_heads=8",)
    assert "arch.refinement_memory_suppress_support_prefix=true" in (
        specs["m0_joint_c0_only"].overrides
    )
    assert "arch.refinement_memory_shuffle_code_at_eval=true" in (
        specs["m0_joint_c0_shuffled"].overrides
    )
    assert "arch.refinement_memory_disable_read_at_eval=true" in (
        specs["m0_joint_c0_no_read"].overrides
    )


def test_arc1_candidate_summary_and_paired_exact_comparison() -> None:
    control = _candidate_row(
        {
            "queries": [
                {"task_name": "arc1_smallest20::a", "correct_rank": 2},
                {"task_name": "arc1_smallest20::b", "correct_rank": None},
                {"task_name": "arc1_smallest20::c", "correct_rank": 20},
            ]
        }
    )
    candidate = _candidate_row(
        {
            "queries": [
                {"task_name": "arc1_smallest20::a", "correct_rank": 1},
                {"task_name": "arc1_smallest20::b", "correct_rank": 8},
                {"task_name": "arc1_smallest20::c", "correct_rank": None},
            ]
        }
    )
    comparison = _paired_exact_comparison(
        candidate,
        control,
        samples=100,
        seed=42,
    )

    assert candidate["pass_at"]["1"] == 1 / 3
    assert candidate["pass_at"]["8"] == 2 / 3
    assert comparison["pass@32_unique_candidate"] == ["b"]
    assert comparison["pass@32_unique_control"] == ["c"]
    assert comparison["pass@32_union"] == ["a", "b", "c"]


def test_source_reproduction_audit_catches_shape_compatible_head_drift() -> None:
    evaluation = {
        "cell_accuracy": HISTORICAL_SOURCE_CELL_ACCURACY,
        "task_ranks": {
            **{task: rank for task, rank in HISTORICAL_SOURCE_TASK_RANKS.items()},
            "unsolved": None,
        },
    }
    assert _source_reproduction_audit(evaluation)["passed"] is True

    evaluation["cell_accuracy"] = 0.46963372826576233
    evaluation["task_ranks"] = {task: None for task in evaluation["task_ranks"]}
    audit = _source_reproduction_audit(evaluation)
    assert audit["passed"] is False
    assert audit["cell_accuracy_matches"] is False
    assert audit["task_ranks_match"] is False


def test_candidate_set_comparison_detects_nonexact_behavior_changes() -> None:
    candidate = {
        "queries": [
            {
                "task_name": "arc1_smallest20::a",
                "ranked_candidates": [
                    {"prediction_hash": "x"},
                    {"prediction_hash": "y"},
                ],
            },
            {
                "task_name": "arc1_smallest20::b",
                "ranked_candidates": [{"prediction_hash": "z"}],
            },
        ]
    }
    control = {
        "queries": [
            {
                "task_name": "arc1_smallest20::a",
                "ranked_candidates": [
                    {"prediction_hash": "x"},
                    {"prediction_hash": "q"},
                ],
            },
            {
                "task_name": "arc1_smallest20::b",
                "ranked_candidates": [{"prediction_hash": "r"}],
            },
        ]
    }

    comparison = _candidate_set_comparison(candidate, control)
    assert comparison["mean_candidate_jaccard"] == pytest.approx(1 / 6)
    assert comparison["top1_same_fraction"] == 0.5
    assert comparison["identical_candidate_set_tasks"] == 0
