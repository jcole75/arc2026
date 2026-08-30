from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from hydra import compose, initialize_config_dir

from scripts.build_rma_composition_dataset import apply_rule
from scripts.run_rma_composition_screen import (
    ARMS,
    CONFIG_DIR,
    _code_roll_counterfactual_puzzles,
    _counterfactual_rule_transfer_summary,
    _evaluation_specs,
)


def test_carrier_architectures_compose_with_expected_causal_controls() -> None:
    with initialize_config_dir(
        config_dir=str(CONFIG_DIR),
        version_base=None,
    ):
        static = compose(
            config_name="cfg_rma_composition_screen",
            overrides=["arch=drm_support_w256_c4_rma_static_carrier"],
        )
        recurrent = compose(
            config_name="cfg_rma_composition_screen",
            overrides=["arch=drm_support_w256_c4_rma_recurrent_carrier"],
        )
        grounded = compose(
            config_name="cfg_rma_composition_screen",
            overrides=["arch=drm_support_w256_c4_rma_grounded_carrier"],
        )

    for config in (static, recurrent, grounded):
        assert config.arch.refinement_memory_atoms is True
        assert config.arch.refinement_memory_support_prefix_dropout == 0.8
        assert config.arch.refinement_memory_carrier_aux_weight == 0.05
    assert static.arch.refinement_memory_update_mode == "static"
    assert recurrent.arch.refinement_memory_update_mode == "recurrent"
    assert grounded.arch.refinement_memory_update_mode == "grounded"
    assert grounded.arch.refinement_memory_support_probe is True
    assert grounded.arch.refinement_memory_support_probe_aux_weight == 0.1


def test_carrier_causal_specs_include_true_c0_and_code_shuffle() -> None:
    specs = {
        spec.name: spec
        for spec in _evaluation_specs(
            [ARMS["m1_carrier"]],
            skip_ablations=False,
        )
    }

    assert set(specs) == {
        "m1_carrier",
        "m1_carrier_freeze_updates",
        "m1_carrier_c0_only",
        "m1_carrier_code_shuffle",
        "m1_carrier_c0_shuffled",
        "m1_carrier_shuffled_recovery",
    }
    assert set(specs["m1_carrier_c0_only"].overrides) == {
        "arch.refinement_memory_freeze_updates_at_eval=true",
        "arch.refinement_memory_suppress_support_prefix=true",
    }
    assert set(specs["m1_carrier_c0_shuffled"].overrides) == {
        "arch.refinement_memory_freeze_updates_at_eval=true",
        "arch.refinement_memory_suppress_support_prefix=true",
        "arch.refinement_memory_shuffle_code_at_eval=true",
    }
    assert set(specs["m1_carrier_shuffled_recovery"].overrides) == {
        "arch.refinement_memory_suppress_support_prefix=true",
        "arch.refinement_memory_shuffle_code_at_eval=true",
    }

    static_specs = {
        spec.name: spec
        for spec in _evaluation_specs(
            [ARMS["m0_carrier"]],
            skip_ablations=False,
        )
    }
    assert set(static_specs) == {
        "m0_carrier",
        "m0_carrier_c0_only",
        "m0_carrier_code_shuffle",
        "m0_carrier_c0_shuffled",
        "m0_carrier_energy_refine",
        "m0_carrier_energy_recovery",
        "m0_carrier_energy_recovery_s010",
        "m0_carrier_energy_recovery_s020",
        "m0_carrier_energy_recovery_s040",
        "m0_carrier_c0_only_i8",
        "m0_carrier_c0_shuffled_i8",
        "m0_carrier_energy_recovery_s020_i8",
        "m0_carrier_c0_one_support_i8",
        "m0_carrier_energy_one_to_full_i8",
    }
    assert set(static_specs["m0_carrier_c0_one_support_i8"].overrides) == {
        "arch.refinement_memory_freeze_updates_at_eval=true",
        "arch.refinement_memory_suppress_support_prefix=true",
        "arch.refinement_memory_c0_support_limit_at_eval=1",
        "arch.halt_max_steps=8",
        "arch.diffusion_num_inference_steps=8",
    }
    assert set(static_specs["m0_carrier_energy_one_to_full_i8"].overrides) == {
        "arch.refinement_memory_update_mode=carrier_grounded",
        "arch.refinement_memory_suppress_support_prefix=true",
        "arch.refinement_memory_c0_support_limit_at_eval=1",
        "arch.refinement_memory_grounded_step_scale=0.2",
        "arch.halt_max_steps=8",
        "arch.diffusion_num_inference_steps=8",
    }


def _transfer_fixture() -> tuple[dict, dict]:
    puzzles = {}
    task_rules = {}
    center = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    for cohort in ("id", "ood_pair", "ood_triple"):
        for index, rule in enumerate((("shift_left",), ("shift_right",))):
            task_id = f"rma_{cohort}::task_{index}"
            puzzles[task_id] = {
                "test": [
                    {
                        "input": center,
                        "output": apply_rule(
                            np.asarray(center, dtype=np.uint8),
                            rule,
                        ).tolist(),
                    }
                ]
            }
            task_rules[task_id] = rule
    return puzzles, task_rules


def test_code_roll_counterfactual_applies_source_rule_to_receiving_query() -> None:
    puzzles, task_rules = _transfer_fixture()
    counterfactual, sources = _code_roll_counterfactual_puzzles(
        puzzles,
        task_rules,
        batch_size=2,
    )
    task_ids = list(puzzles)

    assert sources[task_ids[0]] == task_ids[1]
    assert sources[task_ids[1]] == task_ids[0]
    expected = apply_rule(
        np.asarray(puzzles[task_ids[0]]["test"][0]["input"]),
        task_rules[task_ids[1]],
    )
    np.testing.assert_array_equal(
        counterfactual[task_ids[0]]["test"][0]["output"],
        expected,
    )


def test_counterfactual_summary_detects_bidirectional_rule_transfer() -> None:
    puzzles, task_rules = _transfer_fixture()
    counterfactual, _ = _code_roll_counterfactual_puzzles(
        puzzles,
        task_rules,
        batch_size=2,
    )

    def submission(targets: dict) -> dict:
        return {
            task_id: [
                {"attempt_1": puzzle["test"][0]["output"]}
            ]
            for task_id, puzzle in targets.items()
        }

    summary = _counterfactual_rule_transfer_summary(
        SimpleNamespace(
            eval_batch_size=2,
            bootstrap_samples=100,
            seed=42,
        ),
        {"task_rules": task_rules},
        puzzles,
        {
            "m0_carrier_c0_only_i8": submission(puzzles),
            "m0_carrier_c0_shuffled_i8": submission(counterfactual),
            "m0_carrier_energy_recovery_s020_i8": submission(puzzles),
        },
    )

    assert summary is not None
    assert summary["discriminative_task_count"] == 6
    assert summary["gates"]["swapped_code_transfers_source_rule"] is True
    assert (
        summary["gates"][
            "grounded_repair_reverses_source_rule_transfer"
        ]
        is True
    )
