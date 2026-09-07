from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from consolidate_mdlarc_nvarc_taskid_results import (  # noqa: E402
    digest,
    main,
    score_text,
    task_ids_text,
)


def test_score_text_accepts_both_verified_score_schemas() -> None:
    assert score_text({"task_hits": 3, "total_tasks": 30}) == "3/30"
    assert score_text({"score": 2.5, "max_score": 30}) == "2.5/30"


def test_task_ids_text_preserves_solve_identity() -> None:
    assert task_ids_text({"exact_tasks": ["task_7", "task_20"]}) == "task_7, task_20"
    assert task_ids_text({"exact_tasks": []}) == "—"


def test_full_consolidation_requires_and_bundles_verified_sources(
    tmp_path: Path, monkeypatch
) -> None:
    score = {
        "score": 2.0,
        "max_score": 30,
        "macro_best_attempt_cell_accuracy": 0.25,
    }
    eval_row = {
        "arm": "control",
        "task_hits": 2,
        "total_tasks": 30,
        "macro_best_attempt_cell_accuracy": 0.25,
        "train_batch_size": 1,
        "ttt_seconds": 10.0,
        "decode_seconds": 5.0,
    }
    long_arms = [
        "original_no_id_zero_support",
        "continued_no_id_zero_support",
        "continued_factorized_model_no_id_zero_support",
        "original_no_id_b1",
        "continued_no_id_b1",
        "continued_factorized_model_no_id_b1",
        "continued_factorized_direct_ids_b1",
        "continued_factorized_b1_fresh_ids",
        "continued_no_id_b16_dev_selected",
        "continued_factorized_b16_dev_selected_fresh_ids",
    ]
    long_rows = [
        {
            **eval_row,
            "arm": arm,
            "train_batch_size": 16 if "b16" in arm else 1,
            "ttt_seconds": 2.0 if "b16" in arm else 10.0,
            "support_examples_consumed": (
                0 if arm.endswith("zero_support") else 64 * 30
            ),
            "optimizer_steps": (
                0
                if arm.endswith("zero_support")
                else (4 if "b16" in arm else 64) * 30
            ),
        }
        for arm in long_arms
    ]
    shared_grid = [
        {
            **eval_row,
            "arm": f"shared_lr{learning_rate}_s{steps}",
            "mode": "shared",
            "prompt_learning_rate": learning_rate,
            "prompt_steps": steps,
            "decode_batch_size": 64,
        }
        for learning_rate in (1e-4, 3e-4, 1e-3, 3e-3)
        for steps in (4, 8, 16, 32, 64)
    ]
    shared_grid[0]["task_hits"] = 3
    shared_grid[0]["macro_best_attempt_cell_accuracy"] = 0.5
    batch_row = {
        "arm": "factorized_b1",
        "batch_size": 1,
        "updates_per_task": 64,
        "examples_per_task": 64,
        "task_hits": 1,
        "total_tasks": 5,
        "macro_best_attempt_cell_accuracy": 0.3,
        "ttt_examples_per_second": 3.0,
    }
    selected_id = {
        "arm": "factorized_ps8",
        "mode": "factorized",
        "prompt_learning_rate": 1e-3,
        "prompt_steps": 8,
        "exact_task_count": 2,
        "task_count": 5,
        "macro_best_attempt_cell_accuracy": 0.5,
        "ttt_seconds": 10.0,
    }
    no_id = {
        "arm": "no_id_s64",
        "exact_task_count": 1,
        "task_count": 5,
        "macro_best_attempt_cell_accuracy": 0.3,
        "ttt_seconds": 9.0,
    }
    group_score = {
        "exact_task_count": 2,
        "exact_tasks": ["task_shared"],
        "task_count": 10,
        "macro_best_attempt_cell_accuracy": 0.5,
        "per_task": {"task_shared": {"queries": [{"best": 1.0}]}},
    }
    horizon_rows = []
    for prompt_enabled, steps_values in ((False, (32, 64, 96, 128)), (True, (8, 16, 32, 64))):
        for learning_rate in (5e-4, 1e-3):
            for steps in steps_values:
                family = "factorized" if prompt_enabled else "no_id"
                horizon_rows.append(
                    {
                        "arm": f"{family}_s{steps}_lr{learning_rate}",
                        "prompt_enabled": prompt_enabled,
                        "total_steps": steps,
                        "prompt_steps": min(8, steps) if prompt_enabled else 0,
                        "lora_learning_rate": learning_rate,
                        "ttt_seconds": float(steps),
                        "score": group_score,
                    }
                )
    replication_records = []
    for arm, mode, steps, prompt_steps in (
        ("no_id_s64", "none", 64, 0),
        ("no_id_s128", "none", 128, 0),
        ("factorized_a", "factorized", 64, 8),
        ("factorized_b", "factorized", 64, 8),
        ("shared_a", "shared", 64, 4),
        ("shared_b", "shared", 64, 8),
        ("shared_c", "shared", 64, 16),
        ("shared_d", "shared", 64, 8),
    ):
        replication_records.append(
            {
                "arm": arm,
                "mode": mode,
                "global_optimizer_updates": steps,
                "prompt_steps": prompt_steps,
                "lora_learning_rate": 1e-3,
                "prompt_learning_rate": 1e-2,
                "ttt_seconds": float(steps),
                "decode_seconds": 20.0,
                "score": group_score,
            }
        )
    replication_best_shared = replication_records[4]
    values = {
        "mdl_verification": {
            "status": "verified_complete",
            "training": {
                "epochs": 650,
                "batch_size": 192,
                "training_elapsed_seconds": 7200.0,
                "peak_gpu_allocated_bytes": 64 * 2**30,
            },
            "baseline_airv128": {"independent_score": score},
            "ttt1000_airv128": {"independent_score": score},
        },
        "fixed_verification": {"status": "verified_complete", "records": [batch_row]},
        "update_verification": {"status": "verified_complete", "records": [batch_row]},
        "id_stop_verification": {"status": "verified_complete"},
        "id_stop_selection": {
            "status": "complete",
            "best_factorized_id": selected_id,
            "best_no_id_control": no_id,
        },
        "shared_id_frontier_verification": {
            "status": "verified_complete",
            "schema": "nvarc-qwen2b-shared-id-lr-stop-frontier-verification-v1",
            "task_ids": ["task_5", "task_7", "task_20", "task_24", "task_30"],
            "best_shared_id": shared_grid[0],
            "controls": {
                "none": {**eval_row, "mode": "none", "decode_batch_size": 64},
                "factorized": {
                    **eval_row,
                    "mode": "factorized",
                    "decode_batch_size": 64,
                },
            },
            "records": [
                {**eval_row, "mode": "none", "decode_batch_size": 64},
                {**eval_row, "mode": "factorized", "decode_batch_size": 64},
                *shared_grid,
            ],
            "label_safety": (
                "all 22 predictions completed without a solutions path before the frontier marker"
            ),
        },
        "shared_id_airv128_verification": {
            "status": "verified_complete",
            "schema": "nvarc-qwen2b-shared-id-lr-stop-airv128-verification-v1",
            "task_ids": ["task_5", "task_7", "task_20", "task_24", "task_30"],
            "views": 128,
            "training_view_count": 4,
            "decode_view_count": 128,
            "training_stream_receipts_verified": True,
            "decode_batch_size": 64,
            "loss_drift_sanity_tolerance": {"relative": 0.15, "absolute": 0.03},
            "protocol_amendment_sha256": "amendment-sha",
            "screening_verification_sha256": "filled-below",
            "best_shared_id": shared_grid[0],
            "controls": {
                "none": {**eval_row, "mode": "none"},
                "factorized": {**eval_row, "mode": "factorized"},
            },
            "records": [
                {**eval_row, "mode": "none"},
                {**eval_row, "mode": "factorized"},
                *shared_grid,
            ],
            "label_safety": (
                "all 22 AIRV128 predictions completed without a solutions path before "
                "the frontier marker; labels were opened only by the analyzer and verifier"
            ),
        },
        "groupwise_initial_verification": {
            "schema": "nvarc-qwen2b-groupwise-frontier-verification-v1",
            "status": "verified_complete",
            "records": [{"arm": "initial"}],
        },
        "groupwise_single_verification": {
            "schema": "nvarc-qwen2b-groupwise-single-example-verification-v1",
            "status": "verified_complete",
            "records": [{"arm": "single"}],
        },
        "group2_lora_verification": {
            "schema": "nvarc-qwen2b-group2-lora-lr-verification-v1",
            "status": "verified_complete",
            "records": [{"arm": "group2"}],
        },
        "group5_lora_verification": {
            "schema": "nvarc-qwen2b-group5-lora-lr-verification-v1",
            "status": "verified_complete",
            "records": [{"arm": "group5"}],
        },
        "group10_lora_verification": {
            "schema": "nvarc-qwen2b-group10-lora-lr-verification-v1",
            "status": "verified_complete",
            "records": [
                {
                    "arm": "factorized_g10",
                    "lora_learning_rate": 5e-4,
                    "ttt_seconds": 100.0,
                    "score": group_score,
                }
            ],
        },
        "groupwise_confirmation_verification": {
            "schema": "nvarc-qwen2b-groupwise-confirmation10-verification-v1",
            "status": "verified_complete",
            "development_panel_disjoint": True,
            "records": [
                {
                    "arm": "factorized_g10_selected",
                    "task_group_size": 10,
                    "lora_learning_rate": 5e-4,
                    "ttt_seconds": 100.0,
                    "score": group_score,
                }
            ],
        },
        "horizon_verification": {
            "schema": "nvarc-qwen2b-group10-total-horizon-verification-v1",
            "status": "verified_complete",
            "records": horizon_rows,
            "family_best": {
                "no_id": "no_id_s128_lr0.001",
                "factorized": "factorized_s8_lr0.0005",
            },
        },
        "horizon_confirmation_verification": {
            "schema": "nvarc-qwen2b-group10-horizon-confirmation-verification-v1",
            "status": "verified_complete",
            "prior_panels_disjoint": True,
            "selection_source_sha256": None,
            "records": [
                {
                    "arm": arm,
                    "total_steps": 128 if arm == "selected_no_id" else 8,
                    "prompt_steps": 0 if arm == "selected_no_id" else 8,
                    "lora_learning_rate": 1e-3 if arm == "selected_no_id" else 5e-4,
                    "ttt_seconds": 100.0,
                    "score": group_score,
                }
                for arm in ("selected_no_id", "selected_factorized")
            ],
        },
        "groupwise_shared_airv128_verification": {
            "schema": "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-verification-v1",
            "status": "verified_complete",
            "task_ids": [
                "task_1", "task_2", "task_6", "task_9", "task_10",
                "task_11", "task_12", "task_13", "task_14", "task_16",
            ],
            "development_panel_disjoint": True,
            "decode_view_count": 128,
            "decode_batch_size": 64,
            "best_shared_id": replication_best_shared,
            "records": replication_records,
        },
        "fresh_selection_decision": {
            "schema": "nvarc-qwen2b-groupwise-shared-airv128-fresh10-selection-v1",
            "status": "selected",
            "selection_source_sha256": None,
            "reasons": {"quality_match": True, "efficient_near_match": False},
            "records": {
                "selected_no_id": replication_records[0],
                "selected_shared": replication_best_shared,
            },
        },
        "fresh_verification": {
            "schema": "nvarc-qwen2b-groupwise-shared-airv128-fresh10-verification-v1",
            "status": "verified_complete",
            "task_ids": [f"task_{index}" for index in range(31, 41)],
            "prior_panels_disjoint": True,
            "fresh_task_ids_created_locally": True,
            "selection_source_sha256": None,
            "records": [
                {
                    "arm": "selected_no_id",
                    "mode": "none",
                    "total_steps": 64,
                    "prompt_steps": 0,
                    "ttt_seconds": 200.0,
                    "decode_seconds": 20.0,
                    "score": group_score,
                },
                {
                    "arm": "selected_shared",
                    "mode": "shared",
                    "total_steps": 64,
                    "prompt_steps": 4,
                    "ttt_seconds": 100.0,
                    "decode_seconds": 20.0,
                    "score": group_score,
                },
            ],
        },
        "decode_verification": {
            "status": "verified_complete",
            "selected_decode_batch_size": 64,
            "selected_decode_speedup_vs_batch1": 3.0,
            "largest_generated_token_identical_batch": 32,
            "largest_evaluation_score_identical_batch": 128,
            "evaluation_score_identical_speedup_vs_batch1": 4.0,
        },
        "zero_support_verification": {
            "status": "verified_complete",
            "support_safety": (
                "zero support examples consumed and zero optimizer updates for every task"
            ),
            "records": [
                {
                    "arm": f"zero_support_airv{views}",
                    "views": views,
                    "elapsed_seconds": 10.0,
                    "score_identical_to_copy": True,
                    "score": {
                        "task_hits": 0,
                        "total_tasks": 5,
                        "query_hits": 0,
                        "total_queries": 5,
                        "query_weighted_best_attempt_cell_accuracy": 0.1,
                    },
                }
                for views in (4, 128)
            ],
        },
        "visible_overlap_audit": {
            "status": "PASS",
            "summary": {
                "tasks": 30,
                "tasks_with_exact_pair_overlap": [],
                "tasks_with_d4_color_canonical_pair_overlap": [],
            },
            "corpus": {
                "rows": 3_989_387,
                "files": [{"path": f"shard-{index}"} for index in range(32)],
            },
        },
        "arc2_overlap_audit": {
            "status": "PASS",
            "summary": {
                "tasks": 30,
                "training_pairs": 94,
                "tasks_with_exact_pair_overlap": [],
                "tasks_with_d4_color_canonical_pair_overlap": [],
            },
            "corpus": {
                "rows": 3_989_387,
                "files": [{"path": f"shard-{index}"} for index in range(32)],
            },
        },
        "base_provenance_audit": {
            "status": "verified_with_exposure_caveat",
            "checkpoint_step": 17800,
            "validation_exposure": {
                "arc2_evaluation6_unique_task_ids": 120,
                "bundled_holdout30_ids_present_in_validation": 30,
                "missing_holdout_ids": [],
            },
        },
        "checkpoint_summary": {
            "status": "verified_complete",
            "epochs": [
                {
                    "epoch": epoch,
                    "airv32_holdout30": {"independent_score": score},
                    "ttt100_airv32_first10": {"independent_score": score},
                }
                for epoch in (50, 100, 200, 300, 400, 500, 600, 650)
            ],
        },
        "checkpoint_ttt1000_verification": {
            "status": "verified_complete",
            "evaluation": {"independent_score": score},
            "first10_replay_comparison": {
                "canonical_output_identical_task_count": 8,
                "task_count": 10,
                "exact_and_query_hit_stable": True,
                "macro_best_attempt_cell_accuracy_delta": 0.001,
            },
        },
        "checkpoint_ttt1000_epoch500_verification": {
            "status": "verified_complete",
            "evaluation": {"independent_score": score},
        },
        "checkpoint_ttt1000_epoch500_first10_verification": {
            "status": "verified_complete",
            "epoch": 500,
            "panel": "first10",
            "ttt_steps": 1000,
            "task_rng_verified": True,
            "evaluation": {
                "independent_score": score,
                "elapsed_seconds": 1008.24,
            },
        },
        "task_rng_probe": {
            "status": "verified_complete",
            "submission_byte_identical": True,
            "submission_canonical_identical": True,
            "score_identical": True,
        },
        "high_fidelity_progression": {
            "status": "verified_complete",
            "epochs": [
                {
                    "epoch": epoch,
                    "airv128": {"independent_score": score},
                    "ttt1000_airv128": {"independent_score": score},
                }
                for epoch in (500, 600, 650)
            ],
        },
        "midpoint_progression": {
            "status": "verified_complete",
            "epoch": 550,
            "airv128": {"independent_score": score},
            "ttt1000_airv128": {"independent_score": score},
        },
        "task_embedding_lr1e4_verification": {
            "status": "verified_complete",
            "ttt_train_scope": "task_embedding",
            "ttt_steps_per_task": 1000,
            "ttt_adamw_lr": 1e-4,
            "airv_views": 128,
            "elapsed_seconds": 465.78,
            "task_rng_verified": True,
            "trainable_parameter_names": ["example_embedding.weight"],
            "independent_score": score,
        },
        "task_embedding_lr1e3_verification": {
            "status": "verified_complete",
            "ttt_train_scope": "task_embedding",
            "ttt_steps_per_task": 1000,
            "ttt_adamw_lr": 1e-3,
            "airv_views": 128,
            "elapsed_seconds": 460.51,
            "task_rng_verified": True,
            "trainable_parameter_names": ["example_embedding.weight"],
            "independent_score": score,
        },
        "memory_analysis": {"status": "complete", "selected_batch_size": 32},
        "lr_analysis": {
            "status": "complete",
            "selection": {"model_learning_rate": 3e-6, "best_id_learning_rate": 1e-4},
            "records": [
                {
                    "mode": "factorized",
                    "model_learning_rate": 3e-6,
                    "task_learning_rate": 1e-4,
                    "paired_no_id_loss_delta": {
                        "paired_steps": 100,
                        "mean": 1e-6,
                        "last_20_mean": -2e-6,
                        "id_lower_loss_steps": 55,
                    },
                }
            ],
        },
        "short_verification": {
            "status": "verified_complete",
            "eval_records": [eval_row],
            "augmentation_instance_reuse": {
                "episode_draws": 16000,
                "repeat_draws": 43,
                "repeat_draw_fraction": 43 / 16000,
            },
        },
        "long_verification": {
            "status": "verified",
            "matched_training": {
                "steps": 5000,
                "batch_size": 32,
                "data_rows": 3989387,
            },
            "matched_cumulative_compute": {
                "examples_seen_total": 160000,
                "tokens_seen_total": 1234567,
                "loss_count_total": 5000,
            },
            "augmentation_instance_reuse": {
                "episode_draws": 40000,
                "repeat_draws": 200,
                "repeat_draw_fraction": 0.005,
            },
            "training_compute_by_arm": {
                "none": {
                    "elapsed_seconds_total": 1000.0,
                    "examples_per_second": 10.0,
                    "peak_allocated_bytes": 64 * 2**30,
                },
                "factorized": {
                    "elapsed_seconds_total": 1100.0,
                    "examples_per_second": 9.0,
                    "peak_allocated_bytes": 68 * 2**30,
                    "extra_conditioning_parameters": 123456,
                },
            },
            "private_selection": {
                "development_selected_arm": (
                    "continued_factorized_b16_dev_selected_fresh_ids"
                ),
                "selection_uses_private_labels": False,
                "recipe": {
                    "model_manifest_sha256": "model-manifest-sha",
                    "conditioning_mode": "factorized",
                    "train_batch_size": 16,
                    "lora_learning_rate": 5e-5,
                    "prompt_learning_rate": 1e-4,
                    "prompt_steps": 64,
                },
                "implementation": {},
            },
            "eval_records": long_rows,
        },
    }
    values["lr_analysis"]["analyzer_sha256"] = digest(
        ROOT / "scripts" / "analyze_nvarc_qwen2b_lr_probes.py"
    )
    values["long_verification"]["private_selection"]["implementation"] = {
        "selection_runner_sha256": digest(
            ROOT / "scripts" / "run_selected_nvarc_qwen2b_private_prediction.sh"
        ),
        "runner_sha256": digest(
            ROOT / "scripts" / "run_nvarc_qwen2b_private_prediction.sh"
        ),
        "verifier_sha256": digest(
            ROOT / "scripts" / "verify_nvarc_qwen2b_private_prediction.py"
        ),
        "shared_contract_verifier_sha256": digest(
            ROOT / "scripts" / "verify_nvarc_qwen2b_taskid_long_continue.py"
        ),
    }
    arguments = ["consolidate"]
    for name, value in values.items():
        if name == "horizon_confirmation_verification":
            value["selection_source_sha256"] = digest(
                tmp_path / "horizon_verification.json"
            )
        if name == "shared_id_airv128_verification":
            value["screening_verification_sha256"] = digest(
                tmp_path / "shared_id_frontier_verification.json"
            )
        if name in {"fresh_selection_decision", "fresh_verification"}:
            value["selection_source_sha256"] = digest(
                tmp_path / "groupwise_shared_airv128_verification.json"
            )
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        arguments.extend([f"--{name.replace('_', '-')}", str(path)])
    output = tmp_path / "output"
    arguments.extend(["--output-root", str(output)])
    monkeypatch.setattr(sys, "argv", arguments)

    assert main() == 0
    assert (output / "VERIFY_COMPLETE").is_file()
    bundle = json.loads((output / "consolidated_results.json").read_text())
    assert bundle["status"] == "verified_complete"
    assert set(bundle["source_receipts"]) == set(values)
    report = (output / "REPORT.md").read_text()
    assert "Largest byte-identical decode batch" in report
    assert "Largest canonical generated-token-identical decode batch" in report
    assert "Largest evaluation-score-identical decode batch" in report
    assert "Fixed 64 examples per task" in report
    assert "No support and no TTT" in report
    assert "Zero support, AIRV128" in report
    assert "Epoch-400 local checkpoint diagnostic" in report
    assert "Epoch-500 local full-panel diagnostic" in report
    assert "Lightweight checkpoint progression" in report
    assert "8/10 canonically identical" in report
    assert "task-scoped-RNG replay probe is byte-identical" in report
    assert "High-fidelity checkpoint progression" in report
    assert "Epoch-550 midpoint" in report
    assert "Epoch-500 task-embedding-only TTT control" in report
    assert "Task embedding only" in report
    assert "| 650 |" in report
    assert "Confirm30 contrasts" in report
    assert "zero support/zero updates" in report
    assert "Long continuation episode-ID reuse" in report
    assert "3,989,387-row" in report
    assert "all 94 ARC-2 holdout30 visible training demonstrations" in report
    assert "not presented as a pristine never-observed estimate" in report
    assert "5.00x TTT speedup" in report
    assert "Batch 1 performs 64 optimizer updates per task; batch 16 performs four" in report
    assert "mdlARC versus Qwen is not compute matched" in report
    assert "factorized_ps8" in report
    assert "Shared task-ID LR/stopping frontier (AIRV4 screen)" in report
    assert "Shared task-ID LR/stopping confirmation (AIRV128)" in report
    assert "shared_lr0.0001_s4" in report
    assert "Arm-specific total-TTT horizon" in report
    assert "Second untouched horizon confirmation" in report
    assert "Matched group-10 AIRV128 replication" in report
    assert "Fresh tasks31-40 shared-ID gate" in report
    assert "selected_shared" in report
    assert "no-ID-only solves" in report
    assert "task-level best-cell outputs differ" in report
    assert "not enough to claim either recipe is generally more accurate" in report
