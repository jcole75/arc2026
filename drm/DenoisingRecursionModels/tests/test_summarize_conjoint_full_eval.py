from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.summarize_conjoint_full_eval import (
    _paired_task_bootstrap,
    collect,
    render_markdown,
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _metrics(
    root: Path,
    *,
    stage: str,
    arm: str,
    views: int,
    value: float,
) -> None:
    queries = []
    scores = {}
    group_specs = {
        "arc15_hard100": (100, 0),
        # ARC-AGI-2 has 120 tasks and 172 test queries. Give the first 52
        # tasks two queries so the fixture exercises task-averaging instead
        # of accidentally validating a flat query average.
        "arc2_full120": (120, 52),
    }
    for group, (task_count, two_query_tasks) in group_specs.items():
        correct_tasks = round(value * task_count)
        for task_index in range(task_count):
            task_name = f"{group}::task_{task_index:03d}"
            query_count = 2 if task_index < two_query_tasks else 1
            is_correct = task_index < correct_tasks
            for query_index in range(query_count):
                queries.append(
                    {
                        "task_name": task_name,
                        "task_group": group,
                        "query_index": query_index,
                        "candidate_count": 1,
                        "correct_rank": 1 if is_correct else None,
                        "ranked_candidates": [
                            {
                                "rank": 1,
                                "is_correct": is_correct,
                            }
                        ],
                    }
                )
        scores[group] = correct_tasks / task_count

    metrics = {"all": {"accuracy": 0.8 + value / 10, "shape_accuracy": 0.7}}
    for group in ("arc15_hard100", "arc2_full120"):
        for k in (1, 2, 5, 10, views):
            metrics[f"ARC/{group}/pass@{k}"] = scores[group]
    step_root = (
        root
        / "evals"
        / stage
        / arm
        / f"airv{views}"
        / "step_10"
    )
    _write(
        step_root / "metrics.json",
        {"checkpoint": f"{arm}_checkpoint", "step": 10, "metrics": metrics},
    )
    _write(
        step_root / "evaluators" / "ARC" / "candidate_diagnostics.json",
        {
            "format_version": 1,
            "pass_Ks": [1, 2, 5, 10, views],
            "submission_K": 2,
            "queries": queries,
        },
    )


def _fixture(root: Path, *, confirmation: bool) -> None:
    _write(
        root / "suite_audit.json",
        {
            "status": "pass",
            "query_labels_used_for_ttt": False,
            "tasks": {"arc15_hard100": 100, "arc2_full120": 120},
            "rows": {"train_support": 758, "test_query": 272},
        },
    )
    _write(
        root / "checkpoint_audit.json",
        {
            "status": "pass",
            "example_mixture": {
                "requested": [0.8, 0.15, 0.05],
                "per_batch": [51, 10, 3],
                "realized": [51 / 64, 10 / 64, 3 / 64],
            },
            "treatment": {
                "sha256": "treatment-sha",
                "input_denoising": True,
            },
            "matched_control": {
                "sha256": "control-sha",
                "input_denoising": False,
            },
        },
    )
    health_metrics = {
        name: {
            "control": control,
            "treatment": treatment,
            "treatment_minus_control": treatment - control,
        }
        for name, control, treatment in (
            ("train/accuracy", 0.96, 0.95),
            ("train/exact_accuracy", 0.59, 0.50),
            ("train/lm_loss", 0.11, 0.12),
            ("train/lr", 6e-6, 6e-6),
            ("train/q_halt_accuracy", 0.80, 0.78),
            ("train/q_halt_loss", 0.45, 0.49),
            ("train/shape_accuracy", 0.02, 0.019),
        )
    }
    _write(
        root / "matched_training_health_comparison.json",
        {
            "schema_version": 1,
            "treatment_arm": "input_denoising_lite",
            "control_arm": "matched_control",
            "start_step": 1_600_000,
            "latest_step": 1_650_000,
            "early_window": health_metrics,
            "late_window": health_metrics,
            "milestones": [
                {
                    "start_exclusive": 1_600_000 + index * 5_000,
                    "end_inclusive": 1_605_000 + index * 5_000,
                    "metrics": health_metrics,
                }
                for index in range(10)
            ],
        },
    )
    _write(
        root / "matched_update_geometry.json",
        {
            "source": {"step": 1_600_000},
            "treatment": {"step": 1_650_000},
            "control": {"step": 1_650_000},
            "treatment_only_tensor_count": 28,
            "control_only_tensor_count": 0,
            "source_missing_control_count": 0,
            "source_missing_treatment_count": 0,
            "global": {
                "treatment_control_cosine": 0.75,
                "treatment_to_control_norm_ratio": 1.1,
                "difference_to_control_norm_ratio": 0.5,
            },
            "checkpoint_sha256": {
                "source": "a" * 64,
                "treatment": "b" * 64,
                "control": "c" * 64,
            },
        },
    )
    artifact_names = (
        "train_inputs",
        "train_labels",
        "train_metadata",
        "test_inputs",
        "test_labels",
        "test_metadata",
    )
    _write(
        root / "ttt_data_separation_audit.json",
        {
            "status": "pass",
            "adaptation_loader_calls": 1,
            "adaptation_split": "train",
            "adaptation_test_set_mode": False,
            "query_labels_loaded_by_adaptation": False,
            "train_rows": 758,
            "test_query_rows": 272,
            "sequence_length": 900,
            "finetune_source_sha256": "f" * 64,
            "artifacts": {
                name: {"path": f"/{name}", "sha256": "a" * 64}
                for name in artifact_names
            },
        },
    )
    endpoint = {
        "status": "pass",
        "optimizer_step": 6250,
        "estimated_target_steps": 6250,
        "actual": {
            "anneal_scale": 0.0,
            "clean_probability": 1.0,
            "masked_cell_fraction": 0.0,
            "reconstruction_weight": 0.0,
            "weighted_aux_loss": 0.0,
        },
    }
    _write(
        root
        / "ttt"
        / "input_denoising_lite_annealed_aux"
        / "input_denoising_endpoint_audit.json",
        endpoint,
    )
    _write(
        root
        / "ttt"
        / "input_denoising_lite_continued_aux"
        / "input_denoising_fixed_endpoint_audit.json",
        {
            "status": "pass",
            "optimizer_step": 6250,
            "estimated_target_steps": 6250,
            "actual": {
                "anneal_scale": 1.0,
                "clean_probability": 0.5,
                "masked_cell_fraction": 0.05,
                "reconstruction_weight": 0.03,
                "reconstruction_loss": 0.4,
                "reconstruction_accuracy": 0.9,
                "weighted_aux_loss": 0.012,
            },
        },
    )
    for arm in ("source", "matched_control", "input_denoising_lite"):
        _metrics(root, stage="zero_shot", arm=arm, views=32, value=0.10)
    post_values = {
        "source": 0.10,
        "matched_control": 0.20,
        "input_denoising_lite_no_aux": 0.21 if confirmation else 0.19,
        "input_denoising_lite_annealed_aux": 0.22 if confirmation else 0.19,
        "input_denoising_lite_continued_aux": 0.205,
    }
    for arm, value in post_values.items():
        _metrics(root, stage="post_ttt", arm=arm, views=32, value=value)
    if confirmation:
        for arm in (
            "matched_control",
            "input_denoising_lite_no_aux",
            "input_denoising_lite_annealed_aux",
            "input_denoising_lite_continued_aux",
        ):
            _metrics(
                root,
                stage="post_ttt",
                arm=arm,
                views=128,
                value=post_values[arm],
            )
    qualifying = (
        ["input_denoising_lite_no_aux", "input_denoising_lite_annealed_aux"]
        if confirmation
        else []
    )
    _write(
        root / "airv128_decision.json",
        {
            "run_confirmation": confirmation,
            "criterion": "primary treatment lexicographically improves control",
            "qualifying_treatments": qualifying,
        },
    )
    rank_names = [
        "zero_shot_matched_control_minus_source_airv32",
        "zero_shot_input_denoising_lite_minus_source_airv32",
        "zero_shot_input_denoising_lite_minus_matched_control_airv32",
        "post_ttt_input_denoising_lite_no_aux_minus_matched_control_airv32",
        "post_ttt_input_denoising_lite_annealed_aux_minus_matched_control_airv32",
        "post_ttt_input_denoising_lite_continued_aux_minus_matched_control_airv32",
    ]
    if confirmation:
        rank_names.extend(
            [
                "post_ttt_input_denoising_lite_no_aux_minus_matched_control_airv128",
                "post_ttt_input_denoising_lite_annealed_aux_minus_matched_control_airv128",
                "post_ttt_input_denoising_lite_continued_aux_minus_matched_control_airv128",
            ]
        )
    for index, name in enumerate(rank_names):
        _write(
            root / "analysis" / "paired_ranks" / f"{name}.json",
            {
                "format_version": 1 + (index % 2),
                "arm_statistics": {
                    arm: {
                        "query_count": 272,
                        "oracle_covered_queries": 20 + index,
                        "mean_correct_rank_covered_only": 3.5,
                        "mean_correct_rank_missing_as_max_plus_one": 30.0,
                        "mean_correct_vote_count_covered_only": 2.0,
                    }
                    for arm in ("control", "treatment")
                },
                "pass_transitions": {},
            },
        )


@pytest.mark.parametrize("confirmation", (False, True))
def test_collects_complete_full_suite_and_renders_tables(
    tmp_path: Path, confirmation: bool
) -> None:
    _fixture(tmp_path, confirmation=confirmation)
    # Auxiliary paired analyses are durable artifacts but are not one of the
    # six/nine canonical comparisons required by the combined summary.
    _write(
        tmp_path
        / "analysis"
        / "paired_ranks"
        / "post_ttt_treatment_minus_control_airv32_paired100k.json",
        {"format_version": 99},
    )
    summary = collect(tmp_path)
    assert len(summary["rows"]) == (12 if confirmation else 8)
    assert len(summary["treatment_minus_control"]) == (
        6 if confirmation else 3
    )
    assert len(summary["zero_shot_deltas"]) == 3
    assert [row["arm"] for row in summary["zero_shot_deltas"]] == [
        "matched_control - source",
        "input_denoising_lite - source",
        "input_denoising_lite - matched_control",
    ]
    assert summary["protocol"]["airv128_confirmation_run"] is confirmation
    assert summary["protocol"]["ttt_augmentation"].startswith("dynamic online")
    assert "inverse transforms" in summary["protocol"]["airv_augmentation"]
    assert summary["provenance"]["suite"]["query_labels_used_for_ttt"] is False
    assert (
        summary["provenance"]["matched_training_health"]["latest_step"]
        == 1_650_000
    )
    assert (
        summary["provenance"]["matched_update_geometry"][
            "treatment_only_tensor_count"
        ]
        == 28
    )
    markdown = render_markdown(summary)
    assert "ARC-1.5 hard100" in markdown
    assert "full ARC-AGI-2" in markdown
    assert "TTT uses dynamic online augmentation" in markdown
    assert "inverse-transform canonicalization" in markdown
    assert "ARC1.5 p1 | p2 | p5 | p10 | pmax" in markdown
    assert "ARC2 p1 | p2 | p5 | p10 | pmax" in markdown
    assert "Prespecified AIRV-128 decision" in markdown
    assert "primary treatment lexicographically improves control" in markdown
    assert "Pre-TTT AIRV-search continuation deltas" in markdown
    assert "pre_ttt_airv_search" in markdown
    assert "| zero_shot |" not in markdown
    assert summary["protocol"]["artifact_stage_alias"] == {
        "zero_shot": "pre_ttt_airv_search"
    }
    assert "not a held-out zero-shot claim" in summary["protocol"]["ttt0_interpretation"]
    assert "Conjoint TTT treatments minus matched control" in markdown
    assert "Matched pretraining health" in markdown
    assert "Matched endpoint update geometry" in markdown
    assert "0.750000" in markdown
    assert "Candidate coverage and correct-rank movement" in markdown
    assert len(summary["candidate_rank_diagnostics"]) == (
        9 if confirmation else 6
    )
    assert "Paired task uncertainty for pass@1 and pass@2" in markdown
    first_delta = summary["zero_shot_deltas"][0]
    for group, task_count in (("arc15_hard100", 100), ("arc2_full120", 120)):
        analysis = first_delta["paired_task_analysis"][group]["pass@2"]
        assert analysis["tasks"] == task_count
        assert analysis["resamples"] == 10_000
        assert analysis["wins"] + analysis["ties"] + analysis["losses"] == task_count
        assert analysis["ci95"][0] <= analysis["mean_delta"] <= analysis["ci95"][1]


def test_paired_task_bootstrap_is_deterministic_and_counts_directions() -> None:
    treatment = [1.0, 0.0, 1.0, 0.0]
    control = [0.0, 0.0, 1.0, 1.0]
    first = _paired_task_bootstrap(
        treatment,
        control,
        seed_label="paired-regression",
        resamples=2_000,
    )
    second = _paired_task_bootstrap(
        treatment,
        control,
        seed_label="paired-regression",
        resamples=2_000,
    )

    assert first == second
    assert first["mean_delta"] == 0
    assert (first["wins"], first["ties"], first["losses"]) == (1, 2, 1)
    assert first["ci95"][0] <= 0 <= first["ci95"][1]


def test_rejects_missing_conditional_confirmation_result(tmp_path: Path) -> None:
    _fixture(tmp_path, confirmation=True)
    missing = next(
        (
            tmp_path
            / "evals"
            / "post_ttt"
            / "matched_control"
            / "airv128"
        ).glob("step_*/metrics.json")
    )
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="missing required evaluation rows"):
        collect(tmp_path)


def test_rejects_unverified_or_equal_checkpoint_identity(tmp_path: Path) -> None:
    _fixture(tmp_path, confirmation=False)
    audit_path = tmp_path / "checkpoint_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["matched_control"]["sha256"] = audit["treatment"]["sha256"]
    _write(audit_path, audit)
    with pytest.raises(ValueError, match="checkpoint identities are equal"):
        collect(tmp_path)


def test_rejects_annealed_endpoint_with_residual_input_denoising(
    tmp_path: Path,
) -> None:
    _fixture(tmp_path, confirmation=False)
    endpoint_path = (
        tmp_path
        / "ttt"
        / "input_denoising_lite_annealed_aux"
        / "input_denoising_endpoint_audit.json"
    )
    endpoint = json.loads(endpoint_path.read_text(encoding="utf-8"))
    endpoint["actual"]["anneal_scale"] = 0.01
    _write(endpoint_path, endpoint)
    with pytest.raises(ValueError, match="residual denoising"):
        collect(tmp_path)


def test_rejects_fixed_endpoint_without_active_input_denoising(
    tmp_path: Path,
) -> None:
    _fixture(tmp_path, confirmation=False)
    endpoint_path = (
        tmp_path
        / "ttt"
        / "input_denoising_lite_continued_aux"
        / "input_denoising_fixed_endpoint_audit.json"
    )
    endpoint = json.loads(endpoint_path.read_text(encoding="utf-8"))
    endpoint["actual"]["masked_cell_fraction"] = 0.0
    _write(endpoint_path, endpoint)
    with pytest.raises(ValueError, match="active corruption/auxiliary"):
        collect(tmp_path)


def test_rejects_ttt_data_separation_that_loads_query_labels(
    tmp_path: Path,
) -> None:
    _fixture(tmp_path, confirmation=False)
    separation_path = tmp_path / "ttt_data_separation_audit.json"
    separation = json.loads(separation_path.read_text(encoding="utf-8"))
    separation["query_labels_loaded_by_adaptation"] = True
    _write(separation_path, separation)
    with pytest.raises(ValueError, match="data-separation contract"):
        collect(tmp_path)


def test_rejects_decision_that_disagrees_with_primary_rank(tmp_path: Path) -> None:
    _fixture(tmp_path, confirmation=True)
    _write(
        tmp_path / "airv128_decision.json",
        {"run_confirmation": False, "qualifying_treatments": []},
    )
    with pytest.raises(ValueError, match="decision disagrees"):
        collect(tmp_path)


def test_rejects_incorrect_airv128_qualifying_treatment_list(
    tmp_path: Path,
) -> None:
    _fixture(tmp_path, confirmation=True)
    decision_path = tmp_path / "airv128_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["qualifying_treatments"] = ["input_denoising_lite_no_aux"]
    _write(decision_path, decision)
    with pytest.raises(ValueError, match="qualifying-treatment list"):
        collect(tmp_path)


def test_launcher_does_not_idle_gpu_while_waiting_for_training_health() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint50k_full_eval.sh"
    ).read_text(encoding="utf-8")
    pretrain_wait = launcher.index("CONJOINT_50K_PRETRAIN_COMPLETE")
    first_gpu_eval = launcher.index("evaluate_one zero_shot")
    health_wait = launcher.index("TRAINING_HEALTH_REPORTS_COMPLETE")
    geometry_wait = launcher.index("CONJOINT_UPDATE_GEOMETRY_1650K_COMPLETE")
    final_summary = launcher.index(
        'scripts/summarize_conjoint_full_eval.py --run-root "$RUN_ROOT"'
    )
    assert pretrain_wait < first_gpu_eval < health_wait < final_summary
    assert first_gpu_eval < geometry_wait < final_summary
    assert "control_arch.get('input_denoising',False) is False" in launcher
    assert (
        "treatment_arch.get('input_denoising_feedback',False) is False"
        in launcher
    )


def test_rejects_incomplete_matched_training_health(tmp_path: Path) -> None:
    _fixture(tmp_path, confirmation=False)
    health_path = tmp_path / "matched_training_health_comparison.json"
    health = json.loads(health_path.read_text(encoding="utf-8"))
    health["milestones"].pop()
    _write(health_path, health)
    with pytest.raises(ValueError, match="not a full 50k run"):
        collect(tmp_path)


def test_rejects_wrong_matched_update_geometry_lineage(tmp_path: Path) -> None:
    _fixture(tmp_path, confirmation=False)
    geometry_path = tmp_path / "matched_update_geometry.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    geometry["control"]["step"] = 1_645_000
    _write(geometry_path, geometry)
    with pytest.raises(ValueError, match="wrong lineage"):
        collect(tmp_path)


def test_rejects_incomplete_query_coverage(tmp_path: Path) -> None:
    _fixture(tmp_path, confirmation=False)
    diagnostics_path = (
        tmp_path
        / "evals"
        / "post_ttt"
        / "matched_control"
        / "airv32"
        / "step_10"
        / "evaluators"
        / "ARC"
        / "candidate_diagnostics.json"
    )
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    diagnostics["queries"].pop()
    _write(diagnostics_path, diagnostics)
    with pytest.raises(ValueError, match="coverage mismatch"):
        collect(tmp_path)


def test_accepts_candidate_diagnostics_format_2(tmp_path: Path) -> None:
    _fixture(tmp_path, confirmation=False)
    for diagnostics_path in tmp_path.glob(
        "evals/**/evaluators/ARC/candidate_diagnostics.json"
    ):
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        diagnostics["format_version"] = 2
        for query in diagnostics["queries"]:
            query["input_hash"] = "a" * 64
        _write(diagnostics_path, diagnostics)

    summary = collect(tmp_path)
    assert len(summary["rows"]) == 8


def test_row_accepts_single_stage_dev50_eval_layout(tmp_path: Path) -> None:
    """Clean-tail and TOPD reference evals use evals/{arm}/airvN/step_S/."""
    from scripts.summarize_conjoint_full_eval import _row

    metrics_path = (
        tmp_path
        / "evals"
        / "tail20"
        / "airv32"
        / "step_6250"
        / "metrics.json"
    )
    diagnostics_path = (
        metrics_path.parent / "evaluators" / "ARC" / "candidate_diagnostics.json"
    )
    queries = []
    for task_i in range(20):
        queries.append(
            {
                "task_group": "arc15_hard20",
                "task_name": f"arc15_hard20::task_{task_i}",
                "query_index": 0,
                "correct_rank": 1,
                "ranked_candidates": [{"rank": 1}],
            }
        )
    for task_i in range(30):
        n_queries = 2 if task_i < 20 else 1  # 20*2 + 10*1 = 50
        for q in range(n_queries):
            queries.append(
                {
                    "task_group": "arc2_holdout30",
                    "task_name": f"arc2_holdout30::task_{task_i}",
                    "query_index": q,
                    "correct_rank": 2,
                    "ranked_candidates": [{"rank": 1}, {"rank": 2}],
                }
            )
    # hard20: correct_rank=1 → pass@k=1 for all k; holdout: correct_rank=2 →
    # pass@1=0 and pass@k=1 for k>=2 (task-averaged).
    metrics = {"all": {"accuracy": 0.8, "shape_accuracy": 0.1}}
    for k in (1, 2, 5, 10, 32):
        metrics[f"ARC/arc15_hard20/pass@{k}"] = 1.0
        metrics[f"ARC/arc2_holdout30/pass@{k}"] = 0.0 if k < 2 else 1.0
    _write(
        metrics_path,
        {
            "checkpoint": "/ckpt/step_6250",
            "step": 6250,
            "metrics": metrics,
        },
    )
    _write(
        diagnostics_path,
        {"format_version": 1, "pass_Ks": [1, 2, 5, 10, 32], "queries": queries},
    )
    row = _row(metrics_path)
    assert row["stage"] == "eval"
    assert row["arm"] == "tail20"
    assert row["airv_views"] == 32
    assert row["arc15_hard20"]["pass@1"] == 1.0
    assert row["arc2_holdout30"]["pass@1"] == 0.0
    assert row["arc2_holdout30"]["pass@2"] == 1.0
    assert row["coverage"]["arc2_holdout30"] == {"tasks": 30, "queries": 50}


def test_rejects_metrics_that_disagree_with_task_averaged_diagnostics(
    tmp_path: Path,
) -> None:
    _fixture(tmp_path, confirmation=False)
    metrics_path = (
        tmp_path
        / "evals"
        / "post_ttt"
        / "matched_control"
        / "airv32"
        / "step_10"
        / "metrics.json"
    )
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload["metrics"]["ARC/arc2_full120/pass@2"] += 0.01
    _write(metrics_path, payload)
    with pytest.raises(ValueError, match="pass@2 mismatch"):
        collect(tmp_path)
