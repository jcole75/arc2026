#!/usr/bin/env python3
"""Validate and summarize the matched conjoint full ARC evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


GROUPS = ("arc15_hard100", "arc2_full120")
# Coverage specs used when validating candidate diagnostics against metrics.
GROUP_COVERAGE = {
    "arc15_hard100": {"tasks": 100, "queries": 100},
    "arc2_full120": {"tasks": 120, "queries": 172},
    "arc15_hard20": {"tasks": 20, "queries": 20},
    "arc2_holdout30": {"tasks": 30, "queries": 50},
}
EXPECTED_32 = {
    "zero_shot": {
        "source",
        "matched_control",
        "input_denoising_lite",
    },
    "post_ttt": {
        "source",
        "matched_control",
        "input_denoising_lite_no_aux",
        "input_denoising_lite_annealed_aux",
        "input_denoising_lite_continued_aux",
    },
}
EXPECTED_128 = {
    "post_ttt": {
        "matched_control",
        "input_denoising_lite_no_aux",
        "input_denoising_lite_annealed_aux",
        "input_denoising_lite_continued_aux",
    }
}


def _read(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"missing required result artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_probability(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"invalid {name}={result!r}")
    return result


def _parse_eval_location(path: Path) -> tuple[str, str, int]:
    """Return ``(stage, arm, airv_views)`` for known metrics path layouts.

    Supported layouts under an ``evals/`` root:

    * Full-suite: ``{stage}/{arm}/airv{N}/step_{S}/metrics.json``
    * Single-stage screens (clean-tail, TOPD references):
      ``{arm}/airv{N}/step_{S}/metrics.json`` — stage is reported as ``eval``.
    """

    relative = path.parts
    try:
        eval_index = relative.index("evals")
    except ValueError as error:
        raise ValueError(f"metrics path is outside evals: {path}") from error
    after = relative[eval_index + 1 :]
    airv_indices = [
        index
        for index, part in enumerate(after)
        if part.startswith("airv") and part[4:].isdigit()
    ]
    if not airv_indices:
        raise ValueError(f"metrics path missing airv* directory: {path}")
    airv_index = airv_indices[0]
    views = int(after[airv_index].removeprefix("airv"))
    if airv_index == 1:
        return "eval", after[0], views
    if airv_index == 2:
        return after[0], after[1], views
    raise ValueError(
        f"unsupported evals path layout (airv at index {airv_index}): {path}"
    )


def _groups_from_metrics(metrics: dict[str, Any]) -> tuple[str, ...]:
    """Detect ARC task groups present in a metrics payload."""

    found = [
        group
        for group in GROUP_COVERAGE
        if f"ARC/{group}/pass@1" in metrics
    ]
    if not found:
        raise ValueError("metrics payload has no recognized ARC task groups")
    return tuple(found)


def _row(
    path: Path,
    *,
    groups: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    stage, arm, views = _parse_eval_location(path)
    payload = _read(path)
    metrics = payload["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError(f"metrics payload is not an object: {path}")
    selected_groups = groups if groups is not None else _groups_from_metrics(metrics)
    diagnostics_path = (
        path.parent / "evaluators" / "ARC" / "candidate_diagnostics.json"
    )
    diagnostics = _read(diagnostics_path)
    row: dict[str, Any] = {
        "stage": stage,
        "arm": arm,
        "airv_views": views,
        "checkpoint": str(payload["checkpoint"]),
        "step": int(payload["step"]),
    }
    for group in selected_groups:
        group_metrics = {}
        for k in (1, 2, 5, 10, views):
            key = f"ARC/{group}/pass@{k}"
            group_metrics[f"pass@{k}"] = _finite_probability(
                metrics[key], name=key
            )
        group_metrics["pass@max"] = group_metrics[f"pass@{views}"]
        row[group] = group_metrics
    coverage, task_pass_scores = _validate_candidate_diagnostics(
        diagnostics,
        row=row,
        metrics=metrics,
        groups=selected_groups,
    )
    row["cell_accuracy"] = _finite_probability(
        metrics["all"]["accuracy"], name="cell_accuracy"
    )
    shape = metrics["all"].get("shape_accuracy")
    row["shape_accuracy"] = (
        None
        if shape is None
        else _finite_probability(shape, name="shape_accuracy")
    )
    row["coverage"] = coverage
    # Retained only while constructing paired comparisons; stripped from the
    # public result rows to keep combined_summary.json compact.
    row["_task_pass_scores"] = task_pass_scores
    return row


def _validate_candidate_diagnostics(
    diagnostics: dict[str, Any],
    *,
    row: dict[str, Any],
    metrics: dict[str, Any],
    groups: tuple[str, ...] = GROUPS,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, float]]]]:
    """Prove group coverage and independently reproduce task-averaged pass@K."""
    diagnostics_format = int(diagnostics.get("format_version", -1))
    if diagnostics_format not in (1, 2):
        raise ValueError("candidate diagnostics format must be 1 or 2")
    views = int(row["airv_views"])
    pass_ks = (1, 2, 5, 10, views)
    if not set(pass_ks).issubset(set(map(int, diagnostics.get("pass_Ks", [])))):
        raise ValueError("candidate diagnostics omit a required pass@K")
    queries = diagnostics.get("queries")
    if not isinstance(queries, list):
        raise ValueError("candidate diagnostics queries must be a list")

    expected = {
        group: GROUP_COVERAGE[group]
        for group in groups
        if group in GROUP_COVERAGE
    }
    if len(expected) != len(groups):
        unknown = sorted(set(groups) - set(GROUP_COVERAGE))
        raise ValueError(f"unknown task groups for coverage validation: {unknown}")
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
        group: {} for group in groups
    }
    seen_queries: set[tuple[str, int]] = set()
    for query in queries:
        group = query.get("task_group")
        if group not in grouped:
            raise ValueError(f"unknown or missing task group: {group!r}")
        task_name = str(query.get("task_name", ""))
        if not task_name.startswith(f"{group}::"):
            raise ValueError(f"task name/group mismatch: {task_name!r}, {group!r}")
        query_index = int(query.get("query_index", -1))
        key = (task_name, query_index)
        if query_index < 0 or key in seen_queries:
            raise ValueError(f"invalid or duplicate query identity: {key}")
        seen_queries.add(key)
        candidates = query.get("ranked_candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"query has no ranked candidates: {key}")
        correct_rank = query.get("correct_rank")
        if correct_rank is not None and int(correct_rank) <= 0:
            raise ValueError(f"invalid correct rank for {key}: {correct_rank}")
        grouped[group].setdefault(task_name, []).append(query)

    coverage: dict[str, Any] = {}
    task_pass_scores: dict[str, dict[str, dict[str, float]]] = {}
    for group, tasks in grouped.items():
        query_count = sum(len(task_queries) for task_queries in tasks.values())
        if len(tasks) != expected[group]["tasks"] or query_count != expected[group]["queries"]:
            raise ValueError(
                f"{group} coverage mismatch: tasks={len(tasks)} "
                f"queries={query_count} expected={expected[group]}"
            )
        for task_name, task_queries in tasks.items():
            indices = sorted(int(query["query_index"]) for query in task_queries)
            if indices != list(range(len(indices))):
                raise ValueError(f"non-contiguous query indices for {task_name}")
        coverage[group] = {"tasks": len(tasks), "queries": query_count}

        group_scores: dict[str, dict[str, float]] = {
            task_name: {} for task_name in sorted(tasks)
        }
        for k in pass_ks:
            task_scores = []
            metric_name = "pass@max" if k == views else f"pass@{k}"
            for task_name in sorted(tasks):
                task_queries = tasks[task_name]
                successes = sum(
                    query.get("correct_rank") is not None
                    and int(query["correct_rank"]) <= k
                    for query in task_queries
                )
                task_score = successes / len(task_queries)
                task_scores.append(task_score)
                group_scores[task_name][metric_name] = task_score
            reproduced = sum(task_scores) / len(task_scores)
            reported = float(metrics[f"ARC/{group}/pass@{k}"])
            if not math.isclose(reproduced, reported, rel_tol=0, abs_tol=1e-9):
                raise ValueError(
                    f"{group} pass@{k} mismatch: diagnostics={reproduced} "
                    f"metrics={reported}"
                )
        task_pass_scores[group] = group_scores
    return coverage, task_pass_scores


def _paired_task_bootstrap(
    treatment: list[float],
    control: list[float],
    *,
    seed_label: str,
    resamples: int = 10_000,
) -> dict[str, Any]:
    """Return deterministic paired-task deltas and a percentile interval."""

    if len(treatment) != len(control) or not treatment:
        raise ValueError("paired task samples must be nonempty and equally sized")
    if resamples <= 0:
        raise ValueError("paired bootstrap resamples must be positive")
    treatment_array = np.asarray(treatment, dtype=np.float64)
    control_array = np.asarray(control, dtype=np.float64)
    if (
        treatment_array.ndim != 1
        or control_array.ndim != 1
        or not np.isfinite(treatment_array).all()
        or not np.isfinite(control_array).all()
    ):
        raise ValueError("paired task samples must be finite vectors")
    differences = treatment_array - control_array
    seed = int.from_bytes(
        hashlib.sha256(seed_label.encode("utf-8")).digest()[:8], "little"
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        differences.shape[0],
        size=(resamples, differences.shape[0]),
    )
    bootstrap_means = differences[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    tolerance = 1e-12
    return {
        "tasks": int(differences.shape[0]),
        "mean_delta": float(differences.mean()),
        "ci95": [float(lower), float(upper)],
        "wins": int((differences > tolerance).sum()),
        "ties": int((np.abs(differences) <= tolerance).sum()),
        "losses": int((differences < -tolerance).sum()),
        "resamples": int(resamples),
        "seed_label": seed_label,
    }


def _index(rows: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    result = {}
    for row in rows:
        key = (row["stage"], row["arm"], row["airv_views"])
        if key in result:
            raise ValueError(f"duplicate evaluation result: {key}")
        result[key] = row
    return result


def _validated_provenance(run_root: Path) -> dict[str, Any]:
    suite = _read(run_root / "suite_audit.json")
    checkpoints = _read(run_root / "checkpoint_audit.json")
    training_health = _read(
        run_root / "matched_training_health_comparison.json"
    )
    update_geometry = _read(run_root / "matched_update_geometry.json")
    ttt_separation = _read(run_root / "ttt_data_separation_audit.json")
    annealed_endpoint = _read(
        run_root
        / "ttt"
        / "input_denoising_lite_annealed_aux"
        / "input_denoising_endpoint_audit.json"
    )
    fixed_endpoint = _read(
        run_root
        / "ttt"
        / "input_denoising_lite_continued_aux"
        / "input_denoising_fixed_endpoint_audit.json"
    )
    if suite.get("status") != "pass" or checkpoints.get("status") != "pass":
        raise ValueError("suite and checkpoint provenance audits must pass")
    if suite.get("query_labels_used_for_ttt") is not False:
        raise ValueError("TTT provenance does not prove query-label isolation")
    if suite.get("tasks") != {"arc15_hard100": 100, "arc2_full120": 120}:
        raise ValueError("suite audit has unexpected task coverage")
    if suite.get("rows") != {"train_support": 758, "test_query": 272}:
        raise ValueError("suite audit has unexpected support/query coverage")
    if ttt_separation.get("status") != "pass":
        raise ValueError("TTT data-separation audit did not pass")
    separation_contract = {
        "adaptation_loader_calls": 1,
        "adaptation_split": "train",
        "adaptation_test_set_mode": False,
        "query_labels_loaded_by_adaptation": False,
        "train_rows": 758,
        "test_query_rows": 272,
        "sequence_length": 900,
    }
    if any(
        ttt_separation.get(name) != expected
        for name, expected in separation_contract.items()
    ):
        raise ValueError("TTT data-separation contract is inconsistent")
    source_sha = ttt_separation.get("finetune_source_sha256")
    if not isinstance(source_sha, str) or len(source_sha) != 64:
        raise ValueError("TTT data-separation audit lacks a source SHA-256")
    artifacts = ttt_separation.get("artifacts")
    required_artifacts = {
        "train_inputs",
        "train_labels",
        "train_metadata",
        "test_inputs",
        "test_labels",
        "test_metadata",
    }
    if not isinstance(artifacts, dict) or set(artifacts) != required_artifacts:
        raise ValueError("TTT data-separation audit has incomplete artifacts")
    for name, artifact in artifacts.items():
        if (
            not isinstance(artifact, dict)
            or not artifact.get("path")
            or not isinstance(artifact.get("sha256"), str)
            or len(artifact["sha256"]) != 64
        ):
            raise ValueError(f"TTT data-separation artifact is invalid: {name}")
    mixture = checkpoints.get("example_mixture", {})
    if mixture.get("requested") != [0.8, 0.15, 0.05]:
        raise ValueError("checkpoint audit has an unexpected requested mixture")
    if mixture.get("per_batch") != [51, 10, 3]:
        raise ValueError("checkpoint audit has an unexpected realized quota")
    treatment = checkpoints.get("treatment", {})
    control = checkpoints.get("matched_control", {})
    if treatment.get("input_denoising") is not True:
        raise ValueError("treatment checkpoint lacks conjoint input denoising")
    if control.get("input_denoising") is not False:
        raise ValueError("matched control unexpectedly enables input denoising")
    if not treatment.get("sha256") or not control.get("sha256"):
        raise ValueError("checkpoint audit lacks final SHA-256 identities")
    if treatment["sha256"] == control["sha256"]:
        raise ValueError("treatment and control checkpoint identities are equal")
    if training_health.get("schema_version") != 1:
        raise ValueError("matched training-health comparison has an invalid schema")
    if (
        training_health.get("treatment_arm") != "input_denoising_lite"
        or training_health.get("control_arm") != "matched_control"
        or int(training_health.get("start_step", -1)) != 1_600_000
        or int(training_health.get("latest_step", -1)) != 1_650_000
    ):
        raise ValueError("matched training-health comparison has the wrong lineage")
    required_health_metrics = {
        "train/accuracy",
        "train/exact_accuracy",
        "train/lm_loss",
        "train/lr",
        "train/q_halt_accuracy",
        "train/q_halt_loss",
        "train/shape_accuracy",
    }
    for window_name in ("early_window", "late_window"):
        window = training_health.get(window_name)
        if not isinstance(window, dict) or set(window) != required_health_metrics:
            raise ValueError(
                f"matched training-health comparison has an invalid {window_name}"
            )
        for metric, values in window.items():
            if not isinstance(values, dict) or set(values) != {
                "control", "treatment", "treatment_minus_control"
            }:
                raise ValueError(
                    f"matched training-health comparison has invalid values: "
                    f"{window_name} {metric}"
                )
            numeric = [float(value) for value in values.values()]
            if not all(math.isfinite(value) for value in numeric):
                raise ValueError("matched training-health values must be finite")
            if not math.isclose(
                numeric[1] - numeric[0], numeric[2], rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError("matched training-health delta is inconsistent")
    milestones = training_health.get("milestones")
    if not isinstance(milestones, list) or len(milestones) != 10:
        raise ValueError("matched training-health comparison is not a full 50k run")
    for index, milestone in enumerate(milestones, start=1):
        expected_start = 1_600_000 + (index - 1) * 5_000
        expected_end = expected_start + 5_000
        if (
            not isinstance(milestone, dict)
            or int(milestone.get("start_exclusive", -1)) != expected_start
            or int(milestone.get("end_inclusive", -1)) != expected_end
            or set(milestone.get("metrics", {})) != required_health_metrics
        ):
            raise ValueError(
                "matched training-health comparison has incomplete milestones"
            )
    for arm, expected_step in (
        ("source", 1_600_000),
        ("treatment", 1_650_000),
        ("control", 1_650_000),
    ):
        identity = update_geometry.get(arm)
        if not isinstance(identity, dict) or int(
            identity.get("step", -1)
        ) != expected_step:
            raise ValueError("matched update geometry has the wrong lineage")
    if (
        int(update_geometry.get("treatment_only_tensor_count", -1)) != 28
        or int(update_geometry.get("control_only_tensor_count", -1)) != 0
        or int(update_geometry.get("source_missing_control_count", -1)) != 0
        or int(update_geometry.get("source_missing_treatment_count", -1)) != 0
        or not update_geometry.get("checkpoint_sha256")
    ):
        raise ValueError("matched update geometry has an invalid tensor contract")
    geometry_global = update_geometry.get("global")
    required_geometry_metrics = (
        "treatment_control_cosine",
        "treatment_to_control_norm_ratio",
        "difference_to_control_norm_ratio",
    )
    if not isinstance(geometry_global, dict) or any(
        not math.isfinite(float(geometry_global.get(name, math.nan)))
        for name in required_geometry_metrics
    ):
        raise ValueError("matched update geometry has invalid global metrics")
    if annealed_endpoint.get("status") != "pass":
        raise ValueError("annealed TTT endpoint audit did not pass")
    if (
        int(annealed_endpoint.get("optimizer_step", -1)) != 6250
        or int(annealed_endpoint.get("estimated_target_steps", -1)) != 6250
    ):
        raise ValueError("annealed TTT endpoint audit has an unexpected step")
    expected_endpoint = {
        "anneal_scale": 0.0,
        "clean_probability": 1.0,
        "masked_cell_fraction": 0.0,
        "reconstruction_weight": 0.0,
        "weighted_aux_loss": 0.0,
    }
    actual_endpoint = annealed_endpoint.get("actual")
    if not isinstance(actual_endpoint, dict) or any(
        not math.isclose(
            float(actual_endpoint.get(name, math.nan)),
            expected,
            rel_tol=0,
            abs_tol=1e-8,
        )
        for name, expected in expected_endpoint.items()
    ):
        raise ValueError("annealed TTT endpoint audit contains residual denoising")
    if fixed_endpoint.get("status") != "pass":
        raise ValueError("fixed-denoising TTT endpoint audit did not pass")
    if (
        int(fixed_endpoint.get("optimizer_step", -1)) != 6250
        or int(fixed_endpoint.get("estimated_target_steps", -1)) != 6250
    ):
        raise ValueError("fixed-denoising TTT endpoint audit has an unexpected step")
    fixed_actual = fixed_endpoint.get("actual")
    fixed_exact = {
        "anneal_scale": 1.0,
        "clean_probability": 0.5,
        "reconstruction_weight": 0.03,
    }
    if not isinstance(fixed_actual, dict) or any(
        not math.isclose(
            float(fixed_actual.get(name, math.nan)),
            expected,
            rel_tol=0,
            abs_tol=1e-8,
        )
        for name, expected in fixed_exact.items()
    ):
        raise ValueError("fixed-denoising TTT endpoint state is inconsistent")
    for name in (
        "masked_cell_fraction",
        "reconstruction_loss",
        "weighted_aux_loss",
    ):
        if not math.isfinite(float(fixed_actual.get(name, math.nan))) or float(
            fixed_actual[name]
        ) <= 0:
            raise ValueError(
                "fixed-denoising TTT endpoint lacks active corruption/auxiliary"
            )
    return {
        "suite": suite,
        "checkpoints": checkpoints,
        "matched_training_health": training_health,
        "matched_update_geometry": update_geometry,
        "ttt_data_separation": ttt_separation,
        "annealed_ttt_endpoint": annealed_endpoint,
        "fixed_denoising_ttt_endpoint": fixed_endpoint,
    }


def _rank(row: dict[str, Any]) -> tuple[float, ...]:
    arc2 = row["arc2_full120"]
    arc15 = row["arc15_hard100"]
    return (
        arc2["pass@2"],
        arc15["pass@2"],
        arc2["pass@1"],
        arc15["pass@1"],
        arc2["pass@5"],
        arc15["pass@5"],
        row["cell_accuracy"],
    )


def collect(run_root: Path) -> dict[str, Any]:
    provenance = _validated_provenance(run_root)
    metrics_paths = sorted(
        (run_root / "evals").glob("*/*/airv*/step_*/metrics.json")
    )
    rows = [_row(path) for path in metrics_paths]
    indexed = _index(rows)
    decision = _read(run_root / "airv128_decision.json")
    run_confirmation = bool(decision["run_confirmation"])

    required = {
        (stage, arm, 32)
        for stage, arms in EXPECTED_32.items()
        for arm in arms
    }
    if run_confirmation:
        required |= {
            (stage, arm, 128)
            for stage, arms in EXPECTED_128.items()
            for arm in arms
        }
    missing = sorted(required - indexed.keys())
    if missing:
        raise FileNotFoundError(f"missing required evaluation rows: {missing}")

    control32 = indexed[("post_ttt", "matched_control", 32)]
    treatment32 = indexed[("post_ttt", "input_denoising_lite_no_aux", 32)]
    annealed32 = indexed[
        ("post_ttt", "input_denoising_lite_annealed_aux", 32)
    ]
    primary_treatments = (
        ("input_denoising_lite_no_aux", treatment32),
        ("input_denoising_lite_annealed_aux", annealed32),
    )
    observed_qualifying = [
        name
        for name, treatment in primary_treatments
        if _rank(treatment) > _rank(control32)
    ]
    observed_confirmation = bool(observed_qualifying)
    if observed_confirmation != run_confirmation:
        raise ValueError(
            "AIRV-128 decision disagrees with recomputed primary AIRV-32 rank"
        )
    if decision.get("qualifying_treatments") != observed_qualifying:
        raise ValueError(
            "AIRV-128 qualifying-treatment list disagrees with recomputed rank"
        )

    # Only reports emitted by ``compare_rank_reports`` are part of the
    # preregistered summary contract.  The directory may also contain durable
    # post-hoc analyses (for example ``*_airv32_paired100k.json``); counting
    # those as required reports makes a completed evaluation impossible to
    # summarize after an auxiliary analysis is added.
    rank_paths = sorted(
        path
        for path in (run_root / "analysis" / "paired_ranks").glob("*.json")
        if path.stem.rsplit("_airv", 1)[-1] in {"32", "128"}
    )
    rank_diagnostics = {path.stem: _read(path) for path in rank_paths}
    expected_rank_count = 9 if run_confirmation else 6
    if len(rank_diagnostics) != expected_rank_count:
        raise FileNotFoundError(
            "missing paired candidate-rank diagnostics: "
            f"expected={expected_rank_count} actual={len(rank_diagnostics)}"
        )
    for label, diagnostic in rank_diagnostics.items():
        # Version 2 adds paired task-level inference while preserving the
        # arm-statistics and transition fields consumed here.
        if diagnostic.get("format_version") not in {1, 2}:
            raise ValueError(f"invalid candidate-rank diagnostic: {label}")
        statistics = diagnostic.get("arm_statistics")
        if not isinstance(statistics, dict) or set(statistics) != {
            "control", "treatment"
        }:
            raise ValueError(f"invalid candidate-rank arm statistics: {label}")
        if any(
            int(row.get("query_count", -1)) != 272
            for row in statistics.values()
        ):
            raise ValueError(f"candidate-rank coverage mismatch: {label}")

    def delta_row(
        treatment: dict[str, Any],
        control: dict[str, Any],
        *,
        stage: str,
        label: str,
    ) -> dict[str, Any]:
        delta: dict[str, Any] = {
            "stage": stage,
            "arm": label,
            "airv_views": treatment["airv_views"],
        }
        if treatment["airv_views"] != control["airv_views"]:
            raise ValueError("delta rows must use the same AIRV view count")
        for group in GROUPS:
            delta[group] = {
                key: treatment[group][key] - control[group][key]
                for key in (
                    "pass@1", "pass@2", "pass@5", "pass@10", "pass@max"
                )
            }
        treatment_scores = treatment["_task_pass_scores"]
        control_scores = control["_task_pass_scores"]
        paired: dict[str, Any] = {}
        for group in GROUPS:
            treatment_tasks = treatment_scores[group]
            control_tasks = control_scores[group]
            if set(treatment_tasks) != set(control_tasks):
                raise ValueError(
                    f"paired task identities differ for {group}: {label}"
                )
            task_names = sorted(treatment_tasks)
            paired[group] = {}
            for metric_name in (
                "pass@1", "pass@2", "pass@5", "pass@10", "pass@max"
            ):
                analysis = _paired_task_bootstrap(
                    [treatment_tasks[name][metric_name] for name in task_names],
                    [control_tasks[name][metric_name] for name in task_names],
                    seed_label=(
                        f"{stage}|{label}|views={treatment['airv_views']}|"
                        f"{group}|{metric_name}"
                    ),
                )
                if not math.isclose(
                    analysis["mean_delta"],
                    delta[group][metric_name],
                    rel_tol=0,
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        f"paired task delta disagrees with aggregate: "
                        f"{group} {metric_name} {label}"
                    )
                paired[group][metric_name] = analysis
        delta["paired_task_analysis"] = paired
        delta["cell_accuracy"] = (
            treatment["cell_accuracy"] - control["cell_accuracy"]
        )
        delta["shape_accuracy"] = (
            None
            if treatment["shape_accuracy"] is None
            or control["shape_accuracy"] is None
            else treatment["shape_accuracy"] - control["shape_accuracy"]
        )
        return delta

    source_zero = indexed[("zero_shot", "source", 32)]
    control_zero = indexed[("zero_shot", "matched_control", 32)]
    treatment_zero = indexed[("zero_shot", "input_denoising_lite", 32)]
    zero_shot_deltas = [
        delta_row(
            control_zero,
            source_zero,
            stage="zero_shot_delta",
            label="matched_control - source",
        ),
        delta_row(
            treatment_zero,
            source_zero,
            stage="zero_shot_delta",
            label="input_denoising_lite - source",
        ),
        delta_row(
            treatment_zero,
            control_zero,
            stage="zero_shot_delta",
            label="input_denoising_lite - matched_control",
        ),
    ]

    deltas = []
    for arm in (
        "input_denoising_lite_no_aux",
        "input_denoising_lite_annealed_aux",
        "input_denoising_lite_continued_aux",
    ):
        for views in (32, 128):
            treatment_key = ("post_ttt", arm, views)
            control_key = ("post_ttt", "matched_control", views)
            if treatment_key not in indexed:
                continue
            deltas.append(
                delta_row(
                    indexed[treatment_key],
                    indexed[control_key],
                    stage="post_ttt_delta",
                    label=f"{arm} - matched_control",
                )
            )

    return {
        "protocol": {
            "suite": "ARC-1.5 hard100 plus full ARC-AGI-2 evaluation",
            "aggregation": "mean of per-task query success fractions",
            "task_counts": {"arc15_hard100": 100, "arc2_full120": 120},
            "query_counts": {"arc15_hard100": 100, "arc2_full120": 172},
            "primary_treatment": "input_denoising_lite_no_aux",
            "practical_treatment": "input_denoising_lite_annealed_aux",
            "fixed_aux_control": "input_denoising_lite_continued_aux",
            "matched_control": "matched_control",
            "ttt_augmentation": (
                "dynamic online D4, color permutation, and shared-fit translation"
            ),
            "airv_augmentation": (
                "deterministic materialized views with per-view inverse transforms; "
                "inference only, never replayed for optimization"
            ),
            "airv128_confirmation_run": run_confirmation,
            "ttt0_interpretation": (
                "pre-TTT diagnostic only; this is not a held-out zero-shot claim "
                "because benchmark-derived families occur in pretraining"
            ),
            "artifact_stage_alias": {
                "zero_shot": "pre_ttt_airv_search",
            },
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": provenance,
        "airv128_decision": decision,
        "candidate_rank_diagnostics": rank_diagnostics,
        "rows": sorted(
            [
                {
                    key: value
                    for key, value in row.items()
                    if not key.startswith("_")
                }
                for row in rows
            ],
            key=lambda row: (
                row["stage"], row["airv_views"], row["arm"]
            ),
        ),
        "zero_shot_deltas": zero_shot_deltas,
        "treatment_minus_control": deltas,
    }


def _pct(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{100 * value:+.2f}%" if signed else f"{100 * value:.2f}%"


def _table(rows: list[dict[str, Any]], *, deltas: bool = False) -> str:
    header = (
        "| Stage | Arm | Views | ARC1.5 p1 | p2 | p5 | p10 | pmax | "
        "ARC2 p1 | p2 | p5 | p10 | pmax | Cell | Shape |"
    )
    lines = [
        header,
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        a15, a2 = row["arc15_hard100"], row["arc2_full120"]
        stage = row.get("stage", "delta")
        stage = {
            "zero_shot": "pre_ttt_airv_search",
            "zero_shot_delta": "pre_ttt_airv_search_delta",
        }.get(stage, stage)
        lines.append(
            "| {stage} | {arm} | {views} | {a15p1} | {a15p2} | {a15p5} | {a15p10} | {a15pm} | "
            "{a2p1} | {a2p2} | {a2p5} | {a2p10} | {a2pm} | {cell} | {shape} |".format(
                stage=stage,
                arm=row.get("arm", "treatment - control"),
                views=row["airv_views"],
                a15p1=_pct(a15["pass@1"], signed=deltas),
                a15p2=_pct(a15["pass@2"], signed=deltas),
                a15p5=_pct(a15["pass@5"], signed=deltas),
                a15p10=_pct(a15["pass@10"], signed=deltas),
                a15pm=_pct(a15["pass@max"], signed=deltas),
                a2p1=_pct(a2["pass@1"], signed=deltas),
                a2p2=_pct(a2["pass@2"], signed=deltas),
                a2p5=_pct(a2["pass@5"], signed=deltas),
                a2p10=_pct(a2["pass@10"], signed=deltas),
                a2pm=_pct(a2["pass@max"], signed=deltas),
                cell=_pct(row["cell_accuracy"], signed=deltas),
                shape=_pct(row["shape_accuracy"], signed=deltas),
            )
        )
    return "\n".join(lines)


def _paired_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Stage | Arm | Views | Suite | Metric | Delta | 95% paired bootstrap CI | W/T/L tasks |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        for group in GROUPS:
            for metric_name in ("pass@1", "pass@2"):
                analysis = row["paired_task_analysis"][group][metric_name]
                lower, upper = analysis["ci95"]
                lines.append(
                    "| {stage} | {arm} | {views} | {group} | {metric} | "
                    "{delta} | [{lower}, {upper}] | {wins}/{ties}/{losses} |".format(
                        stage=row["stage"],
                        arm=row["arm"],
                        views=row["airv_views"],
                        group=group,
                        metric=metric_name,
                        delta=_pct(analysis["mean_delta"], signed=True),
                        lower=_pct(lower, signed=True),
                        upper=_pct(upper, signed=True),
                        wins=analysis["wins"],
                        ties=analysis["ties"],
                        losses=analysis["losses"],
                    )
                )
    return "\n".join(lines)


def _rank_table(diagnostics: dict[str, dict[str, Any]]) -> str:
    def number(value: Any) -> str:
        return "—" if value is None else f"{float(value):.3f}"

    lines = [
        "| Comparison | Arm | Oracle covered | Mean correct rank (covered) | "
        "Missing-as-max+1 rank | Mean correct votes |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for label, diagnostic in sorted(diagnostics.items()):
        for arm in ("control", "treatment"):
            row = diagnostic["arm_statistics"][arm]
            rank = row["mean_correct_rank_covered_only"]
            votes = row["mean_correct_vote_count_covered_only"]
            lines.append(
                f"| {label} | {arm} | {row['oracle_covered_queries']}/272 | "
                f"{number(rank)} | "
                f"{number(row['mean_correct_rank_missing_as_max_plus_one'])} | "
                f"{number(votes)} |"
            )
    return "\n".join(lines)


def render_markdown(summary: dict[str, Any]) -> str:
    confirmation = summary["protocol"]["airv128_confirmation_run"]
    decision = summary["airv128_decision"]
    qualifying = decision.get("qualifying_treatments", [])
    qualifying_text = ", ".join(qualifying) if qualifying else "none"
    geometry = summary["provenance"]["matched_update_geometry"]
    geometry_global = geometry["global"]
    criterion = decision.get(
        "criterion",
        "causal or annealed treatment lexicographically improves the matched control",
    )
    return "\n".join(
        (
            "# Width-2048 Conjoint 50k Full-Suite Evaluation",
            "",
            "ARC-1.5 hard100 contains 100 tasks/100 queries; full ARC-AGI-2 "
            "contains 120 tasks/172 queries. Pass metrics are task-averaged "
            "and independently reproduced from candidate diagnostics. "
            "TTT uses dynamic online augmentation; AIRV uses deterministic "
            "materialized inference views with inverse-transform "
            "canonicalization. "
            "AIRV-128 confirmation: "
            f"**{'run' if confirmation else 'not triggered'}**.",
            "",
            "## Prespecified AIRV-128 decision",
            "",
            f"Criterion: {criterion}.",
            f"Qualifying treatment(s): **{qualifying_text}**.",
            "",
            "## All validated results",
            "",
            _table(summary["rows"]),
            "",
            "## Matched pretraining health",
            "",
            "The complete fixed-window treatment-versus-control training-health "
            "comparison is embedded under "
            "`provenance.matched_training_health` in the JSON result. These are "
            "optimization diagnostics, not benchmark evaluation results.",
            "",
            "## Matched endpoint update geometry",
            "",
            "Shared-parameter treatment/control update cosine: "
            f"`{float(geometry_global['treatment_control_cosine']):.6f}`; "
            "treatment/control update-norm ratio: "
            f"`{float(geometry_global['treatment_to_control_norm_ratio']):.6f}`; "
            "difference/control norm ratio: "
            f"`{float(geometry_global['difference_to_control_norm_ratio']):.6f}`. "
            f"Treatment-only adapter tensors: `{geometry['treatment_only_tensor_count']}`. "
            "These are descriptive checkpoint diagnostics, not evaluation metrics.",
            "",
            "## Pre-TTT AIRV-search continuation deltas",
            "",
            _table(summary["zero_shot_deltas"], deltas=True),
            "",
            "## Conjoint TTT treatments minus matched control",
            "",
            _table(summary["treatment_minus_control"], deltas=True),
            "",
            "## Paired task uncertainty for pass@1 and pass@2",
            "",
            "Intervals use 10,000 deterministic paired task bootstrap "
            "resamples. They are descriptive and do not alter the "
            "prespecified AIRV-128 trigger.",
            "",
            _paired_table(
                summary["zero_shot_deltas"]
                + summary["treatment_minus_control"]
            ),
            "",
            "## Candidate coverage and correct-rank movement",
            "",
            "Ranks and vote counts are paired over the same 272 official "
            "queries. Missing exact candidates are assigned max-K plus one "
            "only in the explicitly labelled diagnostic column.",
            "",
            _rank_table(summary["candidate_rank_diagnostics"]),
            "",
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    summary = collect(args.run_root)
    (args.run_root / "combined_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.run_root / "combined_summary.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
