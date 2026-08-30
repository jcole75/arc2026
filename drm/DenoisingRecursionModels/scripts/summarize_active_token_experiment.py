#!/usr/bin/env python3
"""Build a reproducible task-level ledger from active-token experiment runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


ARMS = ("dense", "option_loop", "active_token")
BOOTSTRAP_SAMPLES = 20_000


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    return parser.parse_args()


def _identity(path: Path, output_root: Path) -> dict[str, Any] | None:
    parts = path.relative_to(output_root).parts
    arm_positions = [index for index, part in enumerate(parts) if part in ARMS]
    if not arm_positions or arm_positions[0] < 2:
        return None
    arm_index = arm_positions[0]
    seed_text = parts[arm_index - 1]
    if not seed_text.startswith("seed"):
        return None
    try:
        seed = int(seed_text.removeprefix("seed"))
    except ValueError:
        return None
    return {
        "stage": parts[arm_index - 2],
        "seed": seed,
        "arm": parts[arm_index],
        "tail": list(parts[arm_index + 1 :]),
    }


def _training_record(path: Path, output_root: Path) -> dict[str, Any] | None:
    identity = _identity(path, output_root)
    if identity is None:
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    adaptation = report.get("adaptation", {})
    metrics = adaptation.get("last_train_metrics", {})
    memory = report.get("memory", {})
    runtime = report.get("runtime_seconds", {})
    mechanism_metrics = {
        key: value
        for key, value in metrics.items()
        if "routed_loop_controller" in key or "active_token" in key
    }
    return {
        **{key: identity[key] for key in ("stage", "seed", "arm")},
        "report": str(path),
        "optimizer_steps": adaptation.get("optimizer_steps"),
        "train_lm_loss": metrics.get("train/lm_loss"),
        "train_accuracy": metrics.get("train/accuracy"),
        "train_exact_accuracy": metrics.get("train/exact_accuracy"),
        "runtime_seconds": runtime.get("total"),
        "peak_allocated_gib": memory.get("cuda_peak_allocated_gib"),
        "peak_reserved_gib": memory.get("cuda_peak_reserved_gib"),
        "trainable_parameters": adaptation.get("trainable_parameter_count"),
        "source_checkpoint": report.get("source", {}).get("checkpoint"),
        "mechanism_metrics": mechanism_metrics,
        "all_last_train_metrics": metrics,
    }


def _evaluation_kind(tail: list[str]) -> str:
    if "evaluation" in tail:
        return "evaluation"
    for part in tail:
        if part.startswith("oracle_opcode_"):
            return part
    return "other"


def _base_task_name(name: str) -> str:
    return name.split("|||", 1)[0].split("::", 1)[-1]


def _candidate_outcomes(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    pass_ks = [int(value) for value in payload["pass_Ks"]]
    grouped: dict[str, list[int | None]] = {}
    for query in payload["queries"]:
        task = _base_task_name(str(query["task_name"]))
        rank = query.get("correct_rank")
        grouped.setdefault(task, []).append(None if rank is None else int(rank))
    by_task: dict[str, Any] = {}
    for task, ranks in grouped.items():
        scores = {
            f"pass@{k}": sum(rank is not None and rank <= k for rank in ranks)
            / len(ranks)
            for k in pass_ks
        }
        solved = {
            f"pass@{k}": all(rank is not None and rank <= k for rank in ranks)
            for k in pass_ks
        }
        by_task[task] = {
            "query_count": len(ranks),
            "correct_ranks": ranks,
            "scores": scores,
            "solved": solved,
        }
    pass_at = {
        f"pass@{k}": float(np.mean([row["scores"][f"pass@{k}"] for row in by_task.values()]))
        for k in pass_ks
    }
    return {
        "query_count": sum(row["query_count"] for row in by_task.values()),
        "task_count": len(by_task),
        "pass_Ks": pass_ks,
        "pass_at": pass_at,
        "by_task": by_task,
    }


def _task_losses(predictions_path: Path, identifiers_path: Path) -> dict[str, Any]:
    payload = torch.load(predictions_path, map_location="cpu", weights_only=True)
    losses = payload["per_example_lm_loss"].detach().to(torch.float64).reshape(-1)
    cell_accuracy = payload.get("per_example_cell_accuracy")
    if cell_accuracy is not None:
        cell_accuracy = cell_accuracy.detach().to(torch.float64).reshape(-1)
    identifiers = payload["puzzle_identifiers"].detach().to(torch.long).reshape(-1)
    if losses.shape != identifiers.shape:
        raise ValueError("saved loss and identifier vectors must have matching shapes")
    if cell_accuracy is not None and cell_accuracy.shape != identifiers.shape:
        raise ValueError(
            "saved cell-accuracy and identifier vectors must have matching shapes"
        )
    names = json.loads(identifiers_path.read_text(encoding="utf-8"))
    grouped: dict[str, dict[str, list[float]]] = {}
    cell_values = (
        cell_accuracy.tolist()
        if cell_accuracy is not None
        else [None] * len(identifiers)
    )
    for loss, cell, identifier in zip(
        losses.tolist(), cell_values, identifiers.tolist()
    ):
        if identifier == 0:
            continue
        if identifier < 0 or identifier >= len(names):
            raise ValueError(f"unknown puzzle identifier {identifier}")
        if not math.isfinite(loss):
            raise ValueError("saved per-example loss is not finite")
        task = _base_task_name(str(names[identifier]))
        grouped.setdefault(task, {"lm_loss": [], "cell_accuracy": []})[
            "lm_loss"
        ].append(float(loss))
        if cell is not None:
            if not math.isfinite(cell):
                raise ValueError("saved per-example cell accuracy is not finite")
            grouped[task]["cell_accuracy"].append(float(cell))
    if not grouped:
        raise ValueError("saved predictions contain no nonblank ARC tasks")
    result = {}
    for task, values in sorted(grouped.items()):
        row = {
            "views": len(values["lm_loss"]),
            "lm_loss": float(np.mean(values["lm_loss"])),
        }
        if values["cell_accuracy"]:
            row["cell_accuracy"] = float(
                np.mean(values["cell_accuracy"])
            )
        result[task] = row
    return result


def _evaluation_record(
    path: Path,
    output_root: Path,
    dataset_path: Path | None,
) -> dict[str, Any] | None:
    identity = _identity(path, output_root)
    if identity is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", {})
    aggregate = metrics.get("all", {})
    benchmark = payload.get("benchmark", {})
    diagnostics_path = path.parent / "evaluators" / "ARC" / "candidate_diagnostics.json"
    predictions_path = path.parent / "predictions" / "all_preds.pt"
    record: dict[str, Any] = {
        **{key: identity[key] for key in ("stage", "seed", "arm")},
        "kind": _evaluation_kind(identity["tail"]),
        "metrics_file": str(path),
        "step": payload.get("step"),
        "lm_loss": aggregate.get("lm_loss"),
        "cell_accuracy": aggregate.get("accuracy"),
        "exact_accuracy": aggregate.get("exact_accuracy"),
        "evaluation_seconds": benchmark.get("evaluation_seconds"),
        "peak_allocated_gib": benchmark.get("cuda_peak_allocated_gib"),
        "peak_reserved_gib": benchmark.get("cuda_peak_reserved_gib"),
        "mechanism_metrics": {
            key: value
            for key, value in aggregate.items()
            if "routed_loop_controller" in key or "active_token" in key
        },
        "all_aggregate_metrics": aggregate,
    }
    for key, value in metrics.items():
        if isinstance(key, str) and key.startswith("ARC/pass@"):
            record[key.removeprefix("ARC/")] = value
    if diagnostics_path.is_file():
        outcomes = _candidate_outcomes(diagnostics_path)
        record["candidate_diagnostics_file"] = str(diagnostics_path)
        record["task_outcomes"] = outcomes
        for key, value in outcomes["pass_at"].items():
            aggregate_value = record.get(key)
            if aggregate_value is not None and not math.isclose(
                float(aggregate_value), value, abs_tol=1e-6
            ):
                raise ValueError(
                    f"diagnostic {key}={value} disagrees with aggregate {aggregate_value}"
                )
    if dataset_path is not None and predictions_path.is_file():
        record["predictions_file"] = str(predictions_path)
        record["task_losses"] = _task_losses(
            predictions_path, dataset_path / "identifiers.json"
        )
    return record


def _difference(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return None
    return float(left) - float(right)


def _paired_bootstrap(
    candidate: Mapping[str, float],
    control: Mapping[str, float],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    if set(candidate) != set(control):
        raise ValueError("paired task metrics contain different ARC tasks")
    task_ids = sorted(candidate)
    differences = np.asarray(
        [float(candidate[task]) - float(control[task]) for task in task_ids],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(task_ids), size=(samples, len(task_ids)))
    bootstrap = differences[indices].mean(axis=1)
    return {
        "tasks": len(task_ids),
        "candidate_minus_control": float(differences.mean()),
        "paired_bootstrap_95_interval": [
            float(value) for value in np.quantile(bootstrap, (0.025, 0.975))
        ],
        "bootstrap_probability_positive": float((bootstrap > 0).mean()),
        "by_task": {task: float(differences[index]) for index, task in enumerate(task_ids)},
    }


def _mcnemar_exact(candidate: Mapping[str, bool], control: Mapping[str, bool]) -> dict[str, Any]:
    if set(candidate) != set(control):
        raise ValueError("paired exact outcomes contain different ARC tasks")
    table = {"both": 0, "candidate_only": 0, "control_only": 0, "neither": 0}
    for task in sorted(candidate):
        left, right = bool(candidate[task]), bool(control[task])
        if left and right:
            table["both"] += 1
        elif left:
            table["candidate_only"] += 1
        elif right:
            table["control_only"] += 1
        else:
            table["neither"] += 1
    discordant = table["candidate_only"] + table["control_only"]
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, index)
            for index in range(min(table["candidate_only"], table["control_only"]) + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    return {**table, "discordant": discordant, "exact_two_sided_p": p_value}


def _task_level_comparison(
    active: dict[str, Any],
    option: dict[str, Any],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if "task_losses" in active and "task_losses" in option:
        result["lm_loss"] = _paired_bootstrap(
            {task: row["lm_loss"] for task, row in active["task_losses"].items()},
            {task: row["lm_loss"] for task, row in option["task_losses"].items()},
            samples=samples,
            seed=seed,
        )
        if all(
            "cell_accuracy" in row
            for rows in (active["task_losses"], option["task_losses"])
            for row in rows.values()
        ):
            result["cell_accuracy"] = _paired_bootstrap(
                {
                    task: row["cell_accuracy"]
                    for task, row in active["task_losses"].items()
                },
                {
                    task: row["cell_accuracy"]
                    for task, row in option["task_losses"].items()
                },
                samples=samples,
                seed=seed + 503,
            )
    if "task_outcomes" in active and "task_outcomes" in option:
        active_tasks = active["task_outcomes"]["by_task"]
        option_tasks = option["task_outcomes"]["by_task"]
        pass_ks = sorted(
            set(active["task_outcomes"]["pass_Ks"])
            & set(option["task_outcomes"]["pass_Ks"])
        )
        exact: dict[str, Any] = {}
        for index, k in enumerate(pass_ks):
            name = f"pass@{k}"
            active_scores = {task: row["scores"][name] for task, row in active_tasks.items()}
            option_scores = {task: row["scores"][name] for task, row in option_tasks.items()}
            active_solved = {task: row["solved"][name] for task, row in active_tasks.items()}
            option_solved = {task: row["solved"][name] for task, row in option_tasks.items()}
            exact[name] = {
                "task_score": _paired_bootstrap(
                    active_scores,
                    option_scores,
                    samples=samples,
                    seed=seed + 1009 * (index + 1),
                ),
                "mcnemar": _mcnemar_exact(active_solved, option_solved),
                "unique_active_token": sorted(
                    task for task in active_solved if active_solved[task] and not option_solved[task]
                ),
                "unique_option_loop": sorted(
                    task for task in active_solved if option_solved[task] and not active_solved[task]
                ),
            }
        result["exact"] = exact
    return result


def collect_summary(output_root: Path, *, bootstrap_samples: int = BOOTSTRAP_SAMPLES) -> dict[str, Any]:
    manifest_path = output_root / "preflight_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"preflight manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_value = manifest.get("dataset", {}).get("path")
    dataset_path = Path(dataset_value) if dataset_value else None
    training = [
        record
        for path in sorted(output_root.rglob("finetune_report.json"))
        if (record := _training_record(path, output_root)) is not None
    ]
    evaluations = [
        record
        for path in sorted(output_root.rglob("metrics.json"))
        if (record := _evaluation_record(path, output_root, dataset_path)) is not None
    ]
    comparisons = []
    groups: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for record in evaluations:
        if record["kind"] == "evaluation":
            groups.setdefault((record["stage"], record["seed"]), {})[record["arm"]] = record
    for (stage, seed), arms in sorted(groups.items()):
        if "option_loop" not in arms or "active_token" not in arms:
            continue
        option, active = arms["option_loop"], arms["active_token"]
        comparisons.append(
            {
                "stage": stage,
                "seed": seed,
                "contrast": "active_token-option_loop",
                "lm_loss_delta": _difference(active.get("lm_loss"), option.get("lm_loss")),
                "cell_accuracy_delta": _difference(active.get("cell_accuracy"), option.get("cell_accuracy")),
                "pass@1_delta": _difference(active.get("pass@1"), option.get("pass@1")),
                "pass@2_delta": _difference(active.get("pass@2"), option.get("pass@2")),
                "pass@32_delta": _difference(active.get("pass@32"), option.get("pass@32")),
                "task_level": _task_level_comparison(
                    active,
                    option,
                    samples=bootstrap_samples,
                    seed=seed + 7919,
                ),
            }
        )
    return {
        "format_version": 2,
        "experiment_fingerprint": manifest.get("experiment_fingerprint"),
        "bootstrap_samples": bootstrap_samples,
        "training_runs": training,
        "evaluations": evaluations,
        "primary_comparisons": comparisons,
        "completeness": {
            "training_run_count": len(training),
            "evaluation_count": len(evaluations),
            "primary_comparison_count": len(comparisons),
            "task_level_comparison_count": sum(bool(row["task_level"]) for row in comparisons),
        },
        "promotion_decision": "not automated; apply the preregistered gates to paired task-level evidence",
    }


def _format(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Active-Token DRM Experiment Ledger",
        "",
        f"Fingerprint: `{summary['experiment_fingerprint']}`",
        "",
        "## Training runs",
        "",
        "| Stage | Seed | Arm | Steps | Train loss | Train accuracy | Peak reserved GiB | Runtime s |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["training_runs"]:
        lines.append("| " + " | ".join(_format(row[key]) for key in (
            "stage", "seed", "arm", "optimizer_steps", "train_lm_loss",
            "train_accuracy", "peak_reserved_gib", "runtime_seconds")) + " |")
    if not summary["training_runs"]:
        lines.append("| — | — | No completed runs | — | — | — | — | — |")
    lines.extend(["", "## Evaluations", "", "| Stage | Seed | Arm | Kind | LM loss | Cell accuracy | pass@1 | pass@2 | pass@32 |", "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in summary["evaluations"]:
        lines.append("| " + " | ".join(_format(row.get(key)) for key in (
            "stage", "seed", "arm", "kind", "lm_loss", "cell_accuracy",
            "pass@1", "pass@2", "pass@32")) + " |")
    if not summary["evaluations"]:
        lines.append("| — | — | No evaluations | — | — | — | — | — | — |")
    lines.extend(["", "## Primary A2–O1 comparisons", "", "| Stage | Seed | Δ LM loss | Δ cell accuracy | Δ pass@1 | Δ pass@2 | Δ pass@32 | Paired task evidence |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for row in summary["primary_comparisons"]:
        lines.append("| " + " | ".join(_format(row.get(key)) for key in (
            "stage", "seed", "lm_loss_delta", "cell_accuracy_delta",
            "pass@1_delta", "pass@2_delta", "pass@32_delta"))
            + f" | {'yes' if row['task_level'] else 'no'} |")
    if not summary["primary_comparisons"]:
        lines.append("| — | — | No paired evaluation yet | — | — | — | — | — |")
    lines.extend(["", "> Promotion is intentionally not automated. Apply the registered task-level and multi-seed gates in the research protocol.", ""])
    return "\n".join(lines)


def write_summary(summary: dict[str, Any], output_root: Path) -> tuple[Path, Path]:
    json_path = output_root / "experiment_summary.json"
    markdown_path = output_root / "experiment_summary.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    return json_path, markdown_path


def main() -> int:
    args = _parse_args()
    output_root = args.output_root.resolve()
    summary = collect_summary(output_root, bootstrap_samples=args.bootstrap_samples)
    json_path, markdown_path = write_summary(summary, output_root)
    print(json.dumps({"json": str(json_path), "markdown": str(markdown_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
