#!/usr/bin/env python3
"""Evaluate label-free LLaDA runtime ordering on a frozen dev/confirm split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze_arc_task_feature_router import ROUTER_FEATURES, task_features


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def virtual_early_stop_seconds(task_report: dict[str, Any]) -> tuple[float, bool]:
    step0 = next(row for row in task_report["checkpoints"] if row["step"] == 0)
    agreed = all(query["unique_candidates"] == 1 for query in step0["inference"]["queries"])
    if agreed:
        return float(step0["task_elapsed_seconds"]), True
    return float(task_report["wall_seconds"]), False


def rows_for_run(
    run: dict[str, Any],
    tasks: dict[str, Any],
    exact_ids: set[str],
    *,
    use_actual_seconds: bool,
) -> list[dict[str, Any]]:
    rows = []
    early_ids = set(run.get("early_stopped_task_ids", []))
    for report in run["task_reports"]:
        task_id = report["task_id"]
        virtual_seconds, virtual_agreed = virtual_early_stop_seconds(report)
        actual_seconds = float(report["wall_seconds"])
        rows.append(
            {
                "task_id": task_id,
                **task_features(tasks[task_id]),
                "seconds": actual_seconds if use_actual_seconds else virtual_seconds,
                "zero_shot_agreement": task_id in early_ids if use_actual_seconds else virtual_agreed,
                "exact_top2": task_id in exact_ids,
            }
        )
    return rows


def schedule(rows: list[dict[str, Any]], order: list[int], workers: int) -> dict[str, Any]:
    loads = [0.0] * workers
    completion: dict[str, float] = {}
    for index in order:
        worker = min(range(workers), key=lambda item: loads[item])
        loads[worker] += rows[index]["seconds"]
        completion[rows[index]["task_id"]] = loads[worker]
    exact_completion = sorted(
        completion[row["task_id"]] for row in rows if row["exact_top2"]
    )
    return {
        "workers": workers,
        "task_ids": [rows[index]["task_id"] for index in order],
        "makespan_seconds": max(loads),
        "worker_loads_seconds": loads,
        "mean_exact_completion_seconds": float(np.mean(exact_completion)),
        "exact_completion_seconds": exact_completion,
        "completion_by_budget": {
            str(budget): {
                "tasks": sum(value <= budget for value in completion.values()),
                "exact_top2_tasks": sum(value <= budget for value in exact_completion),
            }
            for budget in (30, 60, 90, 120, 180, 300)
        },
    }


def safe_spearman(left: list[float], right: list[float]) -> float | None:
    result = spearmanr(left, right)
    return None if math.isnan(float(result.statistic)) else float(result.statistic)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--dev-run", type=Path, required=True)
    parser.add_argument("--dev-score", type=Path, required=True)
    parser.add_argument("--confirm-run", type=Path, required=True)
    parser.add_argument("--confirm-score", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    challenges = load(args.challenges)
    dev_run = load(args.dev_run)
    confirm_run = load(args.confirm_run)
    dev_score = load(args.dev_score)
    confirm_score = load(args.confirm_score)
    dev = rows_for_run(
        dev_run,
        challenges,
        set(dev_score["exact_top2_task_ids"]),
        use_actual_seconds=False,
    )
    confirm = rows_for_run(
        confirm_run,
        challenges,
        set(confirm_score["exact_top2_task_ids"]),
        use_actual_seconds=True,
    )

    matrix_dev = np.asarray([[row[name] for name in ROUTER_FEATURES] for row in dev])
    matrix_confirm = np.asarray([[row[name] for name in ROUTER_FEATURES] for row in confirm])
    seconds_dev = np.asarray([row["seconds"] for row in dev])
    seconds_confirm = np.asarray([row["seconds"] for row in confirm])
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(matrix_dev, np.log(seconds_dev))
    predicted = np.exp(model.predict(matrix_confirm))
    for row, value in zip(confirm, predicted, strict=True):
        row["predicted_seconds"] = float(value)

    baselines = {
        "train_mean": np.full(len(confirm), float(np.mean(seconds_dev))),
        "visible_cells_scaled": np.asarray([row["visible_cells"] for row in confirm]),
        "json_chars_scaled": np.asarray([row["json_chars"] for row in confirm]),
        "ridge_features": predicted,
    }
    prediction_metrics = {}
    for name, values in baselines.items():
        if name.endswith("_scaled"):
            scale = float(np.sum(seconds_dev) / sum(row[name.removesuffix("_scaled")] for row in dev))
            values = values * scale
        prediction_metrics[name] = {
            "mae_seconds": float(mean_absolute_error(seconds_confirm, values)),
            "spearman_rho": safe_spearman(values.tolist(), seconds_confirm.tolist()),
        }

    ordering_indices = {
        "challenge_order": list(range(len(confirm))),
        "visible_cells_ascending": sorted(range(len(confirm)), key=lambda i: confirm[i]["visible_cells"]),
        "json_chars_ascending": sorted(range(len(confirm)), key=lambda i: confirm[i]["json_chars"]),
        "ridge_predicted_seconds_ascending": sorted(
            range(len(confirm)), key=lambda i: confirm[i]["predicted_seconds"]
        ),
        "oracle_seconds_ascending": sorted(range(len(confirm)), key=lambda i: confirm[i]["seconds"]),
    }
    schedules = {
        name: {str(workers): schedule(confirm, order, workers) for workers in (1, 4)}
        for name, order in ordering_indices.items()
    }
    learned = schedules["ridge_predicted_seconds_ascending"]
    visible = schedules["visible_cells_ascending"]
    recommendation = (
        "use_ridge_runtime_ordering"
        if prediction_metrics["ridge_features"]["spearman_rho"] is not None
        and prediction_metrics["ridge_features"]["spearman_rho"] > 0.35
        and learned["4"]["mean_exact_completion_seconds"]
        < visible["4"]["mean_exact_completion_seconds"]
        else "retain_visible_cells_ordering"
    )

    report = {
        "status": "complete",
        "method": {
            "fit_panel": "hard61-80 frozen reference with virtual zero-shot agreement early stop",
            "confirmation_panel": "hard81-100 actual early-stop run",
            "label_safe_features": list(ROUTER_FEATURES),
            "fit_labels_used_for_runtime_only": True,
            "confirmation_labels_used_for_ordering": False,
            "scheduler": "greedy list scheduling to least-loaded worker",
        },
        "inputs": {
            "challenges": {"path": str(args.challenges), "sha256": sha256(args.challenges)},
            "dev_run": {"path": str(args.dev_run), "sha256": sha256(args.dev_run)},
            "dev_score": {"path": str(args.dev_score), "sha256": sha256(args.dev_score)},
            "confirm_run": {"path": str(args.confirm_run), "sha256": sha256(args.confirm_run)},
            "confirm_score": {"path": str(args.confirm_score), "sha256": sha256(args.confirm_score)},
        },
        "panel_summary": {
            "dev_tasks": len(dev),
            "dev_agreement_tasks": sum(row["zero_shot_agreement"] for row in dev),
            "dev_exact_top2": sum(row["exact_top2"] for row in dev),
            "confirm_tasks": len(confirm),
            "confirm_agreement_tasks": sum(row["zero_shot_agreement"] for row in confirm),
            "confirm_exact_top2": sum(row["exact_top2"] for row in confirm),
        },
        "prediction_metrics": prediction_metrics,
        "schedules": schedules,
        "recommendation": recommendation,
        "rows": {"dev": dev, "confirm": confirm},
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in ("panel_summary", "prediction_metrics", "recommendation")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
