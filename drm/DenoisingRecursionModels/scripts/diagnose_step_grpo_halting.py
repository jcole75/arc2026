#!/usr/bin/env python3
"""Gate a Step-GRPO-style adaptive-compute experiment on DRM trajectories.

This is deliberately a zero-update support diagnostic.  DRM's historical
``q_halt`` head estimates answer correctness but diffusion inference ignores it
and always runs the complete schedule.  Before making halt a policy action, we
measure whether either q_halt or the paper-faithful answer confidence can stop
early without sacrificing exact support-set accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np


def _parse_thresholds(value: str) -> tuple[float, ...]:
    thresholds = tuple(float(item) for item in value.split(",") if item.strip())
    if not thresholds or any(
        not math.isfinite(item) or not 0.0 < item < 1.0 for item in thresholds
    ):
        raise argparse.ArgumentTypeError("thresholds must be comma-separated values in (0,1)")
    if len(set(thresholds)) != len(thresholds):
        raise argparse.ArgumentTypeError("thresholds must be unique")
    return tuple(sorted(thresholds))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--source-checkpoint-sha256", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--thresholds", type=_parse_thresholds, default=_parse_thresholds("0.5,0.7,0.8,0.9,0.95"))
    parser.add_argument("--minimum-exit-step", type=int, default=4)
    parser.add_argument("--minimum-exact-retention", type=float, default=0.99)
    parser.add_argument("--minimum-compute-saving", type=float, default=0.10)
    parser.add_argument("--minimum-calibration-auc", type=float, default=0.60)
    return parser.parse_args()


def _auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Tie-aware Mann-Whitney AUC without an sklearn dependency."""

    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    finite = np.isfinite(scores)
    scores, labels = scores[finite], labels[finite]
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    rank_sum = float(ranks[labels].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _boundary_auc_summary(
    scores: np.ndarray,
    labels: np.ndarray,
) -> tuple[list[float | None], float | None]:
    """Return within-boundary AUCs and their macro mean.

    Pooling every denoising boundary would confound calibration with diffusion
    time: both confidence and exactness normally rise late even when confidence
    cannot rank correct versus incorrect examples at any fixed boundary.
    """

    if scores.ndim != 2 or labels.shape != scores.shape:
        raise ValueError("boundary AUC scores and labels must be matching matrices")
    rows = [_auc(scores[:, step], labels[:, step]) for step in range(scores.shape[1])]
    finite = [value for value in rows if value is not None]
    return rows, (float(np.mean(finite)) if finite else None)


def _policy_row(
    scores: np.ndarray,
    exact: np.ndarray,
    cell_accuracy: np.ndarray,
    *,
    threshold: float,
    minimum_exit_step: int,
) -> dict[str, float | int]:
    count, steps = scores.shape
    chosen = np.full(count, steps - 1, dtype=np.int64)
    eligible = scores[:, minimum_exit_step - 1 :] >= threshold
    has_exit = eligible.any(axis=1)
    chosen[has_exit] = eligible[has_exit].argmax(axis=1) + minimum_exit_step - 1
    selected_exact = exact[np.arange(count), chosen]
    selected_cell = cell_accuracy[np.arange(count), chosen]
    final_exact = exact[:, -1]
    exact_retention = (
        float(selected_exact.mean() / final_exact.mean())
        if float(final_exact.mean()) > 0
        else 1.0
    )
    return {
        "threshold": threshold,
        "minimum_exit_step": minimum_exit_step,
        "early_exit_count": int((chosen < steps - 1).sum()),
        "early_exit_fraction": float((chosen < steps - 1).mean()),
        "mean_steps": float((chosen + 1).mean()),
        "compute_saving_fraction": float(1.0 - (chosen + 1).mean() / steps),
        "exact_fraction": float(selected_exact.mean()),
        "final_exact_fraction": float(final_exact.mean()),
        "exact_retention": exact_retention,
        "exact_gain_count": int((selected_exact & ~final_exact).sum()),
        "exact_loss_count": int((~selected_exact & final_exact).sum()),
        "cell_accuracy": float(selected_cell.mean()),
        "final_cell_accuracy": float(cell_accuracy[:, -1].mean()),
    }


def _matrix(
    trajectories: Iterable[dict[str, object]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    exact_rows: list[list[bool]] = []
    cell_rows: list[list[float]] = []
    q_rows: list[list[float]] = []
    answer_rows: list[list[float]] = []
    expected_steps = None
    for index, trajectory in enumerate(trajectories):
        predictions = np.asarray(trajectory["predictions"])
        labels = np.asarray(trajectory["labels"])
        if predictions.ndim != 2 or labels.ndim != 1:
            raise ValueError(f"trajectory {index} has invalid prediction/label shape")
        if predictions.shape[1] != labels.shape[0]:
            raise ValueError(f"trajectory {index} prediction cells do not align")
        steps = predictions.shape[0]
        if expected_steps is None:
            expected_steps = steps
        elif steps != expected_steps:
            raise ValueError("all trajectories must use one denoising horizon")
        valid = labels != -100
        if not valid.any():
            raise ValueError(f"trajectory {index} has no valid target cells")
        correct_cells = predictions[:, valid] == labels[None, valid]
        exact_rows.append(correct_cells.all(axis=1).tolist())
        cell_rows.append(correct_cells.mean(axis=1).tolist())
        q = np.asarray(trajectory.get("q_halt_probs", []), dtype=np.float64)
        answer = np.asarray(
            trajectory.get("geometric_mean_selected_token_probs", []),
            dtype=np.float64,
        )
        if q.shape != (steps,) or answer.shape != (steps,):
            raise ValueError(
                f"trajectory {index} lacks complete q_halt/answer-confidence traces"
            )
        q_rows.append(q.tolist())
        answer_rows.append(answer.tolist())
    if not exact_rows:
        raise ValueError("trajectory artifact is empty")
    return tuple(
        np.asarray(rows, dtype=(bool if name == "exact" else np.float64))
        for name, rows in (
            ("exact", exact_rows),
            ("cell", cell_rows),
            ("q", q_rows),
            ("answer", answer_rows),
        )
    )  # type: ignore[return-value]


def summarize(
    trajectories: list[dict[str, object]],
    *,
    thresholds: tuple[float, ...],
    minimum_exit_step: int,
    minimum_exact_retention: float,
    minimum_compute_saving: float,
    minimum_calibration_auc: float,
) -> dict[str, object]:
    exact, cell_accuracy, q_halt, answer_confidence = _matrix(trajectories)
    count, steps = exact.shape
    if not 1 <= minimum_exit_step < steps:
        raise ValueError("minimum exit step must be inside the denoising horizon")
    final_exact = exact[:, -1]
    any_exact = exact.any(axis=1)
    first_exact = exact.argmax(axis=1) + 1
    first_exact = np.where(any_exact, first_exact, steps)
    stable_exact = np.zeros_like(exact)
    running = np.ones(count, dtype=bool)
    for step in range(steps - 1, -1, -1):
        running &= exact[:, step]
        stable_exact[:, step] = running
    any_stable = stable_exact.any(axis=1)
    first_stable = stable_exact.argmax(axis=1) + 1
    first_stable = np.where(any_stable, first_stable, steps)

    q_policies = [
        _policy_row(
            q_halt,
            exact,
            cell_accuracy,
            threshold=threshold,
            minimum_exit_step=minimum_exit_step,
        )
        for threshold in thresholds
    ]
    answer_policies = [
        _policy_row(
            answer_confidence,
            exact,
            cell_accuracy,
            threshold=threshold,
            minimum_exit_step=minimum_exit_step,
        )
        for threshold in thresholds
    ]

    q_boundary_auc, q_macro_boundary_auc = _boundary_auc_summary(q_halt, exact)
    answer_boundary_auc, answer_macro_boundary_auc = _boundary_auc_summary(
        answer_confidence, exact
    )

    eligible: list[dict[str, object]] = []
    for score_name, auc, policies in (
        ("q_halt", q_macro_boundary_auc, q_policies),
        ("answer_confidence", answer_macro_boundary_auc, answer_policies),
    ):
        for row in policies:
            if (
                auc is not None
                and auc >= minimum_calibration_auc
                and float(row["exact_retention"]) >= minimum_exact_retention
                and float(row["compute_saving_fraction"]) >= minimum_compute_saving
            ):
                eligible.append({"score": score_name, "auc": auc, **row})
    eligible.sort(
        key=lambda row: (
            float(row["exact_fraction"]),
            float(row["compute_saving_fraction"]),
            float(row["auc"]),
        ),
        reverse=True,
    )

    final_correct_steps = first_stable[final_exact]
    return {
        "trajectory_count": count,
        "denoising_steps": steps,
        "minimum_exit_step": minimum_exit_step,
        "terminal": {
            "exact_fraction": float(final_exact.mean()),
            "cell_accuracy": float(cell_accuracy[:, -1].mean()),
        },
        "oracle": {
            "any_step_exact_fraction": float(any_exact.mean()),
            "any_step_but_final_wrong_count": int((any_exact & ~final_exact).sum()),
            "earliest_exact_mean_steps": float(first_exact[any_exact].mean()) if any_exact.any() else None,
            "stable_exact_fraction": float(any_stable.mean()),
            "stable_exact_mean_steps": float(final_correct_steps.mean()) if final_correct_steps.size else None,
            "stable_exact_compute_saving_fraction": (
                float(1.0 - final_correct_steps.mean() / steps)
                if final_correct_steps.size
                else None
            ),
        },
        "calibration": {
            "q_halt_step_exact_auc": q_macro_boundary_auc,
            "answer_confidence_step_exact_auc": answer_macro_boundary_auc,
            "q_halt_boundary_exact_auc": q_boundary_auc,
            "answer_confidence_boundary_exact_auc": answer_boundary_auc,
            "q_halt_valid_boundary_auc_count": sum(
                value is not None for value in q_boundary_auc
            ),
            "answer_confidence_valid_boundary_auc_count": sum(
                value is not None for value in answer_boundary_auc
            ),
            "q_halt_pooled_step_exact_auc": _auc(q_halt, exact),
            "answer_confidence_pooled_step_exact_auc": _auc(
                answer_confidence, exact
            ),
            "q_halt_terminal_exact_auc": _auc(q_halt[:, -1], final_exact),
            "answer_confidence_terminal_exact_auc": _auc(
                answer_confidence[:, -1], final_exact
            ),
        },
        "threshold_policies": {
            "q_halt": q_policies,
            "answer_confidence": answer_policies,
        },
        "promotion_gate": {
            "minimum_exact_retention": minimum_exact_retention,
            "minimum_compute_saving_fraction": minimum_compute_saving,
            "minimum_calibration_auc": minimum_calibration_auc,
            "calibration_auc_definition": "macro mean of within-boundary exact AUCs",
            "promote_step_grpo_halt_arm": bool(eligible),
            "selected_policy": eligible[0] if eligible else None,
            "reason": (
                "support-only early-exit policy preserves exactness and saves compute"
                if eligible
                else "no fixed support-calibrated threshold clears all causal gates"
            ),
        },
    }


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    payload = json.loads(Path(args.trajectories).read_text(encoding="utf-8"))
    trajectories = payload.get("trajectories")
    if payload.get("mode") != "drm" or payload.get("save_mode") != "all":
        raise ValueError("expected complete DRM trajectory artifact")
    if not isinstance(trajectories, list):
        raise ValueError("trajectory payload lacks a trajectory list")
    metrics = summarize(
        trajectories,
        thresholds=args.thresholds,
        minimum_exit_step=args.minimum_exit_step,
        minimum_exact_retention=args.minimum_exact_retention,
        minimum_compute_saving=args.minimum_compute_saving,
        minimum_calibration_auc=args.minimum_calibration_auc,
    )
    output = {
        "schema_version": 1,
        "status": "complete",
        "protocol": "support-only zero-update Step-GRPO halting eligibility diagnostic",
        "source_checkpoint": str(Path(args.source_checkpoint).resolve()),
        "source_checkpoint_sha256": args.source_checkpoint_sha256,
        "data_path": str(Path(args.data_path).resolve()),
        "data_split": "official train support pairs only",
        "query_labels_loaded": False,
        "optimizer_updates": 0,
        "inference_policy_changed": False,
        "paper_mapping": {
            "step_count": "DRM diffusion model calls until candidate exit",
            "answer_confidence": "geometric mean probability of model-emitted ARC-color tokens",
            "correctness": "exact support-grid verifier",
            "candidate_policy_action": "stop or continue after a denoising boundary",
        },
        "metrics": metrics,
    }
    _atomic_json(Path(args.output), output)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
