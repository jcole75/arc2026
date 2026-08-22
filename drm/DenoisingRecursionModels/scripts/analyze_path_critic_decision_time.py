#!/usr/bin/env python3
"""Audit a frozen path critic at the decision time where it would be used.

The calibration trainer reports every retained boundary as an observation.
That is appropriate for state-level AUC, but inference chooses one completed
trajectory per sibling group.  This script reports both quantities without
using ARC query labels or changing the trained head.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from models.drm_rl import PathStateCritic


def binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    scores = scores.detach().to(torch.float64).reshape(-1)
    labels = labels.detach().to(torch.bool).reshape(-1)
    if scores.shape != labels.shape or not torch.isfinite(scores).all():
        raise ValueError("AUC scores and labels must be matching finite vectors")
    positive = scores[labels]
    negative = scores[~labels]
    if not positive.numel() or not negative.numel():
        return None
    comparisons = positive[:, None] - negative[None, :]
    return float(
        (comparisons.gt(0).to(torch.float64) + 0.5 * comparisons.eq(0)).mean()
    )


def decision_metrics(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    group_size: int,
) -> dict[str, float | int | None]:
    scores = scores.detach().to(torch.float64).reshape(-1)
    labels = labels.detach().to(torch.bool).reshape(-1)
    if scores.shape != labels.shape:
        raise ValueError("decision scores and labels must align")
    if group_size <= 1 or scores.numel() % group_size:
        raise ValueError("decision rows must form complete sibling groups")
    grouped_scores = scores.reshape(-1, group_size)
    grouped_labels = labels.reshape(-1, group_size)
    selected = grouped_scores.argmax(dim=1)
    selected_exact = grouped_labels.gather(1, selected[:, None]).squeeze(1)
    oracle = grouped_labels.any(dim=1)
    hits = int((selected_exact & oracle).sum())
    oracle_count = int(oracle.sum())
    return {
        "exact_auc": binary_auc(scores, labels),
        "exact_top1_recall": hits / oracle_count if oracle_count else None,
        "exact_top1_hits": hits,
        "exact_oracle_groups": oracle_count,
        "exact_top1_rate": float(selected_exact.to(torch.float64).mean()),
    }


def score_decision_modes(
    boundary_scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    group_size: int,
) -> dict[str, dict[str, float | int | None]]:
    if boundary_scores.ndim != 2:
        raise ValueError("boundary scores must have shape [boundaries, rows]")
    labels = labels.detach().to(torch.bool).reshape(-1)
    if boundary_scores.shape[1] != labels.numel():
        raise ValueError("one terminal label is required per trajectory row")
    if not torch.isfinite(boundary_scores).all():
        raise ValueError("boundary scores must be finite")

    modes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "pooled_boundary_observations": (
            boundary_scores.reshape(-1),
            labels.repeat(boundary_scores.shape[0]),
        ),
        "terminal_boundary": (boundary_scores[-1], labels),
        "mean_path": (boundary_scores.mean(dim=0), labels),
        "max_path": (boundary_scores.max(dim=0).values, labels),
    }
    centered = boundary_scores - boundary_scores.mean(dim=1, keepdim=True)
    scale = boundary_scores.std(dim=1, keepdim=True, correction=0).clamp_min(1e-9)
    modes["mean_boundary_z"] = ((centered / scale).mean(dim=0), labels)
    for index, scores in enumerate(boundary_scores):
        modes[f"boundary_{index}"] = (scores, labels)
    return {
        name: decision_metrics(scores, mode_labels, group_size=group_size)
        for name, (scores, mode_labels) in modes.items()
    }


def analyze(
    buffer_path: Path,
    checkpoint_path: Path,
    *,
    group_size: int,
) -> dict[str, object]:
    buffer = torch.load(buffer_path, map_location="cpu", weights_only=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required_buffer = {"features", "exact"}
    required_checkpoint = {"input_dim", "hidden_dim", "exact_critic", "critic"}
    if not required_buffer <= set(buffer):
        raise ValueError("held-out buffer is missing path-critic tensors")
    if not required_checkpoint <= set(checkpoint):
        raise ValueError("critic checkpoint is missing trained head state")

    features = buffer["features"].detach().to(torch.float32)
    labels = buffer["exact"].detach().to(torch.bool)
    input_dim = int(checkpoint["input_dim"])
    hidden_dim = int(checkpoint["hidden_dim"])
    if features.ndim != 3 or features.shape[-1] != input_dim:
        raise ValueError("held-out features do not match critic checkpoint")
    feature_hidden = input_dim - 9
    if feature_hidden <= 0:
        raise ValueError("path-critic feature schema requires nine scalars")

    def head_scores(key: str) -> torch.Tensor:
        head = PathStateCritic(input_dim, hidden_dim=hidden_dim)
        head.load_state_dict(checkpoint[key], strict=True)
        head.eval()
        with torch.no_grad():
            return head(features).to(torch.float64)

    scorers = {
        "exact_critic": head_scores("exact_critic"),
        "reward_critic": head_scores("critic"),
        "confidence_mean": features[..., feature_hidden + 2],
        "negative_entropy_mean": -features[..., feature_hidden + 4],
        "stability": features[..., feature_hidden + 6],
        "agreement": features[..., feature_hidden + 7],
    }
    return {
        "protocol": {
            "analysis": "post-hoc path-critic decision-time audit",
            "buffer": str(buffer_path.resolve()),
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_step": checkpoint.get("step"),
            "group_size": group_size,
            "boundaries": int(features.shape[0]),
            "trajectory_rows": int(features.shape[1]),
            "query_labels_loaded": False,
            "promotion_allowed": False,
        },
        "scorers": {
            name: score_decision_modes(scores, labels, group_size=group_size)
            for name, scores in scorers.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=4)
    args = parser.parse_args()
    report = analyze(args.buffer, args.checkpoint, group_size=args.group_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
