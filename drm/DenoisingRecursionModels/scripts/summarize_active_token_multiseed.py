#!/usr/bin/env python3
"""Aggregate independently summarized active-token experiments across seeds."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = ("lm_loss", "cell_accuracy", "pass@1", "pass@2", "pass@32")
ARMS = ("dense", "option_loop", "active_token")


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = probability * (len(ordered) - 1)
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def hierarchical_bootstrap(
    task_deltas_by_seed: list[list[float]], samples: int, seed: int
) -> dict[str, Any]:
    """Resample seeds, then tasks within each sampled seed."""
    if not task_deltas_by_seed or any(not values for values in task_deltas_by_seed):
        raise ValueError("each seed must contain at least one paired task delta")
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(samples):
        sampled_seed_means = []
        for _ in task_deltas_by_seed:
            values = rng.choice(task_deltas_by_seed)
            sampled_seed_means.append(mean(rng.choice(values) for _ in values))
        draws.append(mean(sampled_seed_means))
    return {
        "samples": samples,
        "seed": seed,
        "mean_delta": mean(mean(values) for values in task_deltas_by_seed),
        "95_interval": [_quantile(draws, 0.025), _quantile(draws, 0.975)],
        "probability_positive": sum(value > 0 for value in draws) / len(draws),
    }


def aggregate(roots: list[Path], bootstrap_samples: int, bootstrap_seed: int) -> dict[str, Any]:
    runs = []
    task_deltas_by_seed: list[list[float]] = []
    for root in roots:
        summary_path = root / "experiment_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        comparisons = [
            row
            for row in summary["primary_comparisons"]
            if row["contrast"] == "active_token-option_loop"
        ]
        if len(comparisons) != 1:
            raise ValueError(f"expected one primary comparison in {summary_path}")
        comparison = comparisons[0]
        evaluations = {
            row["arm"]: row
            for row in summary["evaluations"]
            if row.get("kind") == "evaluation" and row.get("stage") == "pilot"
        }
        if set(evaluations) != set(ARMS):
            raise ValueError(f"missing primary arm evaluation in {summary_path}")
        task_deltas = list(comparison["task_level"]["lm_loss"]["by_task"].values())
        task_deltas_by_seed.append(task_deltas)
        runs.append(
            {
                "seed": comparison["seed"],
                "root": str(root.resolve()),
                "fingerprint": summary["experiment_fingerprint"],
                "arms": {
                    arm: {metric: evaluations[arm][metric] for metric in METRICS}
                    for arm in ARMS
                },
                "active_minus_option": {
                    metric: comparison[f"{metric}_delta"] for metric in METRICS
                },
                "task_lm_bootstrap": comparison["task_level"]["lm_loss"],
            }
        )

    arm_means = {
        arm: {metric: mean(run["arms"][arm][metric] for run in runs) for metric in METRICS}
        for arm in ARMS
    }
    deltas = {
        metric: [run["active_minus_option"][metric] for run in runs] for metric in METRICS
    }
    return {
        "format_version": 1,
        "seeds": [run["seed"] for run in runs],
        "runs": runs,
        "arm_means": arm_means,
        "active_minus_option": {
            "mean_deltas": {metric: mean(values) for metric, values in deltas.items()},
            "favorable_seed_counts": {
                "lm_loss": sum(value < 0 for value in deltas["lm_loss"]),
                "cell_accuracy": sum(value > 0 for value in deltas["cell_accuracy"]),
                "pass@32": sum(value > 0 for value in deltas["pass@32"]),
            },
            "hierarchical_task_lm_bootstrap": hierarchical_bootstrap(
                task_deltas_by_seed, bootstrap_samples, bootstrap_seed
            ),
        },
        "registered_replication_gate": {
            "required_favorable_seeds": 2,
            "observed_favorable_lm_loss_seeds": sum(value < 0 for value in deltas["lm_loss"]),
            "passed": sum(value < 0 for value in deltas["lm_loss"]) >= 2,
            "decision": "stop current configuration" if sum(value < 0 for value in deltas["lm_loss"]) < 2 else "eligible for promotion review",
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Active-token router multi-seed summary",
        "",
        "Positive deltas favor the active-token arm except for LM loss, where negative is favorable.",
        "",
        "| Seed | LM loss delta | Cell accuracy delta | pass@1 | pass@2 | pass@32 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for run in summary["runs"]:
        delta = run["active_minus_option"]
        lines.append(
            f"| {run['seed']} | {delta['lm_loss']:+.6f} | {delta['cell_accuracy']:+.6f} | "
            f"{delta['pass@1']:+.3f} | {delta['pass@2']:+.3f} | {delta['pass@32']:+.3f} |"
        )
    delta = summary["active_minus_option"]["mean_deltas"]
    boot = summary["active_minus_option"]["hierarchical_task_lm_bootstrap"]
    gate = summary["registered_replication_gate"]
    lines.extend(
        [
            f"| **Mean** | **{delta['lm_loss']:+.6f}** | **{delta['cell_accuracy']:+.6f}** | "
            f"**{delta['pass@1']:+.3f}** | **{delta['pass@2']:+.3f}** | **{delta['pass@32']:+.3f}** |",
            "",
            f"Hierarchical seed/task bootstrap for LM-loss delta: {boot['mean_delta']:+.6f}, "
            f"95% interval [{boot['95_interval'][0]:+.6f}, {boot['95_interval'][1]:+.6f}], "
            f"P(delta > 0) = {boot['probability_positive']:.3f}.",
            "",
            f"Registered replication gate: **{'PASS' if gate['passed'] else 'FAIL'}** "
            f"({gate['observed_favorable_lm_loss_seeds']}/{gate['required_favorable_seeds']} favorable seeds); "
            f"decision: **{gate['decision']}**.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260809)
    args = parser.parse_args()
    summary = aggregate(args.roots, args.bootstrap_samples, args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    markdown_path = args.output.with_suffix(".md")
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({"json": str(args.output), "markdown": str(markdown_path), "gate": summary["registered_replication_gate"]}, indent=2))


if __name__ == "__main__":
    main()
