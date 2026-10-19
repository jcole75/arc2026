#!/usr/bin/env python3
"""Dense, verifier-derived reward for ARC OpenCode harness trajectories."""

from __future__ import annotations

import math
import re
from typing import Any


PAIR_LINE = re.compile(r"^training pair (\d+): (.+)$", re.MULTILINE)
ACCURACY = re.compile(r"\baccuracy=([0-9]+(?:\.[0-9]+)?)")
MATCHED = re.compile(r"\bmatched=(\d+)/(\d+)")


def training_metrics(record: dict[str, Any], total_pairs: int) -> dict[str, Any]:
    """Legacy historical display only; new updates use host prediction receipts.

    A failed verifier reports only failing pairs. Pairs absent from that report
    passed exactly, so they retain accuracy 1. Shape/runtime failures receive 0.
    """
    if type(total_pairs) is not int or total_pairs <= 0:
        raise ValueError("total_pairs must be a positive integer")
    source_written = record.get("source_written") is True
    failed_indices = set()
    if not source_written:
        accuracies = [0.0] * total_pairs
    elif record.get("training_ok_final") is True:
        accuracies = [1.0] * total_pairs
    else:
        accuracies = [1.0] * total_pairs
        failures = 0
        for match in PAIR_LINE.finditer(str(record.get("error") or "")):
            index = int(match.group(1))
            if not 0 <= index < total_pairs:
                raise ValueError(f"verifier reported out-of-range pair {index}")
            if index in failed_indices:
                raise ValueError(f"verifier reported duplicate pair {index}")
            failed_indices.add(index)
            failures += 1
            detail = match.group(2)
            if not detail.startswith("MISMATCH "):
                # Exception text is solver-controlled. An exception containing
                # e.g. "accuracy=0.99" is still a runtime failure, not a receipt.
                accuracies[index] = 0.0
                continue
            counts = MATCHED.search(detail)
            parsed = ACCURACY.search(detail)
            if counts:
                matched, total = map(int, counts.groups())
                if total <= 0 or not 0 <= matched < total:
                    raise ValueError("invalid mismatch pixel counts")
                # Use the integer receipt, not its four-decimal display value.
                accuracies[index] = matched / total
                if parsed and abs(float(parsed.group(1)) - accuracies[index]) > 0.000051:
                    raise ValueError("verifier accuracy disagrees with pixel counts")
            elif parsed:
                value = float(parsed.group(1))
                if not math.isfinite(value) or not 0 <= value < 1:
                    raise ValueError("invalid mismatch accuracy")
                accuracies[index] = value
            else:
                accuracies[index] = 0.0
        if failures == 0:
            # Fail closed when an unsuccessful record has no parseable verifier receipt.
            accuracies = [0.0] * total_pairs
    exact_pairs = sum(value == 1.0 and i not in failed_indices for i, value in enumerate(accuracies))
    return {
        "source_written": source_written,
        "training_perfect": exact_pairs == total_pairs,
        "exact_pairs": exact_pairs,
        "total_pairs": total_pairs,
        "exact_pair_fraction": exact_pairs / total_pairs,
        "minimum_pair_accuracy": min(accuracies),
        "mean_pair_accuracy": sum(accuracies) / total_pairs,
        "pair_accuracies": accuracies,
    }


def task_training_metrics(records: list[dict], task_id: str, task: dict,
                          selected: list[dict], *, verified_metrics=None) -> dict[str, Any]:
    """Validate all query receipts, then count the shared training verifier once.

    The grouped harness emits one row per test input, even though there is only
    one solver and one training verification. Missing/duplicate query rows or
    inconsistent shared receipts are infrastructure errors, not zero rewards.
    """
    count = len(task["test"])
    if count <= 0 or len(records) != count or len(selected) != count:
        raise ValueError("task/query receipt cardinality mismatch")
    indices = [row.get("test_index") for row in records]
    if any(type(index) is not int for index in indices) or set(indices) != set(range(count)):
        raise ValueError("missing or duplicate test-index receipt")
    if any(row.get("task_id") != task_id for row in records):
        raise ValueError("foreign task receipt")
    if verified_metrics is not None:
        if (verified_metrics.get('reward_receipt_version') != 'host_predictions_v1'
                or verified_metrics.get('total_pairs') != len(task['train'])):
            raise ValueError('complete independent host training receipt required')
        if any(row.get('source_written') is not verified_metrics['source_written'] for row in records):
            raise ValueError('source-written receipts disagree')
        metrics = [verified_metrics for _ in records]
    else:
        metrics = [training_metrics(row, len(task["train"])) for row in records]
    if any(value != metrics[0] for value in metrics[1:]):
        raise ValueError("shared training verifier receipts disagree")
    sources = [row.get("solver_source_final") for row in records]
    if any(value != sources[0] for value in sources[1:]):
        raise ValueError("shared solver sources disagree")
    return metrics[0]


def harness_reward(
    *,
    query_exact_fraction: float,
    generated_tokens: int,
    metrics: dict[str, Any],
) -> float:
    """Reward query generalization first, then dense training-verifier progress."""
    query = float(query_exact_fraction)
    if not 0.0 <= query <= 1.0:
        raise ValueError("query_exact_fraction must be in [0, 1]")
    if type(generated_tokens) is not int or generated_tokens < 0:
        raise ValueError("generated_tokens must be a nonnegative integer")
    for name in ("exact_pair_fraction", "minimum_pair_accuracy", "mean_pair_accuracy"):
        value = float(metrics[name])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    reward = (
        2.00 * query
        + 0.75 * float(metrics["training_perfect"])
        + 0.50 * float(metrics["exact_pair_fraction"])
        + 0.25 * float(metrics["minimum_pair_accuracy"])
        + 0.25 * float(metrics["mean_pair_accuracy"])
        + 0.05 * float(metrics["source_written"])
        - 0.10 * generated_tokens / 32768.0
    )
    return float(reward)


REWARD_V2 = 'host_verified_outputs_v2'


def verified_reward(*, query_exact_fraction, query_count, generated_tokens, metrics):
    """Exact output credit dominates shaping; only solves pay a bounded cost.

    Separate components make length-only unsuccessful groups identifiable. This
    is a new experimental reward; historical v1 results keep their old meaning.
    """
    if type(query_count) is not int or query_count <= 0:
        raise ValueError('positive query count required')
    # Reuse scalar sanity checks, without inheriting the legacy formula.
    harness_reward(query_exact_fraction=query_exact_fraction, generated_tokens=generated_tokens, metrics=metrics)
    hits = float(query_exact_fraction) * query_count
    if abs(hits - round(hits)) > 1e-8:
        raise ValueError('exact query fraction must correspond to integer output hits')
    quality = (2.0 * hits + .50 * float(metrics['training_perfect'])
               + .25 * metrics['exact_pair_fraction']
               + .10 * metrics['minimum_pair_accuracy'] + .10 * metrics['mean_pair_accuracy'])
    cost = .05 * hits * min(generated_tokens / 32768.0, 1.0)
    return {'version': REWARD_V2, 'correct_outputs': int(round(hits)),
            'quality': quality, 'bounded_success_token_cost': cost, 'reward': quality - cost}


def has_learning_signal(episodes):
    valid = [episode for episode in episodes if episode.get('valid')]
    if len(valid) < 2:
        return False
    components = [episode['reward_components'] for episode in valid]
    quality = [row['quality'] for row in components]
    rewards = [row['reward'] for row in components]
    # Never teach a shorter failed trace purely because it used fewer tokens.
    return (max(rewards) - min(rewards) >= .02 and
            (max(quality) - min(quality) >= .02 or any(row['correct_outputs'] for row in components)))
