#!/usr/bin/env python3
"""Compare the frozen one-pair LOO direct-code screen with two OpenCode seeds."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any


RUNS = (
    "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1",
)


def auc(values: list[float], labels: list[int]) -> float | None:
    pos = [value for value, label in zip(values, labels) if label]
    neg = [value for value, label in zip(values, labels) if not label]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (
        len(pos) * len(neg)
    )


def permutation_p(values: list[float], labels: list[int]) -> float | None:
    observed = auc(values, labels)
    if observed is None:
        return None
    # Every current promotion feature is binary.  Conditional on the number
    # of selected tasks and positives, the exact one-sided permutation test
    # is the corresponding hypergeometric (Fisher) tail.  Computing that tail
    # directly avoids enumerating C(30, 10) assignments five times.
    if set(values) <= {0.0, 1.0}:
        a = sum(int(value == 1.0 and label) for value, label in zip(values, labels))
        b = sum(int(value == 1.0 and not label) for value, label in zip(values, labels))
        c = sum(int(value == 0.0 and label) for value, label in zip(values, labels))
        d = sum(int(value == 0.0 and not label) for value, label in zip(values, labels))
        return fisher_greater(a, b, c, d)
    # Exact conditional rank-sum distribution.  Midranks multiplied by two
    # are integers, including ties.  Items remain distinct in the dynamic
    # program, matching permutation of the fixed number of positive labels.
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks2 = [0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        # One-based ranks start+1 through end; twice their mean is start+1+end.
        rank2 = start + 1 + end
        for index in order[start:end]:
            ranks2[index] = rank2
        start = end
    count = sum(labels)
    observed_sum = sum(rank for rank, label in zip(ranks2, labels) if label)
    distributions: list[dict[int, int]] = [dict() for _ in range(count + 1)]
    distributions[0][0] = 1
    seen = 0
    for rank in ranks2:
        seen += 1
        for selected in range(min(seen, count), 0, -1):
            for subtotal, ways in tuple(distributions[selected - 1].items()):
                total_rank = subtotal + rank
                distributions[selected][total_rank] = (
                    distributions[selected].get(total_rank, 0) + ways
                )
    greater_equal = sum(
        ways for rank_sum, ways in distributions[count].items()
        if rank_sum >= observed_sum
    )
    return greater_equal / math.comb(len(labels), count)


def fisher_greater(a: int, b: int, c: int, d: int) -> float:
    row, col, total = a + b, a + c, a + b + c + d
    denominator = math.comb(total, row)
    return sum(
        math.comb(col, x) * math.comb(total - col, row - x) / denominator
        for x in range(a, min(row, col) + 1)
        if 0 <= row - x <= total - col
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    screen = json.loads(args.screen.read_text())
    outcomes: dict[str, list[int]] = {}
    for run_id in RUNS:
        score = json.loads((repo / "eval_out" / run_id / "HOST_SCORE.json").read_text())
        for row in score["task_rows"]:
            outcomes.setdefault(row["task_id"], []).append(
                int((row.get("top2_hits") or 0) > 0)
            )
    rows = []
    for attempt in json.loads("[" + ",".join((args.screen.parent / "scored_attempts.jsonl").read_text().splitlines()) + "]"):
        task_id = attempt["task_id"]
        verification = attempt["normalized"]["verification"]
        visible_pixel = [
            float(value)
            for value in (verification.get("train_pair_pixel_accuracy") or [])
        ]
        heldout_pixel = [
            float(value)
            for value in (verification.get("test_query_pixel_accuracy") or [])
        ]
        usage = attempt.get("usage") or {}
        heldout_pass = bool(verification["test_query_exact"][0])
        visible_pass = bool(verification["demo_exact"])
        visible_pair_exact = verification.get("train_pair_exact") or []
        rows.append(
            {
                "task_id": task_id,
                "syntax_ok": bool(verification["syntax_ok"]),
                "contract_ok": bool(verification["contract_ok"]),
                "execution_ok": bool(verification["execution_ok"]),
                "visible_training_pass": visible_pass,
                "any_visible_training_pair_pass": bool(any(visible_pair_exact)),
                "visible_training_pair_pass_count": int(sum(visible_pair_exact)),
                "heldout_training_pass": heldout_pass,
                "all_training_pass": visible_pass and heldout_pass,
                "visible_training_pixel_accuracy_mean": (
                    statistics.mean(visible_pixel) if visible_pixel else 0.0
                ),
                "visible_training_pixel_accuracy_min": min(visible_pixel, default=0.0),
                "visible_training_pixel_accuracy_max": max(visible_pixel, default=0.0),
                "visible_training_pixel_accuracy_range": (
                    max(visible_pixel) - min(visible_pixel) if visible_pixel else 0.0
                ),
                "visible_training_nonzero_pair_fraction": (
                    sum(value > 0.0 for value in visible_pixel) / len(visible_pixel)
                    if visible_pixel else 0.0
                ),
                "heldout_training_pixel_accuracy": heldout_pixel[0] if heldout_pixel else 0.0,
                "request_seconds": float(attempt["request_seconds"]),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
                "code_chars": int(verification.get("code_chars") or 0),
                "hit_token_limit": int(attempt.get("finish_reason") == "length"),
                "request_attempts": int(attempt.get("request_attempts") or 1),
                "opencode_seed_solves": outcomes.get(task_id, []),
                "opencode_solved_either_seed": int(any(outcomes.get(task_id, []))),
            }
        )
    labels = [row["opencode_solved_either_seed"] for row in rows]
    associations = {}
    for feature in (
        "syntax_ok",
        "contract_ok",
        "execution_ok",
        "visible_training_pass",
        "any_visible_training_pair_pass",
        "heldout_training_pass",
        "all_training_pass",
        "visible_training_pixel_accuracy_mean",
        "visible_training_pixel_accuracy_min",
        "visible_training_pixel_accuracy_max",
        "visible_training_pixel_accuracy_range",
        "visible_training_nonzero_pair_fraction",
        "heldout_training_pixel_accuracy",
        "request_seconds",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "code_chars",
        "hit_token_limit",
        "request_attempts",
    ):
        values = [float(row[feature]) for row in rows]
        associations[feature] = {
            "auc": auc(values, labels),
            "exact_one_sided_permutation_p": permutation_p(values, labels),
        }
    gates = {}
    gate_predicates = {
        "heldout_training_pass": lambda row: bool(row["heldout_training_pass"]),
        "any_visible_training_pair_pass": (
            lambda row: bool(row["any_visible_training_pair_pass"])
        ),
        "all_training_pass": lambda row: bool(row["all_training_pass"]),
        "heldout_training_pixel_accuracy_gt_zero": (
            lambda row: float(row["heldout_training_pixel_accuracy"]) > 0.0
        ),
        "visible_training_pixel_accuracy_mean_gt_zero": (
            lambda row: float(row["visible_training_pixel_accuracy_mean"]) > 0.0
        ),
    }
    for feature, predicate in gate_predicates.items():
        selected = [row for row in rows if predicate(row)]
        rejected = [row for row in rows if not predicate(row)]
        a = sum(row["opencode_solved_either_seed"] for row in selected)
        c = sum(row["opencode_solved_either_seed"] for row in rejected)
        gates[feature] = {
            "selected_tasks": len(selected),
            "selected_either_seed_solves": a,
            "rejected_tasks": len(rejected),
            "rejected_either_seed_solves": c,
            "task_level_fisher_greater_p": (
                fisher_greater(a, len(selected) - a, c, len(rejected) - c)
                if selected and rejected
                else None
            ),
        }
    result = {
        "schema": "qwen27-loo-code-screen-open-code-association-v1",
        "status": "retrospective_development_gate",
        "task_count": len(rows),
        "screen_wall_seconds": float(screen["generation"]["wall_seconds"]),
        "screen_completion_tokens": int(screen["generation"]["completion_tokens"]),
        "matched_opencode_runs": list(RUNS),
        "associations": associations,
        "gates": gates,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    lines = [
        "# One-pair LOO direct-code screen result",
        "",
        f"Screened {len(rows)} tasks in {result['screen_wall_seconds']:.1f}s with "
        f"{result['screen_completion_tokens']:,} completion tokens.",
        "",
        "| Feature | AUC for OpenCode solve in either seed | Exact one-sided p |",
        "|---|---:|---:|",
    ]
    for feature, association in associations.items():
        auc_text = "n/a" if association["auc"] is None else f"{association['auc']:.3f}"
        p_text = (
            "n/a"
            if association["exact_one_sided_permutation_p"] is None
            else f"{association['exact_one_sided_permutation_p']:.3f}"
        )
        lines.append(f"| `{feature}` | {auc_text} | {p_text} |")
    lines += ["", "| Gate | Selected solves/tasks | Rejected solves/tasks | Fisher p |", "|---|---:|---:|---:|"]
    for feature, gate in gates.items():
        p_text = "n/a" if gate["task_level_fisher_greater_p"] is None else f"{gate['task_level_fisher_greater_p']:.3f}"
        lines.append(
            f"| `{feature}` | {gate['selected_either_seed_solves']}/{gate['selected_tasks']} | "
            f"{gate['rejected_either_seed_solves']}/{gate['rejected_tasks']} | {p_text} |"
        )
    lines += [
        "",
        "This is a development association test. A promotion policy must be frozen and "
        "confirmed on task-disjoint data with screen time charged to the full clock.",
        "",
    ]
    args.markdown.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
