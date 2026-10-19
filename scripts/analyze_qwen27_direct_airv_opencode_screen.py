#!/usr/bin/env python3
"""Mine early Qwen-27B direct/AIRV artifacts for OpenCode triage signals.

The ARC-2 AIRV pixel scores in this analysis use query labels and are therefore
retrospective diagnostics only.  They must never be used by a competition-time
router.  Label-free agreement features are reported separately.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


DEFAULT_AIRV = Path(
    "/media/jcole75/8T/arc2026-models/qwen38/eval/"
    "qwen38_27b_arc2_holdout30_nested_airv3.items.json"
)
DEFAULT_ARC15_ROOT = Path("/media/jcole75/8T/arc2026-models/qwen38/eval")
MATCHED_RUNS = (
    "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_"
    "seed20260918_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_"
    "seed20260919_20260915_v1",
)
ARC15_SCREENS = (
    "arc15_hard10_qwen38_27b.items.json",
    "arc15_hard10_qwen38_27b_low_budget1536.items.json",
    "arc15_hard10_qwen38_27b_medium_budget8192.items.json",
    "arc15_hard10_qwen38_27b_xhigh_compact_budget16384.items.json",
    "arc15_hard10_qwen38_27b_xhigh_tools_airv4.items.json",
)


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def auc(values: list[float], labels: list[int]) -> float | None:
    pos = [x for x, y in zip(values, labels) if y]
    neg = [x for x, y in zip(values, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def exact_auc_p(values: list[float], labels: list[int]) -> float | None:
    """Exact one-sided permutation p for AUC > 0.5."""
    observed = auc(values, labels)
    positives = sum(labels)
    if observed is None:
        return None
    indices = range(len(labels))
    ge = total = 0
    for chosen in itertools.combinations(indices, positives):
        chosen = set(chosen)
        permuted = [int(i in chosen) for i in indices]
        candidate = auc(values, permuted)
        total += 1
        ge += bool(candidate is not None and candidate >= observed - 1e-12)
    return ge / total


def fisher_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p for [[a,b],[c,d]], greater alternative."""
    row1, col1, total = a + b, a + c, a + b + c + d
    denominator = math.comb(total, row1)
    return sum(
        math.comb(col1, x) * math.comb(total - col1, row1 - x) / denominator
        for x in range(a, min(row1, col1) + 1)
        if 0 <= row1 - x <= total - col1
    )


def first_completion_times(curve_path: Path) -> dict[str, float]:
    first: dict[str, float] = {}
    if not curve_path.exists():
        return first
    for line in curve_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        elapsed = float(row["elapsed_seconds_approx"])
        for task in row.get("task_rows", []):
            if task.get("complete") and task["task_id"] not in first:
                first[task["task_id"]] = elapsed
    return first


def candidate_shape(candidate: Any) -> tuple[int, int] | None:
    if not isinstance(candidate, list) or not candidate:
        return None
    if not all(isinstance(row, list) for row in candidate):
        return None
    widths = {len(row) for row in candidate}
    if len(widths) != 1:
        return None
    return len(candidate), next(iter(widths))


def aggregate_airv(path: Path) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in load(path)["items"]:
        grouped[item["task_id"]].append(item)

    result: dict[str, dict[str, Any]] = {}
    for task_id, items in grouped.items():
        cell_total = sum(int(item["cell_total"]) for item in items)
        vote_shares: list[float] = []
        shape_consensus: list[float] = []
        valid_fractions: list[float] = []
        unique_candidates: list[float] = []
        for item in items:
            voting = item["voting_info"]
            counts = list(voting.get("vote_counts", {}).values())
            vote_shares.append(max(counts) / sum(counts) if counts else 0.0)
            views = item.get("airv_views", [])
            shapes = [candidate_shape(view.get("canonical_att1")) for view in views]
            shapes = [shape for shape in shapes if shape is not None]
            shape_consensus.append(
                max(Counter(shapes).values()) / len(shapes) if shapes else 0.0
            )
            valid = int(voting.get("total_valid_views", 0))
            valid_fractions.append(valid / len(views) if views else 0.0)
            unique_candidates.append(float(voting.get("unique_candidates", 0)))
        result[task_id] = {
            "task_id": task_id,
            "query_count": len(items),
            "oracle_weighted_pixel_accuracy": (
                sum(int(item["cell_correct"]) for item in items) / cell_total
                if cell_total
                else 0.0
            ),
            "oracle_min_query_pixel_accuracy": min(
                float(item["cell_accuracy"]) for item in items
            ),
            "oracle_max_query_pixel_accuracy": max(
                float(item["cell_accuracy"]) for item in items
            ),
            "oracle_direct_task_exact": all(
                bool(item.get("top2_correct")) for item in items
            ),
            "label_free_mean_max_vote_share": statistics.mean(vote_shares),
            "label_free_mean_shape_consensus": statistics.mean(shape_consensus),
            "label_free_mean_valid_view_fraction": statistics.mean(valid_fractions),
            "label_free_negative_mean_unique_candidates": -statistics.mean(
                unique_candidates
            ),
            "airv_seconds": sum(float(item["seconds"]) for item in items),
            "airv_total_tokens": sum(int(item["total_tokens"]) for item in items),
        }
    return result


def matched_arc2(repo: Path, features: dict[str, dict[str, Any]]) -> dict[str, Any]:
    outcomes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sources = []
    for run_id in MATCHED_RUNS:
        root = repo / "eval_out" / run_id
        score_path = root / "HOST_SCORE.json"
        curve_path = root / "score_curve.jsonl"
        score = load(score_path)
        completion = first_completion_times(curve_path)
        sources.append(
            {
                "run_id": run_id,
                "host_score": str(score_path),
                "host_score_sha256": sha256(score_path),
                "score_curve": str(curve_path),
                "score_curve_sha256": sha256(curve_path),
            }
        )
        for task in score["task_rows"]:
            task_id = task["task_id"]
            if task_id not in features:
                continue
            outcomes[task_id].append(
                {
                    "run_id": run_id,
                    "solved": int((task.get("top2_hits") or 0) > 0),
                    "complete": bool(task.get("complete")),
                    "first_complete_seconds": completion.get(task_id),
                }
            )

    rows = []
    for task_id in sorted(outcomes):
        trials = outcomes[task_id]
        if len(trials) != len(MATCHED_RUNS):
            continue
        rows.append(
            {
                **features[task_id],
                "trials": trials,
                "solved_exposures": sum(x["solved"] for x in trials),
                "completed_exposures": sum(x["complete"] for x in trials),
                "solved_either_seed": int(any(x["solved"] for x in trials)),
                "solved_both_seeds": int(all(x["solved"] for x in trials)),
            }
        )

    signal_names = [
        "oracle_weighted_pixel_accuracy",
        "oracle_min_query_pixel_accuracy",
        "oracle_max_query_pixel_accuracy",
        "label_free_mean_max_vote_share",
        "label_free_mean_shape_consensus",
        "label_free_mean_valid_view_fraction",
        "label_free_negative_mean_unique_candidates",
    ]
    association = {}
    labels = [row["solved_either_seed"] for row in rows]
    for name in signal_names:
        values = [float(row[name]) for row in rows]
        association[name] = {
            "auc_for_either_seed_solve": auc(values, labels),
            "exact_one_sided_permutation_p": exact_auc_p(values, labels),
        }

    thresholds = []
    for threshold in (0.0, 0.01, 0.025, 0.05, 0.10, 0.25, 0.50):
        selected = [
            row
            for row in rows
            if row["oracle_weighted_pixel_accuracy"] >= threshold
        ]
        rejected = [row for row in rows if row not in selected]
        selected_successes = sum(row["solved_either_seed"] for row in selected)
        rejected_successes = sum(row["solved_either_seed"] for row in rejected)
        thresholds.append(
            {
                "threshold": threshold,
                "selected_tasks": len(selected),
                "selected_task_ids": [row["task_id"] for row in selected],
                "selected_tasks_solved_either_seed": selected_successes,
                "selected_solved_exposures": sum(
                    row["solved_exposures"] for row in selected
                ),
                "selected_exposures": len(selected) * len(MATCHED_RUNS),
                "selected_completed_exposures": sum(
                    row["completed_exposures"] for row in selected
                ),
                "rejected_tasks": len(rejected),
                "rejected_tasks_solved_either_seed": rejected_successes,
                "rejected_solved_exposures": sum(
                    row["solved_exposures"] for row in rejected
                ),
                "rejected_exposures": len(rejected) * len(MATCHED_RUNS),
                "rejected_completed_exposures": sum(
                    row["completed_exposures"] for row in rejected
                ),
                "task_level_fisher_greater_p": (
                    fisher_greater(
                        selected_successes,
                        len(selected) - selected_successes,
                        rejected_successes,
                        len(rejected) - rejected_successes,
                    )
                    if selected and rejected
                    else None
                ),
            }
        )
    return {
        "sources": sources,
        "task_count": len(rows),
        "rows": rows,
        "association": association,
        "thresholds": thresholds,
    }


def arc15_replication(root: Path) -> dict[str, Any]:
    target_path = root / "arc15_hard10_qwen38_27b_code_harness_native_all10.items.json"
    target = load(target_path)
    labels = {
        item["task_id"]: int(bool(item.get("top2_correct") or item.get("correct")))
        for item in target["items"]
    }
    screens = []
    for filename in ARC15_SCREENS:
        path = root / filename
        artifact = load(path)
        item_by_id = {item["task_id"]: item for item in artifact["items"]}
        task_ids = sorted(set(labels) & set(item_by_id))
        values = [float(item_by_id[task_id]["cell_accuracy"]) for task_id in task_ids]
        ys = [labels[task_id] for task_id in task_ids]
        screens.append(
            {
                "artifact": str(path),
                "sha256": sha256(path),
                "elapsed_seconds": float(artifact["summary"]["elapsed_s"]),
                "seconds_per_task": float(artifact["summary"]["elapsed_s"])
                / len(task_ids),
                "task_count": len(task_ids),
                "target_solves": sum(ys),
                "pixel_auc": auc(values, ys),
                "pixel_auc_exact_one_sided_permutation_p": exact_auc_p(values, ys),
            }
        )
    return {
        "target": str(target_path),
        "target_sha256": sha256(target_path),
        "screens": screens,
    }


def pct(n: int, d: int) -> str:
    return "n/a" if not d else f"{100*n/d:.1f}%"


def render(report: dict[str, Any]) -> str:
    arc2 = report["arc2_matched"]
    t05 = next(x for x in arc2["thresholds"] if x["threshold"] == 0.05)
    lines = [
        "# Qwen-27B direct/AIRV signals for OpenCode task triage",
        "",
        "## Decision",
        "",
        "The historical data contains a real but unconfirmed ranking signal. On the "
        f"{arc2['task_count']}-task overlap with two matched modern OpenCode seeds, "
        "historical query-output pixel accuracy has an AUC of "
        f"{arc2['association']['oracle_weighted_pixel_accuracy']['auc_for_either_seed_solve']:.3f}. "
        "A 5% cutoff selected "
        f"{t05['selected_tasks']} tasks: {t05['selected_solved_exposures']}/"
        f"{t05['selected_exposures']} seed-exposures solved, versus "
        f"{t05['rejected_solved_exposures']}/{t05['rejected_exposures']} below the cutoff. "
        f"Task-level Fisher p={t05['task_level_fisher_greater_p']:.3f}; this is exploratory, "
        "not a validated scheduler.",
        "",
        "The pixel feature is **host-only and illegal at competition time** because it uses "
        "the unknown query answer. It is useful only as a mechanism test. The AIRV agreement "
        "features available without labels did not reproduce a strong signal here. The next "
        "test should use leave-one-training-pair-out direct predictions and score them only "
        "against the known training output, then validate the frozen cutoff on task-disjoint "
        "OpenCode runs while charging screening time.",
        "",
        "## Matched ARC-2 result",
        "",
        "| Signal (higher is predicted easier) | AUC for solve in either seed | Exact one-sided p |",
        "|---|---:|---:|",
    ]
    for name, row in arc2["association"].items():
        lines.append(
            f"| `{name}` | {row['auc_for_either_seed_solve']:.3f} | "
            f"{row['exact_one_sided_permutation_p']:.3f} |"
        )
    lines += [
        "",
        "| Oracle pixel cutoff | Selected tasks | Either-seed solves | Seed-exposure solves | Completed exposures | Rejected exposure solves | Fisher p |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in arc2["thresholds"]:
        lines.append(
            f"| {row['threshold']:.1%} | {row['selected_tasks']} | "
            f"{row['selected_tasks_solved_either_seed']}/{row['selected_tasks']} | "
            f"{row['selected_solved_exposures']}/{row['selected_exposures']} "
            f"({pct(row['selected_solved_exposures'], row['selected_exposures'])}) | "
            f"{row['selected_completed_exposures']}/{row['selected_exposures']} | "
            f"{row['rejected_solved_exposures']}/{row['rejected_exposures']} | "
            f"{row['task_level_fisher_greater_p'] if row['task_level_fisher_greater_p'] is not None else 'n/a'} |"
        )
    lines += [
        "",
        "### Task table",
        "",
        "| Task | Oracle pixel | AIRV vote share | AIRV shape consensus | Solved seeds | Completed seeds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(
        arc2["rows"], key=lambda x: x["oracle_weighted_pixel_accuracy"], reverse=True
    ):
        lines.append(
            f"| `{row['task_id']}` | {row['oracle_weighted_pixel_accuracy']:.3f} | "
            f"{row['label_free_mean_max_vote_share']:.3f} | "
            f"{row['label_free_mean_shape_consensus']:.3f} | "
            f"{row['solved_exposures']}/2 | {row['completed_exposures']}/2 |"
        )
    lines += [
        "",
        "## ARC-1.5 cross-era replication",
        "",
        "This smaller check predicts the later 6/10 native code-harness result from earlier "
        "direct/AIRV pixel scores. It is also exploratory and uses query labels.",
        "",
        "| Historical screen | Seconds/task | Pixel AUC | Exact one-sided p |",
        "|---|---:|---:|---:|",
    ]
    for row in report["arc15_replication"]["screens"]:
        lines.append(
            f"| `{Path(row['artifact']).name}` | {row['seconds_per_task']:.1f} | "
            f"{row['pixel_auc']:.3f} | {row['pixel_auc_exact_one_sided_permutation_p']:.3f} |"
        )
    lines += [
        "",
        "## Recommended prospective test",
        "",
        "1. Build a cheap leave-one-training-pair-out screen: hide one known training output, "
        "ask the 27B model for a direct output from the remaining pairs, and compute pixel and "
        "shape accuracy against the held-out training output.",
        "2. Add zero-label features: agreement across two short samples, predicted-shape "
        "agreement, parse validity, time-to-first-grid, and visible task size/query count.",
        "3. Fit on development tasks only. Freeze the feature transform, cutoff, task ordering, "
        "screen budget, and fallback exploration quota before a task-disjoint confirmation run.",
        "4. Compare full-clock correct outputs/hour against the current multi-test-first policy. "
        "Charge model startup and every screening token. Promote only if the confidence interval "
        "supports a net gain; retain some exploration so low-screen tasks such as `62593bfd` are "
        "not permanently discarded.",
        "",
        "## Provenance and limits",
        "",
        "- The matched ARC-2 comparison uses exactly two frozen one-hour OpenCode runs and 12 "
        "overlapping tasks. Unfinished tasks count as failures for the one-hour scheduling goal.",
        "- Repeated seed exposures are shown descriptively; the Fisher test is task-level.",
        "- The cutoff table is exploratory and was inspected after outcomes. It is not an unbiased "
        "estimate of future performance.",
        "- Full nested AIRV took about six wall-clock hours for 30 tasks at concurrency eight, so "
        "it is far too expensive to serve as the screen itself.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--airv", type=Path, default=DEFAULT_AIRV)
    parser.add_argument("--arc15-root", type=Path, default=DEFAULT_ARC15_ROOT)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("docs/experiments/qwen27_direct_airv_opencode_screen_20260919.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("docs/experiments/qwen27_direct_airv_opencode_screen_20260919.md"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    features = aggregate_airv(args.airv)
    report = {
        "schema": "qwen27-direct-airv-opencode-screen-audit-v1",
        "status": "retrospective_exploratory_not_deployable",
        "query_label_policy": {
            "historical_pixel_features_use_query_labels": True,
            "competition_router_may_use_them": False,
            "recommended_replacement": "leave-one-training-pair-out accuracy plus label-free agreement",
        },
        "airv_source": {"path": str(args.airv), "sha256": sha256(args.airv)},
        "arc2_matched": matched_arc2(repo, features),
        "arc15_replication": arc15_replication(args.arc15_root),
    }
    json_output = args.json_output if args.json_output.is_absolute() else repo / args.json_output
    md_output = (
        args.markdown_output
        if args.markdown_output.is_absolute()
        else repo / args.markdown_output
    )
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    md_output.write_text(render(report))
    print(json.dumps({"json": str(json_output), "markdown": str(md_output)}, indent=2))


if __name__ == "__main__":
    main()
