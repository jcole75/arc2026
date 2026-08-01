#!/usr/bin/env python3
"""Produce immutable AAR overlap, selector-gap, and promotion reports.

This intentionally uses labels only after candidates are generated.  Vote and
mean-Q rankings remain deployable diagnostics; the oracle is availability-only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any


PASS_KS = (1, 2, 32)


def _metrics(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload["metrics"]
    return {
        "pass@1": float(values["ARC/pass@1"]),
        "pass@2": float(values["ARC/pass@2"]),
        "pass@32": float(values["ARC/pass@32"]),
        "accuracy": float(values["all"]["accuracy"]),
        "lm_loss": float(values["all"]["lm_loss"]),
    }


def _correct_sets(path: Path) -> dict[str, dict[str, set[str]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query in payload["queries"]:
        by_task[str(query["task_name"])].append(query)

    result = {"vote": set(), "q": set(), "oracle": set()}
    for task, queries in by_task.items():
        vote_ok = q_ok = oracle_ok = True
        for query in queries:
            candidates = query["ranked_candidates"]
            vote_rank = next(
                (item["rank"] for item in candidates if item["is_correct"]), None
            )
            q_ranked = sorted(
                candidates,
                key=lambda item: (
                    float(item.get("mean_score", 0.0)),
                    float(item.get("vote_count", 0.0)),
                    str(item["prediction_hash"]),
                ),
                reverse=True,
            )
            q_rank = next(
                (index for index, item in enumerate(q_ranked, 1) if item["is_correct"]),
                None,
            )
            oracle = any(item["is_correct"] for item in candidates)
            oracle_ok &= oracle
            for k in PASS_KS:
                if vote_rank is None or int(vote_rank) > k:
                    result[f"_vote_fail_{k}"] = result.get(f"_vote_fail_{k}", set()) | {task}
                if q_rank is None or int(q_rank) > k:
                    result[f"_q_fail_{k}"] = result.get(f"_q_fail_{k}", set()) | {task}
            vote_ok &= vote_rank is not None
            q_ok &= q_rank is not None
        if oracle_ok:
            result["oracle"].add(task)
        # Record rank-cutoff task sets after all queries have been considered.
        for k in PASS_KS:
            if task not in result.get(f"_vote_fail_{k}", set()):
                result.setdefault(f"vote@{k}", set()).add(task)
            if task not in result.get(f"_q_fail_{k}", set()):
                result.setdefault(f"q@{k}", set()).add(task)
    return result


def _entry(spec: str) -> tuple[str, str, Path, Path]:
    arm, view, metrics, diagnostics = spec.split("=", 3)
    return arm, view, Path(metrics), Path(diagnostics)


def summarize(entries: list[str], task_count: int) -> dict[str, Any]:
    rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for spec in entries:
        arm, view, metrics, diagnostics = _entry(spec)
        correct = _correct_sets(diagnostics)
        oracle = correct["oracle"]
        views = {
            policy: {
                f"pass@{k}": len(correct.get(f"{policy}@{k}", set())) / task_count
                for k in PASS_KS
            }
            for policy in ("vote", "q")
        }
        views["oracle"] = {f"pass@{k}": len(oracle) / task_count for k in PASS_KS}
        rows[arm][view] = {
            "metrics": _metrics(metrics),
            "candidate_tasks": {
                "vote": {str(k): sorted(v) for k, v in correct.items() if k.startswith("vote@")},
                "q": {str(k): sorted(v) for k, v in correct.items() if k.startswith("q@")},
                "oracle": sorted(oracle),
            },
            "candidate_pass_metrics": views,
            "selector_to_oracle_gap_pass32": (
                views["oracle"]["pass@32"] - views["vote"]["pass@32"]
            ),
        }
    return {"schema_version": 1, "task_count": task_count, "arms": rows}


def add_gates(payload: dict[str, Any], *, wall_match: dict[str, bool]) -> None:
    control = payload["arms"]["shared_edit"]
    denominator = payload["task_count"]
    threshold = 2 / denominator
    gates: dict[str, Any] = {}
    overlaps: dict[str, Any] = {}
    for arm, views in payload["arms"].items():
        if arm == "shared_edit":
            continue
        overlaps[arm] = {}
        for view in ("live", "ema"):
            candidate = set(views[view]["candidate_tasks"]["oracle"])
            baseline = set(control[view]["candidate_tasks"]["oracle"])
            overlaps[arm][view] = {
                "shared_correct_tasks": sorted(candidate & baseline),
                "candidate_only_correct_tasks": sorted(candidate - baseline),
                "control_only_correct_tasks": sorted(baseline - candidate),
            }
        pass_nonregression = all(
            views[view]["metrics"][metric] >= control[view]["metrics"][metric]
            for view in ("live", "ema")
            for metric in ("pass@1", "pass@2")
        )
        live = views["live"]["metrics"]
        reference = control["live"]["metrics"]
        gain_checks = {
            f"pass_sum_gain_at_least_2_of_{denominator}": (
                live["pass@1"] + live["pass@2"] + live["pass@32"]
                >= reference["pass@1"] + reference["pass@2"] + reference["pass@32"] + threshold
            ),
            "accuracy_gain_at_least_0_005": live["accuracy"] >= reference["accuracy"] + 0.005,
            "loss_reduction_at_least_0_05": live["lm_loss"] <= reference["lm_loss"] - 0.05,
        }
        novel_oracle = sorted(
            set(views["live"]["candidate_tasks"]["oracle"])
            - set(control["live"]["candidate_tasks"]["oracle"])
        )
        gate = {
            "no_live_or_ema_pass1_pass2_regression": pass_nonregression,
            "gain_checks": gain_checks,
            "two_or_more_gain_checks": sum(gain_checks.values()) >= 2,
            "novel_live_oracle_pass32_tasks": novel_oracle,
            "has_novel_live_oracle_pass32_task": bool(novel_oracle),
            "step_time_within_3pct_or_control_wall_matched": wall_match.get(arm, False),
        }
        gate["promoted"] = all(
            (
                gate["no_live_or_ema_pass1_pass2_regression"],
                gate["two_or_more_gain_checks"],
                gate["has_novel_live_oracle_pass32_task"],
                gate["step_time_within_3pct_or_control_wall_matched"],
            )
        )
        gates[arm] = gate
    payload["promotion_gate"] = {
        "pass_sum_gain_equivalent_tasks": 2,
        "pass_sum_denominator_tasks": denominator,
        "live_gain_metrics": True,
        "live_and_ema_pass_nonregression": True,
        "arms": gates,
        "promoted_arms": [
            arm for arm in ("aar", "innovation_assistant") if gates.get(arm, {}).get("promoted")
        ],
    }
    payload["correct_answer_overlap_vs_shared_edit"] = overlaps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", action="append", required=True, metavar="ARM=VIEW=METRICS=DIAGNOSTICS")
    parser.add_argument("--task-count", type=int, default=24)
    parser.add_argument("--wall-match", action="append", default=[], metavar="ARM=0|1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    wall_match = {}
    for item in args.wall_match:
        arm, value = item.split("=", 1)
        wall_match[arm] = value == "1"
    payload = summarize(args.entry, args.task_count)
    add_gates(payload, wall_match=wall_match)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output.exists() and args.output.read_text(encoding="utf-8") != text:
        raise SystemExit(f"immutable AAR summary mismatch: {args.output}")
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps(payload["promotion_gate"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
