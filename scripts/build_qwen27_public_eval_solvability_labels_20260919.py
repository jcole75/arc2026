#!/usr/bin/env python3
"""Build host-only task-solvability labels from fresh Qwen-27B ARC2 runs.

The output is an offline research table for fitting and evaluating admission
signals.  Query outcomes never flow back into prompts or runtime routing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import qwen38_gh200_dashboard_current as dashboard


ROOT = Path(__file__).resolve().parents[1]
CHALLENGES = ROOT / "data/arc-agi-2_evaluation_challenges.json"
OUTPUT = ROOT / "docs/experiments/qwen27_public_eval_solvability_labels_20260919.json"
FAST_SECONDS = 1200.0


def sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def main() -> int:
    challenges = json.loads(CHALLENGES.read_text())
    public_ids = set(challenges)
    state = dashboard.snapshot()
    runs: list[dict] = []
    task_runs: dict[str, list[dict]] = {task_id: [] for task_id in public_ids}

    for arm in state.get("arms") or []:
        rows = arm.get("rows") or []
        row_ids = {row.get("task_id") for row in rows if row.get("task_id")}
        if not row_ids or not row_ids <= public_ids:
            continue
        if not arm.get("score_sealed") or not arm.get("score_consistent"):
            continue
        if arm.get("starts_without_prior_predictions") is not True:
            continue
        if arm.get("postrun_extension"):
            continue
        if arm.get("top2_hits") is None:
            continue
        run_id = str(arm.get("run_id") or "")
        if not run_id or not run_id.startswith("opencode_"):
            continue
        run_root = ROOT / "eval_out" / run_id
        run = {
            "run_id": run_id,
            "title": arm.get("title"),
            "panel_sha256": arm.get("panel_sha256"),
            "seed": arm.get("seed"),
            "task_count": len(row_ids),
            "query_count": arm.get("query_count"),
            "complete_tasks": arm.get("complete_tasks"),
            "top2_hits": arm.get("top2_hits"),
            "official_top2_points": arm.get("official_top2_points"),
            "elapsed_seconds": arm.get("elapsed_seconds"),
            "host_score_sha256": sha(run_root / "HOST_SCORE.json"),
            "records_sha256": sha(run_root / "text/pilot/records.json"),
        }
        runs.append(run)
        for row in rows:
            task_id = row.get("task_id")
            if task_id not in task_runs:
                continue
            query_count = int(row.get("query_count") or len(challenges[task_id]["test"]))
            hits = int(row.get("top2_hits") or 0)
            seconds = row.get("seconds")
            task_runs[task_id].append({
                "run_id": run_id,
                "complete": bool(row.get("complete")),
                "query_count": query_count,
                "top2_hits": hits,
                "exact_solve": bool(row.get("complete") and hits == query_count),
                "seconds": seconds,
            })

    tasks = []
    for task_id in sorted(public_ids):
        exposures = task_runs[task_id]
        query_count = len(challenges[task_id]["test"])
        returned = [row for row in exposures if row["complete"]]
        exact = [row for row in returned if row["exact_solve"]]
        fast_exact = [
            row for row in exact
            if isinstance(row.get("seconds"), (int, float)) and row["seconds"] <= FAST_SECONDS
        ]
        total_hits = sum(row["top2_hits"] for row in exposures)
        tasks.append({
            "task_id": task_id,
            "query_count": query_count,
            "attempt_exposures": len(exposures),
            "returned_exposures": len(returned),
            "any_correct_output_exposures": sum(row["top2_hits"] > 0 for row in exposures),
            "exact_solve_exposures": len(exact),
            "fast_exact_solve_exposures": len(fast_exact),
            "ever_solved": bool(exact),
            "ever_any_correct_output": total_hits > 0,
            "repeatedly_solved_within_1200s": len(fast_exact) >= 2,
            "total_correct_outputs": total_hits,
            "exact_solve_rate_per_exposure": (len(exact) / len(exposures) if exposures else None),
            "correct_outputs_per_exposure": (total_hits / len(exposures) if exposures else None),
            "laplace_exact_solve_probability": (
                (len(exact) + 1) / (len(exposures) + 2) if exposures else None
            ),
            "laplace_any_correct_output_probability": (
                (sum(row["top2_hits"] > 0 for row in exposures) + 1)
                / (len(exposures) + 2) if exposures else None
            ),
            "laplace_return_probability": (
                (len(returned) + 1) / (len(exposures) + 2) if exposures else None
            ),
            "min_exact_solve_seconds": min(
                (row["seconds"] for row in exact if isinstance(row.get("seconds"), (int, float))),
                default=None,
            ),
            "run_observations": exposures,
        })

    observed = [row for row in tasks if row["attempt_exposures"]]
    solved = [row for row in observed if row["ever_solved"]]
    unsolved = [row for row in observed if not row["ever_solved"]]
    payload = {
        "schema": "qwen27-public-eval-solvability-labels-v1",
        "status": "complete_host_only_snapshot",
        "label_safety": (
            "Query labels were read only from sealed host scores. This artifact is for offline "
            "router training and audit; task outcomes must never be exposed to generation or "
            "used to route the same evaluation task prospectively."
        ),
        "source_challenges": str(CHALLENGES.relative_to(ROOT)),
        "source_challenges_sha256": sha(CHALLENGES),
        "selection": (
            "Fresh OpenCode runs with sealed consistent host scores, empty starting predictions, "
            "no post-run extension, and task IDs wholly inside ARC2 public evaluation."
        ),
        "fast_exact_threshold_seconds": FAST_SECONDS,
        "run_count": len(runs),
        "observed_task_count": len(observed),
        "ever_solved_task_count": sum(row["ever_solved"] for row in observed),
        "repeated_fast_task_count": sum(
            row["repeatedly_solved_within_1200s"] for row in observed
        ),
        "exposure_audit": {
            "median_attempt_exposures_ever_solved": (
                statistics.median(row["attempt_exposures"] for row in solved) if solved else None
            ),
            "median_attempt_exposures_never_solved": (
                statistics.median(row["attempt_exposures"] for row in unsolved) if unsolved else None
            ),
            "interpretation": (
                "Ever-solved is an exposure-confounded coarse label. Model exact-solve events "
                "with the exposure denominator and censored completion process; do not train on "
                "the binary label alone."
            ),
        },
        "runs": sorted(runs, key=lambda row: row["run_id"]),
        "tasks": tasks,
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps({key: payload[key] for key in (
        "status", "run_count", "observed_task_count", "ever_solved_task_count",
        "repeated_fast_task_count",
    )}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
