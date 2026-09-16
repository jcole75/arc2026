#!/usr/bin/env python3
"""Seal the matched compact ARC-guidance screen on the all-multi-test panel."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

try:
    from opencode_matched_time_observations import summarize_curve
    from report_opencode_rescue_pair_20260915 import summarize
except ModuleNotFoundError:
    from scripts.opencode_matched_time_observations import summarize_curve
    from scripts.report_opencode_rescue_pair_20260915 import summarize


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
TREATMENT = "opencode_rlm27_ctx65k_n30_c15_multi_only_compact_skill_seed20260918_20260915_v1"
PREP = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_preparation_20260915.json"
DISPATCH = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_dispatch_20260915.json"
PREREG = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_preregistration_20260915.json"
OUT = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_result_20260915.json"
OUT_MD = ROOT / "docs/experiments/opencode_c15_multi_only_compact_skill_result_20260915.md"


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def plan(run_id: str) -> tuple[Path, dict]:
    path = RUNS / f"{run_id}_prepared/bundle/PLAN.json"
    return path, read(path)


def coverage(run: dict) -> dict:
    rows = run["task_rows"].values()
    returned_outputs = sum(int(row["query_count"]) for row in rows if row["complete"])
    return {
        "complete_tasks": run["complete_tasks"],
        "censored_tasks": run["censored_tasks"],
        "returned_outputs": returned_outputs,
        "censored_outputs": run["query_count"] - returned_outputs,
        "top1_correct_outputs": run["top1_correct_outputs"],
        "top2_correct_outputs": run["top2_correct_outputs"],
        "task_macro_top1_points": run["official_top1_points"],
        "task_macro_top2_points": run["official_top2_points"],
        "top1_fully_solved_tasks": run["top1_fully_solved_tasks"],
        "top2_fully_solved_tasks": run["top2_fully_solved_tasks"],
    }


def main() -> None:
    if OUT.exists() or OUT_MD.exists():
        raise FileExistsError("compact-skill result already exists")
    prep, dispatch, prereg = read(PREP), read(DISPATCH), read(PREREG)
    if (prep.get("source_run_id") != SOURCE
            or prep.get("treatment_run_id") != TREATMENT
            or dispatch.get("predecessor_run_id") != SOURCE
            or dispatch.get("run_id") != TREATMENT
            or prereg.get("source_run_id") != SOURCE
            or prereg.get("treatment_run_id") != TREATMENT
            or prereg.get("treatment_started_at_freeze") is not False
            or prereg.get("preparation_sha256") != sha(PREP)
            or prereg.get("dispatch_sha256") != sha(DISPATCH)
            or prep.get("query_labels_deployed") is not False
            or dispatch.get("query_labels_deployed") is not False
            or prereg.get("query_labels_deployed") is not False):
        raise RuntimeError("preparation, dispatch, or preregistration contract changed")

    source_plan_path, source_plan = plan(SOURCE)
    treatment_plan_path, treatment_plan = plan(TREATMENT)
    invariant_keys = (
        "challenge_sha256", "seed", "concurrency", "task_count", "query_count",
        "external_budget_seconds", "root_context_size", "root_output_limit",
        "model", "model_id", "compaction_policy", "repeated_observation_guard",
        "repeated_observation_guard_policy", "no_write_rescue_timeout",
        "no_write_rescue_variant", "no_write_rescue_max_steps",
        "no_write_rescue_disable_thinking", "solver_tool_first",
        "max_unmodified_solver_steps", "job_order", "task_ids", "order_seed",
        "task_order_seed", "query_labels_deployed", "query_outputs_on_remote",
    )
    mismatches = {
        key: [source_plan.get(key), treatment_plan.get(key)]
        for key in invariant_keys if source_plan.get(key) != treatment_plan.get(key)
    }
    if mismatches:
        raise RuntimeError(f"comparison invariants changed: {mismatches}")
    if source_plan.get("compact_arc_skill") is True or treatment_plan.get("compact_arc_skill") is not True:
        raise RuntimeError("compact-skill treatment assignment is not isolated")

    source = summarize(SOURCE, expected_query_count=63)
    treatment = summarize(TREATMENT, expected_query_count=63)
    if source["panel_sha256"] != treatment["panel_sha256"]:
        raise RuntimeError("paired panels differ")

    task_contributions = {}
    for task_id in sorted(source["task_rows"]):
        left = treatment["task_rows"][task_id]
        right = source["task_rows"][task_id]
        query_count = int(left["query_count"])
        if query_count != int(right["query_count"]):
            raise RuntimeError(f"query denominator differs for {task_id}")
        output_delta = int(left.get("top2_hits") or 0) - int(right.get("top2_hits") or 0)
        task_contributions[task_id] = {
            "query_count": query_count,
            "treatment_minus_source_top2_outputs": output_delta,
            "treatment_minus_source_task_macro_top2_points": output_delta / query_count,
        }
    largest = max(
        task_contributions,
        key=lambda task_id: (
            abs(task_contributions[task_id]["treatment_minus_source_task_macro_top2_points"]),
            task_id,
        ),
    )
    output_delta = treatment["top2_correct_outputs"] - source["top2_correct_outputs"]
    point_delta = treatment["official_top2_points"] - source["official_top2_points"]
    rate_delta = (treatment["top2_correct_outputs_per_charged_hour"]
                  - source["top2_correct_outputs_per_charged_hour"])
    rate_ratio = (
        treatment["top2_correct_outputs_per_charged_hour"]
        / source["top2_correct_outputs_per_charged_hour"]
        if source["top2_correct_outputs_per_charged_hour"] > 0 else None
    )
    without_largest = (
        point_delta
        - task_contributions[largest]["treatment_minus_source_task_macro_top2_points"]
    )
    if rate_delta <= 0 or output_delta <= 0:
        decision = "reject_current_compact_guidance_treatment"
    elif output_delta >= 2 and rate_ratio >= 1.10 and without_largest > 0:
        decision = ("goal_scale_single_seed_requires_paired_replication"
                    if rate_ratio >= 1.25
                    else "promising_requires_paired_replication")
    else:
        decision = "inconclusive_single_seed_do_not_promote"

    result = {
        "schema": "opencode-c15-multi-only-compact-skill-result-v1",
        "status": "terminal_host_scored_matched_single_seed_development_result",
        "generated_unix": time.time(),
        "comparison": "488-character compact ARC guidance treatment minus exact matched source",
        "source": source,
        "treatment": treatment,
        "delta": {
            "top1_correct_outputs": treatment["top1_correct_outputs"] - source["top1_correct_outputs"],
            "top2_correct_outputs": output_delta,
            "task_macro_top1_points": treatment["official_top1_points"] - source["official_top1_points"],
            "task_macro_top2_points": point_delta,
            "complete_tasks": treatment["complete_tasks"] - source["complete_tasks"],
            "charged_seconds": treatment["charged_seconds"] - source["charged_seconds"],
            "top2_correct_outputs_per_charged_hour": rate_delta,
            "captured_total_tokens": (
                treatment["total_tokens"] - source["total_tokens"]
                if type(treatment.get("total_tokens")) is int
                and type(source.get("total_tokens")) is int else None
            ),
        },
        "top2_output_rate_ratio": rate_ratio,
        "coverage": {"source": coverage(source), "treatment": coverage(treatment)},
        "score_time_curves": {
            "source": summarize_curve(ROOT, SOURCE),
            "treatment": summarize_curve(ROOT, TREATMENT),
        },
        "task_contributions": task_contributions,
        "largest_contributor": {"task_id": largest, **task_contributions[largest]},
        "task_macro_point_delta_without_largest_contributor": without_largest,
        "decision": decision,
        "promotion_authorized": False,
        "query_labels_deployed": False,
        "historically_exposed": True,
        "independent_confirmation": False,
        "target_runtime_validated": False,
        "evidence": {
            "source_plan_path": str(source_plan_path),
            "source_plan_sha256": sha(source_plan_path),
            "treatment_plan_path": str(treatment_plan_path),
            "treatment_plan_sha256": sha(treatment_plan_path),
            "preparation_sha256": sha(PREP),
            "dispatch_sha256": sha(DISPATCH),
            "preregistration_sha256": sha(PREREG),
            "matched_invariants": list(invariant_keys),
        },
        "limits": [
            "One historically exposed seed cannot establish an expected gain.",
            "Unreturned outputs remain zero in the complete 63-output denominator.",
            "Physical four-L4 feasibility and independent confirmation remain absent.",
        ],
    }
    markdown = f"""# Compact ARC-guidance matched screen

- Treatment: **{treatment['top2_correct_outputs']}/63** Kaggle-equivalent top-2 outputs, **{treatment['official_top2_points']:.2f}/30** task-macro diagnostic points, **{treatment['complete_tasks']}/30** tasks returned, **{treatment['top2_correct_outputs_per_charged_hour']:.2f} outputs/hour**.
- Exact matched source: **{source['top2_correct_outputs']}/63**, **{source['official_top2_points']:.2f}/30** task-macro diagnostic, **{source['complete_tasks']}/30**, **{source['top2_correct_outputs_per_charged_hour']:.2f} outputs/hour**.
- Delta: **{output_delta:+d} Kaggle-equivalent outputs**, **{point_delta:+.2f} task-macro points**, **{rate_delta:+.2f} outputs/hour**; rate ratio **{rate_ratio:.3f}x**.
- Largest task contribution: `{largest}`; task-macro delta without it: **{without_largest:+.2f}**.
- Decision: **{decision}**. A favorable result requires paired replication and independent confirmation.
"""
    atomic_write(OUT, json.dumps(result, indent=2, sort_keys=True) + "\n")
    atomic_write(OUT_MD, markdown)
    print(OUT)


if __name__ == "__main__":
    main()
