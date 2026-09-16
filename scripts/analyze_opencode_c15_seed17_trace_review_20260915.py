#!/usr/bin/env python3
"""Quantify the frozen seed-17 bounded trace sample and outcome adjudication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "docs/experiments/pro_reviews/20260915_allocation_seed17_source_review"
SELECTION = ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_trace_selection_20260915.json"
SOURCE_OUT = ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_trace_source_findings_20260915.json"
RESULT_OUT = ROOT / "docs/experiments/opencode_c15_task_allocation_seed17_trace_results_adjudication_20260915.json"
SCORES = {
    "challenge": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1/HOST_SCORE.json",
    "random": ROOT / "eval_out/opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260917_20260915_v1/HOST_SCORE.json",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_tests_call(tool: dict) -> bool:
    args = tool.get("arguments") or {}
    return tool.get("name") == "bash" and "tests.py" in str(args.get("command") or "")


def first_mutation_index(tools: list[dict]) -> int | None:
    for idx, tool in enumerate(tools):
        if tool.get("name") in {"write", "edit", "patch", "apply_patch"}:
            return idx
    return None


def main() -> None:
    selection = json.loads(SELECTION.read_text())
    manifest_path = PACKET / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = []
    missing = []
    for arm, arm_meta in manifest["arms"].items():
        for task_id, availability in arm_meta["available"].items():
            if not availability["available"]:
                missing.append({"arm": arm, "task_id": task_id, "gap": availability["gap"]})
                continue
            for file_meta in availability["files"]:
                path = PACKET / file_meta["path"]
                payload = json.loads(path.read_text())
                trace = payload["trace"]
                stages = {stage["name"]: stage for stage in trace.get("stages") or []}
                solver = stages.get("solver") or {}
                rescue = stages.get("no_write_rescue") or {}
                repair = stages.get("first_candidate_thinking_repair")
                rescue_result = rescue.get("model_result") or {}
                repair_tools = (repair or {}).get("tool_trace") or []
                mutation_idx = first_mutation_index(repair_tools)
                tests_before_mutation = sum(
                    is_tests_call(tool)
                    for idx, tool in enumerate(repair_tools)
                    if mutation_idx is None or idx < mutation_idx
                )
                rows.append({
                    "arm": arm,
                    "task_id": task_id,
                    "trace_path": str(path),
                    "trace_sha256": file_meta["sha256"],
                    "total_seconds": float(trace.get("seconds") or 0),
                    "final_training_pass": bool(trace.get("training_ok_final")),
                    "solver_stop_reason": (solver.get("model_result") or {}).get("stop_reason"),
                    "solver_steps": int(((solver.get("model_result") or {}).get("usage") or {}).get("steps") or 0),
                    "solver_seconds": float(solver.get("seconds") or 0),
                    "rescue_seconds": float(rescue.get("seconds") or 0),
                    "rescue_first_candidate_training_passed": bool((rescue_result.get("first_candidate_stop") or {}).get("training_passed")),
                    "rescue_observation_recovery_count": len(rescue_result.get("observation_recoveries") or []),
                    "rescue_input_token_counter": int((rescue_result.get("usage") or {}).get("input_tokens") or 0),
                    "rescue_output_token_counter": int((rescue_result.get("usage") or {}).get("output_tokens") or 0),
                    "repair_ran": repair is not None,
                    "repair_seconds": float((repair or {}).get("seconds") or 0),
                    "repair_tests_before_first_mutation": tests_before_mutation,
                    "rlm_helper_timeout_count": sum(
                        str((stage.get("model_result") or {}).get("error") or "").startswith("TimeoutError")
                        for stage in trace.get("stages") or []
                        if stage.get("name", "").startswith("rlm_helper_")
                    ),
                })

    repairs = [row for row in rows if row["repair_ran"]]
    source = {
        "schema": "opencode-c15-seed17-bounded-trace-source-findings-v1",
        "status": "source_first_mechanical_review_complete_pro_semantic_review_pending",
        "selection_path": str(SELECTION),
        "selection_sha256": sha256(SELECTION),
        "packet_manifest_path": str(manifest_path),
        "packet_manifest_sha256": sha256(manifest_path),
        "host_scores_or_query_labels_used": False,
        "available_unique_trajectories": len(rows),
        "missing_arm_task_trajectories": missing,
        "rows": rows,
        "findings": [
            {
                "id": "six_step_handoff_is_universal_in_sample",
                "observed": f"{sum(row['solver_stop_reason']=='unmodified_step_cap' and row['solver_steps']==6 for row in rows)}/{len(rows)} available unique trajectories ended the initial solver stage at the six-step unmodified-source cap and entered no-write rescue.",
                "mechanism_hypothesis": "The six-step ceiling is functioning as the normal phase boundary rather than an exceptional stall guard, duplicating stage setup and forcing a low-information first write.",
                "alternatives": "The forced early candidate may improve total throughput by preventing unconstrained analysis, even though every sampled trajectory crossed the boundary.",
                "measured_cost": {
                    "initial_solver_seconds_sum": round(sum(row["solver_seconds"] for row in rows), 3),
                    "initial_solver_seconds_median": sorted(row["solver_seconds"] for row in rows)[len(rows)//2-1:len(rows)//2+1],
                },
                "smallest_intervention": "Keep the strongly validated six-step rescue policy as the reference. Only test a prompt-driven earlier write or higher boundary if it preserves rescue and isolates that one boundary change.",
                "falsifier": "Reject if paired correct outputs per charged hour do not improve or if later admission falls; prior rescue ON/OFF evidence means universal triggering alone is not evidence that the boundary is harmful.",
            },
            {
                "id": "failed_candidate_feedback_is_reacquired_by_model",
                "observed": f"{len(repairs)}/{len(rows)} rescue candidates failed the host training check and entered repair; {sum(row['repair_tests_before_first_mutation']>0 for row in repairs)}/{len(repairs)} repair stages issued tests.py before their first subsequent source mutation.",
                "mechanism_hypothesis": "The host already knows the immutable candidate failed but the repair prompt supplies no source-bound mismatch details and explicitly asks the model to rerun unchanged tests, adding a model/tool round trip.",
                "alternatives": "The model-issued test provides richer stdout than the current host stop journal, so eliminating it without delivering equivalent diagnostics could reduce repair quality.",
                "measured_cost": {
                    "repair_seconds_sum": round(sum(row["repair_seconds"] for row in repairs), 3),
                    "duplicate_test_wall_time_isolated": False,
                },
                "smallest_intervention": "Deliver the already prepared concise source-hashed failed-verifier result in the repair handoff and instruct the model to mutate before rerunning unchanged tests.",
                "falsifier": "Reject if source-bound exposure does not reduce pre-mutation requests or improve correct outputs per charged hour; the earlier inline-feedback pair's 8/43 tie warns against assuming benefit.",
            },
            {
                "id": "hard_loop_termination_would_censor_late_valid_program",
                "observed": f"{sum(row['rescue_observation_recovery_count']>0 for row in rows)}/{len(rows)} trajectories triggered the six-repeat observation guard; that rescue lasted {max(row['rescue_seconds'] for row in rows):.2f}s and ultimately produced a training-passing candidate.",
                "mechanism_hypothesis": "One recovery prompt can rescue a loop, but a second bounded post-recovery policy may be needed to cap extreme tails while preserving late mutations.",
                "alternatives": "The long tail may still be worthwhile when a multi-output task produces correct answers; source-only evidence cannot decide that tradeoff.",
                "measured_cost": {"maximum_rescue_seconds": max(row["rescue_seconds"] for row in rows)},
                "smallest_intervention": "Record recovery and first post-recovery mutation times prospectively before changing termination; do not hard-stop at the first repetition receipt.",
                "falsifier": "Abandon tighter recovery control if late recovered tasks earn at least as many correct outputs per occupied slot-hour as replacement admissions.",
            },
        ],
        "limits": [
            "Six selected cases are a bounded diagnostic sample, not a population estimate.",
            "OpenCode input-token counters repeat conversation context and exclude interrupted turns; they are workload counters, not unique prompt length.",
            "The GPT-6 Pro semantic source review remains pending because the browser surface was unavailable.",
        ],
    }
    SOURCE_OUT.write_text(json.dumps(source, indent=2, sort_keys=True) + "\n")

    score_rows = {}
    for arm, path in SCORES.items():
        score = json.loads(path.read_text())
        score_rows[arm] = {row["task_id"]: row for row in score["task_rows"]}
    adjudicated = []
    for row in rows:
        score = score_rows[row["arm"]][row["task_id"]]
        adjudicated.append({
            **row,
            "query_count": score["query_count"],
            "top1_hits": score["top1_hits"],
            "top2_hits": score["top2_hits"],
        })
    result = {
        "schema": "opencode-c15-seed17-bounded-trace-results-adjudication-v1",
        "status": "local_adjudication_complete_pro_adjudication_pending",
        "source_findings_path": str(SOURCE_OUT),
        "source_findings_sha256": sha256(SOURCE_OUT),
        "score_sources": {arm: {"path": str(path), "sha256": sha256(path)} for arm, path in SCORES.items()},
        "rows": adjudicated,
        "decisions": [
            "Do not turn the repetition receipt into an immediate hard stop: the one recovered long-tail task produced two correct outputs.",
            "Keep the queued multi-test panel unchanged: sampled two-output tasks produced four correct outputs across two long trajectories, while the sampled three-output task produced zero, so query count is an opportunity multiplier rather than a sufficient selector.",
            "Keep the six-step rescue policy: its universal triggering explains the workflow, while the prior three-seed rescue ON/OFF gain shows that triggering is not itself evidence of harm. Do not prioritize a generic boundary ablation over the prepared candidate-bound receipt test.",
            "Do not repeat the already negative generic inline-feedback treatment; any repair-handoff test must specifically replace the explicit unchanged tests.py rerun with the existing source-bound diagnostic.",
        ],
        "limits": [
            "Outcome inspection follows and does not alter the frozen source-first sample.",
            "One paired exposed-development seed does not authorize promotion.",
            "Task correctness is host-only retrospective evidence and did not influence the live run.",
        ],
    }
    RESULT_OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(SOURCE_OUT)
    print(RESULT_OUT)


if __name__ == "__main__":
    main()
