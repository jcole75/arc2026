#!/usr/bin/env python3
"""Seal the task-disjoint first-candidate thinking-repair ON/OFF result."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PREPARATION = ROOT / "docs/experiments/opencode_first_candidate_repair_dev16_pair_preparation_20260919.json"
DISPATCH = ROOT / "docs/experiments/opencode_first_candidate_repair_dev16_pair_dispatch_20260919.json"
OUT_JSON = ROOT / "docs/experiments/opencode_first_candidate_repair_dev16_pair_result_20260919.json"
OUT_MD = ROOT / "docs/experiments/opencode_first_candidate_repair_dev16_pair_result_20260919.md"


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records_by_task(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in payload.get("records") or []:
        if not isinstance(row, dict):
            continue
        task_id = row.get("task_group_id") or row.get("task_id")
        if not isinstance(task_id, str):
            continue
        prior = result.get(task_id)
        if prior is None:
            result[task_id] = row
            continue
        invariant = ("seconds", "training_ok_final", "training_verified", "stages")
        if any(prior.get(key) != row.get(key) for key in invariant):
            raise RuntimeError(f"query rows disagree for grouped task {task_id}")
    return result


def summarize(arm: dict[str, Any]) -> dict[str, Any]:
    run_id = str(arm["run_id"])
    run = ROOT / "eval_out" / run_id
    bundle = Path(arm["prepared"]) / "bundle"
    required = (
        run / "TERMINAL",
        run / "OBSERVER_TERMINAL.json",
        run / "BUDGET_RESULT.json",
        run / "HOST_SCORE.json",
        run / "text/pilot/records.json",
        bundle / "PLAN.json",
        bundle / "SHA256SUMS",
        bundle / "challenges.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"{run_id}: missing terminal evidence: {missing}")

    plan = read(bundle / "PLAN.json")
    challenges = read(bundle / "challenges.json")
    budget = read(run / "BUDGET_RESULT.json")
    score = read(run / "HOST_SCORE.json")
    records_payload = read(run / "text/pilot/records.json")
    token_path = run / "TOKEN_SUMMARY_PER_TASK.json"
    token = read(token_path) if token_path.is_file() else {}

    if plan.get("run_id") != run_id or score.get("run_id") != run_id:
        raise RuntimeError(f"{run_id}: run identity mismatch")
    if plan.get("query_labels_deployed") is not False:
        raise RuntimeError(f"{run_id}: query-label isolation is not proven")
    if sha(bundle / "challenges.json") != arm.get("challenge_sha256"):
        raise RuntimeError(f"{run_id}: challenge hash differs from preparation")
    if sha(bundle / "SHA256SUMS") != arm.get("manifest_sha256"):
        raise RuntimeError(f"{run_id}: bundle manifest differs from preparation")
    if set(challenges) != set(plan.get("task_ids") or []):
        raise RuntimeError(f"{run_id}: plan task IDs differ from challenges")

    task_rows = {
        str(row["task_id"]): row
        for row in score.get("task_rows") or []
        if isinstance(row, dict) and isinstance(row.get("task_id"), str)
    }
    expected_queries = sum(len(task.get("test") or []) for task in challenges.values())
    if set(task_rows) != set(challenges):
        raise RuntimeError(f"{run_id}: host-score denominator task mismatch")
    if sum(int(row.get("query_count") or 0) for row in task_rows.values()) != expected_queries:
        raise RuntimeError(f"{run_id}: host-score query denominator mismatch")
    if expected_queries != 17 or len(challenges) != 16:
        raise RuntimeError(f"{run_id}: unexpected fixed-panel denominator")

    elapsed = float(budget["actual_elapsed_seconds"])
    status = str(budget.get("status"))
    if status not in {"budget_censored", "natural_complete"}:
        raise RuntimeError(f"{run_id}: unexpected budget result {status!r}")
    if budget.get("terminal_marker_observed") is not True:
        raise RuntimeError(f"{run_id}: controller did not observe terminal marker")
    if status == "budget_censored" and budget.get("natural_completion") is not False:
        raise RuntimeError(f"{run_id}: inconsistent censored clock")
    if status == "natural_complete" and budget.get("natural_completion") is not True:
        raise RuntimeError(f"{run_id}: inconsistent natural-completion clock")

    grouped = records_by_task(records_payload)
    top1_hits = sum(int(row.get("top1_hits") or 0) for row in task_rows.values())
    top2_hits = sum(int(row.get("top2_hits") or 0) for row in task_rows.values())
    task_macro_top1_points = sum(
        int(row.get("top1_hits") or 0) / int(row["query_count"])
        for row in task_rows.values()
    )
    task_macro_top2_points = sum(
        int(row.get("top2_hits") or 0) / int(row["query_count"])
        for row in task_rows.values()
    )
    verified = 0
    written = 0
    repair_tasks: list[str] = []
    rescue_tasks: list[str] = []
    tool_calls = 0
    task_seconds: list[float] = []
    for task_id, row in grouped.items():
        verified += bool(row.get("training_verified") or row.get("training_ok_final"))
        written += bool(row.get("source_written") or row.get("solver_source_final"))
        names = [stage.get("name") for stage in row.get("stages") or [] if isinstance(stage, dict)]
        if "first_candidate_thinking_repair" in names:
            repair_tasks.append(task_id)
        if row.get("no_write_rescue_ran") is True or "no_write_rescue" in names:
            rescue_tasks.append(task_id)
        tool_calls += len(row.get("tool_trace") or [])
        if isinstance(row.get("seconds"), (int, float)):
            task_seconds.append(float(row["seconds"]))

    return {
        "run_id": run_id,
        "repair_enabled": not bool(arm["disable_first_candidate_thinking_repair"]),
        "budget_status": status,
        "charged_seconds": elapsed,
        "task_count": 16,
        "query_count": 17,
        "returned_tasks": len(grouped),
        "censored_or_unreturned_tasks": 16 - len(grouped),
        "top1_correct_outputs": top1_hits,
        "top2_correct_outputs": top2_hits,
        "top1_output_accuracy": top1_hits / expected_queries,
        "top2_output_accuracy": top2_hits / expected_queries,
        "task_macro_top1_points": task_macro_top1_points,
        "task_macro_top2_points": task_macro_top2_points,
        "top2_fully_solved_tasks": sum(
            int(row.get("top2_hits") or 0) == int(row["query_count"])
            for row in task_rows.values()
        ),
        "top2_correct_outputs_per_charged_hour": top2_hits * 3600.0 / elapsed,
        "task_macro_top2_points_per_charged_hour": task_macro_top2_points * 3600.0 / elapsed,
        "training_verified_tasks": verified,
        "source_written_tasks": written,
        "first_candidate_thinking_repair_tasks": sorted(repair_tasks),
        "no_write_rescue_tasks": sorted(rescue_tasks),
        "tool_calls": tool_calls,
        "returned_task_seconds_sum": sum(task_seconds),
        "input_tokens": token.get("input_tokens"),
        "output_tokens": token.get("output_tokens"),
        "total_tokens": token.get("total_tokens"),
        "token_usage_incomplete": token.get("token_usage_incomplete"),
        "per_task_token_attribution_available": token.get("per_task_attribution_available", False),
        "task_rows": task_rows,
        "evidence": {
            "plan_sha256": sha(bundle / "PLAN.json"),
            "manifest_sha256": sha(bundle / "SHA256SUMS"),
            "challenges_sha256": sha(bundle / "challenges.json"),
            "records_sha256": sha(run / "text/pilot/records.json"),
            "host_score_sha256": sha(run / "HOST_SCORE.json"),
            "budget_result_sha256": sha(run / "BUDGET_RESULT.json"),
            "token_summary_sha256": sha(token_path) if token_path.is_file() else None,
        },
    }


def update_receipt(path: Path, result_sha: str, decision: str) -> None:
    value = read(path)
    value.update({
        "status": "terminal_host_scored",
        "result": str(OUT_JSON.relative_to(ROOT)),
        "result_sha256": result_sha,
        "decision": decision,
    })
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    if OUT_JSON.exists() or OUT_MD.exists():
        raise FileExistsError("repair dev16 result already exists")
    prep = read(PREPARATION)
    dispatch = read(DISPATCH)
    if prep.get("schema") != "opencode-first-candidate-repair-dev16-pair-preparation-v1":
        raise RuntimeError("preparation schema mismatch")
    if dispatch.get("preparation_receipt") != str(PREPARATION.relative_to(ROOT)):
        raise RuntimeError("dispatch is not bound to preparation")
    if dispatch.get("query_labels_visible_to_generation") is not False:
        raise RuntimeError("dispatch does not preserve query-label isolation")

    on = summarize(prep["treatment"])
    off = summarize(prep["control"])
    if on["evidence"]["challenges_sha256"] != off["evidence"]["challenges_sha256"]:
        raise RuntimeError("paired arms do not share an identical panel")

    contributions = []
    for task_id in sorted(on["task_rows"]):
        left = on["task_rows"][task_id]
        right = off["task_rows"][task_id]
        count = int(left["query_count"])
        if count != int(right["query_count"]):
            raise RuntimeError(f"{task_id}: paired query denominator mismatch")
        contributions.append({
            "task_id": task_id,
            "query_count": count,
            "repair_on_top2_hits": int(left.get("top2_hits") or 0),
            "repair_off_top2_hits": int(right.get("top2_hits") or 0),
            "repair_on_minus_off_outputs": (
                int(left.get("top2_hits") or 0) - int(right.get("top2_hits") or 0)
            ),
            "repair_on_minus_off_task_macro_points": (
                int(left.get("top2_hits") or 0) - int(right.get("top2_hits") or 0)
            ) / count,
            "repair_on_complete": bool(left.get("complete")),
            "repair_off_complete": bool(right.get("complete")),
        })

    delta_rate = (
        on["top2_correct_outputs_per_charged_hour"]
        - off["top2_correct_outputs_per_charged_hour"]
    )
    gate = {
        "repair_on_strictly_higher_top2_outputs_per_charged_hour": delta_rate > 0,
        "repair_on_no_lower_top2_correct_outputs": (
            on["top2_correct_outputs"] >= off["top2_correct_outputs"]
        ),
        "both_terminal_and_protocol_valid": True,
    }
    gate["passes"] = all(gate.values())
    decision = (
        "advance_repair_on_to_task_disjoint_replication_and_shadow_selector_collection"
        if gate["passes"]
        else "retain_repair_off_and_redirect_compute_to_task_selection_data"
    )
    result = {
        "schema": "opencode-first-candidate-repair-dev16-pair-result-v1",
        "status": "terminal_host_scored_task_disjoint_development_pair",
        "generated_unix": time.time(),
        "comparison": "first-candidate thinking repair ON minus OFF",
        "panel": prep["panel"],
        "one_changed_setting": prep["one_changed_setting"],
        "repair_on": on,
        "repair_off": off,
        "delta_on_minus_off": {
            "top1_correct_outputs": on["top1_correct_outputs"] - off["top1_correct_outputs"],
            "top2_correct_outputs": on["top2_correct_outputs"] - off["top2_correct_outputs"],
            "top1_output_accuracy": on["top1_output_accuracy"] - off["top1_output_accuracy"],
            "top2_output_accuracy": on["top2_output_accuracy"] - off["top2_output_accuracy"],
            "task_macro_top1_points": on["task_macro_top1_points"] - off["task_macro_top1_points"],
            "task_macro_top2_points": on["task_macro_top2_points"] - off["task_macro_top2_points"],
            "returned_tasks": on["returned_tasks"] - off["returned_tasks"],
            "charged_seconds": on["charged_seconds"] - off["charged_seconds"],
            "top2_correct_outputs_per_charged_hour": delta_rate,
            "task_macro_top2_points_per_charged_hour": (
                on["task_macro_top2_points_per_charged_hour"]
                - off["task_macro_top2_points_per_charged_hour"]
            ),
            "training_verified_tasks": (
                on["training_verified_tasks"] - off["training_verified_tasks"]
            ),
            "tool_calls": on["tool_calls"] - off["tool_calls"],
        },
        "task_contributions": contributions,
        "promotion_gate": gate,
        "decision": decision,
        "query_labels_visible_to_generation": False,
        "independent_confirmation": False,
        "limits": [
            "One sequential paired sampling seed on a 16-task/17-output development panel.",
            "Host query scoring occurred only after each arm reached a terminal marker.",
            "A favorable pair advances the mechanism to replication; it does not authorize competition deployment.",
            "Returned and censored task traces are useful shadow selector data, but this pair alone cannot fit a deployable selector.",
        ],
        "evidence": {
            "preparation_sha256_before_terminal_update": sha(PREPARATION),
            "dispatch_sha256_before_terminal_update": sha(DISPATCH),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    OUT_MD.write_text(
        "# First-candidate thinking repair: task-disjoint dev16 result\n\n"
        f"- Repair ON: **{on['top2_correct_outputs']}/17 top-2 outputs**, "
        f"{on['top2_output_accuracy']:.1%} output accuracy, "
        f"{on['top2_correct_outputs_per_charged_hour']:.2f} outputs/hour, "
        f"{on['returned_tasks']}/16 returned tasks.\n"
        f"- Repair OFF: **{off['top2_correct_outputs']}/17 top-2 outputs**, "
        f"{off['top2_output_accuracy']:.1%} output accuracy, "
        f"{off['top2_correct_outputs_per_charged_hour']:.2f} outputs/hour, "
        f"{off['returned_tasks']}/16 returned tasks.\n"
        f"- ON minus OFF: **{result['delta_on_minus_off']['top2_correct_outputs']:+d} outputs**, "
        f"**{delta_rate:+.2f} outputs/hour**.\n"
        f"- Preregistered gate: **{'PASS' if gate['passes'] else 'FAIL'}**.\n"
        f"- Decision: `{decision}`.\n\n"
        "All 16 tasks and 17 test outputs remain in each denominator. Query labels stayed in the "
        "host scorer and were unavailable to generation. This one pair is development evidence, "
        "not independent confirmation.\n",
        encoding="utf-8",
    )
    result_sha = sha(OUT_JSON)
    update_receipt(PREPARATION, result_sha, decision)
    update_receipt(DISPATCH, result_sha, decision)
    print(json.dumps({
        "result": str(OUT_JSON),
        "repair_on_top2": on["top2_correct_outputs"],
        "repair_off_top2": off["top2_correct_outputs"],
        "delta_outputs_per_hour": delta_rate,
        "gate_passes": gate["passes"],
        "decision": decision,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
