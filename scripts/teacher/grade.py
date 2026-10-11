#!/usr/bin/env python3
"""Host-only grading of frozen teacher candidates; never supplies label feedback."""
import argparse
import json
import re
from pathlib import Path

from common import (audit_target, digest, execute, file_hash, grid_ok, load_panel, now,
                    turn_costs, verify_training, write_json, write_jsonl)


def normalize_color_names(explanation):
    """Correct a color word only when its explicit numeric ARC color contradicts it.

    This fixed palette rule uses no examples, test labels, or prior attempts.
    Original teacher text and every change remain in the provenance record.
    """
    colors = ("black", "blue", "red", "green", "yellow", "gray", "magenta", "orange", "azure", "maroon")
    aliases = {"grey": 5, "purple": 6, "cyan": 8, "brown": 9}
    aliases.update({name: i for i, name in enumerate(colors)})
    changes = []
    pattern = r"\b(" + "|".join(aliases) + r")\b((?:\s+(?:cells?|pixels?|objects?|markers?|background|lines?|squares?|rectangles?|walls?|regions?))*\s*)\(([0-9])\)"
    def replace(match):
        name, tail, digit = match.groups()
        if aliases[name.lower()] == int(digit):
            return match.group(0)
        replacement = colors[int(digit)]
        if name[0].isupper():
            replacement = replacement.capitalize()
        result = replacement + tail + "(" + digit + ")"
        changes.append({"original": match.group(0), "normalized": result})
        return result
    return re.sub(pattern, replace, explanation, flags=re.I), changes


def grade_candidate(candidate, task, solutions):
    training = verify_training(candidate, task)
    predictions = candidate.get("predicted_test_outputs", [])
    exact = len(predictions) == len(solutions) and all(grid_ok(g) and g == s for g, s in zip(predictions, solutions))
    per_test = [{"index": i, "predicted_grid_exact": i < len(predictions) and grid_ok(predictions[i])
                 and predictions[i] == solution} for i, solution in enumerate(solutions)]
    execution = execute(candidate["program"], [p["input"] for p in task["test"]]) if training["passed"] else {}
    outputs = execution.get("results", [])
    program_exact = (len(outputs) == len(solutions) and all(r["output"] == s and r["immutable"]
                     and r["deterministic"] for r, s in zip(outputs, solutions)))
    consistent = (len(outputs) == len(predictions) == len(solutions) and all(
        r["output"] == g and r["immutable"] and r["deterministic"] for r, g in zip(outputs, predictions)))
    for index, pair in enumerate(per_test):
        pair["program_prediction_consistent"] = index < len(outputs) and index < len(predictions) and outputs[index]["output"] == predictions[index]
        pair["program_grid_exact"] = index < len(outputs) and outputs[index]["output"] == solutions[index]
    # Schema, isolation, completion, explanation, and program/grid agreement are required as well.
    audits = audit_target(candidate)
    turns = candidate.get("turns", [])
    clean = bool(turns) and all(not t.get("error") and not t.get("tools") and t.get("usage") for t in turns)
    passed = training["passed"] and exact and consistent and clean and not audits and not candidate.get("generation_error")
    return {"training_pairs_exact": training["passed"], "predicted_test_grids_exact": exact,
            "program_prediction_consistent": consistent, "teacher_isolation_and_completion": clean,
            "program_test_grids_exact": program_exact,
            "audit_errors": audits, "training": training, "tests": per_test, "verified": passed,
            "program_test_execution_error": execution.get("error")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preparatory-out", help="Include all preparatory calls in end-to-end cost, deduplicating reused turns")
    args = ap.parse_args()
    out = Path(args.out)
    panel = load_panel(out)
    manifest = json.loads((out / "manifest.json").read_text())
    receipt = json.loads((out / "GENERATION_COMPLETE.json").read_text())
    expected_count = manifest["selection_count"]
    if (not receipt["complete"] or receipt["expected_tasks"] != expected_count
            or len(panel["task_ids"]) != expected_count or receipt["saved_tasks"] != expected_count
            or set(receipt["candidate_file_sha256"]) != set(panel["task_ids"])):
        raise SystemExit("All selected frozen candidates are required before host grading")
    if file_hash(out / "panel.json") != manifest["panel_file_sha256"]:
        raise SystemExit("Frozen panel file hash mismatch")
    if file_hash(out / "host/solutions.json") != manifest["selected_solutions_file_sha256"]:
        raise SystemExit("Frozen host solution file hash mismatch")
    # Even a failed grading command permanently blocks further teacher generation.
    if not (out / "HOST_GRADING_STARTED.json").exists():
        write_json(out / "HOST_GRADING_STARTED.json", {"started_ct": now(),
                   "generation_receipt_sha256": file_hash(out / "GENERATION_COMPLETE.json"),
                   "teacher_calls_after_this_receipt": "forbidden"})
    solutions = json.loads((out / "host/solutions.json").read_text())
    eval_ids = json.loads((out / "host/excluded_eval_ids.json").read_text())
    if digest(eval_ids) != manifest["eval120_exclusion"]["ids_sha256"] or set(panel["task_ids"]) & set(eval_ids):
        raise SystemExit("Eval120 exclusion integrity failure")
    manifest["generation"] = json.loads((out / "generation_settings.json").read_text())
    manifest["host_grader_script_sha256"] = file_hash(__file__)
    totals = {"input_tokens": 0, "cached_input_tokens": 0, "cache_write_input_tokens": 0,
              "output_tokens": 0, "reasoning_output_tokens": 0}
    rows, verified, checks = [], [], []
    first_train_pass = 0
    for entry in manifest["per_task"]:
        tid = entry["task_id"]
        path = out / "candidates" / f"{tid}.json"
        if file_hash(path) != receipt["candidate_file_sha256"][tid]:
            raise SystemExit("Candidate changed after generation: " + tid)
        candidate = json.loads(path.read_text())
        if candidate["challenge_sha256"] != digest(panel["tasks"][tid]) or candidate["task_id"] != tid or candidate["split"] != "training":
            raise SystemExit("Candidate identity/hash mismatch: " + tid)
        check = grade_candidate(candidate, panel["tasks"][tid], solutions[tid])
        explanation, color_edits = normalize_color_names(candidate["explanation"])
        incremental = turn_costs(candidate["turns"])
        usage = {key: sum(t["usage"].get(key, 0) for t in incremental) for key in totals}
        for key in totals:
            totals[key] += usage[key]
        usage["uncached_input_tokens"] = usage["input_tokens"] - usage["cached_input_tokens"]
        check["task_id"] = tid
        checks.append(check)
        entry.update({"status": "verified" if check["verified"] else "rejected", "checks": check,
                      "token_cost": usage, "candidate_file_sha256": file_hash(path),
                      "program_sha256": digest(candidate["program"]),
                      "prediction_sha256": digest(candidate["predicted_test_outputs"]),
                      "raw_explanation_sha256": digest(candidate["explanation"]),
                      "explanation_sha256": digest(explanation), "explanation_color_name_normalization": color_edits,
                      "turn_count": len(candidate["turns"]),
                      "teacher_seconds": sum(t["seconds"] for t in candidate["turns"])})
        attempts = candidate.get("generation_checks", [])
        first_train_pass += (attempts[0]["training_check"]["passed"] if attempts else
                            not any(t["kind"] == "training_repair" for t in candidate["turns"]) and check["training_pairs_exact"])
        row = {"schema": "arc2-c5-audited-target-v1", "task_id": tid, "source_task_id": tid,
               "split": "training", "explanation": explanation, "program": candidate["program"],
               "explanation_color_name_normalization": color_edits,
               "predicted_test_outputs": candidate["predicted_test_outputs"], "checks": check,
               "token_cost": usage, "challenge_sha256": candidate["challenge_sha256"],
               "teacher": {"model": candidate["model"], "effort": candidate["effort"]},
               "provenance": {k: entry[k] for k in ("candidate_file_sha256", "failed_student_test_indices",
                                                    "failed_trace_sha256", "failed_source_record_sha256",
                                                    "failed_student_prediction_sha256", "solution_sha256")}}
        # C1 can consume this row using only its original demonstrations + test input(s).
        row["messages"] = [{"role": "user", "content": json.dumps(panel["tasks"][tid], ensure_ascii=False)},
                           {"role": "assistant", "content": json.dumps({"explanation": row["explanation"],
                            "program": row["program"], "predicted_test_outputs": row["predicted_test_outputs"]}, ensure_ascii=False)}]
        rows.append(row)
        if check["verified"]:
            verified.append(row)
    write_jsonl(out / "audited_targets.jsonl", rows)
    write_jsonl(out / "verified_targets.jsonl", verified)
    write_jsonl(out / "host/grades.jsonl", checks)
    count = len(verified)
    totals["uncached_input_tokens"] = totals["input_tokens"] - totals["cached_input_tokens"]
    cost_turns = {}
    cost_tasks = set()
    for directory in [out] + ([Path(args.preparatory_out)] if args.preparatory_out else []):
        sealed = json.loads((directory / "GENERATION_COMPLETE.json").read_text())
        for tid, expected_hash in sealed["candidate_file_sha256"].items():
            path = directory / "candidates" / f"{tid}.json"
            if file_hash(path) != expected_hash:
                raise SystemExit("Cost-ledger candidate hash mismatch: " + tid)
            candidate = json.loads(path.read_text())
            cost_tasks.add(tid)
            for turn in candidate["turns"]:
                key = digest({k: turn[k] for k in ("thread", "prompt_sha256", "started_ct")})
                if key in cost_turns and cost_turns[key]["usage"] != turn["usage"]:
                    raise SystemExit("Inconsistent reused-turn token cost")
                cost_turns[key] = turn
    incremental_cost_turns = turn_costs(cost_turns.values())
    end_to_end = {key: sum(t["usage"].get(key, 0) for t in incremental_cost_turns)
                  for key in ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
                              "output_tokens", "reasoning_output_tokens")}
    end_to_end["uncached_input_tokens"] = end_to_end["input_tokens"] - end_to_end["cached_input_tokens"]
    write_jsonl(out / "host/cost_ledger.jsonl", [{k: v for k, v in t.items() if k != "text"} for t in incremental_cost_turns])
    summary = {"schema": "arc2-c5-summary-v1", "graded_ct": now(), "tasks": len(rows), "verified_targets": count,
               "yield": count / len(rows), "training_pass_tasks": sum(c["training_pairs_exact"] for c in checks),
               "test_grid_exact_tasks": sum(c["predicted_test_grids_exact"] for c in checks),
               "program_grid_consistent_tasks": sum(c["program_prediction_consistent"] for c in checks),
               "program_test_exact_tasks": sum(c["program_test_grids_exact"] for c in checks),
               "training_pass_without_repair": first_train_pass,
               "test_outputs": sum(len(t["test"]) for t in panel["tasks"].values()),
               "predicted_test_outputs_exact": sum(p["predicted_grid_exact"] for c in checks for p in c["tests"]),
               "program_test_outputs_exact": sum(p["program_grid_exact"] for c in checks for p in c["tests"]),
               "tokens": totals, "end_to_end_tokens_including_preparation": end_to_end,
               "token_accounting": "Differences of raw thread-cumulative CLI counters; reused turns deduplicated",
               "teacher_tasks_including_preparation": len(cost_tasks), "teacher_turns_including_preparation": len(cost_turns),
               "output_tokens_per_verified_target": end_to_end["output_tokens"] / count if count else None,
               "pilot_output_tokens_per_verified_target": totals["output_tokens"] / count if count else None,
               "total_tokens_per_verified_target": (end_to_end["input_tokens"] + end_to_end["output_tokens"]) / count if count else None,
               "usage_complete": all(t.get("usage") for t in cost_turns.values()),
               "incremental_paid_api_spend_usd": 0, "gpu_seconds": 0,
               "authentication": "existing ChatGPT subscription; included usage is not a new API charge",
               "full_failed_set_expansion_gate_passed": count >= 20,
               "recommendation": "Proceed to a C1 standalone-target audit and task-disjoint pilot; expansion is eligible."
                                 if count >= 20 else "Do not expand; repair the teacher/program protocol and rerun a new frozen pilot.",
               "artifacts_sha256": {name: file_hash(out / name) for name in
                                    ("audited_targets.jsonl", "verified_targets.jsonl", "host/grades.jsonl")}}
    manifest["summary"] = summary
    manifest["graded_ct"] = summary["graded_ct"]
    write_json(out / "manifest.json", manifest)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
