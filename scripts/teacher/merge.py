#!/usr/bin/env python3
"""Audit sealed C5/C5b cohorts and deliver one task-disjoint C1 target set."""
import argparse
import ast
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from common import (audit_target, digest, file_hash, grid_ok, load_panel, now,
                    read_jsonl, turn_costs, write_json, write_jsonl)
from grade import grade_candidate, normalize_color_names
from generate import first_prompt
from prepare import expansion_ids, verified_pilot

TOKEN_KEYS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
              "output_tokens", "reasoning_output_tokens")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def failure_category(row):
    c = row["checks"]
    if c["verified"]:
        return "verified"
    if not c["teacher_isolation_and_completion"]:
        return "generation_or_isolation"
    if c["audit_errors"]:
        return "standalone_or_program_audit"
    if not c["training_pairs_exact"]:
        return "demonstration_fit_or_execution"
    if c.get("program_test_execution_error"):
        return "test_program_execution"
    if not c["program_test_grids_exact"]:
        return "wrong_generalized_rule"
    if not c["predicted_test_grids_exact"]:
        return "direct_grid_construction"
    return "program_grid_disagreement_or_incomplete"


def fixture_literals(program, task):
    """Flag complete fixture grids, excluding tiny constants used by constructors."""
    fixtures = {digest(pair[k]) for pair in task["train"] for k in ("input", "output")
                if len(pair[k]) * len(pair[k][0]) >= 9}
    fixtures.update(digest(p["input"]) for p in task["test"]
                    if len(p["input"]) * len(p["input"][0]) >= 9)
    matches = []
    for node in ast.walk(ast.parse(program)):
        if isinstance(node, ast.List):
            try:
                value = ast.literal_eval(node)
            except (ValueError, TypeError):
                continue
            if grid_ok(value) and digest(value) in fixtures:
                matches.append({"line": node.lineno, "grid_sha256": digest(value)})
    return matches


def validate_target(row, task):
    require(row["split"] == "training" and row["source_task_id"] == row["task_id"], "Target identity mismatch")
    require(row["challenge_sha256"] == digest(task), "Target challenge hash mismatch")
    require(not audit_target(row), "Standalone/program audit failed: " + row["task_id"])
    messages = row["messages"]
    require(len(messages) == 2 and [m["role"] for m in messages] == ["user", "assistant"], "Invalid C1 messages")
    require(json.loads(messages[0]["content"]) == task, "C1 prompt lost or added premises")
    require(json.loads(messages[1]["content"]) == {k: row[k] for k in
            ("explanation", "program", "predicted_test_outputs")}, "C1 response differs from audited fields")
    require(len(row["predicted_test_outputs"]) == len(task["test"]), "Incomplete test predictions")
    require(not fixture_literals(row["program"], task), "Full-grid fixture literal: " + row["task_id"])


def audit_turn_receipts(directory, candidate):
    receipts = {}
    for path in (directory / "turns").glob(candidate["task_id"] + ".*.result.json"):
        saved = json.loads(path.read_text())
        key = digest({k: saved[k] for k in ("thread", "prompt_sha256", "started_ct")})
        receipts[key] = (path, saved)
    for turn in candidate["turns"]:
        key = digest({k: turn[k] for k in ("thread", "prompt_sha256", "started_ct")})
        require(key in receipts, "Missing raw turn receipt")
        path, saved = receipts[key]
        for field in ("usage", "text", "tools", "error", "command"):
            require(saved[field] == turn[field], "Candidate/raw turn mismatch: " + field)
        stem = str(path)[:-len(".result.json")]
        require(digest(Path(stem + ".prompt.txt").read_text()) == turn["prompt_sha256"], "Turn prompt hash mismatch")
        events = read_jsonl(stem + ".events.jsonl")
        usage = [e["usage"] for e in events if e.get("type") == "turn.completed"]
        if not turn["error"]:
            require(usage and usage[-1] == turn["usage"], "Raw cumulative usage mismatch")
        tool_items = [e["item"].get("type") for e in events
                      if e.get("type") in ("item.started", "item.completed") and
                      e.get("item", {}).get("type") not in ("agent_message", "reasoning", "error")]
        require(not tool_items, "Teacher tool event in raw stream")


def audit_cohort(directory):
    panel = load_panel(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    receipt = json.loads((directory / "GENERATION_COMPLETE.json").read_text())
    require(receipt["complete"] and set(receipt["candidate_file_sha256"]) == set(panel["task_ids"]), "Unsealed cohort")
    require(manifest["task_ids"] == panel["task_ids"] and manifest["task_ids_sha256"] == panel["task_ids_sha256"]
            and manifest["selection_count"] == len(panel["task_ids"]), "Manifest/panel identity mismatch")
    require(file_hash(directory / "panel.json") == manifest["panel_file_sha256"], "Panel file drift")
    require(file_hash(directory / "host/solutions.json") == manifest["selected_solutions_file_sha256"], "Host solutions drift")
    require(manifest["summary"] == summary, "Manifest/summary mismatch")
    for name, expected in summary["artifacts_sha256"].items():
        require(file_hash(directory / name) == expected, "Cohort artifact drift: " + name)
    standalone = json.loads((directory / "host/standalone_audit20.json").read_text())
    require(standalone["count"] == 20 and standalone["passed"], "Original-premise audit failed")
    rows = read_jsonl(directory / "audited_targets.jsonl")
    accepted = read_jsonl(directory / "verified_targets.jsonl")
    entries = {e["task_id"]: e for e in manifest["per_task"]}
    grades = read_jsonl(directory / "host/grades.jsonl")
    require([r["task_id"] for r in rows] == panel["task_ids"], "Audit row order/coverage mismatch")
    require([r["checks"] for r in rows] == grades, "Independent grade receipt mismatch")
    require([r for r in rows if r["checks"]["verified"]] == accepted, "Accepted export differs from audited rows")
    solutions = json.loads((directory / "host/solutions.json").read_text())
    settings = json.loads((directory / "generation_settings.json").read_text())
    require(settings == manifest["generation"], "Generation settings drift")
    grading_time = datetime.fromisoformat(summary["graded_ct"])
    if (directory / "HOST_GRADING_STARTED.json").exists():
        grading_time = datetime.fromisoformat(json.loads((directory / "HOST_GRADING_STARTED.json").read_text())["started_ct"])
    for row in rows:
        tid = row["task_id"]
        entry = entries[tid]
        path = directory / "candidates" / (tid + ".json")
        require(file_hash(path) == receipt["candidate_file_sha256"][tid] == entry["candidate_file_sha256"], "Candidate drift")
        candidate = json.loads(path.read_text())
        require(candidate["turns"][0]["prompt_sha256"] == digest(first_prompt(panel["tasks"][tid])), "Initial prompt premises/settings drift")
        require(candidate["model"] == settings["model"] and candidate["effort"] == settings["effort"], "Teacher settings mismatch")
        require(all(datetime.fromisoformat(t["finished_ct"]) <= grading_time for t in candidate["turns"]), "Teacher call after host grading")
        require(candidate["challenge_sha256"] == row["challenge_sha256"] == digest(panel["tasks"][tid]), "Challenge drift")
        require(entry["checks"] == row["checks"], "Per-task check mismatch")
        for field, key in (("program", "program_sha256"), ("explanation", "explanation_sha256"),
                           ("predicted_test_outputs", "prediction_sha256")):
            require(digest(row[field]) == entry[key], "Target field hash mismatch")
        require(normalize_color_names(candidate["explanation"])[0] == row["explanation"], "Explanation export mismatch")
        require(candidate["program"] == row["program"] and candidate["predicted_test_outputs"] == row["predicted_test_outputs"], "Candidate export mismatch")
        require(all(row["provenance"][k] == entry[k] for k in row["provenance"]), "Provenance mismatch")
        cost = {k: sum(t["usage"].get(k, 0) for t in turn_costs(candidate["turns"])) for k in TOKEN_KEYS}
        cost["uncached_input_tokens"] = cost["input_tokens"] - cost["cached_input_tokens"]
        require(cost == row["token_cost"] == entry["token_cost"], "Per-task cumulative token cost mismatch")
        audit_turn_receipts(directory, candidate)
        if row["checks"]["verified"]:
            validate_target(row, panel["tasks"][tid])
            independent = grade_candidate(candidate, panel["tasks"][tid], solutions[tid])
            require(independent["verified"] and independent == {k: v for k, v in row["checks"].items() if k != "task_id"},
                    "Independent merged host check failed: " + tid)
    require(len(accepted) == summary["verified_targets"], "Verified count mismatch")
    for check in standalone["checks"]:
        target = next(r for r in accepted if r["task_id"] == check["task_id"])
        require(check["passed"] and check["target_sha256"] == digest(target), "Standalone audit row hash drift")
    require({k: sum(r["token_cost"][k] for r in rows) for k in TOKEN_KEYS} ==
            {k: summary["tokens"][k] for k in TOKEN_KEYS}, "Cohort token total mismatch")
    return panel, manifest, summary, rows, accepted


def audit_cost_ledger(directories):
    ledger, keys = [], set()
    for directory in directories:
        for turn in read_jsonl(directory / "host/cost_ledger.jsonl"):
            key = digest({k: turn[k] for k in ("thread", "prompt_sha256", "started_ct")})
            require(key not in keys, "Duplicated model turn in merged cost ledger")
            keys.add(key)
            ledger.append({**turn, "ledger_source": str(directory)})
    raw = [{**t, "usage": t["raw_cumulative_cli_usage"]} for t in ledger]
    recomputed = turn_costs(raw)
    require(all(a["usage"] == b["usage"] for a, b in zip(ledger, recomputed)), "Incremental token ledger mismatch")
    finals = {t["thread"]: t["raw_cumulative_cli_usage"] for t in ledger}
    require(all(finals.values()), "Incomplete token receipts")
    sessions = {}
    for directory in set(directories + [directories[0].parent]):
        for path in (directory / "codex_home/sessions").rglob("*.jsonl"):
            thread, usage = None, None
            for line in path.read_text().splitlines():
                event = json.loads(line)
                if event.get("type") == "session_meta":
                    thread = event["payload"]["id"]
                payload = event.get("payload", {})
                if payload.get("type") == "token_count" and payload.get("info"):
                    usage = payload["info"]["total_token_usage"]
            if thread in finals:
                require(usage is not None, "Missing final session usage")
                sessions[thread] = {k: usage[k] for k in finals[thread]}
    require(sessions == finals, "CLI cumulative counters differ from final session token_count receipts")
    totals = {k: sum(t["usage"].get(k, 0) for t in ledger) for k in TOKEN_KEYS}
    totals["uncached_input_tokens"] = totals["input_tokens"] - totals["cached_input_tokens"]
    return ledger, totals, len(finals)


def row_receipts(raw_lines, cohort_names):
    seen, receipts = set(), []
    for index, (line, cohort) in enumerate(zip(raw_lines, cohort_names), 1):
        row = json.loads(line)
        require(row["task_id"] not in seen, "Duplicate verified task")
        seen.add(row["task_id"])
        receipts.append({"row_number": index, "task_id": row["task_id"], "cohort": cohort,
                         "row_sha256": digest(row),
                         "row_bytes_sha256": hashlib.sha256(line.rstrip(b"\n")).hexdigest(),
                         "challenge_sha256": row["challenge_sha256"],
                         "program_sha256": digest(row["program"]),
                         "explanation_sha256": digest(row["explanation"]),
                         "prediction_sha256": digest(row["predicted_test_outputs"]),
                         "checks": {k: row["checks"][k] for k in ("training_pairs_exact", "predicted_test_grids_exact",
                                    "program_prediction_consistent", "teacher_isolation_and_completion", "verified")}})
    require(len(receipts) == len(raw_lines) == len(cohort_names), "Row receipt coverage mismatch")
    return receipts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--expansion", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pilot, expansion, out = [Path(v).resolve() for v in (args.pilot, args.expansion, args.out)]
    require(pilot.parent == expansion.parent == out and pilot != expansion, "Merged delivery must use the shared parent directory")
    verified_pilot(pilot)
    cohorts = [audit_cohort(d) for d in (pilot, expansion)]
    p, e = cohorts
    require(expansion_ids(p[0]["task_ids"] + e[0]["task_ids"], p[0]["task_ids"], 112) == e[0]["task_ids"], "Invalid cohort complement")
    for field in ("dataset_sha256", "source_snapshot_sha256", "source", "source_stats", "eval120_exclusion"):
        require(p[1][field] == e[1][field], "Cohort source/selection mismatch: " + field)
    require(e[1]["expansion"]["pilot_manifest_sha256"] == file_hash(pilot / "manifest.json"), "Expansion pilot link drift")
    all_ids = p[0]["task_ids"] + e[0]["task_ids"]
    failed_ids = json.loads((pilot / "host/failed_task_ids.json").read_text())
    require(len(all_ids) == len(set(all_ids)) == 162 and set(all_ids) == set(failed_ids), "Eligible coverage incomplete")
    eval_ids = json.loads((pilot / "host/excluded_eval_ids.json").read_text())
    require(len(eval_ids) == 120 and digest(eval_ids) == p[1]["eval120_exclusion"]["ids_sha256"]
            and not set(all_ids) & set(eval_ids), "Eval120 exclusion failure")
    lines, names = [], []
    for directory in (pilot, expansion):
        raw = (directory / "verified_targets.jsonl").read_bytes().splitlines(keepends=True)
        require(all(line.endswith(b"\n") for line in raw), "Source JSONL lacks terminal newline")
        lines.extend(raw)
        names.extend([directory.name] * len(raw))
    receipts = row_receipts(lines, names)
    ledger, totals, thread_count = audit_cost_ledger([pilot, expansion])
    per_task = [{"task_id": r["task_id"], "cohort": d.name, "verified": r["checks"]["verified"],
                 "failure_category": failure_category(r), "checks": r["checks"], "token_cost": r["token_cost"],
                 "audited_row_sha256": digest(r)} for d, cohort in zip((pilot, expansion), cohorts) for r in cohort[3]]
    unsolved = [r for r in per_task if not r["verified"]]
    categories = dict(Counter(r["failure_category"] for r in unsolved))
    cohort_tokens = {k: sum(c[2]["tokens"][k] for c in cohorts) for k in (*TOKEN_KEYS, "uncached_input_tokens")}
    summary = {"schema": "arc2-c5b-merged-summary-v1", "completed_ct": now(), "eligible_tasks": 162,
               "pilot": {"tasks": 50, "verified": len(p[4])}, "expansion": {"tasks": 112, "verified": len(e[4])},
               "verified_targets": len(receipts), "yield": len(receipts) / 162,
               "verified_training_pairs": sum(len(c[0]["tasks"][r["task_id"]]["train"]) for c in cohorts for r in c[4]),
               "verified_test_outputs": sum(len(r["predicted_test_outputs"]) for c in cohorts for r in c[4]),
               "failure_categories": categories, "unsolved_task_ids": [r["task_id"] for r in unsolved],
               "end_to_end_tokens_including_pilot_preparation": totals, "cohort_tokens": cohort_tokens,
               "output_tokens_per_verified_target": totals["output_tokens"] / len(receipts),
               "cohort_output_tokens_per_verified_target": cohort_tokens["output_tokens"] / len(receipts),
               "teacher_turns": len(ledger), "teacher_threads": thread_count,
               "independent_final_session_token_receipts_matched": thread_count,
               "incremental_paid_api_spend_usd": 0, "gpu_seconds": 0, "eval120_intersection": [],
               "host_checks_independently_reexecuted": len(receipts), "standalone_original_premise_audits": 40,
               "teacher_calls_after_gold_grading": 0}
    out.mkdir(parents=True, exist_ok=True)
    merged = out / "all_verified_targets.jsonl"
    payload = b"".join(lines)
    if merged.exists():
        require(merged.read_bytes() == payload, "Refusing to replace a different merged target set")
    temporary = merged.with_suffix(".jsonl.tmp")
    temporary.write_bytes(payload)
    temporary.replace(merged)
    write_jsonl(out / "all_task_results.jsonl", per_task)
    write_jsonl(out / "merged_cost_ledger.jsonl", ledger)
    write_json(out / "all_verified_summary.json", summary)
    manifest = {"schema": "arc2-c5b-merged-manifest-v1", "created_ct": now(), "split": "training",
                "target_file": str(merged), "target_file_sha256": file_hash(merged),
                "row_hash_definition": "row_sha256: canonical sorted compact UTF-8 JSON; row_bytes_sha256: raw line without LF",
                "verified_task_ids": [r["task_id"] for r in receipts],
                "verified_task_ids_sha256": digest([r["task_id"] for r in receipts]),
                "eligible_task_ids": all_ids, "eligible_task_ids_sha256": digest(all_ids),
                "dataset_sha256": p[1]["dataset_sha256"], "source": p[1]["source"],
                "source_snapshot_sha256": p[1]["source_snapshot_sha256"],
                "eval120_exclusion": p[1]["eval120_exclusion"], "rows": receipts, "summary": summary,
                "source_cohorts": [{"directory": str(d), "artifacts_sha256": {name: file_hash(d / name) for name in
                                    ("manifest.json", "summary.json", "verified_targets.jsonl", "audited_targets.jsonl",
                                     "GENERATION_COMPLETE.json", "generation_settings.json", "host/standalone_audit20.json",
                                     "host/cost_ledger.jsonl")}} for d in (pilot, expansion)],
                "merge_script_sha256": file_hash(__file__)}
    write_json(out / "all_verified_manifest.json", manifest)
    qa = {"audited_ct": now(), "passed": True, "summary": summary,
          "verified_file_sha256": file_hash(merged), "row_receipts_sha256": digest(receipts),
          "checks": ["frozen candidate/field/row hashes", "complete eligible coverage", "eval120 exclusion",
                     "standalone prompt/target alignment", "full fixture literal scan", "raw tool-free event receipts",
                     "independent accepted-program host execution", "cumulative CLI and final session token accounting"]}
    write_json(out / "merged_delivery_qa.json", qa)
    write_json(out / "DELIVERY.json", {"canonical_directory": str(out),
               "completion_receipt": "MERGE_COMPLETE.json", "manifest": "all_verified_manifest.json",
               "verified_targets": "all_verified_targets.jsonl", "verified_targets_count": len(receipts),
               "tasks": 162, "pilot_directory": str(pilot), "expansion_directory": str(expansion),
               "note": "C1 consumes the audited merged export; pilot50 is frozen and root-level earlier run artifacts preserve preparation."})
    write_json(out / "MERGE_COMPLETE.json", {"status": "complete", "completed_ct": now(),
               "verified_targets": len(receipts), "report_path": str(Path(__file__).resolve().parents[2] /
                "docs/experiments/teacher_expand_C5b_20261010.md"),
               "artifacts_sha256": {name: file_hash(out / name) for name in
                ("all_verified_targets.jsonl", "all_verified_manifest.json", "all_verified_summary.json",
                 "all_task_results.jsonl", "merged_cost_ledger.jsonl", "merged_delivery_qa.json", "DELIVERY.json")}})
    write_json(expansion / "COMPLETE.json", {"status": "complete", "completed_ct": now(),
               "verified_targets": len(e[4]), "tasks": 112,
               "artifacts_sha256": {name: file_hash(expansion / name) for name in
                ("manifest.json", "summary.json", "verified_targets.jsonl", "audited_targets.jsonl",
                 "GENERATION_COMPLETE.json", "generation_settings.json", "HOST_GRADING_STARTED.json",
                 "host/grades.jsonl", "host/cost_ledger.jsonl", "host/standalone_audit20.json")}})
    print(json.dumps({**summary, "all_verified_targets_sha256": file_hash(merged)}, indent=2))


if __name__ == "__main__":
    main()
