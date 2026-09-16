#!/usr/bin/env python3
"""Audit duplicate first-candidate training checks at the rescue boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_RUNS = (
    "opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260915_replication_20260915_v1",
)


def _is_tests_command(tool: dict[str, Any]) -> bool:
    if tool.get("name") != "bash":
        return False
    command = str((tool.get("arguments") or {}).get("command") or "")
    return "python3 tests.py" in command


def classify_first_command(tool: dict[str, Any]) -> str:
    """Classify command text only; never infer full-response or runtime equivalence."""
    if tool.get("name") != "bash":
        return "non_bash"
    command = str((tool.get("arguments") or {}).get("command") or "").strip()
    if command == "python3 tests.py":
        return "test_only_command"
    if re.fullmatch(r"python3 tests\.py 2>&1 \| head -[1-9][0-9]*", command):
        return "test_with_output_filter"
    if "tests.py" in command:
        return "mixed_or_unknown_test_command"
    return "other_bash"


def classify_event_message(event_path: Path, first_call_id: str | None) -> dict[str, Any]:
    """Classify the model message containing the repair stage's first tool call.

    OpenCode records a stable ``messageID`` on step, text, and tool events.  This
    lets us distinguish a response devoted only to reacquiring verifier output
    from a response that also performed useful work.  Missing logs stay unknown;
    they are never coerced to the favorable category.
    """
    unknown = {
        "event_log_available": False,
        "first_response_test_only": None,
        "first_response_tool_count": None,
        "first_response_text_chars": None,
        "first_response_source_mutation_before_test": None,
        "first_response_input_tokens": None,
        "first_response_output_tokens": None,
        "first_response_total_tokens": None,
    }
    if not first_call_id or not event_path.is_file():
        return unknown
    try:
        events = [json.loads(line) for line in event_path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return unknown
    target = next(
        (
            event
            for event in events
            if event.get("type") == "tool_use"
            and str((event.get("part") or {}).get("callID") or "") == first_call_id
        ),
        None,
    )
    message_id = str(((target or {}).get("part") or {}).get("messageID") or "")
    if not message_id:
        return unknown
    message_events = [
        event
        for event in events
        if str((event.get("part") or {}).get("messageID") or "") == message_id
    ]
    tools = [event for event in message_events if event.get("type") == "tool_use"]
    text_chars = sum(
        len(str((event.get("part") or {}).get("text") or "").strip())
        for event in message_events
        if event.get("type") == "text"
    )
    target_index = next(
        (index for index, event in enumerate(tools)
         if str((event.get("part") or {}).get("callID") or "") == first_call_id),
        None,
    )
    mutation_before = False
    if target_index is not None:
        for event in tools[:target_index]:
            part = event.get("part") or {}
            state = part.get("state") or {}
            command = str((state.get("input") or {}).get("command") or "")
            if part.get("tool") in {"write", "edit", "patch"} or (
                part.get("tool") == "bash" and "solver.py" in command
            ):
                mutation_before = True
    finish = next(
        (event for event in message_events if event.get("type") == "step_finish"),
        {},
    )
    tokens = ((finish.get("part") or {}).get("tokens") or {})
    test_only = bool(len(tools) == 1 and text_chars == 0 and not mutation_before)
    return {
        "event_log_available": True,
        "first_response_message_id": message_id,
        "first_response_test_only": test_only,
        "first_response_tool_count": len(tools),
        "first_response_text_chars": text_chars,
        "first_response_source_mutation_before_test": mutation_before,
        "first_response_input_tokens": tokens.get("input"),
        "first_response_output_tokens": tokens.get("output"),
        "first_response_total_tokens": tokens.get("total"),
    }


def audit(
    root: Path,
    run_ids: tuple[str, ...],
    *,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        run_root = (runs_root / run_id) if runs_root is not None else (root / "eval_out" / run_id)
        records_path = run_root / "text" / "pilot" / "records.json"
        payload = json.loads(records_path.read_text())
        seen_groups: set[str] = set()
        for record in payload.get("records") or []:
            group_id = str(record.get("task_group_id") or record.get("task_id"))
            if group_id in seen_groups:
                continue
            seen_groups.add(group_id)
            stages = {stage.get("name"): stage for stage in record.get("stages") or []}
            rescue = stages.get("no_write_rescue")
            repair = stages.get("first_candidate_thinking_repair")
            if not repair:
                continue
            first_candidate = ((rescue or {}).get("model_result") or {}).get(
                "first_candidate_stop"
            ) or {}
            journal = ((rescue or {}).get("model_result") or {}).get(
                "training_snapshot_journal"
            ) or []
            candidate_sha = first_candidate.get("source_sha256")
            journal_sha = journal[-1].get("solver_sha256") if journal else None
            first_tool = (repair.get("tool_trace") or [None])[0]
            trace = repair.get("tool_trace") or []
            second_tool = trace[1] if len(trace) > 1 else None
            usage = (repair.get("model_result") or {}).get("usage") or {}
            host_fixture = (record.get("audit") or {}).get("host_fixture") or {}
            expected_hashes = host_fixture.get("sha256") or {}
            workspace = Path(str(record.get("workspace") or ""))
            relevant_files = ("arc_data.json", "tests.py")
            actual_hashes = {}
            for name in relevant_files:
                path = workspace / name
                if path.is_file():
                    actual_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            relevant_fixture_match = bool(
                len(actual_hashes) == len(relevant_files)
                and all(actual_hashes.get(name) == expected_hashes.get(name) for name in relevant_files)
            )
            event_path = Path(str((repair.get("model_result") or {}).get("event_log") or ""))
            if not event_path.is_file():
                event_path = (
                    run_root / "text" / "pilot" / "scratch" / f"scratch_{group_id}"
                    / ".sandbox" / "first_candidate_thinking_repair.events.jsonl"
                )
            event_classification = classify_event_message(
                event_path,
                str((first_tool or {}).get("call_id") or "") or None,
            )
            rows.append(
                {
                    "run_id": run_id,
                    "task_id": record.get("task_id"),
                    "task_group_id": group_id,
                    "candidate_source_sha256": candidate_sha,
                    "host_check_source_sha256": journal_sha,
                    "host_check_source_matches_candidate": bool(
                        candidate_sha and journal_sha and candidate_sha == journal_sha
                    ),
                    "host_training_check_recorded": bool(journal),
                    "host_training_check_passed": (
                        bool(journal[-1].get("passed")) if journal else None
                    ),
                    "host_training_diagnostic_persisted": bool(
                        journal
                        and any(
                            key in journal[-1]
                            for key in ("stdout", "verifier_stdout", "diagnostic")
                        )
                    ),
                    "first_tool_name": first_tool.get("name") if first_tool else None,
                    "first_tool_command": (
                        (first_tool.get("arguments") or {}).get("command")
                        if first_tool
                        else None
                    ),
                    "first_tool_reran_tests": _is_tests_command(first_tool or {}),
                    "first_command_class": classify_first_command(first_tool or {}),
                    **event_classification,
                    "host_workspace_relevant_fixture_match": relevant_fixture_match,
                    "host_workspace_execution_equivalent": None,
                    "first_tool_output_chars": (
                        len(str(first_tool.get("output") or "")) if first_tool else None
                    ),
                    "second_tool_name": second_tool.get("name") if second_tool else None,
                    "repair_seconds": repair.get("seconds"),
                    "repair_steps": usage.get("steps"),
                    "repair_input_tokens": usage.get("input_tokens"),
                    "repair_output_tokens": usage.get("output_tokens"),
                }
            )

    reruns = [row for row in rows if row["first_tool_reran_tests"]]
    classified_reruns = [row for row in reruns if row["first_response_test_only"] is not None]
    test_only_responses = [row for row in reruns if row["first_response_test_only"] is True]
    repair_input_tokens = sum(int(row["repair_input_tokens"] or 0) for row in rows)
    repair_output_tokens = sum(int(row["repair_output_tokens"] or 0) for row in rows)
    test_only_input_tokens = sum(
        int(row["first_response_input_tokens"] or 0) for row in test_only_responses
    )
    test_only_output_tokens = sum(
        int(row["first_response_output_tokens"] or 0) for row in test_only_responses
    )
    actions = Counter(
        "tests.py"
        if row["first_tool_reran_tests"]
        else str(row["first_tool_name"] or "none")
        for row in rows
    )
    return {
        "schema": "opencode-rescue-duplicate-verifier-audit-v1",
        "run_ids": list(run_ids),
        "unique_repair_task_groups": len(rows),
        "repairs_with_prior_host_training_check": sum(
            bool(row["host_training_check_recorded"]) for row in rows
        ),
        "repairs_with_source_matched_host_training_check": sum(
            bool(row["host_check_source_matches_candidate"]) for row in rows
        ),
        "repairs_with_persisted_host_diagnostic": sum(
            bool(row["host_training_diagnostic_persisted"]) for row in rows
        ),
        "repairs_with_current_workspace_training_fixture_match": sum(
            bool(row["host_workspace_relevant_fixture_match"]) for row in rows
        ),
        "first_action_reran_tests": len(reruns),
        "first_action_reran_tests_fraction": len(reruns) / len(rows) if rows else None,
        "first_action_categories": dict(sorted(actions.items())),
        "first_command_categories": dict(sorted(Counter(
            row["first_command_class"] for row in rows
        ).items())),
        "rerun_event_logs_available": sum(bool(row["event_log_available"]) for row in reruns),
        "rerun_first_responses_classified": len(classified_reruns),
        "rerun_test_only_model_responses": len(test_only_responses),
        "rerun_test_only_model_response_fraction": (
            len(test_only_responses) / len(classified_reruns) if classified_reruns else None
        ),
        "rerun_test_only_input_tokens": test_only_input_tokens,
        "rerun_test_only_output_tokens": test_only_output_tokens,
        "all_repair_input_tokens": repair_input_tokens,
        "all_repair_output_tokens": repair_output_tokens,
        "rerun_test_only_fraction_of_repair_reported_tokens": (
            (test_only_input_tokens + test_only_output_tokens)
            / (repair_input_tokens + repair_output_tokens)
            if repair_input_tokens + repair_output_tokens
            else None
        ),
        "classification_limit": (
            "Event logs establish message grouping when available. Host/workspace execution "
            "equivalence remains unknown, so test-only responses are potential rather than "
            "proven removable turns."
        ),
        "rerun_diagnostic_chars_sum": sum(
            int(row["first_tool_output_chars"] or 0) for row in reruns
        ),
        "rerun_diagnostic_chars_mean": (
            sum(int(row["first_tool_output_chars"] or 0) for row in reruns) / len(reruns)
            if reruns
            else None
        ),
        "action_after_rerun_categories": dict(
            sorted(Counter(str(row["second_tool_name"] or "none") for row in reruns).items())
        ),
        "observed_fact": (
            "The host had already executed tests.py against the exact first-candidate "
            "source before every repair stage, but persisted no diagnostic text. Most "
            "repair stages used their first model-directed tool action to run tests.py again."
        ),
        "mechanism_hypothesis": (
            "Appending the already-computed, training-only diagnostic and its immutable "
            "source hash to the existing repair prompt may remove one tool/result round."
        ),
        "smallest_intervention": (
            "Persist bounded verifier stdout in the first-candidate journal and append it "
            "to only the existing first-candidate repair prompt when its source hash matches."
        ),
        "falsifying_experiment": (
            "A frozen control/treatment pair at the selected rescue baseline; reject if the "
            "treatment does not reduce repair first-action test reruns and whole-panel charged "
            "work without lowering correct outputs per charged hour."
        ),
        "cost_limits": (
            "The journal's elapsed_seconds is time since stage start, not verifier duration. "
            "Tool traces lack per-call timestamps, so this audit establishes one potentially "
            "avoidable request/tool round, not its exact wall-time or token cost."
        ),
        "task_rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", action="append", dest="run_ids")
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/experiments/opencode_rescue_duplicate_verifier_audit_20260915.json"),
    )
    args = parser.parse_args()
    run_ids = tuple(args.run_ids or DEFAULT_RUNS)
    result = audit(args.root, run_ids, runs_root=args.runs_root)
    output = args.output if args.output.is_absolute() else args.root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(output)


if __name__ == "__main__":
    main()
