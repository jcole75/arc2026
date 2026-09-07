#!/usr/bin/env python3
"""Replay historical solver edits and score an earliest-training-pass stop policy.

This is a host-only counterfactual audit.  Model event logs are replayed only to
recover solver.py bytes.  Public evaluation solutions are loaded after recovery
and are never written into an agent workspace or used to choose a solver.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402
from src.modules import opencode_arc_runner as harness  # noqa: E402


STAGE_FILES = ("solver.events.jsonl", "no_write_rescue.events.jsonl")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return sha256_bytes(encoded)


def list_schedule_makespan(
    task_ids: list[str], durations: dict[str, float], concurrency: int
) -> float:
    workers = [0.0] * concurrency
    heapq.heapify(workers)
    for task_id in task_ids:
        available = heapq.heappop(workers)
        heapq.heappush(workers, available + durations[task_id])
    return max(workers)


def event_timestamp(event: dict[str, Any]) -> int:
    state = (event.get("part") or {}).get("state") or {}
    timing = state.get("time") or {}
    return int(timing.get("end") or event.get("timestamp") or 0)


def event_message_id(event: dict[str, Any]) -> str | None:
    value = (event.get("part") or {}).get("messageID")
    return str(value) if value is not None else None


def solver_path(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    return Path(value).name == "solver.py"


def apply_edit(source: str, arguments: dict[str, Any]) -> str:
    old = arguments.get("oldString")
    new = arguments.get("newString")
    if not isinstance(old, str) or not isinstance(new, str) or not old:
        raise ValueError("malformed OpenCode edit")
    count = source.count(old)
    replace_all = bool(arguments.get("replaceAll"))
    if replace_all:
        if count < 1:
            raise ValueError("replaceAll oldString absent from reconstructed solver")
        return source.replace(old, new)
    if count != 1:
        raise ValueError(f"non-unique OpenCode edit oldString count: {count}")
    return source.replace(old, new, 1)


def mutation_states(  # noqa: PLR0912
    task_events_root: Path,
) -> tuple[list[dict[str, Any]], list[str], dict[str, list[dict[str, Any]]]]:
    events_by_stage: dict[str, list[dict[str, Any]]] = {}
    all_events: list[tuple[int, int, dict[str, Any]]] = []
    for stage_index, filename in enumerate(STAGE_FILES):
        path = task_events_root / ".sandbox" / filename
        if not path.is_file():
            continue
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        events_by_stage[filename] = events
        all_events.extend((stage_index, index, event) for index, event in enumerate(events))

    source = harness.SOLVER_STUB
    states: list[dict[str, Any]] = []
    unsupported: list[str] = []
    for stage_index, index, event in sorted(
        all_events, key=lambda row: (row[0], event_timestamp(row[2]), row[1])
    ):
        if event.get("type") != "tool_use":
            continue
        part = event.get("part") or {}
        state = part.get("state") or {}
        if state.get("status") != "completed":
            continue
        tool = str(part.get("tool") or "")
        arguments = state.get("input") or {}
        if not isinstance(arguments, dict):
            continue
        path = arguments.get("filePath") or arguments.get("path")
        changed = False
        if tool == "write" and solver_path(path):
            content = arguments.get("content")
            if not isinstance(content, str):
                raise ValueError("solver write lacks string content")
            source = content
            changed = True
        elif tool == "edit" and solver_path(path):
            source = apply_edit(source, arguments)
            changed = True
        elif tool in {"patch", "apply_patch"} and "solver.py" in json.dumps(arguments):
            unsupported.append(f"unsupported solver mutation tool: {tool}")
        elif tool == "bash":
            command = str(arguments.get("command") or "")
            if re.search(r"(?:>|tee\s+)\s*(?:/workspace/)?solver\.py\b", command):
                unsupported.append("unreplayed shell mutation of solver.py")
        if changed:
            states.append(
                {
                    "stage_index": stage_index,
                    "stage_file": STAGE_FILES[stage_index],
                    "event_index": index,
                    "event_timestamp_ms": event_timestamp(event),
                    "message_id": event_message_id(event),
                    "tool": tool,
                    "source": source,
                    "source_sha256": sha256_bytes(source.encode()),
                    "source_bytes": len(source.encode()),
                }
            )
    return states, unsupported, events_by_stage


def score_candidates(candidates: Any, gold: list[Any]) -> dict[str, Any]:
    values = candidates if isinstance(candidates, list) else []
    hits = [
        index < len(values) and values[index] == expected
        for index, expected in enumerate(gold)
    ]
    return {
        "query_count": len(gold),
        "query_hits": sum(hits),
        "official_points": sum(hits) / len(gold),
        "exact": all(hits),
    }


def output_tokens_after_message(
    events: list[dict[str, Any]], message_id: str | None
) -> int:
    if message_id is None:
        return 0
    matched = False
    total = 0
    for event in events:
        if event.get("type") != "step_finish":
            continue
        part = event.get("part") or {}
        current = str(part.get("messageID")) if part.get("messageID") is not None else None
        if current == message_id:
            matched = True
            continue
        if matched:
            total += int((part.get("tokens") or {}).get("output") or 0)
    return total


def estimated_saved_seconds(
    record: dict[str, Any], state: dict[str, Any], events: list[dict[str, Any]]
) -> float:
    if not events:
        return 0.0
    stage_index = int(state["stage_index"])
    stages = list(record.get("stages") or [])
    if stage_index >= len(stages):
        return 0.0
    stage_started_ms = min(
        int(event.get("timestamp") or 0)
        for event in events
        if int(event.get("timestamp") or 0) > 0
    )
    pass_offset = max(
        0.0,
        (int(state["event_timestamp_ms"]) + 750 - stage_started_ms) / 1000.0,
    )
    current_remaining = max(0.0, float(stages[stage_index].get("seconds") or 0) - pass_offset)
    later_stages = sum(float(stage.get("seconds") or 0) for stage in stages[stage_index + 1 :])
    return current_remaining + later_stages


def evaluate_source(
    source: str,
    task: dict[str, Any],
    scratch: Path,
) -> dict[str, Any]:
    if scratch.exists():
        shutil.rmtree(scratch)
    harness.seed_task_code_workspace(
        task,
        scratch,
        base_url="http://127.0.0.1:1",
        model_id="counterfactual-no-model",
        include_test_inputs=False,
    )
    (scratch / "tests.py").write_text(
        protocol.DETAILED_TRAIN_ONLY_TESTS.replace("__ARC_ROOT__", str(ROOT))
    )
    (scratch / "solver.py").write_text(source)
    fixture = protocol.create_host_fixture(scratch)
    return protocol.execute_task_solver(
        scratch,
        bwrap_bin="/usr/bin/bwrap",
        sandbox=True,
        sandbox_network_mode="isolated",
        host_fixture=fixture,
        test_inputs=[pair["input"] for pair in task.get("test", [])],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-root", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--arm-timing", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records_payload = load(args.records)
    records = records_payload.get("records") or []
    records_by_task: dict[str, dict[str, Any]] = {}
    for record in records:
        records_by_task.setdefault(str(record["task_id"]), record)
    challenges = load(args.challenges)
    solutions = load(args.solutions)
    event_files = [
        {
            "path": str(path.relative_to(args.events_root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_bytes(path.read_bytes()),
        }
        for path in sorted(args.events_root.rglob("*.events.jsonl"))
    ]
    task_rows: list[dict[str, Any]] = []
    temporary_root = Path(tempfile.mkdtemp(prefix="verified-stop-counterfactual-"))
    try:
        for task_id in sorted(records_by_task):
            record = records_by_task[task_id]
            task_root = args.events_root / f"scratch_{task_id}"
            states, unsupported, events_by_stage = mutation_states(task_root)
            row: dict[str, Any] = {
                "task_id": task_id,
                "mutation_count": len(states),
                "unsupported_mutations": unsupported,
                "first_training_pass": None,
            }
            if unsupported:
                task_rows.append(row)
                continue
            for state in states:
                result = evaluate_source(
                    str(state["source"]),
                    challenges[task_id],
                    temporary_root / task_id,
                )
                if not result.get("training_ok"):
                    continue
                stage_events = events_by_stage.get(str(state["stage_file"]), [])
                score = score_candidates(result.get("candidates"), solutions[task_id])
                row["first_training_pass"] = {
                    key: value for key, value in state.items() if key != "source"
                }
                row["first_training_pass"].update(
                    {
                        "host_execution_error": result.get("error"),
                        "counterfactual": score,
                        "estimated_saved_seconds": round(
                            estimated_saved_seconds(record, state, stage_events), 3
                        ),
                        "conservative_saved_output_tokens": output_tokens_after_message(
                            stage_events, state.get("message_id")
                        ),
                        "matches_final_solver_sha256": (
                            state["source_sha256"]
                            == sha256_bytes(str(record.get("solver_source_final") or "").encode())
                        ),
                    }
                )
                break
            task_rows.append(row)
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)

    current_scores = []
    counterfactual_scores = []
    for row in task_rows:
        task_id = str(row["task_id"])
        record_rows = [record for record in records if str(record["task_id"]) == task_id]
        gold = solutions[task_id]
        current = score_candidates(
            [record.get("attempt_1") for record in sorted(record_rows, key=lambda x: x["test_index"])],
            gold,
        )
        first = row.get("first_training_pass")
        counterfactual = first["counterfactual"] if first else current
        current_scores.append(current)
        counterfactual_scores.append(counterfactual)

    priority_order = sorted(
        records_by_task,
        key=lambda task_id: (
            int(records_by_task[task_id].get("fallback_priority") or 0),
            task_id,
        ),
    )
    current_durations = {
        task_id: float(records_by_task[task_id].get("seconds") or 0)
        for task_id in priority_order
    }
    saved_durations = {
        str(row["task_id"]): float(
            (row.get("first_training_pass") or {}).get("estimated_saved_seconds") or 0
        )
        for row in task_rows
    }
    counterfactual_durations = {
        task_id: max(0.0, current_durations[task_id] - saved_durations[task_id])
        for task_id in priority_order
    }
    concurrency = int(records_payload.get("metadata", {}).get("concurrency") or 8)
    current_makespan = list_schedule_makespan(
        priority_order, current_durations, concurrency
    )
    counterfactual_makespan = list_schedule_makespan(
        priority_order, counterfactual_durations, concurrency
    )
    makespan_ratio = (
        counterfactual_makespan / current_makespan if current_makespan else 1.0
    )
    actual_wall_seconds = None
    if args.arm_timing is not None:
        timing = load(args.arm_timing)
        actual_wall_seconds = float(timing.get("wall_seconds") or 0)
    projected_wall_seconds = (
        actual_wall_seconds * makespan_ratio
        if actual_wall_seconds is not None
        else None
    )
    current_output_tokens = sum(
        sum(
            int((stage.get("model_result") or {}).get("usage", {}).get("output_tokens") or 0)
            for stage in record.get("stages") or []
        )
        for record in records_by_task.values()
    )
    saved_output_tokens = sum(
        int(
            (row.get("first_training_pass") or {}).get(
                "conservative_saved_output_tokens"
            )
            or 0
        )
        for row in task_rows
    )

    report = {
        "format_version": 1,
        "protocol": "qwen38-earliest-training-pass-host-counterfactual-v1",
        "status": "passed" if not any(row["unsupported_mutations"] for row in task_rows) else "incomplete",
        "label_safety": {
            "event_replay_uses_model_visible_history_only": True,
            "solver_selection_uses_training_pairs_only": True,
            "solutions_loaded_after_solver_recovery_for_host_scoring_only": True,
            "solutions_exposed_to_agent": False,
            "test_inputs_executed_by_host_sandbox_only": True,
        },
        "inputs": {
            "records": str(args.records),
            "records_sha256": sha256_bytes(args.records.read_bytes()),
            "events_root": str(args.events_root),
            "event_file_count": len(event_files),
            "event_files": event_files,
            "event_manifest_sha256": canonical_sha256(event_files),
            "challenges": str(args.challenges),
            "challenges_sha256": sha256_bytes(args.challenges.read_bytes()),
            "solutions": str(args.solutions),
            "solutions_sha256": sha256_bytes(args.solutions.read_bytes()),
            "arm_timing": str(args.arm_timing) if args.arm_timing else None,
            "arm_timing_sha256": (
                sha256_bytes(args.arm_timing.read_bytes()) if args.arm_timing else None
            ),
            "analyzer_sha256": sha256_bytes(Path(__file__).read_bytes()),
            "protocol_sha256": sha256_bytes(Path(protocol.__file__).read_bytes()),
            "harness_sha256": sha256_bytes(Path(harness.__file__).read_bytes()),
        },
        "summary": {
            "task_count": len(task_rows),
            "tasks_with_training_pass": sum(bool(row.get("first_training_pass")) for row in task_rows),
            "unsupported_task_count": sum(bool(row["unsupported_mutations"]) for row in task_rows),
            "current_official_points": sum(row["official_points"] for row in current_scores),
            "counterfactual_official_points": sum(
                row["official_points"] for row in counterfactual_scores
            ),
            "current_exact_tasks": sum(row["exact"] for row in current_scores),
            "counterfactual_exact_tasks": sum(row["exact"] for row in counterfactual_scores),
            "estimated_saved_task_seconds": round(
                sum(
                    float((row.get("first_training_pass") or {}).get("estimated_saved_seconds") or 0)
                    for row in task_rows
                ),
                3,
            ),
            "current_aggregate_task_seconds": round(sum(current_durations.values()), 3),
            "counterfactual_aggregate_task_seconds": round(
                sum(counterfactual_durations.values()), 3
            ),
            "estimated_task_seconds_reduction_fraction": round(
                1 - sum(counterfactual_durations.values()) / sum(current_durations.values()),
                6,
            ),
            "concurrency": concurrency,
            "simulated_current_makespan_seconds": round(current_makespan, 3),
            "simulated_counterfactual_makespan_seconds": round(
                counterfactual_makespan, 3
            ),
            "simulated_makespan_reduction_fraction": round(1 - makespan_ratio, 6),
            "actual_wall_seconds": actual_wall_seconds,
            "projected_counterfactual_wall_seconds": (
                round(projected_wall_seconds, 3)
                if projected_wall_seconds is not None
                else None
            ),
            "projected_counterfactual_points_per_hour": (
                round(
                    sum(row["official_points"] for row in counterfactual_scores)
                    / projected_wall_seconds
                    * 3600,
                    6,
                )
                if projected_wall_seconds
                else None
            ),
            "current_output_tokens": current_output_tokens,
            "conservative_saved_output_tokens": saved_output_tokens,
            "conservative_output_token_reduction_fraction": round(
                saved_output_tokens / current_output_tokens, 6
            )
            if current_output_tokens
            else 0.0,
        },
        "tasks": task_rows,
    }
    atomic_json(args.output, report)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
