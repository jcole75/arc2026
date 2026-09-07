#!/usr/bin/env python3
"""Build a label-safe OpenCode state/action journal from saved event streams.

The journal is behavior-neutral: it reconstructs actions that already happened
and verifies solver states only against supplied training demonstrations.  It
does not accept a solutions file and never executes a test input.
"""

from __future__ import annotations

import argparse
import hashlib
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


DEFAULT_STAGE_FILES = (
    "solver.events.jsonl",
    "no_write_rescue.events.jsonl",
    "reconciliation.events.jsonl",
)
SHELL_SOLVER_MUTATION = re.compile(r"(?:>|>>|tee\s+(?:-a\s+)?)\s*(?:/workspace/|\./)?solver\.py\b")
MISMATCH = re.compile(
    r"training pair (?P<pair>\d+): MISMATCH matched=(?P<matched>\d+)/"
    r"(?P<total>\d+) accuracy=(?P<accuracy>[0-9.]+)"
)
SHAPE = re.compile(r"training pair (?P<pair>\d+): SHAPE\b")
ERROR = re.compile(r"training pair (?P<pair>\d+): ERROR\b")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(encoded)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    pending.replace(path)


def event_timestamp(event: dict[str, Any]) -> int:
    state = (event.get("part") or {}).get("state") or {}
    timing = state.get("time") or {}
    return int(timing.get("end") or event.get("timestamp") or 0)


def event_message_id(event: dict[str, Any]) -> str | None:
    value = (event.get("part") or {}).get("messageID")
    return str(value) if value is not None else None


def solver_path(value: Any) -> bool:
    return isinstance(value, str) and Path(value).name == "solver.py"


def apply_edit(source: str, arguments: dict[str, Any]) -> str:
    old = arguments.get("oldString")
    new = arguments.get("newString")
    if not isinstance(old, str) or not isinstance(new, str) or not old:
        raise ValueError("malformed OpenCode edit")
    count = source.count(old)
    if bool(arguments.get("replaceAll")):
        if count < 1:
            raise ValueError("replaceAll oldString absent from reconstructed solver")
        return source.replace(old, new)
    if count != 1:
        raise ValueError(f"non-unique OpenCode edit oldString count: {count}")
    return source.replace(old, new, 1)


def read_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        event = json.loads(line)
        if not isinstance(event, dict):
            raise ValueError(f"non-object event at {path}:{line_number}")
        events.append(event)
    return events


def turn_usage(events: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    usage: dict[str, dict[str, int]] = {}
    for event in events:
        if event.get("type") != "step_finish":
            continue
        message_id = event_message_id(event)
        if message_id is None:
            continue
        tokens = (event.get("part") or {}).get("tokens") or {}
        usage[message_id] = {
            "input_tokens": int(tokens.get("input") or 0),
            "output_tokens": int(tokens.get("output") or 0),
            "reasoning_tokens": int(tokens.get("reasoning") or 0),
        }
    return usage


def compact_action(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if tool == "write":
        content = arguments.get("content")
        return {
            "file": arguments.get("filePath") or arguments.get("path"),
            "content": content if isinstance(content, str) else None,
        }
    if tool == "edit":
        return {
            "file": arguments.get("filePath") or arguments.get("path"),
            "old_string": arguments.get("oldString"),
            "new_string": arguments.get("newString"),
            "replace_all": bool(arguments.get("replaceAll")),
        }
    if tool == "read":
        return {"file": arguments.get("filePath") or arguments.get("path")}
    if tool == "bash":
        return {
            "command": arguments.get("command"),
            "workdir": arguments.get("workdir"),
        }
    return {"arguments_sha256": canonical_sha256(arguments)}


def parse_training_vector(stdout: str, stderr: str, *, returncode: int, pair_count: int) -> dict[str, Any]:
    rows = [
        {
            "pair_index": index,
            "status": "pass",
            "cell_accuracy": 1.0,
        }
        for index in range(pair_count)
    ]
    combined = f"{stdout}\n{stderr}"
    for line in combined.splitlines():
        match = MISMATCH.search(line)
        if match:
            index = int(match.group("pair"))
            if index < pair_count:
                rows[index] = {
                    "pair_index": index,
                    "status": "mismatch",
                    "cell_accuracy": float(match.group("accuracy")),
                    "matched_cells": int(match.group("matched")),
                    "total_cells": int(match.group("total")),
                }
            continue
        match = SHAPE.search(line)
        if match:
            index = int(match.group("pair"))
            if index < pair_count:
                rows[index] = {
                    "pair_index": index,
                    "status": "shape_error",
                    "cell_accuracy": 0.0,
                }
            continue
        match = ERROR.search(line)
        if match:
            index = int(match.group("pair"))
            if index < pair_count:
                rows[index] = {
                    "pair_index": index,
                    "status": "runtime_error",
                    "cell_accuracy": 0.0,
                }
    passed = (
        returncode == 0 and "TRAINING_ONLY_VERIFICATION=true" in stdout and all(row["status"] == "pass" for row in rows)
    )
    if returncode != 0 and all(row["status"] == "pass" for row in rows):
        rows = [
            {"pair_index": index, "status": "unclassified_failure", "cell_accuracy": 0.0} for index in range(pair_count)
        ]
    mean_cell_accuracy = sum(float(row["cell_accuracy"]) for row in rows) / max(1, pair_count)
    return {
        "passed": passed,
        "pair_count": pair_count,
        "pair_passes": sum(row["status"] == "pass" for row in rows),
        "mean_pair_cell_accuracy": round(mean_cell_accuracy, 8),
        "pairs": rows,
        "returncode": returncode,
        "training_only_marker": "TRAINING_ONLY_VERIFICATION=true" in stdout,
        "diagnostic_sha256": sha256_bytes(combined.encode()),
    }


def verify_source(
    source: str,
    *,
    task: dict[str, Any],
    task_id: str,
    scratch_root: Path,
    bwrap_bin: str,
) -> dict[str, Any]:
    workspace = scratch_root / task_id
    if workspace.exists():
        shutil.rmtree(workspace)
    projected_task = {"train": task.get("train") or [], "test": []}
    harness.seed_task_code_workspace(
        projected_task,
        workspace,
        base_url="http://127.0.0.1:1",
        model_id="journal-no-model",
        include_test_inputs=False,
    )
    (workspace / "tests.py").write_text(
        protocol.DETAILED_TRAIN_ONLY_TESTS.replace("__ARC_ROOT__", str(ROOT)),
        encoding="utf-8",
    )
    (workspace / "solver.py").write_text(source, encoding="utf-8")
    result = protocol._run_solver_command(
        workspace,
        ["/usr/bin/python3", "tests.py"],
        bwrap_bin=bwrap_bin,
        sandbox=True,
        sandbox_network_mode="isolated",
        timeout_s=15,
    )
    return parse_training_vector(
        result.stdout,
        result.stderr,
        returncode=result.returncode,
        pair_count=len(projected_task["train"]),
    )


def observation_summary(tool: str, state: dict[str, Any]) -> dict[str, Any]:
    output = str(state.get("output") or "")
    value = {
        "status": state.get("status"),
        "output_bytes": len(output.encode()),
        "output_sha256": sha256_bytes(output.encode()),
    }
    if tool == "bash":
        metadata = state.get("metadata") or {}
        value["exit_code"] = metadata.get("exit")
        value["output_tail"] = output[-2000:]
    return value


def process_task(  # noqa: PLR0912, PLR0915
    *,
    task_id: str,
    task_root: Path,
    task: dict[str, Any],
    stage_files: tuple[str, ...],
    output_root: Path,
    scratch_root: Path,
    bwrap_bin: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
]:
    stage_events: list[tuple[int, int, dict[str, Any]]] = []
    input_files: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    for stage_index, filename in enumerate(stage_files):
        path = task_root / ".sandbox" / filename
        if not path.is_file():
            continue
        events = read_events(path)
        all_events.extend(events)
        input_files.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
        stage_events.extend((stage_index, index, event) for index, event in enumerate(events))

    projected_task = {"train": task.get("train") or []}
    task_state_sha256 = canonical_sha256(projected_task)
    source = harness.SOLVER_STUB
    source_cache: dict[str, dict[str, Any]] = {}

    def cached_verifier(value: str) -> tuple[str, dict[str, Any]]:
        source_sha = sha256_bytes(value.encode())
        if source_sha not in source_cache:
            vector = verify_source(
                value,
                task=task,
                task_id=task_id,
                scratch_root=scratch_root,
                bwrap_bin=bwrap_bin,
            )
            source_cache[source_sha] = vector
            state_path = output_root / "solver_states" / task_id / f"{source_sha}.py"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            if not state_path.exists():
                state_path.write_text(value, encoding="utf-8")
        return source_sha, source_cache[source_sha]

    usage_by_message = turn_usage(all_events)
    actions: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    before_sha, before_vector = cached_verifier(source)
    turn_action_counts: dict[str, int] = {}
    for stage_index, event_index, event in sorted(
        stage_events, key=lambda row: (row[0], event_timestamp(row[2]), row[1])
    ):
        if event.get("type") != "tool_use":
            continue
        part = event.get("part") or {}
        state = part.get("state") or {}
        if state.get("status") != "completed":
            continue
        arguments = state.get("input") or {}
        if not isinstance(arguments, dict):
            arguments = {}
        tool = str(part.get("tool") or "unknown")
        call_id = part.get("callID")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError(f"completed tool event lacks callID: {task_id} {stage_files[stage_index]}:{event_index}")
        message_id = event_message_id(event)
        message_key = message_id or f"no-message-{stage_index}-{event_index}"
        turn_index = turn_action_counts.get(message_key, 0)
        turn_action_counts[message_key] = turn_index + 1
        before_source = source
        before_sha, before_vector = cached_verifier(before_source)
        mutation = False
        mutation_error = None
        path = arguments.get("filePath") or arguments.get("path")
        try:
            if tool == "write" and solver_path(path):
                content = arguments.get("content")
                if not isinstance(content, str):
                    raise ValueError("solver write lacks string content")
                source = content
                mutation = True
            elif tool == "edit" and solver_path(path):
                source = apply_edit(source, arguments)
                mutation = True
            elif tool in {"patch", "apply_patch"} and "solver.py" in json.dumps(arguments):
                raise ValueError(f"unsupported solver mutation tool: {tool}")
            elif tool == "bash" and SHELL_SOLVER_MUTATION.search(str(arguments.get("command") or "")):
                raise ValueError("unreplayed shell mutation of solver.py")
        except ValueError as exc:
            mutation_error = str(exc)
            unsupported.append(
                {
                    "stage_file": stage_files[stage_index],
                    "event_index": event_index,
                    "tool": tool,
                    "error": mutation_error,
                }
            )

        after_sha, after_vector = cached_verifier(source)
        before_state_key = canonical_sha256(
            {
                "task_state_sha256": task_state_sha256,
                "solver_sha256": before_sha,
                "verifier": before_vector,
            }
        )
        after_state_key = canonical_sha256(
            {
                "task_state_sha256": task_state_sha256,
                "solver_sha256": after_sha,
                "verifier": after_vector,
            }
        )
        actions.append(
            {
                "task_id": task_id,
                "task_state_sha256": task_state_sha256,
                "stage_index": stage_index,
                "stage_file": stage_files[stage_index],
                "event_index": event_index,
                "timestamp_ms": event_timestamp(event),
                "message_id": message_id,
                "call_id": call_id,
                "turn_action_index": turn_index,
                "tool": tool,
                "action": compact_action(tool, arguments),
                "action_sha256": canonical_sha256({"tool": tool, "arguments": arguments}),
                "observation": observation_summary(tool, state),
                "turn_usage": usage_by_message.get(message_id or ""),
                "turn_usage_shared_across_actions": message_id is not None,
                "mutation": mutation,
                "mutation_error": mutation_error,
                "state_before": {
                    "state_key_sha256": before_state_key,
                    "solver_sha256": before_sha,
                    "solver_bytes": len(before_source.encode()),
                    "verifier": before_vector,
                },
                "state_after": {
                    "state_key_sha256": after_state_key,
                    "solver_sha256": after_sha,
                    "solver_bytes": len(source.encode()),
                    "verifier": after_vector,
                },
            }
        )

    actions_by_turn: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for action in actions:
        message_id = action.get("message_id")
        if message_id is None:
            continue
        actions_by_turn.setdefault((int(action["stage_index"]), str(message_id)), []).append(action)
    tool_calls_by_turn: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for stage_index, event_index, event in sorted(
        stage_events, key=lambda row: (row[0], event_timestamp(row[2]), row[1])
    ):
        if event.get("type") != "tool_use":
            continue
        part = event.get("part") or {}
        message_id = event_message_id(event)
        call_id = part.get("callID")
        if message_id is None or not isinstance(call_id, str) or not call_id:
            raise ValueError(f"tool event lacks messageID/callID: {task_id} {stage_files[stage_index]}:{event_index}")
        state = part.get("state") or {}
        tool_calls_by_turn.setdefault((stage_index, message_id), []).append(
            {
                "call_id": call_id,
                "tool": str(part.get("tool") or "unknown"),
                "status": state.get("status"),
                "event_index": event_index,
            }
        )
    turns: list[dict[str, Any]] = []
    for stage_index, event_index, event in sorted(
        stage_events, key=lambda row: (row[0], event_timestamp(row[2]), row[1])
    ):
        if event.get("type") != "step_finish":
            continue
        message_id = event_message_id(event)
        related = actions_by_turn.get((stage_index, message_id), []) if message_id is not None else []
        turn_tool_calls = tool_calls_by_turn.get((stage_index, message_id), []) if message_id is not None else []
        tokens = (event.get("part") or {}).get("tokens") or {}
        turns.append(
            {
                "task_id": task_id,
                "stage_index": stage_index,
                "stage_file": stage_files[stage_index],
                "event_index": event_index,
                "timestamp_ms": event_timestamp(event),
                "message_id": message_id,
                "finish_reason": (event.get("part") or {}).get("reason"),
                "tokens": {
                    "input_tokens": int(tokens.get("input") or 0),
                    "output_tokens": int(tokens.get("output") or 0),
                    "reasoning_tokens": int(tokens.get("reasoning") or 0),
                },
                "completed_actions": len(related),
                "tool_calls": turn_tool_calls,
                "tool_call_ids": [row["call_id"] for row in turn_tool_calls],
                "action_sha256s": [row["action_sha256"] for row in related],
                "solver_mutations": sum(row["mutation"] for row in related),
                "state_before": related[0]["state_before"] if related else None,
                "state_after": related[-1]["state_after"] if related else None,
            }
        )

    task_summary = {
        "task_id": task_id,
        "task_state_sha256": task_state_sha256,
        "training_pairs": len(projected_task["train"]),
        "input_event_files": input_files,
        "completed_actions": len(actions),
        "tool_calls": sum(len(row["tool_call_ids"]) for row in turns),
        "model_turns": len(turns),
        "turns_without_actions": sum(not row["completed_actions"] for row in turns),
        "turn_input_tokens": sum(row["tokens"]["input_tokens"] for row in turns),
        "turn_output_tokens": sum(row["tokens"]["output_tokens"] for row in turns),
        "turn_reasoning_tokens": sum(row["tokens"]["reasoning_tokens"] for row in turns),
        "solver_mutations": sum(row["mutation"] for row in actions),
        "unique_solver_states": len(source_cache),
        "ever_training_passed": any(value["passed"] for value in source_cache.values()),
        "unsupported_mutations": unsupported,
    }
    return actions, turns, task_summary, unsupported


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument("--stage-file", action="append", dest="stage_files")
    args = parser.parse_args()

    if args.output_root.exists():
        raise SystemExit(f"output root already exists: {args.output_root}")
    if not Path(args.bwrap_bin).is_file():
        raise SystemExit(f"bubblewrap binary missing: {args.bwrap_bin}")
    challenges = load(args.challenges)
    if not isinstance(challenges, dict):
        raise SystemExit("challenges must be a task-id object")
    stage_files = tuple(args.stage_files or DEFAULT_STAGE_FILES)
    task_roots = sorted(path for path in args.events_root.glob("scratch_*") if path.is_dir())
    if not task_roots:
        raise SystemExit("no scratch_* task roots found")

    args.output_root.mkdir(parents=True)
    provenance_root = args.output_root / "provenance"
    provenance_root.mkdir()
    builder_path = Path(__file__).resolve()
    protocol_path = Path(protocol.__file__).resolve()
    harness_path = Path(harness.__file__).resolve()
    shutil.copy2(builder_path, provenance_root / builder_path.name)
    shutil.copy2(protocol_path, provenance_root / protocol_path.name)
    shutil.copy2(harness_path, provenance_root / harness_path.name)
    scratch_root = Path(tempfile.mkdtemp(prefix="opencode-journal-"))
    journal: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    task_summaries: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    try:
        for task_root in task_roots:
            task_id = task_root.name.removeprefix("scratch_")
            if task_id not in challenges:
                raise SystemExit(f"task absent from challenges: {task_id}")
            actions, task_turns, task_summary, task_unsupported = process_task(
                task_id=task_id,
                task_root=task_root,
                task=challenges[task_id],
                stage_files=stage_files,
                output_root=args.output_root,
                scratch_root=scratch_root,
                bwrap_bin=args.bwrap_bin,
            )
            journal.extend(actions)
            turns.extend(task_turns)
            task_summaries.append(task_summary)
            unsupported.extend({"task_id": task_id, **row} for row in task_unsupported)
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)

    atomic_jsonl(args.output_root / "journal.jsonl", journal)
    atomic_jsonl(args.output_root / "turns.jsonl", turns)
    call_ids = [call_id for turn in turns for call_id in turn.get("tool_call_ids", [])]
    if len(call_ids) != len(set(call_ids)):
        raise SystemExit("tool call IDs are not globally unique across the state journal")
    summary = {
        "format_version": 1,
        "status": "PASS" if not unsupported else "FAIL_UNSUPPORTED_MUTATION",
        "label_safety": {
            "solutions_file_accepted": False,
            "test_inputs_executed": False,
            "training_outputs_used_for_verification_only": True,
            "generation_or_policy_feedback": "none; offline reconstruction",
            "task_ids_retained_for_provenance_not_policy_features": True,
        },
        "inputs": {
            "events_root": str(args.events_root),
            "challenges": str(args.challenges),
            "challenges_sha256": sha256_file(args.challenges),
            "builder_sha256": sha256_file(builder_path),
            "protocol_sha256": sha256_file(protocol_path),
            "harness_sha256": sha256_file(harness_path),
            "stage_files": list(stage_files),
        },
        "summary": {
            "tasks": len(task_summaries),
            "completed_actions": len(journal),
            "tool_calls": len(call_ids),
            "unique_tool_call_ids": len(set(call_ids)),
            "model_turns": len(turns),
            "turns_without_actions": sum(not row["completed_actions"] for row in turns),
            "turn_input_tokens": sum(row["tokens"]["input_tokens"] for row in turns),
            "turn_output_tokens": sum(row["tokens"]["output_tokens"] for row in turns),
            "turn_reasoning_tokens": sum(row["tokens"]["reasoning_tokens"] for row in turns),
            "solver_mutations": sum(row["solver_mutations"] for row in task_summaries),
            "unique_task_solver_states": sum(row["unique_solver_states"] for row in task_summaries),
            "tasks_ever_training_passed": sum(row["ever_training_passed"] for row in task_summaries),
            "unsupported_mutations": len(unsupported),
        },
        "tasks": task_summaries,
        "unsupported_mutations": unsupported,
    }
    atomic_json(args.output_root / "summary.json", summary)
    files = [path for path in sorted(args.output_root.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"]
    checksum_lines = [f"{sha256_file(path)}  {path.relative_to(args.output_root)}" for path in files]
    (args.output_root / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["summary"], sort_keys=True))
    return 0 if not unsupported else 2


if __name__ == "__main__":
    raise SystemExit(main())
