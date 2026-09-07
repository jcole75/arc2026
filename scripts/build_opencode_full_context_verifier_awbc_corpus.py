#!/usr/bin/env python3
"""Build exact-context verifier-weighted OpenCode behavior-cloning rows.

This controller-only builder joins byte-exact OpenAI-compatible HTTP captures
to an independently reconstructed, training-only OpenCode state/action journal.
It retains only solver-mutating assistant turns whose resulting solver improves
the training verifier (or is a shorter solver that preserves a full pass).

No solutions file is accepted.  Test inputs may already be present in the
captured production conversation, but the builder never executes them and no
test output is available to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules import opencode_arc_runner as harness  # noqa: E402


CHAT_PATHS = {"/v1/chat/completions"}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(encoded)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"non-object JSONL row at {path}:{line_number}")
        rows.append(row)
    return rows


def atomic_json(path: Path, value: Any) -> None:
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("w", encoding="utf-8") as handle:
        for row in rows:
            # Preserve the captured insertion order of nested JSON schemas. Qwen's
            # template serializes tool definitions without key sorting, so sorting
            # here changes both the exact prompt and its token count.
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    pending.replace(path)


def response_tool_action_sha256(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function") or {}
    name = function.get("name")
    arguments_text = function.get("arguments")
    if not isinstance(name, str) or not name:
        raise ValueError("streamed tool call lacks a function name")
    if not isinstance(arguments_text, str):
        raise ValueError("streamed tool call arguments are not a string")
    arguments = json.loads(arguments_text)
    if not isinstance(arguments, dict):
        raise ValueError("streamed tool call arguments are not an object")
    return canonical_sha256({"tool": name, "arguments": arguments})


def parse_sse_response(  # noqa: PLR0912
    body: bytes,
    *,
    allow_invalid_tool_arguments: bool = False,
) -> dict[str, Any]:
    """Reconstruct the assistant message without normalizing tool arguments."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    model: str | None = None
    response_id: str | None = None
    done = False
    event_count = 0
    for raw_line in body.splitlines():
        if not raw_line:
            continue
        if not raw_line.startswith(b"data: "):
            raise ValueError("non-data line in captured SSE response")
        payload = raw_line[6:]
        if payload == b"[DONE]":
            done = True
            continue
        event = json.loads(payload)
        if not isinstance(event, dict):
            raise ValueError("non-object SSE event")
        event_count += 1
        if event.get("model") is not None:
            model = str(event["model"])
        if event.get("id") is not None:
            response_id = str(event["id"])
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        for choice in event.get("choices") or []:
            if int(choice.get("index", 0)) != 0:
                raise ValueError("multiple choice indexes are outside the frozen contract")
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if delta.get("content") is not None:
                content.append(str(delta["content"]))
            reasoning_delta = delta.get("reasoning_content", delta.get("reasoning"))
            if reasoning_delta is not None:
                reasoning.append(str(reasoning_delta))
            for fragment in delta.get("tool_calls") or []:
                index = int(fragment["index"])
                call = calls.setdefault(
                    index,
                    {
                        "id": "",
                        "type": "",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                call["id"] += str(fragment.get("id") or "")
                call["type"] += str(fragment.get("type") or "")
                function = fragment.get("function") or {}
                call["function"]["name"] += str(function.get("name") or "")
                call["function"]["arguments"] += str(function.get("arguments") or "")
    if not done or event_count == 0:
        raise ValueError("captured SSE response lacks a complete event stream")
    if sorted(calls) != list(range(len(calls))):
        raise ValueError("streamed tool-call indexes are not contiguous")
    tool_calls = [calls[index] for index in sorted(calls)]
    action_sha256s: list[str] = []
    tool_call_action_sha256s: list[str | None] = []
    invalid_tool_calls: list[dict[str, Any]] = []
    for index, call in enumerate(tool_calls):
        if not call["id"] or call["type"] != "function":
            raise ValueError("streamed tool call lacks exact ID/type")
        try:
            action_sha256 = response_tool_action_sha256(call)
            action_sha256s.append(action_sha256)
            tool_call_action_sha256s.append(action_sha256)
        except json.JSONDecodeError as exc:
            tool_call_action_sha256s.append(None)
            if not allow_invalid_tool_arguments:
                raise
            arguments_text = call["function"]["arguments"]
            invalid_tool_calls.append(
                {
                    "index": index,
                    "call_id": call["id"],
                    "function_name": call["function"]["name"],
                    "arguments_chars": len(arguments_text),
                    "arguments_sha256": sha256_bytes(arguments_text.encode("utf-8")),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
    assistant: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content),
        "reasoning_content": "".join(reasoning),
    }
    if tool_calls:
        assistant["tool_calls"] = tool_calls
    return {
        "assistant": assistant,
        "tool_calls": tool_calls,
        "action_sha256s": action_sha256s,
        "tool_call_action_sha256s": tool_call_action_sha256s,
        "invalid_tool_calls": invalid_tool_calls,
        "finish_reason": finish_reason,
        "usage": usage or {},
        "model": model,
        "response_id": response_id,
        "sse_events": event_count,
    }


def request_task_id(request: dict[str, Any], *, task_prompts: dict[str, str]) -> str:
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("chat request lacks messages")
    text = "\n".join(
        value
        for message in messages
        if isinstance(message, dict)
        for value in [message.get("content")]
        if isinstance(value, str)
    )
    matches = [task_id for task_id, prompt in task_prompts.items() if prompt in text]
    if len(matches) != 1:
        raise ValueError(f"chat request maps to {len(matches)} panel tasks: {matches}")
    return matches[0]


def request_task_matches(request: dict[str, Any], *, task_prompts: dict[str, str]) -> list[str]:
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("chat request lacks messages")
    text = "\n".join(
        value
        for message in messages
        if isinstance(message, dict)
        for value in [message.get("content")]
        if isinstance(value, str)
    )
    return [task_id for task_id, prompt in task_prompts.items() if prompt in text]


def is_context_summarizer_request(request: dict[str, Any]) -> bool:
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
        return False
    system = messages[0].get("content")
    return isinstance(system, str) and system.startswith("You are a context summarization agent.")


def verifier_rank(vector: dict[str, Any]) -> tuple[int, int, float]:
    return (
        int(bool(vector.get("passed"))),
        int(vector.get("pair_passes") or 0),
        float(vector.get("mean_pair_cell_accuracy") or 0.0),
    )


def selection_and_weight(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    before_bytes: int,
    after_bytes: int,
) -> tuple[bool, str, float]:
    before_rank = verifier_rank(before)
    after_rank = verifier_rank(after)
    if after_rank > before_rank:
        pair_gain = max(0, after_rank[1] - before_rank[1])
        accuracy_gain = max(0.0, after_rank[2] - before_rank[2])
        new_full_pass = after_rank[0] > before_rank[0]
        brevity_bonus = min(1.0, 1024.0 / max(1024, after_bytes)) if after_rank[0] else 0.0
        weight = 1.0 + 2.0 * pair_gain + accuracy_gain + 4.0 * new_full_pass + brevity_bonus
        return True, "verifier_improvement", round(weight, 6)
    if before_rank[0] and after_rank[0] and 0 < after_bytes < before_bytes:
        saved_fraction = 1.0 - after_bytes / before_bytes
        return True, "shorter_full_pass", round(1.0 + min(2.0, 4.0 * saved_fraction), 6)
    return False, "no_training_verifier_improvement", 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--state-journal-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--task-id-field", default="dev_task_ids")
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--allow-broken-pipe-captures", action="store_true")
    parser.add_argument("--allow-invalid-nonmutating-tool-captures", action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    if args.output_root.exists():
        raise SystemExit(f"refusing to overwrite output root: {args.output_root}")
    challenges = load_json(args.challenges)
    panel = load_json(args.panel)
    task_ids = list(panel.get(args.task_id_field) or [])
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise SystemExit("panel task IDs are empty or duplicated")
    if not set(task_ids) <= set(challenges):
        raise SystemExit("panel contains tasks absent from challenges")
    task_prompts = {task_id: harness.build_task_user_prompt(challenges[task_id]) for task_id in task_ids}

    journal_summary = load_json(args.state_journal_root / "summary.json")
    if journal_summary.get("status") != "PASS":
        raise SystemExit("state/action journal did not pass its independent audit")
    if set(row["task_id"] for row in journal_summary.get("tasks") or []) != set(task_ids):
        raise SystemExit("state/action journal task panel mismatch")
    actions = load_jsonl(args.state_journal_root / "journal.jsonl")
    turns = load_jsonl(args.state_journal_root / "turns.jsonl")
    actions_by_call_id: dict[str, dict[str, Any]] = {}
    for action in actions:
        call_id = action.get("call_id")
        if not isinstance(call_id, str) or not call_id or call_id in actions_by_call_id:
            raise SystemExit("state journal completed-action call IDs are missing or duplicated")
        actions_by_call_id[call_id] = action
    turns_by_call_id: dict[str, dict[str, Any]] = {}
    for turn in turns:
        for call_id in turn.get("tool_call_ids") or []:
            if not isinstance(call_id, str) or not call_id or call_id in turns_by_call_id:
                raise SystemExit("state journal turn call IDs are missing or duplicated")
            turns_by_call_id[call_id] = turn

    captures: list[dict[str, Any]] = []
    skipped_broken_pipes: list[dict[str, Any]] = []
    skipped_context_summarizer_captures: list[dict[str, Any]] = []
    skipped_non_action_captures: list[dict[str, Any]] = []
    for capture_dir in sorted(path for path in args.capture_root.iterdir() if path.is_dir()):
        result_path = capture_dir / "result.json"
        if not result_path.is_file():
            raise SystemExit(f"capture lacks result: {capture_dir}")
        result = load_json(result_path)
        request_body = (capture_dir / "request.body").read_bytes()
        response_path = capture_dir / "response.body"
        partial_response_path = capture_dir / "response.body.partial"
        path = str(result.get("path", "")).split("?", 1)[0]
        allowed_broken_pipe = (
            args.allow_broken_pipe_captures
            and result.get("method") == "POST"
            and path in CHAT_PATHS
            and result.get("complete") is False
            and result.get("error") == "BrokenPipeError: [Errno 32] Broken pipe"
            and partial_response_path.is_file()
            and not response_path.exists()
        )
        if allowed_broken_pipe:
            response_path = partial_response_path
        elif partial_response_path.exists():
            raise SystemExit(f"unexpected partial response remains: {capture_dir}")
        response_body = response_path.read_bytes()
        if sha256_bytes(request_body) != result.get("request_body_sha256"):
            raise SystemExit(f"request body hash mismatch: {capture_dir}")
        if sha256_bytes(response_body) != result.get("response_body_sha256"):
            raise SystemExit(f"response body hash mismatch: {capture_dir}")
        if not result.get("complete") or result.get("error"):
            if allowed_broken_pipe and response_body:
                skipped_broken_pipes.append(
                    {
                        "sequence": int(result["sequence"]),
                        "request_body_sha256": result["request_body_sha256"],
                        "response_body_sha256": result["response_body_sha256"],
                        "response_body_bytes": len(response_body),
                    }
                )
                continue
            raise SystemExit(f"capture is incomplete or failed: {capture_dir}")
        if result.get("method") != "POST" or path not in CHAT_PATHS:
            continue
        request = json.loads(request_body)
        if request.get("model") != args.expected_model or request.get("stream") is not True:
            raise SystemExit(f"request model/stream mismatch: {capture_dir}")
        parsed = parse_sse_response(
            response_body,
            allow_invalid_tool_arguments=args.allow_invalid_nonmutating_tool_captures,
        )
        if parsed["model"] != args.expected_model:
            raise SystemExit(f"response model mismatch: {capture_dir}")
        if is_context_summarizer_request(request):
            if parsed["tool_calls"]:
                raise SystemExit(f"context summarizer emitted tool calls: {capture_dir}")
            skipped_context_summarizer_captures.append(
                {
                    "sequence": int(result["sequence"]),
                    "request_body_sha256": result["request_body_sha256"],
                    "response_body_sha256": result["response_body_sha256"],
                    "finish_reason": parsed["finish_reason"],
                    "usage": parsed["usage"],
                }
            )
            continue
        if not parsed["tool_calls"]:
            skipped_non_action_captures.append(
                {
                    "sequence": int(result["sequence"]),
                    "request_body_sha256": result["request_body_sha256"],
                    "response_body_sha256": result["response_body_sha256"],
                    "finish_reason": parsed["finish_reason"],
                    "usage": parsed["usage"],
                }
            )
            continue
        call_ids = [str(call["id"]) for call in parsed["tool_calls"]]
        if len(call_ids) != len(set(call_ids)):
            raise SystemExit(f"captured response repeats a tool call ID: {capture_dir}")
        missing_call_ids = [call_id for call_id in call_ids if call_id not in turns_by_call_id]
        if missing_call_ids:
            raise SystemExit(
                f"captured response tool call IDs are absent from state journal: "
                f"sequence={result.get('sequence')} missing={missing_call_ids}"
            )
        candidate_turns = {
            (
                str(turns_by_call_id[call_id]["task_id"]),
                int(turns_by_call_id[call_id]["stage_index"]),
                str(turns_by_call_id[call_id]["message_id"]),
            )
            for call_id in call_ids
        }
        if len(candidate_turns) != 1:
            raise SystemExit(
                f"captured response spans multiple state-journal turns: "
                f"sequence={result.get('sequence')} turns={sorted(candidate_turns)}"
            )
        turn = turns_by_call_id[call_ids[0]]
        journal_call_ids = [str(value) for value in (turn.get("tool_call_ids") or [])]
        if len(journal_call_ids) != len(set(journal_call_ids)) or set(journal_call_ids) != set(call_ids):
            raise SystemExit(
                f"captured/state-journal tool call identity mismatch: "
                f"sequence={result.get('sequence')} {call_ids} != {journal_call_ids}"
            )
        task_id = str(turn["task_id"])
        task_matches = request_task_matches(request, task_prompts=task_prompts)
        if len(task_matches) > 1 or (task_matches and task_matches != [task_id]):
            raise SystemExit(
                f"captured request task evidence conflicts with call-ID journal identity: "
                f"sequence={result.get('sequence')} matches={task_matches} journal={task_id}"
            )
        captures.append(
            {
                "capture_dir": capture_dir,
                "sequence": int(result["sequence"]),
                "task_id": task_id,
                "request": request,
                "request_bytes": request_body,
                "response_bytes": response_body,
                "parsed": parsed,
                "turn": turn,
            }
        )

    rows: list[dict[str, Any]] = []
    matched_turns = 0
    mutation_turns = 0
    rejected_mutation_turns = 0
    matched_turn_keys: set[tuple[str, int, str]] = set()
    skipped_invalid_nonmutating_tool_captures: list[dict[str, Any]] = []
    args.output_root.mkdir(parents=True)
    evidence_root = args.output_root / "evidence"
    evidence_root.mkdir()
    for capture in sorted(captures, key=lambda row: row["sequence"]):
        task_id = capture["task_id"]
        turn = capture["turn"]
        turn_key = (task_id, int(turn["stage_index"]), str(turn["message_id"]))
        if turn_key in matched_turn_keys:
            raise SystemExit(f"multiple complete captures map to state-journal turn: {turn_key}")
        matched_turn_keys.add(turn_key)
        call_ids = [str(call["id"]) for call in capture["parsed"]["tool_calls"]]
        raw_action_sha256s = list(capture["parsed"]["tool_call_action_sha256s"])
        related = [actions_by_call_id[call_id] for call_id in call_ids if call_id in actions_by_call_id]
        invalid_tool_calls = list(capture["parsed"].get("invalid_tool_calls") or [])
        invalid_call_ids = {str(row["call_id"]) for row in invalid_tool_calls}
        for call_id, raw_action_sha256 in zip(call_ids, raw_action_sha256s, strict=True):
            action = actions_by_call_id.get(call_id)
            if raw_action_sha256 is None:
                if (
                    call_id not in invalid_call_ids
                    or action is None
                    or action.get("tool") != "invalid"
                    or action.get("mutation")
                    or action.get("mutation_error")
                ):
                    raise SystemExit(
                        f"captured invalid tool call lacks exact nonmutating OpenCode invalid action: {call_id}"
                    )
            elif action is not None and action["action_sha256"] != raw_action_sha256:
                raise SystemExit(
                    f"captured/executed action mismatch for call ID {call_id}: "
                    f"{raw_action_sha256} != {action['action_sha256']}"
                )
        executed_actions = [str(row["action_sha256"]) for row in related]
        matched_turns += 1
        if invalid_tool_calls:
            if not args.allow_invalid_nonmutating_tool_captures:
                raise SystemExit(f"invalid tool capture was not explicitly allowed: {task_id}")
            journal_calls = {
                str(row["call_id"]): {"status": row.get("status"), "tool": row.get("tool")}
                for row in turn.get("tool_calls") or []
            }
            if (
                turn.get("solver_mutations") != 0
                or turn.get("state_before") != turn.get("state_after")
                or any(
                    journal_calls.get(call_id) != {"status": "completed", "tool": "invalid"}
                    for call_id in invalid_call_ids
                )
                or any(row.get("mutation") or row.get("mutation_error") for row in related)
            ):
                raise SystemExit(f"invalid tool capture changed executable state: {task_id}")
            skipped_invalid_nonmutating_tool_captures.append(
                {
                    "sequence": int(capture["sequence"]),
                    "task_id": task_id,
                    "message_id": turn.get("message_id"),
                    "tool_call_ids": call_ids,
                    "executed_action_sha256s": executed_actions,
                    "request_body_sha256": sha256_bytes(capture["request_bytes"]),
                    "response_body_sha256": sha256_bytes(capture["response_bytes"]),
                    "finish_reason": capture["parsed"]["finish_reason"],
                    "usage": capture["parsed"].get("usage") or {},
                    "invalid_tool_calls": invalid_tool_calls,
                    "salvage_basis": "unique journal-matched invalid action with unchanged executable state",
                }
            )
            continue
        if not turn.get("solver_mutations"):
            continue
        mutation_turns += 1
        mutations = [row for row in related if row.get("mutation")]
        if len(mutations) != 1 or any(row.get("mutation_error") for row in mutations):
            raise SystemExit(f"invalid mutation accounting for {task_id} turn {turn_key}")
        before_state = mutations[0]["state_before"]
        after_state = mutations[-1]["state_after"]
        selected, reason, weight = selection_and_weight(
            before_state["verifier"],
            after_state["verifier"],
            before_bytes=int(before_state["solver_bytes"]),
            after_bytes=int(after_state["solver_bytes"]),
        )
        if not selected:
            rejected_mutation_turns += 1
            continue

        sequence = int(capture["sequence"])
        request_evidence = evidence_root / f"{sequence:06d}.request.body"
        response_evidence = evidence_root / f"{sequence:06d}.response.body"
        request_evidence.write_bytes(capture["request_bytes"])
        response_evidence.write_bytes(capture["response_bytes"])
        messages = [*capture["request"]["messages"], capture["parsed"]["assistant"]]
        rendered_messages = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        if task_id in rendered_messages:
            raise SystemExit(f"task ID leaked into model messages: {task_id}")
        row = {
            "messages": messages,
            "tools": capture["request"].get("tools") or [],
            "advantage_weight": weight,
            "metadata": {
                "task_id": task_id,
                "split": args.split,
                "capture_sequence": sequence,
                "selection_reason": reason,
                "request_body_sha256": sha256_bytes(capture["request_bytes"]),
                "response_body_sha256": sha256_bytes(capture["response_bytes"]),
                "request_evidence": str(request_evidence.relative_to(args.output_root)),
                "response_evidence": str(response_evidence.relative_to(args.output_root)),
                "response_id": capture["parsed"]["response_id"],
                "finish_reason": capture["parsed"]["finish_reason"],
                "usage": capture["parsed"]["usage"],
                "message_id": turn.get("message_id"),
                "stage_file": turn.get("stage_file"),
                "tool_call_ids": call_ids,
                "journal_tool_call_ids": [str(value) for value in (turn.get("tool_call_ids") or [])],
                "action_sha256s": [action_sha256 for action_sha256 in raw_action_sha256s if action_sha256 is not None],
                "executed_action_sha256s": executed_actions,
                "before_solver_sha256": before_state["solver_sha256"],
                "after_solver_sha256": after_state["solver_sha256"],
                "before_solver_bytes": before_state["solver_bytes"],
                "after_solver_bytes": after_state["solver_bytes"],
                "before_verifier": before_state["verifier"],
                "after_verifier": after_state["verifier"],
                "example_sha256": canonical_sha256(
                    {"messages": messages, "tools": capture["request"].get("tools") or []}
                ),
            },
        }
        rows.append(row)

    unmatched_mutation_turns = [
        {
            "task_id": str(turn["task_id"]),
            "stage_index": int(turn["stage_index"]),
            "message_id": str(turn["message_id"]),
        }
        for turn in turns
        if turn.get("solver_mutations")
        and (
            str(turn["task_id"]),
            int(turn["stage_index"]),
            str(turn["message_id"]),
        )
        not in matched_turn_keys
    ]
    if unmatched_mutation_turns:
        raise SystemExit(f"journal mutation turns lack complete call-ID-matched captures: {unmatched_mutation_turns}")
    if not rows:
        raise SystemExit("no verifier-improving full-context examples were selected")

    output_jsonl = args.output_root / f"{args.split}.jsonl"
    atomic_jsonl(output_jsonl, rows)
    total_weight = sum(float(row["advantage_weight"]) for row in rows)
    summary = {
        "format_version": 1,
        "protocol": "opencode-full-context-verifier-awbc-corpus-v1",
        "status": "PASS",
        "split": args.split,
        "label_safety": {
            "solutions_file_accepted": False,
            "test_inputs_may_be_visible_in_captured_messages": True,
            "test_inputs_executed_by_builder": False,
            "test_outputs_available_to_builder": False,
            "training_outputs_used_for_verifier_weights_only": True,
            "verifier_feedback_returned_to_collection_model": False,
            "task_ids_in_model_messages": False,
        },
        "selection_contract": {
            "retain_solver_mutation_only": True,
            "retain_lexicographic_verifier_improvement": [
                "full_training_pass",
                "training_pair_passes",
                "mean_pair_cell_accuracy",
            ],
            "retain_shorter_full_pass": True,
            "incomplete_capture_policy": (
                "skip only hash-verified nonempty BrokenPipeError POST streams; require every "
                "journal mutation turn to have a complete call-ID-matched capture"
                if args.allow_broken_pipe_captures
                else "reject every incomplete capture"
            ),
            "turn_identity": (
                "exact globally unique streamed chatcmpl tool-call IDs matched to OpenCode event "
                "callIDs as an exact set; raw response order is retained in the training target, "
                "while journal completion order is recorded separately because parallel calls may "
                "complete out of order; verbatim task prompt is an optional consistency check "
                "because OpenCode context compaction replaces it with a summary"
            ),
            "invalid_tool_capture_policy": (
                "skip only exact call-ID-matched raw invalid calls that OpenCode journaled as the "
                "completed invalid pseudo-tool, with no mutation and unchanged executable state"
                if args.allow_invalid_nonmutating_tool_captures
                else "reject every complete capture with invalid tool arguments"
            ),
            "weight_formula": (
                "improvement: 1 + 2*pair_gain + accuracy_gain + 4*new_full_pass + "
                "min(1,1024/max(1024,after_bytes)); shorter full pass: "
                "1 + min(2,4*saved_fraction)"
            ),
        },
        "inputs": {
            "capture_root": str(args.capture_root),
            "capture_proxy_identity_sha256": sha256_file(args.capture_root / "proxy_identity.json"),
            "state_journal_root": str(args.state_journal_root),
            "state_journal_summary_sha256": sha256_file(args.state_journal_root / "summary.json"),
            "state_journal_sha256sums_sha256": sha256_file(args.state_journal_root / "SHA256SUMS"),
            "challenges": str(args.challenges),
            "challenges_sha256": sha256_file(args.challenges),
            "panel": str(args.panel),
            "panel_sha256": sha256_file(args.panel),
            "task_id_field": args.task_id_field,
            "task_ids": task_ids,
            "expected_model": args.expected_model,
            "builder_sha256": sha256_file(Path(__file__).resolve()),
        },
        "counts": {
            "tasks": len(task_ids),
            "captured_chat_turns": len(captures),
            "journal_turns": len(turns),
            "matched_turns": matched_turns,
            "mutation_turns": mutation_turns,
            "rejected_mutation_turns": rejected_mutation_turns,
            "selected_examples": len(rows),
            "selected_full_pass_examples": sum(bool(row["metadata"]["after_verifier"]["passed"]) for row in rows),
            "total_advantage_weight": round(total_weight, 6),
            "mean_advantage_weight": round(total_weight / len(rows), 6),
            "assistant_tokens_reported": sum(
                int(row["metadata"]["usage"].get("completion_tokens") or 0) for row in rows
            ),
            "skipped_broken_pipe_captures": len(skipped_broken_pipes),
            "skipped_broken_pipe_response_bytes": sum(int(row["response_body_bytes"]) for row in skipped_broken_pipes),
            "skipped_invalid_nonmutating_tool_captures": len(skipped_invalid_nonmutating_tool_captures),
            "skipped_context_summarizer_captures": len(skipped_context_summarizer_captures),
            "skipped_non_action_captures": len(skipped_non_action_captures),
            "unmatched_mutation_turns": len(unmatched_mutation_turns),
        },
        "skipped_broken_pipe_captures": skipped_broken_pipes,
        "skipped_context_summarizer_captures": skipped_context_summarizer_captures,
        "skipped_non_action_captures": skipped_non_action_captures,
        "skipped_invalid_nonmutating_tool_captures": skipped_invalid_nonmutating_tool_captures,
        "output_jsonl": output_jsonl.name,
        "output_jsonl_sha256": sha256_file(output_jsonl),
    }
    atomic_json(args.output_root / "summary.json", summary)
    provenance = args.output_root / "provenance"
    provenance.mkdir()
    for source in (
        Path(__file__).resolve(),
        Path(harness.__file__).resolve(),
    ):
        shutil.copy2(source, provenance / source.name)
    files = [path for path in sorted(args.output_root.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"]
    (args.output_root / "SHA256SUMS").write_text(
        "\n".join(f"{sha256_file(path)}  {path.relative_to(args.output_root)}" for path in files) + "\n",
        encoding="utf-8",
    )
    # Force evaluation of finite weights before announcing a valid corpus.
    if not math.isfinite(total_weight):
        raise SystemExit("non-finite corpus weight")
    print(json.dumps(summary["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
