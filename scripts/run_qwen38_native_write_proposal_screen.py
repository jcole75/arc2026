#!/usr/bin/env python3
"""Generate label-free native OpenCode ``write`` proposals for ARC tasks.

This process receives challenges but never accepts a solutions file and never
executes generated code.  A separate host-only scorer performs all training
verification and test execution after every model response is frozen.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
from urllib import error, request


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for import_root in (ROOT, SCRIPTS):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts.build_opencode_write_tool_awbc_corpus import (  # noqa: E402
    SYSTEM_PROMPT,
    WRITE_TOOL,
)

from src.modules.opencode_arc_runner import SOLVER_STUB  # noqa: E402


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, value: Any) -> None:
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def compact_initial_verifier(task: dict[str, Any]) -> dict[str, Any]:
    pairs = [
        {"pair_index": index, "status": "runtime_error", "cell_accuracy": 0.0}
        for index, _ in enumerate(task.get("train") or [])
    ]
    return {
        "passed": False,
        "pair_count": len(pairs),
        "pair_passes": 0,
        "mean_pair_cell_accuracy": 0.0,
        "pairs": pairs,
    }


def messages_for(task: dict[str, Any]) -> list[dict[str, Any]]:
    payload = {
        "training_demonstrations": task.get("train") or [],
        "current_solver_sha256": hashlib.sha256(SOLVER_STUB.encode()).hexdigest(),
        "current_solver_source": SOLVER_STUB,
        "training_verifier": compact_initial_verifier(task),
        "request": "Write one complete solver that improves the training verifier.",
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        },
    ]


def parse_native_write(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices") or []
    if len(choices) != 1:
        return {"valid": False, "error": "response must contain exactly one choice"}
    choice = choices[0]
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    if choice.get("finish_reason") != "tool_calls" or len(calls) != 1:
        return {"valid": False, "error": "response is not exactly one tool call"}
    if str(message.get("content") or "").strip():
        return {"valid": False, "error": "assistant content accompanies tool call"}
    function = calls[0].get("function") or {}
    if function.get("name") != "write":
        return {"valid": False, "error": "tool name is not write"}
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {"valid": False, "error": "tool arguments are not valid JSON"}
    if not isinstance(arguments, dict) or set(arguments) != {"content", "filePath"}:
        return {"valid": False, "error": "write arguments do not exactly match schema"}
    source = arguments.get("content")
    if arguments.get("filePath") != "/workspace/solver.py" or not isinstance(source, str):
        return {"valid": False, "error": "write target or content is invalid"}
    if len(source.encode()) > 262_144:
        return {"valid": False, "error": "solver source exceeds 256 KiB limit"}
    return {
        "valid": True,
        "error": None,
        "file_path": "/workspace/solver.py",
        "source": source,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }


def post_json(url: str, payload: dict[str, Any], timeout: float) -> tuple[dict[str, Any], bytes]:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        response_body = response.read()
    return json.loads(response_body), response_body


def generate_one(
    *,
    task_id: str,
    task: dict[str, Any],
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    messages = messages_for(task)
    request_payload = {
        "model": args.model_id,
        "messages": messages,
        "tools": [WRITE_TOOL],
        "tool_choice": "auto",
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.time()
    raw: dict[str, Any] | None = None
    raw_response_body: bytes | None = None
    failure: str | None = None
    attempts = 0
    for attempt_index in range(1, args.request_attempts + 1):
        attempts = attempt_index
        try:
            raw, raw_response_body = post_json(
                args.base_url.rstrip("/") + "/v1/chat/completions",
                request_payload,
                args.request_timeout,
            )
            failure = None
            break
        except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            failure = f"{type(exc).__name__}: {exc}"
    ended = time.time()
    parsed = parse_native_write(raw) if raw is not None else {"valid": False, "error": failure or "request failed"}
    choices = (raw or {}).get("choices") or []
    return {
        "task_id": task_id,
        "seed": seed,
        "model_id": args.model_id,
        "request_attempts": attempts,
        "request_error": failure,
        "elapsed_seconds": ended - started,
        "usage": (raw or {}).get("usage") or {},
        "finish_reason": (choices[0] if choices else {}).get("finish_reason"),
        "native_write": parsed,
        "request_sha256": canonical_sha256(request_payload),
        "response_sha256": canonical_sha256(raw) if raw is not None else None,
        # Retain the exact canonical request and HTTP response bytes so the
        # host scorer can prove that parsing/scoring occurred after every
        # model response was durably frozen.  The request contains training
        # demonstrations only; it never contains solutions or test labels.
        "request_payload": request_payload,
        "request_body_b64": base64.b64encode(
            json.dumps(request_payload, ensure_ascii=False, separators=(",", ":")).encode()
        ).decode("ascii"),
        "request_body_sha256": hashlib.sha256(
            json.dumps(request_payload, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest(),
        "response_body_b64": (
            base64.b64encode(raw_response_body).decode("ascii") if raw_response_body is not None else None
        ),
        "response_body_sha256": (
            hashlib.sha256(raw_response_body).hexdigest() if raw_response_body is not None else None
        ),
        "model_session_frozen": True,
        "training_verifier_executed": False,
        "test_inputs_in_model_messages": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--validation-jsonl-sha256")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--request-attempts", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")
    if args.concurrency < 1 or args.max_tokens < 1 or args.request_attempts < 1:
        raise SystemExit("concurrency, max tokens, and request attempts must be positive")
    challenges = load(args.challenges)
    task_ids = [value.strip() for value in args.task_ids.split(",") if value.strip()]
    if len(task_ids) != len(set(task_ids)) or any(task_id not in challenges for task_id in task_ids):
        raise SystemExit("task ids must be unique members of the challenge file")
    work = [(task_id, seed) for seed in args.seeds for task_id in task_ids]
    started = time.time()
    result = {
        "format_version": 1,
        "protocol": "qwen38-native-write-proposal-label-free-v1",
        "status": "running",
        "inputs": {
            "challenges_sha256": file_sha256(args.challenges),
            "task_ids": task_ids,
            "task_ids_sha256": canonical_sha256(task_ids),
            "model_id": args.model_id,
            "seeds": args.seeds,
            "tool_schema_sha256": canonical_sha256(WRITE_TOOL),
            "plan_sha256": args.plan_sha256,
            "validation_jsonl_sha256": args.validation_jsonl_sha256,
        },
        "settings": {
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "thinking": False,
            "tool_choice": "auto",
        },
        "label_safety": {
            "solutions_file_accepted": False,
            "test_inputs_in_model_messages": False,
            "generated_code_executed": False,
            "training_outputs_used": True,
        },
        "records": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output, result)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                generate_one,
                task_id=task_id,
                task=challenges[task_id],
                seed=seed,
                args=args,
            ): (task_id, seed)
            for task_id, seed in work
        }
        for future in as_completed(futures):
            result["records"].append(future.result())
            result["records"].sort(key=lambda row: (row["seed"], row["task_id"]))
            write_json_atomic(args.output, result)
    result["status"] = "complete"
    result["wall_seconds"] = time.time() - started
    result["counts"] = {
        "requests": len(result["records"]),
        "request_errors": sum(bool(row["request_error"]) for row in result["records"]),
        "native_write_valid": sum(bool(row["native_write"]["valid"]) for row in result["records"]),
        "completion_tokens": sum(
            int((row.get("usage") or {}).get("completion_tokens") or 0) for row in result["records"]
        ),
    }
    write_json_atomic(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
