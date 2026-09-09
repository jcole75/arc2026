#!/usr/bin/env python3
"""Run one label-safe, single-call pseudocode teacher over an ARC panel.

This driver is deliberately separate from the RLM/OpenCode teacher.  Each
task makes exactly one OpenAI-compatible chat-completions request with
reasoning enabled, then freezes only the final textual pseudocode.  There are
no tools, REPL calls, solver writes, query executions, or query labels in the
request.  A handoff is published only when every task has a natural stop,
nonempty final content, and passes the existing pseudocode safety validator.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


if __package__:
    from scripts.opencode_rlm_pseudocode_handoff import (
        HandoffError,
        _checked_panel,
        build_handoff,
        canonical_json,
        sha256_bytes,
        validate_pseudocode_text,
        write_handoff,
    )
else:
    from opencode_rlm_pseudocode_handoff import (
        HandoffError,
        _checked_panel,
        build_handoff,
        canonical_json,
        sha256_bytes,
        validate_pseudocode_text,
        write_handoff,
    )


SCHEMA = "opencode-single-call-pseudocode-teacher-panel-v1"
TASK_SCHEMA = "opencode-single-call-pseudocode-teacher-task-v1"
CONTEXT_SIZE = 65_536
OUTPUT_LIMIT = 32_768
DEFAULT_THINKING_TOKEN_BUDGET = None
DEFAULT_CONCURRENCY = 15
NATURAL_FINISH_REASONS = frozenset({"stop", "eos_token", "end_turn"})
SAFE_TASK_ID = re.compile(r"^[A-Za-z0-9._-]+$")

SYSTEM_PROMPT = (
    "Infer the transformation from the examples and describe it in pseudocode precisely enough for a separate coder "
    "to implement transform(grid).\n"
    "Return only the pseudocode description."
)


class _HTTPResponseError(RuntimeError):
    """An HTTP failure that still carries the provider's raw response body."""

    def __init__(self, status: int, body: bytes):
        self.status = status
        self.body = body
        preview = body[:500].decode("utf-8", "replace")
        super().__init__(f"HTTP {status}: {preview}")


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_bytes(
        path,
        (json.dumps(_json_safe(dict(value)), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
    )


def _safe_task_record_name(task_id: str) -> str:
    if not isinstance(task_id, str) or not task_id or not SAFE_TASK_ID.fullmatch(task_id) or task_id in {".", ".."}:
        raise HandoffError(f"unsafe task ID: {task_id!r}")
    return f"{task_id}.json"


def load_panel(path: Path) -> tuple[bytes, dict[str, dict[str, list[dict[str, Any]]]]]:
    """Read and validate a label-safe panel, retaining its exact input bytes."""

    if path.is_symlink() or not path.is_file():
        raise HandoffError(f"panel is missing or symlinked: {path}")
    raw = path.read_bytes()
    try:
        parsed = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HandoffError(f"panel is not valid JSON: {exc}") from exc
    checked = _checked_panel(parsed)
    for task_id in checked:
        _safe_task_record_name(task_id)
    return raw, checked


def completion_url(base_url: str) -> str:
    """Resolve a loopback base URL to exactly one chat-completions endpoint."""

    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("single-call teacher requires a loopback HTTP(S) endpoint")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("endpoint may not contain credentials, query, or fragment")
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    if path not in {"", "/v1"}:
        raise ValueError("endpoint path must be empty, /v1, or /v1/chat/completions")
    endpoint_path = f"{path}/v1/chat/completions" if not path else "/v1/chat/completions"
    return urlunsplit((parsed.scheme, parsed.netloc, endpoint_path, "", ""))


def _grid_text(grid: list[list[int]]) -> str:
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)


def build_prompt(task: Mapping[str, Any]) -> str:
    """Render the training pairs and query inputs while excluding query outputs."""

    checked = _checked_panel({"task": dict(task)})["task"]
    sections = [
        "Infer the transformation from these examples and describe it in pseudocode precisely enough for a separate "
        "coder to implement transform(grid).",
    ]
    for index, pair in enumerate(checked["train"]):
        sections.extend(
            [
                f"Training pair {index} input:",
                _grid_text(pair["input"]),
                f"Training pair {index} output:",
                _grid_text(pair["output"]),
            ]
        )
    for index, query in enumerate(checked["test"]):
        sections.extend([f"Query input {index}:", _grid_text(query["input"])])
    sections.append("Query outputs and labels are not provided. Return only the pseudocode description.")
    return "\n\n".join(sections)


def request_body(
    *,
    model_id: str,
    prompt: str,
    seed: int,
    output_limit: int,
    thinking_token_budget: int | None,
) -> dict[str, Any]:
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be nonempty")
    if output_limit != OUTPUT_LIMIT:
        raise ValueError(f"output_limit must remain {OUTPUT_LIMIT}")
    if thinking_token_budget is not None and thinking_token_budget <= 0:
        raise ValueError("thinking_token_budget must be positive")
    body = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "max_tokens": output_limit,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": True},
        "include_reasoning": True,
    }
    if thinking_token_budget is not None:
        body["thinking_token_budget"] = thinking_token_budget
    return body


def _extract_response(payload: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise HandoffError("response has no completion choice")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if not isinstance(finish_reason, str):
        raise HandoffError("response has no finish_reason")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise HandoffError("response choice has no message")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise HandoffError("response final content is empty")
    reasoning = ""
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = message.get(key)
        if isinstance(value, str):
            reasoning = value
            break
    usage = payload.get("usage")
    return content, reasoning, finish_reason, dict(usage) if isinstance(usage, Mapping) else {}


def _request_once(url: str, body: Mapping[str, Any], timeout: float | None) -> tuple[bytes, int | None]:
    request = Request(
        url,
        data=json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read(), getattr(response, "status", None)
    except HTTPError as exc:
        body_bytes = exc.read()
        raise _HTTPResponseError(exc.code, body_bytes) from exc
    except URLError as exc:
        raise RuntimeError(f"transport error: {exc.reason}") from exc


def run_task(
    task_id: str,
    task: Mapping[str, Any],
    *,
    output: Path,
    endpoint: str,
    model_id: str,
    seed: int,
    output_limit: int,
    thinking_token_budget: int | None,
    request_timeout: float | None,
) -> dict[str, Any]:
    task_root = output / task_id
    workspace = task_root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    prompt = build_prompt(task)
    body = request_body(
        model_id=model_id,
        prompt=prompt,
        seed=seed,
        output_limit=output_limit,
        thinking_token_budget=thinking_token_budget,
    )
    _atomic_json(task_root / "request.json", body)
    started = time.time()
    result: dict[str, Any] = {
        "schema": TASK_SCHEMA,
        "task_id": task_id,
        "status": "failed",
        "request_started_unix": started,
        "response_received_unix": None,
        "seconds": None,
        "endpoint": endpoint,
        "model_id": model_id,
        "seed": seed,
        "request": {
            "max_tokens": output_limit,
            "thinking_token_budget": thinking_token_budget,
            "reasoning_enabled": True,
            "tools_enabled": False,
            "query_inputs_visible_to_teacher": True,
            "query_labels_deployed": False,
        },
        "response": {
            "raw_path": str(task_root / "response.raw.json"),
            "raw_sha256": None,
            "http_status": None,
            "finish_reason": None,
            "content": None,
            "reasoning": None,
            "usage": {},
        },
        "teacher_artifact": None,
        "error": None,
        "query_labels_deployed": False,
        "query_outputs_available": False,
    }
    try:
        raw_response, status_code = _request_once(endpoint, body, request_timeout)
        finished = time.time()
        result["response_received_unix"] = finished
        result["seconds"] = finished - started
        result["response"]["http_status"] = status_code
        _atomic_bytes(task_root / "response.raw.json", raw_response)
        result["response"]["raw_sha256"] = sha256_bytes(raw_response)
        try:
            payload = json.loads(raw_response)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HandoffError(f"response is not JSON: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise HandoffError("response JSON is not an object")
        content, reasoning, finish_reason, usage = _extract_response(payload)
        result["response"].update(
            {
                "finish_reason": finish_reason,
                "content": content,
                "reasoning": reasoning,
                "usage": usage,
            }
        )
        if finish_reason not in NATURAL_FINISH_REASONS:
            raise HandoffError(f"non-natural finish_reason={finish_reason!r}")
        validate_pseudocode_text(content)
        artifact = workspace / "pseudocode.txt"
        _atomic_bytes(artifact, content.encode("utf-8"))
        result["teacher_artifact"] = {
            "path": str(artifact),
            "sha256": sha256_bytes(content.encode("utf-8")),
            "bytes": len(content.encode("utf-8")),
            "validated": True,
            "handoff_source": "single_call_final_content_only",
        }
        result["status"] = "complete"
    except HandoffError as exc:
        result["status"] = "rejected"
        result["error"] = str(exc)
    except _HTTPResponseError as exc:
        finished = time.time()
        result["response_received_unix"] = finished
        result["seconds"] = finished - started
        result["response"]["http_status"] = exc.status
        _atomic_bytes(task_root / "response.raw.json", exc.body)
        result["response"]["raw_sha256"] = sha256_bytes(exc.body)
        result["status"] = "failed"
        result["error"] = str(exc)
    except Exception as exc:  # Preserve per-task transport failures and timestamps.
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["response_received_unix"] = result["response_received_unix"] or time.time()
        result["seconds"] = result["response_received_unix"] - started
    _atomic_json(task_root / "result.json", result)
    return result


def _write_records(output: Path, panel_raw: bytes, panel: Mapping[str, Any], records: Mapping[str, Any]) -> Path:
    path = output / "records.json"
    _atomic_json(
        path,
        {
            "schema": SCHEMA,
            "panel_sha256": sha256_bytes(panel_raw),
            "task_digest": sha256_bytes(canonical_json(dict(panel))),
            "task_count": len(panel),
            "tasks": {task_id: records[task_id] for task_id in sorted(records)},
            "query_labels_deployed": False,
            "query_outputs_available": False,
        },
    )
    return path


def _config_hash(*, model_id: str, output_limit: int, thinking_token_budget: int | None) -> str:
    return sha256_bytes(
        canonical_json(
            {
                "mode": "single_call_pseudocode_teacher",
                "model_id": model_id,
                "context_size": CONTEXT_SIZE,
                "output_limit": output_limit,
                "thinking_token_budget": thinking_token_budget,
                "tools_enabled": False,
                "query_inputs_visible_to_teacher": True,
            }
        )
    )


def run_panel(args: argparse.Namespace) -> dict[str, Any]:
    panel_path = Path(args.challenges)
    panel_raw, panel = load_panel(panel_path)
    endpoint = completion_url(args.base_url)
    if int(args.concurrency) <= 0:
        raise ValueError("concurrency must be positive")
    if int(args.output_limit) != OUTPUT_LIMIT:
        raise ValueError(f"output_limit must remain {OUTPUT_LIMIT}")
    thinking_token_budget = getattr(args, "thinking_token_budget", None)
    if thinking_token_budget is not None and int(thinking_token_budget) <= 0:
        raise ValueError("thinking_token_budget must be positive")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to reuse nonempty output root: {output}")
    output.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        output / "INPUT_RECEIPT.json",
        {
            "schema": "opencode-single-call-pseudocode-teacher-input-v1",
            "panel": str(panel_path),
            "panel_sha256": sha256_bytes(panel_raw),
            "task_digest": sha256_bytes(canonical_json(panel)),
            "task_count": len(panel),
            "model_id": args.model_id,
            "endpoint": endpoint,
            "query_labels_deployed": False,
            "query_outputs_available": False,
            "teacher_query_inputs_visible": True,
        },
    )
    records: dict[str, Any] = {}
    task_items = sorted(panel.items())

    def run_one(item: tuple[str, Mapping[str, Any]]) -> dict[str, Any]:
        task_id, task = item
        return run_task(
            task_id,
            task,
            output=output,
            endpoint=endpoint,
            model_id=args.model_id,
            seed=int(args.seed),
            output_limit=int(args.output_limit),
            thinking_token_budget=(int(thinking_token_budget) if thinking_token_budget is not None else None),
            request_timeout=args.request_timeout,
        )

    with ThreadPoolExecutor(max_workers=min(int(args.concurrency), len(task_items))) as executor:
        futures = {executor.submit(run_one, item): item[0] for item in task_items}
        for future in as_completed(futures):
            task_id = futures[future]
            records[task_id] = future.result()
            _write_records(output, panel_raw, panel, records)
    records_path = _write_records(output, panel_raw, panel, records)
    complete = all(records[task_id].get("status") == "complete" for task_id in panel)
    handoff_info: dict[str, Any] | None = None
    error: str | None = None
    if complete:
        try:
            pseudocode = {
                task_id: str(records[task_id]["response"]["content"]) for task_id in sorted(panel)
            }
            payload = build_handoff(
                panel_raw,
                pseudocode,
                teacher_model_family=args.model_family,
                teacher_model_id=args.model_id,
                teacher_endpoint=args.base_url.rstrip("/"),
                seed=int(args.seed),
                prompt_sha256=sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
                rlm_config_sha256=_config_hash(
                    model_id=args.model_id,
                    output_limit=int(args.output_limit),
                    thinking_token_budget=(int(thinking_token_budget) if thinking_token_budget is not None else None),
                ),
                helper_journal_sha256=[],
                teacher_records_sha256=sha256_bytes(records_path.read_bytes()),
                query_inputs_visible_to_teacher=True,
            )
            handoff_path = output / "handoff.json"
            handoff_sha = write_handoff(handoff_path, payload)
            handoff_info = {"path": str(handoff_path), "sha256": handoff_sha, "coverage": payload["coverage"]}
        except Exception as exc:
            complete = False
            error = f"{type(exc).__name__}: {exc}"
    else:
        error = "one or more single-call teacher tasks did not pass natural-stop/content validation"
    final = {
        "schema": SCHEMA,
        "status": "complete" if complete else "failed",
        "error": error,
        "panel_sha256": sha256_bytes(panel_raw),
        "task_digest": sha256_bytes(canonical_json(panel)),
        "task_count": len(panel),
        "records_path": str(records_path),
        "handoff": handoff_info,
        "model_id": args.model_id,
        "model_family": args.model_family,
        "endpoint": args.base_url.rstrip("/"),
        "seed": int(args.seed),
        "context_size": CONTEXT_SIZE,
        "output_limit": int(args.output_limit),
        "thinking_token_budget": (int(thinking_token_budget) if thinking_token_budget is not None else None),
        "one_call_per_task": True,
        "tools_enabled": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_inputs_visible_to_teacher": True,
    }
    _atomic_json(output / "RESULT.json", final)
    if complete:
        _atomic_json(output / "COMPLETED.json", {"status": "complete", "handoff": handoff_info})
    else:
        _atomic_json(output / "FAILED.json", {"status": "failed", "error": error})
    return final


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-family", default=None)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--context-size", type=int, default=CONTEXT_SIZE)
    parser.add_argument("--output-limit", type=int, default=OUTPUT_LIMIT)
    parser.add_argument("--thinking-token-budget", type=int, default=None)
    parser.add_argument("--request-timeout", type=float, default=None)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.model_family is None:
        args.model_family = args.model_id
    if int(args.context_size) != CONTEXT_SIZE:
        raise ValueError(f"context_size must remain {CONTEXT_SIZE}")
    if args.request_timeout is not None and args.request_timeout <= 0:
        raise ValueError("request_timeout must be positive when provided")
    result = run_panel(args)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
