#!/usr/bin/env python3
"""Independently verify an HTTP entity-body capture produced by ARC proxy v1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--minimum-chat-posts", type=int, required=True)
    parser.add_argument("--allow-broken-pipe-captures", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:  # noqa: PLR0912
    args = parse_args()
    identity = load_json(args.capture_root / "proxy_identity.json")
    capture_dirs = sorted(path for path in args.capture_root.iterdir() if path.is_dir())
    if not capture_dirs:
        raise SystemExit("capture root contains no transactions")

    transactions: list[dict[str, Any]] = []
    chat_posts: list[dict[str, Any]] = []
    broken_pipe_transactions: list[dict[str, Any]] = []
    for expected_sequence, capture_dir in enumerate(capture_dirs, start=1):
        request_meta = load_json(capture_dir / "request.json")
        result = load_json(capture_dir / "result.json")
        request_body = capture_dir / "request.body"
        response_body = capture_dir / "response.body"
        partial_response = capture_dir / "response.body.partial"
        path = result["path"].split("?", 1)[0]
        allowed_broken_pipe = (
            args.allow_broken_pipe_captures
            and result["complete"] is False
            and result["error"] == "BrokenPipeError: [Errno 32] Broken pipe"
            and result["method"] == "POST"
            and path in {"/v1/chat/completions", "/v1/responses"}
            and partial_response.is_file()
            and not response_body.exists()
        )
        if allowed_broken_pipe:
            response_body = partial_response
        elif partial_response.exists():
            raise SystemExit(f"unexpected partial response remains: {capture_dir}")
        if request_meta["sequence"] != expected_sequence:
            raise SystemExit(f"non-contiguous capture sequence: {capture_dir}")
        if result["sequence"] != expected_sequence:
            raise SystemExit(f"result sequence mismatch: {capture_dir}")
        if not 200 <= int(result["upstream_status"]) < 300:
            raise SystemExit(f"non-success upstream response: {capture_dir}")
        if request_body.stat().st_size != request_meta["body_bytes"]:
            raise SystemExit(f"request byte count mismatch: {capture_dir}")
        if request_body.stat().st_size != result["request_body_bytes"]:
            raise SystemExit(f"request/result byte count mismatch: {capture_dir}")
        request_sha = sha256(request_body)
        if (
            request_sha
            not in {
                request_meta["body_sha256"],
                result["request_body_sha256"],
            }
            or len({request_sha, request_meta["body_sha256"], result["request_body_sha256"]}) != 1
        ):
            raise SystemExit(f"request SHA-256 mismatch: {capture_dir}")
        if response_body.stat().st_size != result["response_body_bytes"]:
            raise SystemExit(f"response byte count mismatch: {capture_dir}")
        response_sha = sha256(response_body)
        if response_sha != result["response_body_sha256"]:
            raise SystemExit(f"response SHA-256 mismatch: {capture_dir}")

        row = {
            "sequence": expected_sequence,
            "method": result["method"],
            "path": result["path"],
            "request_bytes": result["request_body_bytes"],
            "request_sha256": request_sha,
            "response_bytes": result["response_body_bytes"],
            "response_sha256": response_sha,
            "duration_seconds": result["duration_seconds"],
            "upstream_status": result["upstream_status"],
            "complete": bool(result["complete"]),
            "error": result["error"],
        }
        transactions.append(row)

        if not result["complete"] or result["error"] is not None:
            if allowed_broken_pipe and response_body.stat().st_size > 0:
                broken_pipe_transactions.append(row)
                continue
            raise SystemExit(f"incomplete capture: {capture_dir}")

        if result["method"] == "POST" and result["path"].split("?", 1)[0] in {
            "/v1/chat/completions",
            "/v1/responses",
        }:
            payload = json.loads(request_body.read_bytes())
            if payload.get("model") != args.expected_model:
                raise SystemExit(f"unexpected model in {capture_dir}: {payload.get('model')}")
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                raise SystemExit(f"chat request lacks messages: {capture_dir}")
            chat_posts.append(
                {
                    **row,
                    "model": payload["model"],
                    "stream": bool(payload.get("stream")),
                    "message_count": len(messages),
                    "roles": [str(message.get("role")) for message in messages],
                    "tool_count": len(payload.get("tools") or []),
                    "max_tokens": payload.get("max_tokens"),
                }
            )

    if len(chat_posts) < args.minimum_chat_posts:
        raise SystemExit(f"captured only {len(chat_posts)} chat POSTs; expected at least {args.minimum_chat_posts}")
    if not any(row["message_count"] > 1 for row in chat_posts):
        raise SystemExit("capture contains no multi-turn chat request")
    if not any(row["tool_count"] > 0 for row in chat_posts):
        raise SystemExit("capture contains no native tool schema")

    report = {
        "format_version": 1,
        "status": "PASS_WITH_EXPLICIT_BROKEN_PIPE" if broken_pipe_transactions else "PASS",
        "proxy_identity": identity,
        "capture_transactions": len(transactions),
        "chat_posts": len(chat_posts),
        "request_bytes": sum(row["request_bytes"] for row in transactions),
        "response_bytes": sum(row["response_bytes"] for row in transactions),
        "all_transactions_complete": not broken_pipe_transactions,
        "explicit_broken_pipe_transactions": len(broken_pipe_transactions),
        "explicit_broken_pipe_response_bytes": sum(row["response_bytes"] for row in broken_pipe_transactions),
        "incomplete_capture_policy": (
            "hash-verify and report nonempty BrokenPipeError POST streams; exclude them from complete chat posts"
            if args.allow_broken_pipe_captures
            else "reject every incomplete transaction"
        ),
        "all_entity_hashes_verified": True,
        "contains_multi_turn_request": True,
        "contains_native_tool_schema": True,
        "chat_post_details": chat_posts,
        "transactions": transactions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: report[key] for key in report if key != "transactions"}))


if __name__ == "__main__":
    main()
