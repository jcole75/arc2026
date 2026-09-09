#!/usr/bin/env python3
"""Replay four frozen compaction prompts with and without Qwen thinking.

The default mode is plan-only.  ``--execute`` is required to send requests to
an endpoint.  The source request bodies and replay response streams stay on
the configured 8T stage directory; receipts contain hashes and timing
metadata, never prompt or response content.  This is a cost/latency and
summary-fidelity diagnostic, not an ARC accuracy experiment.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE = Path("/media/jcole75/8T/arc2026-runs/opencode_qwen38_compaction_replay4_20260908")
DEFAULT_PROVENANCE = Path(
    "/media/jcole75/8T/arc2026-runs/opencode_rlm_public_eval120_uncapped_20260907/"
    "distillation_archive/TEACHER_RUNTIME_PROVENANCE.json"
)
DEFAULT_MODEL = "qwen38-l4-opencode-highctx"
# The frozen native OpenCode requests used 32000.  Both replay arms use the
# same value so the control preserves the recorded behavior; callers can pass
# --max-tokens 32768 when explicitly testing the larger matched allowance.
DEFAULT_MAX_TOKENS = 32000
CONTEXT_LIMIT = 65536
SELECTED_SEQUENCES = (92, 93, 95, 96)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iso_utc(unix: float | None) -> str | None:
    return dt.datetime.fromtimestamp(unix, dt.timezone.utc).isoformat() if unix is not None else None


def request_messages_summary(messages: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return {"count": 0, "rows": rows}
    for message in messages:
        if not isinstance(message, Mapping):
            rows.append({"role": None, "content_chars": len(str(message))})
            continue
        content = message.get("content", "")
        rows.append(
            {
                "role": message.get("role"),
                "content_chars": len(str(content)),
                "has_conversation_marker": "<conversation>" in str(content),
                "has_template_marker": "<template>" in str(content),
                "has_prior_summary_marker": "<prior-summary>" in str(content),
            }
        )
    return {"count": len(rows), "rows": rows}


def load_source_items(stage: Path) -> list[dict[str, Any]]:
    """Load exactly the frozen four source bodies and validate their hashes."""
    request_dir = stage / "requests"
    if not request_dir.is_dir():
        raise FileNotFoundError(request_dir)
    items: list[dict[str, Any]] = []
    for sequence in SELECTED_SEQUENCES:
        prefix = f"{sequence:06d}"
        body_path = request_dir / f"{prefix}.request.body"
        metadata_path = request_dir / f"{prefix}.request.json"
        result_path = request_dir / f"{prefix}.result.json"
        if not body_path.is_file() or not metadata_path.is_file() or not result_path.is_file():
            raise FileNotFoundError(f"missing staged source files for sequence {sequence}")
        body_bytes = body_path.read_bytes()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        result_metadata = json.loads(result_path.read_text(encoding="utf-8"))
        if metadata.get("body_sha256") != sha256_bytes(body_bytes):
            raise RuntimeError(f"source body hash mismatch for sequence {sequence}")
        if metadata.get("sequence") != sequence or metadata.get("method") != "POST" or metadata.get("path") != "/v1/chat/completions":
            raise RuntimeError(f"unexpected request metadata for sequence {sequence}")
        if result_metadata.get("sequence") != sequence or not result_metadata.get("complete") or result_metadata.get("upstream_status") != 200:
            raise RuntimeError(f"source compaction request {sequence} was not complete/HTTP 200")
        body = json.loads(body_bytes)
        if not isinstance(body, Mapping):
            raise RuntimeError(f"source body is not an object for sequence {sequence}")
        messages = body.get("messages")
        marker_text = " ".join(str(m.get("content", "")) for m in messages if isinstance(m, Mapping)) if isinstance(messages, list) else ""
        if "<conversation>" not in marker_text or "<template>" not in marker_text:
            raise RuntimeError(f"sequence {sequence} is not a genuine compaction request")
        items.append(
            {
                "sequence": sequence,
                "source_body_path": str(body_path),
                "source_metadata_path": str(metadata_path),
                "source_body_sha256": sha256_bytes(body_bytes),
                "source_body_bytes": len(body_bytes),
                "source_request": {
                    "sequence": metadata.get("sequence"),
                    "started_unix": metadata.get("started_unix"),
                    "started_utc": iso_utc(metadata.get("started_unix")),
                    "method": metadata.get("method"),
                    "path": metadata.get("path"),
                    "body_bytes": metadata.get("body_bytes"),
                    "body_sha256": metadata.get("body_sha256"),
                },
                "source_result": {
                    "complete": result_metadata.get("complete"),
                    "upstream_status": result_metadata.get("upstream_status"),
                    "duration_seconds": result_metadata.get("duration_seconds"),
                    "finished_unix": result_metadata.get("finished_unix"),
                    "finished_utc": iso_utc(result_metadata.get("finished_unix")),
                },
                "source_body": body,
                "source_messages": request_messages_summary(messages),
            }
        )
    if [item["sequence"] for item in items] != list(SELECTED_SEQUENCES):
        raise RuntimeError("selected source order is not chronological")
    return items


def load_exact_tokenizer(provenance_path: Path, work_dir: Path):
    """Reconstruct the saved Qwen tokenizer without copying request payloads."""
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    files = provenance["small_model_files"]
    source = provenance_path.parent / "teacher_tokenizer.json"
    expected_sha = files["tokenizer.json"]["sha256"]
    if sha256_file(source) != expected_sha:
        raise RuntimeError("teacher tokenizer does not match provenance")
    tokenizer_dir = work_dir / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    # Only tokenizer/configuration files are written to temporary storage;
    # replay prompts remain in the 8T stage directory and are read in memory.
    shutil.copyfile(source, tokenizer_dir / "tokenizer.json")
    for filename in ("config.json", "generation_config.json", "tokenizer_config.json", "model.safetensors.index.json"):
        (tokenizer_dir / filename).write_text(files[filename]["text"], encoding="utf-8")
    template = files["chat_template.jinja"]["text"]
    (tokenizer_dir / "chat_template.jinja").write_text(template, encoding="utf-8")
    from transformers import Qwen2TokenizerFast, __version__ as transformers_version

    tokenizer = Qwen2TokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
    tokenizer.chat_template = template
    return tokenizer, {
        "provenance_path": str(provenance_path),
        "provenance_sha256": sha256_file(provenance_path),
        "tokenizer_sha256": expected_sha,
        "tokenizer_size_bytes": source.stat().st_size,
        "template_sha256": sha256_bytes(template.encode("utf-8")),
        "template_size_bytes": len(template.encode("utf-8")),
        "transformers_version": transformers_version,
        "tokenizer_class": type(tokenizer).__name__,
    }


def input_token_count(encoded: Any) -> int:
    """Count one prompt, including transformers versions returning BatchEncoding.

    len(BatchEncoding) counts fields, not tokens. Reject ambiguous batches so a
    preflight cannot silently approve a request using a fabricated small count.
    """
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, (list, tuple)) or not encoded:
        raise ValueError("Expected nonempty input_ids for one prompt")
    if isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError("Expected one prompt, not a batch")
        encoded = encoded[0]
    if not encoded or any(isinstance(x, bool) or not isinstance(x, int) for x in encoded):
        raise ValueError("Expected integer token IDs")
    return len(encoded)


def token_fit(items: list[dict[str, Any]], tokenizer, max_tokens: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in items:
        messages = item["source_body"]["messages"]
        mode_counts: dict[str, int] = {}
        for mode, kwargs in (
            ("default", {}),
            ("nonthinking", {"enable_thinking": False}),
        ):
            encoded = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                **kwargs,
            )
            mode_counts[mode] = input_token_count(encoded)
        item["token_fit"] = {
            "default_input_tokens": mode_counts["default"],
            "nonthinking_input_tokens": mode_counts["nonthinking"],
            "default_total_tokens": mode_counts["default"] + max_tokens,
            "nonthinking_total_tokens": mode_counts["nonthinking"] + max_tokens,
            "context_limit": CONTEXT_LIMIT,
            "max_tokens": max_tokens,
            "default_fits": mode_counts["default"] + max_tokens <= CONTEXT_LIMIT,
            "nonthinking_fits": mode_counts["nonthinking"] + max_tokens <= CONTEXT_LIMIT,
        }
        rows.append({"sequence": item["sequence"], **item["token_fit"]})
    return rows


def build_arm_body(source: Mapping[str, Any], arm: str, model: str, max_tokens: int) -> bytes:
    body = copy.deepcopy(dict(source))
    body["model"] = model
    body["max_tokens"] = max_tokens
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    if arm == "default":
        # Preserve the provider's default thinking behavior.  Remove only
        # explicit switches so the comparison is default versus no-thinking.
        body.pop("reasoning_effort", None)
        body.pop("chat_template_kwargs", None)
    elif arm == "nonthinking":
        # Isolate the template switch.  Keep the legacy control's absent
        # reasoning_effort field rather than changing it to a new effort mode.
        body.pop("reasoning_effort", None)
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def endpoint_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"


def replay_one(
    url: str,
    body_bytes: bytes,
    api_key: str | None,
    request_timeout: float | None,
    response_path: Path,
) -> dict[str, Any]:
    """Send one stream and retain raw response bytes at the 8T stage.

    The response is parsed for usage/finish metadata while it is streamed, but
    content is never printed or copied into the JSON receipt.  A missing
    terminal marker or finish reason is reported as an incomplete stream and
    the partial raw response remains available for audit.
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=body_bytes, method="POST", headers=headers)
    started = time.monotonic()
    first_byte: float | None = None
    chunks = 0
    finish_reasons: list[str] = []
    usage: dict[str, Any] | None = None
    response_model: str | None = None
    http_status: int | None = None
    error: dict[str, Any] | None = None
    terminal_marker_seen = False
    response_bytes = 0
    response_digest = hashlib.sha256()
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_handle: Any = None
    try:
        response_handle = response_path.open("wb")
        with urllib.request.urlopen(request, timeout=request_timeout) as response:
            http_status = response.status
            for raw_line in response:
                response_handle.write(raw_line)
                response_digest.update(raw_line)
                response_bytes += len(raw_line)
                if first_byte is None:
                    first_byte = time.monotonic()
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload_text = line[5:].strip()
                if payload_text == "[DONE]":
                    terminal_marker_seen = True
                    break
                try:
                    payload = json.loads(payload_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, Mapping):
                    continue
                chunks += 1
                if payload.get("model") is not None:
                    response_model = str(payload["model"])
                candidate_usage = payload.get("usage")
                if isinstance(candidate_usage, Mapping):
                    usage = dict(candidate_usage)
                choices = payload.get("choices")
                if isinstance(choices, list):
                    for choice in choices:
                        if isinstance(choice, Mapping) and choice.get("finish_reason") is not None:
                            finish_reasons.append(str(choice["finish_reason"]))
    except urllib.error.HTTPError as exc:
        http_status = exc.code
        # Consume the error body only in memory.  It is not generated summary
        # content and is never persisted or printed.
        try:
            exc.read()
        except OSError:
            pass
        error = {"type": "HTTPError", "status": exc.code, "reason": str(exc.reason)}
    except Exception as exc:  # receipt records transport failures without content
        error = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if response_handle is not None:
            response_handle.close()
    finished = time.monotonic()
    finish_reason_seen = bool(finish_reasons)
    response_complete = http_status == 200 and terminal_marker_seen and finish_reason_seen and error is None
    if http_status == 200 and not response_complete and error is None:
        missing = []
        if not terminal_marker_seen:
            missing.append("[DONE]")
        if not finish_reason_seen:
            missing.append("finish_reason")
        error = {"type": "IncompleteStream", "missing": missing}
    return {
        "http_status": http_status,
        "response_model": response_model,
        "chunks": chunks,
        "finish_reasons": finish_reasons,
        "usage": usage,
        "first_byte_seconds": (first_byte - started) if first_byte is not None else None,
        "elapsed_seconds": finished - started,
        "terminal_marker_seen": terminal_marker_seen,
        "finish_reason_seen": finish_reason_seen,
        "response_complete": response_complete,
        "response_path": str(response_path) if response_bytes else None,
        "response_sha256": response_digest.hexdigest() if response_bytes else None,
        "response_bytes": response_bytes,
        "error": error,
    }


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Remote served/model alias used for both arms")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL; required with --execute")
    parser.add_argument("--api-key", default=None, help="Optional endpoint key; omitted from receipt")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--request-timeout", type=float, default=None, help="Optional per-request timeout; default has no wall timeout")
    parser.add_argument("--execute", action="store_true", help="Send the frozen pairs to --base-url")
    parser.add_argument("--out", type=Path, default=None, help="Receipt path; defaults inside --stage")
    args = parser.parse_args()
    stage = args.stage.resolve()
    out_path = (args.out or (stage / "REPLAY_RECEIPT.json")).resolve()
    receipt: dict[str, Any] = {
        "schema": "qwen38-compaction-paired-replay/v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "PLAN_ONLY" if not args.execute else "FAIL",
        "execute": bool(args.execute),
        "label_safe": True,
        "arc_labels_loaded": False,
        "response_content_persisted": False,
        "response_content_printed": False,
        "response_stage": str(stage / "responses"),
        "source_stage": str(stage),
        "source_remote_run": "/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_random_eval15_uncapped_20260907",
        "source_selection": {
            "sequences": list(SELECTED_SEQUENCES),
            "selection_rule": "first four chronological genuine compaction requests with <conversation> and <template> markers",
            "source_http_capture": "http_capture/<sequence>_post_2e3b96fc12/request.body",
            "source_response_bodies_copied": False,
        },
        "comparison": {
            "arms": ["default", "nonthinking"],
            "max_tokens_both_arms": args.max_tokens,
            "context_limit": CONTEXT_LIMIT,
            "order": "AB for sequences 92/93; BA for sequences 95/96",
            "order_definition": "A=default provider thinking, B=explicit enable_thinking=false",
            "sequential": True,
            "arbitrary_wall_deadline": False,
        },
        "target": {"model": args.model, "base_url_recorded": bool(args.base_url), "api_key_recorded": False},
    }
    temp_root = Path(tempfile.mkdtemp(prefix="qwen38-replay-tokenizer-"))
    try:
        items = load_source_items(stage)
        tokenizer, tokenizer_meta = load_exact_tokenizer(args.provenance.resolve(), temp_root)
        receipt["tokenizer"] = tokenizer_meta
        fit_rows = token_fit(items, tokenizer, args.max_tokens)
        receipt["token_fit"] = fit_rows
        if not all(row["default_fits"] and row["nonthinking_fits"] for row in fit_rows):
            raise RuntimeError("one or more replay prompts exceed 65536 with the requested 32768 output allowance")
        frozen_items: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            first_arm = "default" if index < 2 else "nonthinking"
            second_arm = "nonthinking" if first_arm == "default" else "default"
            attempts = []
            for order_index, arm in enumerate((first_arm, second_arm), start=1):
                body_bytes = build_arm_body(item["source_body"], arm, args.model, args.max_tokens)
                attempts.append(
                    {
                        "order_index": order_index,
                        "arm": arm,
                        "body_sha256": sha256_bytes(body_bytes),
                        "body_bytes": len(body_bytes),
                        "source_seed": item["source_body"].get("seed"),
                        "max_tokens": args.max_tokens,
                    }
                )
                if args.execute:
                    if not args.base_url:
                        raise ValueError("--base-url is required with --execute")
                    attempts[-1]["result"] = replay_one(
                        endpoint_url(args.base_url),
                        body_bytes,
                        args.api_key,
                        args.request_timeout,
                        stage / "responses" / f"{item['sequence']:06d}.{order_index}.{arm}.response.sse",
                    )
                    receipt["response_content_persisted"] = receipt["response_content_persisted"] or bool(
                        attempts[-1]["result"].get("response_bytes")
                    )
            frozen_items.append(
                {
                    "sequence": item["sequence"],
                    "source_body_path": item["source_body_path"],
                    "source_body_sha256": item["source_body_sha256"],
                    "source_body_bytes": item["source_body_bytes"],
                    "source_request": item["source_request"],
                    "source_result": item["source_result"],
                    "source_messages": item["source_messages"],
                    "token_fit": item["token_fit"],
                    "attempts": attempts,
                }
            )
            # Preserve a partial receipt after every pair if executing.  This
            # keeps interruption auditable without retaining generated text.
            receipt["items"] = frozen_items
            if args.execute:
                receipt["status"] = "RUNNING"
                write_json(out_path, receipt)
        receipt["items"] = frozen_items
        receipt["status"] = "COMPLETE" if args.execute else "PLAN_READY"
        if args.execute:
            receipt["endpoint"] = endpoint_url(args.base_url or "")
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
    write_json(out_path, receipt)
    print(json.dumps({"status": receipt["status"], "out": str(out_path), "items": len(receipt.get("items", []))}, sort_keys=True))
    return 0 if receipt["status"] in {"PLAN_READY", "COMPLETE"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
