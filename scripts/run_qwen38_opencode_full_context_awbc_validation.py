#!/usr/bin/env python3
"""Freeze label-safe full-context native-action responses for AWBC validation.

This process never accepts ARC solutions and never executes model output.  It
replays the sealed production OpenCode context prefixes byte-for-byte at the
JSON-object level, writes exact request/response bytes, and exits.  A separate
host-only process performs demonstration-only verification afterward.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib import error, request


PLAN_SCHEMA = "qwen38-opencode-full-context-awbc-sweep-v3"
CONTEXT_SCHEMA = "qwen38-opencode-target-free-validation-context-bundle-v1"
OUTPUT_SCHEMA = "qwen38-opencode-full-context-awbc-frozen-generation-v1"
MODEL_IDENTITY_SCHEMA = "qwen38-opencode-full-context-awbc-served-model-set-v1"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(encoded)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_context_bundle(root: Path, expected_sha256s_sha256: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sums = root / "SHA256SUMS"
    if sha256_file(sums) != expected_sha256s_sha256:
        raise RuntimeError("validation context SHA256SUMS identity mismatch")
    expected_names = {"contexts.jsonl", "manifest.json"}
    seen: set[str] = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        if name in seen or name not in expected_names or sha256_file(root / name) != digest:
            raise RuntimeError(f"validation context identity mismatch: {name}")
        seen.add(name)
    if seen != expected_names:
        raise RuntimeError("validation context manifest is incomplete")
    manifest = load_json(root / "manifest.json")
    if (
        manifest.get("schema_version") != CONTEXT_SCHEMA
        or manifest.get("status") != "PASS"
        or manifest.get("counts") != {"contexts": 5, "tasks": 5}
        or manifest.get("separation", {}).get("final_assistant_response_present") is not False
        or manifest.get("separation", {}).get("target_tool_calls_present") is not False
        or manifest.get("label_safety", {}).get("query_labels_present") is not False
        or manifest.get("label_safety", {}).get("test_outputs_present") is not False
    ):
        raise RuntimeError("validation context contract failed")
    rows = [
        json.loads(line) for line in (root / "contexts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    task_ids = [row.get("metadata", {}).get("task_id") for row in rows]
    if task_ids != manifest.get("task_ids") or len(task_ids) != len(set(task_ids)):
        raise RuntimeError("validation context task identity mismatch")
    for row in rows:
        messages = row.get("messages")
        tools = row.get("tools")
        metadata = row.get("metadata") or {}
        if (
            not isinstance(messages, list)
            or not messages
            or not isinstance(tools, list)
            or len(tools) != 9
            or metadata.get("context_sha256") != canonical_sha256({"messages": messages, "tools": tools})
        ):
            raise RuntimeError(f"invalid context row: {metadata.get('task_id')}")
    return manifest, rows


def check_plan(path: Path, contexts_root: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    plan = load_json(path)
    if plan.get("schema_version") != PLAN_SCHEMA or plan.get("status") != "preregistered":
        raise RuntimeError("unexpected or non-preregistered plan")
    validation = plan.get("validation_generation") or {}
    sampling = validation.get("sampling") or {}
    expected_sampling = {
        "seeds": [20260902, 20260903],
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "max_completion_tokens": 8192,
        "reasoning_effort": "xhigh",
        "enable_thinking": True,
        "tool_choice": "auto",
        "concurrency": 8,
        "request_attempts": 1,
        "request_timeout_seconds": 1200,
    }
    if sampling != expected_sampling:
        raise RuntimeError("validation sampling does not match the frozen recipe")
    if (
        validation.get("sha256sums_sha256") is None
        or validation.get("contexts_jsonl_sha256") is None
        or validation.get("tasks") != 5
        or validation.get("contexts") != 5
        or validation.get("target_actions_present") is not False
        or validation.get("host_verification_after_each_generated_response_is_frozen") is not True
        or validation.get("verification_feedback_returned_to_model") is not False
        or validation.get("response_contract", {}).get("generated_test_execution") is not False
        or validation.get("response_contract", {}).get("served_model_identity_required") is not True
    ):
        raise RuntimeError("validation-generation plan contract failed")
    admission = validation.get("context_admission") or {}
    if (
        admission.get("schema_version") != "qwen38-opencode-full-context-awbc-context-admission-v1"
        or admission.get("context_size") != 65536
        or admission.get("output_limit") != sampling["max_completion_tokens"]
        or admission.get("maximum_prompt_tokens") != 22364
        or admission.get("longest_prompt_task_id") != "31f7f899"
        or admission.get("margin_tokens")
        != admission["context_size"] - admission["maximum_prompt_tokens"] - admission["output_limit"]
        or admission.get("real_server_mixed_model_concurrency") != sampling["concurrency"]
        or admission.get("real_server_admission_required_before_validation_generation") is not True
    ):
        raise RuntimeError("validation context-admission contract failed")
    expected_root = Path(validation["path"])
    if not contexts_root.resolve().samefile(expected_root.resolve()):
        raise RuntimeError("validation context root differs from preregistration")
    return plan, sha256_file(path), sampling


def validate_model_identity(
    identity: dict[str, Any],
    *,
    model_id: str,
    plan: dict[str, Any],
    plan_sha256: str,
) -> None:
    models = identity.get("models") or {}
    model_entry = models.get(model_id)
    server = identity.get("server") or {}
    if (
        identity.get("schema_version") != MODEL_IDENTITY_SCHEMA
        or identity.get("status") != "PASS"
        or identity.get("plan_sha256") != plan_sha256
        or identity.get("base_model", {}).get("revision") != plan["model"]["revision"]
        or identity.get("base_model", {}).get("snapshot_marker_sha256") != plan["model"]["snapshot_marker_sha256"]
        or not isinstance(model_entry, dict)
        or model_entry.get("kind") not in {"base", "adapter"}
        or set(models)
        != {
            "qwen38-awbc-base",
            "fullctx_lr1e6_s2",
            "fullctx_lr1e6_s4",
            "fullctx_lr1e6_s9",
        }
        or any(
            not isinstance(server.get(key), str) or len(server[key]) != 64
            for key in ("command_sha256", "container_inspect_sha256", "models_response_sha256")
        )
    ):
        raise RuntimeError("served-model identity contract failed")
    expected_entries = {
        "qwen38-awbc-base": ("base", None),
        "fullctx_lr1e6_s2": ("adapter", 2),
        "fullctx_lr1e6_s4": ("adapter", 4),
        "fullctx_lr1e6_s9": ("adapter", 9),
    }
    for name, (kind, update) in expected_entries.items():
        entry = models[name]
        if entry.get("kind") != kind:
            raise RuntimeError(f"served-model kind mismatch: {name}")
        if kind == "adapter" and (
            entry.get("arm_id") != "fullctx_lr1e6"
            or entry.get("update") != update
            or not isinstance(entry.get("adapter_config_sha256"), str)
            or len(entry["adapter_config_sha256"]) != 64
            or not isinstance(entry.get("adapter_model_sha256"), str)
            or len(entry["adapter_model_sha256"]) != 64
        ):
            raise RuntimeError(f"served adapter identity mismatch: {name}")


def check_model_identity(
    path: Path,
    *,
    model_id: str,
    plan: dict[str, Any],
    plan_sha256: str,
) -> tuple[dict[str, Any], str, bytes]:
    raw = path.read_bytes()
    identity = json.loads(raw)
    if not isinstance(identity, dict):
        raise RuntimeError("served-model identity is not an object")
    validate_model_identity(identity, model_id=model_id, plan=plan, plan_sha256=plan_sha256)
    return identity, sha256_bytes(raw), raw


def response_summary(payload: dict[str, Any] | None) -> dict[str, Any]:
    choices = (payload or {}).get("choices") or []
    message = (choices[0].get("message") or {}) if len(choices) == 1 else {}
    calls = message.get("tool_calls") or []
    return {
        "choice_count": len(choices),
        "finish_reason": choices[0].get("finish_reason") if len(choices) == 1 else None,
        "tool_call_count": len(calls) if isinstance(calls, list) else 0,
        "tool_names": [str((call.get("function") or {}).get("name")) for call in calls]
        if isinstance(calls, list)
        else [],
        "assistant_content_nonempty": bool(str(message.get("content") or "").strip()),
        "reasoning_content_nonempty": bool(str(message.get("reasoning_content") or "").strip()),
    }


def post_json(url: str, body: bytes, timeout: float) -> bytes:
    req = request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with request.urlopen(req, timeout=timeout) as response:
        return response.read()


def build_request_payload(
    row: dict[str, Any],
    *,
    seed: int,
    model_id: str,
    sampling: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": model_id,
        "messages": copy.deepcopy(row["messages"]),
        "tools": copy.deepcopy(row["tools"]),
        "tool_choice": sampling["tool_choice"],
        "max_tokens": sampling["max_completion_tokens"],
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "top_k": sampling["top_k"],
        "seed": seed,
        "reasoning_effort": sampling["reasoning_effort"],
        "chat_template_kwargs": {"enable_thinking": sampling["enable_thinking"]},
    }


def encode_request_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def generate_one(
    *,
    row: dict[str, Any],
    seed: int,
    model_id: str,
    base_url: str,
    sampling: dict[str, Any],
) -> dict[str, Any]:
    metadata = row["metadata"]
    payload = build_request_payload(row, seed=seed, model_id=model_id, sampling=sampling)
    body = encode_request_payload(payload)
    response_bytes: bytes | None = None
    parsed: dict[str, Any] | None = None
    failure: str | None = None
    attempts = 0
    started = time.time()
    for attempt in range(1, sampling["request_attempts"] + 1):
        attempts = attempt
        try:
            response_bytes = post_json(
                base_url.rstrip("/") + "/v1/chat/completions",
                body,
                sampling["request_timeout_seconds"],
            )
            value = json.loads(response_bytes)
            if not isinstance(value, dict):
                raise ValueError("response JSON is not an object")
            parsed = value
            failure = None
            break
        except (error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            failure = f"{type(exc).__name__}: {exc}"
    ended = time.time()
    return {
        "task_id": metadata["task_id"],
        "seed": seed,
        "model_id": model_id,
        "context_sha256": metadata["context_sha256"],
        "before_solver_sha256": metadata["before_solver_sha256"],
        "request_attempts": attempts,
        "request_error": failure,
        "started_unix": started,
        "ended_unix": ended,
        "elapsed_seconds": ended - started,
        "request_body_b64": base64.b64encode(body).decode("ascii"),
        "request_body_sha256": sha256_bytes(body),
        "response_body_b64": base64.b64encode(response_bytes).decode("ascii") if response_bytes is not None else None,
        "response_body_sha256": sha256_bytes(response_bytes) if response_bytes is not None else None,
        "response_frozen": response_bytes is not None,
        "usage": (parsed or {}).get("usage") or {},
        "response_summary": response_summary(parsed),
        "generated_action_executed": False,
        "host_verifier_executed": False,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--plan-path", type=Path, required=True)
    result.add_argument("--contexts-root", type=Path, required=True)
    result.add_argument("--model-id", required=True)
    result.add_argument("--model-identity-path", type=Path, required=True)
    result.add_argument("--base-url", default="http://127.0.0.1:8000")
    result.add_argument("--output", type=Path, required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")
    plan, plan_sha256, sampling = check_plan(args.plan_path, args.contexts_root)
    model_identity, model_identity_sha256, model_identity_bytes = check_model_identity(
        args.model_identity_path,
        model_id=args.model_id,
        plan=plan,
        plan_sha256=plan_sha256,
    )
    validation = plan["validation_generation"]
    manifest, rows = verify_context_bundle(args.contexts_root, validation["sha256sums_sha256"])
    if sha256_file(args.contexts_root / "contexts.jsonl") != validation["contexts_jsonl_sha256"]:
        raise RuntimeError("validation contexts JSONL identity mismatch")
    started = time.time()
    result = {
        "schema_version": OUTPUT_SCHEMA,
        "status": "running",
        "plan_sha256": plan_sha256,
        "runner_sha256": sha256_file(Path(__file__)),
        "served_model_identity_sha256": model_identity_sha256,
        "served_model_identity_file_b64": base64.b64encode(model_identity_bytes).decode("ascii"),
        "served_model_identity": model_identity,
        "inputs": {
            "contexts_sha256s_sha256": validation["sha256sums_sha256"],
            "contexts_jsonl_sha256": validation["contexts_jsonl_sha256"],
            "task_ids": manifest["task_ids"],
            "model_id": args.model_id,
            "seeds": sampling["seeds"],
        },
        "sampling": sampling,
        "label_safety": {
            "solutions_file_accepted": False,
            "target_actions_available": False,
            "generated_action_executed": False,
            "host_verifier_executed": False,
            "verification_feedback_returned_to_model": False,
        },
        "records": [],
    }
    atomic_json(args.output, result)
    work = [(row, seed) for seed in sampling["seeds"] for row in rows]
    with ThreadPoolExecutor(max_workers=sampling["concurrency"]) as pool:
        futures = {
            pool.submit(
                generate_one,
                row=row,
                seed=seed,
                model_id=args.model_id,
                base_url=args.base_url,
                sampling=sampling,
            ): (row["metadata"]["task_id"], seed)
            for row, seed in work
        }
        for future in as_completed(futures):
            result["records"].append(future.result())
            result["records"].sort(key=lambda item: (item["seed"], item["task_id"]))
            atomic_json(args.output, result)
    result["status"] = "complete"
    result["wall_seconds"] = time.time() - started
    result["counts"] = {
        "requests": len(result["records"]),
        "request_errors": sum(bool(row["request_error"]) for row in result["records"]),
        "frozen_responses": sum(bool(row["response_frozen"]) for row in result["records"]),
        "completion_tokens": sum(
            int((row.get("usage") or {}).get("completion_tokens") or 0) for row in result["records"]
        ),
    }
    atomic_json(args.output, result)
    print(json.dumps({"status": "complete", **result["counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
