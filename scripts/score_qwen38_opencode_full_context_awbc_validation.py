#!/usr/bin/env python3
"""Verify frozen full-context AWBC native actions on demonstrations only.

The generator cannot import this process and this process accepts no solution
file.  It reconstructs only ``solver.py`` mutations from already-frozen HTTP
responses, then invokes the isolated training-only verifier.
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for import_root in (ROOT, SCRIPTS):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts import build_opencode_state_action_journal as journal  # noqa: E402
from scripts import run_qwen38_opencode_full_context_awbc_validation as generator  # noqa: E402

from src.modules.opencode_arc_runner import SOLVER_STUB  # noqa: E402


OUTPUT_SCHEMA = "qwen38-opencode-full-context-awbc-training-verifier-v1"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("tool arguments are not a JSON object")
    return value


def solver_path(arguments: dict[str, Any]) -> str:
    value = arguments.get("filePath") or arguments.get("path")
    if not isinstance(value, str) or Path(value).name != "solver.py":
        raise ValueError("native action does not target solver.py")
    return value


def reconstruct_native_actions(payload: dict[str, Any], initial_source: str = SOLVER_STUB) -> dict[str, Any]:
    choices = payload.get("choices") or []
    if len(choices) != 1:
        return {"valid": False, "error": "response must contain exactly one choice"}
    choice = choices[0]
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    if choice.get("finish_reason") != "tool_calls" or not isinstance(calls, list) or not calls:
        return {"valid": False, "error": "response did not finish with native tool calls"}
    source = initial_source
    actions: list[dict[str, Any]] = []
    try:
        for call in calls:
            function = call.get("function") or {}
            name = function.get("name")
            arguments = parse_arguments(function.get("arguments"))
            path = solver_path(arguments)
            before_sha256 = sha256_bytes(source.encode())
            if name == "write":
                content = arguments.get("content")
                if not isinstance(content, str):
                    raise ValueError("write content is not a string")
                source = content
            elif name == "edit":
                source = journal.apply_edit(source, arguments)
            else:
                raise ValueError(f"non-mutation tool returned: {name}")
            if len(source.encode()) > 262_144:
                raise ValueError("reconstructed solver exceeds 256 KiB")
            actions.append(
                {
                    "tool": name,
                    "file": path,
                    "before_solver_sha256": before_sha256,
                    "after_solver_sha256": sha256_bytes(source.encode()),
                }
            )
    except (json.JSONDecodeError, ValueError) as exc:
        return {"valid": False, "error": str(exc)}
    return {
        "valid": True,
        "error": None,
        "actions": actions,
        "source": source,
        "source_sha256": sha256_bytes(source.encode()),
        "source_bytes": len(source.encode()),
        "assistant_content_nonempty": bool(str(message.get("content") or "").strip()),
        "reasoning_content_nonempty": bool(str(message.get("reasoning_content") or "").strip()),
    }


def verifier_key(value: dict[str, Any]) -> tuple[int, int, float]:
    return (
        int(bool(value.get("passed"))),
        int(value.get("pair_passes") or 0),
        float(value.get("mean_pair_cell_accuracy") or 0.0),
    )


def decode_frozen_response(row: dict[str, Any]) -> dict[str, Any]:
    encoded = row.get("response_body_b64")
    digest = row.get("response_body_sha256")
    if not row.get("response_frozen") or not isinstance(encoded, str) or not isinstance(digest, str):
        raise ValueError("response was not frozen")
    raw = base64.b64decode(encoded, validate=True)
    if sha256_bytes(raw) != digest:
        raise ValueError("frozen response hash mismatch")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("frozen response is not a JSON object")
    return value


def verify_frozen_request(
    row: dict[str, Any],
    *,
    context: dict[str, Any],
    model_id: str,
    sampling: dict[str, Any],
) -> None:
    encoded = row.get("request_body_b64")
    digest = row.get("request_body_sha256")
    if not isinstance(encoded, str) or not isinstance(digest, str):
        raise ValueError("request was not frozen")
    raw = base64.b64decode(encoded, validate=True)
    if sha256_bytes(raw) != digest:
        raise ValueError("frozen request hash mismatch")
    expected = generator.encode_request_payload(
        generator.build_request_payload(
            context,
            seed=int(row["seed"]),
            model_id=model_id,
            sampling=sampling,
        )
    )
    if raw != expected:
        raise ValueError("frozen request bytes differ from sealed context and sampling")


def check_generated(generated: dict[str, Any], generated_path: Path) -> None:
    if (
        generated.get("schema_version") != generator.OUTPUT_SCHEMA
        or generated.get("status") != "complete"
        or generated.get("label_safety")
        != {
            "solutions_file_accepted": False,
            "target_actions_available": False,
            "generated_action_executed": False,
            "host_verifier_executed": False,
            "verification_feedback_returned_to_model": False,
        }
        or generated.get("counts", {}).get("requests") != 10
        or generated.get("counts", {}).get("frozen_responses") != 10
    ):
        raise RuntimeError(f"frozen generation contract failed: {generated_path}")


def verify_embedded_model_identity(
    generated: dict[str, Any],
    *,
    plan: dict[str, Any],
    plan_sha256: str,
) -> dict[str, Any]:
    encoded = generated.get("served_model_identity_file_b64")
    digest = generated.get("served_model_identity_sha256")
    identity = generated.get("served_model_identity")
    if not isinstance(encoded, str) or not isinstance(digest, str) or not isinstance(identity, dict):
        raise RuntimeError("served-model identity evidence is incomplete")
    raw = base64.b64decode(encoded, validate=True)
    if sha256_bytes(raw) != digest or json.loads(raw) != identity:
        raise RuntimeError("served-model identity evidence hash mismatch")
    generator.validate_model_identity(
        identity,
        model_id=generated["inputs"]["model_id"],
        plan=plan,
        plan_sha256=plan_sha256,
    )
    return identity


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--generated", type=Path, required=True)
    result.add_argument("--plan-path", type=Path, required=True)
    result.add_argument("--contexts-root", type=Path, required=True)
    result.add_argument("--challenges", type=Path, required=True)
    result.add_argument("--scratch-root", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    return result


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912
    args = parser().parse_args(argv)
    if args.output.exists() or args.scratch_root.exists():
        raise SystemExit("output and scratch root must not already exist")
    plan, plan_sha256, sampling = generator.check_plan(args.plan_path, args.contexts_root)
    validation = plan["validation_generation"]
    if sha256_file(args.challenges) != validation["challenges_sha256"]:
        raise RuntimeError("challenge identity mismatch")
    manifest, contexts = generator.verify_context_bundle(
        args.contexts_root,
        validation["sha256sums_sha256"],
    )
    context_by_task = {row["metadata"]["task_id"]: row for row in contexts}
    challenges = load_json(args.challenges)
    generated = load_json(args.generated)
    check_generated(generated, args.generated)
    model_identity = verify_embedded_model_identity(
        generated,
        plan=plan,
        plan_sha256=plan_sha256,
    )
    expected_inputs = {
        "contexts_sha256s_sha256": validation["sha256sums_sha256"],
        "contexts_jsonl_sha256": validation["contexts_jsonl_sha256"],
        "task_ids": manifest["task_ids"],
        "model_id": generated["inputs"]["model_id"],
        "seeds": sampling["seeds"],
    }
    if generated.get("plan_sha256") != plan_sha256 or generated.get("inputs") != expected_inputs:
        raise RuntimeError("frozen generation identity mismatch")
    expected_pairs = {(task_id, seed) for seed in sampling["seeds"] for task_id in manifest["task_ids"]}
    actual_pairs = {(row.get("task_id"), row.get("seed")) for row in generated["records"]}
    if actual_pairs != expected_pairs or len(generated["records"]) != len(expected_pairs):
        raise RuntimeError("frozen generation sample set mismatch")

    args.scratch_root.mkdir(parents=True)
    started = time.time()
    before_by_task: dict[str, dict[str, Any]] = {}
    for task_id in manifest["task_ids"]:
        context = context_by_task[task_id]
        if task_id not in challenges:
            raise RuntimeError(f"validation task absent from challenges: {task_id}")
        if sha256_bytes(SOLVER_STUB.encode()) != context["metadata"]["before_solver_sha256"]:
            raise RuntimeError(f"initial solver identity mismatch: {task_id}")
        before_by_task[task_id] = journal.verify_source(
            SOLVER_STUB,
            task=challenges[task_id],
            task_id=f"baseline-{task_id}",
            scratch_root=args.scratch_root,
            bwrap_bin=args.bwrap_bin,
        )

    scored: list[dict[str, Any]] = []
    for index, row in enumerate(generated["records"]):
        task_id = str(row["task_id"])
        if (
            row.get("model_id") != generated["inputs"]["model_id"]
            or row.get("context_sha256") != context_by_task[task_id]["metadata"]["context_sha256"]
            or row.get("before_solver_sha256") != context_by_task[task_id]["metadata"]["before_solver_sha256"]
            or row.get("generated_action_executed") is not False
            or row.get("host_verifier_executed") is not False
        ):
            raise RuntimeError(f"frozen generation record identity mismatch: {task_id}/{row.get('seed')}")
        verify_frozen_request(
            row,
            context=context_by_task[task_id],
            model_id=generated["inputs"]["model_id"],
            sampling=sampling,
        )
        item: dict[str, Any] = {
            "task_id": task_id,
            "seed": int(row["seed"]),
            "usage": row.get("usage") or {},
            "request_error": row.get("request_error"),
            "before_verifier": before_by_task[task_id],
            "native_action_valid": False,
            "native_action_error": None,
            "after_verifier": None,
            "verifier_improving": False,
            "full_demonstration_pass": False,
            "verifier_regression": False,
        }
        try:
            parsed = reconstruct_native_actions(decode_frozen_response(row))
        except (ValueError, json.JSONDecodeError) as exc:
            parsed = {"valid": False, "error": str(exc)}
        item["native_action_valid"] = bool(parsed.get("valid"))
        item["native_action_error"] = parsed.get("error")
        if item["native_action_valid"]:
            item["actions"] = parsed["actions"]
            item["source_sha256"] = parsed["source_sha256"]
            item["source_bytes"] = parsed["source_bytes"]
            item["assistant_content_nonempty"] = parsed["assistant_content_nonempty"]
            item["reasoning_content_nonempty"] = parsed["reasoning_content_nonempty"]
            after = journal.verify_source(
                parsed["source"],
                task=challenges[task_id],
                task_id=f"sample-{index:03d}-{task_id}",
                scratch_root=args.scratch_root,
                bwrap_bin=args.bwrap_bin,
            )
            item["after_verifier"] = after
            item["verifier_improving"] = verifier_key(after) > verifier_key(before_by_task[task_id])
            item["full_demonstration_pass"] = bool(after.get("passed"))
            item["verifier_regression"] = verifier_key(after) < verifier_key(before_by_task[task_id])
        scored.append(item)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        grouped[row["task_id"]].append(row)
    task_rows = []
    for task_id in manifest["task_ids"]:
        rows = grouped[task_id]
        task_rows.append(
            {
                "task_id": task_id,
                "samples": len(rows),
                "native_action_valid_samples": sum(row["native_action_valid"] for row in rows),
                "verifier_improving_samples": sum(row["verifier_improving"] for row in rows),
                "full_demonstration_pass_samples": sum(row["full_demonstration_pass"] for row in rows),
                "verifier_regression_samples": sum(row["verifier_regression"] for row in rows),
                "any_native_action_valid": any(row["native_action_valid"] for row in rows),
                "any_verifier_improving": any(row["verifier_improving"] for row in rows),
                "any_full_demonstration_pass": any(row["full_demonstration_pass"] for row in rows),
                "any_verifier_regression": any(row["verifier_regression"] for row in rows),
            }
        )
    sample_count = len(scored)
    completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in scored)
    summary = {
        "tasks": len(task_rows),
        "samples": sample_count,
        "native_action_valid_samples": sum(row["native_action_valid"] for row in scored),
        "native_action_valid_rate": sum(row["native_action_valid"] for row in scored) / sample_count,
        "verifier_improving_samples": sum(row["verifier_improving"] for row in scored),
        "verifier_improving_tasks": sum(row["any_verifier_improving"] for row in task_rows),
        "full_demonstration_pass_samples": sum(row["full_demonstration_pass"] for row in scored),
        "full_demonstration_pass_tasks": sum(row["any_full_demonstration_pass"] for row in task_rows),
        "verifier_regression_samples": sum(row["verifier_regression"] for row in scored),
        "verifier_regression_tasks": sum(row["any_verifier_regression"] for row in task_rows),
        "completion_tokens": completion_tokens,
        "generation_wall_seconds": float(generated["wall_seconds"]),
        "host_verification_wall_seconds": time.time() - started,
    }
    report = {
        "schema_version": OUTPUT_SCHEMA,
        "status": "complete",
        "plan_sha256": plan_sha256,
        "scorer_sha256": sha256_file(Path(__file__)),
        "served_model_identity_sha256": generated["served_model_identity_sha256"],
        "served_model_identity": model_identity,
        "inputs": {
            "generated_sha256": sha256_file(args.generated),
            "contexts_sha256s_sha256": validation["sha256sums_sha256"],
            "contexts_jsonl_sha256": validation["contexts_jsonl_sha256"],
            "challenges_sha256": validation["challenges_sha256"],
            "task_ids": manifest["task_ids"],
            "model_id": generated["inputs"]["model_id"],
            "seeds": sampling["seeds"],
        },
        "sampling": sampling,
        "label_safety": {
            "solutions_file_accepted": False,
            "query_labels_used": False,
            "test_inputs_executed": False,
            "training_demonstrations_only": True,
            "host_verification_after_all_model_responses_frozen": True,
            "verification_feedback_returned_to_model": False,
        },
        "summary": summary,
        "tasks": task_rows,
        "samples": scored,
        "promotion": False,
    }
    atomic_json(args.output, report)
    shutil.rmtree(args.scratch_root)
    print(json.dumps({"status": "complete", **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
