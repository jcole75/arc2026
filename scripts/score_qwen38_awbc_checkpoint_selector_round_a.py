#!/usr/bin/env python3
"""Score the frozen Round-A native-write checkpoint selection screen.

The proposal runner never receives solutions and never executes generated code.
This controller-side scorer refuses incomplete or mutable generation artifacts,
then opens the public-training solutions only for host-side execution after all
52 response records have been frozen.  It deliberately has no model client and
cannot send verifier, score, or selection information back to a model.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT, ROOT / "scripts"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402
from scripts import run_qwen38_native_write_proposal_screen as proposal  # noqa: E402

from src.modules import opencode_arc_runner as harness  # noqa: E402


FORMAT_VERSION = 1
PROTOCOL = "qwen38-native-write-proposal-round-a-host-score-v1"
GENERATION_PROTOCOL = "qwen38-native-write-proposal-label-free-v1"
SEED = 20260902
TASK_IDS = ["16de56c4", "20270e3b", "4c3d4a41", "97d7923e"]
BASE_ARM = "base_no_thinking_4k"
CHECKPOINT_ARMS = [
    "write_awbc_lr1e6_s4",
    "write_awbc_lr1e6_s8",
    "write_awbc_lr1e6_s16",
    "write_awbc_lr1e6_s32",
    "write_awbc_lr5e6_s4",
    "write_awbc_lr5e6_s8",
    "write_awbc_lr5e6_s16",
    "write_awbc_lr5e6_s32",
    "write_awbc_lr2e5_s4",
    "write_awbc_lr2e5_s8",
    "write_awbc_lr2e5_s16",
    "write_awbc_lr2e5_s32",
]
ARM_IDS = [BASE_ARM, *CHECKPOINT_ARMS]
ARM_MODELS = {
    BASE_ARM: "qwen38-awbc-base",
    **{arm: f"qwen38-awbc-{arm}" for arm in CHECKPOINT_ARMS},
}
TOOL_SCHEMA_SHA256 = "a59cb12c421d388a7269339505f3ff47fa9e69df4766d8abf09365695ec29ef6"
CHALLENGE_SHA256 = "e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_json_object(path: Path) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def native_record_is_frozen(  # noqa: PLR0912, PLR0915
    row: dict[str, Any], *, arm: str, task: dict[str, Any]
) -> None:
    if str(row.get("task_id")) not in TASK_IDS:
        raise ValueError("record task is outside the frozen panel")
    if int(row.get("seed", -1)) != SEED:
        raise ValueError("record seed differs from frozen Round-A seed")
    if row.get("model_id") != ARM_MODELS[arm]:
        raise ValueError(f"record model mismatch for {arm}")
    if int(row.get("request_attempts", 0)) != 1:
        raise ValueError("Round-A requires exactly one request attempt")
    if row.get("model_session_frozen") is not True:
        raise ValueError("record is not marked model-session-frozen")
    if row.get("test_inputs_in_model_messages") is not False:
        raise ValueError("test-input label-safety receipt failed")
    if not row.get("request_sha256"):
        raise ValueError("request hash missing")
    request_payload = row.get("request_payload")
    if not isinstance(request_payload, dict):
        raise ValueError("canonical request payload is missing")
    if request_payload.get("model") != ARM_MODELS[arm]:
        raise ValueError("request model differs from arm model")
    expected_request_keys = {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "chat_template_kwargs",
    }
    if set(request_payload) != expected_request_keys:
        raise ValueError("request payload keys differ from the frozen contract")
    expected_request_options = {
        "tool_choice": "auto",
        "max_tokens": 4096,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "seed": SEED,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if any(request_payload[key] != value for key, value in expected_request_options.items()):
        raise ValueError("request sampling settings differ from the frozen contract")
    if not row.get("request_body_b64") or not row.get("request_body_sha256"):
        raise ValueError("canonical request bytes are not retained")
    request_bytes = base64.b64decode(row["request_body_b64"], validate=True)
    try:
        retained_request_payload = json.loads(request_bytes)
    except json.JSONDecodeError as exc:
        raise ValueError("retained request bytes are not JSON") from exc
    if retained_request_payload != request_payload:
        raise ValueError("retained request bytes differ semantically from payload")
    # The enclosing proposals artifact is written with sort_keys=True, so the
    # loaded request_payload no longer retains the insertion order used by the
    # actual HTTP body.  Validate compact serialization against the object
    # parsed directly from the retained bytes instead of reserializing the
    # reordered enclosing copy.
    expected_request_bytes = json.dumps(retained_request_payload, ensure_ascii=False, separators=(",", ":")).encode()
    if request_bytes != expected_request_bytes:
        raise ValueError("retained request bytes are not compact canonical JSON")
    if hashlib.sha256(request_bytes).hexdigest() != row["request_body_sha256"]:
        raise ValueError("canonical request byte hash mismatch")
    if row["request_sha256"] != canonical_sha256(request_payload):
        raise ValueError("canonical request hash mismatch")
    response_bytes_b64 = row.get("response_body_b64")
    response_bytes_sha = row.get("response_body_sha256")
    response_sha = row.get("response_sha256")
    request_error = row.get("request_error")
    if not request_error:
        usage = row.get("usage")
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if isinstance(completion_tokens, bool) or not isinstance(completion_tokens, int) or completion_tokens < 0:
            raise ValueError("completion token usage is missing or invalid")
        if not isinstance(row.get("finish_reason"), str) or not row["finish_reason"]:
            raise ValueError("finish reason is missing for a successful request")
    if response_bytes_b64 is None or response_bytes_sha is None or response_sha is None:
        if not request_error:
            raise ValueError("raw response bytes are missing without request error")
    else:
        response_bytes = base64.b64decode(response_bytes_b64, validate=True)
        if hashlib.sha256(response_bytes).hexdigest() != response_bytes_sha:
            raise ValueError("raw response byte hash mismatch")
        try:
            response_payload = json.loads(response_bytes)
        except json.JSONDecodeError as exc:
            raise ValueError("retained response bytes are not JSON") from exc
        if canonical_sha256(response_payload) != response_sha:
            raise ValueError("canonical response hash mismatch")
        if request_error:
            raise ValueError("successful raw response accompanies a request error")
        if row.get("native_write") != proposal.parse_native_write(response_payload):
            raise ValueError("stored native-write parse differs from raw response")
        choices = response_payload.get("choices") or []
        expected_finish = (choices[0] if choices else {}).get("finish_reason")
        if row.get("finish_reason") != expected_finish:
            raise ValueError("stored finish reason differs from raw response")
        if (row.get("usage") or {}) != (response_payload.get("usage") or {}):
            raise ValueError("stored usage differs from raw response")
    messages = request_payload.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("proposal request must contain system and user messages only")
    if [message.get("role") for message in messages] != ["system", "user"]:
        raise ValueError("unexpected proposal message roles")
    if messages != proposal.messages_for(task):
        raise ValueError("proposal messages differ from the frozen training-only request")
    user = json.loads(messages[1].get("content") or "null")
    if not isinstance(user, dict):
        raise ValueError("proposal user payload is not JSON")
    if any(key in user for key in ("test", "test_inputs", "solutions", "query_labels")):
        raise ValueError("test data or labels appear in a proposal request")
    expected_train = task.get("train") or []
    if user.get("training_demonstrations") != expected_train:
        raise ValueError("training demonstrations differ from frozen challenge")
    rendered = json.dumps(request_payload, ensure_ascii=False, sort_keys=True)
    if str(row["task_id"]) in rendered:
        raise ValueError("task ID leaked into proposal request")
    if request_payload.get("tools") != [proposal.WRITE_TOOL]:
        raise ValueError("native write tool schema differs from the frozen schema")
    if canonical_sha256(request_payload["tools"][0]) != TOOL_SCHEMA_SHA256:
        raise ValueError("native write tool schema hash differs from the frozen schema")
    if str(row.get("native_write", {}).get("source_sha256")) != hashlib.sha256(
        str(row.get("native_write", {}).get("source", "")).encode()
    ).hexdigest() and row.get("native_write", {}).get("valid"):
        raise ValueError("native source hash mismatch")


def read_arm(  # noqa: PLR0912
    path: Path,
    *,
    arm: str,
    challenges: dict[str, Any],
    expected_plan_sha: str,
    expected_validation_sha: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.is_file():
        raise ValueError(f"missing generation artifact: {path}")
    generated = load_json_object(path)
    if generated.get("status") != "complete":
        raise ValueError(f"generation artifact is not complete: {path}")
    inputs = generated.get("inputs") or {}
    if inputs.get("task_ids") != TASK_IDS:
        raise ValueError(f"task order mismatch: {path}")
    if inputs.get("seeds") != [SEED]:
        raise ValueError(f"seed binding mismatch: {path}")
    if inputs.get("model_id") != ARM_MODELS[arm]:
        raise ValueError(f"model ID binding mismatch: {path}")
    if inputs.get("plan_sha256") != expected_plan_sha:
        raise ValueError(f"plan binding mismatch: {path}")
    if inputs.get("validation_jsonl_sha256") != expected_validation_sha:
        raise ValueError(f"validation input binding mismatch: {path}")
    if inputs.get("challenges_sha256") != CHALLENGE_SHA256:
        raise ValueError(f"challenge input binding mismatch: {path}")
    if inputs.get("tool_schema_sha256") != TOOL_SCHEMA_SHA256:
        raise ValueError(f"tool schema binding mismatch: {path}")
    if generated.get("protocol") != GENERATION_PROTOCOL:
        raise ValueError(f"generation protocol mismatch: {path}")
    label_safety = generated.get("label_safety") or {}
    if label_safety.get("solutions_file_accepted") is not False:
        raise ValueError(f"solutions-file safety receipt failed: {path}")
    if label_safety.get("test_inputs_in_model_messages") is not False:
        raise ValueError(f"test-input safety receipt failed: {path}")
    if label_safety.get("generated_code_executed") is not False:
        raise ValueError(f"generation execution safety receipt failed: {path}")
    settings = generated.get("settings") or {}
    expected_settings = {
        "concurrency": 4,
        "max_tokens": 4096,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "thinking": False,
        "tool_choice": "auto",
    }
    if settings != expected_settings:
        raise ValueError(f"proposal settings mismatch: {path}")
    records = generated.get("records")
    if not isinstance(records, list) or len(records) != len(TASK_IDS):
        raise ValueError(f"expected four frozen records: {path}")
    observed: set[str] = set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError(f"invalid record in {path}")
        task_id = str(row.get("task_id"))
        if task_id in observed:
            raise ValueError(f"duplicate task record in {path}: {task_id}")
        observed.add(task_id)
        native_record_is_frozen(row, arm=arm, task=challenges[task_id])
    if observed != set(TASK_IDS):
        raise ValueError(f"task coverage mismatch: {path}")
    if (generated.get("counts") or {}).get("requests") != len(TASK_IDS):
        raise ValueError(f"request count receipt mismatch: {path}")
    counts = generated.get("counts") or {}
    observed_request_errors = sum(bool(row.get("request_error")) for row in records)
    if counts.get("request_errors") != observed_request_errors:
        raise ValueError(f"request error count receipt mismatch: {path}")
    observed_native_writes = sum(bool((row.get("native_write") or {}).get("valid")) for row in records)
    if counts.get("native_write_valid") != observed_native_writes:
        raise ValueError(f"native-write count receipt mismatch: {path}")
    observed_completion_tokens = sum(int((row.get("usage") or {}).get("completion_tokens") or 0) for row in records)
    if counts.get("completion_tokens") != observed_completion_tokens:
        raise ValueError(f"completion token count receipt mismatch: {path}")
    wall_seconds = generated.get("wall_seconds")
    if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or wall_seconds <= 0:
        raise ValueError(f"generation wall-time receipt is missing or invalid: {path}")
    return generated, records


def score_arm(
    *,
    arm: str,
    generated: dict[str, Any],
    records: list[dict[str, Any]],
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    scratch_root: Path,
    bwrap_bin: str,
    generated_path: Path,
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    for index, row in enumerate(sorted(records, key=lambda value: str(value["task_id"]))):
        task_id = str(row["task_id"])
        native = row.get("native_write") or {}
        sample: dict[str, Any] = {
            "task_id": task_id,
            "seed": SEED,
            "model_id": ARM_MODELS[arm],
            "native_write_valid": bool(native.get("valid")),
            "request_error": row.get("request_error"),
            "request_attempts": int(row.get("request_attempts", 0)),
            "finish_reason": row.get("finish_reason"),
            "completion_tokens": int((row.get("usage") or {}).get("completion_tokens") or 0),
            "request_sha256": row.get("request_sha256"),
            "response_sha256": row.get("response_sha256"),
            "request_body_sha256": row.get("request_body_sha256"),
            "response_body_sha256": row.get("response_body_sha256"),
            "training_ok": False,
            "training_pair_pass_count": 0,
            "query_hits": [False] * len(solutions[task_id]),
            "official_points": 0.0,
            "exact_task": False,
            "error": native.get("error") or row.get("request_error"),
        }
        completion_tokens = sample["completion_tokens"]
        sample["truncated"] = bool(row.get("finish_reason") == "length" or completion_tokens >= 4096)
        if sample["request_error"]:
            sample["failure_class"] = "transport"
        elif not sample["native_write_valid"]:
            sample["failure_class"] = "malformed_native_write"
        else:
            sample["failure_class"] = None
        source = native.get("source")
        if sample["native_write_valid"] and isinstance(source, str) and not sample["request_error"]:
            scratch = scratch_root / f"{index:02d}-{task_id}-{SEED}"
            harness.seed_task_code_workspace(
                challenges[task_id],
                scratch,
                base_url="http://127.0.0.1:1",
                model_id="host-only",
                include_test_inputs=True,
            )
            (scratch / "solver.py").write_text(source, encoding="utf-8")
            try:
                result = protocol.execute_task_solver(
                    scratch,
                    bwrap_bin=bwrap_bin,
                    sandbox=True,
                    sandbox_network_mode="isolated",
                )
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            sample["training_ok"] = bool(result.get("training_ok"))
            pair_count = len(challenges[task_id].get("train") or [])
            if sample["training_ok"]:
                sample["training_pair_pass_count"] = pair_count
            else:
                failed_pair_indexes = {
                    int(value)
                    for value in re.findall(r"training pair (\d+):", str(result.get("error") or ""))
                    if int(value) < pair_count
                }
                sample["training_pair_pass_count"] = pair_count - len(failed_pair_indexes) if failed_pair_indexes else 0
            sample["candidates"] = result.get("candidates")
            sample["error"] = result.get("error")
            candidates = sample["candidates"]
            gold = solutions[task_id]
            if isinstance(candidates, list) and len(candidates) == len(gold):
                sample["query_hits"] = [candidate == answer for candidate, answer in zip(candidates, gold, strict=True)]
                sample["official_points"] = sum(sample["query_hits"]) / len(gold)
                sample["exact_task"] = all(sample["query_hits"])
            if sample["error"] and sample["failure_class"] is None:
                sample["failure_class"] = "host_execution"
        samples.append(sample)

    query_count = sum(len(solutions[task_id]) for task_id in TASK_IDS)
    points = sum(float(row["official_points"]) for row in samples)
    hits = sum(sum(bool(value) for value in row["query_hits"]) for row in samples)
    exact = sum(bool(row["exact_task"]) for row in samples)
    malformed = sum(not row["native_write_valid"] for row in samples if not row["request_error"])
    request_errors = sum(bool(row["request_error"]) for row in samples)
    report = {
        "arm_id": arm,
        "model_id": ARM_MODELS[arm],
        "generated_artifact_sha256": sha256_file(generated_path),
        "tasks": len(TASK_IDS),
        "queries": query_count,
        "samples": len(samples),
        "native_write_valid_count": sum(row["native_write_valid"] for row in samples),
        "native_write_valid_rate": sum(row["native_write_valid"] for row in samples) / len(samples),
        "all_demo_pass_count": sum(row["training_ok"] for row in samples),
        "all_demo_pass_rate": sum(row["training_ok"] for row in samples) / len(samples),
        "training_pair_pass_count": sum(row["training_pair_pass_count"] for row in samples),
        "official_top1": points / len(TASK_IDS),
        "official_top2": points / len(TASK_IDS),
        "official_points_numerator": points,
        "official_points_denominator": len(TASK_IDS),
        "official_points_out_of_4": f"{points:g}/4",
        "exact_tasks": exact,
        "query_hits": hits,
        "completion_tokens": int(generated.get("counts", {}).get("completion_tokens") or 0),
        "generation_wall_seconds": float(generated.get("wall_seconds") or 0.0),
        "truncation_count": sum(row["truncated"] for row in samples),
        "truncation_rate": sum(row["truncated"] for row in samples) / len(samples),
        "malformed_tool_count": malformed,
        "malformed_tool_rate": malformed / len(samples),
        "request_errors": request_errors,
        "protocol_failures": 0,
        "label_safety_violations": 0,
        "protocol_audit": {
            "status": "complete",
            "protocol_failures": 0,
            "records_checked": len(samples),
            "method": (
                "native_record_is_frozen validated every request/response, message, usage, tool, seed, "
                "and label-safety receipt before host execution"
            ),
        },
        "forbidden_access_audit": {
            "status": "unavailable",
            "events": None,
            "reason": (
                "The frozen proposal artifacts retain request/response protocol evidence but no syscall or "
                "filesystem-access trace; no forbidden-access count is inferred."
            ),
        },
        "samples_detail": samples,
    }
    report["failure_classes"] = dict(Counter(row["failure_class"] for row in samples if row["failure_class"]))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--selector-plan", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() or args.scratch_root.exists():
        raise SystemExit("refusing to overwrite score output or scratch root")
    plan = load_json_object(args.plan)
    selector_plan = load_json_object(args.selector_plan)
    challenges = load_json_object(args.challenges)
    expected_ids = list(selector_plan["validation_panel"]["task_ids"])
    if expected_ids != TASK_IDS or plan["validation_panel"]["task_ids"] != TASK_IDS:
        raise SystemExit("selector/round-A task panel mismatch")
    if sha256_file(args.validation_jsonl) != plan["corpus"]["validation_jsonl_sha256"]:
        raise SystemExit("sealed validation JSONL hash mismatch")
    if sha256_file(args.selector_plan) != "ab144d16456256d5c3a7a333dab969f6afdb1ca20347005dc2df7fb8de664090":
        raise SystemExit("selector plan hash mismatch")
    if sha256_file(args.challenges) != plan["corpus"]["challenge_json_sha256"]:
        raise SystemExit("challenge hash mismatch")
    if not set(TASK_IDS) <= set(challenges):
        raise SystemExit("challenge panel is incomplete")

    # Validate every raw artifact before loading the solutions file.  This is
    # the explicit label boundary for the Round-A scoring operation.
    generated: dict[str, dict[str, Any]] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    expected_plan_sha = sha256_file(args.plan)
    validation_sha = sha256_file(args.validation_jsonl)
    for arm in ARM_IDS:
        arm_dir = args.generated_root / f"generation_{arm}"
        generated[arm], records[arm] = read_arm(
            arm_dir / "proposals.json",
            arm=arm,
            challenges=challenges,
            expected_plan_sha=expected_plan_sha,
            expected_validation_sha=validation_sha,
        )
    solutions = load_json_object(args.solutions)
    if not set(TASK_IDS) <= set(solutions):
        raise SystemExit("solution panel is incomplete")
    args.scratch_root.mkdir(parents=True)
    arms = {
        arm: score_arm(
            arm=arm,
            generated=generated[arm],
            records=records[arm],
            challenges=challenges,
            solutions=solutions,
            scratch_root=args.scratch_root / arm,
            bwrap_bin=args.bwrap_bin,
            generated_path=args.generated_root / f"generation_{arm}" / "proposals.json",
        )
        for arm in ARM_IDS
    }
    report = {
        "format_version": FORMAT_VERSION,
        "protocol": PROTOCOL,
        "status": "complete",
        "label_boundary": {
            "raw_generation_records_frozen_before_solution_open": True,
            "solutions_opened_after_raw_freeze": True,
            "solutions_used_by_generation_or_adaptation": False,
            "test_inputs_in_model_messages": False,
            "host_execution_after_model_sessions_frozen": True,
            "verifier_or_score_returned_to_model": False,
        },
        "inputs": {
            "plan_sha256": expected_plan_sha,
            "selector_plan_sha256": sha256_file(args.selector_plan),
            "challenges_sha256": sha256_file(args.challenges),
            "validation_jsonl_sha256": validation_sha,
            "solutions_sha256": sha256_file(args.solutions),
            "task_ids": TASK_IDS,
            "task_ids_sha256": canonical_sha256(TASK_IDS),
            "arms": ARM_IDS,
        },
        "summary": {
            "arms": len(ARM_IDS),
            "requests": len(ARM_IDS) * len(TASK_IDS),
            "tasks": len(TASK_IDS),
            "queries": sum(len(solutions[task_id]) for task_id in TASK_IDS),
            "label_safe": True,
        },
        "audit_metrics": {
            "protocol": {
                "status": "complete",
                "protocol_failures": sum(arm["protocol_failures"] for arm in arms.values()),
                "records_checked": sum(arm["protocol_audit"]["records_checked"] for arm in arms.values()),
                "method": "All 52 raw records passed native_record_is_frozen before solutions were opened.",
            },
            "forbidden_access": {
                "status": "unavailable",
                "events": None,
                "reason": (
                    "No syscall/filesystem telemetry is emitted by the proposal runner; the isolated host "
                    "verifier is reported separately and no zero-event claim is made."
                ),
            },
        },
        "arms": arms,
        "promotion": False,
        "promotion_blocker": "Round-A is development-only; Round-B fresh-seed confirmation is required.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.rmtree(args.scratch_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
