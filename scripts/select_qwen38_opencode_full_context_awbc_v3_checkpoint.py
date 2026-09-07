#!/usr/bin/env python3
"""Select one full-context AWBC checkpoint from frozen native-action audits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


PLAN_SCHEMA = "qwen38-opencode-full-context-awbc-sweep-v3"
TRAINER_SCHEMA = "qwen38-opencode-full-context-awbc-checkpoint-arm-v3"
AUDIT_SCHEMA = "qwen38-opencode-full-context-awbc-training-verifier-v1"
OUTPUT_SCHEMA = "qwen38-opencode-full-context-awbc-selector-v3"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid JSON: {path}") from exc


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_arm_output(value: str) -> tuple[str, Path]:
    arm_id, separator, path = value.partition("=")
    if not separator or not arm_id or not path:
        raise argparse.ArgumentTypeError("arm output must be ARM_ID=PATH")
    return arm_id, Path(path)


def parse_checkpoint_audit(value: str) -> tuple[tuple[str, int], Path]:
    identity, separator, path = value.partition("=")
    arm_id, colon, update_text = identity.partition(":")
    if not separator or not colon or not arm_id or not update_text or not path:
        raise argparse.ArgumentTypeError("checkpoint audit must be ARM_ID:UPDATE=PATH")
    try:
        update = int(update_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("checkpoint update must be an integer") from exc
    return (arm_id, update), Path(path)


def finite_training_trace(path: Path, last_update: int) -> dict[str, Any]:
    payload = load_json(path)
    trace = payload.get("trace") or []
    if payload.get("status") != "complete" or len(trace) < last_update:
        raise RuntimeError("training loss trace is incomplete")
    checked = []
    for row in trace[:last_update]:
        values = [float(row.get("gradient_norm", math.nan))]
        for microstep in row.get("microsteps") or []:
            values.extend(
                [
                    float(microstep.get("raw_loss", math.nan)),
                    float(microstep.get("weighted_loss", math.nan)),
                ]
            )
        if not values or not all(math.isfinite(value) for value in values):
            raise RuntimeError(f"non-finite training metric at update {row.get('update')}")
        checked.extend(values)
    return {"updates_checked": last_update, "finite_values_checked": len(checked)}


def read_audit(path: Path, *, plan_sha256: str, validation: dict[str, Any]) -> dict[str, Any]:
    audit = load_json(path)
    expected_safety = {
        "solutions_file_accepted": False,
        "query_labels_used": False,
        "test_inputs_executed": False,
        "training_demonstrations_only": True,
        "host_verification_after_all_model_responses_frozen": True,
        "verification_feedback_returned_to_model": False,
    }
    inputs = audit.get("inputs") or {}
    model_identity = audit.get("served_model_identity") or {}
    model_id = inputs.get("model_id")
    model_entry = (model_identity.get("models") or {}).get(model_id)
    if (
        audit.get("schema_version") != AUDIT_SCHEMA
        or audit.get("status") != "complete"
        or audit.get("plan_sha256") != plan_sha256
        or audit.get("label_safety") != expected_safety
        or inputs.get("contexts_sha256s_sha256") != validation["sha256sums_sha256"]
        or inputs.get("contexts_jsonl_sha256") != validation["contexts_jsonl_sha256"]
        or inputs.get("challenges_sha256") != validation["challenges_sha256"]
        or inputs.get("seeds") != validation["sampling"]["seeds"]
        or audit.get("sampling") != validation["sampling"]
        or audit.get("summary", {}).get("tasks") != 5
        or audit.get("summary", {}).get("samples") != 10
        or model_identity.get("schema_version") != "qwen38-opencode-full-context-awbc-served-model-set-v1"
        or model_identity.get("plan_sha256") != plan_sha256
        or not isinstance(audit.get("served_model_identity_sha256"), str)
        or not isinstance(model_entry, dict)
    ):
        raise RuntimeError(f"validation audit contract failed: {path}")
    summary = audit["summary"]
    for key in (
        "native_action_valid_rate",
        "verifier_improving_tasks",
        "full_demonstration_pass_tasks",
        "verifier_regression_samples",
        "completion_tokens",
        "generation_wall_seconds",
    ):
        if key not in summary:
            raise RuntimeError(f"validation audit lacks metric {key}: {path}")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "model_id": model_id,
        "served_model_identity_sha256": audit["served_model_identity_sha256"],
        "model_entry": model_entry,
        "task_ids": inputs.get("task_ids"),
        "summary": summary,
    }


def validate_receipt(
    *,
    arm_id: str,
    root: Path,
    plan_sha256: str,
    expected_lr: float,
    checkpoints: list[int],
    corpus_sha256: str,
    tokenization_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not (root / "COMPLETE").is_file():
        raise RuntimeError(f"arm is incomplete: {arm_id}")
    receipt = load_json(root / "training_receipt.json")
    if (
        receipt.get("status") != "complete"
        or receipt.get("schema_version") != TRAINER_SCHEMA
        or receipt.get("arm_id") != arm_id
        or receipt.get("plan_sha256") != plan_sha256
        or receipt.get("corpus_manifest_sha256") != corpus_sha256
        or receipt.get("tokenization_audit_sha256") != tokenization_sha256
        or receipt.get("hyperparameters", {}).get("learning_rate") != expected_lr
        or receipt.get("hyperparameters", {}).get("checkpoints") != checkpoints
        or receipt.get("hyperparameters", {}).get("action_only_final_turn_loss") is not True
        or receipt.get("hyperparameters", {}).get("final_reasoning_supervised") is not False
        or receipt.get("hyperparameters", {}).get("selective_logits") is not True
        or receipt.get("label_safety", {}).get("query_labels_used") is not False
        or receipt.get("label_safety", {}).get("evaluation_labels_used") is not False
    ):
        raise RuntimeError(f"arm receipt contract failed: {arm_id}")
    trace = finite_training_trace(root / "loss.json", checkpoints[-1])
    return receipt, trace


def eligibility(candidate: dict[str, Any], base: dict[str, Any]) -> tuple[bool, list[str]]:
    candidate_summary = candidate["audit"]["summary"]
    base_summary = base["summary"]
    reasons = []
    if candidate_summary["native_action_valid_rate"] < base_summary["native_action_valid_rate"]:
        reasons.append("native_action_valid_rate_regressed")
    if candidate_summary["verifier_improving_tasks"] < 3:
        reasons.append("fewer_than_three_improving_tasks")
    if candidate_summary["full_demonstration_pass_tasks"] < 2:
        reasons.append("fewer_than_two_full_pass_tasks")
    if candidate_summary["verifier_regression_samples"] != 0:
        reasons.append("verifier_regression_observed")
    if candidate_summary["verifier_improving_tasks"] < base_summary["verifier_improving_tasks"]:
        reasons.append("improving_task_count_regressed")
    if candidate_summary["full_demonstration_pass_tasks"] < base_summary["full_demonstration_pass_tasks"]:
        reasons.append("full_pass_task_count_regressed")
    candidate_tokens = int(candidate_summary["completion_tokens"])
    base_tokens = int(base_summary["completion_tokens"])
    token_path = candidate_tokens <= 0.85 * base_tokens
    quality_path = (
        candidate_summary["full_demonstration_pass_tasks"] >= base_summary["full_demonstration_pass_tasks"] + 1
        and candidate_tokens <= 1.05 * base_tokens
    )
    if not (token_path or quality_path):
        reasons.append("neither_token_savings_nor_quality_gain_path_passed")
    return not reasons, reasons


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--plan-path", type=Path, required=True)
    result.add_argument("--base-audit", type=Path, required=True)
    result.add_argument("--arm-output", action="append", type=parse_arm_output, required=True)
    result.add_argument("--checkpoint-audit", action="append", type=parse_checkpoint_audit, required=True)
    result.add_argument("--output", type=Path, required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")
    plan = load_json(args.plan_path)
    plan_sha256 = sha256_file(args.plan_path)
    if plan.get("schema_version") != PLAN_SCHEMA or plan.get("status") != "preregistered":
        raise RuntimeError("unexpected or non-preregistered plan")
    checkpoints = list(map(int, plan.get("training", {}).get("checkpoints") or []))
    if checkpoints != [2, 4, 9]:
        raise RuntimeError("unexpected checkpoint schedule")
    expected_arms = {row["id"]: float(row["learning_rate"]) for row in plan.get("checkpointed_arms") or []}
    arm_outputs = dict(args.arm_output)
    checkpoint_audits = dict(args.checkpoint_audit)
    expected_audit_keys = {(arm_id, update) for arm_id in expected_arms for update in checkpoints}
    if set(arm_outputs) != set(expected_arms) or len(arm_outputs) != len(args.arm_output):
        raise RuntimeError("arm outputs do not exactly match preregistered arms")
    if set(checkpoint_audits) != expected_audit_keys or len(checkpoint_audits) != len(args.checkpoint_audit):
        raise RuntimeError("checkpoint audits do not exactly match preregistered checkpoints")
    validation = plan["validation_generation"]
    base = read_audit(args.base_audit, plan_sha256=plan_sha256, validation=validation)
    if base["model_entry"].get("kind") != "base":
        raise RuntimeError("base audit is not bound to the served base model")
    corpus_sha256 = plan["corpus"]["sha256sums_sha256"]
    tokenization_sha256 = plan["tokenizer"]["tokenization_audit_sha256"]
    arms = []
    candidates = []
    for arm_id, learning_rate in expected_arms.items():
        root = arm_outputs[arm_id]
        receipt, trace = validate_receipt(
            arm_id=arm_id,
            root=root,
            plan_sha256=plan_sha256,
            expected_lr=learning_rate,
            checkpoints=checkpoints,
            corpus_sha256=corpus_sha256,
            tokenization_sha256=tokenization_sha256,
        )
        checkpoint_rows = []
        for update in checkpoints:
            adapter = root / f"checkpoint-{update}" / "adapter"
            adapter_config = adapter / "adapter_config.json"
            adapter_model = adapter / "adapter_model.safetensors"
            if not adapter_config.is_file() or not adapter_model.is_file():
                raise RuntimeError(f"missing adapter artifact: {arm_id}/checkpoint-{update}")
            audit = read_audit(
                checkpoint_audits[arm_id, update],
                plan_sha256=plan_sha256,
                validation=validation,
            )
            if audit["task_ids"] != base["task_ids"]:
                raise RuntimeError(f"task panel differs from base: {arm_id}/checkpoint-{update}")
            row = {
                "arm_id": arm_id,
                "learning_rate": learning_rate,
                "update": update,
                "audit": audit,
                "adapter_path": str(adapter),
                "adapter_config_sha256": sha256_file(adapter_config),
                "adapter_model_sha256": sha256_file(adapter_model),
            }
            if (
                audit["served_model_identity_sha256"] != base["served_model_identity_sha256"]
                or audit["model_entry"].get("kind") != "adapter"
                or audit["model_entry"].get("arm_id") != arm_id
                or audit["model_entry"].get("update") != update
                or audit["model_entry"].get("adapter_config_sha256") != row["adapter_config_sha256"]
                or audit["model_entry"].get("adapter_model_sha256") != row["adapter_model_sha256"]
            ):
                raise RuntimeError(f"served adapter evidence mismatch: {arm_id}/checkpoint-{update}")
            row["eligible"], row["ineligibility_reasons"] = eligibility(row, base)
            checkpoint_rows.append(row)
            candidates.append(row)
        arms.append(
            {
                "arm_id": arm_id,
                "learning_rate": learning_rate,
                "root": str(root),
                "training_receipt_sha256": sha256_file(root / "training_receipt.json"),
                "finite_training_trace": trace,
                "trainer_sha256": receipt.get("trainer_sha256"),
                "checkpoints": checkpoint_rows,
            }
        )
    eligible = [row for row in candidates if row["eligible"]]
    selected = min(
        eligible,
        key=lambda row: (
            -int(row["audit"]["summary"]["full_demonstration_pass_tasks"]),
            -int(row["audit"]["summary"]["verifier_improving_tasks"]),
            int(row["audit"]["summary"]["completion_tokens"]),
            int(row["update"]),
            float(row["audit"]["summary"]["generation_wall_seconds"]),
        ),
        default=None,
    )
    result = {
        "schema_version": OUTPUT_SCHEMA,
        "status": "complete",
        "decision": "ADVANCE_TO_MATCHED_PRODUCTION_OPENCODE" if selected else "NO_CHECKPOINT",
        "promotion": False,
        "plan_sha256": plan_sha256,
        "selector_sha256": sha256_file(Path(__file__)),
        "corpus_manifest_sha256": corpus_sha256,
        "tokenization_audit_sha256": tokenization_sha256,
        "selection_policy": plan["selection"],
        "base_audit": base,
        "arms": arms,
        "selected_checkpoint": selected,
        "label_safety": {
            "query_labels_used": False,
            "evaluation_labels_used": False,
            "selection_uses_task_disjoint_training_only_verifier_audits": True,
            "cross_entropy_used_for_selection": False,
        },
    }
    atomic_json(args.output, result)
    print(
        json.dumps(
            {
                "status": "complete",
                "decision": result["decision"],
                "selected": None if selected is None else [selected["arm_id"], selected["update"]],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
