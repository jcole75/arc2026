#!/usr/bin/env python3
"""Train one checkpointed Qwen3.8 LoRA on verifier-improving commit actions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

from train_qwen38_verified_teacher_mix_lora import (
    PINNED_MODEL_MARKER_SHA256,
    PINNED_MODEL_REVISION,
    check_model,
    code_contract,
    durable_json,
    enable_checkpointing,
    linear_targets,
    load_model,
    sha256_file,
    sha256_text,
)


SCHEMA = "qwen38-opencode-verifier-awbc-checkpoint-arm-v2"
COMMIT_CORPUS_OBJECTIVE = "chosen_only_verifier_advantage_weighted_behavior_cloning"
WRITE_TOOL_CORPUS_OBJECTIVE = "native_write_tool_verifier_advantage_weighted_behavior_cloning"
CORPUS_OBJECTIVES = {COMMIT_CORPUS_OBJECTIVE, WRITE_TOOL_CORPUS_OBJECTIVE}
MAX_LENGTH = 8192
GRADIENT_ACCUMULATION_STEPS = 4
WARMUP_UPDATES = 2
SEED = 20260902
TOKENIZER_JSON_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
TOKENIZER_CONFIG_SHA256 = "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27"
CHAT_TEMPLATE_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"


@dataclass(frozen=True)
class Example:
    task_id: str
    split: str
    input_ids: list[int]
    labels: list[int]
    token_count: int
    assistant_tokens: int
    raw_advantage_weight: float
    normalized_advantage_weight: float


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_sha256(value: Any) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def verify_manifest(root: Path, expected_sha256: str) -> None:
    manifest = root / "SHA256SUMS"
    if sha256_file(manifest) != expected_sha256:
        raise RuntimeError("corpus manifest hash mismatch")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"corpus file hash mismatch: {relative}")


def verifier_rank(vector: dict[str, Any]) -> tuple[int, int, float]:
    return (
        int(bool(vector.get("passed"))),
        int(vector.get("pair_passes") or 0),
        float(vector.get("mean_pair_cell_accuracy") or 0.0),
    )


def expected_advantage_weight(before: dict[str, Any], after: dict[str, Any]) -> float:
    pair_gain = int(after.get("pair_passes") or 0) - int(before.get("pair_passes") or 0)
    accuracy_gain = float(after.get("mean_pair_cell_accuracy") or 0.0) - float(
        before.get("mean_pair_cell_accuracy") or 0.0
    )
    pass_bonus = 2.0 if after.get("passed") and not before.get("passed") else 0.0
    return round(max(0.25, 1.0 + pair_gain + accuracy_gain + pass_bonus), 6)


def qwen_tool_fragment(tool_call: dict[str, Any]) -> str:
    function = tool_call["function"]
    pieces = ["<tool_call>\n", f"<function={function['name']}>\n"]
    for name, value in function["arguments"].items():
        pieces.extend((f"<parameter={name}>\n", value, "\n</parameter>\n"))
    pieces.append("</function>\n</tool_call>")
    return "".join(pieces)


def validate_native_write_target(
    *,
    row: dict[str, Any],
    messages: list[dict[str, Any]],
    metadata: dict[str, Any],
    manifest: dict[str, Any],
    label: str,
) -> str:
    tools = row.get("tools")
    action_alignment = manifest.get("action_alignment") or {}
    if (
        not isinstance(tools, list)
        or len(tools) != 1
        or canonical_sha256(tools[0]) != action_alignment.get("tool_schema_sha256")
        or canonical_sha256(tools[0]) != metadata.get("tool_schema_sha256")
        or action_alignment.get("opencode_version") != "1.18.21"
        or action_alignment.get("tool") != "write"
        or action_alignment.get("file_path") != "/workspace/solver.py"
        or action_alignment.get("argument_names") != ["content", "filePath"]
        or action_alignment.get("full_production_context_alignment") is not False
    ):
        raise ValueError(f"{label}: native write-tool schema contract failed")
    assistant = messages[2]
    calls = assistant.get("tool_calls")
    if (
        assistant.get("content") != ""
        or assistant.get("reasoning_content") != ""
        or not isinstance(calls, list)
        or len(calls) != 1
    ):
        raise ValueError(f"{label}: exactly one empty-reasoning tool call required")
    call = calls[0]
    function = call.get("function") if isinstance(call, dict) else None
    arguments = function.get("arguments") if isinstance(function, dict) else None
    if (
        not isinstance(call, dict)
        or call.get("type") != "function"
        or not isinstance(function, dict)
        or function.get("name") != "write"
        or not isinstance(arguments, dict)
        or list(arguments) != ["content", "filePath"]
        or arguments.get("filePath") != "/workspace/solver.py"
        or set(arguments) != {"content", "filePath"}
    ):
        raise ValueError(f"{label}: native write action contract failed")
    solver_source = arguments.get("content")
    if not isinstance(solver_source, str):
        raise ValueError(f"{label}: native write content must be a string")
    if metadata.get("tool") != "write":
        raise ValueError(f"{label}: metadata tool mismatch")
    fragment = qwen_tool_fragment(call)
    if sha256_text(fragment) != metadata.get("qwen_tool_fragment_sha256"):
        raise ValueError(f"{label}: Qwen tool fragment hash mismatch")
    if canonical_sha256({"messages": messages, "tools": tools}) != metadata.get("example_sha256"):
        raise ValueError(f"{label}: native example hash mismatch")
    return solver_source


def read_rows(corpus: Path) -> list[dict[str, Any]]:  # noqa: PLR0912
    manifest = load_json(corpus / "manifest.json")
    objective = manifest.get("objective")
    if (
        manifest.get("status") != "PASS"
        or objective not in CORPUS_OBJECTIVES
        or manifest.get("label_safety", {}).get("solutions_file_accepted") is not False
        or manifest.get("label_safety", {}).get("test_inputs_in_messages") is not False
        or manifest.get("label_safety", {}).get("task_ids_in_messages") is not False
        or manifest.get("split", {}).get("disjoint") is not True
    ):
        raise RuntimeError("AWBC corpus contract failed")
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        path = corpus / f"{split}.jsonl"
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            label = f"{split}[{index}]"
            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 3
                or [message.get("role") for message in messages] != ["system", "user", "assistant"]
            ):
                raise ValueError(f"{label}: system/user/assistant messages required")
            metadata = row.get("metadata") or {}
            task_id = metadata.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(f"{label}: missing metadata task ID")
            rendered_messages = json.dumps(messages, ensure_ascii=False, sort_keys=True)
            if task_id in rendered_messages:
                raise ValueError(f"{label}: task ID leaked into model messages")
            user = json.loads(messages[1].get("content") or "null")
            if not isinstance(user, dict):
                raise ValueError(f"{label}: invalid JSON user payload")
            demonstrations = user.get("training_demonstrations")
            if not isinstance(demonstrations, list) or not demonstrations:
                raise ValueError(f"{label}: training demonstrations are missing")
            if "test" in user or "test_inputs" in user:
                raise ValueError(f"{label}: test inputs are forbidden")
            base_sha = user.get("current_solver_sha256")
            if not isinstance(base_sha, str) or metadata.get("before_solver_sha256") != base_sha:
                raise ValueError(f"{label}: base solver SHA contract failed")
            current_source = user.get("current_solver_source")
            if not isinstance(current_source, str) or sha256_text(current_source) != base_sha:
                raise ValueError(f"{label}: current solver source hash mismatch")
            if objective == COMMIT_CORPUS_OBJECTIVE:
                assistant = json.loads(messages[2].get("content") or "null")
                if not isinstance(assistant, dict):
                    raise ValueError(f"{label}: invalid JSON assistant payload")
                if assistant.get("action") != "commit_solver":
                    raise ValueError(f"{label}: action must be commit_solver")
                if assistant.get("base_sha256") != base_sha:
                    raise ValueError(f"{label}: assistant base solver SHA mismatch")
                solver_source = assistant.get("solver_source")
                if row.get("tools") not in (None, []):
                    raise ValueError(f"{label}: v1 commit target must not bind tools")
            else:
                solver_source = validate_native_write_target(
                    row=row,
                    messages=messages,
                    metadata=metadata,
                    manifest=manifest,
                    label=label,
                )
            code_contract(solver_source, label)
            if sha256_text(solver_source) != metadata.get("after_solver_sha256"):
                raise ValueError(f"{label}: committed solver source hash mismatch")
            before = metadata.get("before_verifier") or {}
            after = metadata.get("after_verifier") or {}
            if verifier_rank(after) <= verifier_rank(before):
                raise ValueError(f"{label}: transition does not improve verifier")
            weight = float(row.get("advantage_weight") or 0.0)
            if not math.isclose(weight, expected_advantage_weight(before, after), abs_tol=1e-6):
                raise ValueError(f"{label}: advantage weight mismatch")
            row["split"] = split
            row["corpus_objective"] = objective
            rows.append(row)
    train_tasks = {row["metadata"]["task_id"] for row in rows if row["split"] == "train"}
    validation_tasks = {row["metadata"]["task_id"] for row in rows if row["split"] == "validation"}
    if train_tasks & validation_tasks:
        raise RuntimeError("train/validation task overlap")
    counts = manifest.get("counts") or {}
    if (
        len(train_tasks) != int(counts.get("train_tasks") or -1)
        or len(validation_tasks) != int(counts.get("validation_tasks") or -1)
        or sum(row["split"] == "train" for row in rows) != int(counts.get("train_examples") or -1)
        or sum(row["split"] == "validation" for row in rows) != int(counts.get("validation_examples") or -1)
    ):
        raise RuntimeError("AWBC corpus counts drift")
    return rows


def render_chat(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool,
) -> str:
    """Render the pinned template with Jinja 3.0-compatible semantics.

    The training environment has transformers 5.16 but Jinja 3.0.3; the public
    helper rejects that version before compiling.  The pinned Qwen template
    itself uses supported Jinja syntax, so compile it directly and bind its
    exact SHA in preflight.
    """
    from jinja2 import Environment

    environment = Environment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    environment.globals["raise_exception"] = raise_exception
    compiled = environment.from_string(tokenizer.chat_template)
    return compiled.render(
        messages=messages,
        tools=tools,
        enable_thinking=False,
        add_generation_prompt=add_generation_prompt,
        add_vision_id=False,
        bos_token=tokenizer.bos_token,
        eos_token=tokenizer.eos_token,
    )


def encode(tokenizer: Any, row: dict[str, Any], *, training_mean_weight: float) -> Example:
    messages = row["messages"]
    tools = row.get("tools")
    prefix = render_chat(tokenizer, messages[:-1], tools=tools, add_generation_prompt=True)
    full = render_chat(tokenizer, messages, tools=tools, add_generation_prompt=False)
    if not full.startswith(prefix):
        raise RuntimeError("assistant conversation does not preserve prefix")
    prefix_ids = list(map(int, tokenizer(prefix, add_special_tokens=False).input_ids))
    input_ids = list(map(int, tokenizer(full, add_special_tokens=False).input_ids))
    if input_ids[: len(prefix_ids)] != prefix_ids:
        raise RuntimeError("assistant tokenization does not preserve prefix")
    if len(input_ids) > MAX_LENGTH:
        raise ValueError(f"sequence exceeds {MAX_LENGTH}: {len(input_ids)}")
    labels = [-100] * len(prefix_ids) + input_ids[len(prefix_ids) :]
    assistant_tokens = sum(value != -100 for value in labels)
    if assistant_tokens <= 0:
        raise ValueError("assistant-only target is empty")
    raw_weight = float(row["advantage_weight"])
    return Example(
        task_id=str(row["metadata"]["task_id"]),
        split=str(row["split"]),
        input_ids=input_ids,
        labels=labels,
        token_count=len(input_ids),
        assistant_tokens=assistant_tokens,
        raw_advantage_weight=raw_weight,
        normalized_advantage_weight=raw_weight / training_mean_weight,
    )


def example_loss(model: Any, example: Example, device: torch.device) -> torch.Tensor:
    ids = torch.tensor([example.input_ids], dtype=torch.long, device=device)
    labels = torch.tensor([example.labels], dtype=torch.long, device=device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    return F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


@torch.no_grad()
def validation_metrics(model: Any, examples: list[Example], device: torch.device) -> dict[str, Any]:
    model.eval()
    rows = []
    for example in examples:
        loss = float(example_loss(model, example, device).float().cpu())
        rows.append(
            {
                "task_id": example.task_id,
                "assistant_cross_entropy": loss,
                "raw_advantage_weight": example.raw_advantage_weight,
                "normalized_advantage_weight": example.normalized_advantage_weight,
            }
        )
    unweighted = sum(row["assistant_cross_entropy"] for row in rows) / len(rows)
    weighted_denominator = sum(row["normalized_advantage_weight"] for row in rows)
    weighted = (
        sum(row["assistant_cross_entropy"] * row["normalized_advantage_weight"] for row in rows) / weighted_denominator
    )
    return {
        "examples": len(rows),
        "tasks": len({row["task_id"] for row in rows}),
        "mean_assistant_cross_entropy": unweighted,
        "advantage_weighted_assistant_cross_entropy": weighted,
        "per_example": rows,
    }


def check_plan(path: Path, arm_id: str, args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    plan = load_json(path)
    arms = {row["id"]: row for row in plan["checkpointed_arms"]}
    if arm_id not in arms:
        raise RuntimeError("arm missing from plan")
    arm = arms[arm_id]
    expected = {
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_r * 2,
        "weight_decay": args.weight_decay,
    }
    for key, value in expected.items():
        if arm.get(key) != value:
            raise RuntimeError(f"arm plan mismatch: {key}")
    if plan.get("checkpoints") != args.checkpoints:
        raise RuntimeError("checkpoint plan mismatch")
    return plan, sha256_file(path)


def verify_plan_corpus_binding(plan: dict[str, Any], *, manifest_sha256: str, objective: str) -> None:
    corpus = plan.get("corpus") or {}
    if corpus.get("sha256sums_sha256") != manifest_sha256:
        raise RuntimeError("plan corpus manifest mismatch")
    planned_objective = corpus.get("objective")
    if planned_objective is not None and planned_objective != objective:
        raise RuntimeError("plan corpus objective mismatch")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model-path", type=Path, required=True)
    result.add_argument("--corpus", type=Path, required=True)
    result.add_argument("--expected-corpus-manifest-sha256", required=True)
    result.add_argument("--plan-path", type=Path, required=True)
    result.add_argument("--arm-id", required=True)
    result.add_argument("--learning-rate", type=float, required=True)
    result.add_argument("--lora-r", type=int, required=True)
    result.add_argument("--weight-decay", type=float, required=True)
    result.add_argument("--checkpoints", type=int, nargs="+", default=[4, 8, 16, 32])
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--progress-path", type=Path, required=True)
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument("--trust-remote-code", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    args = parser().parse_args(argv)
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output_dir}")
    if args.checkpoints != sorted(set(args.checkpoints)) or args.checkpoints[0] <= 0:
        raise ValueError("invalid checkpoints")
    check_model(args.model_path)
    verify_manifest(args.corpus, args.expected_corpus_manifest_sha256)
    rows = read_rows(args.corpus)
    corpus_manifest = load_json(args.corpus / "manifest.json")
    corpus_objective = corpus_manifest["objective"]
    plan, plan_sha = check_plan(args.plan_path, args.arm_id, args)
    verify_plan_corpus_binding(
        plan,
        manifest_sha256=args.expected_corpus_manifest_sha256,
        objective=corpus_objective,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    model_files = {
        "tokenizer.json": TOKENIZER_JSON_SHA256,
        "tokenizer_config.json": TOKENIZER_CONFIG_SHA256,
        "chat_template.jinja": CHAT_TEMPLATE_SHA256,
    }
    for relative, expected in model_files.items():
        if sha256_file(args.model_path / relative) != expected:
            raise RuntimeError(f"pinned tokenizer file mismatch: {relative}")
    training_rows = [row for row in rows if row["split"] == "train"]
    training_mean_weight = sum(float(row["advantage_weight"]) for row in training_rows) / len(training_rows)
    examples = [encode(tokenizer, row, training_mean_weight=training_mean_weight) for row in rows]
    training = [example for example in examples if example.split == "train"]
    validation = [example for example in examples if example.split == "validation"]
    longest = max(examples, key=lambda example: example.token_count)
    accounting = plan.get("token_accounting") or {}
    if (
        longest.token_count != int(accounting.get("maximum_tokens") or -1)
        or max(example.assistant_tokens for example in examples)
        != int(accounting.get("assistant_maximum_tokens") or -1)
        or int(accounting.get("training_max_length") or -1) != MAX_LENGTH
    ):
        raise RuntimeError("preregistered token accounting mismatch")
    preflight = {
        "status": "PASS",
        "arm_id": args.arm_id,
        "plan_sha256": plan_sha,
        "corpus_manifest_sha256": args.expected_corpus_manifest_sha256,
        "corpus_objective": corpus_objective,
        "training_examples": len(training),
        "training_tasks": len({example.task_id for example in training}),
        "validation_examples": len(validation),
        "validation_tasks": len({example.task_id for example in validation}),
        "longest_task_id": longest.task_id,
        "longest_tokens": longest.token_count,
        "longest_assistant_tokens": longest.assistant_tokens,
        "training_mean_raw_advantage_weight": training_mean_weight,
        "assistant_only_loss": True,
        "advantage_weight_normalized_to_training_mean": True,
        "checkpoints": args.checkpoints,
        "cuda_touched": False,
    }
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True), flush=True)
    if args.preflight_only:
        return 0
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")

    args.output_dir.mkdir(parents=True)
    durable_json(args.output_dir / "preflight.json", preflight)
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    model, tokenizer = load_model(args.model_path, args.trust_remote_code)
    model.to(device)
    base_validation = validation_metrics(model, validation, device)

    from peft import LoraConfig, TaskType, get_peft_model

    targets = linear_targets(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=targets,
        ),
    )
    enable_checkpointing(model)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    max_updates = args.checkpoints[-1]

    def scale(step: int) -> float:
        if step < WARMUP_UPDATES:
            return float(step + 1) / WARMUP_UPDATES
        return max(0.0, float(max_updates - step) / (max_updates - WARMUP_UPDATES))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    order = list(range(len(training)))
    random.Random(SEED).shuffle(order)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    trace = []
    checkpoint_metrics = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for update in range(1, max_updates + 1):
        losses = []
        raw_losses = []
        for microbatch in range(1, GRADIENT_ACCUMULATION_STEPS + 1):
            position = (update - 1) * GRADIENT_ACCUMULATION_STEPS + microbatch - 1
            example = training[order[position % len(order)]]
            raw_loss = example_loss(model, example, device)
            loss = raw_loss * example.normalized_advantage_weight
            if not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"non-finite loss at {update}/{microbatch}")
            (loss / GRADIENT_ACCUMULATION_STEPS).backward()
            losses.append(float(loss.detach().float().cpu()))
            raw_losses.append(float(raw_loss.detach().float().cpu()))
            durable_json(
                args.progress_path,
                {
                    "status": "running",
                    "phase": "awbc_microbatch",
                    "arm_id": args.arm_id,
                    "update": update,
                    "microbatch": microbatch,
                    "task_id": example.task_id,
                    "weighted_loss": losses[-1],
                    "raw_loss": raw_losses[-1],
                    "normalized_advantage_weight": example.normalized_advantage_weight,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row = {
            "update": update,
            "weighted_loss": sum(losses) / len(losses),
            "raw_loss": sum(raw_losses) / len(raw_losses),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        trace.append(row)
        print(json.dumps({"event": "optimizer_update", **row}, sort_keys=True), flush=True)
        if update in args.checkpoints:
            metrics = validation_metrics(model, validation, device)
            checkpoint = args.output_dir / f"checkpoint-{update}"
            checkpoint.mkdir()
            model.save_pretrained(checkpoint / "adapter")
            durable_json(
                checkpoint / "metrics.json",
                {
                    "status": "complete",
                    "arm_id": args.arm_id,
                    "update": update,
                    "base_validation": base_validation,
                    "adapter_validation": metrics,
                },
            )
            checkpoint_metrics.append(
                {
                    "update": update,
                    "mean_assistant_cross_entropy": metrics["mean_assistant_cross_entropy"],
                    "advantage_weighted_assistant_cross_entropy": metrics["advantage_weighted_assistant_cross_entropy"],
                }
            )
            model.train()
    torch.cuda.synchronize(device)
    peak_memory_mib = torch.cuda.max_memory_allocated(device) / 2**20
    tokenizer.save_pretrained(args.output_dir / "tokenizer")
    durable_json(args.output_dir / "loss.json", {"status": "complete", "trace": trace})
    durable_json(
        args.output_dir / "checkpoint_metrics.json",
        {"status": "complete", "checkpoints": checkpoint_metrics},
    )
    import peft
    import transformers

    durable_json(
        args.output_dir / "training_receipt.json",
        {
            "status": "complete",
            "schema_version": SCHEMA,
            "arm_id": args.arm_id,
            "plan_sha256": plan_sha,
            "trainer_sha256": sha256_file(Path(__file__)),
            "corpus_manifest_sha256": args.expected_corpus_manifest_sha256,
            "corpus_objective": corpus_objective,
            "model_revision": PINNED_MODEL_REVISION,
            "model_marker_sha256": PINNED_MODEL_MARKER_SHA256,
            "training_examples": len(training),
            "validation_examples": len(validation),
            "training_mean_raw_advantage_weight": training_mean_weight,
            "hyperparameters": {
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_r * 2,
                "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
                "warmup_updates": WARMUP_UPDATES,
                "checkpoints": args.checkpoints,
                "seed": SEED,
                "max_length": MAX_LENGTH,
                "assistant_only_loss": True,
                "advantage_weight_normalization": "divide by training-split mean",
            },
            "lora_target_modules": targets,
            "peak_memory_mib": peak_memory_mib,
            "elapsed_seconds": time.perf_counter() - started,
            "runtime": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
            },
            "label_safety": {
                "query_solutions_used": False,
                "test_inputs_in_model_messages": False,
                "selection_feedback": "supplied training demonstrations only",
                "assistant_only_loss": True,
                "source_tasks_not_unbiased_evaluation": True,
            },
        },
    )
    if any(not math.isfinite(row["weighted_loss"]) for row in trace):
        raise RuntimeError("non-finite trace")
    durable_json(
        args.progress_path,
        {
            "status": "complete",
            "phase": "artifact_complete",
            "arm_id": args.arm_id,
            "output_dir": str(args.output_dir),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    (args.output_dir / "COMPLETE").write_text(
        f"arm_id={args.arm_id}\ntrainer_sha256={sha256_file(Path(__file__))}\n",
        encoding="utf-8",
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    print(json.dumps({"event": "complete", "arm_id": args.arm_id}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
