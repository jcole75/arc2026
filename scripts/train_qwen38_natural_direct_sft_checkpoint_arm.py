#!/usr/bin/env python3
"""Train one checkpointed Qwen3.8 LoRA on naturally exact compact programs."""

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


SCHEMA = "qwen38-natural-direct-sft-checkpoint-arm-v1"
CORPUS_SCHEMAS = {
    "qwen38-natural-direct-sft-v1",
    "qwen38-canonical-direct-sft-v2",
}
MAX_LENGTH = 8192
GRADIENT_ACCUMULATION_STEPS = 4
WARMUP_UPDATES = 2
SEED = 20260902


@dataclass(frozen=True)
class Example:
    task_id: str
    split: str
    input_ids: list[int]
    labels: list[int]
    token_count: int
    assistant_tokens: int


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def verify_manifest(root: Path, expected_sha256: str) -> None:
    manifest = root / "SHA256SUMS"
    if sha256_file(manifest) != expected_sha256:
        raise RuntimeError("corpus manifest hash mismatch")
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"corpus file hash mismatch: {relative}")


def read_rows(corpus: Path) -> list[dict[str, Any]]:
    rows = []
    for split in ("train", "validation"):
        path = corpus / f"{split}.jsonl"
        for index, line in enumerate(path.read_text().splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            label = f"{split}[{index}]"
            schema = row.get("format_version")
            if schema not in CORPUS_SCHEMAS or row.get("split") != split:
                raise ValueError(f"{label}: corpus schema or split drift")
            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 2
                or [message.get("role") for message in messages] != ["user", "assistant"]
            ):
                raise ValueError(f"{label}: exactly user then assistant is required")
            prompt = messages[0].get("content")
            code = messages[1].get("content")
            if not isinstance(prompt, str) or not prompt:
                raise ValueError(f"{label}: invalid prompt")
            lowered = prompt.lower()
            if "arc-agi-2_evaluation" in lowered or "evaluation_solutions" in lowered:
                raise ValueError(f"{label}: forbidden evaluation marker")
            code_contract(code, label)
            if sha256_text(code) != row.get("code_sha256"):
                raise ValueError(f"{label}: code hash mismatch")
            verification = row.get("verification") or {}
            legacy_exact = (
                verification.get("all_exact") is True
                and verification.get("train_exact") is True
                and verification.get("test_exact") is True
            )
            canonical_exact = (
                verification.get("solved") is True
                and verification.get("demo_exact") is True
                and verification.get("test_exact") is True
                and verification.get("infrastructure_error") in (None, False)
            )
            if verification.get("execution_ok") is not True or not (
                legacy_exact if schema == "qwen38-natural-direct-sft-v1" else canonical_exact
            ):
                raise ValueError(f"{label}: selected program is not public-task exact")
            rows.append(row)
    train_tasks = {row["task_id"] for row in rows if row["split"] == "train"}
    validation_tasks = {row["task_id"] for row in rows if row["split"] == "validation"}
    if train_tasks & validation_tasks:
        raise RuntimeError("train/validation task overlap")
    if len(train_tasks) != 23 or len(validation_tasks) != 6:
        raise RuntimeError("unexpected compact SFT split")
    return rows


def encode(tokenizer: Any, row: dict[str, Any]) -> Example:
    user = [row["messages"][0]]
    conversation = row["messages"]
    prefix = tokenizer.apply_chat_template(
        user,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if not full.startswith(prefix):
        raise RuntimeError("assistant conversation does not preserve prefix")
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    input_ids = list(map(int, tokenizer(full, add_special_tokens=False).input_ids))
    if input_ids[: len(prefix_ids)] != list(map(int, prefix_ids)):
        raise RuntimeError("assistant tokenization does not preserve prefix")
    if len(input_ids) > MAX_LENGTH:
        raise ValueError(f"sequence exceeds {MAX_LENGTH}: {len(input_ids)}")
    labels = [-100] * len(prefix_ids) + input_ids[len(prefix_ids) :]
    assistant_tokens = sum(value != -100 for value in labels)
    if assistant_tokens <= 0:
        raise ValueError("assistant-only target is empty")
    return Example(
        task_id=str(row["task_id"]),
        split=str(row["split"]),
        input_ids=input_ids,
        labels=labels,
        token_count=len(input_ids),
        assistant_tokens=assistant_tokens,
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
def validation_metrics(
    model: Any, examples: list[Example], device: torch.device
) -> dict[str, Any]:
    model.eval()
    task_losses = []
    for example in examples:
        task_losses.append(float(example_loss(model, example, device).float().cpu()))
    return {
        "tasks": len(examples),
        "mean_assistant_cross_entropy": sum(task_losses) / len(task_losses),
        "per_task": [
            {"task_id": example.task_id, "assistant_cross_entropy": loss}
            for example, loss in zip(examples, task_losses, strict=True)
        ],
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
        "weight_decay": args.weight_decay,
    }
    for key, value in expected.items():
        if arm.get(key) != value:
            raise RuntimeError(f"arm plan mismatch: {key}")
    if plan.get("checkpoints") != args.checkpoints:
        raise RuntimeError("checkpoint plan mismatch")
    return plan, sha256_file(path)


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
    receipt = load_json(args.corpus / "receipt.json")
    policy = receipt.get("policy", {})
    if (
        receipt.get("status") != "PASS"
        or receipt.get("gate", {}).get("passed") is not True
        or policy.get("public_arc2_training_only") is not True
        or policy.get("evaluation_or_holdout_labels_used") is not False
        or policy.get("task_disjoint_train_validation") is not True
        or policy.get("assistant_only_loss_required") is not True
    ):
        raise RuntimeError("compact SFT corpus contract failed")
    if receipt.get("schema_version") == "qwen38-canonical-direct-sft-v2" and (
        policy.get("canonicalization_is_behavior_preserving_and_reverified") is not True
    ):
        raise RuntimeError("canonical compact SFT verification contract failed")
    rows = read_rows(args.corpus)
    _plan, plan_sha = check_plan(args.plan_path, args.arm_id, args)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    examples = [encode(tokenizer, row) for row in rows]
    training = [example for example in examples if example.split == "train"]
    validation = [example for example in examples if example.split == "validation"]
    longest = max(examples, key=lambda example: example.token_count)
    preflight = {
        "status": "PASS",
        "arm_id": args.arm_id,
        "plan_sha256": plan_sha,
        "corpus_manifest_sha256": args.expected_corpus_manifest_sha256,
        "training_tasks": len(training),
        "validation_tasks": len(validation),
        "longest_task_id": longest.task_id,
        "longest_tokens": longest.token_count,
        "longest_assistant_tokens": longest.assistant_tokens,
        "assistant_only_loss": True,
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
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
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
        for microbatch in range(1, GRADIENT_ACCUMULATION_STEPS + 1):
            position = (update - 1) * GRADIENT_ACCUMULATION_STEPS + microbatch - 1
            example = training[order[position % len(order)]]
            loss = example_loss(model, example, device)
            if not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"non-finite loss at {update}/{microbatch}")
            (loss / GRADIENT_ACCUMULATION_STEPS).backward()
            losses.append(float(loss.detach().float().cpu()))
            durable_json(
                args.progress_path,
                {
                    "status": "running",
                    "phase": "sft_microbatch",
                    "arm_id": args.arm_id,
                    "update": update,
                    "microbatch": microbatch,
                    "task_id": example.task_id,
                    "loss": losses[-1],
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row = {
            "update": update,
            "loss": sum(losses) / len(losses),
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
                    "mean_assistant_cross_entropy": metrics[
                        "mean_assistant_cross_entropy"
                    ],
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
            "model_revision": PINNED_MODEL_REVISION,
            "model_marker_sha256": PINNED_MODEL_MARKER_SHA256,
            "training_tasks": len(training),
            "validation_tasks": len(validation),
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
                "public_arc2_training_only": True,
                "arc_evaluation_labels_used": False,
                "holdout_query_labels_used": False,
                "assistant_only_loss": True,
            },
        },
    )
    if any(not math.isfinite(row["loss"]) for row in trace):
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
        f"arm_id={args.arm_id}\ntrainer_sha256={sha256_file(Path(__file__))}\n"
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    print(json.dumps({"event": "complete", "arm_id": args.arm_id}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
