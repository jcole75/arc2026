#!/usr/bin/env python3
"""Train a bounded Qwen3.8 LoRA on verified public ARC solvers plus synthetic code.

This is intentionally a fail-closed experiment driver, not a general trainer.
It accepts only a preregistered plan, an immutable verified-teacher corpus, and
the pinned messages-only transformer-code r3 package.  It never opens ARC
evaluation labels and applies loss only to assistant Python source.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Iterable
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any

import torch
from torch import nn


MAX_LENGTH = 8_192
SYNTHETIC_SCAN_ROWS = 512
SYNTHETIC_POOL_ROWS = 256
VALIDATION_ROWS = 64
SEED = 20_260_831
GRADIENT_ACCUMULATION_STEPS = 8
MAX_UPDATES = 15
LEARNING_RATE = 1e-5
WARMUP_UPDATES = 3
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
PLAN_SCHEMA = "qwen38-verified-teacher-mix-lora-gate-v1"
PACKAGE_SCHEMA = "transformer-code-sft-parquet-v1"
PINNED_MODEL_MARKER_SHA256 = "4cf6055c19b49b0b885f4b2eaa2ae3b7bf46be00cef6f18782e16b8f55d6a962"
PINNED_MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
PINNED_PACKAGE_MANIFEST_SHA256 = "64ca08963cea1248d7e2bf51a3291c7a1407b6ae11704b561e98e11cce8a45f1"
PINNED_RELEASE_MANIFEST_SHA256 = "a816a0641dac3ef8d4ff0458d424b692a01953ffcac4da131c8b124b8c858827"
PINNED_RELEASE_RECEIPT_SHA256 = "98f3d0490ed06d943ad1f1829af18799cf43840d085b1d35e6ce0bf1a259e455"
PINNED_SPLITS = {
    "train": {
        "rows": 53_625,
        "sha256": "add9a819e8c87913f7ee3eb417b50e32eba1db1151c87024b2ad9de3b8647851",
    },
    "validation": {
        "rows": 3_122,
        "sha256": "519e96a31065930875471bdf127fa193f225defebd2cea9821d11c1330687349",
    },
}
OUTPUT_COLUMNS = ["id", "source_task_id", "messages"]
FORBIDDEN_MARKERS = (
    "arc-agi-2_evaluation",
    "evaluation_solutions",
    "held-out test",
    "held out test",
    "test output",
)


@dataclass(frozen=True)
class Example:
    record_id: str
    source_task_id: str
    source_kind: str
    input_ids: list[int]
    labels: list[int]
    token_count: int
    assistant_token_count: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def durable_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid JSON: {path}") from exc


def code_contract(code: Any, label: str) -> None:
    if not isinstance(code, str) or not code.strip():
        raise ValueError(f"{label}: assistant content must be nonempty raw Python")
    if "```" in code or "<|im_" in code:
        raise ValueError(f"{label}: assistant content is not raw Python")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"{label}: assistant code syntax error: {exc}") from exc
    transforms = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "transform"
    ]
    if len(transforms) != 1 or isinstance(transforms[0], ast.AsyncFunctionDef):
        raise ValueError(f"{label}: exactly one synchronous top-level transform is required")
    args = transforms[0].args
    if (
        args.posonlyargs
        or len(args.args) != 1
        or args.args[0].arg != "grid"
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.defaults
        or args.kw_defaults
    ):
        raise ValueError(f"{label}: required signature is exactly transform(grid)")


def messages_contract(
    row: dict[str, Any],
    label: str,
    *,
    teacher: bool,
) -> tuple[str, str, list[dict[str, str]]]:
    if not isinstance(row, dict):
        raise ValueError(f"{label}: row must be an object")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError(f"{label}: exactly user+assistant messages are required")
    if [message.get("role") for message in messages] != ["user", "assistant"]:
        raise ValueError(f"{label}: roles must be user then assistant")
    user = messages[0].get("content")
    assistant = messages[1].get("content")
    if not isinstance(user, str) or not user:
        raise ValueError(f"{label}: user content must be nonempty")
    if any(marker in user.lower() for marker in FORBIDDEN_MARKERS):
        raise ValueError(f"{label}: forbidden held-out/evaluation marker")
    code_contract(assistant, label)
    if teacher:
        record_id = row.get("task_id")
        source_task_id = row.get("task_id")
        verification = row.get("verification")
        if (
            row.get("example_type") != "task_to_verified_solver"
            or not isinstance(record_id, str)
            or not record_id
            or not isinstance(verification, dict)
            or verification.get("all_exact") is not True
            or verification.get("train_exact") is not True
            or verification.get("test_exact") is not True
            or verification.get("expected_outputs_present_in_sandbox") is not False
            or verification.get("network_namespace_unshared") is not True
        ):
            raise ValueError(f"{label}: teacher verification contract failed")
    else:
        record_id = row.get("id")
        source_task_id = row.get("source_task_id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"{label}: missing id")
        if not isinstance(source_task_id, str) or not source_task_id:
            raise ValueError(f"{label}: missing source_task_id")
    return record_id, source_task_id, messages


def check_synthetic_package(dataset_dir: Path, release_contract_dir: Path) -> None:
    manifest_path = dataset_dir / "manifest.json"
    if sha256_file(manifest_path) != PINNED_PACKAGE_MANIFEST_SHA256:
        raise RuntimeError("synthetic package manifest identity mismatch")
    manifest = load_json(manifest_path)
    if (
        manifest.get("schema_version") != PACKAGE_SCHEMA
        or manifest.get("release_manifest_sha256") != PINNED_RELEASE_MANIFEST_SHA256
        or manifest.get("output_columns") != OUTPUT_COLUMNS
        or manifest.get("roundtrip", {}).get("held_out_test_excluded") is not True
        or manifest.get("roundtrip", {}).get("messages_only_preflight") is not True
    ):
        raise RuntimeError("synthetic package contract failed")
    for split, expected in PINNED_SPLITS.items():
        entry = manifest.get("splits", {}).get(split, {})
        path = dataset_dir / split / "data-00000.parquet"
        if (
            entry.get("output_rows") != expected["rows"]
            or entry.get("output_sha256") != expected["sha256"]
            or sha256_file(path) != expected["sha256"]
        ):
            raise RuntimeError(f"synthetic {split} identity mismatch")
    for name, digest in {
        "manifest.json": PINNED_RELEASE_MANIFEST_SHA256,
        "RELEASE_COMPLETE": PINNED_RELEASE_RECEIPT_SHA256,
    }.items():
        if sha256_file(release_contract_dir / name) != digest:
            raise RuntimeError(f"release contract mismatch: {name}")


def check_model(model_path: Path) -> None:
    if sha256_file(model_path / "SNAPSHOT_COMPLETE.json") != PINNED_MODEL_MARKER_SHA256:
        raise RuntimeError("model snapshot marker mismatch")
    config = load_json(model_path / "config.json")
    if (
        config.get("model_type") != "qwen3_5"
        or config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]
    ):
        raise RuntimeError("model architecture mismatch")


def check_tree_manifest(root: Path) -> str:
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise RuntimeError(f"missing teacher SHA256SUMS: {manifest}")
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"teacher corpus manifest mismatch: {relative}")
    return sha256_file(manifest)


def load_teacher_rows(corpus_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    manifest_sha = check_tree_manifest(corpus_dir)
    receipt = load_json(corpus_dir / "receipt.json")
    policy = receipt.get("policy", {})
    if (
        receipt.get("status") != "complete"
        or policy.get("forbidden_holdout_overlap") is not False
        or policy.get("public_arc2_training_only") is not True
        or policy.get("expected_outputs_present_in_sandbox") is not False
        or policy.get("sandbox_network_isolated") is not True
    ):
        raise RuntimeError("teacher receipt label-safety contract failed")
    rows = [
        json.loads(line)
        for line in (corpus_dir / "direct_sft.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not rows or len(rows) != receipt.get("selected_tasks"):
        raise RuntimeError("teacher row count mismatch")
    task_ids: list[str] = []
    for index, row in enumerate(rows):
        task_id, _, _ = messages_contract(row, f"teacher[{index}]", teacher=True)
        task_ids.append(task_id)
    if len(set(task_ids)) != len(task_ids):
        raise RuntimeError("teacher corpus contains duplicate task IDs")
    if sorted(task_ids) != sorted(receipt.get("selected_task_ids", [])):
        raise RuntimeError("teacher task IDs do not match receipt")
    return rows, receipt, manifest_sha


def read_parquet_rows(dataset_dir: Path, split: str, limit: int) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    if split not in PINNED_SPLITS:
        raise ValueError(f"invalid synthetic split: {split}")
    parquet = pq.ParquetFile(dataset_dir / split / "data-00000.parquet")
    if list(parquet.schema_arrow.names) != OUTPUT_COLUMNS:
        raise RuntimeError("unexpected synthetic Parquet columns")
    rows: list[dict[str, Any]] = []
    for batch in parquet.iter_batches(batch_size=64, columns=OUTPUT_COLUMNS):
        rows.extend(batch.to_pylist())
        if len(rows) >= limit:
            return rows[:limit]
    raise RuntimeError(f"{split}: expected {limit} rows, found {len(rows)}")


def token_ids(value: Any, label: str) -> list[int]:
    if isinstance(value, dict):
        value = value.get("input_ids")
    elif hasattr(value, "input_ids"):
        value = value.input_ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and value and isinstance(value[0], list):
        if len(value) != 1:
            raise RuntimeError(f"{label}: unexpected tokenizer batch")
        value = value[0]
    if not isinstance(value, list) or any(type(token) is not int for token in value):
        raise RuntimeError(f"{label}: tokenizer did not return token IDs")
    return value


def encode_messages(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> tuple[list[int], list[int]]:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    code = messages[1]["content"]
    rendered_code = code.rstrip()
    if not rendered_code or any(not char.isspace() for char in code[len(rendered_code) :]):
        raise RuntimeError("assistant template normalization exceeds trailing whitespace")
    code_start = rendered.rfind(rendered_code)
    if code_start < 0 or rendered.find(rendered_code) != code_start:
        raise RuntimeError("assistant code is missing or non-unique in rendered template")
    code_end = code_start + len(rendered_code)
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    ids = token_ids(encoded, "rendered chat")
    offsets = encoded.get("offset_mapping")
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    if offsets and isinstance(offsets[0], list) and offsets[0] and isinstance(offsets[0][0], list):
        offsets = offsets[0]
    if not isinstance(offsets, list) or len(offsets) != len(ids):
        raise RuntimeError("tokenizer must provide exact offset mapping")
    labels = [-100] * len(ids)
    covered = [False] * len(rendered_code)
    for index, pair in enumerate(offsets):
        start, end = map(int, pair)
        if start >= code_start and end <= code_end and end > start:
            labels[index] = ids[index]
            for offset in range(start - code_start, end - code_start):
                if 0 <= offset < len(covered):
                    covered[offset] = True
    if len(ids) > MAX_LENGTH:
        raise ValueError(f"sequence has {len(ids)} tokens; refusing truncation")
    if not any(label >= 0 for label in labels) or not all(covered):
        raise RuntimeError("assistant code is not exactly covered by tokenizer offsets")
    return ids, labels


def make_examples(
    tokenizer: Any,
    rows: Iterable[dict[str, Any]],
    *,
    source_kind: str,
    teacher: bool,
    limit: int | None,
) -> list[Example]:
    examples: list[Example] = []
    for index, row in enumerate(rows):
        record_id, source_task_id, messages = messages_contract(
            row,
            f"{source_kind}[{index}]",
            teacher=teacher,
        )
        try:
            ids, labels = encode_messages(tokenizer, messages)
        except ValueError:
            continue
        examples.append(
            Example(
                record_id=record_id,
                source_task_id=source_task_id,
                source_kind=source_kind,
                input_ids=ids,
                labels=labels,
                token_count=len(ids),
                assistant_token_count=sum(label >= 0 for label in labels),
            )
        )
        if limit is not None and len(examples) == limit:
            break
    if not examples or (limit is not None and len(examples) != limit):
        raise RuntimeError(f"{source_kind}: insufficient examples at or below {MAX_LENGTH}")
    return examples


def check_plan(
    plan_path: Path,
    *,
    model_path: Path,
    synthetic_dir: Path,
    teacher_dir: Path,
    teacher_receipt: dict[str, Any],
    teacher_manifest_sha: str,
) -> tuple[dict[str, Any], str]:
    plan = load_json(plan_path)
    plan_sha = sha256_file(plan_path)
    if plan.get("schema_version") != PLAN_SCHEMA or plan.get("status") != "preregistered":
        raise RuntimeError("unexpected or non-preregistered plan")
    training = plan.get("training", {})
    expected = {
        "max_updates": MAX_UPDATES,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "max_sequence_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "teacher_microbatch_fraction": 0.5,
        "synthetic_microbatch_fraction": 0.5,
    }
    for key, value in expected.items():
        if training.get(key) != value:
            raise RuntimeError(f"plan training mismatch: {key}")
    if Path(plan["model"]["path"]).resolve() != model_path.resolve():
        raise RuntimeError("plan model path mismatch")
    if plan["model"].get("revision") != PINNED_MODEL_REVISION:
        raise RuntimeError("plan model revision mismatch")
    synthetic = plan.get("synthetic_corpus", {})
    if (
        Path(synthetic.get("path", "")).resolve() != synthetic_dir.resolve()
        or synthetic.get("package_manifest_sha256") != PINNED_PACKAGE_MANIFEST_SHA256
    ):
        raise RuntimeError("plan synthetic corpus mismatch")
    teacher = plan.get("verified_teacher_corpus", {})
    if (
        Path(teacher.get("path", "")).resolve() != teacher_dir.resolve()
        or teacher.get("sha256sums_sha256") != teacher_manifest_sha
        or teacher.get("receipt_sha256") != sha256_file(teacher_dir / "receipt.json")
        or teacher.get("direct_sft_sha256") != sha256_file(teacher_dir / "direct_sft.jsonl")
        or teacher.get("task_count") != len(teacher_receipt["selected_task_ids"])
    ):
        raise RuntimeError("plan verified-teacher corpus mismatch")
    safety = plan.get("label_safety", {})
    for key in (
        "arc_evaluation_labels_used",
        "holdout_query_labels_used",
        "evaluation_time_adaptation",
    ):
        if safety.get(key) is not False:
            raise RuntimeError(f"plan label-safety mismatch: {key}")
    return plan, plan_sha


def linear_targets(model: nn.Module) -> list[str]:
    targets: set[str] = set()
    for name, module in model.named_modules():
        lowered = name.lower()
        leaf = name.rsplit(".", 1)[-1]
        if (
            isinstance(module, nn.Linear)
            and leaf not in {"lm_head", "embed_tokens", "classifier"}
            and not any(marker in lowered for marker in ("vision", "visual", "projector", "merger", "mtp"))
        ):
            targets.add(leaf)
    if not targets:
        raise RuntimeError("no text-only Linear LoRA targets discovered")
    return sorted(targets)


def load_model(model_path: Path, trust_remote_code: bool) -> tuple[Any, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

        model_class = Qwen3_5ForConditionalGeneration
    except (ImportError, AttributeError):
        from transformers import AutoModelForCausalLM

        model_class = AutoModelForCausalLM
    model = model_class.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    return model, tokenizer


def enable_checkpointing(model: Any) -> None:
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except TypeError:
        model.gradient_checkpointing_enable()


def batch(example: Example, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([example.input_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, example.token_count), dtype=torch.long, device=device),
        "labels": torch.tensor([example.labels], dtype=torch.long, device=device),
    }


def zero_lr_probe(model: Any, example: Example, device: torch.device) -> dict[str, Any]:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.0, weight_decay=0.0)
    started = time.perf_counter()
    try:
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        loss = model(**batch(example, device)).loss
        if not bool(torch.isfinite(loss).all()):
            raise RuntimeError("memory probe loss is non-finite")
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        return {
            "status": "ok",
            "record_id": example.record_id,
            "source_kind": example.source_kind,
            "record_tokens": example.token_count,
            "loss": float(loss.detach().float().cpu()),
            "peak_memory_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "elapsed_seconds": time.perf_counter() - started,
            "includes_optimizer_step": True,
        }
    finally:
        model.zero_grad(set_to_none=True)
        del optimizer
        torch.cuda.empty_cache()
        gc.collect()


def build_schedule(
    teachers: list[Example],
    synthetic: list[Example],
) -> list[Example]:
    teacher_order = list(range(len(teachers)))
    synthetic_order = list(range(len(synthetic)))
    random.Random(SEED).shuffle(teacher_order)
    random.Random(SEED + 1).shuffle(synthetic_order)
    schedule: list[Example] = []
    total = MAX_UPDATES * GRADIENT_ACCUMULATION_STEPS
    for position in range(total):
        if position % 2 == 0:
            schedule.append(teachers[teacher_order[(position // 2) % len(teacher_order)]])
        else:
            schedule.append(synthetic[synthetic_order[(position // 2) % len(synthetic_order)]])
    if sum(row.source_kind == "teacher" for row in schedule) != total // 2:
        raise RuntimeError("teacher schedule is not exactly 50 percent")
    return schedule


def train(
    model: Any,
    schedule: list[Example],
    device: torch.device,
    progress_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=0.0,
    )

    def scale(step: int) -> float:
        if step < WARMUP_UPDATES:
            return float(step + 1) / WARMUP_UPDATES
        return max(
            0.0,
            float(MAX_UPDATES - step) / max(1, MAX_UPDATES - WARMUP_UPDATES),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    trace: list[dict[str, Any]] = []
    tokens_seen = 0
    source_microbatches = {"teacher": 0, "synthetic": 0}
    started = time.perf_counter()
    for update in range(1, MAX_UPDATES + 1):
        losses: list[float] = []
        source_losses: dict[str, list[float]] = {"teacher": [], "synthetic": []}
        for micro in range(GRADIENT_ACCUMULATION_STEPS):
            example = schedule[(update - 1) * GRADIENT_ACCUMULATION_STEPS + micro]
            loss = model(**batch(example, device)).loss
            if not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"non-finite loss at update {update} microbatch {micro + 1}")
            scalar = float(loss.detach().float().cpu())
            losses.append(scalar)
            source_losses[example.source_kind].append(scalar)
            source_microbatches[example.source_kind] += 1
            tokens_seen += example.token_count
            (loss / GRADIENT_ACCUMULATION_STEPS).backward()
            durable_json(
                progress_path,
                {
                    "status": "running",
                    "phase": "microbatch_complete",
                    "update": update,
                    "microbatch": micro + 1,
                    "record_id": example.record_id,
                    "source_kind": example.source_kind,
                    "record_tokens": example.token_count,
                    "loss": scalar,
                    "tokens_seen": tokens_seen,
                    "source_microbatches": source_microbatches,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        record = {
            "update": update,
            "loss": sum(losses) / len(losses),
            "teacher_loss": sum(source_losses["teacher"]) / len(source_losses["teacher"]),
            "synthetic_loss": sum(source_losses["synthetic"]) / len(source_losses["synthetic"]),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "tokens_seen": tokens_seen,
        }
        trace.append(record)
        print(json.dumps({"event": "optimizer_update", **record}, sort_keys=True), flush=True)
    torch.cuda.synchronize(device)
    summary = {
        "updates": MAX_UPDATES,
        "microbatches": len(schedule),
        "source_microbatches": source_microbatches,
        "tokens_seen": tokens_seen,
        "elapsed_seconds": time.perf_counter() - started,
        "final_loss": trace[-1]["loss"],
        "schedule_sha256": sha256_text(
            "\n".join(f"{row.source_kind}:{row.record_id}" for row in schedule)
        ),
    }
    del optimizer, scheduler
    return trace, summary


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model-path", type=Path, required=True)
    result.add_argument("--synthetic-dataset-dir", type=Path, required=True)
    result.add_argument("--release-contract-dir", type=Path, required=True)
    result.add_argument("--teacher-corpus-dir", type=Path, required=True)
    result.add_argument("--plan-path", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--progress-path", type=Path, required=True)
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument("--trust-remote-code", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output_dir}")
    check_synthetic_package(args.synthetic_dataset_dir, args.release_contract_dir)
    check_model(args.model_path)
    teacher_rows, teacher_receipt, teacher_manifest_sha = load_teacher_rows(
        args.teacher_corpus_dir
    )
    synthetic_rows = read_parquet_rows(
        args.synthetic_dataset_dir,
        "train",
        SYNTHETIC_SCAN_ROWS,
    )
    validation_rows = read_parquet_rows(
        args.synthetic_dataset_dir,
        "validation",
        VALIDATION_ROWS,
    )
    validation_ids = []
    for index, row in enumerate(validation_rows):
        record_id, _, _ = messages_contract(
            row,
            f"validation[{index}]",
            teacher=False,
        )
        validation_ids.append(record_id)
    plan, plan_sha = check_plan(
        args.plan_path,
        model_path=args.model_path,
        synthetic_dir=args.synthetic_dataset_dir,
        teacher_dir=args.teacher_corpus_dir,
        teacher_receipt=teacher_receipt,
        teacher_manifest_sha=teacher_manifest_sha,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    tokenizer.model_max_length = MAX_LENGTH
    teachers = make_examples(
        tokenizer,
        teacher_rows,
        source_kind="teacher",
        teacher=True,
        limit=None,
    )
    synthetic = make_examples(
        tokenizer,
        synthetic_rows,
        source_kind="synthetic",
        teacher=False,
        limit=SYNTHETIC_POOL_ROWS,
    )
    schedule = build_schedule(teachers, synthetic)
    longest = max(teachers + synthetic, key=lambda row: row.token_count)
    preflight = {
        "status": "PASS",
        "plan_sha256": plan_sha,
        "teacher_rows_total": len(teacher_rows),
        "teacher_rows_selected": len(teachers),
        "synthetic_scan_rows": SYNTHETIC_SCAN_ROWS,
        "synthetic_pool_rows": len(synthetic),
        "validation_rows_contract_only": len(validation_rows),
        "validation_used_for_loss": False,
        "schedule_microbatches": len(schedule),
        "schedule_teacher_microbatches": sum(row.source_kind == "teacher" for row in schedule),
        "schedule_synthetic_microbatches": sum(row.source_kind == "synthetic" for row in schedule),
        "schedule_sha256": sha256_text(
            "\n".join(f"{row.source_kind}:{row.record_id}" for row in schedule)
        ),
        "longest_record_id": longest.record_id,
        "longest_source_kind": longest.source_kind,
        "longest_tokens": longest.token_count,
        "teacher_task_ids_sha256": sha256_text(
            "\n".join(sorted(row.source_task_id for row in teachers))
        ),
        "synthetic_ids_sha256": sha256_text(
            "\n".join(row.record_id for row in synthetic)
        ),
        "validation_ids_sha256": sha256_text("\n".join(validation_ids)),
        "arc_evaluation_labels_used": False,
        "heldout_query_labels_used": False,
        "cuda_touched": False,
    }
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True), flush=True)
    if args.preflight_only:
        return 0
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")

    device = torch.device("cuda")
    random.seed(SEED)
    torch.manual_seed(SEED)
    model, tokenizer = load_model(args.model_path, args.trust_remote_code)
    model.to(device)
    from peft import LoraConfig, TaskType, get_peft_model

    targets = linear_targets(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=targets,
        ),
    )
    enable_checkpointing(model)
    probe = zero_lr_probe(model, longest, device)
    print(json.dumps({"event": "zero_lr_memory_probe", **probe}, sort_keys=True), flush=True)
    trace, summary = train(model, schedule, device, args.progress_path)

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output_dir.name}.staging-", dir=args.output_dir.parent)
    )
    promoted = False
    try:
        model.save_pretrained(staging / "adapter")
        tokenizer.save_pretrained(staging / "tokenizer")
        durable_json(staging / "loss.json", {"status": "complete", "trace": trace, "summary": summary})
        import peft
        import transformers

        durable_json(
            staging / "training_receipt.json",
            {
                "status": "complete",
                "plan_sha256": plan_sha,
                "plan_schema_version": plan["schema_version"],
                "model_path": str(args.model_path.resolve()),
                "model_revision": PINNED_MODEL_REVISION,
                "model_marker_sha256": PINNED_MODEL_MARKER_SHA256,
                "teacher_corpus": {
                    "path": str(args.teacher_corpus_dir.resolve()),
                    "sha256sums_sha256": teacher_manifest_sha,
                    "receipt_sha256": sha256_file(args.teacher_corpus_dir / "receipt.json"),
                    "direct_sft_sha256": sha256_file(args.teacher_corpus_dir / "direct_sft.jsonl"),
                    "rows_total": len(teacher_rows),
                    "rows_selected": len(teachers),
                },
                "synthetic_corpus": {
                    "path": str(args.synthetic_dataset_dir.resolve()),
                    "package_manifest_sha256": PINNED_PACKAGE_MANIFEST_SHA256,
                    "scan_rows": SYNTHETIC_SCAN_ROWS,
                    "pool_rows": len(synthetic),
                },
                "validation_rows_checked": len(validation_rows),
                "validation_used_for_loss": False,
                "probe": probe,
                "hyperparameters": {
                    "max_length": MAX_LENGTH,
                    "batch_size": 1,
                    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
                    "max_updates": MAX_UPDATES,
                    "learning_rate": LEARNING_RATE,
                    "warmup_updates": WARMUP_UPDATES,
                    "teacher_microbatch_fraction": 0.5,
                    "synthetic_microbatch_fraction": 0.5,
                    "lora_r": LORA_R,
                    "lora_alpha": LORA_ALPHA,
                    "lora_dropout": LORA_DROPOUT,
                    "gradient_checkpointing": True,
                    "seed": SEED,
                },
                "lora_target_modules": targets,
                "runtime": {
                    "python": sys.version,
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "transformers": transformers.__version__,
                    "peft": peft.__version__,
                },
                "label_safety": {
                    "arc_evaluation_labels_used": False,
                    "holdout_query_labels_used": False,
                    "evaluation_time_adaptation": False,
                },
            },
        )
        durable_json(
            staging / "provenance.json",
            {
                "status": "complete",
                "plan_sha256": plan_sha,
                "trainer_sha256": sha256_file(Path(__file__)),
                "schedule_sha256": summary["schedule_sha256"],
                "teacher_task_ids": sorted(row.source_task_id for row in teachers),
                "teacher_task_ids_sha256": preflight["teacher_task_ids_sha256"],
                "synthetic_ids_sha256": preflight["synthetic_ids_sha256"],
                "validation_ids_sha256": preflight["validation_ids_sha256"],
                "memory_probe_is_longest_selected_sequence": True,
                "heldout_test_consumed": False,
                "evaluation_labels_consumed": False,
            },
        )
        descriptor = os.open(staging, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(staging, args.output_dir)
        promoted = True
    finally:
        if not promoted:
            shutil.rmtree(staging, ignore_errors=True)
    durable_json(
        args.progress_path,
        {
            "status": "complete",
            "phase": "artifact_promoted",
            "updates": MAX_UPDATES,
            "tokens_seen": summary["tokens_seen"],
            "output_dir": str(args.output_dir.resolve()),
            "plan_sha256": plan_sha,
        },
    )
    print(f"complete: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
