#!/usr/bin/env python3
"""Train a Qwen 3.5 LoRA adapter on NVARC notebook-format JSONL rows."""
# ruff: noqa: I001

from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, TextIO

try:
    import unsloth  # noqa: F401  # isort: skip  # Must import before torch/transformers patch targets.
    from unsloth import FastLanguageModel  # isort: skip
except ModuleNotFoundError:
    FastLanguageModel = None  # type: ignore[assignment,misc]

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoProcessor, get_scheduler
from safetensors.torch import load_file as load_safetensors_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_DATASET = Path(
    "/media/jcole75/8T/1aaa-2026-arc-data/work/generated_task_datasets/"
    "nvarc_evalmix_100k_v1/pretraining_nvarc_chat.jsonl.gz"
)
DEFAULT_MODEL = Path("/media/jcole75/8T/arc2026-models/qwen/qwen3.5-9b")
DEFAULT_OUTPUT = Path("/media/jcole75/8T/arc2026-models/qwen/qwen3.5-9b-nvarc-evalmix10k-lora")


@dataclass(frozen=True)
class PreparedExample:
    row_index: int
    task_id: str | None
    text: str
    token_count: int
    label_count: int
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


def _open_text(path: Path) -> TextIO:
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _iter_jsonl(path: Path, *, max_source_rows: int | None = None) -> Iterable[tuple[int, dict[str, Any]]]:
    with _open_text(path) as fh:
        for row_index, line in enumerate(fh):
            if max_source_rows is not None and row_index >= max_source_rows:
                break
            line = line.strip()
            if not line:
                continue
            yield row_index, json.loads(line)


def _target_modules() -> list[str]:
    return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _gpu_name() -> str | None:
    if not torch.cuda.is_available():
        return None
    with suppress(Exception):
        return torch.cuda.get_device_name(0)
    return None


def _count_parameters(model: Any) -> tuple[int, int]:
    trainable = 0
    total = 0
    for param in model.parameters():
        count = int(param.numel())
        total += count
        if param.requires_grad:
            trainable += count
    return trainable, total


def _load_initial_adapter_weights(model: Any, adapter_path: Path) -> None:
    from peft import set_peft_model_state_dict

    weights_path = adapter_path / "adapter_model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"Adapter weights not found: {weights_path}")
    adapter_state = load_safetensors_file(str(weights_path))
    model_keys = set(model.state_dict())
    unsloth_prefix = "base_model.model.model.language_model."
    transformers_prefix = "base_model.model.model."
    source_uses_unsloth_prefix = any(key.startswith(unsloth_prefix) for key in adapter_state)
    target_uses_unsloth_prefix = any(key.startswith(unsloth_prefix) for key in model_keys)
    if source_uses_unsloth_prefix and not target_uses_unsloth_prefix:
        adapter_state = {
            key.replace(unsloth_prefix, transformers_prefix, 1): value
            for key, value in adapter_state.items()
        }
        print(
            f"[train] remapped {len(adapter_state)} initial adapter tensors "
            "from Unsloth to Transformers Qwen3.5 prefixes",
            flush=True,
        )
    elif target_uses_unsloth_prefix and not source_uses_unsloth_prefix:
        adapter_state = {
            (
                key.replace(transformers_prefix, unsloth_prefix, 1)
                if key.startswith(transformers_prefix)
                else key
            ): value
            for key, value in adapter_state.items()
        }
        print(
            f"[train] remapped {len(adapter_state)} initial adapter tensors "
            "from Transformers to Unsloth Qwen3.5 prefixes",
            flush=True,
        )
    load_result = set_peft_model_state_dict(
        model,
        adapter_state,
        adapter_name="default",
    )
    missing = list(getattr(load_result, "missing_keys", []) or [])
    unexpected = list(getattr(load_result, "unexpected_keys", []) or [])
    if unexpected:
        sample = ", ".join(unexpected[:4])
        raise RuntimeError(
            f"Initial adapter load left {len(unexpected)} unexpected keys; sample: {sample}"
        )
    if missing:
        print(
            "[train] initial adapter load warnings: "
            f"missing_keys={len(missing)} unexpected_keys=0",
            flush=True,
        )


def _assert_finite_loss(loss: torch.Tensor, *, item_count: int, row_index: int | None = None) -> None:
    if not bool(torch.isfinite(loss.detach()).all().item()):
        value = float(loss.detach().float().cpu().item())
        location = f"item={item_count}"
        if row_index is not None:
            location += f" row_index={row_index}"
        raise FloatingPointError(f"Non-finite loss at {location}: {value}")


def _assert_finite_trainable_weights(model: Any, *, context: str) -> None:
    bad: list[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        tensor = param.detach()
        if not bool(torch.isfinite(tensor).all().item()):
            nonfinite = int((~torch.isfinite(tensor)).sum().item())
            bad.append(f"{name}: {nonfinite}/{tensor.numel()}")
            if len(bad) >= 8:
                break
    if bad:
        raise FloatingPointError(f"Non-finite trainable weights {context}: " + "; ".join(bad))


def _assistant_span_labels(input_ids: torch.Tensor, tokenizer: Any) -> torch.Tensor:
    labels = torch.full_like(input_ids, -100)
    ids = [int(token_id) for token_id in input_ids.tolist()]
    assistant_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    user_prefix = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if not assistant_prefix or not im_end:
        return labels

    role_tokens_are_distinct = assistant_prefix != user_prefix
    im_start = tokenizer.encode("<|im_start|>", add_special_tokens=False)

    if role_tokens_are_distinct:
        start_positions: list[tuple[int, int]] = []
        pos = 0
        while pos <= len(ids) - len(assistant_prefix):
            if ids[pos : pos + len(assistant_prefix)] == assistant_prefix:
                start_positions.append((pos, len(assistant_prefix)))
                pos += len(assistant_prefix)
                continue
            pos += 1
    else:
        # The public NVARC 16-token tokenizer has role words in vocab.json, but
        # Qwen2Tokenizer drops "user" and "assistant" at encode time. Each turn
        # is still marked by <|im_start|>, and messages alternate user/assistant.
        if not im_start:
            return labels
        start_positions = []
        turn_idx = 0
        pos = 0
        while pos <= len(ids) - len(im_start):
            if ids[pos : pos + len(im_start)] == im_start:
                if turn_idx % 2 == 1:
                    start_positions.append((pos, len(im_start)))
                turn_idx += 1
                pos += len(im_start)
                continue
            pos += 1

    for pos, prefix_len in start_positions:
        label_start = pos + prefix_len
        label_end = len(ids)
        scan = label_start
        while scan <= len(ids) - len(im_end):
            if ids[scan : scan + len(im_end)] == im_end:
                label_end = scan + len(im_end)
                break
            scan += 1
        labels[label_start:label_end] = input_ids[label_start:label_end]
    return labels


def _normalize_notebook_prompt(prompt: str) -> str:
    if prompt.endswith("<|im_start|>assistant"):
        return f"{prompt}\n"
    return prompt


def _encode_row(
    *,
    tokenizer: Any,
    row_index: int,
    row: dict[str, Any],
    max_length: int,
    max_train_tokens: int | None,
) -> PreparedExample | None:
    prompt = row.get("prompt")
    answer = row.get("correct_answer", row.get("answer"))
    if not isinstance(prompt, str) or not isinstance(answer, str):
        return None
    full_text = _normalize_notebook_prompt(prompt) + answer
    encoded = tokenizer(full_text, padding=False, return_tensors="pt", add_special_tokens=True)
    input_ids = encoded["input_ids"][0]
    token_count = int(input_ids.numel())
    effective_max = int(max_train_tokens or max_length)
    if token_count > max_length or token_count > effective_max:
        return None
    labels = _assistant_span_labels(input_ids, tokenizer)
    label_count = int((labels != -100).sum().item())
    if label_count <= 0:
        return None
    return PreparedExample(
        row_index=row_index,
        task_id=row.get("task_id") if isinstance(row.get("task_id"), str) else None,
        text=full_text,
        token_count=token_count,
        label_count=label_count,
        input_ids=input_ids,
        attention_mask=encoded["attention_mask"][0],
        labels=labels,
    )


def _reservoir_rows(
    path: Path,
    *,
    sample_count: int,
    seed: int,
    max_source_rows: int | None,
) -> tuple[list[tuple[int, dict[str, Any]]], int]:
    rng = random.Random(seed)
    reservoir: list[tuple[int, dict[str, Any]]] = []
    seen = 0
    for row_index, row in _iter_jsonl(path, max_source_rows=max_source_rows):
        seen += 1
        item = (row_index, row)
        if len(reservoir) < sample_count:
            reservoir.append(item)
            continue
        replace_idx = rng.randrange(seen)
        if replace_idx < sample_count:
            reservoir[replace_idx] = item
    rng.shuffle(reservoir)
    return reservoir, seen


def _sequential_rows(
    path: Path,
    *,
    sample_count: int,
    max_source_rows: int | None,
) -> tuple[list[tuple[int, dict[str, Any]]], int]:
    rows: list[tuple[int, dict[str, Any]]] = []
    seen = 0
    for row_index, row in _iter_jsonl(path, max_source_rows=max_source_rows):
        seen += 1
        if len(rows) < sample_count:
            rows.append((row_index, row))
    return rows, seen


def _load_tokenizer(args: argparse.Namespace) -> Any:
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=not args.allow_remote_model_files,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Tokenizer has no pad/eos/unk token")
    return tokenizer


def _prepare_examples(  # noqa: PLR0912
    args: argparse.Namespace, tokenizer: Any
) -> tuple[list[PreparedExample], dict[str, Any]]:
    sample_count = max(
        int(args.train_items),
        math.ceil(int(args.train_items) * float(args.oversample_ratio)) + int(args.oversample_extra),
    )
    if args.sample_mode == "sequential":
        candidate_rows, source_rows_seen = _sequential_rows(
            args.dataset,
            sample_count=sample_count,
            max_source_rows=args.max_source_rows,
        )
    else:
        candidate_rows, source_rows_seen = _reservoir_rows(
            args.dataset,
            sample_count=sample_count,
            seed=args.seed,
            max_source_rows=args.max_source_rows,
        )

    examples: list[PreparedExample] = []
    selected_indices = {row_index for row_index, _ in candidate_rows}
    rejected = {"missing_fields": 0, "over_length_or_no_labels": 0}
    tokenized_candidates = 0

    for row_index, row in candidate_rows:
        tokenized_candidates += 1
        example = _encode_row(
            tokenizer=tokenizer,
            row_index=row_index,
            row=row,
            max_length=args.max_length,
            max_train_tokens=args.max_train_tokens,
        )
        if example is None:
            if not isinstance(row.get("prompt"), str) or not isinstance(
                row.get("correct_answer", row.get("answer")), str
            ):
                rejected["missing_fields"] += 1
            else:
                rejected["over_length_or_no_labels"] += 1
            continue
        examples.append(example)
        if len(examples) >= args.train_items:
            break

    if len(examples) < args.train_items:
        for row_index, row in _iter_jsonl(args.dataset, max_source_rows=args.max_source_rows):
            if row_index in selected_indices:
                continue
            tokenized_candidates += 1
            example = _encode_row(
                tokenizer=tokenizer,
                row_index=row_index,
                row=row,
                max_length=args.max_length,
                max_train_tokens=args.max_train_tokens,
            )
            if example is None:
                rejected["over_length_or_no_labels"] += 1
                continue
            examples.append(example)
            if len(examples) >= args.train_items:
                break

    if len(examples) < args.train_items:
        raise RuntimeError(
            f"Only prepared {len(examples)} fitting rows, but --train-items={args.train_items} was requested."
        )

    if args.longest_first:
        examples.sort(key=lambda item: item.token_count, reverse=True)
    elif args.sample_mode == "reservoir":
        random.Random(args.seed + 1009).shuffle(examples)

    token_counts = [item.token_count for item in examples]
    label_counts = [item.label_count for item in examples]
    stats = {
        "source_rows_seen": source_rows_seen,
        "candidate_rows": len(candidate_rows),
        "tokenized_candidates": tokenized_candidates,
        "rows_used": len(examples),
        "max_train_tokens": int(args.max_train_tokens or args.max_length),
        "row_indices_min": min(item.row_index for item in examples),
        "row_indices_max": max(item.row_index for item in examples),
        "row_indices": sorted(item.row_index for item in examples),
        "rejected": rejected,
        "token_count_min": min(token_counts),
        "token_count_max": max(token_counts),
        "token_count_mean": sum(token_counts) / len(token_counts),
        "label_count_mean": sum(label_counts) / len(label_counts),
        "sample_task_ids": [item.task_id for item in examples[:5]],
    }
    return examples, stats


def _collate(batch: list[PreparedExample], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(int(item.input_ids.numel()) for item in batch)
    input_ids: list[torch.Tensor] = []
    attention_mask: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for item in batch:
        pad_len = max_len - int(item.input_ids.numel())
        input_ids.append(torch.nn.functional.pad(item.input_ids, (0, pad_len), value=pad_token_id))
        attention_mask.append(torch.nn.functional.pad(item.attention_mask, (0, pad_len), value=0))
        labels.append(torch.nn.functional.pad(item.labels, (0, pad_len), value=-100))
    return {
        "input_ids": torch.stack(input_ids, dim=0),
        "attention_mask": torch.stack(attention_mask, dim=0),
        "labels": torch.stack(labels, dim=0),
    }


def _to_device(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.to("cuda", non_blocking=True) for key, value in batch.items()}


def _selective_assistant_loss(model: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    labels = batch.pop("labels")
    if int(labels.shape[0]) != 1:
        raise RuntimeError("selective loss mode currently requires --batch-size 1")
    label_positions = torch.nonzero(labels[0] != -100, as_tuple=False).flatten()
    label_positions = label_positions[label_positions > 0]
    if int(label_positions.numel()) <= 0:
        raise RuntimeError("No assistant label positions found in batch")
    logit_positions = label_positions - 1
    targets = labels[0, label_positions].contiguous()
    outputs = model(**batch, labels=None, logits_to_keep=logit_positions)
    logits = outputs.logits[0]
    return torch.nn.functional.cross_entropy(logits.float(), targets, reduction="mean")


def _cleanup_model(model: Any | None) -> None:
    with suppress(Exception):
        del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def train(args: argparse.Namespace) -> dict[str, Any]:  # noqa: PLR0912, PLR0915
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.initial_adapter_path is not None and not args.initial_adapter_path.is_dir():
        raise FileNotFoundError(f"--initial-adapter-path does not exist: {args.initial_adapter_path}")

    tokenizer = _load_tokenizer(args)
    examples, data_stats = _prepare_examples(args, tokenizer)
    if args.dry_run:
        summary = {
            "status": "dry_run",
            "dataset": str(args.dataset),
            "model_path": str(args.model_path),
            "output_dir": str(args.output_dir),
            "settings": vars(args),
            "data": data_stats,
        }
        (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary

    if args.trainer == "unsloth":
        if FastLanguageModel is None:
            raise RuntimeError("--trainer=unsloth requires the unsloth package")
        return _train_with_unsloth_trainer(
            args=args,
            examples=examples,
            data_stats=data_stats,
            started=started,
        )

    model = None
    try:
        if args.model_backend == "unsloth":
            if FastLanguageModel is None:
                raise RuntimeError("--model-backend=unsloth requires the unsloth package")
            model, _ = FastLanguageModel.from_pretrained(
                model_name=str(args.model_path),
                max_seq_length=args.max_length,
                dtype=None,
                load_in_4bit=True,
                trust_remote_code=True,
                local_files_only=not args.allow_remote_model_files,
                use_gradient_checkpointing="unsloth",
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                target_modules=_target_modules(),
                use_gradient_checkpointing="unsloth",
                max_seq_length=args.max_length,
                use_rslora=True,
            )
        else:
            from peft import LoraConfig, get_peft_model

            model = AutoModelForCausalLM.from_pretrained(
                str(args.model_path),
                dtype=torch.bfloat16,
                device_map={"": 0},
                trust_remote_code=True,
                local_files_only=not args.allow_remote_model_files,
                attn_implementation="eager",
            )
            model.config.use_cache = False
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
            model = get_peft_model(
                model,
                LoraConfig(
                    r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=args.lora_dropout,
                    bias="none",
                    target_modules=_target_modules(),
                    task_type="CAUSAL_LM",
                    use_rslora=True,
                ),
            )
        if args.initial_adapter_path is not None:
            _load_initial_adapter_weights(model, args.initial_adapter_path)
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        model.train()

        trainable, total = _count_parameters(model)
        loader = DataLoader(
            examples,
            batch_size=args.batch_size,
            shuffle=args.shuffle,
            collate_fn=lambda batch: _collate(batch, int(tokenizer.pad_token_id)),
            drop_last=False,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        total_batches = len(loader)
        optimizer_steps = math.ceil(total_batches / max(1, args.gradient_accumulation_steps))
        warmup_steps = int(args.warmup_steps)
        if warmup_steps <= 0 and args.warmup_ratio > 0:
            warmup_steps = math.ceil(optimizer_steps * args.warmup_ratio)
        scheduler = get_scheduler(
            args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=optimizer_steps,
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        loss_trace: list[dict[str, int | float]] = []
        optimizer.zero_grad(set_to_none=True)
        item_count = 0
        token_count = 0
        optimizer_step = 0
        last_loss = None
        loop_started = time.perf_counter()

        for batch_idx, batch in enumerate(loader, start=1):
            batch_items = int(batch["input_ids"].shape[0])
            batch_tokens = int(batch["attention_mask"].sum().item())
            batch = _to_device(batch)
            if args.loss_mode == "selective":
                raw_loss = _selective_assistant_loss(model, batch)
            else:
                outputs = model(**batch)
                raw_loss = outputs.loss
            _assert_finite_loss(raw_loss, item_count=item_count + batch_items)
            loss = raw_loss / max(1, args.gradient_accumulation_steps)
            loss.backward()

            item_count += batch_items
            token_count += batch_tokens
            last_loss = float(raw_loss.detach().float().cpu().item())
            loss_trace.append(
                {
                    "batch": batch_idx,
                    "items": item_count,
                    "optimizer_step": optimizer_step,
                    "loss": last_loss,
                    "tokens": batch_tokens,
                }
            )

            should_step = batch_idx % args.gradient_accumulation_steps == 0 or batch_idx == total_batches
            if should_step:
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        args.max_grad_norm,
                        error_if_nonfinite=True,
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                if args.finite_check_every_steps and optimizer_step % args.finite_check_every_steps == 0:
                    _assert_finite_trainable_weights(model, context=f"after optimizer_step={optimizer_step}")

            if args.log_every_items and (
                item_count == batch_items
                or item_count >= args.train_items
                or item_count % args.log_every_items < batch_items
            ):
                elapsed = time.perf_counter() - loop_started
                toks_per_sec = token_count / elapsed if elapsed > 0 else 0.0
                peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
                print(
                    "[train] "
                    f"items={item_count}/{args.train_items} opt_steps={optimizer_step}/{optimizer_steps} "
                    f"loss={last_loss:.4f} lr={scheduler.get_last_lr()[0]:.3g} "
                    f"tokens/s={toks_per_sec:.1f} peak_mb={peak_memory:.1f}",
                    flush=True,
                )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - loop_started
        total_seconds = time.perf_counter() - started
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None

        _assert_finite_trainable_weights(model, context=f"before saving {args.output_dir}")
        model.save_pretrained(str(args.output_dir))
        tokenizer.save_pretrained(str(args.output_dir))

        losses = [float(item["loss"]) for item in loss_trace]
        summary = {
            "status": "success",
            "dataset": str(args.dataset),
            "model_path": str(args.model_path),
            "output_dir": str(args.output_dir),
            "settings": vars(args),
            "data": data_stats,
            "gpu_name": _gpu_name(),
            "trainable_parameters": trainable,
            "total_parameters": total,
            "items_trained": item_count,
            "batches": total_batches,
            "optimizer_steps": optimizer_step,
            "warmup_steps": warmup_steps,
            "tokens_trained": token_count,
            "train_seconds": train_seconds,
            "total_seconds": total_seconds,
            "tokens_per_second": token_count / train_seconds if train_seconds > 0 else None,
            "items_per_second": item_count / train_seconds if train_seconds > 0 else None,
            "peak_memory_mb": peak_memory_mb,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "mean_loss_last_25": sum(losses[-25:]) / min(len(losses), 25) if losses else None,
            "loss_trace_tail": loss_trace[-100:],
        }
        (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        print(f"[train] saved adapter: {args.output_dir}", flush=True)
        print(f"[train] summary: {args.output_dir / 'training_summary.json'}", flush=True)
        return summary
    finally:
        _cleanup_model(model)


def _train_with_unsloth_trainer(
    *,
    args: argparse.Namespace,
    examples: list[PreparedExample],
    data_stats: dict[str, Any],
    started: float,
) -> dict[str, Any]:
    from datasets import Dataset
    from src.modules.nvarc_notebook_runner import (
        _build_causal_notebook_loss_trainer_class,
        _configure_arc_solver_token_ids,
        _import_external_modules,
        _load_causal_notebook_model,
    )

    arc_loader, arc_solver, _ = _import_external_modules()
    del arc_loader

    target_modules = _target_modules()
    peft_params = dict(
        r=args.lora_r,
        target_modules=target_modules,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        temporary_location=str(args.unsloth_temp),
        use_rslora=True,
        loftq_config=None,
    )
    train_args = dict(
        per_device_eval_batch_size=1,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=1,
        max_steps=int(args.max_steps or -1),
        warmup_steps=int(args.warmup_steps),
        warmup_ratio=float(args.warmup_ratio),
        max_grad_norm=float(args.max_grad_norm),
        learning_rate=float(args.learning_rate),
        optim=str(args.optimizer),
        weight_decay=float(args.weight_decay),
        lr_scheduler_type=str(args.lr_scheduler_type),
        seed=int(args.seed),
        report_to="none",
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="steps" if args.log_every_items else "no",
        logging_steps=max(1, int(args.log_every_items or 1)),
        fp16=False,
        bf16=False,
        fsdp="",
        ddp_find_unused_parameters=False,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
    )

    model = None
    try:
        model, tokenizer = _load_causal_notebook_model(
            arc_solver=arc_solver,
            model_path=str(args.model_path),
            max_seq_length=args.max_length,
            load_in_4bit=True,
            use_gradient_checkpointing=True,
            peft_params=peft_params,
            adapter_path=args.initial_adapter_path,
        )
        _configure_arc_solver_token_ids(arc_solver, tokenizer)
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        model = arc_solver.FastLanguageModel.for_training(model)

        trainable, total = _count_parameters(model)
        train_dataset = Dataset.from_list([{"text": item.text} for item in examples])
        collator = arc_solver.QwenDataCollatorForCompletionOnlyLM(tokenizer=tokenizer, mlm=False)
        trainer_cls = _build_causal_notebook_loss_trainer_class(
            arc_solver.UnslothFixedTrainer,
            training_settings={"loss_mode": args.loss_mode},
            tokenizer=tokenizer,
        )
        trainer = trainer_cls(
            model=model,
            tokenizer=tokenizer,
            data_collator=collator,
            train_dataset=train_dataset,
            dataset_text_field="text",
            max_seq_length=args.max_length,
            args=arc_solver.UnslothTrainingArguments(**train_args),
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        loop_started = time.perf_counter()
        train_stats = trainer.train()
        model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
        del trainer
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - loop_started
        total_seconds = time.perf_counter() - started
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None

        _assert_finite_trainable_weights(model, context=f"before saving {args.output_dir}")
        model.save_pretrained(str(args.output_dir))
        tokenizer.save_pretrained(str(args.output_dir))

        metrics = getattr(train_stats, "metrics", None) or {}
        training_loss = getattr(train_stats, "training_loss", None)
        if training_loss is None and isinstance(metrics, dict):
            training_loss = metrics.get("train_loss")
        optimizer_step = int(getattr(train_stats, "global_step", 0) or metrics.get("global_step", 0) or 0)
        trained_examples = min(
            len(examples),
            optimizer_step
            * max(1, args.batch_size)
            * max(1, args.gradient_accumulation_steps),
        )
        if trained_examples <= 0:
            trained_examples = len(examples)
        token_count = sum(item.token_count for item in examples[:trained_examples])

        summary = {
            "status": "success",
            "trainer": "unsloth",
            "dataset": str(args.dataset),
            "model_path": str(args.model_path),
            "output_dir": str(args.output_dir),
            "settings": vars(args),
            "data": data_stats,
            "gpu_name": _gpu_name(),
            "trainable_parameters": trainable,
            "total_parameters": total,
            "items_trained": trained_examples,
            "batches": len(examples),
            "optimizer_steps": optimizer_step,
            "warmup_steps": int(args.warmup_steps),
            "tokens_trained": token_count,
            "train_seconds": train_seconds,
            "total_seconds": total_seconds,
            "tokens_per_second": token_count / train_seconds if train_seconds > 0 else None,
            "items_per_second": trained_examples / train_seconds if train_seconds > 0 else None,
            "peak_memory_mb": peak_memory_mb,
            "initial_loss": None,
            "final_loss": training_loss,
            "mean_loss_last_25": training_loss,
            "trainer_metrics": metrics,
            "loss_trace_tail": [],
        }
        (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        print(f"[train] saved adapter: {args.output_dir}", flush=True)
        print(f"[train] summary: {args.output_dir / 'training_summary.json'}", flush=True)
        return summary
    finally:
        _cleanup_model(model)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-items", type=int, default=10_000)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-train-tokens", type=int, default=None)
    parser.add_argument("--sample-mode", choices=["reservoir", "sequential"], default="reservoir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oversample-ratio", type=float, default=1.05)
    parser.add_argument("--oversample-extra", type=int, default=512)
    parser.add_argument("--max-source-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--optimizer", type=str, default="adamw_torch")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-scheduler-type", type=str, default="cosine")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--initial-adapter-path", type=Path, default=None)
    parser.add_argument("--log-every-items", type=int, default=50)
    parser.add_argument("--finite-check-every-steps", type=int, default=100)
    parser.add_argument("--trainer", choices=["manual", "unsloth"], default="manual")
    parser.add_argument("--model-backend", choices=["unsloth", "transformers"], default="unsloth")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--loss-mode", choices=["selective", "model"], default="selective")
    parser.add_argument("--unsloth-temp", type=Path, default=Path("/tmp/unsloth_offload"))
    parser.add_argument("--longest-first", action="store_true")
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-remote-model-files", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train(args)
    print(json.dumps({k: v for k, v in summary.items() if k != "loss_trace_tail"}, indent=2, default=str))


if __name__ == "__main__":
    main()
