#!/usr/bin/env python3
"""Compare Qwen 3.5 LoRA training with NVARC notebook-style ARC prompts."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any


import unsloth  # isort: skip  # Must import before transformers/torch patch targets.
from unsloth import FastLanguageModel  # isort: skip

import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark_qwen35_multimodal_lora_training import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    _count_parameters,
    _gpu_name,
    _kernel_runtime,
    _nvidia_smi_snapshot,
    _read_nvarc_rows,
)
from src.modules.arc_multimodal import (  # noqa: E402
    ArcImageTask,
    grid_to_notebook_text,
    legacy_nvarc_row_to_image_task,
    render_arc_task_two_row_image,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "benchmark_results" / "qwen35_notebook_format_train_eval"
PROMPT_MODES = ("text-only", "image-only", "image-and-text")


@dataclass(frozen=True)
class LengthRecord:
    index: int
    puzzle_name: str
    mode: str
    train_tokens: int | None
    eval_prompt_tokens: int | None
    parse_ok: bool


@dataclass(frozen=True)
class LengthSummary:
    mode: str
    rows_loaded: int
    parse_ok: int
    train_fit: int
    eval_fit: int
    max_train_tokens: int | None
    max_eval_prompt_tokens: int | None
    p50_train_tokens: int | None
    p90_train_tokens: int | None
    p95_train_tokens: int | None
    p99_train_tokens: int | None


@dataclass
class EvalPrediction:
    index: int
    row_index: int
    puzzle_name: str
    parse_ok: bool
    exact_grid_match: bool
    prompt_tokens: int
    raw_prediction: str
    clean_prediction: str
    target_text: str
    predicted_grid: list[list[int]] | None
    target_grid: list[list[int]] | None
    preview_image: str | None


@dataclass
class TrainEvalResult:
    name: str
    status: str
    error: str | None
    model_path: str
    prompt_mode: str
    learning_rate: float
    train_sample_count: int
    eval_sample_count: int
    train_rows_loaded: int
    eval_rows_loaded: int
    train_rows_used: int
    eval_rows_generated: int
    eval_parse_ok: int
    eval_exact_grid_matches: int
    steps: int
    warmup_steps: int
    measured_steps: int
    batch_size: int
    gradient_accumulation_steps: int
    max_length: int
    image_width: int
    image_height: int
    total_seconds: float
    measured_seconds: float
    seconds_per_step: float | None
    tokens_per_second: float | None
    measured_tokens: int
    peak_memory_mb: float | None
    initial_loss: float | None
    final_loss: float | None
    mean_loss_first_10: float | None
    mean_loss_last_10: float | None
    trainable_parameters: int | None
    total_parameters: int | None
    gpu_name: str | None
    eval_predictions: list[EvalPrediction]
    loss_trace: list[dict[str, int | float]]


def _split_rows(
    rows: list[dict[str, str]],
    *,
    train_count: int,
    eval_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    indexed_rows = [dict(row, row_index=idx) for idx, row in enumerate(rows)]
    random.Random(seed + 17).shuffle(indexed_rows)
    eval_rows = indexed_rows[:eval_count]
    train_rows = indexed_rows[eval_count : eval_count + train_count]
    return train_rows, eval_rows


def _target_modules() -> list[str]:
    return [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


def _notebook_train_text(task: ArcImageTask) -> str:
    text = ""
    for input_grid, output_grid in zip(task.train_inputs, task.train_outputs, strict=True):
        grid_input = grid_to_notebook_text(input_grid)
        grid_output = grid_to_notebook_text(output_grid)
        text += f"<|im_start|>user\n{grid_input}<|im_end|><|im_start|>assistant\n{grid_output}<|im_end|>"
    return text


def _notebook_query_text(task: ArcImageTask) -> str:
    grid_input = grid_to_notebook_text(task.test_inputs[0])
    return f"<|im_start|>user\n{grid_input}<|im_end|><|im_start|>assistant\n"


def _notebook_reply_text(task: ArcImageTask) -> str:
    if task.target_output is None:
        raise ValueError("Task has no target output")
    return f"{grid_to_notebook_text(task.target_output)}<|im_end|>"


def _build_texts(task: ArcImageTask, mode: str) -> tuple[str, str]:
    if mode == "text-only":
        prompt_text = _notebook_train_text(task) + _notebook_query_text(task)
    elif mode == "image-only":
        prompt_text = (
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>\n"
            "Return only the missing ARC output grid as rows of digits."
            "<|im_end|><|im_start|>assistant\n"
        )
    elif mode == "image-and-text":
        prompt_text = (
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>\n"
            "Use the rendered ARC task as visual context."
            "<|im_end|>"
            f"{_notebook_train_text(task)}{_notebook_query_text(task)}"
        )
    else:
        raise ValueError(f"Unsupported prompt mode: {mode}")
    reply_text = _notebook_reply_text(task)
    return prompt_text, prompt_text + reply_text


def _render_image(task: ArcImageTask, args: argparse.Namespace) -> Any:
    return render_arc_task_two_row_image(
        task,
        width=args.image_width,
        height=args.image_height,
        max_train_pairs=args.max_train_pairs,
        gridlines=not args.no_gridlines,
    )


def _assistant_span_labels(input_ids: torch.Tensor, tokenizer: Any) -> torch.Tensor:
    labels = torch.full_like(input_ids, -100)
    ids = [int(token_id) for token_id in input_ids.tolist()]
    assistant_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if not assistant_prefix or not im_end:
        return labels

    pos = 0
    while pos <= len(ids) - len(assistant_prefix):
        if ids[pos : pos + len(assistant_prefix)] != assistant_prefix:
            pos += 1
            continue
        label_start = pos + len(assistant_prefix)
        label_end = len(ids)
        scan = label_start
        while scan <= len(ids) - len(im_end):
            if ids[scan : scan + len(im_end)] == im_end:
                label_end = scan + len(im_end)
                break
            scan += 1
        labels[label_start:label_end] = input_ids[label_start:label_end]
        pos = label_end
    return labels


def _encode_row(
    *,
    processor: Any,
    tokenizer: Any,
    row: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
    include_labels: bool,
) -> dict[str, torch.Tensor] | None:
    task = legacy_nvarc_row_to_image_task(row["prompt"], row["answer"])
    if task is None or task.target_output is None:
        return None
    prompt_text, full_text = _build_texts(task, mode)
    text = full_text if include_labels else prompt_text
    if mode == "text-only":
        encoded = tokenizer(text, padding=False, return_tensors="pt", add_special_tokens=True)
    else:
        image = _render_image(task, args)
        encoded = processor(text=[text], images=[image], padding=False, return_tensors="pt")

    input_ids = encoded["input_ids"][0]
    if int(input_ids.numel()) > args.max_length:
        return None
    item: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": encoded["attention_mask"][0],
    }
    if include_labels:
        labels = _assistant_span_labels(input_ids, tokenizer)
        if int((labels != -100).sum().item()) <= 0:
            return None
        item["labels"] = labels
    if mode != "text-only":
        item["pixel_values"] = encoded["pixel_values"]
        item["image_grid_thw"] = encoded["image_grid_thw"]
        if "mm_token_type_ids" in encoded:
            item["mm_token_type_ids"] = encoded["mm_token_type_ids"][0]
    return item


def _sequence_length(
    *,
    processor: Any,
    tokenizer: Any,
    row: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
    include_reply: bool,
) -> int | None:
    task = legacy_nvarc_row_to_image_task(row["prompt"], row["answer"])
    if task is None or task.target_output is None:
        return None
    prompt_text, full_text = _build_texts(task, mode)
    text = full_text if include_reply else prompt_text
    if mode == "text-only":
        encoded = tokenizer(text, padding=False, return_tensors="pt", add_special_tokens=True)
    else:
        encoded = processor(text=[text], images=[_render_image(task, args)], padding=False, return_tensors="pt")
    return int(encoded["input_ids"].shape[-1])


def _tokenize_rows(
    *,
    processor: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    mode: str,
    args: argparse.Namespace,
    preview_dir: Path | None = None,
) -> list[dict[str, torch.Tensor]]:
    tokenized: list[dict[str, torch.Tensor]] = []
    preview_written = 0
    for row in rows:
        item = _encode_row(
            processor=processor,
            tokenizer=tokenizer,
            row=row,
            mode=mode,
            args=args,
            include_labels=True,
        )
        if item is None:
            continue
        if mode != "text-only" and preview_dir is not None and preview_written < args.preview_count:
            task = legacy_nvarc_row_to_image_task(row["prompt"], row["answer"])
            if task is not None:
                name = row.get("puzzle_name") or f"sample_{preview_written + 1}"
                safe_name = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in name)
                _render_image(task, args).save(preview_dir / f"{preview_written + 1:02d}_{safe_name}.png")
                preview_written += 1
        tokenized.append(item)
    return tokenized


def _collate(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(int(item["input_ids"].numel()) for item in batch)
    out: dict[str, list[torch.Tensor]] = {"input_ids": [], "attention_mask": [], "labels": []}
    has_mm_token_type = all("mm_token_type_ids" in item for item in batch)
    has_images = all("pixel_values" in item and "image_grid_thw" in item for item in batch)
    if has_mm_token_type:
        out["mm_token_type_ids"] = []
    pixel_values: list[torch.Tensor] = []
    image_grid_thw: list[torch.Tensor] = []
    for item in batch:
        pad_len = max_len - int(item["input_ids"].numel())
        out["input_ids"].append(torch.nn.functional.pad(item["input_ids"], (0, pad_len), value=pad_token_id))
        out["attention_mask"].append(torch.nn.functional.pad(item["attention_mask"], (0, pad_len), value=0))
        out["labels"].append(torch.nn.functional.pad(item["labels"], (0, pad_len), value=-100))
        if has_mm_token_type:
            out["mm_token_type_ids"].append(torch.nn.functional.pad(item["mm_token_type_ids"], (0, pad_len), value=0))
        if has_images:
            pixel_values.append(item["pixel_values"])
            image_grid_thw.append(item["image_grid_thw"])

    collated = {key: torch.stack(value, dim=0) for key, value in out.items()}
    if has_images:
        collated["pixel_values"] = torch.cat(pixel_values, dim=0)
        collated["image_grid_thw"] = torch.cat(image_grid_thw, dim=0)
    return collated


def _to_device(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    moved: dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if key == "pixel_values":
            moved[key] = value.to("cuda", dtype=torch.bfloat16, non_blocking=True)
        else:
            moved[key] = value.to("cuda", non_blocking=True)
    return moved


def _parse_notebook_grid_text(text: str) -> list[list[int]] | None:
    clean = str(text)
    for marker in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
        if marker in clean:
            clean = clean.split(marker, 1)[0]
    rows: list[list[int]] = []
    for line in clean.strip().splitlines():
        digits = [int(ch) for ch in line if ch.isdigit()]
        if digits:
            rows.append(digits)
        elif rows:
            break
    if not rows:
        return None
    width = len(rows[0])
    if not 0 < len(rows) <= 30 or not 0 < width <= 30:
        return None
    if any(len(row) != width for row in rows):
        return None
    return rows


def _clean_prediction(text: str) -> str:
    clean = str(text)
    for marker in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
        if marker in clean:
            clean = clean.split(marker, 1)[0]
    return clean.strip()


def _generation_eos_token_ids(tokenizer: Any) -> int | list[int] | None:
    token_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        token_ids.append(int(tokenizer.eos_token_id))
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0:
        token_ids.append(im_end_id)
    else:
        encoded = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        token_ids.extend(int(token_id) for token_id in encoded)
    token_ids = list(dict.fromkeys(token_ids))
    if not token_ids:
        return None
    return token_ids[0] if len(token_ids) == 1 else token_ids


def _cleanup_model(model: Any | None) -> None:
    with suppress(Exception):
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _generate_eval_predictions(
    *,
    model: Any,
    processor: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    mode: str,
    args: argparse.Namespace,
    eval_dir: Path,
) -> list[EvalPrediction]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    with suppress(Exception):
        model = FastLanguageModel.for_inference(model)
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        with suppress(Exception):
            model.config.use_cache = True

    predictions: list[EvalPrediction] = []
    rows_to_generate = eval_rows[: args.eval_limit] if args.eval_limit is not None else eval_rows
    for idx, row in enumerate(rows_to_generate, start=1):
        task = legacy_nvarc_row_to_image_task(row["prompt"], row["answer"])
        if task is None or task.target_output is None:
            continue
        prompt_text, _full_text = _build_texts(task, mode)
        preview_path = Path()
        if mode != "text-only":
            raw_name = row.get("puzzle_name") or f"eval_{idx}"
            safe_name = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in raw_name)
            preview_path = eval_dir / f"{idx:02d}_{mode}_{safe_name}.png"
            if idx <= args.eval_preview_count:
                _render_image(task, args).save(preview_path)
            else:
                preview_path = Path()

        if mode == "text-only":
            encoded = tokenizer(prompt_text, padding=False, return_tensors="pt", add_special_tokens=True)
        else:
            encoded = processor(text=[prompt_text], images=[_render_image(task, args)], padding=False, return_tensors="pt")
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        if prompt_tokens > args.max_length:
            continue
        model_inputs = _to_device(dict(encoded))
        with torch.inference_mode():
            generated = model.generate(
                **model_inputs,
                max_new_tokens=args.eval_max_new_tokens,
                do_sample=args.eval_temperature > 0,
                temperature=args.eval_temperature if args.eval_temperature > 0 else None,
                top_p=args.eval_top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=_generation_eos_token_ids(tokenizer),
            )
        new_tokens = generated[0, prompt_tokens:]
        raw_prediction = tokenizer.decode(new_tokens, skip_special_tokens=False)
        clean_prediction = _clean_prediction(raw_prediction)
        predicted_grid = _parse_notebook_grid_text(raw_prediction)
        target_grid = task.target_output
        exact = predicted_grid is not None and predicted_grid == target_grid
        predictions.append(
            EvalPrediction(
                index=idx,
                row_index=int(row.get("row_index", -1)),
                puzzle_name=row.get("puzzle_name") or "",
                parse_ok=predicted_grid is not None,
                exact_grid_match=exact,
                prompt_tokens=prompt_tokens,
                raw_prediction=raw_prediction,
                clean_prediction=clean_prediction,
                target_text=grid_to_notebook_text(target_grid),
                predicted_grid=predicted_grid,
                target_grid=target_grid,
                preview_image=str(preview_path) if preview_path else None,
            )
        )
    return predictions


def _load_processor_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=not args.allow_remote_model_files,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Tokenizer has no pad/eos/unk token")
    return processor, tokenizer


def _train_and_eval_one(  # noqa: PLR0912
    args: argparse.Namespace,
    *,
    mode: str,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    preview_dir: Path,
    eval_dir: Path,
) -> TrainEvalResult:
    started = time.perf_counter()
    model = None
    try:
        model, _loaded_tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_path,
            max_seq_length=args.max_length,
            dtype=None,
            load_in_4bit=True,
            trust_remote_code=args.trust_remote_code,
            local_files_only=not args.allow_remote_model_files,
            use_gradient_checkpointing="unsloth",
        )
        processor, tokenizer = _load_processor_and_tokenizer(args)
        dataset = _tokenize_rows(
            processor=processor,
            tokenizer=tokenizer,
            rows=train_rows,
            mode=mode,
            args=args,
            preview_dir=preview_dir,
        )
        if len(dataset) < max(args.batch_size, 2):
            raise RuntimeError(f"Only {len(dataset)} rows fit max_length={args.max_length} for {mode}")
        if args.longest_first:
            dataset.sort(key=lambda item: int(item["input_ids"].numel()), reverse=True)

        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=_target_modules(),
            use_gradient_checkpointing="unsloth",
            max_seq_length=args.max_length,
        )
        model.config.use_cache = False
        model.train()
        trainable, total = _count_parameters(model)

        def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
            return _collate(batch, int(tokenizer.pad_token_id))

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=not args.longest_first,
            collate_fn=collate,
            drop_last=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        data_iter = iter(loader)
        measured_started: float | None = None
        measured_tokens = 0
        final_loss: float | None = None
        loss_trace: list[dict[str, int | float]] = []
        optimizer.zero_grad(set_to_none=True)

        for step in range(args.steps):
            if step == args.warmup_steps:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                measured_started = time.perf_counter()
                measured_tokens = 0

            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            batch_tokens = int(batch["attention_mask"].sum().item())
            batch = _to_device(batch)
            outputs = model(**batch)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            final_loss = float(outputs.loss.detach().float().cpu().item())
            loss_trace.append({"step": step + 1, "loss": final_loss, "tokens": batch_tokens})
            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step >= args.warmup_steps:
                measured_tokens += batch_tokens
            if args.log_every_steps and (step + 1) % args.log_every_steps == 0:
                print(
                    f"{mode} lr={args.learning_rate:g} step {step + 1}/{args.steps} "
                    f"loss={final_loss:.4f} tokens={batch_tokens}",
                    flush=True,
                )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        measured_seconds = time.perf_counter() - measured_started if measured_started is not None else time.perf_counter() - started
        measured_steps = max(0, args.steps - args.warmup_steps)
        peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None

        eval_predictions = _generate_eval_predictions(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            eval_rows=eval_rows,
            mode=mode,
            args=args,
            eval_dir=eval_dir,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_seconds = time.perf_counter() - started
        loss_values = [float(item["loss"]) for item in loss_trace]
        first_losses = loss_values[:10]
        last_losses = loss_values[-10:]
        return TrainEvalResult(
            name=f"{args.name}_{mode}_lr{args.learning_rate:g}",
            status="success",
            error=None,
            model_path=args.model_path,
            prompt_mode=mode,
            learning_rate=args.learning_rate,
            train_sample_count=args.train_sample_count,
            eval_sample_count=args.eval_sample_count,
            train_rows_loaded=len(train_rows),
            eval_rows_loaded=len(eval_rows),
            train_rows_used=len(dataset),
            eval_rows_generated=len(eval_predictions),
            eval_parse_ok=sum(1 for item in eval_predictions if item.parse_ok),
            eval_exact_grid_matches=sum(1 for item in eval_predictions if item.exact_grid_match),
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            measured_steps=measured_steps,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            image_width=args.image_width,
            image_height=args.image_height,
            total_seconds=total_seconds,
            measured_seconds=measured_seconds,
            seconds_per_step=measured_seconds / measured_steps if measured_steps else None,
            tokens_per_second=measured_tokens / measured_seconds if measured_seconds > 0 else None,
            measured_tokens=measured_tokens,
            peak_memory_mb=peak_memory,
            initial_loss=loss_values[0] if loss_values else None,
            final_loss=final_loss,
            mean_loss_first_10=sum(first_losses) / len(first_losses) if first_losses else None,
            mean_loss_last_10=sum(last_losses) / len(last_losses) if last_losses else None,
            trainable_parameters=trainable,
            total_parameters=total,
            gpu_name=_gpu_name(),
            eval_predictions=eval_predictions,
            loss_trace=loss_trace,
        )
    except Exception as exc:
        return TrainEvalResult(
            name=f"{args.name}_{mode}_lr{args.learning_rate:g}",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            model_path=args.model_path,
            prompt_mode=mode,
            learning_rate=args.learning_rate,
            train_sample_count=args.train_sample_count,
            eval_sample_count=args.eval_sample_count,
            train_rows_loaded=len(train_rows),
            eval_rows_loaded=len(eval_rows),
            train_rows_used=0,
            eval_rows_generated=0,
            eval_parse_ok=0,
            eval_exact_grid_matches=0,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            measured_steps=0,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            image_width=args.image_width,
            image_height=args.image_height,
            total_seconds=time.perf_counter() - started,
            measured_seconds=0.0,
            seconds_per_step=None,
            tokens_per_second=None,
            measured_tokens=0,
            peak_memory_mb=None,
            initial_loss=None,
            final_loss=None,
            mean_loss_first_10=None,
            mean_loss_last_10=None,
            trainable_parameters=None,
            total_parameters=None,
            gpu_name=_gpu_name(),
            eval_predictions=[],
            loss_trace=[],
        )
    finally:
        _cleanup_model(model)


def _percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _measure_lengths(
    *,
    processor: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    modes: Iterable[str],
    args: argparse.Namespace,
) -> tuple[list[LengthRecord], list[LengthSummary]]:
    records: list[LengthRecord] = []
    summaries: list[LengthSummary] = []
    for mode in modes:
        train_lengths: list[int] = []
        eval_lengths: list[int] = []
        parse_ok = 0
        train_fit = 0
        eval_fit = 0
        for row in rows:
            train_tokens = _sequence_length(
                processor=processor,
                tokenizer=tokenizer,
                row=row,
                mode=mode,
                args=args,
                include_reply=True,
            )
            eval_prompt_tokens = _sequence_length(
                processor=processor,
                tokenizer=tokenizer,
                row=row,
                mode=mode,
                args=args,
                include_reply=False,
            )
            ok = train_tokens is not None and eval_prompt_tokens is not None
            if ok:
                parse_ok += 1
                train_lengths.append(int(train_tokens))
                eval_lengths.append(int(eval_prompt_tokens))
                if train_tokens <= args.max_length:
                    train_fit += 1
                if eval_prompt_tokens <= args.max_length:
                    eval_fit += 1
            records.append(
                LengthRecord(
                    index=int(row.get("row_index", -1)),
                    puzzle_name=row.get("puzzle_name") or "",
                    mode=mode,
                    train_tokens=train_tokens,
                    eval_prompt_tokens=eval_prompt_tokens,
                    parse_ok=ok,
                )
            )
        summaries.append(
            LengthSummary(
                mode=mode,
                rows_loaded=len(rows),
                parse_ok=parse_ok,
                train_fit=train_fit,
                eval_fit=eval_fit,
                max_train_tokens=max(train_lengths) if train_lengths else None,
                max_eval_prompt_tokens=max(eval_lengths) if eval_lengths else None,
                p50_train_tokens=_percentile(train_lengths, 0.50),
                p90_train_tokens=_percentile(train_lengths, 0.90),
                p95_train_tokens=_percentile(train_lengths, 0.95),
                p99_train_tokens=_percentile(train_lengths, 0.99),
            )
        )
    return records, summaries


def _common_fit_rows(
    *,
    processor: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    modes: Iterable[str],
    args: argparse.Namespace,
    include_reply: bool,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for row in rows:
        fits = True
        for mode in modes:
            length = _sequence_length(
                processor=processor,
                tokenizer=tokenizer,
                row=row,
                mode=mode,
                args=args,
                include_reply=include_reply,
            )
            if length is None or length > args.max_length:
                fits = False
                break
        if fits:
            kept.append(row)
    return kept


def _write_markdown(
    path: Path,
    *,
    results: list[TrainEvalResult],
    length_summaries: list[LengthSummary],
    args: argparse.Namespace,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Qwen 3.5 Notebook-Format LoRA Comparison",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Dataset: `{args.dataset}`",
        f"Model: `{args.model_path}`",
        f"GPU: `{_gpu_name() or 'unknown'}`",
        f"nvidia-smi: `{_nvidia_smi_snapshot()}`",
        f"Kernels: `{_kernel_runtime()}`",
        "",
        "The text modes use the NVARC notebook chat-turn format: each train pair is a user input grid",
        "followed by an assistant output grid, then the held-out test input grid and assistant target.",
        "The tokenizer is the normal Qwen tokenizer; no single-token-per-number constraint is applied.",
        "",
        "Length summary:",
        "",
        "| Mode | Rows | Train fit | Eval prompt fit | Max train tokens | P95 train tokens | Max eval prompt tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in length_summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    summary.mode,
                    f"{summary.parse_ok}/{summary.rows_loaded}",
                    f"{summary.train_fit}/{summary.rows_loaded}",
                    f"{summary.eval_fit}/{summary.rows_loaded}",
                    str(summary.max_train_tokens or ""),
                    str(summary.p95_train_tokens or ""),
                    str(summary.max_eval_prompt_tokens or ""),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"Common-fit train rows used for comparison: `{len(train_rows)}`",
            f"Common-fit eval rows used for comparison: `{len(eval_rows)}`",
            "",
            "Training/eval results:",
            "",
            "| Mode | LR | Status | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | VRAM MiB | First10 loss | Last10 loss | Final loss |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for result in results:
        parse_rate = result.eval_parse_ok / result.eval_rows_generated if result.eval_rows_generated else 0.0
        exact_rate = result.eval_exact_grid_matches / result.eval_rows_generated if result.eval_rows_generated else 0.0
        lines.append(
            "| "
            + " | ".join(
                [
                    result.prompt_mode,
                    f"{result.learning_rate:g}",
                    result.status if not result.error else f"{result.status}: {result.error}",
                    f"{result.train_rows_used}/{result.train_rows_loaded}",
                    f"{result.eval_rows_generated}/{result.eval_rows_loaded}",
                    f"{result.eval_parse_ok} ({parse_rate:.1%})",
                    f"{result.eval_exact_grid_matches} ({exact_rate:.1%})",
                    f"{result.seconds_per_step:.3f}" if result.seconds_per_step is not None else "",
                    f"{result.tokens_per_second:.1f}" if result.tokens_per_second is not None else "",
                    f"{result.peak_memory_mb:.0f}" if result.peak_memory_mb is not None else "",
                    f"{result.mean_loss_first_10:.4f}" if result.mean_loss_first_10 is not None else "",
                    f"{result.mean_loss_last_10:.4f}" if result.mean_loss_last_10 is not None else "",
                    f"{result.final_loss:.4f}" if result.final_loss is not None else "",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Settings:",
            "",
            f"- steps: `{args.steps}`",
            f"- warmup steps: `{args.warmup_steps}`",
            f"- batch size: `{args.batch_size}`",
            f"- gradient accumulation steps: `{args.gradient_accumulation_steps}`",
            f"- max length: `{args.max_length}`",
            f"- image size: `{args.image_width}x{args.image_height}`",
            f"- requested train/eval samples: `{args.train_sample_count}` / `{args.eval_sample_count}`",
            f"- common fit filtering: `{args.common_fit}`",
            "",
            "Eval samples:",
            "",
        ]
    )
    for result in results:
        lines.extend([f"## {result.prompt_mode}", ""])
        for pred in result.eval_predictions[: args.eval_report_count]:
            lines.extend(
                [
                    f"### Eval {pred.index}: `{pred.puzzle_name or pred.row_index}`",
                    "",
                    f"- parse ok: `{pred.parse_ok}`",
                    f"- exact grid match: `{pred.exact_grid_match}`",
                    f"- prompt tokens: `{pred.prompt_tokens}`",
                    f"- preview image: `{pred.preview_image or ''}`",
                    "",
                    "Prediction:",
                    "",
                    "```text",
                    pred.clean_prediction[:1200],
                    "```",
                    "",
                    "Target:",
                    "",
                    "```text",
                    pred.target_text[:1200],
                    "```",
                    "",
                ]
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--train-sample-count", type=int, default=1024)
    parser.add_argument("--eval-sample-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=None)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--image-width", type=int, default=672)
    parser.add_argument("--image-height", type=int, default=384)
    parser.add_argument("--max-train-pairs", type=int, default=6)
    parser.add_argument("--no-gridlines", action="store_true")
    parser.add_argument("--preview-count", type=int, default=3)
    parser.add_argument("--eval-preview-count", type=int, default=8)
    parser.add_argument("--eval-report-count", type=int, default=8)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--eval-max-new-tokens", type=int, default=512)
    parser.add_argument("--eval-temperature", type=float, default=0.0)
    parser.add_argument("--eval-top-p", type=float, default=1.0)
    parser.add_argument("--modes", nargs="+", choices=PROMPT_MODES, default=list(PROMPT_MODES))
    parser.add_argument("--common-fit", action="store_true")
    parser.add_argument("--length-only", action="store_true")
    parser.add_argument("--longest-first", action="store_true")
    parser.add_argument("--log-every-steps", type=int, default=0)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--allow-remote-model-files", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--name", default="qwen35_notebook_format")
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.steps <= args.warmup_steps and not args.length_only:
        raise ValueError("--steps must be greater than --warmup-steps")

    total_rows = args.train_sample_count + args.eval_sample_count
    rows = _read_nvarc_rows(Path(args.dataset), sample_count=total_rows, seed=args.seed)
    train_rows, eval_rows = _split_rows(
        rows,
        train_count=args.train_sample_count,
        eval_count=args.eval_sample_count,
        seed=args.seed,
    )
    all_rows = [*train_rows, *eval_rows]
    print(
        f"Loaded {len(rows)} rows: train={len(train_rows)}, eval={len(eval_rows)} from {args.dataset}",
        flush=True,
    )
    print(f"GPU before: {_nvidia_smi_snapshot()}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    processor, tokenizer = _load_processor_and_tokenizer(args)
    length_records, length_summaries = _measure_lengths(
        processor=processor,
        tokenizer=tokenizer,
        rows=all_rows,
        modes=args.modes,
        args=args,
    )
    print("Length summary:", flush=True)
    for summary in length_summaries:
        print(json.dumps(asdict(summary), indent=2), flush=True)

    if args.common_fit:
        train_rows = _common_fit_rows(
            processor=processor,
            tokenizer=tokenizer,
            rows=train_rows,
            modes=args.modes,
            args=args,
            include_reply=True,
        )
        eval_rows = _common_fit_rows(
            processor=processor,
            tokenizer=tokenizer,
            rows=eval_rows,
            modes=args.modes,
            args=args,
            include_reply=False,
        )
        print(f"Common-fit rows: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)

    if args.length_only:
        json_path = output_dir / f"qwen35_notebook_format_lengths_{run_id}.json"
        json_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "generated": datetime.now().isoformat(timespec="seconds"),
                    "settings": vars(args),
                    "length_summaries": [asdict(item) for item in length_summaries],
                    "length_records": [asdict(item) for item in length_records],
                    "common_fit_train_rows": len(train_rows),
                    "common_fit_eval_rows": len(eval_rows),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote {json_path}")
        return

    results: list[TrainEvalResult] = []
    learning_rates = args.learning_rates if args.learning_rates else [args.learning_rate]
    for learning_rate in learning_rates:
        run_args = argparse.Namespace(**{**vars(args), "learning_rate": learning_rate})
        for mode in args.modes:
            print(f"\nStarting mode {mode} lr={learning_rate:g}", flush=True)
            lr_label = f"lr{learning_rate:g}".replace(".", "p").replace("-", "m")
            preview_dir = output_dir / f"train_previews_{run_id}_{mode}_{lr_label}"
            eval_dir = output_dir / f"eval_previews_{run_id}_{mode}_{lr_label}"
            preview_dir.mkdir(parents=True, exist_ok=True)
            eval_dir.mkdir(parents=True, exist_ok=True)
            result = _train_and_eval_one(
                run_args,
                mode=mode,
                train_rows=train_rows,
                eval_rows=eval_rows,
                preview_dir=preview_dir,
                eval_dir=eval_dir,
            )
            results.append(result)
            compact = {
                "mode": mode,
                "learning_rate": result.learning_rate,
                "status": result.status,
                "error": result.error,
                "train_rows_used": result.train_rows_used,
                "train_rows_loaded": result.train_rows_loaded,
                "eval_rows_generated": result.eval_rows_generated,
                "eval_rows_loaded": result.eval_rows_loaded,
                "eval_parse_ok": result.eval_parse_ok,
                "eval_exact_grid_matches": result.eval_exact_grid_matches,
                "seconds_per_step": result.seconds_per_step,
                "tokens_per_second": result.tokens_per_second,
                "peak_memory_mb": result.peak_memory_mb,
                "mean_loss_last_10": result.mean_loss_last_10,
                "final_loss": result.final_loss,
            }
            print(json.dumps(compact, indent=2), flush=True)

    payload = {
        "run_id": run_id,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "runtime": {
            "torch": torch.__version__,
            "unsloth": getattr(unsloth, "__version__", "unknown"),
            "kernels": _kernel_runtime(),
        },
        "settings": vars(args),
        "length_summaries": [asdict(item) for item in length_summaries],
        "length_records": [asdict(item) for item in length_records],
        "common_fit_train_rows": len(train_rows),
        "common_fit_eval_rows": len(eval_rows),
        "results": [asdict(result) for result in results],
    }
    json_path = output_dir / f"qwen35_notebook_format_train_eval_{run_id}.json"
    md_path = output_dir / f"qwen35_notebook_format_train_eval_{run_id}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(
        md_path,
        results=results,
        length_summaries=length_summaries,
        args=args,
        train_rows=train_rows,
        eval_rows=eval_rows,
    )
    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
