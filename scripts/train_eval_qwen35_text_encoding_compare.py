#!/usr/bin/env python3
"""Compare ARC text encodings for Qwen 3.5 LoRA training and eval."""

from __future__ import annotations

import argparse
from collections.abc import Callable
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
from transformers import AutoTokenizer
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList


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
    parse_legacy_answer_grid,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "benchmark_results" / "qwen35_text_encoding_compare"
VARIANTS = (
    "notebook_qwen",
    "notebook_single",
    "legacy_qwen",
    "legacy_single",
)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    prompt_format: str
    token_mode: str
    label_mode: str


@dataclass(frozen=True)
class LengthSummary:
    variant: str
    rows_loaded: int
    parse_ok: int
    train_fit: int
    eval_fit: int
    max_train_tokens: int | None
    max_eval_prompt_tokens: int | None
    p50_train_tokens: int | None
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


@dataclass
class EncodingCompareResult:
    name: str
    status: str
    error: str | None
    variant: str
    prompt_format: str
    token_mode: str
    label_mode: str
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


class AllowedTokenLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids: list[int]) -> None:
        self.allowed_token_ids = sorted(set(int(token_id) for token_id in allowed_token_ids))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        masked = torch.full_like(scores, -torch.inf)
        masked[:, self.allowed_token_ids] = scores[:, self.allowed_token_ids]
        return masked


class SingleDigitCodec:
    """Qwen tokenizer wrapper that forces each ARC digit character to one token."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.digit_ids = {str(i): self._single_id(str(i)) for i in range(10)}
        self.newline_id = self._single_id("\n")
        self.space_id = self._single_id(" ")
        self.dot_id = self._single_id(".")
        self.eos_token_id = int(tokenizer.eos_token_id)

    def _single_id(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"Expected one token for {text!r}, got {ids}")
        return int(ids[0])

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        output: list[int] = []
        chunk: list[str] = []

        def flush_chunk() -> None:
            if not chunk:
                return
            output.extend(int(token_id) for token_id in self.tokenizer.encode("".join(chunk), add_special_tokens=False))
            chunk.clear()

        for char in str(text):
            if char.isdigit():
                flush_chunk()
                output.append(self.digit_ids[char])
            else:
                chunk.append(char)
        flush_chunk()
        if add_special_tokens:
            builder = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
            if callable(builder):
                return list(builder(output))
        return output

    def __call__(
        self,
        text: str,
        *,
        padding: bool = False,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        if padding:
            raise NotImplementedError("SingleDigitCodec does not implement padding")
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        attention = [1] * len(ids)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([attention], dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": attention}

    def decode(self, token_ids: Any, *, skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def allowed_ids(self, prompt_format: str) -> list[int]:
        ids = list(self.digit_ids.values())
        if prompt_format == "notebook":
            ids.extend([self.newline_id, self.eos_token_id])
        elif prompt_format == "legacy":
            ids.extend([self.space_id, self.dot_id, self.newline_id, self.eos_token_id])
        else:
            raise ValueError(f"Unsupported prompt format: {prompt_format}")
        return sorted(set(ids))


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


def _variant_specs(names: list[str]) -> list[VariantSpec]:
    all_specs = {
        "notebook_qwen": VariantSpec("notebook_qwen", "notebook", "qwen", "assistant_spans"),
        "notebook_single": VariantSpec("notebook_single", "notebook", "single", "assistant_spans"),
        "legacy_qwen": VariantSpec("legacy_qwen", "legacy", "qwen", "completion"),
        "legacy_single": VariantSpec("legacy_single", "legacy", "single", "completion"),
    }
    return [all_specs[name] for name in names]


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
        text += (
            f"<|im_start|>user\n{grid_to_notebook_text(input_grid)}"
            f"<|im_end|><|im_start|>assistant\n{grid_to_notebook_text(output_grid)}<|im_end|>"
        )
    return text


def _notebook_query_text(task: ArcImageTask) -> str:
    return f"<|im_start|>user\n{grid_to_notebook_text(task.test_inputs[0])}<|im_end|><|im_start|>assistant\n"


def _notebook_reply_text(task: ArcImageTask) -> str:
    if task.target_output is None:
        raise ValueError("Task has no target output")
    return f"{grid_to_notebook_text(task.target_output)}<|im_end|>"


def _build_text_parts(row: dict[str, Any], spec: VariantSpec) -> tuple[str, str, list[list[int]], str] | None:
    task = legacy_nvarc_row_to_image_task(row["prompt"], row["answer"])
    if task is None or task.target_output is None:
        return None
    if spec.prompt_format == "notebook":
        prompt = _notebook_train_text(task) + _notebook_query_text(task)
        answer = _notebook_reply_text(task)
        target_text = grid_to_notebook_text(task.target_output)
    elif spec.prompt_format == "legacy":
        prompt = row["prompt"]
        answer = row["answer"]
        target_text = row["answer"].strip()
    else:
        raise ValueError(f"Unsupported prompt format: {spec.prompt_format}")
    return prompt, answer, task.target_output, target_text


def _normal_encode(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    return [int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=add_special_tokens)]


def _encode(codec: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    return [int(token_id) for token_id in codec.encode(text, add_special_tokens=add_special_tokens)]


def _assistant_span_labels(input_ids: torch.Tensor, encode_func: Callable[[str], list[int]]) -> torch.Tensor:
    labels = torch.full_like(input_ids, -100)
    ids = [int(token_id) for token_id in input_ids.tolist()]
    assistant_prefix = encode_func("<|im_start|>assistant\n")
    im_end = encode_func("<|im_end|>")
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


def _encode_train_item(
    row: dict[str, Any],
    spec: VariantSpec,
    tokenizer: Any,
    codec: SingleDigitCodec,
    *,
    max_length: int,
) -> dict[str, torch.Tensor] | None:
    parts = _build_text_parts(row, spec)
    if parts is None:
        return None
    prompt, answer, _target_grid, _target_text = parts
    active_codec = codec if spec.token_mode == "single" else tokenizer
    encode_func = lambda text, add_special_tokens=False: _encode(active_codec, text, add_special_tokens=add_special_tokens)

    if spec.label_mode == "assistant_spans":
        input_ids = encode_func(prompt + answer, add_special_tokens=True)
        tensor_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = _assistant_span_labels(tensor_ids, lambda text: encode_func(text, add_special_tokens=False))
    elif spec.label_mode == "completion":
        prompt_ids = encode_func(prompt, add_special_tokens=True)
        answer_ids = encode_func(answer, add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            answer_ids = [*answer_ids, int(tokenizer.eos_token_id)]
        input_ids = [*prompt_ids, *answer_ids]
        labels = torch.tensor([-100] * len(prompt_ids) + answer_ids, dtype=torch.long)
    else:
        raise ValueError(f"Unsupported label mode: {spec.label_mode}")

    if len(input_ids) > max_length or int((labels != -100).sum().item()) <= 0:
        return None
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
        "labels": labels,
    }


def _prompt_length(
    row: dict[str, Any],
    spec: VariantSpec,
    tokenizer: Any,
    codec: SingleDigitCodec,
) -> int | None:
    parts = _build_text_parts(row, spec)
    if parts is None:
        return None
    prompt, _answer, _target_grid, _target_text = parts
    active_codec = codec if spec.token_mode == "single" else tokenizer
    return len(_encode(active_codec, prompt, add_special_tokens=True))


def _train_length(
    row: dict[str, Any],
    spec: VariantSpec,
    tokenizer: Any,
    codec: SingleDigitCodec,
) -> int | None:
    item = _encode_train_item(row, spec, tokenizer, codec, max_length=10**9)
    if item is None:
        return None
    return int(item["input_ids"].numel())


def _tokenize_rows(
    rows: list[dict[str, Any]],
    spec: VariantSpec,
    tokenizer: Any,
    codec: SingleDigitCodec,
    *,
    max_length: int,
) -> list[dict[str, torch.Tensor]]:
    tokenized: list[dict[str, torch.Tensor]] = []
    for row in rows:
        item = _encode_train_item(row, spec, tokenizer, codec, max_length=max_length)
        if item is not None:
            tokenized.append(item)
    return tokenized


def _collate(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(int(item["input_ids"].numel()) for item in batch)
    out: dict[str, list[torch.Tensor]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for item in batch:
        pad_len = max_len - int(item["input_ids"].numel())
        out["input_ids"].append(torch.nn.functional.pad(item["input_ids"], (0, pad_len), value=pad_token_id))
        out["attention_mask"].append(torch.nn.functional.pad(item["attention_mask"], (0, pad_len), value=0))
        out["labels"].append(torch.nn.functional.pad(item["labels"], (0, pad_len), value=-100))
    return {key: torch.stack(value, dim=0) for key, value in out.items()}


def _to_device(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.to("cuda", non_blocking=True) for key, value in batch.items()}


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
    ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0:
        ids.append(im_end_id)
    ids = list(dict.fromkeys(ids))
    if not ids:
        return None
    return ids[0] if len(ids) == 1 else ids


def _generate_eval_predictions(
    *,
    model: Any,
    tokenizer: Any,
    codec: SingleDigitCodec,
    eval_rows: list[dict[str, Any]],
    spec: VariantSpec,
    args: argparse.Namespace,
) -> list[EvalPrediction]:
    with suppress(Exception):
        model = FastLanguageModel.for_inference(model)
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        with suppress(Exception):
            model.config.use_cache = True

    active_codec = codec if spec.token_mode == "single" else tokenizer
    rows_to_generate = eval_rows[: args.eval_limit] if args.eval_limit is not None else eval_rows
    predictions: list[EvalPrediction] = []
    logits_processor = None
    if spec.token_mode == "single":
        logits_processor = LogitsProcessorList([AllowedTokenLogitsProcessor(codec.allowed_ids(spec.prompt_format))])

    for idx, row in enumerate(rows_to_generate, start=1):
        parts = _build_text_parts(row, spec)
        if parts is None:
            continue
        prompt, _answer, target_grid, target_text = parts
        prompt_ids = _encode(active_codec, prompt, add_special_tokens=True)
        if len(prompt_ids) > args.max_length:
            continue
        model_inputs = {
            "input_ids": torch.tensor([prompt_ids], dtype=torch.long).to("cuda", non_blocking=True),
            "attention_mask": torch.ones(1, len(prompt_ids), dtype=torch.long).to("cuda", non_blocking=True),
        }
        with torch.inference_mode():
            generated = model.generate(
                **model_inputs,
                max_new_tokens=args.eval_max_new_tokens,
                do_sample=args.eval_temperature > 0,
                temperature=args.eval_temperature if args.eval_temperature > 0 else None,
                top_p=args.eval_top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=_generation_eos_token_ids(tokenizer),
                logits_processor=logits_processor,
            )
        new_tokens = generated[0, len(prompt_ids):]
        raw_prediction = tokenizer.decode(new_tokens, skip_special_tokens=False)
        clean_prediction = _clean_prediction(raw_prediction)
        if spec.prompt_format == "notebook":
            predicted_grid = _parse_notebook_grid_text(raw_prediction)
        else:
            predicted_grid = parse_legacy_answer_grid(raw_prediction)
        exact = predicted_grid is not None and predicted_grid == target_grid
        predictions.append(
            EvalPrediction(
                index=idx,
                row_index=int(row.get("row_index", -1)),
                puzzle_name=row.get("puzzle_name") or "",
                parse_ok=predicted_grid is not None,
                exact_grid_match=exact,
                prompt_tokens=len(prompt_ids),
                raw_prediction=raw_prediction,
                clean_prediction=clean_prediction,
                target_text=target_text,
                predicted_grid=predicted_grid,
                target_grid=target_grid,
            )
        )
    return predictions


def _cleanup_model(model: Any | None) -> None:
    with suppress(Exception):
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _train_and_eval_one(
    args: argparse.Namespace,
    *,
    spec: VariantSpec,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> EncodingCompareResult:
    started = time.perf_counter()
    model = None
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_path,
            max_seq_length=args.max_length,
            dtype=None,
            load_in_4bit=True,
            trust_remote_code=args.trust_remote_code,
            local_files_only=not args.allow_remote_model_files,
            use_gradient_checkpointing="unsloth",
        )
        if hasattr(tokenizer, "tokenizer"):
            tokenizer = tokenizer.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        if tokenizer.pad_token_id is None:
            raise RuntimeError("Tokenizer has no pad/eos/unk token")
        codec = SingleDigitCodec(tokenizer)

        dataset = _tokenize_rows(train_rows, spec, tokenizer, codec, max_length=args.max_length)
        if len(dataset) < max(args.batch_size, 2):
            raise RuntimeError(f"Only {len(dataset)} rows fit max_length={args.max_length} for {spec.name}")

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

        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True)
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
                    f"{spec.name} step {step + 1}/{args.steps} loss={final_loss:.4f} tokens={batch_tokens}",
                    flush=True,
                )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        measured_seconds = time.perf_counter() - measured_started if measured_started is not None else time.perf_counter() - started
        measured_steps = max(0, args.steps - args.warmup_steps)
        peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None

        eval_predictions = _generate_eval_predictions(
            model=model,
            tokenizer=tokenizer,
            codec=codec,
            eval_rows=eval_rows,
            spec=spec,
            args=args,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_seconds = time.perf_counter() - started
        losses = [float(item["loss"]) for item in loss_trace]
        first_losses = losses[:10]
        last_losses = losses[-10:]
        return EncodingCompareResult(
            name=f"{args.name}_{spec.name}",
            status="success",
            error=None,
            variant=spec.name,
            prompt_format=spec.prompt_format,
            token_mode=spec.token_mode,
            label_mode=spec.label_mode,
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
            total_seconds=total_seconds,
            measured_seconds=measured_seconds,
            seconds_per_step=measured_seconds / measured_steps if measured_steps else None,
            tokens_per_second=measured_tokens / measured_seconds if measured_seconds > 0 else None,
            measured_tokens=measured_tokens,
            peak_memory_mb=peak_memory,
            initial_loss=losses[0] if losses else None,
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
        return EncodingCompareResult(
            name=f"{args.name}_{spec.name}",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            variant=spec.name,
            prompt_format=spec.prompt_format,
            token_mode=spec.token_mode,
            label_mode=spec.label_mode,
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
    rows: list[dict[str, Any]],
    specs: list[VariantSpec],
    tokenizer: Any,
    codec: SingleDigitCodec,
    *,
    max_length: int,
) -> list[LengthSummary]:
    summaries: list[LengthSummary] = []
    for spec in specs:
        train_lengths: list[int] = []
        eval_lengths: list[int] = []
        parse_ok = 0
        train_fit = 0
        eval_fit = 0
        for row in rows:
            train_len = _train_length(row, spec, tokenizer, codec)
            prompt_len = _prompt_length(row, spec, tokenizer, codec)
            ok = train_len is not None and prompt_len is not None
            if not ok:
                continue
            parse_ok += 1
            train_lengths.append(int(train_len))
            eval_lengths.append(int(prompt_len))
            if train_len <= max_length:
                train_fit += 1
            if prompt_len <= max_length:
                eval_fit += 1
        summaries.append(
            LengthSummary(
                variant=spec.name,
                rows_loaded=len(rows),
                parse_ok=parse_ok,
                train_fit=train_fit,
                eval_fit=eval_fit,
                max_train_tokens=max(train_lengths) if train_lengths else None,
                max_eval_prompt_tokens=max(eval_lengths) if eval_lengths else None,
                p50_train_tokens=_percentile(train_lengths, 0.50),
                p95_train_tokens=_percentile(train_lengths, 0.95),
                p99_train_tokens=_percentile(train_lengths, 0.99),
            )
        )
    return summaries


def _common_fit_rows(
    rows: list[dict[str, Any]],
    specs: list[VariantSpec],
    tokenizer: Any,
    codec: SingleDigitCodec,
    *,
    max_length: int,
    include_answer: bool,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for row in rows:
        fits = True
        for spec in specs:
            length = _train_length(row, spec, tokenizer, codec) if include_answer else _prompt_length(row, spec, tokenizer, codec)
            if length is None or length > max_length:
                fits = False
                break
        if fits:
            kept.append(row)
    return kept


def _write_markdown(
    path: Path,
    *,
    args: argparse.Namespace,
    length_summaries: list[LengthSummary],
    results: list[EncodingCompareResult],
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Qwen 3.5 Text Encoding Comparison",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Dataset: `{args.dataset}`",
        f"Model: `{args.model_path}`",
        f"GPU: `{_gpu_name() or 'unknown'}`",
        f"nvidia-smi: `{_nvidia_smi_snapshot()}`",
        f"Kernels: `{_kernel_runtime()}`",
        "",
        "Length summary:",
        "",
        "| Variant | Rows | Train fit | Eval prompt fit | Max train tokens | P95 train tokens | P99 train tokens | Max eval prompt tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in length_summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    item.variant,
                    f"{item.parse_ok}/{item.rows_loaded}",
                    f"{item.train_fit}/{item.rows_loaded}",
                    f"{item.eval_fit}/{item.rows_loaded}",
                    str(item.max_train_tokens or ""),
                    str(item.p95_train_tokens or ""),
                    str(item.p99_train_tokens or ""),
                    str(item.max_eval_prompt_tokens or ""),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"Common-fit train rows: `{len(train_rows)}`",
            f"Common-fit eval rows: `{len(eval_rows)}`",
            "",
            "Results:",
            "",
            "| Variant | Format | Token mode | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | VRAM MiB | First10 loss | Last10 loss | Final loss |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for result in results:
        parse_rate = result.eval_parse_ok / result.eval_rows_generated if result.eval_rows_generated else 0.0
        exact_rate = result.eval_exact_grid_matches / result.eval_rows_generated if result.eval_rows_generated else 0.0
        lines.append(
            "| "
            + " | ".join(
                [
                    result.variant,
                    result.prompt_format,
                    result.token_mode,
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
            f"- learning rate: `{args.learning_rate}`",
            f"- batch size: `{args.batch_size}`",
            f"- gradient accumulation: `{args.gradient_accumulation_steps}`",
            f"- max length: `{args.max_length}`",
            f"- eval max new tokens: `{args.eval_max_new_tokens}`",
            f"- eval limit: `{args.eval_limit}`",
            "",
            "Eval samples:",
            "",
        ]
    )
    for result in results:
        lines.extend([f"## {result.variant}", ""])
        for pred in result.eval_predictions[: args.eval_report_count]:
            lines.extend(
                [
                    f"### Eval {pred.index}: `{pred.puzzle_name or pred.row_index}`",
                    "",
                    f"- parse ok: `{pred.parse_ok}`",
                    f"- exact grid match: `{pred.exact_grid_match}`",
                    f"- prompt tokens: `{pred.prompt_tokens}`",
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
    parser.add_argument("--max-length", type=int, default=10240)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--eval-report-count", type=int, default=8)
    parser.add_argument("--eval-max-new-tokens", type=int, default=512)
    parser.add_argument("--eval-temperature", type=float, default=0.0)
    parser.add_argument("--eval-top-p", type=float, default=1.0)
    parser.add_argument("--common-fit", action="store_true")
    parser.add_argument("--length-only", action="store_true")
    parser.add_argument("--log-every-steps", type=int, default=0)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--allow-remote-model-files", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--name", default="qwen35_text_encoding_compare")
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.steps <= args.warmup_steps and not args.length_only:
        raise ValueError("--steps must be greater than --warmup-steps")

    specs = _variant_specs(args.variants)
    total_rows = args.train_sample_count + args.eval_sample_count
    rows = _read_nvarc_rows(Path(args.dataset), sample_count=total_rows, seed=args.seed)
    train_rows, eval_rows = _split_rows(
        rows,
        train_count=args.train_sample_count,
        eval_count=args.eval_sample_count,
        seed=args.seed,
    )
    print(f"Loaded {len(rows)} rows: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)
    print(f"GPU before: {_nvidia_smi_snapshot()}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=not args.allow_remote_model_files,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Tokenizer has no pad/eos/unk token")
    codec = SingleDigitCodec(tokenizer)

    all_rows = [*train_rows, *eval_rows]
    length_summaries = _measure_lengths(all_rows, specs, tokenizer, codec, max_length=args.max_length)
    print("Length summary:", flush=True)
    for item in length_summaries:
        print(json.dumps(asdict(item), indent=2), flush=True)

    if args.common_fit:
        train_rows = _common_fit_rows(
            train_rows,
            specs,
            tokenizer,
            codec,
            max_length=args.max_length,
            include_answer=True,
        )
        eval_rows = _common_fit_rows(
            eval_rows,
            specs,
            tokenizer,
            codec,
            max_length=args.max_length,
            include_answer=False,
        )
        print(f"Common-fit rows: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.length_only:
        json_path = output_dir / f"qwen35_text_encoding_lengths_{run_id}.json"
        json_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "generated": datetime.now().isoformat(timespec="seconds"),
                    "settings": vars(args),
                    "length_summaries": [asdict(item) for item in length_summaries],
                    "common_fit_train_rows": len(train_rows),
                    "common_fit_eval_rows": len(eval_rows),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote {json_path}")
        return

    results: list[EncodingCompareResult] = []
    for spec in specs:
        print(f"\nStarting variant {spec.name}", flush=True)
        result = _train_and_eval_one(args, spec=spec, train_rows=train_rows, eval_rows=eval_rows)
        results.append(result)
        compact = {
            "variant": result.variant,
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
        "common_fit_train_rows": len(train_rows),
        "common_fit_eval_rows": len(eval_rows),
        "results": [asdict(item) for item in results],
    }
    json_path = output_dir / f"qwen35_text_encoding_compare_{run_id}.json"
    md_path = output_dir / f"qwen35_text_encoding_compare_{run_id}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(
        md_path,
        args=args,
        length_summaries=length_summaries,
        results=results,
        train_rows=train_rows,
        eval_rows=eval_rows,
    )
    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
