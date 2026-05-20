#!/usr/bin/env python3
"""Train/evaluate a seq2seq LoRA model on compact NVARC text rows."""

from __future__ import annotations

import argparse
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from peft import PeftModel  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from scripts.benchmark_unsloth_lora_training import (  # noqa: E402
    DEFAULT_DATASET,
    _count_parameters,
    _gpu_name,
    _kernel_runtime,
    _nvidia_smi_snapshot,
    _read_nvarc_rows,
)
from src.modules.arc_multimodal import parse_legacy_answer_grid  # noqa: E402
from src.modules.hf_compat import apply_t5gemma_config_patch  # noqa: E402


DEFAULT_MODEL = "dogma-black/transformers_t5gemma_2b-prefixlm_v1"
DEFAULT_OUTPUT_DIR = Path("benchmark_results") / "seq2seq_text_lora"


@dataclass
class EvalPrediction:
    index: int
    puzzle_name: str
    parse_ok: bool
    exact_grid_match: bool
    prompt_tokens: int
    raw_prediction: str
    clean_prediction: str
    target_answer: str
    predicted_grid: list[list[int]] | None
    target_grid: list[list[int]] | None
    error: str | None = None
    generation_use_cache: bool | None = None


@dataclass
class TrainEvalResult:
    name: str
    status: str
    error: str | None
    model_path: str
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
    max_target_length: int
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
    adapter_path: str | None
    eval_predictions: list[EvalPrediction]
    loss_trace: list[dict[str, int | float]]


def _pixel_metrics(predictions: list[EvalPrediction]) -> tuple[int, int, int]:
    matches = 0
    total = 0
    same_shape = 0
    for prediction in predictions:
        target = prediction.target_grid
        output = prediction.predicted_grid
        if not target:
            continue
        total += sum(len(row) for row in target)
        if output and len(output) == len(target) and all(len(out_row) == len(target_row) for out_row, target_row in zip(output, target)):
            same_shape += 1
            for output_row, target_row in zip(output, target):
                matches += sum(1 for output_cell, target_cell in zip(output_row, target_row) if output_cell == target_cell)
    return matches, total, same_shape


def _split_rows(
    rows: list[dict[str, str]],
    *,
    train_count: int,
    eval_count: int,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    shuffled = list(rows)
    random.Random(seed + 17).shuffle(shuffled)
    return shuffled[eval_count : eval_count + train_count], shuffled[:eval_count]


def _target_modules(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _clean_prediction(text: str) -> str:
    clean = str(text)
    for marker in ("<bos>", "<eos>", "</s>", "<pad>", "<unk>", "<|im_end|>", "<|endoftext|>"):
        clean = clean.replace(marker, " ")
    if "toutput1" in clean.lower():
        idx = clean.lower().find("toutput1")
        clean = clean[idx + len("toutput1") :]
    return " ".join(clean.split())


def _tokenize_rows(
    tokenizer: Any,
    rows: list[dict[str, str]],
    *,
    max_length: int,
    max_target_length: int,
) -> list[dict[str, torch.Tensor]]:
    tokenized: list[dict[str, torch.Tensor]] = []
    for row in rows:
        source = tokenizer(
            row["prompt"],
            padding=False,
            truncation=False,
            return_tensors="pt",
            add_special_tokens=True,
        )
        target = tokenizer(
            row["answer"],
            padding=False,
            truncation=False,
            return_tensors="pt",
            add_special_tokens=True,
        )
        if int(source["input_ids"].numel()) > max_length:
            continue
        if int(target["input_ids"].numel()) > max_target_length:
            continue
        labels = target["input_ids"][0]
        labels = labels.clone()
        if tokenizer.pad_token_id is not None:
            labels[labels == int(tokenizer.pad_token_id)] = -100
        tokenized.append(
            {
                "input_ids": source["input_ids"][0],
                "attention_mask": source["attention_mask"][0],
                "labels": labels,
            }
        )
    return tokenized


def _collate(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_input = max(int(item["input_ids"].numel()) for item in batch)
    max_label = max(int(item["labels"].numel()) for item in batch)
    input_ids = torch.full((len(batch), max_input), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_input), dtype=torch.long)
    labels = torch.full((len(batch), max_label), -100, dtype=torch.long)
    for idx, item in enumerate(batch):
        seq_len = int(item["input_ids"].numel())
        label_len = int(item["labels"].numel())
        input_ids[idx, :seq_len] = item["input_ids"]
        attention_mask[idx, :seq_len] = item["attention_mask"]
        labels[idx, :label_len] = item["labels"]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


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
    tokenizer: Any,
    eval_rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> list[EvalPrediction]:
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        with suppress(Exception):
            model.config.use_cache = args.eval_use_cache
    predictions: list[EvalPrediction] = []
    eval_max_input_length = int(getattr(args, "eval_max_input_length", 0) or args.max_length)
    no_cache_over = int(getattr(args, "eval_no_cache_input_length_over", 0) or 0)
    for idx, row in enumerate(eval_rows, start=1):
        encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=True)
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        if prompt_tokens > eval_max_input_length:
            continue
        model_inputs = {key: value.to("cuda", non_blocking=True) for key, value in encoded.items()}
        target_grid = parse_legacy_answer_grid(row["answer"])
        row_use_cache = bool(args.eval_use_cache)
        if no_cache_over and prompt_tokens > no_cache_over:
            row_use_cache = False
        try:
            with torch.inference_mode():
                generated = model.generate(
                    **model_inputs,
                    max_new_tokens=args.eval_max_new_tokens,
                    do_sample=args.eval_temperature > 0,
                    temperature=args.eval_temperature if args.eval_temperature > 0 else None,
                    top_p=args.eval_top_p,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=row_use_cache,
                )
            raw_prediction = tokenizer.decode(generated[0], skip_special_tokens=False)
            decoded_prediction = tokenizer.decode(generated[0], skip_special_tokens=True)
            clean_prediction = _clean_prediction(decoded_prediction or raw_prediction)
            predicted_grid = parse_legacy_answer_grid(clean_prediction) or parse_legacy_answer_grid(raw_prediction)
            error = None
        except Exception as exc:  # noqa: BLE001
            if args.eval_retry_no_cache_on_error and row_use_cache:
                row_use_cache = False
                try:
                    with torch.inference_mode():
                        generated = model.generate(
                            **model_inputs,
                            max_new_tokens=args.eval_max_new_tokens,
                            do_sample=args.eval_temperature > 0,
                            temperature=args.eval_temperature if args.eval_temperature > 0 else None,
                            top_p=args.eval_top_p,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                            use_cache=False,
                        )
                    raw_prediction = tokenizer.decode(generated[0], skip_special_tokens=False)
                    decoded_prediction = tokenizer.decode(generated[0], skip_special_tokens=True)
                    clean_prediction = _clean_prediction(decoded_prediction or raw_prediction)
                    predicted_grid = parse_legacy_answer_grid(clean_prediction) or parse_legacy_answer_grid(raw_prediction)
                    error = None
                except Exception as retry_exc:  # noqa: BLE001
                    raw_prediction = ""
                    clean_prediction = ""
                    predicted_grid = None
                    error = f"{type(retry_exc).__name__}: {retry_exc} (after cache error: {type(exc).__name__}: {exc})"
            else:
                raw_prediction = ""
                clean_prediction = ""
                predicted_grid = None
                error = f"{type(exc).__name__}: {exc}"
        exact = predicted_grid is not None and target_grid is not None and predicted_grid == target_grid
        predictions.append(
            EvalPrediction(
                index=idx,
                puzzle_name=row.get("puzzle_name") or "",
                parse_ok=predicted_grid is not None,
                exact_grid_match=exact,
                prompt_tokens=prompt_tokens,
                raw_prediction=raw_prediction,
                clean_prediction=clean_prediction,
                target_answer=row["answer"],
                predicted_grid=predicted_grid,
                target_grid=target_grid,
                error=error,
                generation_use_cache=row_use_cache,
            )
        )
    return predictions


def _load_tokenizer_and_model(args: argparse.Namespace) -> tuple[Any, Any]:
    apply_t5gemma_config_patch("train_eval_seq2seq_text_lora")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=not args.allow_remote_model_files,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Tokenizer has no pad/eos/unk token")
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path, **_model_kwargs(args))
    return tokenizer, model


def _build_lr_scheduler(args: argparse.Namespace, optimizer: torch.optim.Optimizer) -> Any | None:
    if args.lr_scheduler == "none":
        return None
    if args.lr_scheduler != "linear_decay":
        raise ValueError(f"Unsupported LR scheduler: {args.lr_scheduler}")
    total_optimizer_steps = max(1, args.steps // args.gradient_accumulation_steps)
    min_ratio = float(args.lr_min_ratio)

    def lr_lambda(current_step: int) -> float:
        progress = min(1.0, max(0.0, current_step / total_optimizer_steps))
        return max(min_ratio, 1.0 - progress * (1.0 - min_ratio))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _eval_adapter_only(args: argparse.Namespace, eval_rows: list[dict[str, str]]) -> TrainEvalResult:
    started = time.perf_counter()
    model = None
    try:
        tokenizer, model = _load_tokenizer_and_model(args)
        if args.eval_adapter_path:
            model = PeftModel.from_pretrained(model, args.eval_adapter_path, is_trainable=False)
        if hasattr(model, "gradient_checkpointing_disable"):
            with suppress(Exception):
                model.gradient_checkpointing_disable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            with suppress(Exception):
                model.config.use_cache = args.eval_use_cache
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        eval_predictions = _generate_eval_predictions(model=model, tokenizer=tokenizer, eval_rows=eval_rows, args=args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_seconds = time.perf_counter() - started
        peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None
        return TrainEvalResult(
            name=args.name,
            status="success",
            error=None,
            model_path=args.model_path,
            train_rows_loaded=0,
            eval_rows_loaded=len(eval_rows),
            train_rows_used=0,
            eval_rows_generated=len(eval_predictions),
            eval_parse_ok=sum(1 for item in eval_predictions if item.parse_ok),
            eval_exact_grid_matches=sum(1 for item in eval_predictions if item.exact_grid_match),
            steps=0,
            warmup_steps=0,
            measured_steps=0,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            max_target_length=args.max_target_length,
            total_seconds=total_seconds,
            measured_seconds=0.0,
            seconds_per_step=None,
            tokens_per_second=None,
            measured_tokens=0,
            peak_memory_mb=peak_memory,
            initial_loss=None,
            final_loss=None,
            mean_loss_first_10=None,
            mean_loss_last_10=None,
            trainable_parameters=None,
            total_parameters=None,
            gpu_name=_gpu_name(),
            adapter_path=args.eval_adapter_path or None,
            eval_predictions=eval_predictions,
            loss_trace=[],
        )
    except Exception as exc:
        return TrainEvalResult(
            name=args.name,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            model_path=args.model_path,
            train_rows_loaded=0,
            eval_rows_loaded=len(eval_rows),
            train_rows_used=0,
            eval_rows_generated=0,
            eval_parse_ok=0,
            eval_exact_grid_matches=0,
            steps=0,
            warmup_steps=0,
            measured_steps=0,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            max_target_length=args.max_target_length,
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
            adapter_path=args.eval_adapter_path or None,
            eval_predictions=[],
            loss_trace=[],
        )
    finally:
        _cleanup_model(model)


def _model_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": not args.allow_remote_model_files,
        "torch_dtype": torch.bfloat16,
    }
    if args.attn_implementation:
        kwargs["attn_implementation"] = args.attn_implementation
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = "auto"
    return kwargs


def _train_and_eval(
    args: argparse.Namespace,
    train_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
) -> TrainEvalResult:
    started = time.perf_counter()
    model = None
    try:
        tokenizer, model = _load_tokenizer_and_model(args)
        if args.load_in_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                target_modules=_target_modules(args.target_modules),
                task_type="SEQ_2_SEQ_LM",
            ),
        )
        model.config.use_cache = False
        model.train()
        trainable, total = _count_parameters(model)

        dataset = _tokenize_rows(
            tokenizer,
            train_rows,
            max_length=args.max_length,
            max_target_length=args.max_target_length,
        )
        if len(dataset) < max(args.batch_size, 2):
            raise RuntimeError(f"Only {len(dataset)} train rows fit max lengths")

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=lambda batch: _collate(batch, int(tokenizer.pad_token_id)),
            drop_last=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        scheduler = _build_lr_scheduler(args, optimizer)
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
            batch_tokens = int(batch["attention_mask"].sum().item()) + int((batch["labels"] != -100).sum().item())
            batch = {key: value.to("cuda", non_blocking=True) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            final_loss = float(outputs.loss.detach().float().cpu().item())
            loss_trace.append(
                {
                    "step": step + 1,
                    "loss": final_loss,
                    "tokens": batch_tokens,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                }
            )
            if args.log_every_steps and (step + 1) % args.log_every_steps == 0:
                print(
                    f"{args.name} step {step + 1}/{args.steps} "
                    f"loss={final_loss:.4f} lr={optimizer.param_groups[0]['lr']:.3g} tokens={batch_tokens}",
                    flush=True,
                )
            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step >= args.warmup_steps:
                measured_tokens += batch_tokens

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        measured_seconds = time.perf_counter() - (measured_started or started)
        measured_steps = max(0, args.steps - args.warmup_steps)
        peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None
        adapter_path: str | None = None
        if args.save_adapter_dir:
            adapter_dir = Path(args.save_adapter_dir)
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)
            adapter_path = str(adapter_dir)
        eval_error: str | None = None
        try:
            eval_predictions = _generate_eval_predictions(model=model, tokenizer=tokenizer, eval_rows=eval_rows, args=args)
        except Exception as exc:  # noqa: BLE001
            eval_predictions = []
            eval_error = f"{type(exc).__name__}: {exc}"
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        loss_values = [float(item["loss"]) for item in loss_trace]
        first_losses = loss_values[:10]
        last_losses = loss_values[-10:]
        return TrainEvalResult(
            name=args.name,
            status="success" if eval_error is None else "train_success_eval_failed",
            error=eval_error,
            model_path=args.model_path,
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
            max_target_length=args.max_target_length,
            total_seconds=time.perf_counter() - started,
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
            adapter_path=adapter_path,
            eval_predictions=eval_predictions,
            loss_trace=loss_trace,
        )
    except Exception as exc:
        return TrainEvalResult(
            name=args.name,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            model_path=args.model_path,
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
            max_target_length=args.max_target_length,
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
            adapter_path=None,
            eval_predictions=[],
            loss_trace=[],
        )
    finally:
        _cleanup_model(model)


def _write_markdown(path: Path, result: TrainEvalResult, args: argparse.Namespace) -> None:
    parse_rate = result.eval_parse_ok / result.eval_rows_generated if result.eval_rows_generated else 0.0
    exact_rate = result.eval_exact_grid_matches / result.eval_rows_generated if result.eval_rows_generated else 0.0
    pixel_matches, pixel_total, same_shape = _pixel_metrics(result.eval_predictions)
    pixel_rate = pixel_matches / pixel_total if pixel_total else 0.0
    row_errors = sum(1 for pred in result.eval_predictions if pred.error)
    no_cache_rows = sum(1 for pred in result.eval_predictions if pred.generation_use_cache is False)
    lines = [
        "# Seq2Seq Text LoRA Train/Eval Sample",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Dataset: `{args.dataset}`",
        f"Model: `{args.model_path}`",
        f"GPU: `{_gpu_name() or 'unknown'}`",
        f"nvidia-smi: `{_nvidia_smi_snapshot()}`",
        f"Kernels: `{_kernel_runtime()}`",
        "",
        "| Run | Status | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | VRAM MiB | Last10 loss |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| "
        + " | ".join(
            [
                result.name,
                result.status,
                f"{result.train_rows_used}/{result.train_rows_loaded}",
                f"{result.eval_rows_generated}/{result.eval_rows_loaded}",
                f"{result.eval_parse_ok} ({parse_rate:.1%})",
                f"{result.eval_exact_grid_matches} ({exact_rate:.1%})",
                f"{result.seconds_per_step:.3f}" if result.seconds_per_step is not None else "",
                f"{result.tokens_per_second:.1f}" if result.tokens_per_second is not None else "",
                f"{result.peak_memory_mb:.0f}" if result.peak_memory_mb is not None else "",
                f"{result.mean_loss_last_10:.4f}" if result.mean_loss_last_10 is not None else "",
            ]
        )
        + " |",
        "",
        "Settings:",
        "",
        f"- steps: `{args.steps}`",
        f"- warmup steps: `{args.warmup_steps}`",
        f"- batch size: `{args.batch_size}`",
        f"- gradient accumulation steps: `{args.gradient_accumulation_steps}`",
        f"- max source length: `{args.max_length}`",
        f"- max target length: `{args.max_target_length}`",
        f"- attention implementation: `{args.attn_implementation or 'default'}`",
        f"- learning rate: `{args.learning_rate}`",
        f"- LR scheduler: `{args.lr_scheduler}`",
        f"- LR min ratio: `{args.lr_min_ratio}`",
        f"- LoRA dropout: `{args.lora_dropout}`",
        f"- adapter path: `{result.adapter_path or ''}`",
        f"- eval use cache: `{args.eval_use_cache}`",
        f"- strict pixel accuracy: `{pixel_matches}/{pixel_total} ({pixel_rate:.2%})`",
        f"- same-shape eval outputs: `{same_shape}/{result.eval_rows_generated}`",
        f"- eval row errors: `{row_errors}`",
        f"- eval no-cache rows: `{no_cache_rows}`",
        "",
    ]
    if result.error:
        lines.extend(["Error:", "", "```text", result.error, "```", ""])
    lines.append("Eval samples:")
    lines.append("")
    for pred in result.eval_predictions[: args.eval_report_count]:
        lines.extend(
            [
                f"## Eval {pred.index}: `{pred.puzzle_name or 'unknown'}`",
                "",
                f"- parse ok: `{pred.parse_ok}`",
                f"- exact grid match: `{pred.exact_grid_match}`",
                f"- prompt tokens: `{pred.prompt_tokens}`",
                f"- error: `{pred.error or ''}`",
                f"- generation use cache: `{pred.generation_use_cache}`",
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
                pred.target_answer.strip()[:1200],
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
    parser.add_argument("--max-target-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--lr-scheduler", choices=["none", "linear_decay"], default="none")
    parser.add_argument("--lr-min-ratio", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--eval-report-count", type=int, default=8)
    parser.add_argument("--eval-max-new-tokens", type=int, default=512)
    parser.add_argument("--eval-max-input-length", type=int, default=0)
    parser.add_argument("--eval-temperature", type=float, default=0.0)
    parser.add_argument("--eval-top-p", type=float, default=1.0)
    parser.add_argument("--eval-use-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-no-cache-input-length-over", type=int, default=0)
    parser.add_argument("--eval-retry-no-cache-on-error", action="store_true")
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.set_defaults(load_in_4bit=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--allow-remote-model-files", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--save-adapter-dir", default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-adapter-path", default="")
    parser.add_argument("--name", default="seq2seq_text_lora")
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--log-every-steps", type=int, default=0)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if not args.eval_only and args.steps <= args.warmup_steps:
        raise ValueError("--steps must be greater than --warmup-steps")
    rows = _read_nvarc_rows(Path(args.dataset), sample_count=args.train_sample_count + args.eval_sample_count, seed=args.seed)
    train_rows, eval_rows = _split_rows(rows, train_count=args.train_sample_count, eval_count=args.eval_sample_count, seed=args.seed)
    print(f"Loaded {len(rows)} rows: train={len(train_rows)}, eval={len(eval_rows)} from {args.dataset}", flush=True)
    print(f"GPU before: {_nvidia_smi_snapshot()}", flush=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.eval_only:
        result = _eval_adapter_only(args, eval_rows)
    else:
        result = _train_and_eval(args, train_rows, eval_rows)
    compact = {
        "name": result.name,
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
            "cuda": torch.version.cuda,
            "kernels": _kernel_runtime(),
        },
        "args": vars(args),
        "result": asdict(result),
    }
    json_path = output_dir / f"seq2seq_text_lora_{run_id}.json"
    md_path = output_dir / f"seq2seq_text_lora_{run_id}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(md_path, result, args)
    print(f"Wrote {json_path}", flush=True)
    print(f"Wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
