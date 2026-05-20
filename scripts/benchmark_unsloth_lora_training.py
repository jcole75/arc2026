#!/usr/bin/env python3
"""Benchmark short Unsloth LoRA training runs on NVARC prompt/completion data."""

from __future__ import annotations

import argparse
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime
import gc
import gzip
import json
from pathlib import Path
import random
import subprocess
import time
from typing import Any


import unsloth  # isort: skip  # Must import before transformers/torch patch targets.
from unsloth import FastLanguageModel  # isort: skip

import torch
from torch.utils.data import DataLoader
import transformers


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "pretraining" / "nvarc_augmented_codet5" / "nvarc_training.jsonl.gz"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "benchmark_results"


@dataclass
class BenchmarkResult:
    name: str
    model_path: str
    status: str
    error: str | None
    steps: int
    warmup_steps: int
    measured_steps: int
    batch_size: int
    gradient_accumulation_steps: int
    max_length: int
    samples_loaded: int
    samples_used: int
    total_seconds: float
    measured_seconds: float
    seconds_per_step: float | None
    steps_per_second: float | None
    tokens_per_second: float | None
    measured_tokens: int
    peak_memory_mb: float | None
    initial_loss: float | None
    final_loss: float | None
    mean_loss_first_10: float | None
    mean_loss_last_10: float | None
    loss_trace: list[dict[str, int | float]]
    trainable_parameters: int | None
    total_parameters: int | None
    gpu_name: str | None


def _read_nvarc_rows(path: Path, *, sample_count: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    reservoir: list[dict[str, str]] = []
    seen = 0
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = str(row.get("prompt") or "")
            answer = str(row.get("correct_answer") or "")
            if not prompt or not answer:
                continue
            item = {"prompt": prompt, "answer": answer}
            seen += 1
            if len(reservoir) < sample_count:
                reservoir.append(item)
            else:
                idx = rng.randrange(seen)
                if idx < sample_count:
                    reservoir[idx] = item
    return reservoir


def _tokenize_rows(
    tokenizer: Any,
    rows: list[dict[str, str]],
    *,
    max_length: int,
    min_answer_tokens: int = 1,
) -> list[dict[str, torch.Tensor]]:
    tokenized: list[dict[str, torch.Tensor]] = []
    for row in rows:
        prompt_ids = tokenizer(row["prompt"], add_special_tokens=True)["input_ids"]
        answer_ids = tokenizer(row["answer"], add_special_tokens=False)["input_ids"]
        if tokenizer.eos_token_id is not None:
            answer_ids = [*list(answer_ids), int(tokenizer.eos_token_id)]
        input_ids = list(prompt_ids) + list(answer_ids)
        if len(input_ids) > max_length or len(answer_ids) < min_answer_tokens:
            continue
        labels = [-100] * len(prompt_ids) + list(answer_ids)
        tokenized.append(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }
        )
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


def _gpu_name() -> str | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0)


def _nvidia_smi_snapshot() -> str:
    with suppress(Exception):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
    return ""


def _count_parameters(model: Any) -> tuple[int, int]:
    trainable = 0
    total = 0
    for param in model.parameters():
        count = int(param.numel())
        total += count
        if param.requires_grad:
            trainable += count
    return trainable, total


def _module_version(name: str) -> str:
    try:
        module = __import__(name)
    except Exception as exc:
        return f"missing: {type(exc).__name__}: {exc}"
    return str(getattr(module, "__version__", "unknown"))


def _kernel_runtime() -> dict[str, str]:
    return {
        "fla": _module_version("fla"),
        "causal_conv1d": _module_version("causal_conv1d"),
        "flash_attn": _module_version("flash_attn"),
        "xformers": _module_version("xformers"),
    }


def _cleanup_model(model: Any | None) -> None:
    with suppress(Exception):
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _benchmark_one(args: argparse.Namespace, rows: list[dict[str, str]]) -> BenchmarkResult:  # noqa: PLR0912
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

        dataset = _tokenize_rows(tokenizer, rows, max_length=args.max_length)
        if len(dataset) < max(args.batch_size, 2):
            raise RuntimeError(f"Only {len(dataset)} tokenized rows fit max_length={args.max_length}")

        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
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
            batch = {key: value.to("cuda", non_blocking=True) for key, value in batch.items()}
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

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_seconds = time.perf_counter() - started
        measured_seconds = time.perf_counter() - measured_started if measured_started is not None else total_seconds
        measured_steps = max(0, args.steps - args.warmup_steps)
        peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None
        loss_values = [float(item["loss"]) for item in loss_trace]
        first_losses = loss_values[:10]
        last_losses = loss_values[-10:]
        return BenchmarkResult(
            name=args.name,
            model_path=args.model_path,
            status="success",
            error=None,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            measured_steps=measured_steps,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            samples_loaded=len(rows),
            samples_used=len(dataset),
            total_seconds=total_seconds,
            measured_seconds=measured_seconds,
            seconds_per_step=measured_seconds / measured_steps if measured_steps else None,
            steps_per_second=measured_steps / measured_seconds if measured_steps and measured_seconds > 0 else None,
            tokens_per_second=measured_tokens / measured_seconds if measured_seconds > 0 else None,
            measured_tokens=measured_tokens,
            peak_memory_mb=peak_memory,
            initial_loss=loss_values[0] if loss_values else None,
            final_loss=final_loss,
            mean_loss_first_10=sum(first_losses) / len(first_losses) if first_losses else None,
            mean_loss_last_10=sum(last_losses) / len(last_losses) if last_losses else None,
            loss_trace=loss_trace,
            trainable_parameters=trainable,
            total_parameters=total,
            gpu_name=_gpu_name(),
        )
    except Exception as exc:
        return BenchmarkResult(
            name=args.name,
            model_path=args.model_path,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            measured_steps=0,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            samples_loaded=len(rows),
            samples_used=0,
            total_seconds=time.perf_counter() - started,
            measured_seconds=0.0,
            seconds_per_step=None,
            steps_per_second=None,
            tokens_per_second=None,
            measured_tokens=0,
            peak_memory_mb=None,
            initial_loss=None,
            final_loss=None,
            mean_loss_first_10=None,
            mean_loss_last_10=None,
            loss_trace=[],
            trainable_parameters=None,
            total_parameters=None,
            gpu_name=_gpu_name(),
        )
    finally:
        _cleanup_model(model)


def _write_markdown(path: Path, result: BenchmarkResult, args: argparse.Namespace) -> None:
    lines = [
        "# Unsloth LoRA Training Benchmark",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Dataset: `{args.dataset}`",
        f"GPU: `{_gpu_name() or 'unknown'}`",
        f"nvidia-smi: `{_nvidia_smi_snapshot()}`",
        f"PyTorch: `{torch.__version__}`",
        f"Transformers: `{transformers.__version__}` from `{Path(transformers.__file__).resolve()}`",
        f"Unsloth: `{getattr(unsloth, '__version__', 'unknown')}` from `{Path(unsloth.__file__).resolve()}`",
        f"Kernels: `{_kernel_runtime()}`",
        "",
        "Settings:",
        "",
        f"- steps: `{args.steps}`",
        f"- warmup steps: `{args.warmup_steps}`",
        f"- batch size: `{args.batch_size}`",
        f"- gradient accumulation steps: `{args.gradient_accumulation_steps}`",
        f"- max length: `{args.max_length}`",
        f"- LoRA: `r={args.lora_r}`, `alpha={args.lora_alpha}`, `dropout={args.lora_dropout}`",
        "- quantization: `4-bit`, Unsloth loader",
        "",
        "| Model | Status | Step s | Tokens/s | Peak VRAM MiB | Init loss | Final loss | Last10 mean | "
        "Trainable params | Samples used |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| "
        + " | ".join(
            [
                result.name,
                result.status if not result.error else f"{result.status}: {result.error}",
                f"{result.seconds_per_step:.3f}" if result.seconds_per_step is not None else "",
                f"{result.tokens_per_second:.1f}" if result.tokens_per_second is not None else "",
                f"{result.peak_memory_mb:.0f}" if result.peak_memory_mb is not None else "",
                f"{result.initial_loss:.4f}" if result.initial_loss is not None else "",
                f"{result.final_loss:.4f}" if result.final_loss is not None else "",
                f"{result.mean_loss_last_10:.4f}" if result.mean_loss_last_10 is not None else "",
                str(result.trainable_parameters or ""),
                str(result.samples_used),
            ]
        )
        + " |",
        "",
        f"Model path: `{result.model_path}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--sample-count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--allow-remote-model-files", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--name", default="qwen3_5_4b_unsloth")
    parser.add_argument("--model-path", required=True)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.steps <= args.warmup_steps:
        raise ValueError("--steps must be greater than --warmup-steps")
    rows = _read_nvarc_rows(Path(args.dataset), sample_count=args.sample_count, seed=args.seed)
    print(f"Loaded {len(rows)} NVARC prompt/completion rows from {args.dataset}")
    print(f"GPU before: {_nvidia_smi_snapshot()}", flush=True)
    result = _benchmark_one(args, rows)
    print(json.dumps(asdict(result), indent=2), flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "run_id": run_id,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "transformers_path": str(Path(transformers.__file__).resolve()),
            "unsloth": getattr(unsloth, "__version__", "unknown"),
            "unsloth_path": str(Path(unsloth.__file__).resolve()),
            "kernels": _kernel_runtime(),
        },
        "settings": vars(args),
        "results": [asdict(result)],
    }
    json_path = output_dir / f"unsloth_lora_training_benchmark_{run_id}.json"
    md_path = output_dir / f"unsloth_lora_training_benchmark_{run_id}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(md_path, result, args)
    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
