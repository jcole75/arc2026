#!/usr/bin/env python3
"""Benchmark short LoRA training runs on NVARC prompt/completion data."""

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
import re
import subprocess
import time
from typing import Any

import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "pretraining" / "nvarc_augmented_codet5" / "nvarc_training.jsonl.gz"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "benchmark_results"


@dataclass
class ModelSpec:
    name: str
    path: str
    trust_remote_code: bool = True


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
    data_format: str
    samples_loaded: int
    samples_used: int
    total_seconds: float
    measured_seconds: float
    seconds_per_step: float | None
    steps_per_second: float | None
    tokens_per_second: float | None
    measured_tokens: int
    peak_memory_mb: float | None
    final_loss: float | None
    trainable_parameters: int | None
    total_parameters: int | None
    gpu_name: str | None


def _parse_model_specs(raw_specs: list[str]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    for raw in raw_specs:
        if "=" not in raw:
            raise ValueError(f"Model spec must be NAME=PATH, got: {raw}")
        name, path = raw.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Model spec must be NAME=PATH, got: {raw}")
        specs.append(ModelSpec(name=name, path=path))
    return specs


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


_LEGACY_LABEL_RE = re.compile(r"^(?P<kind>input|output|tinput|toutput)(?P<idx>\d+)$")


def _legacy_tokens(text: str) -> list[str]:
    return text.replace(".", " . ").split()


def _grid_from_row_tokens(tokens: list[str]) -> list[list[int]] | None:
    rows: list[list[int]] = []
    width: int | None = None
    for raw in tokens:
        token = raw.strip().strip(".")
        if not token:
            continue
        if not token.isdigit():
            return None
        row = [int(ch) for ch in token]
        if width is None:
            width = len(row)
        if len(row) != width:
            return None
        rows.append(row)
    return rows or None


def _grid_from_legacy_output_tokens(tokens: list[str]) -> list[list[int]] | None:
    clean = [token.strip().strip(".") for token in tokens if token.strip() and token != "."]
    if len(clean) < 4:
        return None
    try:
        height = int(clean[1])
        width = int(clean[2])
    except ValueError:
        return None
    row_tokens = clean[4 : 4 + height]
    if len(row_tokens) != height:
        return None
    grid = _grid_from_row_tokens(row_tokens)
    if grid is None or any(len(row) != width for row in grid):
        return None
    return grid


def _grid_to_nvarc_string(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def _legacy_row_to_nvarc_chat(row: dict[str, str]) -> dict[str, str] | None:
    tokens = _legacy_tokens(row["prompt"])
    labels: list[tuple[int, str, str, int]] = []
    for pos, token in enumerate(tokens):
        match = _LEGACY_LABEL_RE.match(token)
        if match:
            labels.append((pos, token, match.group("kind"), int(match.group("idx"))))
    if not labels:
        return None

    segments: dict[str, list[str]] = {}
    for label_idx, (pos, label, _kind, _idx) in enumerate(labels):
        next_pos = labels[label_idx + 1][0] if label_idx + 1 < len(labels) else len(tokens)
        segments[label] = tokens[pos + 1 : next_pos]

    train_indices = sorted(
        idx
        for _pos, _label, kind, idx in labels
        if kind == "input" and f"output{idx}" in segments
    )
    train_examples: list[tuple[list[list[int]], list[list[int]]]] = []
    for idx in train_indices:
        input_grid = _grid_from_row_tokens(segments.get(f"input{idx}", []))
        output_grid = _grid_from_legacy_output_tokens(segments.get(f"output{idx}", []))
        if input_grid is None or output_grid is None:
            return None
        train_examples.append((input_grid, output_grid))

    test_grid = _grid_from_row_tokens(segments.get("tinput1", []))
    answer_grid = _grid_from_legacy_output_tokens(_legacy_tokens(row["answer"]))
    if not train_examples or test_grid is None or answer_grid is None:
        return None

    prompt_parts: list[str] = []
    for input_grid, output_grid in train_examples:
        prompt_parts.append(
            f"<|im_start|>user\n{_grid_to_nvarc_string(input_grid)}"
            f"<|im_end|><|im_start|>assistant\n{_grid_to_nvarc_string(output_grid)}<|im_end|>"
        )
    prompt_parts.append(f"<|im_start|>user\n{_grid_to_nvarc_string(test_grid)}<|im_end|><|im_start|>assistant\n")
    return {"prompt": "".join(prompt_parts), "answer": f"{_grid_to_nvarc_string(answer_grid)}<|im_end|>"}


def _is_grid_tokenizer(tokenizer: Any) -> bool:
    vocab_size = getattr(tokenizer, "vocab_size", None)
    try:
        return vocab_size is not None and int(vocab_size) <= 32
    except Exception:
        return False


def _prepare_rows_for_tokenizer(
    rows: list[dict[str, str]],
    tokenizer: Any,
    requested_format: str,
) -> tuple[list[dict[str, str]], str]:
    if requested_format == "raw":
        return rows, "raw"
    use_nvarc_chat = requested_format == "nvarc-chat" or (
        requested_format == "auto" and _is_grid_tokenizer(tokenizer)
    )
    if not use_nvarc_chat:
        return rows, "raw"

    converted = [item for row in rows if (item := _legacy_row_to_nvarc_chat(row)) is not None]
    if len(converted) < max(2, len(rows) // 4):
        raise RuntimeError(f"Only converted {len(converted)}/{len(rows)} rows to nvarc-chat format")
    return converted, "nvarc-chat"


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
        attention_mask = [1] * len(input_ids)
        tokenized.append(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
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


def _runtime_info() -> dict[str, str]:
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "transformers_path": str(Path(transformers.__file__).resolve()),
    }


def _prepare_lora_model(args: argparse.Namespace, spec: ModelSpec):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        spec.path,
        trust_remote_code=spec.trust_remote_code,
        local_files_only=not args.allow_remote_model_files,
        quantization_config=quant,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    with suppress(Exception):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.train()
    return model


def _cleanup_model(model: Any | None) -> None:
    with suppress(Exception):
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _benchmark_one(args: argparse.Namespace, spec: ModelSpec, rows: list[dict[str, str]]) -> BenchmarkResult:  # noqa: PLR0912
    started = time.perf_counter()
    model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            spec.path,
            trust_remote_code=spec.trust_remote_code,
            local_files_only=not args.allow_remote_model_files,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        if tokenizer.pad_token_id is None:
            raise RuntimeError(f"Tokenizer for {spec.name} has no pad/eos/unk token")

        model_rows, data_format = _prepare_rows_for_tokenizer(rows, tokenizer, args.data_format)
        dataset = _tokenize_rows(tokenizer, model_rows, max_length=args.max_length)
        if len(dataset) < max(args.batch_size, 2):
            raise RuntimeError(f"Only {len(dataset)} tokenized rows fit max_length={args.max_length}")

        def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
            return _collate(batch, int(tokenizer.pad_token_id))

        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model = _prepare_lora_model(args, spec)
        trainable, total = _count_parameters(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

        data_iter = iter(loader)
        measured_started: float | None = None
        measured_tokens = 0
        final_loss: float | None = None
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
        peak_memory = None
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)
        seconds_per_step = measured_seconds / measured_steps if measured_steps else None
        steps_per_second = measured_steps / measured_seconds if measured_seconds > 0 and measured_steps else None
        tokens_per_second = measured_tokens / measured_seconds if measured_seconds > 0 else None
        return BenchmarkResult(
            name=spec.name,
            model_path=spec.path,
            status="success",
            error=None,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            measured_steps=measured_steps,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            data_format=data_format,
            samples_loaded=len(rows),
            samples_used=len(dataset),
            total_seconds=total_seconds,
            measured_seconds=measured_seconds,
            seconds_per_step=seconds_per_step,
            steps_per_second=steps_per_second,
            tokens_per_second=tokens_per_second,
            measured_tokens=measured_tokens,
            peak_memory_mb=peak_memory,
            final_loss=final_loss,
            trainable_parameters=trainable,
            total_parameters=total,
            gpu_name=_gpu_name(),
        )
    except Exception as exc:
        return BenchmarkResult(
            name=spec.name,
            model_path=spec.path,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            measured_steps=0,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            data_format=getattr(args, "data_format", "auto"),
            samples_loaded=len(rows),
            samples_used=0,
            total_seconds=time.perf_counter() - started,
            measured_seconds=0.0,
            seconds_per_step=None,
            steps_per_second=None,
            tokens_per_second=None,
            measured_tokens=0,
            peak_memory_mb=None,
            final_loss=None,
            trainable_parameters=None,
            total_parameters=None,
            gpu_name=_gpu_name(),
        )
    finally:
        _cleanup_model(model)


def _write_markdown(path: Path, results: list[BenchmarkResult], args: argparse.Namespace) -> None:
    lines = [
        "# LoRA Training Benchmark",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Dataset: `{args.dataset}`",
        f"GPU: `{_gpu_name() or 'unknown'}`",
        f"nvidia-smi: `{_nvidia_smi_snapshot()}`",
        f"PyTorch: `{torch.__version__}`",
        f"Transformers: `{transformers.__version__}` from `{Path(transformers.__file__).resolve()}`",
        "",
        "Settings:",
        "",
        f"- steps: `{args.steps}`",
        f"- warmup steps: `{args.warmup_steps}`",
        f"- batch size: `{args.batch_size}`",
        f"- gradient accumulation steps: `{args.gradient_accumulation_steps}`",
        f"- max length: `{args.max_length}`",
        f"- data format: `{args.data_format}`",
        f"- LoRA: `r={args.lora_r}`, `alpha={args.lora_alpha}`, `dropout={args.lora_dropout}`",
        "- quantization: `4-bit NF4`, compute dtype `float16`",
        "",
        "| Model | Status | Step s | Tokens/s | Peak VRAM MiB | Final loss | Trainable params | Samples used |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.name,
                    row.status if not row.error else f"{row.status}: {row.error}",
                    f"{row.seconds_per_step:.3f}" if row.seconds_per_step is not None else "",
                    f"{row.tokens_per_second:.1f}" if row.tokens_per_second is not None else "",
                    f"{row.peak_memory_mb:.0f}" if row.peak_memory_mb is not None else "",
                    f"{row.final_loss:.4f}" if row.final_loss is not None else "",
                    str(row.trainable_parameters or ""),
                    str(row.samples_used),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("Model paths:")
    lines.append("")
    for row in results:
        lines.append(f"- `{row.name}`: `{row.model_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="NVARC JSONL or JSONL.GZ dataset path")
    parser.add_argument("--sample-count", type=int, default=256, help="Reservoir sample size before token filtering")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--data-format",
        choices=["auto", "raw", "nvarc-chat"],
        default="auto",
        help="Dataset text format. auto converts legacy rows for grid-token NVARC tokenizers.",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--allow-remote-model-files", action="store_true")
    parser.add_argument("--model", action="append", default=[], help="Model spec NAME=PATH; can repeat")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.steps <= args.warmup_steps:
        raise ValueError("--steps must be greater than --warmup-steps")
    dataset_path = Path(args.dataset)
    rows = _read_nvarc_rows(dataset_path, sample_count=args.sample_count, seed=args.seed)
    specs = _parse_model_specs(args.model)
    if not specs:
        raise ValueError("Pass at least one --model NAME=PATH")

    print(f"Loaded {len(rows)} NVARC prompt/completion rows from {dataset_path}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results: list[BenchmarkResult] = []
    for spec in specs:
        print(f"\n=== Benchmarking {spec.name}: {spec.path} ===", flush=True)
        print(f"GPU before: {_nvidia_smi_snapshot()}", flush=True)
        result = _benchmark_one(args, spec, rows)
        results.append(result)
        print(json.dumps(asdict(result), indent=2), flush=True)

    payload = {
        "run_id": run_id,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "runtime": _runtime_info(),
        "settings": vars(args),
        "results": [asdict(result) for result in results],
    }
    json_path = output_dir / f"lora_training_benchmark_{run_id}.json"
    md_path = output_dir / f"lora_training_benchmark_{run_id}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(md_path, results, args)
    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
