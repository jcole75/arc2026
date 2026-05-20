#!/usr/bin/env python3
"""Train Qwen 3.5 text-only LoRA on NVARC rows and run held-out eval samples."""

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


import unsloth  # isort: skip  # Must import before transformers/torch patch targets.
from unsloth import FastLanguageModel  # isort: skip

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark_unsloth_lora_training import (  # noqa: E402
    DEFAULT_DATASET,
    _collate,
    _count_parameters,
    _gpu_name,
    _kernel_runtime,
    _nvidia_smi_snapshot,
    _read_nvarc_rows,
    _tokenize_rows,
)
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.modules.arc_multimodal import parse_legacy_answer_grid  # noqa: E402


DEFAULT_MODEL = "/media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b"
DEFAULT_OUTPUT_DIR = Path("benchmark_results") / "qwen35_text_train_eval"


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


@dataclass
class TrainEvalResult:
    name: str
    status: str
    error: str | None
    model_path: str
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


def _split_rows(
    rows: list[dict[str, str]],
    *,
    train_count: int,
    eval_count: int,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    shuffled = list(rows)
    random.Random(seed + 17).shuffle(shuffled)
    eval_rows = shuffled[:eval_count]
    train_rows = shuffled[eval_count : eval_count + train_count]
    return train_rows, eval_rows


def _clean_prediction(text: str) -> str:
    clean = str(text)
    for marker in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
        if marker in clean:
            clean = clean.split(marker, 1)[0]
    if "toutput1" in clean.lower():
        idx = clean.lower().find("toutput1")
        clean = clean[idx + len("toutput1") :]
    return clean.strip()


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
    with suppress(Exception):
        model = FastLanguageModel.for_inference(model)
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        with suppress(Exception):
            model.config.use_cache = True

    predictions: list[EvalPrediction] = []
    eval_max_input_length = int(getattr(args, "eval_max_input_length", 0) or args.max_length)
    for idx, row in enumerate(eval_rows, start=1):
        encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=True)
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        if prompt_tokens > eval_max_input_length:
            continue
        model_inputs = {key: value.to("cuda", non_blocking=True) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **model_inputs,
                max_new_tokens=args.eval_max_new_tokens,
                do_sample=args.eval_temperature > 0,
                temperature=args.eval_temperature if args.eval_temperature > 0 else None,
                top_p=args.eval_top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[0, prompt_tokens:]
        raw_prediction = tokenizer.decode(new_tokens, skip_special_tokens=False)
        clean_prediction = _clean_prediction(raw_prediction)
        predicted_grid = parse_legacy_answer_grid(clean_prediction) or parse_legacy_answer_grid(raw_prediction)
        target_grid = parse_legacy_answer_grid(row["answer"])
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
            )
        )
    return predictions


def _train_and_eval(  # noqa: PLR0912
    args: argparse.Namespace,
    train_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
) -> TrainEvalResult:
    started = time.perf_counter()
    model = None
    try:
        model_kwargs: dict[str, Any] = {}
        if args.attn_implementation:
            model_kwargs["attn_implementation"] = args.attn_implementation

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_path,
            max_seq_length=args.max_length,
            dtype=None,
            load_in_4bit=True,
            trust_remote_code=args.trust_remote_code,
            local_files_only=not args.allow_remote_model_files,
            use_gradient_checkpointing="unsloth",
            **model_kwargs,
        )
        if hasattr(tokenizer, "tokenizer"):
            tokenizer = tokenizer.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        if tokenizer.pad_token_id is None:
            raise RuntimeError("Tokenizer has no pad/eos/unk token")

        dataset = _tokenize_rows(tokenizer, train_rows, max_length=args.max_length)
        if len(dataset) < max(args.batch_size, 2):
            raise RuntimeError(f"Only {len(dataset)} train rows fit max_length={args.max_length}")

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
            batch = {key: value.to("cuda", non_blocking=True) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            final_loss = float(outputs.loss.detach().float().cpu().item())
            loss_trace.append({"step": step + 1, "loss": final_loss, "tokens": batch_tokens})
            if args.log_every_steps and (step + 1) % args.log_every_steps == 0:
                print(f"{args.name} step {step + 1}/{args.steps} loss={final_loss:.4f} tokens={batch_tokens}", flush=True)
            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step >= args.warmup_steps:
                measured_tokens += batch_tokens

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if measured_started is not None:
            measured_seconds = time.perf_counter() - measured_started
        else:
            measured_seconds = time.perf_counter() - started
        measured_steps = max(0, args.steps - args.warmup_steps)
        peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None

        eval_error: str | None = None
        try:
            eval_predictions = _generate_eval_predictions(
                model=model,
                tokenizer=tokenizer,
                eval_rows=eval_rows,
                args=args,
            )
        except Exception as exc:  # noqa: BLE001
            eval_predictions = []
            eval_error = f"{type(exc).__name__}: {exc}"
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_seconds = time.perf_counter() - started
        loss_values = [float(item["loss"]) for item in loss_trace]
        first_losses = loss_values[:10]
        last_losses = loss_values[-10:]
        return TrainEvalResult(
            name=args.name,
            status="success" if eval_error is None else "train_success_eval_failed",
            error=eval_error,
            model_path=args.model_path,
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
            name=args.name,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            model_path=args.model_path,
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


def _write_markdown(path: Path, result: TrainEvalResult, args: argparse.Namespace) -> None:
    parse_rate = result.eval_parse_ok / result.eval_rows_generated if result.eval_rows_generated else 0.0
    exact_rate = result.eval_exact_grid_matches / result.eval_rows_generated if result.eval_rows_generated else 0.0
    lines = [
        "# Qwen 3.5 Text LoRA Train/Eval Sample",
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
        f"- max length: `{args.max_length}`",
        f"- train sample count: `{args.train_sample_count}`",
        f"- eval sample count: `{args.eval_sample_count}`",
        "",
    ]
    if result.error:
        lines.extend(["Error:", "", "```text", result.error, "```", ""])
    lines.extend(["Eval samples:", ""])
    for pred in result.eval_predictions[: args.eval_report_count]:
        lines.extend(
            [
                f"## Eval {pred.index}: `{pred.puzzle_name or 'unknown'}`",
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
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--eval-report-count", type=int, default=8)
    parser.add_argument("--eval-max-new-tokens", type=int, default=512)
    parser.add_argument("--eval-max-input-length", type=int, default=0)
    parser.add_argument("--eval-temperature", type=float, default=0.0)
    parser.add_argument("--eval-top-p", type=float, default=1.0)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--allow-remote-model-files", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--name", default="qwen35_text_train_eval")
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--log-every-steps", type=int, default=0)
    parser.add_argument("--attn-implementation", default="")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.steps <= args.warmup_steps:
        raise ValueError("--steps must be greater than --warmup-steps")
    total_rows = args.train_sample_count + args.eval_sample_count
    rows = _read_nvarc_rows(Path(args.dataset), sample_count=total_rows, seed=args.seed)
    train_rows, eval_rows = _split_rows(
        rows,
        train_count=args.train_sample_count,
        eval_count=args.eval_sample_count,
        seed=args.seed,
    )
    print(
        f"Loaded {len(rows)} rows: train={len(train_rows)}, eval={len(eval_rows)} from {args.dataset}",
        flush=True,
    )
    print(f"GPU before: {_nvidia_smi_snapshot()}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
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
            "unsloth": getattr(unsloth, "__version__", "unknown"),
            "kernels": _kernel_runtime(),
        },
        "settings": vars(args),
        "results": [asdict(result)],
    }
    json_path = output_dir / f"qwen35_text_train_eval_{run_id}.json"
    md_path = output_dir / f"qwen35_text_train_eval_{run_id}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(md_path, result, args)
    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
