#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.hf_compat import apply_t5gemma_config_patch, load_auto_tokenizer_with_local_fallback


def _clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024**3))


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _payload_ids(tokenizer) -> list[int]:
    ids: list[int] = []
    for token in "0123456789":
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            ids.append(int(token_id))
    if not ids:
        ids = list(range(4, 14))
    return ids


def _make_batch(tokenizer, *, batch_size: int, input_len: int, target_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    payload = torch.tensor(_payload_ids(tokenizer), dtype=torch.long)
    input_ids = payload.repeat((batch_size, (input_len // len(payload)) + 1))[:, :input_len]
    labels = payload.repeat((batch_size, (target_len // len(payload)) + 1))[:, :target_len]
    if target_len > 0:
        labels[:, -1] = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1)
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": torch.ones((batch_size, input_len), dtype=torch.long, device=device),
        "labels": labels.to(device),
    }


def _load_model(args: argparse.Namespace):
    apply_t5gemma_config_patch("probe_t5gemma_9b2b_fullft_batch")
    from transformers import AutoModelForSeq2SeqLM

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = load_auto_tokenizer_with_local_fallback(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map={"": 0} if torch.cuda.is_available() else None,
    )
    model.train()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    for param in model.parameters():
        param.requires_grad_(True)
    return model, tokenizer, dtype


def _make_optimizer(args: argparse.Namespace, model):
    params = [param for param in model.parameters() if param.requires_grad]
    if args.optimizer == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(
            params,
            lr=args.learning_rate,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    if args.optimizer == "sgd":
        return torch.optim.SGD(params, lr=args.learning_rate)
    return torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay, fused=False)


def run_probe(args: argparse.Namespace) -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"ok": False, "error": "CUDA is not available"}
    started = time.time()
    _clear_gpu()
    try:
        model, tokenizer, dtype = _load_model(args)
        optimizer = _make_optimizer(args, model)
        batch = _make_batch(
            tokenizer,
            batch_size=args.batch_size,
            input_len=args.max_input_length,
            target_len=args.max_target_length,
            device=torch.device("cuda"),
        )
        _sync()
        train_started = time.time()
        losses: list[float] = []
        for _ in range(max(1, args.steps)):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        _sync()
        train_seconds = time.time() - train_started
        total_tokens = int(args.batch_size * (args.max_input_length + args.max_target_length) * max(1, args.steps))
        return {
            "ok": True,
            "optimizer": args.optimizer,
            "batch_size": args.batch_size,
            "steps": max(1, args.steps),
            "max_input_length": args.max_input_length,
            "max_target_length": args.max_target_length,
            "total_tokens": total_tokens,
            "train_seconds": train_seconds,
            "tokens_per_second": total_tokens / train_seconds if train_seconds > 0 else None,
            "peak_gb": _peak_gb(),
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "dtype": str(dtype),
            "wall_seconds_including_load": time.time() - started,
        }
    except torch.cuda.OutOfMemoryError as exc:
        return {
            "ok": False,
            "optimizer": args.optimizer,
            "batch_size": args.batch_size,
            "max_input_length": args.max_input_length,
            "max_target_length": args.max_target_length,
            "peak_gb": _peak_gb(),
            "error": f"CUDA OOM: {exc}",
            "wall_seconds_including_load": time.time() - started,
        }
    except Exception as exc:
        return {
            "ok": False,
            "optimizer": args.optimizer,
            "batch_size": args.batch_size,
            "max_input_length": args.max_input_length,
            "max_target_length": args.max_target_length,
            "peak_gb": _peak_gb(),
            "error": repr(exc),
            "wall_seconds_including_load": time.time() - started,
        }
    finally:
        _clear_gpu()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--max-input-length", type=int, default=8192)
    parser.add_argument("--max-target-length", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--optimizer", choices=["adafactor", "adamw", "sgd"], default="adafactor")
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.set_defaults(gradient_checkpointing=True)
    args = parser.parse_args()

    result = run_probe(args)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
