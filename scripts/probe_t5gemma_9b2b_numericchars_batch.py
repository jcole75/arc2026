#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.hf_compat import apply_t5gemma_config_patch


def _clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**3)


def _make_batch(
    *,
    batch_size: int,
    input_len: int,
    target_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    vocab_payload = torch.arange(3, 13, dtype=torch.long)
    input_ids = vocab_payload.repeat((batch_size, (input_len // len(vocab_payload)) + 1))[:, :input_len]
    labels = vocab_payload.repeat((batch_size, (target_len // len(vocab_payload)) + 1))[:, :target_len]
    if target_len > 0:
        labels[:, -1] = 1
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": torch.ones((batch_size, input_len), dtype=torch.long, device=device),
        "labels": labels.to(device),
    }


def _load_model(args: argparse.Namespace):
    apply_t5gemma_config_patch("probe_t5gemma_9b2b_numericchars_batch")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
        quantization_config=quantization_config,
        device_map={"": 0} if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    return model, tokenizer, dtype


def _try_train(model, args: argparse.Namespace, batch_size: int) -> tuple[bool, float, str]:
    _clear_gpu()
    model.train()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    optimizer = None
    try:
        batch = _make_batch(
            batch_size=batch_size,
            input_len=args.max_input_length,
            target_len=args.max_target_length,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        trainable = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return True, _peak_gb(), f"loss={float(loss.detach().cpu()):.4f}"
    except torch.cuda.OutOfMemoryError as exc:
        return False, _peak_gb(), f"oom={exc}"
    finally:
        if optimizer is not None:
            del optimizer
        model.zero_grad(set_to_none=True)
        _clear_gpu()


def _try_eval(model, args: argparse.Namespace, batch_size: int) -> tuple[bool, float, str]:
    _clear_gpu()
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    try:
        batch = _make_batch(
            batch_size=batch_size,
            input_len=args.max_input_length,
            target_len=max(1, args.max_target_length),
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        with torch.inference_mode():
            out = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=args.max_generation_length,
                min_new_tokens=args.max_generation_length,
                num_beams=1,
                do_sample=False,
                use_cache=True,
                pad_token_id=0,
                eos_token_id=None,
                forced_eos_token_id=None,
            )
        return True, _peak_gb(), f"shape={tuple(out.shape)}"
    except torch.cuda.OutOfMemoryError as exc:
        return False, _peak_gb(), f"oom={exc}"
    finally:
        _clear_gpu()


def _find_largest(label: str, start: int, fn) -> int:
    best = 1
    for batch_size in range(start, 0, -1):
        ok, peak, detail = fn(batch_size)
        print(f"{label}_batch={batch_size} ok={ok} peak_gb={peak:.2f} {detail}", flush=True)
        if ok:
            best = batch_size
            break
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--max-input-length", type=int, default=2048)
    parser.add_argument("--max-target-length", type=int, default=1024)
    parser.add_argument("--max-generation-length", type=int, default=1024)
    parser.add_argument("--train-start", type=int, default=4)
    parser.add_argument("--eval-start", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--attn-implementation", default="sdpa")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is not available; batch probe cannot validate GPU memory.", flush=True)
        return 1

    model, tokenizer, dtype = _load_model(args)
    del tokenizer
    print(f"model={args.model_path}", flush=True)
    print(f"dtype={dtype} lora_r={args.lora_r} lora_alpha={args.lora_alpha}", flush=True)
    print(
        f"context: input={args.max_input_length} target={args.max_target_length} "
        f"generation={args.max_generation_length} use_cache=true",
        flush=True,
    )

    train_bs = _find_largest("train", args.train_start, lambda bs: _try_train(model, args, bs))
    eval_bs = _find_largest("eval", args.eval_start, lambda bs: _try_eval(model, args, bs))
    print(f"RECOMMENDED_TRAIN_BATCH_SIZE={train_bs}", flush=True)
    print(f"RECOMMENDED_EVAL_BATCH_SIZE={eval_bs}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
