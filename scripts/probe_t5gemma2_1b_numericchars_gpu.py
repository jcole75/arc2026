#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.hf_compat import apply_t5gemma_config_patch
from src.modules.t5gemma_numeric_encoding import build_digits_holdout_source


def _clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _mem_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**3)


def _encode_single_chars(tokenizer, text: str) -> list[int]:
    token_ids: list[int] = []
    for ch in str(text or ""):
        encoded = tokenizer.encode(ch, add_special_tokens=False)
        if encoded:
            token_ids.extend(int(tok) for tok in encoded)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not token_ids or int(token_ids[-1]) != int(eos_id)):
        token_ids.append(int(eos_id))
    return token_ids


def _sample_batch(tokenizer, *, batch_size: int, max_input_length: int, max_target_length: int):
    demo_in = "00\n01"
    demo_out = "00\n11"
    test_in = "10\n01"
    target = "01\n11"
    source = build_digits_holdout_source([(demo_in, demo_out)], test_in)
    prompts = [source] * batch_size
    targets = [target] * batch_size

    model_inputs = tokenizer(
        prompts,
        max_length=max_input_length,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    lbl_ids = [_encode_single_chars(tokenizer, tgt)[:max_target_length] for tgt in targets]
    max_label_len = max(len(row) for row in lbl_ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    labels = []
    for row in lbl_ids:
        padded = row + [pad_id] * (max_label_len - len(row))
        labels.append([(t if t != pad_id else -100) for t in padded])
    model_inputs["labels"] = torch.tensor(labels, dtype=torch.long)
    return {k: v.to("cuda") for k, v in model_inputs.items()}


def _try_train_batch(model, tokenizer, batch_size: int, max_input_length: int, max_target_length: int) -> bool:
    _clear_gpu()
    model.train()
    try:
        inputs = _sample_batch(
            tokenizer,
            batch_size=batch_size,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
        )
        out = model(**inputs)
        loss = out.loss
        loss.backward()
        return True
    except torch.cuda.OutOfMemoryError:
        return False
    finally:
        model.zero_grad(set_to_none=True)
        _clear_gpu()


def _try_eval_batch(model, tokenizer, batch_size: int, max_input_length: int, max_target_length: int) -> bool:
    _clear_gpu()
    model.eval()
    try:
        inputs = _sample_batch(
            tokenizer,
            batch_size=batch_size,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        with torch.inference_mode():
            model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=min(64, max_target_length),
                num_beams=1,
                do_sample=False,
                use_cache=False,
            )
        return True
    except torch.cuda.OutOfMemoryError:
        return False
    finally:
        _clear_gpu()


def _find_largest(try_fn, start: int = 16) -> int:
    if not torch.cuda.is_available():
        return 1
    for batch_size in range(start, 0, -1):
        if try_fn(batch_size):
            return batch_size
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--max-input-length", type=int, default=8192)
    parser.add_argument("--max-target-length", type=int, default=1024)
    args = parser.parse_args()

    apply_t5gemma_config_patch("probe_t5gemma2_1b_numericchars_gpu")

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    print(f"model={args.model_path}")
    print(f"device={'cuda' if torch.cuda.is_available() else 'cpu'} dtype={dtype}")
    print(f"max_input_length={args.max_input_length} max_target_length={args.max_target_length}")

    train_bs = _find_largest(
        lambda bs: _try_train_batch(model, tokenizer, bs, args.max_input_length, args.max_target_length),
        start=8,
    )
    eval_bs = _find_largest(
        lambda bs: _try_eval_batch(model, tokenizer, bs, args.max_input_length, args.max_target_length),
        start=32,
    )

    print(f"train_peak_gb={_mem_gb():.2f}")
    print(f"TRAIN_BATCH_SIZE={train_bs}")
    print(f"EVAL_BATCH_SIZE={eval_bs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
