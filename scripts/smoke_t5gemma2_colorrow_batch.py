#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.hf_compat import apply_t5gemma_config_patch  # noqa: E402
from src.modules.hf_pretraining import load_hf_pretraining_records  # noqa: E402


def _parse_batches(text: str) -> list[int]:
    values: list[int] = []
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        values.append(max(1, int(part)))
    return values


def _encode_single_chars(tokenizer: Any, text: str, max_length: int) -> list[int]:
    token_ids: list[int] = []
    for ch in str(text or ""):
        encoded = tokenizer.encode(ch, add_special_tokens=False)
        if encoded:
            token_ids.extend(int(tok) for tok in encoded)
        if len(token_ids) >= max_length:
            break
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and len(token_ids) < max_length:
        token_ids.append(int(eos_id))
    return token_ids[:max_length]


def _left_truncate_token_ids(ids: list[int], max_length: int) -> list[int]:
    if len(ids) <= max_length:
        return ids
    return ids[-max_length:]


def _prepare_examples(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_input_length: int,
    max_target_length: int,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for rec in records:
        prompt = str(rec.get("prompt") or "")
        target = str(rec.get("correct_answer") or "")
        input_ids = tokenizer.encode(prompt, add_special_tokens=True)
        input_ids = _left_truncate_token_ids([int(tok) for tok in input_ids], max_input_length)
        labels = _encode_single_chars(tokenizer, target, max_target_length)
        if not input_ids or not labels:
            continue
        examples.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
                "input_len": len(input_ids),
                "target_len": len(labels),
            }
        )
    examples.sort(key=lambda item: (item["input_len"] + item["target_len"], item["input_len"]), reverse=True)
    return examples


def _batchify(examples: list[dict[str, Any]], batch_size: int, pad_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    selected = examples[:batch_size]
    max_input = max(len(item["input_ids"]) for item in selected)
    max_target = max(len(item["labels"]) for item in selected)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []
    for item in selected:
        in_pad = max_input - len(item["input_ids"])
        tg_pad = max_target - len(item["labels"])
        input_ids.append(item["input_ids"] + [pad_id] * in_pad)
        attention_mask.append(item["attention_mask"] + [0] * in_pad)
        labels.append(item["labels"] + [-100] * tg_pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def _cuda_clear() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _gb(value: int) -> float:
    return float(value) / float(1024**3)


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test T5Gemma2 color_row pretraining batch sizes.")
    parser.add_argument("--model-path", default="mindware/t5gemma2-1b-1b-custom-numericchars-dropvision")
    parser.add_argument("--dataset", default="mindware/nvarc-augmented-rebuilt-v2-balanced")
    parser.add_argument("--records", type=int, default=2048)
    parser.add_argument("--max-input-length", type=int, default=1200)
    parser.add_argument("--max-target-length", type=int, default=1024)
    parser.add_argument("--batches", default="16,32,48,64,80,96,112,128")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this smoke test.")

    apply_t5gemma_config_patch("smoke_t5gemma2_colorrow_batch")

    from peft import LoraConfig, TaskType, get_peft_model
    from torch.optim import AdamW
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    rng = random.Random(args.seed)
    records, meta = load_hf_pretraining_records(
        {
            "enabled": True,
            "dataset_name": args.dataset,
            "split": "train",
            "arc_source": "nvarc_messages",
            "non_arc_fraction": 0.0,
            "streaming": True,
            "shuffle_buffer_size": 4096,
            "seed": args.seed,
            "support_pair_mode": "color_row",
            "max_support_pairs": -1,
        },
        record_limit=args.records,
        rng=rng,
        verbose=True,
    )

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_path,
        dtype=dtype,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    model.to("cuda")
    model.train()

    examples = _prepare_examples(
        records,
        tokenizer,
        max_input_length=args.max_input_length,
        max_target_length=args.max_target_length,
    )
    if not examples:
        raise SystemExit("No tokenized examples available.")

    lengths = [(item["input_len"], item["target_len"]) for item in examples]
    max_batch = max(_parse_batches(args.batches))
    if len(examples) < max_batch:
        raise SystemExit(f"Need at least {max_batch} examples; got {len(examples)}")

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    device = torch.device("cuda")
    results: list[dict[str, Any]] = []
    print(
        "SMOKE_CONFIG "
        + json.dumps(
            {
                "model_path": args.model_path,
                "dataset": args.dataset,
                "records": len(records),
                "tokenized_examples": len(examples),
                "max_input_length": args.max_input_length,
                "max_target_length": args.max_target_length,
                "dtype": str(dtype),
                "pretraining_meta": meta,
                "longest_input": max(inp for inp, _ in lengths),
                "longest_target": max(tgt for _, tgt in lengths),
                "top32_avg_input": sum(inp for inp, _ in lengths[:32]) / min(32, len(lengths)),
                "top32_avg_target": sum(tgt for _, tgt in lengths[:32]) / min(32, len(lengths)),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    for batch_size in _parse_batches(args.batches):
        _cuda_clear()
        optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5)
        status = "ok"
        error = ""
        start = time.time()
        try:
            batch = _batchify(examples, batch_size, pad_id, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError as exc:
            status = "oom"
            error = str(exc).splitlines()[0]
            torch.cuda.empty_cache()
        except Exception as exc:  # pragma: no cover - smoke diagnostic
            status = "error"
            error = repr(exc)
        elapsed = time.time() - start
        allocated = _gb(torch.cuda.max_memory_allocated())
        reserved = _gb(torch.cuda.max_memory_reserved())
        row = {
            "batch_size": batch_size,
            "status": status,
            "seconds": elapsed,
            "examples_per_second": (batch_size / elapsed) if elapsed > 0 and status == "ok" else 0.0,
            "peak_allocated_gb": allocated,
            "peak_reserved_gb": reserved,
            "error": error,
        }
        results.append(row)
        print("SMOKE_RESULT " + json.dumps(row, sort_keys=True), flush=True)
        del optimizer
        _cuda_clear()
        if status == "oom":
            break

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps({"config": vars(args), "results": results}, indent=2) + "\n")
    return 0 if results and results[-1]["status"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
