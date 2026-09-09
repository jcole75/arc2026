#!/usr/bin/env python3
"""Train a bounded assistant-only Qwen3.5-9B LoRA on verified ARC trajectories."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

try:
    from train_qwen35_arc_text_lora import (
        _enable_checkpointing,
        _language_linear_target_modules,
        _load_qwen_model,
        _move_batch,
    )
except ModuleNotFoundError:
    from scripts.train_qwen35_arc_text_lora import (
        _enable_checkpointing,
        _language_linear_target_modules,
        _load_qwen_model,
        _move_batch,
    )


SCHEMA = "qwen35-9b-pseudocode-distill-lora-v1"


@dataclass(frozen=True)
class Example:
    task_id: str
    input_ids: list[int]
    labels: list[int]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty SFT corpus")
    for index, row in enumerate(rows):
        messages = row.get("messages")
        verification = row.get("verification") or {}
        if (
            row.get("schema") not in {
                "qwen-pseudocode-code-distill-corpus-v1",
                "qwen-reasoning-pseudocode-code-distill-corpus-v2",
            }
            or not isinstance(row.get("task_id"), str)
            or not isinstance(messages, list)
            or len(messages) != 2
            or [message.get("role") for message in messages] != ["user", "assistant"]
            or verification.get("all_exact") is not True
            or verification.get("query_outputs_present_in_sandbox") is not False
        ):
            raise ValueError(f"row {index} violates verified trajectory contract")
        assistant = messages[1].get("content")
        if not isinstance(assistant, str) or "PSEUDOCODE\n" not in assistant or "\nPYTHON\n```python\n" not in assistant:
            raise ValueError(f"row {index} has invalid assistant target")
    return rows


def encode_rows(tokenizer: Any, rows: list[dict[str, Any]], max_length: int) -> tuple[list[Example], dict[str, int]]:
    examples = []
    skipped_long = 0
    for row in rows:
        user = row["messages"][0]["content"]
        assistant = row["messages"][1]["content"]
        prefix = (
            "<|im_start|>system\nYou solve ARC tasks by inferring one general executable rule.<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        )
        suffix = assistant + "<|im_end|>"
        prefix_ids = list(tokenizer(prefix, add_special_tokens=False)["input_ids"])
        suffix_ids = list(tokenizer(suffix, add_special_tokens=False)["input_ids"])
        ids = prefix_ids + suffix_ids
        if len(ids) > max_length:
            skipped_long += 1
            continue
        examples.append(Example(row["task_id"], ids, [-100] * len(prefix_ids) + suffix_ids))
    return examples, {"rows": len(rows), "kept": len(examples), "skipped_long": skipped_long}


def collate(rows: list[Example], pad_token_id: int) -> dict[str, torch.Tensor]:
    length = max(len(row.input_ids) for row in rows)
    input_ids = torch.full((len(rows), length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), length), dtype=torch.long)
    labels = torch.full((len(rows), length), -100, dtype=torch.long)
    for index, row in enumerate(rows):
        size = len(row.input_ids)
        input_ids[index, :size] = torch.tensor(row.input_ids)
        attention_mask[index, :size] = 1
        labels[index, :size] = torch.tensor(row.labels)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--adapter-path", type=Path, default=None,
        help="Continue training an existing LoRA adapter instead of initializing a new one.",
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--max-updates", type=int, default=20)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if min(args.max_updates, args.gradient_accumulation, args.lora_r, args.lora_alpha) <= 0:
        raise SystemExit("training counts and LoRA dimensions must be positive")
    plan = json.loads(args.plan.read_text())
    if plan.get("schema") != "qwen35-9b-pseudocode-code-distillation-v1":
        raise SystemExit("unexpected distillation plan")
    rows = load_rows(args.corpus)
    benchmark_ids = set(plan["benchmark_excluded_task_ids"])
    corpus_ids = {row["task_id"] for row in rows}
    if benchmark_ids & corpus_ids:
        raise SystemExit("benchmark task leaked into training corpus")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True)
    model, tokenizer = _load_qwen_model(args.model_path, trust_remote_code=args.trust_remote_code)
    examples, stats = encode_rows(tokenizer, rows, args.max_length)
    if not examples:
        raise RuntimeError(f"no examples after tokenization: {stats}")
    random.Random(args.seed).shuffle(examples)
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    initial_adapter = None
    if args.adapter_path is not None:
        weights = args.adapter_path / "adapter_model.safetensors"
        config = args.adapter_path / "adapter_config.json"
        if not weights.is_file() or not config.is_file():
            raise SystemExit("--adapter-path must contain adapter_model.safetensors and adapter_config.json")
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
        initial_adapter = {
            "path": str(args.adapter_path.resolve()),
            "weights_sha256": sha256_file(weights),
            "config_sha256": sha256_file(config),
        }
    else:
        targets = _language_linear_target_modules(model)
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
                target_modules=targets,
            ),
        )
    model.to(torch.device("cuda"))
    _enable_checkpointing(model)
    loader = DataLoader(
        examples,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, int(tokenizer.pad_token_id)),
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    total_batches = args.max_updates * args.gradient_accumulation
    started = time.perf_counter()
    update = 0
    batch_count = 0
    tokens_seen = 0
    losses = []
    model.train()
    optimizer.zero_grad(set_to_none=True)
    while update < args.max_updates:
        for batch in loader:
            batch = _move_batch(batch, torch.device("cuda"))
            tokens_seen += int(batch["attention_mask"].sum())
            result = model(**batch)
            loss = result.loss / args.gradient_accumulation
            loss.backward()
            batch_count += 1
            losses.append(float(result.loss.detach().float().cpu()))
            if batch_count % args.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                print(json.dumps({
                    "update": update,
                    "max_updates": args.max_updates,
                    "loss": sum(losses[-args.gradient_accumulation :]) / args.gradient_accumulation,
                    "tokens_seen": tokens_seen,
                    "elapsed_seconds": time.perf_counter() - started,
                }), flush=True)
                if update in {5, 10, args.max_updates}:
                    checkpoint = args.output_dir / f"checkpoint-{update:04d}"
                    model.save_pretrained(checkpoint)
                    tokenizer.save_pretrained(checkpoint)
                    atomic_json(checkpoint / "receipt.json", {"schema": SCHEMA, "update": update})
            if update >= args.max_updates or batch_count >= total_batches:
                break

    model.save_pretrained(args.output_dir / "adapter")
    tokenizer.save_pretrained(args.output_dir / "adapter")
    receipt = {
        "schema": SCHEMA,
        "status": "complete",
        "model_path": str(Path(args.model_path).resolve()),
        "initial_adapter": initial_adapter,
        "corpus": {"path": str(args.corpus.resolve()), "sha256": sha256_file(args.corpus)},
        "plan": {"path": str(args.plan.resolve()), "sha256": sha256_file(args.plan)},
        "benchmark_overlap": sorted(benchmark_ids & corpus_ids),
        "task_count": len(corpus_ids),
        "examples": stats,
        "max_updates": args.max_updates,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "tokens_seen": tokens_seen,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(args.output_dir / "TRAINING_COMPLETE.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
