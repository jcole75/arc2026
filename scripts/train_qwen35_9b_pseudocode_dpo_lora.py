#!/usr/bin/env python3
"""Continue the verified pseudocode SFT adapter with a bounded DPO gate."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

try:
    from train_qwen35_arc_text_lora import _enable_checkpointing, _load_qwen_model
except ModuleNotFoundError:
    from scripts.train_qwen35_arc_text_lora import _enable_checkpointing, _load_qwen_model


SCHEMA = "qwen35-9b-pseudocode-dpo-lora-v1"


@dataclass(frozen=True)
class Sequence:
    input_ids: list[int]
    prompt_tokens: int


@dataclass(frozen=True)
class Pair:
    task_id: str
    chosen: Sequence
    rejected: Sequence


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
    seen = set()
    for index, row in enumerate(rows):
        chosen = row.get("chosen_verification") or {}
        rejected = row.get("rejected_verification") or {}
        task_id = row.get("task_id")
        if (
            row.get("schema") != "qwen-pseudocode-code-dpo-pairs-v1"
            or not isinstance(task_id, str)
            or not isinstance(row.get("prompt"), str)
            or not isinstance(row.get("chosen"), str)
            or not isinstance(row.get("rejected"), str)
            or chosen.get("all_exact") is not True
            or rejected.get("execution_ok") is not True
            or rejected.get("all_training_exact") is not False
            or rejected.get("query_labels_used") is not False
        ):
            raise ValueError(f"invalid DPO pair at row {index}")
        if task_id in seen:
            raise ValueError(f"duplicate task pair: {task_id}")
        seen.add(task_id)
    if len(rows) < 5:
        raise ValueError("at least five preference pairs are required")
    return rows


def tokenize_sequence(tokenizer: Any, prompt: str, answer: str, max_length: int) -> Sequence:
    prefix = (
        "<|im_start|>system\nYou solve ARC tasks by inferring one general executable rule.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    )
    suffix = answer + "<|im_end|>"
    prefix_ids = list(tokenizer(prefix, add_special_tokens=False)["input_ids"])
    input_ids = prefix_ids + list(tokenizer(suffix, add_special_tokens=False)["input_ids"])
    if len(input_ids) > max_length:
        raise ValueError(f"sequence exceeds {max_length} tokens: {len(input_ids)}")
    return Sequence(input_ids=input_ids, prompt_tokens=len(prefix_ids))


def encode_pairs(tokenizer: Any, rows: list[dict[str, Any]], max_length: int) -> list[Pair]:
    return [
        Pair(
            task_id=row["task_id"],
            chosen=tokenize_sequence(tokenizer, row["prompt"], row["chosen"], max_length),
            rejected=tokenize_sequence(tokenizer, row["prompt"], row["rejected"], max_length),
        )
        for row in rows
    ]


def completion_logp(model: Any, sequence: Sequence, pad_token_id: int, device: torch.device) -> torch.Tensor:
    ids = torch.tensor([sequence.input_ids], dtype=torch.long, device=device)
    attention = torch.ones_like(ids)
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
    token_logps = torch.gather(
        F.log_softmax(logits[:, :-1, :], dim=-1), 2, ids[:, 1:].unsqueeze(-1)
    ).squeeze(-1)
    return token_logps[0, sequence.prompt_tokens - 1 :].sum()


@torch.no_grad()
def cache_reference(model: Any, pairs: list[Pair], pad_token_id: int, device: torch.device, progress: Path) -> dict[str, tuple[float, float]]:
    model.eval()
    result = {}
    started = time.perf_counter()
    for index, pair in enumerate(pairs, 1):
        chosen = completion_logp(model, pair.chosen, pad_token_id, device)
        rejected = completion_logp(model, pair.rejected, pad_token_id, device)
        result[pair.task_id] = (float(chosen.float().cpu()), float(rejected.float().cpu()))
        atomic_json(progress, {"status": "running", "phase": "reference_cache", "pair": index, "pairs": len(pairs), "task_id": pair.task_id, "elapsed_seconds": time.perf_counter() - started})
    return result


@torch.no_grad()
def metrics(model: Any, pairs: list[Pair], reference: dict[str, tuple[float, float]], pad_token_id: int, device: torch.device) -> dict[str, Any]:
    model.eval()
    relative = []
    for pair in pairs:
        chosen = float(completion_logp(model, pair.chosen, pad_token_id, device).float().cpu())
        rejected = float(completion_logp(model, pair.rejected, pad_token_id, device).float().cpu())
        ref_chosen, ref_rejected = reference[pair.task_id]
        relative.append((chosen - rejected) - (ref_chosen - ref_rejected))
    return {
        "pairs": len(pairs),
        "reference_relative_accuracy": sum(value > 0 for value in relative) / len(relative),
        "mean_reference_relative_margin": sum(relative) / len(relative),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--progress-path", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--max-updates", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--sft-weight", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    if min(args.max_updates, args.gradient_accumulation, args.max_length) <= 0:
        raise SystemExit("training counts and max length must be positive")
    rows = load_rows(args.pairs)
    plan = json.loads(args.plan.read_text())
    forbidden = set(plan.get("benchmark_excluded_task_ids") or [])
    task_ids = {row["task_id"] for row in rows}
    if forbidden & task_ids:
        raise SystemExit("benchmark task leaked into preference pairs")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pairs = encode_pairs(tokenizer, rows, args.max_length)
    ordered = sorted(pairs, key=lambda pair: pair.task_id)
    validation = ordered[::5]
    validation_ids = {pair.task_id for pair in validation}
    training = [pair for pair in ordered if pair.task_id not in validation_ids]
    preflight = {
        "status": "PASS",
        "pairs": len(pairs),
        "training_pairs": len(training),
        "validation_pairs": len(validation),
        "longest_tokens": max(max(len(pair.chosen.input_ids), len(pair.rejected.input_ids)) for pair in pairs),
        "benchmark_overlap": sorted(forbidden & task_ids),
        "query_labels_used_for_negative_selection": False,
    }
    print(json.dumps({"event": "preflight", **preflight}, sort_keys=True), flush=True)
    if args.preflight_only:
        return 0
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    base, tokenizer = _load_qwen_model(args.model_path, trust_remote_code=args.trust_remote_code)
    base.to(device)
    from peft import PeftModel

    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=True)
    reference = cache_reference(model, pairs, int(tokenizer.pad_token_id), device, args.progress_path)
    before = metrics(model, validation, reference, int(tokenizer.pad_token_id), device)
    _enable_checkpointing(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=0.0)
    schedule = training[:]
    random.Random(args.seed).shuffle(schedule)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    trace = []
    started = time.perf_counter()
    microbatch = 0
    for update in range(1, args.max_updates + 1):
        losses = []
        accuracies = []
        for accumulation in range(args.gradient_accumulation):
            pair = schedule[microbatch % len(schedule)]
            microbatch += 1
            chosen = completion_logp(model, pair.chosen, int(tokenizer.pad_token_id), device)
            rejected = completion_logp(model, pair.rejected, int(tokenizer.pad_token_id), device)
            ref_chosen, ref_rejected = reference[pair.task_id]
            margin = (chosen - rejected) - (ref_chosen - ref_rejected)
            chosen_tokens = len(pair.chosen.input_ids) - pair.chosen.prompt_tokens
            dpo = -F.logsigmoid(args.beta * margin)
            sft = -chosen / chosen_tokens
            loss = dpo + args.sft_weight * sft
            (loss / args.gradient_accumulation).backward()
            losses.append(float(loss.detach().float().cpu()))
            accuracies.append(float(margin.detach().float().cpu()) > 0)
            atomic_json(args.progress_path, {"status": "running", "phase": "dpo_microbatch", "update": update, "max_updates": args.max_updates, "accumulation": accumulation + 1, "task_id": pair.task_id, "loss": losses[-1], "elapsed_seconds": time.perf_counter() - started})
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        row = {"update": update, "loss": sum(losses) / len(losses), "relative_accuracy": sum(accuracies) / len(accuracies)}
        trace.append(row)
        print(json.dumps({"event": "optimizer_update", **row}, sort_keys=True), flush=True)
        if update in {4, args.max_updates}:
            checkpoint = args.output_dir / f"checkpoint-{update:04d}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)

    after = metrics(model, validation, reference, int(tokenizer.pad_token_id), device)
    model.save_pretrained(args.output_dir / "adapter")
    tokenizer.save_pretrained(args.output_dir / "adapter")
    receipt = {
        "schema": SCHEMA,
        "status": "complete",
        "inputs": {"pairs_sha256": sha256_file(args.pairs), "plan_sha256": sha256_file(args.plan), "adapter_path": str(Path(args.adapter_path).resolve())},
        "preflight": preflight,
        "training_task_ids": [pair.task_id for pair in training],
        "validation_task_ids": [pair.task_id for pair in validation],
        "hyperparameters": {"max_updates": args.max_updates, "gradient_accumulation": args.gradient_accumulation, "learning_rate": args.learning_rate, "beta": args.beta, "sft_weight": args.sft_weight, "seed": args.seed},
        "validation_before": before,
        "validation_after": after,
        "trace": trace,
        "elapsed_seconds": time.perf_counter() - started,
        "benchmark_overlap": sorted(forbidden & task_ids),
        "query_labels_used_for_negative_selection": False,
    }
    atomic_json(args.output_dir / "TRAINING_COMPLETE.json", receipt)
    atomic_json(args.progress_path, {"status": "complete", "phase": "artifact_promoted", "output_dir": str(args.output_dir), "validation": after})
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
