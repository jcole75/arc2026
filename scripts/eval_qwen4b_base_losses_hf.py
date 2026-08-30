#!/usr/bin/env python3
"""Evaluate frozen Qwen3-4B checkpoints on matched ARC chat-loss suites."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM

from train_qwen4b_93k_lora_hf import (
    GridCollator,
    load_arc_json_eval,
    load_tokenizer,
    tokenize_messages,
)


class TokenizedEvalDataset(Dataset):
    def __init__(self, dataset: Any, tokenizer: Any, max_length: int) -> None:
        self.features = [
            tokenize_messages(dataset[index]["messages"], tokenizer, max_length)
            for index in range(len(dataset))
        ]
        self.features.sort(key=lambda item: len(item["input_ids"]), reverse=True)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.features[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="LABEL=/absolute/model/path; may be repeated",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument(
        "--eval-source-dir",
        type=Path,
        default=Path("/lambda/nfs/east-3/arc2026-drm/data/eval_sources"),
    )
    return parser.parse_args()


def parse_models(values: list[str]) -> list[tuple[str, Path]]:
    models: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Model must be LABEL=PATH, got {value!r}")
        label, path = value.split("=", 1)
        model_path = Path(path)
        if not label or not model_path.is_dir():
            raise ValueError(f"Invalid model specification {value!r}")
        models.append((label, model_path))
    return models


def evaluate_one(model: Any, loader: DataLoader) -> dict[str, float | int]:
    loss_sum = 0.0
    correct = 0
    tokens = 0
    examples = 0
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].cuda(non_blocking=True)
            attention_mask = batch["attention_mask"].cuda(non_blocking=True)
            labels = batch["labels"].cuda(non_blocking=True)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
            targets = labels[:, 1:]
            mask = targets.ne(-100)
            selected_logits = logits[mask].float()
            selected_targets = targets[mask]
            loss_sum += F.cross_entropy(selected_logits, selected_targets, reduction="sum").item()
            correct += selected_logits.argmax(dim=-1).eq(selected_targets).sum().item()
            tokens += selected_targets.numel()
            examples += input_ids.shape[0]
    mean_loss = loss_sum / tokens
    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "token_accuracy": correct / tokens,
        "target_tokens": tokens,
        "query_outputs": examples,
    }


def main() -> None:
    args = parse_args()
    models = parse_models(args.model)
    root = Path("/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b")
    base_tokenizer = load_tokenizer(models[0][1])
    raw_evals = {
        "arc2_eval120_aug6": load_from_disk(
            str(root / "datarepo/sources/extracted/nvarc-augmented-puzzles/arc2_evaluation6")
        ),
        "arc2_holdout30": load_arc_json_eval(
            args.eval_source_dir,
            prefix="arc2_holdout30",
            challenges_name="arc-agi-2_evaluation_holdout30_challenges.json",
            solutions_name="arc-agi-2_evaluation_holdout30_solutions.json",
        ),
        "arc15_hard100": load_arc_json_eval(
            args.eval_source_dir,
            prefix="arc15_hard100",
            challenges_name="arc-agi-1-5_eval_set_100_hard_challenges.json",
            solutions_name="arc-agi-1-5_eval_set_100_hard_solutions.json",
        ),
    }
    evals = {
        name: TokenizedEvalDataset(dataset, base_tokenizer, args.max_length)
        for name, dataset in raw_evals.items()
    }
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=GridCollator(base_tokenizer.pad_token_id),
        )
        for name, dataset in evals.items()
    }

    results: dict[str, Any] = {
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "models": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for label, model_path in models:
        print(f"loading {label} from {model_path}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
        ).cuda()
        model.eval()
        model.config.use_cache = False
        model_results = {name: evaluate_one(model, loader) for name, loader in loaders.items()}
        results["models"][label] = {
            "path": str(model_path),
            "evals": model_results,
        }
        args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({label: model_results}, indent=2, sort_keys=True), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
