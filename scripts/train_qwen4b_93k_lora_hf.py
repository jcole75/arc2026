#!/usr/bin/env python3
"""Continue the 93K Qwen3-4B ARC model with adapter-only HF training."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset as HFDataset
from datasets import concatenate_datasets, load_dataset, load_from_disk
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, SequentialSampler
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint


CHAT_USER_PREFIX = "<|im_start|>user\n"
CHAT_USER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
CHAT_ASSISTANT_SUFFIX = "<|im_end|>\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=57_000)
    parser.add_argument("--base-step", type=int, default=93_000)
    parser.add_argument("--consumed-samples", type=int, default=4_464_000)
    parser.add_argument("--learning-rate", type=float, default=4e-6)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--micro-batch-size", type=int, default=6)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--eval-source-dir",
        type=Path,
        default=Path("/lambda/nfs/east-3/arc2026-drm/data/eval_sources"),
    )
    return parser.parse_args()


def load_mixture(root: Path):
    sources = [
        root / "datarepo/sources/extracted/nvarc-augmented-puzzles/nvarc_full",
        root / "datarepo/sources/extracted/nvarc-augmented-puzzles/nvarc_training",
        root / "datarepo/sources/extracted/nvarc-augmented-puzzles/arc2_training",
        root / "datarepo/sources/extracted/nvarc-augmented-puzzles/rearc",
        root / "datarepo/sources/extracted/nvarc-augmented-puzzles/mini",
        root / "datarepo/sources/extracted/nvarc-augmented-puzzles/concept",
    ]
    datasets = [load_from_disk(str(path)) for path in sources]
    rebuilt = root / "datarepo/work/nvarc_qwen4b_70orig_20rebuilt_5arcmega_5arcgen"
    parquet_files = sorted(str(path) for path in rebuilt.glob("*.parquet"))
    if not parquet_files:
        parquet_files = sorted(str(path) for path in (rebuilt / "data/train").glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found under {rebuilt}")
    datasets.append(load_dataset("parquet", data_files=parquet_files, split="train"))
    return concatenate_datasets(datasets)


def load_tokenizer(model_path: Path) -> PreTrainedTokenizerFast:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(model_path / "tokenizer.json"),
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        model_max_length=262_144,
    )
    if len(tokenizer) != 16:
        raise RuntimeError(f"Expected the ARC WordLevel tokenizer size 16, got {len(tokenizer)}")
    return tokenizer


def _grid_to_text(grid: Any) -> str:
    if not isinstance(grid, list) or not grid:
        raise ValueError("Grid must be a non-empty list")
    rows: list[str] = []
    width = None
    for row in grid:
        if not isinstance(row, list) or not row:
            raise ValueError("Grid row must be a non-empty list")
        if width is None:
            width = len(row)
        if len(row) != width or any(not isinstance(value, int) or not 0 <= value <= 9 for value in row):
            raise ValueError("Grid must be rectangular and contain integer colors 0..9")
        rows.append("".join(str(value) for value in row))
    return "\n".join(rows)


def load_arc_json_eval(source_dir: Path, *, prefix: str, challenges_name: str, solutions_name: str):
    challenges = json.loads((source_dir / challenges_name).read_text(encoding="utf-8"))
    solutions = json.loads((source_dir / solutions_name).read_text(encoding="utf-8"))
    if set(challenges) != set(solutions):
        raise ValueError(f"{prefix} challenge/solution task IDs do not match")

    rows: list[dict[str, Any]] = []
    for task_id, task in challenges.items():
        outputs = solutions[task_id]
        tests = task.get("test", [])
        if len(tests) != len(outputs):
            raise ValueError(f"{prefix}:{task_id} query/solution count mismatch")
        support: list[dict[str, str]] = []
        for pair in task.get("train", []):
            support.extend(
                [
                    {"role": "user", "content": _grid_to_text(pair["input"])},
                    {"role": "assistant", "content": _grid_to_text(pair["output"])},
                ]
            )
        for query_index, (test, output) in enumerate(zip(tests, outputs, strict=True)):
            messages = list(support)
            messages.extend(
                [
                    {"role": "user", "content": _grid_to_text(test["input"])},
                    {"role": "assistant", "content": _grid_to_text(output)},
                ]
            )
            rows.append(
                {
                    "puzzle_name": f"{prefix}::{task_id}::{query_index}",
                    "messages": messages,
                }
            )
    print(f"loaded {prefix}: {len(challenges)} tasks, {len(rows)} query outputs", flush=True)
    return HFDataset.from_list(rows)


def tokenize_messages(
    messages: Any,
    tokenizer: PreTrainedTokenizerFast,
    max_length: int,
) -> dict[str, list[int]]:
    if not isinstance(messages, list) or len(messages) < 2 or len(messages) % 2:
        return {"input_ids": [tokenizer.pad_token_id], "labels": [-100]}

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for index in range(0, len(messages), 2):
        user = messages[index]
        assistant = messages[index + 1]
        if (
            not isinstance(user, dict)
            or not isinstance(assistant, dict)
            or user.get("role") != "user"
            or assistant.get("role") != "assistant"
        ):
            return {"input_ids": [tokenizer.pad_token_id], "labels": [-100]}
        pairs.append((user, assistant))

    pairs = pairs[-7:]
    while pairs:
        input_ids: list[int] = []
        labels: list[int] = []
        for user, assistant in pairs:
            prompt = f"{CHAT_USER_PREFIX}{user.get('content', '')}{CHAT_USER_SUFFIX}"
            answer = f"{assistant.get('content', '')}{CHAT_ASSISTANT_SUFFIX}"
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            answer_ids = tokenizer.encode(answer, add_special_tokens=False)
            input_ids.extend(prompt_ids)
            labels.extend([-100] * len(prompt_ids))
            input_ids.extend(answer_ids)
            labels.extend(answer_ids)
        if len(input_ids) <= max_length:
            return {"input_ids": input_ids, "labels": labels}
        pairs = pairs[1:]

    return {"input_ids": [tokenizer.pad_token_id], "labels": [-100]}


class ContinuedMixtureDataset(Dataset):
    def __init__(
        self,
        dataset: Any,
        tokenizer: PreTrainedTokenizerFast,
        *,
        seed: int,
        start_sample: int,
        num_samples: int,
        max_length: int,
        group_size: int,
    ) -> None:
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.seed = seed
        self.start_sample = start_sample
        self.num_samples = num_samples
        self.max_length = max_length
        self.group_size = group_size
        self._epochs: dict[int, Any] = {}
        self._cached_group_start = -1
        self._cached_group: list[dict[str, list[int]]] = []

    def __len__(self) -> int:
        return self.num_samples

    def _epoch_dataset(self, epoch: int):
        if epoch not in self._epochs:
            self._epochs[epoch] = self.dataset.shuffle(seed=self.seed + epoch)
        return self._epochs[epoch]

    def _get_unordered(self, index: int) -> dict[str, list[int]]:
        absolute_index = self.start_sample + index
        epoch, row = divmod(absolute_index, len(self.dataset))
        sample = self._epoch_dataset(epoch)[row]
        return tokenize_messages(sample["messages"], self.tokenizer, self.max_length)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        group_start = (index // self.group_size) * self.group_size
        if group_start != self._cached_group_start:
            group_end = min(group_start + self.group_size, self.num_samples)
            features = [self._get_unordered(item) for item in range(group_start, group_end)]
            self._cached_group = sorted(features, key=lambda item: len(item["input_ids"]), reverse=True)
            self._cached_group_start = group_start
        return self._cached_group[index - group_start]


class ValidationDataset(Dataset):
    def __init__(self, dataset: Any, tokenizer: PreTrainedTokenizerFast, max_length: int) -> None:
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return tokenize_messages(self.dataset[index]["messages"], self.tokenizer, self.max_length)


class GridCollator:
    def __init__(self, pad_token_id: int, multiple: int = 64) -> None:
        self.pad_token_id = pad_token_id
        self.multiple = multiple

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        longest = max(len(feature["input_ids"]) for feature in features)
        padded_length = int(math.ceil(longest / self.multiple) * self.multiple)
        input_ids = []
        labels = []
        attention_mask = []
        for feature in features:
            pad = padded_length - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * pad)
            labels.append(feature["labels"] + [-100] * pad)
            attention_mask.append([1] * len(feature["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class SequentialTrainer(Trainer):
    def _get_train_sampler(self, train_dataset: Dataset | None = None):
        return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    root = args.model.parents[1]
    tokenizer = load_tokenizer(args.model)
    mixture = load_mixture(root)
    validation = load_from_disk(
        str(root / "datarepo/sources/extracted/nvarc-augmented-puzzles/arc2_evaluation6")
    )
    arc2_holdout30 = load_arc_json_eval(
        args.eval_source_dir,
        prefix="arc2_holdout30",
        challenges_name="arc-agi-2_evaluation_holdout30_challenges.json",
        solutions_name="arc-agi-2_evaluation_holdout30_solutions.json",
    )
    arc15_hard100 = load_arc_json_eval(
        args.eval_source_dir,
        prefix="arc15_hard100",
        challenges_name="arc-agi-1-5_eval_set_100_hard_challenges.json",
        solutions_name="arc-agi-1-5_eval_set_100_hard_solutions.json",
    )

    max_steps = args.smoke_steps if args.smoke else args.max_steps
    effective_batch = args.micro_batch_size * args.gradient_accumulation_steps
    num_samples = max_steps * effective_batch
    train_dataset = ContinuedMixtureDataset(
        mixture,
        tokenizer,
        seed=args.seed,
        start_sample=args.consumed_samples,
        num_samples=num_samples,
        max_length=args.max_length,
        group_size=effective_batch,
    )
    eval_dataset = {
        "arc2_eval120_aug6": ValidationDataset(validation, tokenizer, args.max_length),
        "arc2_holdout30": ValidationDataset(arc2_holdout30, tokenizer, args.max_length),
        "arc15_hard100": ValidationDataset(arc15_hard100, tokenizer, args.max_length),
    }

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            use_rslora=True,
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
        ),
    )
    model.print_trainable_parameters()

    run_name = "qwen3_4b_93k_lora_r64_a128_lr4e6_constant_to150k"
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        run_name=f"{run_name}_smoke" if args.smoke else run_name,
        max_steps=max_steps,
        per_device_train_batch_size=args.micro_batch_size,
        per_device_eval_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.05,
        optim="adamw_torch_fused",
        bf16=True,
        tf32=True,
        torch_compile=args.torch_compile,
        torch_compile_backend="inductor",
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=1.0,
        logging_steps=1 if args.smoke else args.logging_steps,
        eval_strategy="no" if args.smoke else "steps",
        eval_steps=args.eval_steps,
        save_strategy="no" if args.smoke else "steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=False,
        report_to=[] if args.smoke else ["wandb"],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        seed=args.seed,
        data_seed=args.seed,
        full_determinism=False,
    )
    print(
        f"logical continuation: step {args.base_step} -> {args.base_step + max_steps}; "
        f"samples {args.consumed_samples} -> {args.consumed_samples + num_samples}; "
        f"effective_batch={effective_batch}; lr={args.learning_rate:g} constant",
        flush=True,
    )
    trainer = SequentialTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=GridCollator(tokenizer.pad_token_id),
    )
    resume_checkpoint = None if args.smoke else get_last_checkpoint(str(args.output_dir))
    if resume_checkpoint:
        print(f"resuming adapter trainer state from {resume_checkpoint}", flush=True)
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    if not args.smoke:
        final_dir = args.output_dir / "final_adapter"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))


if __name__ == "__main__":
    main()
