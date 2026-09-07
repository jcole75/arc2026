#!/usr/bin/env python3
"""Prediction-only groupwise NVARC Qwen TTT with optional task/view IDs.

One LoRA adapter is fitted jointly to each deterministic group of ARC tasks.
The ID arm assigns every task its own zero-initialized task row and every
task/view combination its own zero-initialized augmentation residual.  The
visible text is always one input board; support outputs are used only as TTT
targets.  This process never accepts or reads test solutions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from peft import LoraConfig, TaskType, get_peft_model
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from nvarc_qwen_task_aug_embedding_lora_ttt import (
    canonical_generation_tokens,
    prepend_prompt,
)
from nvarc_qwen_task_aug_embedding_ttt import (
    atomic_json,
    inverse_grid,
    make_views,
    parse_generated,
    prompt_text,
    reply_text,
    sha256,
    transform_grid,
)


SCHEMA = "nvarc-qwen2b-groupwise-task-id-ttt-v1"
GROUPING_CONTRACT = "consecutive groups in the explicit challenge/task-id order; no labels"
SUPPORT_CONTRACT = (
    "one shared LoRA per group; every task contributes all support pairs on every "
    "update; task/view IDs select fresh group-local zero-initialized rows"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--task-group-size", type=int, required=True)
    parser.add_argument("--mode", choices=("shared", "factorized", "flat"), default="factorized")
    parser.add_argument("--disable-prompt", action="store_true")
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--virtual-tokens", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--prompt-learning-rate", type=float, default=1e-3)
    parser.add_argument("--prompt-steps", type=int, default=8)
    parser.add_argument("--lora-learning-rate", type=float, default=5e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--decode-batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=16)
    return parser.parse_args()


def consecutive_groups(task_ids: list[str], group_size: int) -> list[list[str]]:
    if group_size < 1:
        raise ValueError("task group size must be positive")
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("task IDs must be nonempty and unique")
    return [task_ids[start : start + group_size] for start in range(0, len(task_ids), group_size)]


def derive_group_seed(base_seed: int, task_ids: list[str]) -> int:
    if len(task_ids) == 1:
        payload = f"{int(base_seed)}|{task_ids[0]}"
    else:
        payload = f"{int(base_seed)}|group|{','.join(task_ids)}"
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:4], "big")


def reset_rng(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


class GroupwisePromptEmbedding(nn.Module):
    """Fresh task and task/view rows indexed by ``task * views + view``."""

    def __init__(
        self,
        *,
        tasks: int,
        views: int,
        virtual_tokens: int,
        token_dim: int,
        mode: str,
    ) -> None:
        super().__init__()
        if min(tasks, views, virtual_tokens, token_dim) < 1:
            raise ValueError("prompt dimensions must be positive")
        self.tasks = tasks
        self.views = views
        self.virtual_tokens = virtual_tokens
        self.token_dim = token_dim
        self.task = nn.Parameter(torch.zeros(tasks, virtual_tokens, token_dim))
        self.augmentation = nn.Parameter(
            torch.zeros(tasks, views, virtual_tokens, token_dim)
        )
        self.mode = mode
        if mode == "shared":
            self.augmentation.requires_grad_(False)
        elif mode == "flat":
            self.task.requires_grad_(False)
        elif mode != "factorized":
            raise ValueError(f"unknown prompt mode: {mode}")

    def forward(self, indices: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        del indices
        task_index = torch.div(task_ids, self.views, rounding_mode="floor")
        view_index = torch.remainder(task_ids, self.views)
        if torch.any(task_index < 0) or torch.any(task_index >= self.tasks):
            raise IndexError("composite task/view ID is out of range")
        shared = self.task.index_select(0, task_index)
        residual = self.augmentation[task_index, view_index]
        if self.mode == "flat":
            return residual
        return shared + residual


def tokenize_group_batch(
    tokenizer: Any,
    rows: list[tuple[int, dict[str, Any], dict[str, Any]]],
    device: torch.device,
    view_count: int,
) -> dict[str, torch.Tensor]:
    encoded_rows: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    for task_index, pair, view in rows:
        prompt = prompt_text(transform_grid(pair["input"], view))
        full = prompt + reply_text(transform_grid(pair["output"], view))
        input_ids = tokenizer(full, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ][0]
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ][0]
        labels = input_ids.clone()
        labels[: int(prompt_ids.numel())] = -100
        composite = task_index * view_count + int(view["id"])
        encoded_rows.append((input_ids, labels, composite))
    max_len = max(int(row[0].numel()) for row in encoded_rows)
    pad_id = int(tokenizer.pad_token_id)
    inputs, labels, masks, composite_ids = [], [], [], []
    for input_ids, label_ids, composite in encoded_rows:
        pad = max_len - int(input_ids.numel())
        inputs.append(torch.nn.functional.pad(input_ids, (0, pad), value=pad_id))
        labels.append(torch.nn.functional.pad(label_ids, (0, pad), value=-100))
        masks.append(torch.nn.functional.pad(torch.ones_like(input_ids), (0, pad), value=0))
        composite_ids.append(composite)
    return {
        "input_ids": torch.stack(inputs).to(device),
        "attention_mask": torch.stack(masks).to(device),
        "labels": torch.stack(labels).to(device),
        "task_ids": torch.tensor(composite_ids, dtype=torch.long, device=device),
    }


def copy_parameters(
    named_parameters: list[tuple[str, nn.Parameter]], state: dict[str, torch.Tensor]
) -> None:
    with torch.no_grad():
        for name, parameter in named_parameters:
            parameter.copy_(state[name].to(parameter.device))


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    if min(
        args.task_group_size,
        args.views,
        args.virtual_tokens,
        args.steps,
        args.lora_r,
        args.decode_batch_size,
        args.max_new_tokens,
    ) < 1:
        raise ValueError("all count arguments must be positive")
    if args.prompt_steps < 0:
        raise ValueError("prompt steps must be nonnegative")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    reset_rng(args.seed)

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "COMPLETE").unlink(missing_ok=True)
    (run_dir / "FAILED").unlink(missing_ok=True)
    challenge_path = args.challenges.resolve()
    challenges = json.loads(challenge_path.read_text(encoding="utf-8"))
    task_ids = [value for value in args.task_ids.split(",") if value]
    missing = sorted(set(task_ids) - set(challenges))
    if missing:
        raise KeyError(f"unknown task IDs: {missing}")
    groups = consecutive_groups(task_ids, args.task_group_size)
    if any(not challenges[task]["train"] for task in task_ids):
        raise ValueError("every task must contain visible training demonstrations")
    support_counts = {task: len(challenges[task]["train"]) for task in task_ids}
    if len(set(support_counts.values())) != 1:
        raise ValueError("matched groupwise frontier requires equal support-pair counts")
    support_pairs_per_task = next(iter(support_counts.values()))
    views = make_views(args.views, args.seed)
    prompt_enabled = not args.disable_prompt
    receipt = {
        "schema": SCHEMA,
        "model": str(args.model.resolve()),
        "challenges": str(challenge_path),
        "challenge_sha256": sha256(challenge_path),
        "task_ids": task_ids,
        "task_group_size": args.task_group_size,
        "groups": groups,
        "grouping_contract": GROUPING_CONTRACT,
        "mode": args.mode,
        "prompt_enabled": prompt_enabled,
        "injection": "additive",
        "views": views,
        "virtual_tokens": args.virtual_tokens,
        "steps_per_group": args.steps,
        "support_pairs_per_task": support_pairs_per_task,
        "training_examples_per_task": args.steps * support_pairs_per_task,
        "physical_batch_size_full_group": args.task_group_size * support_pairs_per_task,
        "support_contract": SUPPORT_CONTRACT,
        "prompt_contract": "fresh soft task+task/view ID; visible input board only",
        "prompt_learning_rate": args.prompt_learning_rate,
        "prompt_steps": args.prompt_steps if prompt_enabled else 0,
        "prompt_lr_scaling_contract": (
            "runner scales task-local ID LR by group size to offset mean-loss dilution"
            if prompt_enabled
            else "not applicable"
        ),
        "lora_learning_rate": args.lora_learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "decode_batch_size": args.decode_batch_size,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "label_safety": {
            "solutions_argument_supported": False,
            "test_outputs_read": False,
            "grouping_uses_labels": False,
            "predictions_finalized_before_external_scoring": True,
        },
    }
    atomic_json(run_dir / "config.json", receipt)
    started = time.perf_counter()

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        tokenizer.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(
            str(args.model),
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            attn_implementation="sdpa",
        )
        base.config.use_cache = False
        model = get_peft_model(
            base,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=(
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ),
            ),
        )
        model.gradient_checkpointing_enable()
        prompt_module = None
        if prompt_enabled:
            prompt_module = GroupwisePromptEmbedding(
                tasks=args.task_group_size,
                views=args.views,
                virtual_tokens=args.virtual_tokens,
                token_dim=int(base.config.hidden_size),
                mode=args.mode,
            ).to(base.device)
        lora_parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        initial_lora = {
            name: parameter.detach().cpu().clone()
            for name, parameter in lora_parameters
        }
        initial_prompt = (
            {name: value.detach().cpu().clone() for name, value in prompt_module.state_dict().items()}
            if prompt_module is not None
            else {}
        )
        group_reports: list[dict[str, Any]] = []
        submission: dict[str, list[dict[str, Any]]] = {}
        for group_index, group in enumerate(groups):
            group_started = time.perf_counter()
            group_seed = derive_group_seed(args.seed, group)
            reset_rng(group_seed)
            copy_parameters(lora_parameters, initial_lora)
            if prompt_module is not None:
                prompt_module.load_state_dict(initial_prompt, strict=True)
            optimizer_groups: list[dict[str, Any]] = []
            if prompt_module is not None:
                optimizer_groups.append(
                    {
                        "params": [p for p in prompt_module.parameters() if p.requires_grad],
                        "lr": args.prompt_learning_rate,
                        "weight_decay": 0.0,
                    }
                )
            optimizer_groups.append(
                {
                    "params": [p for _, p in lora_parameters],
                    "lr": args.lora_learning_rate,
                    "weight_decay": 0.0,
                }
            )
            optimizer = torch.optim.AdamW(optimizer_groups)
            losses: list[float] = []
            usage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            model.train()
            if prompt_module is not None:
                prompt_module.train()
            torch.cuda.reset_peak_memory_stats(base.device)
            ttt_started = time.perf_counter()
            for update in range(args.steps):
                view = views[update % len(views)]
                rows = []
                for task_index, task_id in enumerate(group):
                    for pair in challenges[task_id]["train"]:
                        rows.append((task_index, pair, view))
                        usage[task_id][str(view["id"])] += 1
                batch = tokenize_group_batch(tokenizer, rows, base.device, args.views)
                inputs = prepend_prompt(
                    model,
                    prompt_module,
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["task_ids"],
                    batch["labels"],
                    "additive",
                )
                optimizer.zero_grad(set_to_none=True)
                loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"group {group_index}: nonfinite loss at update {update + 1}"
                    )
                loss.backward()
                prompt_active = prompt_module is not None and update < args.prompt_steps
                if prompt_module is not None and not prompt_active:
                    for parameter in prompt_module.parameters():
                        parameter.grad = None
                torch.nn.utils.clip_grad_norm_(
                    (
                        [p for p in prompt_module.parameters() if p.requires_grad]
                        if prompt_active
                        else []
                    )
                    + [p for _, p in lora_parameters],
                    1.0,
                )
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if update == 0 or (update + 1) % args.log_every == 0 or update + 1 == args.steps:
                    print(
                        f"[TTT] group={group_index} size={len(group)} "
                        f"update={update + 1}/{args.steps} batch={len(rows)} "
                        f"loss={losses[-1]:.6f}",
                        flush=True,
                    )
            torch.cuda.synchronize(base.device)
            ttt_seconds = time.perf_counter() - ttt_started
            ttt_peak = int(torch.cuda.max_memory_allocated(base.device))

            model.eval()
            if prompt_module is not None:
                prompt_module.eval()
            base.config.use_cache = True
            decode_jobs = []
            candidates: dict[str, list[list[list[list[int]]]]] = {}
            valid_views: dict[str, int] = {}
            token_digests: dict[str, hashlib._Hash] = {}  # type: ignore[attr-defined]
            for task_index, task_id in enumerate(group):
                candidates[task_id] = [
                    [] for _ in challenges[task_id]["test"]
                ]
                valid_views[task_id] = 0
                token_digests[task_id] = hashlib.sha256()
                for view in views:
                    for query_index, query in enumerate(challenges[task_id]["test"]):
                        decode_jobs.append(
                            (
                                task_index,
                                task_id,
                                view,
                                query_index,
                                transform_grid(query["input"], view),
                            )
                        )
            torch.cuda.reset_peak_memory_stats(base.device)
            decode_started = time.perf_counter()
            with torch.no_grad():
                for start in range(0, len(decode_jobs), args.decode_batch_size):
                    jobs = decode_jobs[start : start + args.decode_batch_size]
                    encoded = tokenizer(
                        [prompt_text(job[4]) for job in jobs],
                        add_special_tokens=False,
                        return_tensors="pt",
                        padding=True,
                    ).to(base.device)
                    composite_ids = torch.tensor(
                        [job[0] * args.views + int(job[2]["id"]) for job in jobs],
                        dtype=torch.long,
                        device=base.device,
                    )
                    inputs = prepend_prompt(
                        model,
                        prompt_module,
                        encoded["input_ids"],
                        encoded["attention_mask"],
                        composite_ids,
                        injection="additive",
                    )
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        eos_token_id=int(tokenizer.eos_token_id),
                        pad_token_id=int(tokenizer.pad_token_id),
                    )
                    for row, (_task_index, task_id, view, query_index, _grid) in enumerate(jobs):
                        canonical = canonical_generation_tokens(
                            generated[row].detach().cpu().tolist(),
                            int(tokenizer.eos_token_id),
                            int(tokenizer.pad_token_id),
                        )
                        token_digests[task_id].update(
                            json.dumps(
                                [int(view["id"]), query_index, canonical],
                                separators=(",", ":"),
                            ).encode("utf-8")
                        )
                        parsed = parse_generated(tokenizer, generated[row])
                        if parsed is not None:
                            candidates[task_id][query_index].append(
                                inverse_grid(parsed, view)
                            )
                            valid_views[task_id] += 1
            torch.cuda.synchronize(base.device)
            decode_seconds = time.perf_counter() - decode_started
            decode_peak = int(torch.cuda.max_memory_allocated(base.device))
            base.config.use_cache = False

            task_decode = []
            for task_id in group:
                task_output = []
                for query_index, query_candidates in enumerate(candidates[task_id]):
                    counts = Counter(
                        json.dumps(grid, separators=(",", ":"))
                        for grid in query_candidates
                    )
                    ranked = [json.loads(value) for value, _ in counts.most_common(2)]
                    fallback = challenges[task_id]["test"][query_index]["input"]
                    while len(ranked) < 2:
                        ranked.append(fallback)
                    task_output.append({"attempt_1": ranked[0], "attempt_2": ranked[1]})
                submission[task_id] = task_output
                task_decode.append(
                    {
                        "task_id": task_id,
                        "valid_views": valid_views[task_id],
                        "requested_views": args.views * len(task_output),
                        "decode_tokens_sha256": token_digests[task_id].hexdigest(),
                    }
                )
            report = {
                "group_index": group_index,
                "task_ids": group,
                "group_seed": group_seed,
                "group_size": len(group),
                "physical_batch_size": len(group) * support_pairs_per_task,
                "optimizer_steps": args.steps,
                "prompt_optimizer_steps": min(args.prompt_steps, args.steps)
                if prompt_enabled
                else 0,
                "training_examples": args.steps * len(group) * support_pairs_per_task,
                "training_examples_per_task": args.steps * support_pairs_per_task,
                "task_view_example_counts": {
                    task: dict(sorted(counts.items(), key=lambda item: int(item[0])))
                    for task, counts in usage.items()
                },
                "initial_loss": losses[0],
                "final_loss": losses[-1],
                "mean_loss": sum(losses) / len(losses),
                "losses": losses,
                "ttt_seconds": ttt_seconds,
                "ttt_peak_allocated_bytes": ttt_peak,
                "decode_seconds": decode_seconds,
                "decode_peak_allocated_bytes": decode_peak,
                "tasks": task_decode,
                "seconds": time.perf_counter() - group_started,
            }
            group_reports.append(report)
            atomic_json(run_dir / "submission.partial.json", submission)
            atomic_json(
                run_dir / "progress.json",
                {
                    "completed_groups": len(group_reports),
                    "total_groups": len(groups),
                    "groups": group_reports,
                },
            )
            print(
                f"[GROUP] {group_index + 1}/{len(groups)} tasks={','.join(group)} "
                f"ttt={ttt_seconds:.2f}s decode={decode_seconds:.2f}s",
                flush=True,
            )
            del optimizer
            torch.cuda.empty_cache()

        submission_path = run_dir / "submission.json"
        atomic_json(submission_path, submission)
        result = {
            **receipt,
            "status": "complete",
            "group_reports": group_reports,
            "prompt_trainable_parameters": (
                sum(p.numel() for p in prompt_module.parameters() if p.requires_grad)
                if prompt_module is not None
                else 0
            ),
            "lora_trainable_parameters": sum(p.numel() for _, p in lora_parameters),
            "elapsed_seconds": time.perf_counter() - started,
            "score": None,
            "score_receipt": None,
            "submission_sha256": sha256(submission_path),
        }
        atomic_json(run_dir / "result.json", result)
        (run_dir / "COMPLETE").touch()
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0
    except Exception as exc:
        (run_dir / "FAILED").write_text(
            f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
