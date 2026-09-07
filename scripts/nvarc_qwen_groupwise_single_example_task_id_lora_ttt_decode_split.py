#!/usr/bin/env python3
"""Prediction-only groupwise TTT with separate train/decode view counts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from peft import LoraConfig, TaskType, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nvarc_qwen_groupwise_task_id_lora_ttt import (
    GROUPING_CONTRACT,
    GroupwisePromptEmbedding,
    consecutive_groups,
    copy_parameters,
    derive_group_seed,
    reset_rng,
    tokenize_group_batch,
)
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
    sha256,
    transform_grid,
)


SCHEMA = "nvarc-qwen2b-groupwise-single-example-task-id-ttt-decode-split-v1"
SUPPORT_CONTRACT = (
    "one shared LoRA per group; every update contains exactly one support pair "
    "per task; the deterministic pair/view product cycles with view outer and "
    "pair inner over training_views only; task/view IDs are fresh group-local "
    "zero-initialized rows; additional views are decode-only"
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
    parser.add_argument(
        "--train-views",
        type=int,
        default=None,
        help="Use only the first N decode views for TTT; defaults to all views.",
    )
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


def pair_view_for_update(
    update: int,
    pairs: list[dict[str, Any]],
    views: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Match the legacy flat stream: view outer, support pair inner."""
    if update < 0 or not pairs or not views:
        raise ValueError("update must be nonnegative and pair/view lists nonempty")
    product_size = len(pairs) * len(views)
    offset = update % product_size
    view_index, pair_index = divmod(offset, len(pairs))
    return pairs[pair_index], views[view_index], pair_index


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
    training_view_count = args.views if args.train_views is None else args.train_views
    if training_view_count < 1 or training_view_count > args.views:
        raise ValueError("train views must be between 1 and views")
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
    training_views = views[:training_view_count]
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
        "training_views": training_views,
        "training_view_count": training_view_count,
        "decode_view_count": args.views,
        "virtual_tokens": args.virtual_tokens,
        "steps_per_group": args.steps,
        "support_pairs_per_task": support_pairs_per_task,
        "examples_per_task_per_update": 1,
        "training_examples_per_task": args.steps,
        "physical_batch_size_full_group": args.task_group_size,
        "support_contract": SUPPORT_CONTRACT,
        "prompt_contract": "fresh soft task+task/view ID; visible input board only",
        "prompt_learning_rate": args.prompt_learning_rate,
        "prompt_steps": args.prompt_steps if prompt_enabled else 0,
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
            {
                name: value.detach().cpu().clone()
                for name, value in prompt_module.state_dict().items()
            }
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
            usage: dict[str, dict[str, dict[str, int]]] = defaultdict(
                lambda: defaultdict(lambda: defaultdict(int))
            )
            model.train()
            if prompt_module is not None:
                prompt_module.train()
            torch.cuda.reset_peak_memory_stats(base.device)
            ttt_started = time.perf_counter()
            for update in range(args.steps):
                rows = []
                for task_index, task_id in enumerate(group):
                    pair, view, pair_index = pair_view_for_update(
                        update, challenges[task_id]["train"], training_views
                    )
                    rows.append((task_index, pair, view))
                    usage[task_id][str(view["id"])][str(pair_index)] += 1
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
            token_digests: dict[str, Any] = {}
            for task_index, task_id in enumerate(group):
                candidates[task_id] = [[] for _ in challenges[task_id]["test"]]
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
                "physical_batch_size": len(group),
                "optimizer_steps": args.steps,
                "prompt_optimizer_steps": min(args.prompt_steps, args.steps)
                if prompt_enabled
                else 0,
                "training_examples": args.steps * len(group),
                "training_examples_per_task": args.steps,
                "task_view_pair_example_counts": {
                    task: {
                        view: dict(sorted(pair_counts.items(), key=lambda item: int(item[0])))
                        for view, pair_counts in sorted(
                            view_counts.items(), key=lambda item: int(item[0])
                        )
                    }
                    for task, view_counts in usage.items()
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
        print(
            json.dumps(
                {
                    "status": "complete",
                    "run_dir": str(run_dir),
                    "groups": len(group_reports),
                    "elapsed_seconds": result["elapsed_seconds"],
                    "submission_sha256": result["submission_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:
        (run_dir / "FAILED").write_text(
            f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
