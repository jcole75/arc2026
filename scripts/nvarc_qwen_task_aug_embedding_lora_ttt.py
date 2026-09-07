#!/usr/bin/env python3
"""Query-only NVARC TTT with joint LoRA and factorized soft task IDs.

For one ARC task at a time, every demonstration pair in an augmentation view
shares the same soft prompt: a task component plus an augmentation residual.
The visible text contains only the input board.  Fresh prompt and LoRA state is
restored before each task, matching private-test task-local adaptation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import cycle, islice
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from peft import LoraConfig, TaskType, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nvarc_qwen_task_aug_embedding_ttt import (
    FactorizedPromptEmbedding,
    atomic_json,
    inverse_grid,
    make_views,
    parse_generated,
    prompt_text,
    reply_text,
    score_submission,
    sha256,
    tokenize_training_batch,
    transform_grid,
)


TASK_RNG_SCOPE = (
    "reset torch, CUDA, Python, and NumPy RNG from base seed and task ID before every task"
)
TASK_SEED_ALGORITHM = "sha256(base_seed|task_id), first 32 bits big-endian"


def derive_task_seed(base_seed: int, task_id: str) -> int:
    payload = f"{int(base_seed)}|{task_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def reset_task_rng(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task-ids", help="Comma-separated IDs; default is every task")
    parser.add_argument("--mode", choices=("shared", "factorized", "flat"), default="factorized")
    parser.add_argument(
        "--injection",
        choices=("additive", "prefix"),
        default="additive",
        help="Add a zero-initialized ID to existing prompt positions or prepend soft tokens.",
    )
    parser.add_argument(
        "--disable-prompt",
        action="store_true",
        help="Matched LoRA-only control with no soft task or augmentation ID.",
    )
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--virtual-tokens", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=0,
        help=(
            "Physical TTT batch size. Zero preserves the legacy behavior of batching "
            "all support pairs from one view."
        ),
    )
    parser.add_argument(
        "--train-examples",
        type=int,
        help="If set, derive optimizer steps from this matched number of seen examples.",
    )
    parser.add_argument("--decode-batch-size", type=int, default=1)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument(
        "--write-adaptation-cache",
        type=Path,
        help=(
            "Write/reuse one task-local post-TTT LoRA+prompt state per task. Existing "
            "entries are validated and reused, making interrupted cache creation resumable."
        ),
    )
    cache.add_argument(
        "--read-adaptation-cache",
        type=Path,
        help="Load an exact task-local post-TTT state and skip adaptation.",
    )
    parser.add_argument(
        "--conditioning-checkpoint",
        type=Path,
        help=(
            "Optional conditioning_projection.pt (or full audit sidecar). Only its shared "
            "projection is reused; "
            "fresh task and task-view rows are initialized for every evaluation task."
        ),
    )
    parser.add_argument("--prompt-learning-rate", type=float, default=0.03)
    parser.add_argument(
        "--prompt-steps",
        type=int,
        help=(
            "Number of optimizer updates that may change task/view IDs. The LoRA adapter "
            "continues for the full TTT horizon; omitted means the same horizon as LoRA."
        ),
    )
    parser.add_argument("--lora-learning-rate", type=float, default=5e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=920)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=4)
    return parser.parse_args()


def prepend_prompt(
    model: Any,
    prompt_module: FactorizedPromptEmbedding | None,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    task_ids: torch.Tensor,
    labels: torch.Tensor | None = None,
    injection: str = "additive",
) -> dict[str, torch.Tensor]:
    token_embeddings = model.get_input_embeddings()(input_ids)
    if prompt_module is None:
        result = {"inputs_embeds": token_embeddings, "attention_mask": attention_mask}
        if labels is not None:
            result["labels"] = labels
        return result
    virtual = prompt_module(input_ids[:, :0], task_ids).to(token_embeddings.dtype)
    if injection == "additive":
        if virtual.shape[1] > token_embeddings.shape[1]:
            raise ValueError("virtual token count exceeds the visible prompt length")
        inputs_embeds = token_embeddings.clone()
        # Training is right padded, while batched decoder-only generation must
        # be left padded.  Add the ID only to attended prompt positions so it
        # survives either padding convention.
        for row in range(inputs_embeds.shape[0]):
            visible = torch.nonzero(attention_mask[row], as_tuple=False).flatten()
            if visible.numel() < virtual.shape[1]:
                raise ValueError("virtual token count exceeds the visible prompt length")
            positions = visible[: virtual.shape[1]]
            inputs_embeds[row, positions, :] = inputs_embeds[row, positions, :] + virtual[row]
        result = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
        if labels is not None:
            result["labels"] = labels
        return result
    inputs_embeds = torch.cat((virtual, token_embeddings), dim=1)
    prefix_mask = torch.ones(
        (attention_mask.shape[0], virtual.shape[1]),
        dtype=attention_mask.dtype,
        device=attention_mask.device,
    )
    result = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": torch.cat((prefix_mask, attention_mask), dim=1),
    }
    if labels is not None:
        prefix_labels = torch.full(
            (labels.shape[0], virtual.shape[1]),
            -100,
            dtype=labels.dtype,
            device=labels.device,
        )
        result["labels"] = torch.cat((prefix_labels, labels), dim=1)
    return result


def prompt_update_active(update_index: int, prompt_steps: int | None) -> bool:
    if update_index < 0 or (prompt_steps is not None and prompt_steps < 0):
        raise ValueError("update index and prompt steps must be nonnegative")
    return prompt_steps is None or update_index < prompt_steps


def support_usage_contract(steps: int, train_examples: int | None) -> str:
    if steps == 0 and train_examples is None:
        return "no support examples consumed; decode the visible input board only"
    return (
        "every example from one task shares a fresh task ID; examples from the same "
        "augmentation view share its view ID"
    )


def loss_endpoints(losses: list[float]) -> tuple[float | None, float | None]:
    return (losses[0], losses[-1]) if losses else (None, None)


def matched_training_stream(
    pairs: list[dict[str, Any]],
    views: list[dict[str, Any]],
    examples: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return a deterministic flat stream shared by every batch-size arm."""
    if examples < 1:
        raise ValueError("training examples must be positive")
    product = [(pair, view) for view in views for pair in pairs]
    if not product:
        raise ValueError("training stream requires at least one pair and one view")
    return list(islice(cycle(product), examples))


def support_pair_example_counts(
    pair_count: int,
    view_count: int,
    examples: int,
) -> list[int]:
    """Count deterministic matched-stream examples by original support-pair index."""
    if pair_count < 1 or view_count < 1 or examples < 0:
        raise ValueError("invalid support coverage dimensions")
    counts = [0] * pair_count
    product_size = pair_count * view_count
    for offset in range(examples):
        counts[(offset % product_size) % pair_count] += 1
    return counts


def tokenize_training_examples(
    tokenizer: Any,
    examples: list[tuple[dict[str, Any], dict[str, Any]]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded_rows: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    for pair, view in examples:
        source = transform_grid(pair["input"], view)
        target = transform_grid(pair["output"], view)
        prompt = prompt_text(source)
        full = prompt + reply_text(target)
        input_ids = tokenizer(full, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        labels = input_ids.clone()
        labels[: int(prompt_ids.numel())] = -100
        encoded_rows.append((input_ids, labels, int(view["id"])))
    max_len = max(int(row[0].numel()) for row in encoded_rows)
    pad_id = int(tokenizer.pad_token_id)
    input_batch, label_batch, masks, view_ids = [], [], [], []
    for input_ids, labels, view_id in encoded_rows:
        pad = max_len - int(input_ids.numel())
        input_batch.append(torch.nn.functional.pad(input_ids, (0, pad), value=pad_id))
        label_batch.append(torch.nn.functional.pad(labels, (0, pad), value=-100))
        masks.append(torch.nn.functional.pad(torch.ones_like(input_ids), (0, pad), value=0))
        view_ids.append(view_id)
    return {
        "input_ids": torch.stack(input_batch).to(device),
        "attention_mask": torch.stack(masks).to(device),
        "labels": torch.stack(label_batch).to(device),
        "task_ids": torch.tensor(view_ids, dtype=torch.long, device=device),
    }


def adaptation_cache_path(root: Path, task_id: str) -> Path:
    """Map an arbitrary task ID to a traversal-safe cache filename."""
    name = hashlib.sha256(task_id.encode("utf-8")).hexdigest()
    return root / f"{name}.pt"


def copy_named_parameters(
    parameters: list[tuple[str, torch.nn.Parameter]], state: dict[str, torch.Tensor]
) -> None:
    expected = {name for name, _ in parameters}
    if set(state) != expected:
        raise ValueError("adaptation cache LoRA parameter names do not match the model")
    with torch.no_grad():
        for name, parameter in parameters:
            value = state[name]
            if value.shape != parameter.shape:
                raise ValueError(f"adaptation cache shape mismatch: {name}")
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))


def canonical_generation_tokens(tokens: list[int], eos_token_id: int, pad_token_id: int) -> list[int]:
    """Normalize batch padding while preserving every generated token through EOS."""
    if eos_token_id in tokens:
        return tokens[: tokens.index(eos_token_id) + 1]
    while tokens and tokens[-1] == pad_token_id:
        tokens.pop()
    return tokens


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    if min(
        args.views,
        args.virtual_tokens,
        args.lora_r,
        args.decode_batch_size,
        args.max_new_tokens,
    ) < 1:
        raise ValueError(
            "views, virtual tokens, LoRA rank, decode batch size, and max new tokens "
            "must be positive"
        )
    if args.steps < 0:
        raise ValueError("steps must be nonnegative")
    if args.train_batch_size < 0:
        raise ValueError("train batch size must be nonnegative")
    if args.prompt_steps is not None and args.prompt_steps < 0:
        raise ValueError("prompt steps must be nonnegative")
    if args.train_examples is not None and (args.train_examples < 1 or args.train_batch_size < 1):
        raise ValueError("--train-examples requires a positive --train-batch-size")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "COMPLETE").unlink(missing_ok=True)
    (run_dir / "FAILED").unlink(missing_ok=True)
    challenges_path = args.challenges.resolve()
    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))
    requested = [value for value in (args.task_ids or "").split(",") if value] or sorted(challenges)
    missing = sorted(set(requested) - set(challenges))
    if missing:
        raise KeyError(f"Unknown task IDs: {missing}")
    views = make_views(args.views, args.seed)
    projection_weight = None
    conditioning_sha256 = None
    if args.conditioning_checkpoint is not None:
        conditioning_path = args.conditioning_checkpoint.resolve()
        conditioning_state = torch.load(conditioning_path, map_location="cpu", weights_only=True)
        projection_weight = conditioning_state.get("projection.weight")
        if projection_weight is None:
            raise ValueError("conditioning checkpoint lacks projection.weight")
        conditioning_sha256 = sha256(conditioning_path)
    receipt = {
        "model": str(args.model.resolve()),
        "challenges": str(challenges_path),
        "challenge_sha256": sha256(challenges_path),
        "task_ids": requested,
        "mode": args.mode,
        "views": views,
        "virtual_tokens": args.virtual_tokens,
        "steps": args.steps,
        "train_batch_size": args.train_batch_size,
        "train_examples": args.train_examples,
        "decode_batch_size": args.decode_batch_size,
        "max_new_tokens": args.max_new_tokens,
        "adaptation_cache_role": (
            "write" if args.write_adaptation_cache is not None
            else "read" if args.read_adaptation_cache is not None
            else "disabled"
        ),
        "adaptation_cache_root": str(
            (args.write_adaptation_cache or args.read_adaptation_cache).resolve()
        ) if (args.write_adaptation_cache or args.read_adaptation_cache) is not None else None,
        "conditioning_checkpoint": (
            str(args.conditioning_checkpoint.resolve())
            if args.conditioning_checkpoint is not None
            else None
        ),
        "conditioning_checkpoint_sha256": conditioning_sha256,
        "conditioning_reuse_contract": (
            "shared projection only; fresh zero task and task-view rows per task"
            if projection_weight is not None
            else "fresh direct-width task and task-view rows per task"
        ),
        "prompt_learning_rate": args.prompt_learning_rate,
        "prompt_steps": args.prompt_steps,
        "lora_learning_rate": args.lora_learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "seed": args.seed,
        "task_rng_scope": TASK_RNG_SCOPE,
        "task_seed_algorithm": TASK_SEED_ALGORITHM,
        "prompt_contract": "soft task+augmentation ID, visible input board only",
        "ttt_contract": support_usage_contract(args.steps, args.train_examples),
        "reset_contract": (
            "exact task-local cached post-TTT state for every decode batch"
            if args.read_adaptation_cache is not None
            else "fresh identical prompt and LoRA initialization for every task; cache after TTT"
            if args.write_adaptation_cache is not None
            else "fresh identical prompt and LoRA initialization for every task"
        ),
        "prompt_enabled": not args.disable_prompt,
        "injection": args.injection,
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
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        )
        model = get_peft_model(base, lora_config)
        model.gradient_checkpointing_enable()
        # Re-entrant gradient checkpointing needs at least one checkpoint input
        # to require gradients. The factorized prompt supplies one naturally,
        # but LoRA-only (`--disable-prompt`) otherwise detaches the graph before
        # the trainable adapter layers and makes loss.backward() fail.
        model.enable_input_require_grads()
        token_dim = int(base.config.hidden_size)
        initial = (
            torch.zeros(token_dim)
            if args.injection == "additive"
            else base.get_input_embeddings().weight.detach().float().mean(dim=0).cpu()
        )
        prompt_module = None
        if not args.disable_prompt:
            prompt_module = FactorizedPromptEmbedding(
                views=args.views,
                virtual_tokens=args.virtual_tokens,
                token_dim=token_dim,
                initial=initial,
                mode=args.mode,
                projection_weight=projection_weight,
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
                name: parameter.detach().cpu().clone()
                for name, parameter in prompt_module.state_dict().items()
            }
            if prompt_module is not None
            else {}
        )
        prompt_count = (
            sum(parameter.numel() for parameter in prompt_module.parameters() if parameter.requires_grad)
            if prompt_module is not None
            else 0
        )
        lora_count = sum(parameter.numel() for _, parameter in lora_parameters)
        print(
            f"Loaded {args.model}; prompt_trainable={prompt_count} lora_trainable={lora_count}",
            flush=True,
        )

        submission: dict[str, list[dict[str, Any]]] = {}
        task_reports = []
        for task_id in requested:
            task_start = time.perf_counter()
            task_seed = derive_task_seed(args.seed, task_id)
            reset_task_rng(task_seed)
            if prompt_module is not None:
                prompt_module.load_state_dict(initial_prompt, strict=True)
            with torch.no_grad():
                for name, parameter in lora_parameters:
                    parameter.copy_(initial_lora[name].to(parameter.device))
            pairs = list(challenges[task_id]["train"])
            if not pairs:
                raise ValueError(f"{task_id}: no demonstrations")
            if args.train_examples is not None:
                train_stream = matched_training_stream(pairs, views, args.train_examples)
                train_batches = [
                    train_stream[start : start + args.train_batch_size]
                    for start in range(0, len(train_stream), args.train_batch_size)
                ]
                physical_batch_size = args.train_batch_size
                seen_examples = len(train_stream)
                pair_example_counts = support_pair_example_counts(
                    len(pairs), len(views), seen_examples
                )
            else:
                train_batches = None
                physical_batch_size = args.train_batch_size or len(pairs)
                seen_examples = args.steps * physical_batch_size
                pair_example_counts = [args.steps] * len(pairs)
            optimizer_steps = len(train_batches) if train_batches is not None else args.steps
            effective_prompt_steps = (
                min(args.prompt_steps, optimizer_steps)
                if prompt_module is not None and args.prompt_steps is not None
                else optimizer_steps if prompt_module is not None else 0
            )
            adaptation_recipe = {
                "schema": "nvarc_qwen2b_task_local_adaptation_v1",
                "model": str(args.model.resolve()),
                "challenge_sha256": receipt["challenge_sha256"],
                "task_id": task_id,
                "mode": args.mode,
                "prompt_enabled": not args.disable_prompt,
                "injection": args.injection,
                "views": views,
                "virtual_tokens": args.virtual_tokens,
                "optimizer_steps": optimizer_steps,
                "train_batch_size": physical_batch_size,
                "training_examples": seen_examples,
                "prompt_learning_rate": args.prompt_learning_rate,
                "prompt_steps": args.prompt_steps,
                "lora_learning_rate": args.lora_learning_rate,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "conditioning_checkpoint_sha256": conditioning_sha256,
                "seed": args.seed,
                "task_seed": task_seed,
            }
            cache_root = args.write_adaptation_cache or args.read_adaptation_cache
            cache_path = adaptation_cache_path(cache_root.resolve(), task_id) if cache_root else None
            cached = cache_path is not None and cache_path.is_file()
            if args.read_adaptation_cache is not None and not cached:
                raise FileNotFoundError(f"adaptation cache missing for {task_id}: {cache_path}")

            if cached:
                cache_state = torch.load(cache_path, map_location="cpu", weights_only=True)
                if cache_state.get("adaptation_recipe") != adaptation_recipe:
                    raise ValueError(f"adaptation cache recipe mismatch for {task_id}")
                copy_named_parameters(lora_parameters, cache_state["lora_state"])
                if prompt_module is not None:
                    prompt_module.load_state_dict(cache_state["prompt_state"], strict=True)
                elif cache_state["prompt_state"]:
                    raise ValueError(f"unexpected prompt state in cache for {task_id}")
                losses = [float(value) for value in cache_state["losses"]]
                source_ttt_seconds = float(cache_state["source_ttt_seconds"])
                source_ttt_peak_bytes = int(cache_state["source_ttt_peak_allocated_bytes"])
                ttt_seconds = 0.0
                ttt_peak_bytes = 0
                print(f"[TTT-CACHE] loaded task={task_id} sha256={sha256(cache_path)}", flush=True)
            else:
                optimizer_groups = []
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
                losses = []
                model.train()
                if prompt_module is not None:
                    prompt_module.train()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(base.device)
                ttt_started = time.perf_counter()
                for step in range(optimizer_steps):
                    if train_batches is None:
                        view = views[step % len(views)]
                        batch = tokenize_training_batch(tokenizer, pairs, view, base.device)
                    else:
                        batch = tokenize_training_examples(tokenizer, train_batches[step], base.device)
                    inputs = prepend_prompt(
                        model,
                        prompt_module,
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["task_ids"],
                        batch["labels"],
                        args.injection,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    output = model(**inputs)
                    loss = output.loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"{task_id}: nonfinite loss at update {step + 1}")
                    loss.backward()
                    prompt_is_active = prompt_module is not None and prompt_update_active(
                        step, args.prompt_steps
                    )
                    if prompt_module is not None and not prompt_is_active:
                        for parameter in prompt_module.parameters():
                            parameter.grad = None
                    torch.nn.utils.clip_grad_norm_(
                        (
                            [p for p in prompt_module.parameters() if p.requires_grad]
                            if prompt_is_active
                            else []
                        )
                        + [p for _, p in lora_parameters],
                        1.0,
                    )
                    optimizer.step()
                    losses.append(float(loss.detach().cpu()))
                    if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == optimizer_steps:
                        print(
                            f"[TTT] {task_id} update={step + 1}/{optimizer_steps} "
                            f"batch={batch['input_ids'].shape[0]} loss={losses[-1]:.5f}",
                            flush=True,
                        )
                if torch.cuda.is_available():
                    torch.cuda.synchronize(base.device)
                    ttt_peak_bytes = int(torch.cuda.max_memory_allocated(base.device))
                else:
                    ttt_peak_bytes = 0
                ttt_seconds = time.perf_counter() - ttt_started
                source_ttt_seconds = ttt_seconds
                source_ttt_peak_bytes = ttt_peak_bytes
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_state = {
                        "adaptation_recipe": adaptation_recipe,
                        "lora_state": {
                            name: parameter.detach().cpu().clone()
                            for name, parameter in lora_parameters
                        },
                        "prompt_state": (
                            {
                                name: value.detach().cpu().clone()
                                for name, value in prompt_module.state_dict().items()
                            }
                            if prompt_module is not None else {}
                        ),
                        "losses": losses,
                        "source_ttt_seconds": source_ttt_seconds,
                        "source_ttt_peak_allocated_bytes": source_ttt_peak_bytes,
                    }
                    temporary = cache_path.with_name(cache_path.name + ".tmp")
                    torch.save(cache_state, temporary)
                    temporary.replace(cache_path)
                    print(f"[TTT-CACHE] wrote task={task_id} sha256={sha256(cache_path)}", flush=True)
            adaptation_sha256 = sha256(cache_path) if cache_path is not None else None

            model.eval()
            if prompt_module is not None:
                prompt_module.eval()
            base.config.use_cache = True
            per_query_candidates: list[list[list[list[int]]]] = [
                [] for _ in challenges[task_id]["test"]
            ]
            valid_views = 0
            token_digest = hashlib.sha256()
            decode_jobs = []
            for view in views:
                for query_index, query in enumerate(challenges[task_id]["test"]):
                    decode_jobs.append((view, query_index, transform_grid(query["input"], view)))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(base.device)
            decode_started = time.perf_counter()
            with torch.no_grad():
                for start in range(0, len(decode_jobs), args.decode_batch_size):
                    jobs = decode_jobs[start : start + args.decode_batch_size]
                    encoded = tokenizer(
                        [prompt_text(job[2]) for job in jobs],
                        add_special_tokens=False,
                        return_tensors="pt",
                        padding=True,
                    ).to(base.device)
                    task_ids = torch.tensor(
                        [int(job[0]["id"]) for job in jobs], dtype=torch.long, device=base.device
                    )
                    inputs = prepend_prompt(
                        model,
                        prompt_module,
                        encoded["input_ids"],
                        encoded["attention_mask"],
                        task_ids,
                        injection=args.injection,
                    )
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        eos_token_id=int(tokenizer.eos_token_id),
                        pad_token_id=int(tokenizer.pad_token_id),
                    )
                    for row, (view, query_index, _) in enumerate(jobs):
                        canonical_tokens = canonical_generation_tokens(
                            generated[row].detach().cpu().tolist(),
                            int(tokenizer.eos_token_id),
                            int(tokenizer.pad_token_id),
                        )
                        token_digest.update(
                            json.dumps(
                                [int(view["id"]), query_index, canonical_tokens],
                                separators=(",", ":"),
                            ).encode("utf-8")
                        )
                        parsed = parse_generated(tokenizer, generated[row])
                        if parsed is not None:
                            per_query_candidates[query_index].append(inverse_grid(parsed, view))
                            valid_views += 1
            if torch.cuda.is_available():
                torch.cuda.synchronize(base.device)
                decode_peak_bytes = int(torch.cuda.max_memory_allocated(base.device))
            else:
                decode_peak_bytes = 0
            decode_seconds = time.perf_counter() - decode_started
            base.config.use_cache = False

            task_output = []
            for query_index, candidates in enumerate(per_query_candidates):
                counts = Counter(json.dumps(grid, separators=(",", ":")) for grid in candidates)
                ranked = [json.loads(value) for value, _ in counts.most_common(2)]
                fallback = challenges[task_id]["test"][query_index]["input"]
                while len(ranked) < 2:
                    ranked.append(fallback)
                task_output.append({"attempt_1": ranked[0], "attempt_2": ranked[1]})
            submission[task_id] = task_output
            initial_loss, final_loss = loss_endpoints(losses)
            task_report = {
                "task_id": task_id,
                "task_seed": task_seed,
                "support_pairs": len(pairs),
                "support_examples_consumed": seen_examples,
                "support_pair_example_counts": pair_example_counts,
                "all_support_pairs_consumed": all(count > 0 for count in pair_example_counts),
                "initial_loss": initial_loss,
                "final_loss": final_loss,
                "optimizer_steps": optimizer_steps,
                "prompt_optimizer_steps": effective_prompt_steps,
                "training_examples": seen_examples,
                "train_batch_size": physical_batch_size,
                "ttt_seconds": ttt_seconds,
                "ttt_peak_allocated_bytes": ttt_peak_bytes,
                "source_ttt_seconds": source_ttt_seconds,
                "source_ttt_peak_allocated_bytes": source_ttt_peak_bytes,
                "adaptation_cache_path": str(cache_path) if cache_path is not None else None,
                "adaptation_cache_sha256": adaptation_sha256,
                "adaptation_cache_reused": cached,
                "decode_batch_size": args.decode_batch_size,
                "decode_seconds": decode_seconds,
                "decode_peak_allocated_bytes": decode_peak_bytes,
                "decode_tokens_sha256": token_digest.hexdigest(),
                "valid_views": valid_views,
                "requested_views": args.views * len(task_output),
                "seconds": time.perf_counter() - task_start,
            }
            task_reports.append(task_report)
            atomic_json(run_dir / "submission.partial.json", submission)
            atomic_json(
                run_dir / "progress.json",
                {"completed": len(task_reports), "total": len(requested), "tasks": task_reports},
            )
            print(
                f"[TASK] {task_id} valid={valid_views}/{task_report['requested_views']} "
                f"seconds={task_report['seconds']:.1f}",
                flush=True,
            )

        submission_path = run_dir / "submission.json"
        atomic_json(submission_path, submission)
        submission_sha256 = sha256(submission_path)
        solutions_path = args.solutions.resolve() if args.solutions else None
        score = score_submission(solutions_path, submission, requested) if solutions_path else None
        score_receipt = None
        if solutions_path is not None:
            score_receipt = {
                "scored_after_submission_was_finalized": True,
                "solutions": str(solutions_path),
                "solutions_sha256": sha256(solutions_path),
                "submission": str(submission_path),
                "submission_sha256": submission_sha256,
                "score": score,
            }
            atomic_json(run_dir / "score_receipt.json", score_receipt)
        result = {
            **receipt,
            "status": "complete",
            "prompt_trainable_parameters": prompt_count,
            "lora_trainable_parameters": lora_count,
            "elapsed_seconds": time.perf_counter() - started,
            "score": score,
            "score_receipt": score_receipt,
            "task_reports": task_reports,
            "submission_sha256": submission_sha256,
        }
        atomic_json(run_dir / "result.json", result)
        (run_dir / "COMPLETE").touch()
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0
    except Exception as exc:
        (run_dir / "FAILED").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
