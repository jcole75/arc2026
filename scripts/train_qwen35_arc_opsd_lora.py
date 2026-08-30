#!/usr/bin/env python3
"""Short, label-safe online privileged self-distillation for Qwen3.5/3.8.

The student samples a response from the ordinary ARC prompt.  A frozen base
teacher then scores the same sampled trajectory while seeing the verified
training answer in an additional privileged message.  The LoRA student is
updated with a top-k forward-distillation loss at those on-policy states.

Selection uses a task-disjoint public ARC development split.  Development
answers are never present in training examples or privileged teacher prompts.
This script deliberately does not load the ARC-2 holdout30 files.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import gc
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from train_qwen35_arc_text_lora import (
    _enable_checkpointing,
    _encode_examples,
    _evaluate,
    _language_linear_target_modules,
    _load_json,
    _load_qwen_model,
    _move_batch,
    _probe_inference_batch_size,
    _task_split,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHALLENGES = PROJECT_ROOT / "data" / "arc-agi-2_training_challenges.json"
DEFAULT_SOLUTIONS = PROJECT_ROOT / "data" / "arc-agi-2_training_solutions.json"


def privileged_teacher_prompt(student_prompt: str, oracle_grid: list[list[int]]) -> str:
    """Add the verified training answer without changing the sampled response prefix."""
    assistant_marker = "<|im_start|>assistant\n"
    if not student_prompt.endswith(assistant_marker):
        raise ValueError("student prompt does not end in the expected assistant marker")
    prefix = student_prompt[: -len(assistant_marker)]
    oracle = json.dumps(oracle_grid, separators=(",", ":"))
    return (
        prefix
        + "<|im_start|>system\n"
        + "Privileged training-only verifier: the exact answer is "
        + oracle
        + ". Score the sampled continuation using this answer.<|im_end|>\n"
        + assistant_marker
    )


def topk_forward_distillation_loss(
    student_logits: torch.Tensor,
    teacher_top_values: torch.Tensor,
    teacher_top_indices: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Cross-entropy from a normalized teacher top-k distribution to student."""
    if student_logits.ndim != 2:
        raise ValueError("student_logits must be [tokens, vocab]")
    if teacher_top_values.shape != teacher_top_indices.shape:
        raise ValueError("teacher top-k value/index shapes differ")
    if teacher_top_values.ndim != 2 or teacher_top_values.shape[0] != student_logits.shape[0]:
        raise ValueError("teacher and student token dimensions differ")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    teacher_probs = F.softmax(teacher_top_values.float() / temperature, dim=-1)
    # Do not materialize a full float32 [tokens, vocab] tensor: Qwen's large
    # vocabulary makes that several GiB even in this short screen.  The
    # normalization can remain in the model dtype; only the selected top-k
    # logits are promoted to float32 for the final loss.
    scaled_student = student_logits / temperature
    selected = scaled_student.gather(-1, teacher_top_indices).float()
    log_normalizer = torch.logsumexp(scaled_student, dim=-1, keepdim=True).float()
    selected_log_probs = selected - log_normalizer
    return -(teacher_probs * selected_log_probs).sum(dim=-1).mean() * (temperature**2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _sample_student_trajectory(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[int]:
    encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    encoded = _move_batch(encoded, device)
    prompt_length = int(encoded["input_ids"].shape[1])
    model.eval()
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    tokens = generated[0, prompt_length:].tolist()
    if not tokens:
        fallback = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        tokens = [int(fallback)]
    return [int(token) for token in tokens]


def _trajectory_logits(
    model: Any,
    prefix_ids: list[int],
    trajectory_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    ids = torch.tensor([prefix_ids + trajectory_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    outputs = model(input_ids=ids, attention_mask=mask, use_cache=False)
    start = len(prefix_ids) - 1
    stop = start + len(trajectory_ids)
    return outputs.logits[0, start:stop, :]


def _adapter_disabled(model: Any) -> Any:
    disable = getattr(model, "disable_adapter", None)
    return disable() if callable(disable) else nullcontext()


@contextmanager
def _adapter_merged_for_inference(model: Any) -> Any:
    """Temporarily fold LoRA deltas into base weights for long evaluations.

    PEFT's unmerged LoRA path adds a small matrix multiply to every targeted
    projection at every decode token.  That overhead is disproportionate for
    batch-two autoregressive ARC evaluation.  LoraModel supports a reversible
    merge, so checkpoint evaluation can use the fused base-weight path without
    changing the adapter saved on disk or the following training update.
    """

    base_model = getattr(model, "base_model", None)
    merge = getattr(base_model, "merge_adapter", None)
    unmerge = getattr(base_model, "unmerge_adapter", None)
    if not callable(merge) or not callable(unmerge):
        yield False
        return
    merge()
    try:
        yield True
    finally:
        unmerge()


def _parse_checkpoints(raw: str) -> list[int]:
    values = sorted({int(value.strip()) for value in raw.split(",") if value.strip()})
    if not values or values[0] <= 0:
        raise argparse.ArgumentTypeError("checkpoints must be positive comma-separated integers")
    return values


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--split-seed", type=int, default=20260829)
    parser.add_argument("--eval-fraction", type=float, default=0.15)
    parser.add_argument("--eval-task-limit", type=int, default=8)
    parser.add_argument("--train-task-limit", type=int, default=128)
    parser.add_argument("--train-views", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--eval-max-new-tokens", type=int, default=2048)
    parser.add_argument("--rollout-max-new-tokens", type=int, default=512)
    parser.add_argument("--rollout-temperature", type=float, default=0.7)
    parser.add_argument("--rollout-top-p", type=float, default=0.95)
    parser.add_argument("--teacher-top-k", type=int, default=32)
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument("--checkpoints", type=_parse_checkpoints, default=_parse_checkpoints("1,3,10"))
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--max-inference-batch-size", type=int, default=2)
    parser.add_argument("--batch-memory-fraction", type=float, default=0.98)
    parser.add_argument("--inference-probe-new-tokens", type=int, default=64)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser


def main() -> None:  # noqa: PLR0915
    args = _build_parser().parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is required")
    if args.eval_task_limit != 8:
        raise ValueError("the quick-screen protocol is frozen to exactly eight development tasks")
    if args.teacher_top_k <= 0:
        raise ValueError("--teacher-top-k must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    challenges = _load_json(args.challenges)
    solutions = _load_json(args.solutions)
    train_ids, dev_ids = _task_split(
        challenges,
        eval_fraction=args.eval_fraction,
        train_task_limit=args.train_task_limit,
        eval_task_limit=args.eval_task_limit,
        seed=args.split_seed,
    )
    if len(dev_ids) != 8 or set(train_ids).intersection(dev_ids):
        raise RuntimeError("invalid task-disjoint eight-task split")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        args.output_dir / "protocol.json",
        {
            "objective": "on_policy_privileged_topk_forward_distillation",
            "selection_role": "task_disjoint_public_dev8",
            "query_labels_used_for_training": False,
            "train_task_ids": train_ids,
            "dev_task_ids": dev_ids,
            "checkpoints": args.checkpoints,
            "challenges_sha256": _sha256(args.challenges),
            "solutions_sha256": _sha256(args.solutions),
            "script_sha256": _sha256(Path(__file__)),
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        },
    )

    print(f"loading model={args.model_path}", flush=True)
    model, tokenizer = _load_qwen_model(args.model_path, trust_remote_code=args.trust_remote_code)
    model.to(device)
    train_examples, train_stats = _encode_examples(
        tokenizer=tokenizer,
        challenges=challenges,
        solutions=solutions,
        task_ids=train_ids,
        views=args.train_views,
        max_length=args.max_length,
        training=True,
    )
    dev_examples, dev_stats = _encode_examples(
        tokenizer=tokenizer,
        challenges=challenges,
        solutions=solutions,
        task_ids=dev_ids,
        views=1,
        max_length=args.max_length,
        training=False,
    )
    if len({example.task_id for example in dev_examples}) != 8:
        raise RuntimeError(f"encoded development suite is not eight tasks: {dev_stats}")
    print(f"train_stats={json.dumps(train_stats)}", flush=True)
    print(f"dev_stats={json.dumps(dev_stats)}", flush=True)

    inference_probe = _probe_inference_batch_size(
        model,
        tokenizer,
        dev_examples,
        device,
        probe_new_tokens=min(args.eval_max_new_tokens, args.inference_probe_new_tokens),
        max_batch_size=args.max_inference_batch_size,
        memory_fraction=args.batch_memory_fraction,
    )
    inference_batch_size = int(inference_probe["selected_batch_size"])
    run_started = time.perf_counter()
    base = _evaluate(
        model,
        tokenizer,
        dev_examples,
        device,
        args.eval_max_new_tokens,
        label="base-dev8",
        progress_every=1,
        batch_size=inference_batch_size,
    )
    _atomic_json(args.output_dir / "base_dev8.json", base)

    from peft import LoraConfig, TaskType, get_peft_model

    targets = _language_linear_target_modules(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=targets,
        ),
    )
    _enable_checkpointing(model)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.0,
    )

    rng = random.Random(args.seed)
    order = list(range(len(train_examples)))
    rng.shuffle(order)
    trace: list[dict[str, Any]] = []
    evaluations: dict[str, Any] = {"0": base}
    max_updates = max(args.checkpoints)
    for update in range(1, max_updates + 1):
        example = train_examples[order[(update - 1) % len(order)]]
        rollout_started = time.perf_counter()
        trajectory = _sample_student_trajectory(
            model,
            tokenizer,
            example.prompt,
            device,
            max_new_tokens=args.rollout_max_new_tokens,
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
        )
        student_prefix = _token_ids(tokenizer, example.prompt)
        teacher_prefix = _token_ids(
            tokenizer,
            privileged_teacher_prompt(example.prompt, example.target),
        )

        model.eval()
        with _adapter_disabled(model), torch.no_grad():
            teacher_logits = _trajectory_logits(model, teacher_prefix, trajectory, device)
            teacher_top_values, teacher_top_indices = torch.topk(
                teacher_logits,
                k=min(args.teacher_top_k, int(teacher_logits.shape[-1])),
                dim=-1,
            )
        del teacher_logits
        model.train()
        optimizer.zero_grad(set_to_none=True)
        student_logits = _trajectory_logits(model, student_prefix, trajectory, device)
        loss = topk_forward_distillation_loss(
            student_logits,
            teacher_top_values,
            teacher_top_indices,
            temperature=args.distill_temperature,
        )
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).detach().cpu())
        optimizer.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        record = {
            "update": update,
            "task_id": example.task_id,
            "test_index": example.test_index,
            "view": example.view,
            "trajectory_tokens": len(trajectory),
            "loss": float(loss.detach().cpu()),
            "grad_norm": grad_norm,
            "seconds": time.perf_counter() - rollout_started,
        }
        trace.append(record)
        print(f"opsd_update={json.dumps(record)}", flush=True)
        del student_logits, teacher_top_values, teacher_top_indices, loss
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if update in args.checkpoints:
            checkpoint_dir = args.output_dir / f"step_{update}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            with _adapter_merged_for_inference(model) as merged_for_evaluation:
                print(
                    f"opsd_eval_adapter_merged={json.dumps(bool(merged_for_evaluation))}",
                    flush=True,
                )
                result = _evaluate(
                    model,
                    tokenizer,
                    dev_examples,
                    device,
                    args.eval_max_new_tokens,
                    label=f"opsd-step{update}-dev8",
                    progress_every=1,
                    batch_size=inference_batch_size,
                )
            evaluations[str(update)] = result
            _atomic_json(checkpoint_dir / "dev8.json", result)
            _atomic_json(
                args.output_dir / "progress.json",
                {
                    "status": "running" if update < max_updates else "complete",
                    "updates": update,
                    "trace": trace,
                    "evaluations": evaluations,
                },
            )

    summary = {
        "status": "complete",
        "objective": "on_policy_privileged_topk_forward_distillation",
        "train_task_ids": train_ids,
        "dev_task_ids": dev_ids,
        "query_labels_used_for_training": False,
        "train_stats": train_stats,
        "dev_stats": dev_stats,
        "inference_probe": inference_probe,
        "inference_batch_size": inference_batch_size,
        "lora_target_modules": targets,
        "trace": trace,
        "evaluations": evaluations,
        "elapsed_seconds": time.perf_counter() - run_started,
    }
    _atomic_json(args.output_dir / "run.json", summary)
    (args.output_dir / "COMPLETE").write_text("complete\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
