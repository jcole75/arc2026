#!/usr/bin/env python3
"""Execution-reward GRPO for the verified Qwen3.5-9B ARC SFT adapter.

The model receives public-training demonstrations and query inputs only.  A
trusted host extracts and audits transform(grid), executes it in Bubblewrap,
and compares its outputs with host-only public-training labels.  Evaluation
panels are excluded by task id and exact serialized content before training.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

try:
    from build_qwen_pseudocode_code_distill_corpus import prompt_for_task
    from build_verified_opencode_teacher_corpus import (
        canonicalize_and_audit,
        execute_canonical_solver,
        valid_grid,
    )
    from train_qwen35_arc_text_lora import _enable_checkpointing, _load_qwen_model
except ModuleNotFoundError:
    from scripts.build_qwen_pseudocode_code_distill_corpus import prompt_for_task
    from scripts.build_verified_opencode_teacher_corpus import (
        canonicalize_and_audit,
        execute_canonical_solver,
        valid_grid,
    )
    from scripts.train_qwen35_arc_text_lora import _enable_checkpointing, _load_qwen_model


SCHEMA = "qwen35-9b-arc-execution-grpo-v1"
SYSTEM = "You solve ARC tasks by inferring one general executable rule."
PYTHON_FENCE = re.compile(r"```python\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_task_hash(task: Any) -> str:
    encoded = json.dumps(task, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def chat_prefix(task: dict[str, Any]) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_for_task(task)}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def extract_source(text: str) -> str | None:
    matches = PYTHON_FENCE.findall(text)
    if matches:
        return matches[-1].strip()
    marker = text.rfind("def transform(")
    return text[marker:].strip() if marker >= 0 else None


def grid_similarity(actual: Any, expected: Any) -> float:
    if not valid_grid(actual) or not valid_grid(expected):
        return 0.0
    if len(actual) != len(expected) or len(actual[0]) != len(expected[0]):
        return 0.0
    total = sum(len(row) for row in expected)
    return sum(a == b for row_a, row_b in zip(actual, expected) for a, b in zip(row_a, row_b)) / total


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def score_completion(
    *, task_id: str, task: dict[str, Any], query_outputs: list[Any], text: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "task_id": task_id,
        "reward": 0.0,
        "protocol": "PSEUDOCODE" in text and "PYTHON" in text,
        "completion_chars": len(text),
    }
    source = extract_source(text)
    if not source:
        result["failure"] = "missing_source"
        return result
    canonical, reasons = canonicalize_and_audit(
        source, task_id=task_id, public_test_outputs=query_outputs
    )
    if canonical is None:
        result.update(failure="static_audit", audit_reasons=reasons)
        return result
    inputs = [row["input"] for row in task["train"]] + [row["input"] for row in task["test"]]
    execution = execute_canonical_solver(canonical, inputs=inputs, timeout_seconds=timeout_seconds)
    result.update(source_sha256=hashlib.sha256(canonical.encode()).hexdigest(), execution_ok=execution.get("ok") is True)
    if execution.get("ok") is not True:
        result.update(failure="execution", execution_error=str(execution.get("error") or "")[-1000:])
        return result
    outputs = execution["outputs"]
    demo_targets = [row["output"] for row in task["train"]]
    demo_outputs = outputs[: len(demo_targets)]
    query_actual = outputs[len(demo_targets) :]
    demo_exact = [actual == expected for actual, expected in zip(demo_outputs, demo_targets)]
    query_exact = [actual == expected for actual, expected in zip(query_actual, query_outputs)]
    demo_cell = mean([grid_similarity(a, b) for a, b in zip(demo_outputs, demo_targets)])
    query_cell = mean([grid_similarity(a, b) for a, b in zip(query_actual, query_outputs)])
    all_demo = len(demo_exact) == len(demo_targets) and all(demo_exact)
    all_query = len(query_exact) == len(query_outputs) and all(query_exact)
    reward = (
        0.10
        + (0.05 if result["protocol"] else 0.0)
        + 0.40 * demo_cell
        + 1.00 * mean([float(v) for v in demo_exact])
        + (1.50 if all_demo else 0.0)
        + 0.80 * query_cell
        + 4.00 * mean([float(v) for v in query_exact])
        + (3.00 if all_query else 0.0)
    )
    result.update(
        reward=reward,
        demo_cell_accuracy=demo_cell,
        query_cell_accuracy=query_cell,
        demo_exact=sum(demo_exact),
        demo_count=len(demo_targets),
        query_exact=sum(query_exact),
        query_count=len(query_outputs),
        all_demonstrations_exact=all_demo,
        all_queries_exact=all_query,
    )
    return result


def completion_logps(model: Any, ids: list[int], prompt_tokens: int, device: torch.device) -> torch.Tensor:
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(input_ids=tensor, attention_mask=torch.ones_like(tensor), use_cache=False).logits
    selected = torch.gather(F.log_softmax(logits[:, :-1].float(), dim=-1), 2, tensor[:, 1:].unsqueeze(-1)).squeeze(-1)
    return selected[0, prompt_tokens - 1 :]


def set_adapter(model: Any, name: str, *, train_default: bool) -> None:
    model.set_adapter(name)
    for parameter_name, parameter in model.named_parameters():
        parameter.requires_grad = train_default and ".default." in parameter_name


@torch.inference_mode()
def sample_group(
    model: Any, tokenizer: Any, prompt: str, *, group_size: int, max_new_tokens: int,
    temperature: float, top_p: float, device: torch.device,
) -> tuple[list[int], list[list[int]], list[str]]:
    model.eval()
    encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    prompt_ids = encoded["input_ids"][0].tolist()
    batch = encoded["input_ids"].repeat(group_size, 1).to(device)
    masks = encoded["attention_mask"].repeat(group_size, 1).to(device)
    generated = model.generate(
        input_ids=batch,
        attention_mask=masks,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    completion_ids: list[list[int]] = []
    texts: list[str] = []
    start = batch.shape[1]
    for row in generated:
        values = row[start:].tolist()
        while values and values[-1] == tokenizer.pad_token_id:
            values.pop()
        completion_ids.append(values)
        texts.append(tokenizer.decode(values, skip_special_tokens=True))
    return prompt_ids, completion_ids, texts


def choose_schedule(
    task_ids: list[str], accepted_ids: set[str], *, groups: int, seed: int,
) -> list[str]:
    accepted = sorted((x for x in task_ids if x in accepted_ids), key=lambda x: hashlib.sha256(f"{seed}:a:{x}".encode()).hexdigest())
    new = sorted((x for x in task_ids if x not in accepted_ids), key=lambda x: hashlib.sha256(f"{seed}:n:{x}".encode()).hexdigest())
    schedule: list[str] = []
    while len(schedule) < groups and (accepted or new):
        source = accepted if len(schedule) % 2 == 0 and accepted else new if new else accepted
        schedule.append(source.pop(0))
    if len(schedule) != groups:
        raise ValueError(f"requested {groups} groups from only {len(task_ids)} tasks")
    return schedule


def main() -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--accepted-corpus", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path)
    parser.add_argument("--forbidden-challenges", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=24)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--execution-timeout", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    if min(args.groups, args.group_size, args.iterations, args.max_new_tokens) <= 0:
        raise SystemExit("group and generation counts must be positive")
    if args.group_size < 2:
        raise SystemExit("GRPO requires group_size >= 2")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 CUDA is required")

    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    if set(challenges) != set(solutions):
        raise SystemExit("challenge and solution task IDs differ")
    forbidden_ids: set[str] = set()
    forbidden_hashes: set[str] = set()
    for path in args.forbidden_challenges:
        payload = json.loads(path.read_text())
        forbidden_ids.update(payload)
        forbidden_hashes.update(canonical_task_hash(task) for task in payload.values())
    training_ids = sorted(
        task_id for task_id, task in challenges.items()
        if task_id not in forbidden_ids and canonical_task_hash(task) not in forbidden_hashes
    )
    accepted_ids = {
        json.loads(line)["task_id"]
        for line in args.accepted_corpus.read_text().splitlines() if line.strip()
    }
    schedule = choose_schedule(training_ids, accepted_ids, groups=args.groups, seed=args.seed)
    offline_groups: dict[str, list[dict[str, Any]]] = {}
    if args.rollouts is not None:
        rollout_rows = [json.loads(line) for line in args.rollouts.read_text().splitlines() if line.strip()]
        for row in rollout_rows:
            if row.get("task_id") not in schedule or row.get("query_labels_in_prompt") is not False:
                raise SystemExit("rollout violates frozen schedule or label-visibility contract")
            offline_groups.setdefault(row["task_id"], []).append(row)
        if set(offline_groups) != set(schedule) or any(len(rows) != args.group_size for rows in offline_groups.values()):
            raise SystemExit("rollout groups are incomplete")
    args.output_dir.mkdir(parents=True)
    atomic_json(args.output_dir / "SPLIT_RECEIPT.json", {
        "schema": SCHEMA,
        "training_source": "ARC-AGI-2 public training",
        "available_training_tasks": len(training_ids),
        "scheduled_task_ids": schedule,
        "forbidden_task_ids": sorted(forbidden_ids),
        "forbidden_exact_content_overlap": [],
        "query_labels_visible_to_model": False,
        "inputs": {
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
            "accepted_corpus_sha256": sha256(args.accepted_corpus),
            "forbidden_challenge_sha256": [sha256(path) for path in args.forbidden_challenges],
        },
    })

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    base, tokenizer = _load_qwen_model(args.model_path, trust_remote_code=args.trust_remote_code)
    base.to(device)
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=True)
    model.load_adapter(args.adapter_path, adapter_name="reference", is_trainable=False)
    set_adapter(model, "default", train_default=True)
    train_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(train_parameters, lr=args.learning_rate, weight_decay=0.0)
    started = time.perf_counter()
    trace_path = args.output_dir / "rollouts.jsonl"
    updates = 0
    task_summaries: list[dict[str, Any]] = []

    for group_index, task_id in enumerate(schedule, 1):
        task = challenges[task_id]
        prompt = chat_prefix(task)
        if args.rollouts is None:
            set_adapter(model, "default", train_default=False)
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            model.config.use_cache = True
            prompt_ids, sampled_ids, texts = sample_group(
                model, tokenizer, prompt, group_size=args.group_size,
                max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                top_p=args.top_p, device=device,
            )
        else:
            rows = sorted(offline_groups[task_id], key=lambda row: row["sample"])
            if any(row.get("prompt") != prompt for row in rows):
                raise SystemExit(f"rollout prompt mismatch for {task_id}")
            prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            texts = [row["text"] for row in rows]
            sampled_ids = [list(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts]
        rewards = [
            score_completion(
                task_id=task_id, task=task, query_outputs=solutions[task_id],
                text=text, timeout_seconds=args.execution_timeout,
            )
            for text in texts
        ]
        values = [float(row["reward"]) for row in rewards]
        center = mean(values)
        variance = mean([(value - center) ** 2 for value in values])
        scale = math.sqrt(variance + 1e-8)
        advantages = [(value - center) / scale for value in values]
        sequences = [prompt_ids + completion for completion in sampled_ids]

        if variance <= 1e-12:
            summary = {
                "group": group_index,
                "task_id": task_id,
                "rewards": values,
                "advantages": advantages,
                "exact_query_samples": sum(row.get("all_queries_exact") is True for row in rewards),
                "exact_demo_samples": sum(row.get("all_demonstrations_exact") is True for row in rewards),
                "completion_tokens": [len(row) for row in sampled_ids],
                "skipped_zero_reward_variance": True,
                "elapsed_seconds": time.perf_counter() - started,
            }
            task_summaries.append(summary)
            with trace_path.open("a") as handle:
                for sample_index, (text, reward) in enumerate(zip(texts, rewards)):
                    handle.write(json.dumps({
                        "group": group_index, "sample": sample_index, "task_id": task_id,
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "query_labels_in_prompt": False, "text": text, "score": reward,
                    }, separators=(",", ":")) + "\n")
            atomic_json(args.output_dir / "PROGRESS.json", {
                "status": "running", "groups_complete": group_index,
                "groups_planned": args.groups, "updates": updates,
                "last_group": summary, "elapsed_seconds": time.perf_counter() - started,
            })
            print(json.dumps({
                "event": "grpo_group_skipped", "group": group_index,
                "task_id": task_id, "reason": "zero_reward_variance",
                "elapsed_seconds": time.perf_counter() - started,
            }, sort_keys=True), flush=True)
            continue

        old_logps: list[torch.Tensor] = []
        reference_logps: list[torch.Tensor] = []
        set_adapter(model, "reference" if args.rollouts is not None else "default", train_default=False)
        model.config.use_cache = False
        with torch.no_grad():
            for sequence in sequences:
                old_logps.append(completion_logps(model, sequence, len(prompt_ids), device).float().cpu())
        set_adapter(model, "reference", train_default=False)
        with torch.no_grad():
            for sequence in sequences:
                reference_logps.append(completion_logps(model, sequence, len(prompt_ids), device).float().cpu())

        _enable_checkpointing(model)
        for iteration in range(1, args.iterations + 1):
            set_adapter(model, "default", train_default=True)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            kls = []
            for sequence, old_cpu, reference_cpu, advantage in zip(
                sequences, old_logps, reference_logps, advantages
            ):
                current = completion_logps(model, sequence, len(prompt_ids), device)
                old = old_cpu.to(device)
                reference = reference_cpu.to(device)
                ratio = torch.exp(current - old)
                clipped = torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon)
                advantage_tensor = torch.tensor(advantage, device=device)
                policy = -torch.minimum(ratio * advantage_tensor, clipped * advantage_tensor)
                delta = reference - current
                kl = torch.exp(delta) - delta - 1.0
                loss = (policy + args.kl_beta * kl).mean() / args.group_size
                loss.backward()
                losses.append(float(loss.detach().cpu()) * args.group_size)
                kls.append(float(kl.mean().detach().cpu()))
            torch.nn.utils.clip_grad_norm_(train_parameters, 1.0)
            optimizer.step()
            updates += 1
            print(json.dumps({
                "event": "grpo_update", "update": updates, "group": group_index,
                "iteration": iteration, "task_id": task_id,
                "mean_loss": mean(losses), "mean_kl": mean(kls),
                "mean_reward": center, "reward_std": math.sqrt(variance),
                "elapsed_seconds": time.perf_counter() - started,
            }, sort_keys=True), flush=True)

        summary = {
            "group": group_index,
            "task_id": task_id,
            "rewards": values,
            "advantages": advantages,
            "exact_query_samples": sum(row.get("all_queries_exact") is True for row in rewards),
            "exact_demo_samples": sum(row.get("all_demonstrations_exact") is True for row in rewards),
            "completion_tokens": [len(row) for row in sampled_ids],
            "elapsed_seconds": time.perf_counter() - started,
        }
        task_summaries.append(summary)
        with trace_path.open("a") as handle:
            for sample_index, (text, reward) in enumerate(zip(texts, rewards)):
                handle.write(json.dumps({
                    "group": group_index, "sample": sample_index, "task_id": task_id,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "query_labels_in_prompt": False, "text": text, "score": reward,
                }, separators=(",", ":")) + "\n")
        atomic_json(args.output_dir / "PROGRESS.json", {
            "status": "running", "groups_complete": group_index,
            "groups_planned": args.groups, "updates": updates,
            "last_group": summary, "elapsed_seconds": time.perf_counter() - started,
        })

    set_adapter(model, "default", train_default=False)
    with contextlib.suppress(Exception):
        model.delete_adapter("reference")
    model.set_adapter("default")
    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    receipt = {
        "schema": SCHEMA,
        "status": "complete",
        "base_model": str(Path(args.model_path).resolve()),
        "initial_adapter": {"path": str(Path(args.adapter_path).resolve()), "sha256": sha256(Path(args.adapter_path) / "adapter_model.safetensors")},
        "groups": args.groups,
        "group_size": args.group_size,
        "iterations_per_group": args.iterations,
        "optimizer_updates": updates,
        "learning_rate": args.learning_rate,
        "clip_epsilon": args.clip_epsilon,
        "kl_beta": args.kl_beta,
        "max_new_tokens": args.max_new_tokens,
        "offline_rollouts": str(args.rollouts.resolve()) if args.rollouts else None,
        "offline_rollouts_sha256": sha256(args.rollouts) if args.rollouts else None,
        "exact_query_samples": sum(row["exact_query_samples"] for row in task_summaries),
        "exact_demo_samples": sum(row["exact_demo_samples"] for row in task_summaries),
        "elapsed_seconds": time.perf_counter() - started,
        "query_labels_visible_to_model": False,
        "task_summaries": task_summaries,
    }
    atomic_json(args.output_dir / "TRAINING_COMPLETE.json", receipt)
    atomic_json(args.output_dir / "PROGRESS.json", {"status": "complete", **receipt})
    print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
