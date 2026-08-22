#!/usr/bin/env python3
"""Train/evaluate a text-only Qwen3.5 LoRA adapter on public ARC tasks.

This is intentionally a small, standard Transformers + PEFT path rather than
an Unsloth/QLoRA path.  The GH200 host is ARM64 and the base model is large
enough to fit in BF16 on its 96 GiB CUDA device, so the base is frozen in BF16
and only LoRA weights receive optimizer state.

The split is by whole task id.  Geometric views are generated only for train
tasks, never for evaluation tasks.  ARC2 holdout30 is not a valid training
source and is not accepted by this script's default invocation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader


SYSTEM_PROMPT = """You solve ARC-AGI grid transformation puzzles.
Each color is an integer 0-9. Grids are 2D arrays of integers.
Infer one transformation that maps every training input grid to its output grid.
Apply it to the test input and return only the final test output as a JSON 2D array.
Do not include markdown or explanatory prose."""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHALLENGES = PROJECT_ROOT / "data" / "arc-agi-2_training_challenges.json"
DEFAULT_SOLUTIONS = PROJECT_ROOT / "data" / "arc-agi-2_training_solutions.json"
DEFAULT_ADDITIONAL_TRAIN_CHALLENGES = PROJECT_ROOT / "data" / "arc-agi-2_evaluation_challenges.json"
DEFAULT_ADDITIONAL_TRAIN_SOLUTIONS = PROJECT_ROOT / "data" / "arc-agi-2_evaluation_solutions.json"
DEFAULT_EXCLUDED_EVAL_IDS = PROJECT_ROOT / "data" / "arc2_holdout30_task_ids.json"
DEFAULT_HOLDOUT_CHALLENGES = Path(
    "/lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/challenges.json"
)
DEFAULT_HOLDOUT_SOLUTIONS = Path(
    "/lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/solutions.json"
)
DEFAULT_OUTPUT = Path("/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/arc_sft_lora")


@dataclass(frozen=True)
class Example:
    task_id: str
    test_index: int
    view: int
    prompt: str
    target: list[list[int]]
    input_ids: list[int]
    labels: list[int]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _grid_text(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(int(cell)) for cell in row) for row in grid)


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0]) if grid else 0


def _build_user_prompt(task: dict[str, Any], test_index: int) -> str:
    parts = ["Training examples:"]
    for index, pair in enumerate(task["train"], start=1):
        input_grid = pair["input"]
        output_grid = pair["output"]
        in_rows, in_cols = _shape(input_grid)
        out_rows, out_cols = _shape(output_grid)
        parts.append(f"\nExample {index} input (shape {in_rows}x{in_cols}):")
        parts.append(_grid_text(input_grid))
        parts.append(f"Example {index} output (shape {out_rows}x{out_cols}):")
        parts.append(_grid_text(output_grid))
    test_input = task["test"][test_index]["input"]
    test_rows, test_cols = _shape(test_input)
    parts.append(f"\nTest input (shape {test_rows}x{test_cols}):")
    parts.append(_grid_text(test_input))
    parts.append("\nTest output:")
    return "\n".join(parts)


def _dihedral(grid: list[list[int]], view: int) -> list[list[int]]:
    """Return one of the eight exact grid dihedral views."""
    array = torch.tensor(grid, dtype=torch.long)
    rotation = view % 4
    if view >= 4:
        array = torch.flip(array, dims=(1,))
    if rotation:
        array = torch.rot90(array, k=rotation, dims=(0, 1))
    return array.tolist()


def _view_task(task: dict[str, Any], solution: list[list[int]], view: int) -> tuple[dict[str, Any], list[list[int]]]:
    transformed = {
        "train": [
            {
                "input": _dihedral(pair["input"], view),
                "output": _dihedral(pair["output"], view),
            }
            for pair in task["train"]
        ],
        "test": [{"input": _dihedral(item["input"], view)} for item in task["test"]],
    }
    return transformed, _dihedral(solution, view)


def _chat_text(user_prompt: str, target: list[list[int]]) -> tuple[str, str]:
    prompt = (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    target_text = json.dumps(target, separators=(",", ":")) + "<|im_end|>"
    return prompt, target_text


def _task_split(
    challenges: dict[str, Any],
    *,
    eval_fraction: float,
    train_task_limit: int | None,
    eval_task_limit: int | None,
    seed: int,
) -> tuple[list[str], list[str]]:
    task_ids = sorted(challenges)
    rng = random.Random(seed)
    rng.shuffle(task_ids)
    eval_count = max(1, int(round(len(task_ids) * eval_fraction)))
    eval_ids = task_ids[:eval_count]
    train_ids = task_ids[eval_count:]
    if train_task_limit is not None:
        train_ids = train_ids[: max(0, train_task_limit)]
    if eval_task_limit is not None:
        eval_ids = eval_ids[: max(0, eval_task_limit)]
    return train_ids, eval_ids


def _read_task_id_list(path: Path) -> set[str]:
    payload = _load_json(path)
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict) and isinstance(payload.get("task_ids"), list):
        values = payload["task_ids"]
    else:
        raise TypeError(f"Expected a JSON list or {{'task_ids': [...]}} in {path}")
    return {str(value) for value in values}


def _encode_examples(
    *,
    tokenizer: Any,
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    task_ids: list[str],
    views: int,
    max_length: int,
    training: bool,
) -> tuple[list[Example], dict[str, int]]:
    examples: list[Example] = []
    stats = {"tasks": 0, "rows": 0, "kept": 0, "skipped_long": 0, "skipped_missing_solution": 0}
    for task_id in task_ids:
        task = challenges[task_id]
        task_solutions = solutions.get(task_id)
        if not isinstance(task_solutions, list):
            stats["skipped_missing_solution"] += 1
            continue
        stats["tasks"] += 1
        task_views = max(1, views) if training else 1
        for test_index, solution in enumerate(task_solutions):
            if test_index >= len(task.get("test", [])) or not isinstance(solution, list):
                stats["skipped_missing_solution"] += 1
                continue
            for view in range(task_views):
                view_task, view_solution = _view_task(task, solution, view)
                user_prompt = _build_user_prompt(view_task, test_index)
                prompt_text, target_text = _chat_text(user_prompt, view_solution)
                prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
                full_ids = [*prompt_ids, *target_ids]
                stats["rows"] += 1
                if len(full_ids) > max_length:
                    stats["skipped_long"] += 1
                    continue
                examples.append(
                    Example(
                        task_id=task_id,
                        test_index=test_index,
                        view=view,
                        prompt=prompt_text,
                        target=view_solution,
                        input_ids=full_ids,
                        labels=[-100] * len(prompt_ids) + target_ids,
                    )
                )
                stats["kept"] += 1
    return examples, stats


def _collate(batch: list[Example], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_length = max(len(item.input_ids) for item in batch)
    input_ids = torch.full((len(batch), max_length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_length), dtype=torch.long)
    labels = torch.full((len(batch), max_length), -100, dtype=torch.long)
    for row, item in enumerate(batch):
        length = len(item.input_ids)
        input_ids[row, :length] = torch.tensor(item.input_ids, dtype=torch.long)
        attention_mask[row, :length] = 1
        labels[row, :length] = torch.tensor(item.labels, dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _language_linear_target_modules(model: nn.Module) -> list[str]:
    excluded = {"lm_head", "embed_tokens", "classifier"}
    excluded_markers = ("vision", "visual", "projector", "merger", "mtp")
    leaves: set[str] = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        lowered = name.lower()
        if any(marker in lowered for marker in excluded_markers):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in excluded:
            leaves.add(leaf)
    if not leaves:
        raise RuntimeError("Could not discover language-model Linear modules for LoRA")
    return sorted(leaves)


def _load_qwen_model(model_path: str, *, trust_remote_code: bool) -> tuple[Any, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Tokenizer has no pad, EOS, or unknown token")

    model_cls = None
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

        model_cls = Qwen3_5ForConditionalGeneration
    except (ImportError, AttributeError):
        pass
    if model_cls is None:
        from transformers import AutoModelForCausalLM

        model_cls = AutoModelForCausalLM
    model = model_cls.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    return model, tokenizer


def _enable_checkpointing(model: Any) -> None:
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _tokenize_generation_batch(tokenizer: Any, examples: list[Example]) -> dict[str, torch.Tensor]:
    tokenizer.padding_side = "left"
    return tokenizer(
        [example.prompt for example in examples],
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )


@torch.inference_mode()
def _probe_inference_batch_size(
    model: Any,
    tokenizer: Any,
    examples: list[Example],
    device: torch.device,
    *,
    probe_new_tokens: int,
    max_batch_size: int,
    memory_fraction: float,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"selected_batch_size": 1, "records": [{"batch_size": 1, "status": "cpu_no_probe"}]}
    candidates = [1]
    while candidates[-1] * 2 <= max(1, max_batch_size):
        candidates.append(candidates[-1] * 2)
    representative = sorted(examples, key=lambda item: len(item.input_ids), reverse=True)
    total_memory = torch.cuda.get_device_properties(device).total_memory
    records: list[dict[str, Any]] = []
    selected = 0
    model.eval()
    for batch_size in candidates:
        batch_examples = representative[:batch_size]
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            encoded = _tokenize_generation_batch(tokenizer, batch_examples)
            encoded = _move_batch(encoded, device)
            model.generate(
                **encoded,
                max_new_tokens=probe_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
            safe = peak <= int(total_memory * memory_fraction)
            records.append(
                {
                    "batch_size": batch_size,
                    "status": "safe" if safe else "headroom_exceeded",
                    "peak_memory_mib": peak / (1024 * 1024),
                    "elapsed_seconds": time.perf_counter() - started,
                    "probe_new_tokens": probe_new_tokens,
                }
            )
            if not safe:
                break
            selected = batch_size
        except torch.cuda.OutOfMemoryError as exc:
            records.append(
                {
                    "batch_size": batch_size,
                    "status": "oom",
                    "error": str(exc)[:400],
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            break
        finally:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            gc.collect()
    if selected == 0:
        raise RuntimeError(f"Inference batch-size probe found no safe batch: {records}")
    result = {"selected_batch_size": selected, "memory_fraction": memory_fraction, "records": records}
    print(f"inference_batch_probe={json.dumps(result)}", flush=True)
    return result


def _probe_training_batch_size(
    model: Any,
    tokenizer: Any,
    examples: list[Example],
    device: torch.device,
    *,
    requested_batch_size: int,
    max_batch_size: int,
    memory_fraction: float,
) -> tuple[int, dict[str, Any]]:
    if not torch.cuda.is_available():
        return 1, {"selected_batch_size": 1, "records": [{"batch_size": 1, "status": "cpu_no_probe"}]}
    if requested_batch_size > 0:
        candidates = [requested_batch_size]
    else:
        candidates = [1]
        while candidates[-1] * 2 <= max(1, max_batch_size):
            candidates.append(candidates[-1] * 2)
    representative = sorted(examples, key=lambda item: len(item.input_ids), reverse=True)
    total_memory = torch.cuda.get_device_properties(device).total_memory
    records: list[dict[str, Any]] = []
    selected = 0
    model.train()
    for batch_size in candidates:
        batch_examples = representative[:batch_size]
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        probe_optimizer = None
        try:
            batch = _move_batch(_collate(batch_examples, int(tokenizer.pad_token_id)), device)
            # AdamW allocates its moment tensors lazily on the first step. A
            # backward-only probe materially understates steady-state memory
            # for large LoRA ranks, so perform a zero-LR step as well.
            probe_optimizer = torch.optim.AdamW(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                lr=0.0,
                weight_decay=0.0,
            )
            outputs = model(**batch)
            outputs.loss.backward()
            probe_optimizer.step()
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
            safe = peak <= int(total_memory * memory_fraction)
            records.append(
                {
                    "batch_size": batch_size,
                    "status": "safe" if safe else "headroom_exceeded",
                    "peak_memory_mib": peak / (1024 * 1024),
                    "elapsed_seconds": time.perf_counter() - started,
                    "includes_optimizer_step": True,
                }
            )
            if not safe:
                break
            selected = batch_size
        except torch.cuda.OutOfMemoryError as exc:
            records.append(
                {
                    "batch_size": batch_size,
                    "status": "oom",
                    "error": str(exc)[:400],
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            break
        finally:
            if probe_optimizer is not None:
                del probe_optimizer
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            gc.collect()
    if selected == 0:
        raise RuntimeError(f"Training batch-size probe found no safe batch: {records}")
    result = {
        "selected_batch_size": selected,
        "requested_batch_size": requested_batch_size,
        "memory_fraction": memory_fraction,
        "records": records,
    }
    print(f"training_batch_probe={json.dumps(result)}", flush=True)
    return selected, result


def _extract_grid(text: str) -> list[list[int]] | None:
    clean = text.replace("<|im_end|>", "").replace("```json", "").replace("```", "")
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", clean):
        try:
            candidate, _ = decoder.raw_decode(clean[match.start() :])
        except json.JSONDecodeError:
            continue
        if (
            isinstance(candidate, list)
            and candidate
            and all(isinstance(row, list) and row for row in candidate)
            and len({len(row) for row in candidate}) == 1
            and all(isinstance(cell, int) and 0 <= cell <= 9 for row in candidate for cell in row)
        ):
            return candidate
    return None


@torch.inference_mode()
def _evaluate(
    model: Any,
    tokenizer: Any,
    examples: list[Example],
    device: torch.device,
    max_new_tokens: int,
    *,
    label: str,
    progress_every: int,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    started = time.perf_counter()
    generated_tokens = 0
    exact_rows = 0
    rows: list[dict[str, Any]] = []
    task_hits: dict[str, list[bool]] = {}
    for batch_start in range(0, len(examples), max(1, batch_size)):
        batch_examples = examples[batch_start : batch_start + max(1, batch_size)]
        encoded = _tokenize_generation_batch(tokenizer, batch_examples)
        encoded = _move_batch(encoded, device)
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        input_width = int(encoded["input_ids"].shape[1])
        for offset, example in enumerate(batch_examples):
            index = batch_start + offset
            generated_row = generated[offset, input_width:]
            raw = tokenizer.decode(generated_row, skip_special_tokens=False)
            row_generated_tokens = sum(
                1 for token_id in generated_row.tolist() if token_id != tokenizer.pad_token_id
            )
            generated_tokens += row_generated_tokens
            predicted = _extract_grid(raw)
            exact = predicted == example.target
            exact_rows += int(exact)
            task_hits.setdefault(example.task_id, []).append(exact)
            rows.append(
                {
                    "index": index,
                    "task_id": example.task_id,
                    "test_index": example.test_index,
                    "view": example.view,
                    "exact": exact,
                    "parsed": predicted is not None,
                    "generated_tokens": row_generated_tokens,
                    "hit_token_cap": row_generated_tokens >= max_new_tokens,
                    "prediction": predicted,
                    "target": example.target,
                    "raw": raw[:4000],
                }
            )
            completed = index + 1
            if progress_every > 0 and (completed % progress_every == 0 or completed == len(examples)):
                elapsed = time.perf_counter() - started
                average_seconds = elapsed / completed
                remaining = max(0, len(examples) - completed)
                eta = remaining * average_seconds
                token_rate = generated_tokens / elapsed if elapsed > 0 else 0.0
                print(
                    f"[{label}] {completed}/{len(examples)} queries "
                    f"elapsed={elapsed:.1f}s avg={average_seconds:.2f}s/query "
                    f"gen_tokens={generated_tokens} tok/s={token_rate:.1f} "
                    f"exact={exact_rows} batch={batch_size} eta={eta:.1f}s",
                    flush=True,
                )
    return {
        "rows": len(rows),
        "exact_rows": exact_rows,
        "parse_rows": sum(bool(row["parsed"]) for row in rows),
        "tasks": len(task_hits),
        "exact_tasks": sum(all(hits) for hits in task_hits.values()),
        "elapsed_seconds": time.perf_counter() - started,
        "generated_tokens": generated_tokens,
        "capped_rows": sum(bool(row["hit_token_cap"]) for row in rows),
        "rows_detail": rows,
    }


def _evaluation_keys(examples: list[Example]) -> list[tuple[str, int, int]]:
    return [(item.task_id, item.test_index, item.view) for item in examples]


def _cached_evaluation(
    run: dict[str, Any],
    name: str,
    examples: list[Example],
) -> dict[str, Any]:
    result = run.get(name)
    if not isinstance(result, dict) or not isinstance(result.get("rows_detail"), list):
        raise ValueError(f"Cached base evaluation is missing {name}.rows_detail")
    cached_keys = [
        (str(row.get("task_id")), int(row.get("test_index", -1)), int(row.get("view", -1)))
        for row in result["rows_detail"]
    ]
    expected_keys = _evaluation_keys(examples)
    if cached_keys != expected_keys:
        raise ValueError(
            f"Cached {name} keys do not match this run: "
            f"cached={len(cached_keys)} expected={len(expected_keys)}"
        )
    return result


def _cached_evaluation_summary(
    run: dict[str, Any],
    name: str,
    examples: list[Example],
) -> dict[str, Any]:
    """Load an explicitly aggregate-only base result after a lost post-eval process.

    This recovery path is intentionally separate from --base-eval-json: it cannot
    support cell-accuracy or per-query transition analysis and is marked in the
    saved metadata so downstream reporting never mistakes it for row-level data.
    """
    result = run.get(name)
    if not isinstance(result, dict):
        raise ValueError(f"Aggregate base evaluation is missing {name}")
    expected_rows = len(examples)
    if int(result.get("rows", -1)) != expected_rows:
        raise ValueError(
            f"Aggregate {name} row count does not match this run: "
            f"cached={result.get('rows')} expected={expected_rows}"
        )
    recovered = dict(result)
    recovered["rows_detail"] = []
    recovered["detail_level"] = "aggregate_only_recovered_from_log"
    return recovered


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _linear_schedule(optimizer: Any, warmup_steps: int, total_steps: int) -> Any:
    def scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        remaining = max(1, total_steps - warmup_steps)
        return max(0.0, float(total_steps - step) / remaining)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument(
        "--additional-train-challenges",
        type=Path,
        default=DEFAULT_ADDITIONAL_TRAIN_CHALLENGES,
        help="Optional additional labeled tasks, such as ARC2 eval tasks outside holdout30.",
    )
    parser.add_argument(
        "--additional-train-solutions",
        type=Path,
        default=DEFAULT_ADDITIONAL_TRAIN_SOLUTIONS,
    )
    parser.add_argument("--exclude-additional-train-task-ids", type=Path, default=DEFAULT_EXCLUDED_EVAL_IDS)
    parser.add_argument("--holdout-challenges", type=Path, default=DEFAULT_HOLDOUT_CHALLENGES)
    parser.add_argument("--holdout-solutions", type=Path, default=DEFAULT_HOLDOUT_SOLUTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Task split seed; defaults to --seed so existing invocations are unchanged.",
    )
    parser.add_argument("--eval-fraction", type=float, default=0.15)
    parser.add_argument("--train-task-limit", type=int, default=None)
    parser.add_argument("--eval-task-limit", type=int, default=None)
    parser.add_argument("--train-views", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--inference-probe-new-tokens", type=int, default=128)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Training microbatch size; 0 runs a conservative GPU sizing probe and selects automatically.",
    )
    parser.add_argument("--max-train-batch-size", type=int, default=8)
    parser.add_argument("--max-inference-batch-size", type=int, default=2)
    parser.add_argument("--batch-memory-fraction", type=float, default=0.85)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--max-train-updates",
        type=int,
        default=None,
        help="Optional reproducible optimizer-update cap; defaults to all requested epochs.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-progress-every", type=int, default=1)
    parser.add_argument(
        "--base-eval-json",
        type=Path,
        default=None,
        help="Reuse deterministic base_dev/base_holdout30 results after exact query-key validation.",
    )
    parser.add_argument(
        "--base-eval-summary-json",
        type=Path,
        default=None,
        help=(
            "Explicit aggregate-only recovery after a completed base evaluation was lost before "
            "run.json; disables row-level base comparisons and validates split row counts."
        ),
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.base_eval_json is not None and args.base_eval_summary_json is not None:
        raise ValueError("Use only one of --base-eval-json and --base-eval-summary-json")
    if args.eval_fraction <= 0 or args.eval_fraction >= 1:
        raise ValueError("--eval-fraction must be between 0 and 1")
    if args.max_train_updates is not None and args.max_train_updates <= 0:
        raise ValueError("--max-train-updates must be positive")
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is required; pass --allow-cpu only for a tiny functional smoke test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    challenges = _load_json(args.challenges)
    solutions = _load_json(args.solutions)
    additional_train_challenges = _load_json(args.additional_train_challenges)
    additional_train_solutions = _load_json(args.additional_train_solutions)
    holdout_challenges = _load_json(args.holdout_challenges)
    holdout_solutions = _load_json(args.holdout_solutions)
    if not all(
        isinstance(payload, dict)
        for payload in (
            challenges,
            solutions,
            additional_train_challenges,
            additional_train_solutions,
            holdout_challenges,
            holdout_solutions,
        )
    ):
        raise TypeError("All challenge and solution files must be JSON objects keyed by task id")
    split_seed = args.seed if args.split_seed is None else args.split_seed
    train_ids, dev_ids = _task_split(
        challenges,
        eval_fraction=args.eval_fraction,
        train_task_limit=args.train_task_limit,
        eval_task_limit=args.eval_task_limit,
        seed=split_seed,
    )
    excluded_additional_ids = _read_task_id_list(args.exclude_additional_train_task_ids)
    overlap = set(challenges).intersection(additional_train_challenges)
    if overlap:
        raise ValueError(f"Base and additional training datasets overlap on task ids: {sorted(overlap)[:5]}")
    additional_train_ids = sorted(set(additional_train_challenges) - excluded_additional_ids)
    holdout_ids = sorted(holdout_challenges)
    if args.eval_task_limit is not None:
        dev_ids = dev_ids[: max(0, args.eval_task_limit)]
    combined_train_challenges = dict(challenges)
    combined_train_challenges.update(
        {task_id: additional_train_challenges[task_id] for task_id in additional_train_ids}
    )
    combined_train_solutions = dict(solutions)
    combined_train_solutions.update(
        {task_id: additional_train_solutions[task_id] for task_id in additional_train_ids}
    )
    all_train_ids = [*train_ids, *additional_train_ids]
    if set(holdout_ids).intersection(all_train_ids):
        raise ValueError("Holdout task ids overlap the training task ids")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_path}", flush=True)
    model, tokenizer = _load_qwen_model(str(args.model_path), trust_remote_code=args.trust_remote_code)
    model.to(device)
    base_train_examples, base_train_stats = _encode_examples(
        tokenizer=tokenizer,
        challenges=combined_train_challenges,
        solutions=combined_train_solutions,
        task_ids=train_ids,
        views=args.train_views,
        max_length=args.max_length,
        training=True,
    )
    additional_train_examples, additional_train_stats = _encode_examples(
        tokenizer=tokenizer,
        challenges=combined_train_challenges,
        solutions=combined_train_solutions,
        task_ids=additional_train_ids,
        views=args.train_views,
        max_length=args.max_length,
        training=True,
    )
    train_examples = [*base_train_examples, *additional_train_examples]
    train_stats = {
        "base_arc2_training": base_train_stats,
        "additional_arc2_eval_outside_holdout30": additional_train_stats,
        "combined_tasks": len(all_train_ids),
        "combined_rows": len(train_examples),
    }
    dev_examples, dev_stats = _encode_examples(
        tokenizer=tokenizer,
        challenges=challenges,
        solutions=solutions,
        task_ids=dev_ids,
        views=1,
        max_length=args.max_length,
        training=False,
    )
    holdout_examples, holdout_stats = _encode_examples(
        tokenizer=tokenizer,
        challenges=holdout_challenges,
        solutions=holdout_solutions,
        task_ids=holdout_ids,
        views=1,
        max_length=args.max_length,
        training=False,
    )
    if not train_examples or not dev_examples or not holdout_examples:
        raise RuntimeError(
            f"No usable examples: train={train_stats} dev={dev_stats} holdout={holdout_stats}"
        )
    print(f"train_stats={json.dumps(train_stats)}", flush=True)
    print(f"dev_stats={json.dumps(dev_stats)}", flush=True)
    print(f"holdout_stats={json.dumps(holdout_stats)}", flush=True)

    inference_batch_probe = _probe_inference_batch_size(
        model,
        tokenizer,
        [*dev_examples, *holdout_examples],
        device,
        probe_new_tokens=min(args.max_new_tokens, args.inference_probe_new_tokens),
        max_batch_size=args.max_inference_batch_size,
        memory_fraction=args.batch_memory_fraction,
    )
    inference_batch_size = int(inference_batch_probe["selected_batch_size"])

    if args.base_eval_json is not None:
        cached_run = _load_json(args.base_eval_json)
        if not isinstance(cached_run, dict):
            raise TypeError("--base-eval-json must contain a JSON object")
        base_dev_result = _cached_evaluation(cached_run, "base_dev", dev_examples)
        base_holdout_result = _cached_evaluation(cached_run, "base_holdout30", holdout_examples)
        base_eval_seconds = 0.0
        print(f"reused_base_eval={args.base_eval_json}", flush=True)
    elif args.base_eval_summary_json is not None:
        cached_run = _load_json(args.base_eval_summary_json)
        if not isinstance(cached_run, dict):
            raise TypeError("--base-eval-summary-json must contain a JSON object")
        base_dev_result = _cached_evaluation_summary(cached_run, "base_dev", dev_examples)
        base_holdout_result = _cached_evaluation_summary(
            cached_run, "base_holdout30", holdout_examples
        )
        base_eval_seconds = float(cached_run.get("base_eval_seconds", 0.0))
        print(
            f"reused_aggregate_base_eval={args.base_eval_summary_json} "
            "row_level_base_metrics=unavailable",
            flush=True,
        )
    else:
        base_eval_started = time.perf_counter()
        base_dev_result = _evaluate(
            model,
            tokenizer,
            dev_examples,
            device,
            args.max_new_tokens,
            label="base-dev",
            progress_every=args.eval_progress_every,
            batch_size=inference_batch_size,
        )
        base_holdout_result = _evaluate(
            model,
            tokenizer,
            holdout_examples,
            device,
            args.max_new_tokens,
            label="base-holdout30",
            progress_every=args.eval_progress_every,
            batch_size=inference_batch_size,
        )
        base_eval_seconds = time.perf_counter() - base_eval_started
    base_eval_cache = {
        "status": "base_eval_complete",
        "detail_level": (
            "row_level"
            if base_dev_result.get("rows_detail") and base_holdout_result.get("rows_detail")
            else "aggregate_only_recovered_from_log"
        ),
        "model_path": str(args.model_path),
        "seed": args.seed,
        "split_seed": split_seed,
        "dev_task_ids": dev_ids,
        "holdout_task_ids": holdout_ids,
        "base_eval_seconds": base_eval_seconds,
        "base_dev": base_dev_result,
        "base_holdout30": base_holdout_result,
    }
    _atomic_write_json(output_dir / "base_eval.json", base_eval_cache)
    print(f"base_eval_checkpoint={output_dir / 'base_eval.json'}", flush=True)
    print(
        json.dumps(
            {
                "base_eval_seconds": base_eval_seconds,
                "base_dev": {
                    "rows": base_dev_result["rows"],
                    "exact_rows": base_dev_result["exact_rows"],
                    "exact_tasks": base_dev_result["exact_tasks"],
                },
                "base_holdout30": {
                    "rows": base_holdout_result["rows"],
                    "exact_rows": base_holdout_result["exact_rows"],
                    "exact_tasks": base_holdout_result["exact_tasks"],
                },
            },
            indent=2,
        ),
        flush=True,
    )

    from peft import LoraConfig, TaskType, get_peft_model

    targets = _language_linear_target_modules(model)
    print(f"LoRA target modules={targets}", flush=True)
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
    model.print_trainable_parameters()
    train_batch_size, training_batch_probe = _probe_training_batch_size(
        model,
        tokenizer,
        train_examples,
        device,
        requested_batch_size=args.batch_size,
        max_batch_size=args.max_train_batch_size,
        memory_fraction=args.batch_memory_fraction,
    )

    train_loader = DataLoader(
        train_examples,
        batch_size=train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: _collate(batch, int(tokenizer.pad_token_id)),
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    full_epoch_steps = max(1, updates_per_epoch * args.epochs)
    total_steps = (
        min(full_epoch_steps, args.max_train_updates)
        if args.max_train_updates is not None
        else full_epoch_steps
    )
    planned_train_batches = min(
        args.epochs * len(train_loader),
        total_steps * args.gradient_accumulation_steps,
    )
    warmup_steps = int(round(total_steps * args.warmup_ratio))
    scheduler = _linear_schedule(optimizer, warmup_steps, total_steps)

    started = time.perf_counter()
    loss_trace: list[dict[str, float | int]] = []
    update_step = 0
    train_tokens_seen = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        for batch_index, batch in enumerate(train_loader):
            batch = _move_batch(batch, device)
            train_tokens_seen += int(batch["attention_mask"].sum().item())
            outputs = model(**batch)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            if (batch_index + 1) % args.gradient_accumulation_steps == 0 or batch_index + 1 == len(train_loader):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_step += 1
            loss_value = float(outputs.loss.detach().float().cpu().item())
            loss_trace.append({"epoch": epoch + 1, "batch": batch_index + 1, "update": update_step, "loss": loss_value})
            if args.log_every > 0 and (batch_index + 1) % args.log_every == 0:
                elapsed = time.perf_counter() - started
                batches_done = batch_index + 1 + epoch * len(train_loader)
                batches_total = max(1, planned_train_batches)
                batch_rate = batches_done / elapsed if elapsed > 0 else 0.0
                eta = max(0, batches_total - batches_done) / batch_rate if batch_rate > 0 else 0.0
                token_rate = train_tokens_seen / elapsed if elapsed > 0 else 0.0
                print(
                    f"epoch={epoch + 1}/{args.epochs} batch={batch_index + 1}/{len(train_loader)} "
                    f"update={update_step}/{total_steps} loss={loss_value:.5f} "
                    f"elapsed={elapsed:.1f}s batches/s={batch_rate:.3f} tok/s={token_rate:.1f} eta={eta:.1f}s",
                    flush=True,
                )
            if update_step >= total_steps:
                break
        if update_step >= total_steps:
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - started
    # Optimizer state is not needed for the frozen post-training evaluation and
    # can otherwise consume most of the generation headroom on a single GPU.
    del optimizer
    del scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # Persist the trained adapter before the comparatively long generation
    # evaluations.  A timeout or interruption during evaluation must not erase
    # a successfully completed training arm.
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    _atomic_write_json(
        output_dir / "training_checkpoint.json",
        {
            "status": "training_complete",
            "model_path": str(args.model_path),
            "seed": args.seed,
            "split_seed": split_seed,
            "train_task_ids": all_train_ids,
            "base_train_task_ids": train_ids,
            "additional_train_task_ids": additional_train_ids,
            "excluded_additional_train_task_ids": sorted(excluded_additional_ids),
            "holdout_task_ids": holdout_ids,
            "train_batch_size": train_batch_size,
            "training_batch_probe": training_batch_probe,
            "updates": update_step,
            "full_epoch_updates": full_epoch_steps,
            "planned_train_batches": planned_train_batches,
            "train_tokens_seen": train_tokens_seen,
            "train_seconds": train_seconds,
            "loss_trace": loss_trace,
            "hyperparameters": {
                key: getattr(args, key)
                for key in (
                    "max_length",
                    "batch_size",
                    "gradient_accumulation_steps",
                    "epochs",
                    "max_train_updates",
                    "learning_rate",
                    "weight_decay",
                    "warmup_ratio",
                    "lora_r",
                    "lora_alpha",
                    "lora_dropout",
                )
            },
            "lora_target_modules": targets,
        },
    )
    print(f"training_checkpoint={output_dir / 'training_checkpoint.json'}", flush=True)

    dev_result = _evaluate(
        model,
        tokenizer,
        dev_examples,
        device,
        args.max_new_tokens,
        label="sft-dev",
        progress_every=args.eval_progress_every,
        batch_size=inference_batch_size,
    )
    holdout_result = _evaluate(
        model,
        tokenizer,
        holdout_examples,
        device,
        args.max_new_tokens,
        label="sft-holdout30",
        progress_every=args.eval_progress_every,
        batch_size=inference_batch_size,
    )
    metadata = {
        "status": "complete",
        "model_path": str(args.model_path),
        "challenges": str(args.challenges),
        "solutions": str(args.solutions),
        "seed": args.seed,
        "split_seed": split_seed,
        "base_eval_json": str(args.base_eval_json) if args.base_eval_json is not None else None,
        "base_eval_summary_json": (
            str(args.base_eval_summary_json) if args.base_eval_summary_json is not None else None
        ),
        "base_eval_detail_level": base_eval_cache["detail_level"],
        "train_task_ids": all_train_ids,
        "base_train_task_ids": train_ids,
        "dev_task_ids": dev_ids,
        "additional_train_task_ids": additional_train_ids,
        "excluded_additional_train_task_ids": sorted(excluded_additional_ids),
        "additional_train_challenges": str(args.additional_train_challenges),
        "additional_train_solutions": str(args.additional_train_solutions),
        "exclude_additional_train_task_ids": str(args.exclude_additional_train_task_ids),
        "holdout_challenges": str(args.holdout_challenges),
        "holdout_solutions": str(args.holdout_solutions),
        "holdout_task_ids": holdout_ids,
        "train_views": args.train_views,
        "train_batch_size": train_batch_size,
        "inference_batch_size": inference_batch_size,
        "inference_batch_probe": inference_batch_probe,
        "training_batch_probe": training_batch_probe,
        "train_stats": train_stats,
        "dev_stats": dev_stats,
        "holdout_stats": holdout_stats,
        "hyperparameters": {
            key: getattr(args, key)
            for key in (
                "max_length",
                "max_new_tokens",
                "batch_size",
                "gradient_accumulation_steps",
                "epochs",
                "max_train_updates",
                "learning_rate",
                "weight_decay",
                "warmup_ratio",
                "lora_r",
                "lora_alpha",
                "lora_dropout",
            )
        },
        "lora_target_modules": targets,
        "train_seconds": train_seconds,
        "base_eval_seconds": base_eval_seconds,
        "base_dev": base_dev_result,
        "base_holdout30": base_holdout_result,
        "updates": update_step,
        "full_epoch_updates": full_epoch_steps,
        "planned_train_batches": planned_train_batches,
        "loss_trace": loss_trace,
        "dev": dev_result,
        "holdout30": holdout_result,
    }
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "output_dir": str(output_dir),
                "train_seconds": train_seconds,
                "dev": dev_result,
                "holdout30": holdout_result,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
