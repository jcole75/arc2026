#!/usr/bin/env python3
"""Evaluate a local Nemotron Nano checkpoint on a fixed ARC task prefix."""

from __future__ import annotations

import argparse
from functools import wraps
import json
from pathlib import Path
import sys
import time
from types import MethodType
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from arc_eval_parse import parse_grid_from_text  # noqa: E402


SYSTEM_PROMPT = """Find the common rule that maps every ARC-AGI training input grid
to its output grid, then apply that rule to the test input.

After reasoning, provide only the output grid and nothing else. Use this format:
\\boxed{solution}, with one row per line and values separated by spaces."""


def format_grid(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(cell) for cell in row) for row in grid)


def build_direct_user_prompt(task: dict[str, Any], test_index: int) -> str:
    """Use the public NVIDIA Nemotron ARC prompt distribution."""
    parts = ["Please solve this ARC-AGI problem:"]
    for index, pair in enumerate(task["train"], start=1):
        parts.extend(
            (
                f"Train Example {index}:",
                f"Input:\n{format_grid(pair['input'])}",
                f"Output:\n{format_grid(pair['output'])}",
            )
        )
    parts.extend(("Test Input:", format_grid(task["test"][test_index]["input"])))
    return "\n\n".join(parts) + "\n\n"


def shape(grid: Any) -> list[int] | None:
    if not (
        isinstance(grid, list)
        and grid
        and all(isinstance(row, list) and row for row in grid)
        and len({len(row) for row in grid}) == 1
    ):
        return None
    return [len(grid), len(grid[0])]


def dense_accuracy(prediction: Any, gold: list[list[int]]) -> float:
    pred_shape = shape(prediction)
    if pred_shape is None:
        return 0.0
    rows = min(pred_shape[0], len(gold))
    columns = min(pred_shape[1], len(gold[0]))
    correct = sum(
        prediction[row][column] == gold[row][column]
        for row in range(rows)
        for column in range(columns)
    )
    return correct / (len(gold) * len(gold[0]))


def install_nemotron_h_cache_compatibility(model: Any) -> bool:
    """Bridge the public Nemotron-H cache name on Transformers 4.48.x.

    The checkpoint's remote ``prepare_inputs_for_generation`` constructs a
    ``HybridMambaAttentionDynamicCache`` under ``past_key_values``.  Its
    forward method, however, accepts that object as ``cache_params`` and
    otherwise silently runs uncached.  Transformers subsequently preserves
    the output under ``cache_params``, so both directions need remapping.

    This is intentionally limited to the public ``nemotron_h`` model type.
    """
    if getattr(model.config, "model_type", None) != "nemotron_h":
        return False

    original = model.prepare_inputs_for_generation

    def repair_cache(cache: Any) -> Any:
        if cache is None or getattr(cache, "_arc_cache_compatibility", False):
            return cache

        # The public remote class references these fields but its constructor
        # does not initialize them in revision 3fe6dab (2026-08-24).
        cache.conv_kernel_size = model.config.conv_kernel
        cache.seqlen_offset = 0

        def update_conv_state(
            self: Any,
            layer_idx: int,
            new_conv_state: torch.Tensor,
            cache_init: bool = False,
        ) -> torch.Tensor:
            target = self.conv_states[layer_idx]
            if cache_init:
                self.conv_states[layer_idx] = new_conv_state.to(target.device)
            else:
                target = target.roll(shifts=-1, dims=-1)
                target[:, :, -1] = new_conv_state[:, 0, :].to(target.device)
                self.conv_states[layer_idx] = target
            return self.conv_states[layer_idx]

        def update_ssm_state(
            self: Any,
            layer_idx: int,
            new_ssm_state: torch.Tensor,
        ) -> torch.Tensor:
            target = self.ssm_states[layer_idx]
            self.ssm_states[layer_idx] = new_ssm_state.to(target.device)
            return self.ssm_states[layer_idx]

        cache.update_conv_state = MethodType(update_conv_state, cache)
        cache.update_ssm_state = MethodType(update_ssm_state, cache)
        cache._arc_cache_compatibility = True
        return cache

    @wraps(original)
    def prepare_inputs_for_generation(
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if past_key_values is None:
            past_key_values = kwargs.pop("cache_params", None)
        prepared = original(
            input_ids,
            past_key_values=past_key_values,
            **kwargs,
        )
        if "past_key_values" in prepared:
            prepared["cache_params"] = repair_cache(prepared.pop("past_key_values"))
        elif "cache_params" in prepared:
            prepared["cache_params"] = repair_cache(prepared["cache_params"])
        return prepared

    model.prepare_inputs_for_generation = prepare_inputs_for_generation
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--allow-remote-model-files", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=not args.allow_remote_model_files,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        local_files_only=not args.allow_remote_model_files,
    )
    model.eval()
    cache_compatibility_installed = install_nemotron_h_cache_compatibility(model)

    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    solutions = json.loads(args.solutions.read_text(encoding="utf-8"))
    task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    records: list[dict[str, Any]] = []
    started = time.time()
    for task_id in task_ids:
        task = challenges[task_id]
        for test_index, gold in enumerate(solutions[task_id]):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_direct_user_prompt(task, test_index)},
            ]
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                enable_thinking=args.reasoning,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            generate_kwargs: dict[str, Any] = {
                **encoded,
                "max_new_tokens": args.max_new_tokens,
                "use_cache": True,
                # The public Nano tokenizer does not declare a pad token.  An
                # explicit EOS fallback keeps generation deterministic and
                # avoids relying on version-specific Transformers defaults.
                "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if args.temperature > 0:
                generate_kwargs.update(
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
            else:
                generate_kwargs["do_sample"] = False
            query_started = time.time()
            with torch.inference_mode():
                output_ids = model.generate(**generate_kwargs)
            new_ids = output_ids[0, encoded["input_ids"].shape[1] :]
            response = tokenizer.decode(new_ids, skip_special_tokens=False)
            prediction = parse_grid_from_text(response)
            record = {
                "task_id": task_id,
                "test_index": test_index,
                "prompt_tokens": int(encoded["input_ids"].shape[1]),
                "completion_tokens": int(new_ids.numel()),
                "seconds": time.time() - query_started,
                "response": response,
                "prediction": prediction,
                "pred_shape": shape(prediction),
                "gold_shape": shape(gold),
                "shape_match": shape(prediction) == shape(gold),
                "dense_accuracy": dense_accuracy(prediction, gold),
                "exact": prediction == gold,
            }
            records.append(record)
            status_keys = (
                "task_id",
                "test_index",
                "pred_shape",
                "gold_shape",
                "dense_accuracy",
                "exact",
                "completion_tokens",
                "seconds",
            )
            print(json.dumps({key: record[key] for key in status_keys}), flush=True)

    exact_queries = sum(bool(record["exact"]) for record in records)
    exact_tasks = sum(
        all(record["exact"] for record in records if record["task_id"] == task_id)
        for task_id in task_ids
    )
    summary = {
        "model_path": str(args.model_path),
        "task_ids": task_ids,
        "tasks": len(task_ids),
        "queries": len(records),
        "exact_tasks": exact_tasks,
        "exact_queries": exact_queries,
        "shape_matches": sum(bool(record["shape_match"]) for record in records),
        "mean_dense_accuracy": sum(float(record["dense_accuracy"]) for record in records)
        / len(records),
        "elapsed_s": time.time() - started,
        "settings": vars(args),
        "nemotron_h_cache_compatibility_installed": cache_compatibility_installed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
