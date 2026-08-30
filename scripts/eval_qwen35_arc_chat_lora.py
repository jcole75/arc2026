#!/usr/bin/env python3
"""Evaluate a base or LoRA Qwen3.5 checkpoint with the NVARC numeric chat format."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.grid_utils import grid_to_nvarc_string, is_grid, output_to_grid  # noqa: E402


def build_nvarc_chat_prompt(task: dict[str, Any], test_index: int) -> str:
    parts: list[str] = []
    for pair in task["train"]:
        parts.extend(
            (
                f"<|im_start|>user\n{grid_to_nvarc_string(pair['input'])}<|im_end|>",
                f"<|im_start|>assistant\n{grid_to_nvarc_string(pair['output'])}<|im_end|>",
            )
        )
    test_input = task["test"][test_index]["input"]
    parts.append(f"<|im_start|>user\n{grid_to_nvarc_string(test_input)}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def parse_generated_grid(text: str) -> list[list[int]] | None:
    before_end = text.split("<|im_end|>", 1)[0]
    grid = output_to_grid(before_end)
    return grid if is_grid(grid) else None


def shape(grid: Any) -> list[int] | None:
    if not is_grid(grid):
        return None
    return [len(grid), len(grid[0])]


def dense_accuracy(prediction: Any, gold: list[list[int]]) -> float:
    pred_shape = shape(prediction)
    if pred_shape is None:
        return 0.0
    rows = min(pred_shape[0], len(gold))
    columns = min(pred_shape[1], len(gold[0]))
    correct = sum(prediction[row][column] == gold[row][column] for row in range(rows) for column in range(columns))
    return correct / (len(gold) * len(gold[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--model-backend", choices=["unsloth", "transformers"], default="unsloth")
    parser.add_argument("--base-model-path", type=Path, default=None)
    parser.add_argument("--allow-remote-model-files", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.model_backend == "unsloth":
        import unsloth  # noqa: F401  # Must patch transformers before model imports.
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(args.model_path),
            max_seq_length=args.max_length,
            dtype=None,
            load_in_4bit=True,
            trust_remote_code=True,
            local_files_only=not args.allow_remote_model_files,
        )
        FastLanguageModel.for_inference(model)
    else:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoProcessor

        base_model_path = args.base_model_path
        if base_model_path is None:
            adapter_config_path = args.model_path / "adapter_config.json"
            adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
            base_model_path = Path(adapter_config["base_model_name_or_path"])
        processor = AutoProcessor.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            local_files_only=not args.allow_remote_model_files,
        )
        tokenizer = getattr(processor, "tokenizer", processor)
        model = AutoModelForCausalLM.from_pretrained(
            str(base_model_path),
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
            local_files_only=not args.allow_remote_model_files,
            attn_implementation="eager",
        )
        model = PeftModel.from_pretrained(model, str(args.model_path))
        model.eval()
    challenges = json.loads(args.challenges.read_text(encoding="utf-8"))
    solutions = json.loads(args.solutions.read_text(encoding="utf-8"))
    task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]

    records: list[dict[str, Any]] = []
    started = time.time()
    for task_id in task_ids:
        task = challenges[task_id]
        for test_index, gold in enumerate(solutions[task_id]):
            prompt = build_nvarc_chat_prompt(task, test_index)
            # Qwen3.5 is loaded through a multimodal processor.  Its first
            # positional argument is `images`, so passing the prompt
            # positionally makes digit text look like a base64 image.
            encoded = tokenizer(text=prompt, return_tensors="pt", add_special_tokens=False)
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            generate_kwargs: dict[str, Any] = {
                **encoded,
                "max_new_tokens": args.max_new_tokens,
                "use_cache": True,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if args.temperature > 0:
                generate_kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
            else:
                generate_kwargs["do_sample"] = False
            query_started = time.time()
            with torch.inference_mode():
                output_ids = model.generate(**generate_kwargs)
            new_ids = output_ids[0, encoded["input_ids"].shape[1] :]
            text = tokenizer.decode(new_ids, skip_special_tokens=False)
            prediction = parse_generated_grid(text)
            records.append(
                {
                    "task_id": task_id,
                    "test_index": test_index,
                    "prompt_tokens": int(encoded["input_ids"].shape[1]),
                    "completion_tokens": int(new_ids.numel()),
                    "seconds": time.time() - query_started,
                    "text": text,
                    "prediction": prediction,
                    "pred_shape": shape(prediction),
                    "gold_shape": shape(gold),
                    "shape_match": shape(prediction) == shape(gold),
                    "dense_accuracy": dense_accuracy(prediction, gold),
                    "exact": prediction == gold,
                }
            )
            status_keys = (
                "task_id",
                "test_index",
                "pred_shape",
                "gold_shape",
                "dense_accuracy",
                "exact",
                "seconds",
            )
            print(json.dumps({key: records[-1][key] for key in status_keys}), flush=True)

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
        "mean_dense_accuracy": sum(float(record["dense_accuracy"]) for record in records) / len(records),
        "elapsed_s": time.time() - started,
        "settings": vars(args),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
