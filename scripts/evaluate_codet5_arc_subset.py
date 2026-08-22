#!/usr/bin/env python3
"""Greedy exact-match evaluation for native CodeT5 ARC subset checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from datasets import load_from_disk
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.grid_utils import output_to_grid  # noqa: E402
from src.modules.looped_seq2seq_decoder import apply_looped_seq2seq_decoder  # noqa: E402


def prepare_generation_inputs(tokenized):
    """Remove tokenizer fields that encoder-decoder generation cannot consume."""

    tokenized.pop("token_type_ids", None)
    return tokenized


def score_rows(rows: list[dict[str, Any]], decoded: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(rows) != len(decoded):
        raise ValueError("Prediction count does not match dataset rows")
    records: list[dict[str, Any]] = []
    by_task: dict[str, list[bool]] = defaultdict(list)
    canonical_by_task: dict[str, bool] = {}
    for row, prediction in zip(rows, decoded, strict=True):
        predicted_grid = output_to_grid(prediction)
        gold_grid = output_to_grid(str(row["correct_answer"]))
        exact = predicted_grid == gold_grid and gold_grid is not None
        task_key = str(row["task_key"])
        by_task[task_key].append(exact)
        if bool(row.get("is_canonical")):
            canonical_by_task[task_key] = exact
        records.append(
            {
                "task_key": task_key,
                "source_identifier": row.get("source_identifier"),
                "is_canonical": bool(row.get("is_canonical")),
                "prediction_text": prediction,
                "prediction_grid": predicted_grid,
                "gold_grid": gold_grid,
                "exact": exact,
            }
        )
    view_total = len(records)
    view_exact = sum(int(record["exact"]) for record in records)
    task_total = len(by_task)
    any_view_exact = sum(int(any(values)) for values in by_task.values())
    canonical_exact = sum(int(canonical_by_task.get(task, False)) for task in by_task)
    metrics = {
        "view_exact": view_exact,
        "view_total": view_total,
        "view_accuracy": view_exact / view_total if view_total else 0.0,
        "canonical_exact": canonical_exact,
        "canonical_total": task_total,
        "canonical_accuracy": canonical_exact / task_total if task_total else 0.0,
        "task_any_view_exact": any_view_exact,
        "task_total": task_total,
        "task_any_view_accuracy": any_view_exact / task_total if task_total else 0.0,
    }
    return metrics, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=dtype)
    looped = apply_looped_seq2seq_decoder(model)
    model.to(device).eval()

    dataset = load_from_disk(str(args.dataset))
    split = dataset[args.split] if args.split in dataset else dataset
    rows = [dict(split[index]) for index in range(len(split))]
    decoded: list[str] = []
    started = time.monotonic()
    for start in range(0, len(rows), args.batch_size):
        batch_rows = rows[start : start + args.batch_size]
        tokenized = prepare_generation_inputs(tokenizer(
            [str(row["prompt"]) for row in batch_rows],
            padding=True,
            truncation=True,
            max_length=3200,
            return_tensors="pt",
        )).to(device)
        with torch.inference_mode():
            output_ids = model.generate(
                **tokenized,
                do_sample=False,
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
                use_cache=False,
            )
        decoded.extend(tokenizer.batch_decode(output_ids, skip_special_tokens=True))
    elapsed = time.monotonic() - started
    metrics, records = score_rows(rows, decoded)
    report = {
        "format_version": 1,
        "status": "complete",
        "model": str(args.model.resolve()),
        "dataset": str(args.dataset.resolve()),
        "split": args.split,
        "tokenizer_contract": "checkpoint_original_codet5_input_and_output",
        "looped_decoder": looped,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "use_cache": False,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
        },
        "elapsed_seconds": elapsed,
        "examples_per_second": len(rows) / elapsed if elapsed > 0 else None,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prediction_path = args.output.with_name(args.output.stem + "_predictions.jsonl")
    with prediction_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
