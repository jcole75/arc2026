#!/usr/bin/env python3
"""Audit original-tokenizer support prompt lengths across pretraining pools."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.codet5_support import (  # noqa: E402
    build_codet5_legacy_support_prompt,
    load_original_support_tokenizer,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=2100)
    parser.add_argument("--samples-per-pool", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("pool", type=Path, nargs="+")
    return parser.parse_args()


def _quantiles(lengths: list[int]) -> dict[str, float | int]:
    values = np.asarray(lengths, dtype=np.int64)
    return {
        "minimum": int(values.min()),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "p999": float(np.quantile(values, 0.999)),
        "maximum": int(values.max()),
        "mean": float(values.mean()),
    }


def audit_pool(
    root: Path,
    *,
    tokenizer,
    max_length: int,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    train = root / "train"
    inputs = np.load(train / "all__inputs.npy", mmap_mode="r")
    labels = np.load(train / "all__labels.npy", mmap_mode="r")
    puzzle_indices = np.load(
        train / "all__puzzle_indices.npy", mmap_mode="r"
    )
    if inputs.shape != labels.shape or inputs.ndim != 2:
        raise ValueError(f"invalid input/label arrays under {root}")
    group_count = int(puzzle_indices.shape[0] - 1)
    if group_count <= 0:
        raise ValueError(f"pool contains no groups: {root}")
    sample_count = min(samples, group_count)
    rng = np.random.default_rng(seed)
    selected = rng.choice(group_count, size=sample_count, replace=False)
    prompts: list[str] = []
    support_counts: list[int] = []
    for group_index in selected:
        start = int(puzzle_indices[int(group_index)])
        stop = int(puzzle_indices[int(group_index) + 1])
        if not 0 <= start < stop <= inputs.shape[0]:
            raise ValueError(f"invalid puzzle span {start}:{stop} under {root}")
        query_offset = int(rng.integers(0, stop - start))
        query_index = start + query_offset
        support_indices = [
            index for index in range(start, stop) if index != query_index
        ][:8]
        support_inputs = np.asarray(inputs[support_indices])
        support_labels = np.asarray(labels[support_indices])
        support_mask = np.ones(len(support_indices), dtype=np.bool_)
        prompts.append(
            build_codet5_legacy_support_prompt(
                support_inputs,
                support_labels,
                support_mask,
                np.asarray(inputs[query_index]),
            )
        )
        support_counts.append(len(support_indices))

    encoded = tokenizer(
        prompts,
        padding=False,
        truncation=False,
        add_special_tokens=True,
    )
    lengths = [len(row) for row in encoded["input_ids"]]
    if len(lengths) != sample_count:
        raise RuntimeError("tokenizer returned the wrong row count")
    over_limit = sum(length > max_length for length in lengths)
    return {
        "pool": str(root.resolve()),
        "group_count": group_count,
        "sample_count": sample_count,
        "max_length": max_length,
        "over_limit_count": over_limit,
        "over_limit_fraction": over_limit / sample_count,
        "token_lengths": _quantiles(lengths),
        "support_counts": _quantiles(support_counts),
        "query_labels_used": False,
    }


def main() -> int:
    args = _args()
    if args.max_length <= 0 or args.samples_per_pool <= 0:
        raise ValueError("max length and sample count must be positive")
    tokenizer = load_original_support_tokenizer(str(args.model_path.resolve()))
    rows = [
        audit_pool(
            path.resolve(),
            tokenizer=tokenizer,
            max_length=args.max_length,
            samples=args.samples_per_pool,
            seed=args.seed + index * 1009,
        )
        for index, path in enumerate(args.pool)
    ]
    total_samples = sum(row["sample_count"] for row in rows)
    total_over = sum(row["over_limit_count"] for row in rows)
    payload = {
        "format_version": 1,
        "status": "complete",
        "model_path": str(args.model_path.resolve()),
        "tokenizer_class": type(tokenizer).__name__,
        "max_length": args.max_length,
        "samples_per_pool": args.samples_per_pool,
        "seed": args.seed,
        "query_labels_used": False,
        "rows": rows,
        "total_sample_count": total_samples,
        "total_over_limit_count": total_over,
        "total_over_limit_fraction": total_over / total_samples,
    }
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
