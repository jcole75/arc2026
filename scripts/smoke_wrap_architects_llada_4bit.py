#!/usr/bin/env python3
"""Wrap a prequantized LLaDA base with recursive masking and run one generation."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

from src.modules.architects_llada_runner import (
    _generate_many,
    _GenerationRequest,
    _load_model,
    _shape_from_task,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--wrapper-source", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--recursions", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    if args.recursions < 1:
        raise ValueError("recursions must be positive")
    with args.challenges.open() as handle:
        challenges = json.load(handle)
    task = challenges[args.task_id]
    shape = _shape_from_task(task, allow_constant_output=True, fallback="input")
    if shape is None:
        raise ValueError(f"cannot infer output shape for {args.task_id}")

    started = time.time()
    loaded = _load_model(
        str(args.base_model),
        {
            "architects_llada_dtype": "bfloat16",
            "architects_llada_device_map": "auto",
            "architects_llada_disable_flash_attention": True,
        },
        {},
    )
    base_class = type(loaded.model).__name__
    recursive_class = get_class_from_dynamic_module(
        "modeling_recursive.RecursiveMaskedLM",
        str(args.wrapper_source),
        local_files_only=True,
    )
    loaded.model = recursive_class.from_base_model(
        loaded.model,
        num_recursions=args.recursions,
        normalization="softmax",
        loss_weight="linear",
        mask_token_id=loaded.mask_token_id,
        schedule="linear",
        causal_strength=1.0,
        use_recursion_checkpointing=False,
        soft_embedding_method="softmax",
        soft_embedding_ema_step=1.0,
    )
    loaded.model.eval()
    torch.cuda.synchronize(loaded.device)
    wrapped_seconds = time.time() - started
    grids, metrics = _generate_many(
        loaded,
        [_GenerationRequest(args.task_id, task, shape, [])],
        recursions=args.recursions,
    )
    payload = {
        "status": "passed",
        "base_model": str(args.base_model.resolve()),
        "base_model_sha256": _sha256(args.base_model / "model.safetensors"),
        "base_config_sha256": _sha256(args.base_model / "config.json"),
        "wrapper_source": str(args.wrapper_source.resolve()),
        "wrapper_modeling_sha256": _sha256(args.wrapper_source / "modeling_recursive.py"),
        "wrapper_config_sha256": _sha256(args.wrapper_source / "configuration_recursive.py"),
        "base_class": base_class,
        "wrapped_class": type(loaded.model).__name__,
        "mask_token_id": loaded.mask_token_id,
        "vocab_size": int(getattr(loaded.model.mlm.config, "vocab_size", -1)),
        "recursions": args.recursions,
        "task_id": args.task_id,
        "task_output_shape": list(shape),
        "wrapped_load_seconds": wrapped_seconds,
        "generation_metrics": metrics,
        "generated_grid_valid": grids[0] is not None,
        "generated_grid": grids[0],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
