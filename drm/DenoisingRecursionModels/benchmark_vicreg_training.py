#!/usr/bin/env python3
"""Benchmark the exact DRM support-encoder + VICReg training step."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

from hydra import compose, initialize, initialize_config_dir
import torch

from pretrain import (
    TrainState,
    create_dataloader,
    create_model,
    load_synced_config,
    train_batch,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--config-path", default="configs")
    parser.add_argument(
        "--config-name",
        default="cfg_full_ttt_airv_support_vicreg_eval",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measure-steps", type=int, default=10)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "max-autotune-no-cudagraphs"),
        default="default",
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--float32-matmul-precision",
        choices=("highest", "high", "medium"),
        default="highest",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Additional Hydra override; may be repeated.",
    )
    return parser.parse_args(argv)


def _compose_config(args: argparse.Namespace):
    config_path = Path(args.config_path)
    context = (
        initialize_config_dir(config_dir=str(config_path.resolve()), version_base=None)
        if config_path.is_absolute()
        else initialize(config_path=args.config_path, version_base=None)
    )
    with context:
        hydra_config = compose(
            config_name=args.config_name,
            overrides=[
                f"data_paths=[{args.data_path.resolve()}]",
                "data_paths_test=[]",
                f"global_batch_size={args.batch_size}",
                "epochs=1000",
                f"max_steps={args.warmup_steps + args.measure_steps}",
                "checkpoint_path=null",
                "load_checkpoint=null",
                "run_name=vicreg_training_benchmark",
            ]
            + args.override,
        )
    return load_synced_config(hydra_config, rank=0, world_size=1)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.batch_size <= 0 or args.warmup_steps < 0 or args.measure_steps <= 0:
        raise ValueError("batch/step counts are invalid")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.set_float32_matmul_precision(args.float32_matmul_precision)
    if args.compile:
        os.environ.pop("DISABLE_COMPILE", None)
        if args.compile_mode == "default":
            os.environ.pop("TORCH_COMPILE_MODE", None)
        else:
            os.environ["TORCH_COMPILE_MODE"] = args.compile_mode
    else:
        os.environ["DISABLE_COMPILE"] = "1"
    os.environ.setdefault("WANDB_MODE", "disabled")

    config = _compose_config(args)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.cuda.reset_peak_memory_stats()

    loader, metadata = create_dataloader(
        config,
        split="train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=config.epochs,
        global_batch_size=args.batch_size,
    )
    model, optimizers, optimizer_lrs, _source = create_model(
        config,
        metadata,
        rank=0,
        world_size=1,
    )
    state = TrainState(
        model=model,
        optimizers=optimizers,
        optimizer_lrs=optimizer_lrs,
        carry=None,
        step=0,
        total_steps=args.warmup_steps + args.measure_steps,
    )
    state.model.train()
    iterator = iter(loader)

    data_seconds: list[float] = []
    step_seconds: list[float] = []
    last_metrics = None
    for index in range(args.warmup_steps + args.measure_steps):
        data_started = time.perf_counter()
        _set_name, batch, effective_batch = next(iterator)
        data_elapsed = time.perf_counter() - data_started

        torch.cuda.synchronize()
        step_started = time.perf_counter()
        if args.profile and index == args.warmup_steps:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
            ) as profiler:
                last_metrics = train_batch(
                    config,
                    state,
                    batch,
                    effective_batch,
                    rank=0,
                    world_size=1,
                )
            print(
                profiler.key_averages().table(
                    sort_by="self_cuda_time_total",
                    row_limit=30,
                ),
                flush=True,
            )
        else:
            last_metrics = train_batch(
                config,
                state,
                batch,
                effective_batch,
                rank=0,
                world_size=1,
            )
        torch.cuda.synchronize()
        step_elapsed = time.perf_counter() - step_started
        if index >= args.warmup_steps:
            data_seconds.append(data_elapsed)
            step_seconds.append(step_elapsed)
            print(
                f"[benchmark] step={index - args.warmup_steps + 1}/{args.measure_steps} "
                f"train={step_elapsed:.6f}s data={data_elapsed:.6f}s",
                flush=True,
            )

    total_step_seconds = sum(step_seconds)
    result = {
        "format_version": 1,
        "config_name": args.config_name,
        "compiled": args.compile,
        "compile_mode": args.compile_mode if args.compile else None,
        "float32_matmul_precision": args.float32_matmul_precision,
        "batch_size": args.batch_size,
        "warmup_steps": args.warmup_steps,
        "measure_steps": args.measure_steps,
        "steps_per_second": len(step_seconds) / total_step_seconds,
        "examples_per_second": args.batch_size * len(step_seconds) / total_step_seconds,
        "train_step_seconds": {
            "mean": statistics.mean(step_seconds),
            "median": statistics.median(step_seconds),
            "p95": _percentile(step_seconds, 0.95),
            "minimum": min(step_seconds),
            "maximum": max(step_seconds),
        },
        "data_wait_seconds": {
            "mean": statistics.mean(data_seconds),
            "median": statistics.median(data_seconds),
            "p95": _percentile(data_seconds, 0.95),
        },
        "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "last_metrics": (
            {key: float(value) for key, value in last_metrics.items()}
            if last_metrics is not None
            else None
        ),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.output is not None:
        _atomic_write(args.output.resolve(), result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
