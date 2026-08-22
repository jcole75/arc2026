#!/usr/bin/env python3
"""Adapt unseen ARC task embeddings on supports, then score checkpoint queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize

from pretrain import (
    TrainState,
    _get_base_model,
    create_dataloader,
    create_evaluators,
    create_model,
    evaluate,
    load_synced_config,
    query_labels_available_for_data_paths,
    train_batch,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-path", default="configs")
    parser.add_argument("--config-name", default="cfg_checkpoint_ttt_eval")
    parser.add_argument("--adapt-epochs", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=25)
    known, overrides = parser.parse_known_args()
    known.hydra_overrides = overrides
    return known


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _checkpoint_step(payload: Any, checkpoint: Path) -> int:
    if isinstance(payload, dict) and "step" in payload:
        return int(payload["step"])
    name = checkpoint.name
    if name.startswith("step_"):
        try:
            return int(name.split("_")[-1])
        except ValueError:
            pass
    return 0


def main() -> int:
    args = _parse_args()
    if args.adapt_epochs <= 0:
        raise ValueError("--adapt-epochs must be positive")

    checkpoint = args.checkpoint.resolve()
    data_path = args.data_path.resolve()
    output_dir = args.output_dir.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not (data_path / "train" / "dataset.json").is_file():
        raise FileNotFoundError(data_path / "train" / "dataset.json")
    if not (data_path / "test" / "dataset.json").is_file():
        raise FileNotFoundError(data_path / "test" / "dataset.json")

    with initialize(config_path=args.config_path, version_base=None):
        hydra_config = compose(config_name=args.config_name, overrides=args.hydra_overrides)
    config = load_synced_config(hydra_config, rank=0, world_size=1)
    config.data_paths = [str(data_path)]
    config.data_paths_test = [str(data_path)]
    config.load_checkpoint = str(checkpoint)
    config.checkpoint_path = str(output_dir)
    # An absolute run name makes pretrain.evaluate place artifacts directly
    # under OUTPUT_DIR/step_N instead of the repository's generic results dir.
    config.run_name = str(output_dir)
    config.freeze_weights = True

    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.cuda.reset_peak_memory_stats()

    train_loader, train_metadata = create_dataloader(
        config,
        split="train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=args.adapt_epochs,
        global_batch_size=config.global_batch_size,
    )
    eval_loader, eval_metadata = create_dataloader(
        config,
        split="test",
        rank=0,
        world_size=1,
        test_set_mode=True,
        epochs_per_iter=1,
        global_batch_size=config.global_batch_size,
    )

    model, optimizers, optimizer_lrs, checkpoint_payload = create_model(
        config,
        train_metadata,
        rank=0,
        world_size=1,
    )
    source_step = _checkpoint_step(checkpoint_payload, checkpoint)
    del checkpoint_payload
    torch.cuda.empty_cache()
    if len(optimizers) != 1:
        raise RuntimeError(f"Expected one puzzle-embedding optimizer, found {len(optimizers)}")

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    base_model = _get_base_model(model)
    puzzle_embedding = getattr(base_model, "puzzle_emb", None)
    if puzzle_embedding is None:
        raise RuntimeError("The selected architecture has no puzzle embedding for support TTT")
    if not puzzle_embedding.local_weights.requires_grad:
        raise RuntimeError("Puzzle-embedding adaptation buffer does not require gradients")

    # The resize loader initializes all unseen tasks from the pretraining mean.
    # Keep the padding identifier neutral and never score it.
    with torch.no_grad():
        puzzle_embedding.weights[train_metadata.blank_identifier_id].zero_()

    train_state = TrainState(
        model=model,
        optimizers=optimizers,
        optimizer_lrs=optimizer_lrs,
        carry=None,
        step=0,
        total_steps=10**9,
    )

    started = time.monotonic()
    model.train()
    recent_metrics: dict[str, Any] = {}
    for _set_name, batch, effective_batch_size in train_loader:
        metrics = train_batch(
            config,
            train_state,
            batch,
            effective_batch_size,
            rank=0,
            world_size=1,
        )
        if metrics is not None:
            recent_metrics = metrics
        if train_state.step == 1 or train_state.step % args.log_every == 0:
            loss = recent_metrics.get("train/lm_loss", float("nan"))
            accuracy = recent_metrics.get("train/accuracy", float("nan"))
            print(
                f"[ttt] step={train_state.step} "
                f"lm_loss={float(loss):.6f} accuracy={float(accuracy):.6f}",
                flush=True,
            )
    adaptation_seconds = time.monotonic() - started
    if train_state.step == 0:
        raise RuntimeError("Support TTT produced zero full batches")
    adapt_optimizer_steps = train_state.step

    train_state.step = source_step
    model.eval()
    evaluators = create_evaluators(config, eval_metadata)
    eval_started = time.monotonic()
    query_labels_available = query_labels_available_for_data_paths(
        [str(data_path)]
    )
    metrics = evaluate(
        config=config,
        train_state=train_state,
        eval_loader=eval_loader,
        eval_metadata=eval_metadata,
        evaluators=evaluators,
        rank=0,
        world_size=1,
        cpu_group=None,
        query_labels_available=query_labels_available,
    )
    evaluation_seconds = time.monotonic() - eval_started

    step_dir = output_dir / f"step_{source_step}"
    step_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_step": source_step,
        "data_path": str(data_path),
        "adapt_epochs": args.adapt_epochs,
        "adapt_optimizer_steps": adapt_optimizer_steps,
        "adaptation_seconds": adaptation_seconds,
        "evaluation_seconds": evaluation_seconds,
        "total_seconds": adaptation_seconds + evaluation_seconds,
        "global_batch_size": config.global_batch_size,
        "eval_seed": config.eval_seed,
        "query_labels_available": query_labels_available,
        "last_train_metrics": recent_metrics,
        "metrics": metrics,
        "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
    }
    report_path = step_dir / "metrics.json"
    report_path.write_text(json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[ttt] adaptation complete in {adaptation_seconds:.1f}s")
    print(f"[eval] evaluation complete in {evaluation_seconds:.1f}s")
    print(json.dumps(_jsonable(metrics), indent=2, sort_keys=True))
    print(f"[eval] report={report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
