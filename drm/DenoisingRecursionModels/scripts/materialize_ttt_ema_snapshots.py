#!/usr/bin/env python3
"""Materialize evaluable EMA checkpoints from full-weight TTT recovery states."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--ema-rate", type=float, default=0.99)
    return parser.parse_args()


def materialize(checkpoint_dir: Path, step: int, ema_rate: float) -> Path:
    source = checkpoint_dir / f"training_state_step_{step}.pt"
    if not source.is_file():
        raise FileNotFoundError(source)
    payload: dict[str, Any] = torch.load(
        source, map_location="cpu", weights_only=False
    )
    if payload.get("stage") != "full_weight_ttt_training_state":
        raise ValueError(f"{source} is not a full-weight TTT recovery state")
    if int(payload.get("step", -1)) != step:
        raise ValueError(f"{source} stores step {payload.get('step')}, expected {step}")

    live_state = payload.get("model_state_dict")
    ema_state = payload.get("ema_state_dict")
    if not isinstance(live_state, dict) or not isinstance(ema_state, dict):
        raise ValueError(f"{source} lacks model or EMA state")
    unexpected_ema_keys = set(ema_state) - set(live_state)
    if unexpected_ema_keys:
        raise ValueError(
            f"{source} has EMA keys absent from model state: "
            f"{sorted(unexpected_ema_keys)[:5]}"
        )

    # EMA tracks trainable parameters. Preserve the contemporaneous live values
    # for non-parameter buffers, then replace every tracked value with its EMA.
    model_state = dict(live_state)
    model_state.update(ema_state)
    source_checkpoint = Path(payload["source_checkpoint"])
    pretrained = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    source_step = int(pretrained["step"])

    output = checkpoint_dir / f"step_{step}"
    temporary = checkpoint_dir / f".step_{step}.tmp-{os.getpid()}"
    adapted = {
        "format_version": 2,
        "stage": "full_weight_ttt",
        "step": step,
        "total_steps": int(payload["total_steps"]),
        "model_state_dict": model_state,
        "source_checkpoint": str(source_checkpoint),
        "source_step": source_step,
        "ema": True,
        "ema_rate": ema_rate,
        "adapt_epoch_boundary": None,
        "is_final": False,
        "config": payload["config"],
    }
    torch.save(adapted, temporary)
    os.replace(temporary, output)
    return output


def main() -> None:
    args = parse_args()
    for step in args.steps:
        output = materialize(args.checkpoint_dir.resolve(), step, args.ema_rate)
        print(output, flush=True)


if __name__ == "__main__":
    main()
