#!/usr/bin/env python3
"""Extract live learner weights from a resumable full-weight TTT state.

The ordinary TTT artifacts contain EMA weights.  For short adaptation runs a
slow EMA can hide how far the learner has moved, so this utility creates a
load-compatible diagnostic checkpoint with the raw learner state while
retaining the source/config metadata from the matched EMA artifact.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Mapping

import torch


def _mapping(payload: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{name} is not a mapping")
    return payload


def build_raw_checkpoint(
    training_state: Mapping[str, Any], ema_checkpoint: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a load-compatible raw checkpoint after strict lineage checks."""
    if training_state.get("stage") != "full_weight_ttt_training_state":
        raise ValueError("input is not a full-weight TTT training state")
    if ema_checkpoint.get("stage") != "full_weight_ttt":
        raise ValueError("template is not a full-weight TTT checkpoint")

    step = int(training_state.get("step", -1))
    if step < 1 or int(ema_checkpoint.get("step", -2)) != step:
        raise ValueError("training-state and EMA-template steps do not match")
    if training_state.get("source_checkpoint") != ema_checkpoint.get(
        "source_checkpoint"
    ):
        raise ValueError("training-state and EMA-template sources do not match")

    raw_state = _mapping(
        training_state.get("model_state_dict"), name="raw model_state_dict"
    )
    ema_state = _mapping(
        ema_checkpoint.get("model_state_dict"), name="EMA model_state_dict"
    )
    if set(raw_state) != set(ema_state):
        missing = sorted(set(ema_state) - set(raw_state))
        extra = sorted(set(raw_state) - set(ema_state))
        raise ValueError(
            f"raw/EMA parameter keys differ: missing={missing} extra={extra}"
        )

    payload = dict(ema_checkpoint)
    payload["model_state_dict"] = dict(raw_state)
    payload["ema"] = False
    payload["ema_rate"] = None
    payload["is_final"] = False
    payload["diagnostic_variant"] = "raw_ttt_learner"
    payload["diagnostic_source_training_state_step"] = step
    return payload


def extract(training_state_path: Path, ema_checkpoint_path: Path, output: Path) -> None:
    training_state = _mapping(
        torch.load(training_state_path, map_location="cpu", weights_only=False),
        name="training state",
    )
    ema_checkpoint = _mapping(
        torch.load(ema_checkpoint_path, map_location="cpu", weights_only=False),
        name="EMA checkpoint",
    )
    payload = build_raw_checkpoint(training_state, ema_checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-state", type=Path, required=True)
    parser.add_argument("--ema-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.training_state, args.ema_checkpoint, args.output)


if __name__ == "__main__":
    main()
