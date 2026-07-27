#!/usr/bin/env python3
"""Build raw or raw-router/EMA-trunk variants from a recovery checkpoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch


ROUTER_STATE_MARKERS = (
    ".layer_router.",
    ".router_step_embeddings",
    ".router_mode_embeddings",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-state", type=Path, required=True)
    parser.add_argument("--ema-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("raw", "raw_router_ema_trunk"), required=True)
    args = parser.parse_args()

    training = torch.load(
        args.training_state,
        map_location="cpu",
        weights_only=False,
    )
    checkpoint = torch.load(
        args.ema_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    if int(training["step"]) != int(checkpoint["step"]):
        raise ValueError("training state and EMA checkpoint steps do not match")
    raw_state = training["model_state_dict"]
    ema_state = checkpoint["model_state_dict"]
    if set(raw_state) != set(ema_state):
        raise ValueError("raw and EMA model state keys do not match")

    if args.variant == "raw":
        variant_state = raw_state
    else:
        variant_state = dict(ema_state)
        router_keys = [
            key
            for key in raw_state
            if any(marker in key for marker in ROUTER_STATE_MARKERS)
        ]
        if not router_keys:
            raise ValueError("checkpoint contains no routed selector parameters")
        for key in router_keys:
            variant_state[key] = raw_state[key]

    output_payload = dict(checkpoint)
    output_payload["model_state_dict"] = variant_state
    output_payload["checkpoint_variant"] = args.variant
    output_payload["variant_source_training_state"] = str(
        args.training_state.resolve()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    torch.save(output_payload, temporary)
    os.replace(temporary, args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
