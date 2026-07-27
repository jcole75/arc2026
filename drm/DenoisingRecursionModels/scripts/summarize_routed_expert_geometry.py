#!/usr/bin/env python3
"""Measure how full-rank routed experts diverge from their dense source."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F


LAYER_SUFFIXES = (
    "self_attn.qkv_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_up_proj.weight",
    "mlp.down_proj.weight",
)


def _state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint has no model state: {path}")
    return state


def _unique_prefix(state: dict[str, torch.Tensor], marker: str) -> str:
    matches = {key.split(marker, 1)[0] for key in state if marker in key}
    if len(matches) != 1:
        raise ValueError(f"expected one prefix for {marker!r}, found {sorted(matches)}")
    return matches.pop()


def _flatten_layer(
    state: dict[str, torch.Tensor], prefix: str
) -> torch.Tensor:
    tensors = []
    for suffix in LAYER_SUFFIXES:
        key = f"{prefix}{suffix}"
        if key not in state:
            raise KeyError(key)
        tensors.append(state[key].detach().to(torch.float32).flatten())
    return torch.cat(tensors)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    routed = _state(args.checkpoint)
    source = _state(args.source)
    routed_marker = ".core.recurrent_block.experts.0."
    routed_root = _unique_prefix(routed, routed_marker)
    source_marker = ".core.recurrent_block.layers.1."
    source_root = _unique_prefix(source, source_marker)
    source_vector = _flatten_layer(
        source, f"{source_root}.core.recurrent_block.layers.1."
    )

    expert_vectors = []
    expert_index = 0
    while True:
        prefix = (
            f"{routed_root}.core.recurrent_block.experts.{expert_index}."
        )
        if f"{prefix}{LAYER_SUFFIXES[0]}" not in routed:
            break
        expert_vectors.append(_flatten_layer(routed, prefix))
        expert_index += 1
    if len(expert_vectors) < 2:
        raise ValueError("checkpoint has fewer than two full routed experts")

    source_norm = float(torch.linalg.vector_norm(source_vector))
    deltas = [expert - source_vector for expert in expert_vectors]
    delta_norms = [float(torch.linalg.vector_norm(delta)) for delta in deltas]
    pairwise = []
    for left in range(len(deltas)):
        for right in range(left + 1, len(deltas)):
            cosine = float(
                F.cosine_similarity(deltas[left], deltas[right], dim=0)
            )
            distance = float(
                torch.linalg.vector_norm(expert_vectors[left] - expert_vectors[right])
            )
            pairwise.append(
                {
                    "left": left,
                    "right": right,
                    "delta_cosine": cosine,
                    "expert_distance": distance,
                }
            )

    router_weight_keys = sorted(
        key
        for key in routed
        if f"{routed_root}.core.layer_router." in key and key.endswith("weight")
    )
    payload = {
        "format_version": 1,
        "checkpoint": str(args.checkpoint.resolve()),
        "source": str(args.source.resolve()),
        "expert_count": len(expert_vectors),
        "source_layer_norm": source_norm,
        "experts": [
            {
                "expert": index,
                "delta_norm": norm,
                "delta_to_source_ratio": norm / source_norm,
            }
            for index, norm in enumerate(delta_norms)
        ],
        "pairwise": pairwise,
        "router_weight_norms": {
            key: float(torch.linalg.vector_norm(routed[key].to(torch.float32)))
            for key in router_weight_keys
        },
    }
    _atomic_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
