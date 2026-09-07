#!/usr/bin/env python3
"""Remap a LLaDA LoRA adapter across one inserted reserved vocabulary token."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remap_axis(tensor: torch.Tensor, axis: int, inserted_id: int) -> torch.Tensor:
    shape = list(tensor.shape)
    if shape[axis] != 85:
        raise ValueError(f"expected vocabulary axis 85, got {tensor.shape}")
    shape[axis] = 86
    output = torch.zeros(shape, dtype=tensor.dtype)
    before = [slice(None)] * tensor.ndim
    before[axis] = slice(0, inserted_id)
    output[tuple(before)] = tensor[tuple(before)]
    after_source = [slice(None)] * tensor.ndim
    after_source[axis] = slice(inserted_id, 85)
    after_target = [slice(None)] * tensor.ndim
    after_target[axis] = slice(inserted_id + 1, 86)
    output[tuple(after_target)] = tensor[tuple(after_source)]
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing existing output {args.output}")
    source_model = args.source / "adapter_model.safetensors"
    source_config = args.source / "adapter_config.json"
    state = load_file(source_model)
    base_keys = {
        "base_model.model.model.transformer.wte.base_layer.weight",
        "base_model.model.model.transformer.ff_out.base_layer.weight",
    }
    edge_axes = {
        "base_model.model.model.transformer.wte.lora_embedding_A": 1,
        "base_model.model.model.transformer.ff_out.lora_B.weight": 0,
    }
    if not base_keys.issubset(state) or not set(edge_axes).issubset(state):
        raise SystemExit("source adapter vocabulary-edge contract mismatch")
    converted: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key in base_keys:
            continue
        converted[key] = remap_axis(value, edge_axes[key], 78) if key in edge_axes else value
    args.output.mkdir(parents=True)
    save_file(converted, args.output / "adapter_model.safetensors")
    config = json.loads(source_config.read_text(encoding="utf-8"))
    (args.output / "adapter_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    receipt = {
        "protocol": "llada-adapter-vocab85-to-public86-remap-v1",
        "source_adapter_model_sha256": sha256(source_model),
        "source_adapter_config_sha256": sha256(source_config),
        "inserted_token_id": 78,
        "inserted_token": "<|reserved_token_0|>",
        "mapping": "old ids 0:78 unchanged; new id78 zero LoRA delta; old ids78:85 moved to new79:86",
        "dropped_source_base_weights": sorted(base_keys),
        "reason_for_drop": (
            "retain public s175k checkpoint embedding and output base weights; "
            "apply only persistent adapter deltas"
        ),
        "converted_adapter_model_sha256": sha256(args.output / "adapter_model.safetensors"),
        "converted_adapter_config_sha256": sha256(args.output / "adapter_config.json"),
        "converted_tensor_count": len(converted),
    }
    (args.output / "RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        f"{sha256(path)}  {path.name}"
        for path in sorted(args.output.iterdir())
        if path.name != "SHA256SUMS"
    ]
    (args.output / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
