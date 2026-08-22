#!/usr/bin/env python3
"""Create a model-state-only arithmetic soup from compatible checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def average_state_dicts(
    state_dicts: list[dict[str, torch.Tensor]],
    weights: list[float],
) -> dict[str, torch.Tensor]:
    if len(state_dicts) < 2 or len(state_dicts) != len(weights):
        raise ValueError("checkpoint states and weights must have matching length >= 2")
    if any(weight < 0 for weight in weights) or abs(sum(weights) - 1) > 1e-8:
        raise ValueError("checkpoint weights must be nonnegative and sum to one")
    keys = set(state_dicts[0])
    if any(set(state) != keys for state in state_dicts[1:]):
        raise ValueError("checkpoint model-state keys differ")
    output = {}
    for key in sorted(keys):
        tensors = [state[key].detach().cpu() for state in state_dicts]
        first = tensors[0]
        if any(tensor.shape != first.shape or tensor.dtype != first.dtype for tensor in tensors[1:]):
            raise ValueError(f"checkpoint tensor metadata differs: {key}")
        if first.is_floating_point() or first.is_complex():
            accumulator = torch.zeros_like(first, dtype=torch.float64)
            for weight, tensor in zip(weights, tensors):
                accumulator.add_(tensor.to(torch.float64), alpha=weight)
            output[key] = accumulator.to(first.dtype)
        else:
            if any(not torch.equal(first, tensor) for tensor in tensors[1:]):
                raise ValueError(f"non-floating checkpoint tensors differ: {key}")
            output[key] = first.clone()
    return output


def build_soup(
    inputs: list[Path],
    *,
    expected_sha256: list[str],
    weights: list[float],
) -> dict:
    if len(inputs) != len(expected_sha256):
        raise ValueError("every input requires an expected SHA-256")
    payloads = []
    provenance = []
    for path, expected in zip(inputs, expected_sha256):
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"checkpoint SHA-256 mismatch: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("model_state_dict"), dict):
            raise ValueError(f"checkpoint lacks model_state_dict: {path}")
        payloads.append(payload)
        provenance.append({"checkpoint": str(path.resolve()), "sha256": actual})
    model_state = average_state_dicts(
        [payload["model_state_dict"] for payload in payloads], weights
    )
    return {
        "format_version": 2,
        "step": 0,
        "total_steps": 0,
        "model_state_dict": model_state,
        "checkpoint_variant": "arithmetic_model_soup",
        "soup_inputs": provenance,
        "soup_weights": weights,
        "optimizer_state_dicts_removed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--expected-sha256", action="append", required=True)
    parser.add_argument("--weight", type=float, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_soup(
        args.input, expected_sha256=args.expected_sha256, weights=args.weight
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"saved {args.output} sha256={_sha256(args.output)}")


if __name__ == "__main__":
    main()
