#!/usr/bin/env python3
"""Validate a DRM pretraining recovery checkpoint and emit a provenance record."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_checkpoint(
    checkpoint: Path,
    *,
    expected_step: int,
    expected_total_steps: int,
    required_model_key_fragment: str | None = None,
    expected_required_key_count: int | None = None,
    forbidden_model_key_fragment: str | None = None,
    require_optimizer_state: bool = False,
    compute_sha256: bool = True,
) -> dict[str, Any]:
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    payload = torch.load(
        str(checkpoint), map_location="cpu", weights_only=False, mmap=True
    )
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload is not a mapping")
    if payload.get("format_version") != 2:
        raise ValueError(f"unexpected format_version={payload.get('format_version')!r}")
    if payload.get("step") != expected_step:
        raise ValueError(
            f"unexpected step={payload.get('step')!r}; expected {expected_step}"
        )
    if payload.get("total_steps") != expected_total_steps:
        raise ValueError(
            "unexpected total_steps="
            f"{payload.get('total_steps')!r}; expected {expected_total_steps}"
        )

    model = payload.get("model_state_dict")
    if not isinstance(model, dict) or not model:
        raise ValueError("missing nonempty model_state_dict")
    non_tensors = [key for key, value in model.items() if not torch.is_tensor(value)]
    if non_tensors:
        raise ValueError(f"non-tensor model entries: {non_tensors[:5]}")

    required_keys: list[str] = []
    if required_model_key_fragment:
        required_keys = sorted(
            key for key in model if required_model_key_fragment in key
        )
        if not required_keys:
            raise ValueError(
                "no model key contains required fragment "
                f"{required_model_key_fragment!r}"
            )
        if (
            expected_required_key_count is not None
            and len(required_keys) != expected_required_key_count
        ):
            raise ValueError(
                f"found {len(required_keys)} keys containing "
                f"{required_model_key_fragment!r}; expected "
                f"{expected_required_key_count}"
            )

    forbidden_keys: list[str] = []
    if forbidden_model_key_fragment:
        forbidden_keys = sorted(
            key for key in model if forbidden_model_key_fragment in key
        )
        if forbidden_keys:
            raise ValueError(
                f"found {len(forbidden_keys)} forbidden model keys containing "
                f"{forbidden_model_key_fragment!r}"
            )

    optimizers = payload.get("optimizer_state_dicts")
    if not isinstance(optimizers, list):
        raise ValueError("optimizer_state_dicts is not a list")
    populated_optimizer_states = []
    for index, optimizer in enumerate(optimizers):
        if not isinstance(optimizer, dict):
            raise ValueError(f"optimizer {index} is not a mapping")
        state = optimizer.get("state")
        if not isinstance(state, dict):
            raise ValueError(f"optimizer {index} has no state mapping")
        populated_optimizer_states.append(len(state))
    if require_optimizer_state and not any(populated_optimizer_states):
        raise ValueError("checkpoint has no populated optimizer state")

    return {
        "format_version": 1,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": _sha256(checkpoint) if compute_sha256 else None,
        "embedded_checkpoint_format_version": payload["format_version"],
        "step": payload["step"],
        "total_steps": payload["total_steps"],
        "model_tensor_count": len(model),
        "required_model_key_fragment": required_model_key_fragment,
        "required_model_key_count": len(required_keys),
        "forbidden_model_key_fragment": forbidden_model_key_fragment,
        "forbidden_model_key_count": len(forbidden_keys),
        "optimizer_count": len(optimizers),
        "populated_optimizer_state_counts": populated_optimizer_states,
        "status": "pass",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--expected-step", type=int, required=True)
    parser.add_argument("--expected-total-steps", type=int, required=True)
    parser.add_argument("--required-model-key-fragment")
    parser.add_argument("--expected-required-key-count", type=int)
    parser.add_argument("--forbidden-model-key-fragment")
    parser.add_argument("--require-optimizer-state", action="store_true")
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = audit_checkpoint(
        args.checkpoint,
        expected_step=args.expected_step,
        expected_total_steps=args.expected_total_steps,
        required_model_key_fragment=args.required_model_key_fragment,
        expected_required_key_count=args.expected_required_key_count,
        forbidden_model_key_fragment=args.forbidden_model_key_fragment,
        require_optimizer_state=args.require_optimizer_state,
        compute_sha256=not args.skip_sha256,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
