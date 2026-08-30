#!/usr/bin/env python3
"""Average selected checkpoint tensors while restoring all frozen source state."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any, Sequence

import torch


def average_selective_states(
    source: dict[str, torch.Tensor],
    candidates: Sequence[dict[str, torch.Tensor]],
    allowed_substrings: Sequence[str],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Return a uniform soup over allowed tensors and exact source elsewhere."""

    if len(candidates) < 2:
        raise ValueError("selective averaging requires at least two candidates")
    if not allowed_substrings:
        raise ValueError("at least one allowed substring is required")
    source_names = set(source)
    if any(set(candidate) != source_names for candidate in candidates):
        raise ValueError("source and candidate state dictionaries differ")

    output: dict[str, torch.Tensor] = {}
    averaged: list[str] = []
    candidate_deltas: list[list[torch.Tensor]] = [[] for _ in candidates]
    for name, source_value in source.items():
        values = [candidate[name] for candidate in candidates]
        if any(value.shape != source_value.shape for value in values):
            raise ValueError(f"shape mismatch for {name}")
        allowed = any(substring in name for substring in allowed_substrings)
        if not allowed:
            if any(not torch.equal(value, source_value) for value in values):
                raise ValueError(f"candidate changed frozen tensor {name}")
            output[name] = source_value.clone()
            continue
        if not source_value.is_floating_point():
            raise TypeError(f"cannot average non-floating tensor {name}")
        mean = torch.stack(
            [value.to(torch.float64) for value in values], dim=0
        ).mean(dim=0)
        output[name] = mean.to(source_value.dtype)
        averaged.append(name)

        for pieces, value in zip(candidate_deltas, values, strict=True):
            pieces.append((value - source_value).to(torch.float64).reshape(-1))

    flat_deltas = [torch.cat(pieces) for pieces in candidate_deltas]
    delta_norms = [float(delta.norm()) for delta in flat_deltas]
    delta_cosines = [
        [
            float(torch.nn.functional.cosine_similarity(left, right, dim=0))
            for right in flat_deltas
        ]
        for left in flat_deltas
    ]

    return output, {
        "candidate_count": len(candidates),
        "allowed_substrings": list(allowed_substrings),
        "averaged_tensor_count": len(averaged),
        "averaged_tensors": averaged,
        "frozen_tensors_restored_from_source": True,
        "candidate_delta_norms": delta_norms,
        "candidate_delta_cosines": delta_cosines,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--allowed-substring", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    source_payload = torch.load(args.source, map_location="cpu", weights_only=False)
    candidate_payloads = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in args.candidate
    ]
    state, audit = average_selective_states(
        source_payload["model_state_dict"],
        [payload["model_state_dict"] for payload in candidate_payloads],
        args.allowed_substring,
    )
    output_payload = copy.deepcopy(candidate_payloads[0])
    output_payload["model_state_dict"] = state
    output_payload["checkpoint_soup"] = {
        **audit,
        "source": str(args.source.resolve()),
        "candidates": [str(path.resolve()) for path in args.candidate],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    torch.save(output_payload, temporary)
    os.replace(temporary, args.output)
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        audit_payload = output_payload["checkpoint_soup"]
        temporary_audit = args.audit_output.with_name(
            args.audit_output.name + ".tmp"
        )
        temporary_audit.write_text(
            json.dumps(audit_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_audit, args.audit_output)
    print(audit)
    print(f"[selective-soup] output={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
