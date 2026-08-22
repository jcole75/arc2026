#!/usr/bin/env python3
"""Compare matched treatment/control parameter updates from one source."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    payload = torch.load(
        str(path), map_location="cpu", weights_only=False, mmap=True
    )
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint payload is not a mapping: {path}")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"checkpoint lacks model_state_dict: {path}")
    if any(not torch.is_tensor(value) for value in state.values()):
        raise ValueError(f"checkpoint state contains non-tensors: {path}")
    metadata = {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "format_version": payload.get("format_version"),
        "step": payload.get("step"),
        "total_steps": payload.get("total_steps"),
        "tensor_count": len(state),
    }
    return state, metadata


def _group_name(key: str, *, depth: int) -> str:
    parts = key.split(".")
    while parts and parts[0] in {"module", "_orig_mod", "model"}:
        parts.pop(0)
    return ".".join(parts[:depth]) if parts else "<root>"


def _empty_accumulator() -> dict[str, float | int]:
    return {
        "parameter_count": 0,
        "tensor_count": 0,
        "dot": 0.0,
        "treatment_norm_sq": 0.0,
        "control_norm_sq": 0.0,
        "difference_norm_sq": 0.0,
        "source_norm_sq": 0.0,
        "sign_agreement_count": 0,
        "nonzero_union_count": 0,
    }


def _finish(values: dict[str, float | int]) -> dict[str, Any]:
    treatment_norm = math.sqrt(float(values["treatment_norm_sq"]))
    control_norm = math.sqrt(float(values["control_norm_sq"]))
    difference_norm = math.sqrt(float(values["difference_norm_sq"]))
    source_norm = math.sqrt(float(values["source_norm_sq"]))
    denominator = treatment_norm * control_norm
    nonzero = int(values["nonzero_union_count"])
    return {
        "parameter_count": int(values["parameter_count"]),
        "tensor_count": int(values["tensor_count"]),
        "treatment_update_l2": treatment_norm,
        "control_update_l2": control_norm,
        "treatment_control_cosine": (
            float(values["dot"]) / denominator if denominator else None
        ),
        "treatment_to_control_norm_ratio": (
            treatment_norm / control_norm if control_norm else None
        ),
        "treatment_control_difference_l2": difference_norm,
        "difference_to_control_norm_ratio": (
            difference_norm / control_norm if control_norm else None
        ),
        "treatment_update_to_source_norm_ratio": (
            treatment_norm / source_norm if source_norm else None
        ),
        "control_update_to_source_norm_ratio": (
            control_norm / source_norm if source_norm else None
        ),
        "nonzero_update_union_count": nonzero,
        "nonzero_sign_agreement_fraction": (
            int(values["sign_agreement_count"]) / nonzero if nonzero else None
        ),
    }


def compare_states(
    source: dict[str, torch.Tensor],
    treatment: dict[str, torch.Tensor],
    control: dict[str, torch.Tensor],
    *,
    group_depth: int = 4,
    allowed_treatment_only_fragment: str = "input_denoiser",
) -> dict[str, Any]:
    """Measure update alignment over parameters shared by all checkpoints."""

    if group_depth <= 0:
        raise ValueError("group depth must be positive")
    source_keys, treatment_keys, control_keys = (
        set(source),
        set(treatment),
        set(control),
    )
    treatment_only = sorted(treatment_keys - source_keys)
    control_only = sorted(control_keys - source_keys)
    source_missing_treatment = sorted(source_keys - treatment_keys)
    source_missing_control = sorted(source_keys - control_keys)
    if control_only or source_missing_control:
        raise ValueError("matched control architecture differs from source")
    if source_missing_treatment:
        raise ValueError("treatment omits source model tensors")
    unexpected_treatment = [
        key for key in treatment_only if allowed_treatment_only_fragment not in key
    ]
    if unexpected_treatment:
        raise ValueError(
            "treatment contains unexpected appended tensors: "
            f"{unexpected_treatment[:5]}"
        )

    shared = sorted(source_keys & treatment_keys & control_keys)
    accumulators: dict[str, dict[str, float | int]] = defaultdict(
        _empty_accumulator
    )
    accumulators["__global__"] = _empty_accumulator()
    integer_equal = 0
    integer_total = 0
    for key in shared:
        source_tensor = source[key]
        treatment_tensor = treatment[key]
        control_tensor = control[key]
        if (
            source_tensor.shape != treatment_tensor.shape
            or source_tensor.shape != control_tensor.shape
        ):
            raise ValueError(f"shared tensor shape mismatch: {key}")
        if not source_tensor.is_floating_point():
            integer_total += 1
            integer_equal += int(
                torch.equal(source_tensor, treatment_tensor)
                and torch.equal(source_tensor, control_tensor)
            )
            continue
        source_f = source_tensor.to(torch.float32)
        treatment_delta = treatment_tensor.to(torch.float32) - source_f
        control_delta = control_tensor.to(torch.float32) - source_f
        difference = treatment_delta - control_delta
        nonzero_union = treatment_delta.ne(0) | control_delta.ne(0)
        sign_agreement = (
            treatment_delta.sign().eq(control_delta.sign()) & nonzero_union
        )
        statistics = {
            "parameter_count": source_tensor.numel(),
            "tensor_count": 1,
            "dot": float(
                (treatment_delta * control_delta).sum(dtype=torch.float64)
            ),
            "treatment_norm_sq": float(
                treatment_delta.square().sum(dtype=torch.float64)
            ),
            "control_norm_sq": float(
                control_delta.square().sum(dtype=torch.float64)
            ),
            "difference_norm_sq": float(
                difference.square().sum(dtype=torch.float64)
            ),
            "source_norm_sq": float(source_f.square().sum(dtype=torch.float64)),
            "sign_agreement_count": int(sign_agreement.sum()),
            "nonzero_union_count": int(nonzero_union.sum()),
        }
        group = _group_name(key, depth=group_depth)
        for name in ("__global__", group):
            accumulator = accumulators[name]
            for metric, value in statistics.items():
                accumulator[metric] += value

    groups = {
        name: _finish(values)
        for name, values in sorted(accumulators.items())
        if name != "__global__"
    }
    return {
        "shared_tensor_count": len(shared),
        "shared_floating_tensor_count": int(
            accumulators["__global__"]["tensor_count"]
        ),
        "shared_nonfloating_tensor_count": integer_total,
        "shared_nonfloating_equal_count": integer_equal,
        "treatment_only_tensor_count": len(treatment_only),
        "treatment_only_keys": treatment_only,
        "control_only_tensor_count": len(control_only),
        "source_missing_treatment_count": len(source_missing_treatment),
        "source_missing_control_count": len(source_missing_control),
        "global": _finish(accumulators["__global__"]),
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-depth", type=int, default=4)
    parser.add_argument("--expected-source-step", type=int)
    parser.add_argument("--expected-end-step", type=int)
    parser.add_argument("--skip-sha256", action="store_true")
    args = parser.parse_args()

    source, source_metadata = _load(args.source)
    treatment, treatment_metadata = _load(args.treatment)
    control, control_metadata = _load(args.control)
    if args.expected_source_step is not None and source_metadata["step"] != args.expected_source_step:
        raise ValueError("source checkpoint has the wrong embedded step")
    if args.expected_end_step is not None and (
        treatment_metadata["step"] != args.expected_end_step
        or control_metadata["step"] != args.expected_end_step
    ):
        raise ValueError("treatment/control checkpoint steps are not matched")
    if treatment_metadata["step"] != control_metadata["step"]:
        raise ValueError("treatment/control checkpoint steps differ")
    result = compare_states(
        source,
        treatment,
        control,
        group_depth=args.group_depth,
    )
    result.update(
        {
            "schema_version": 1,
            "source": source_metadata,
            "treatment": treatment_metadata,
            "control": control_metadata,
            "checkpoint_sha256": (
                None
                if args.skip_sha256
                else {
                    "source": _sha256(args.source),
                    "treatment": _sha256(args.treatment),
                    "control": _sha256(args.control),
                }
            ),
            "interpretation": (
                "descriptive matched-update geometry; it does not measure "
                "generalization and does not select an evaluation checkpoint"
            ),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
