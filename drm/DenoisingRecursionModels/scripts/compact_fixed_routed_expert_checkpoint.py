#!/usr/bin/env python3
"""Compact one full routed expert into an exact two-layer dense checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pretrain import _compact_fixed_routed_expert_to_dense


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expert-index", type=int, required=True)
    args = parser.parse_args()
    if args.expert_index < 0:
        parser.error("--expert-index must be nonnegative")

    checkpoint = args.checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise TypeError("checkpoint has no model_state_dict")
    compacted = _compact_fixed_routed_expert_to_dense(
        state, expert_index=args.expert_index
    )
    result = dict(payload)
    result.update(
        {
            "format_version": 1,
            "stage": "fixed_routed_expert_compaction",
            "model_state_dict": compacted,
            "routed_source_checkpoint": str(checkpoint),
            "compacted_expert_index": args.expert_index,
        }
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    torch.save(result, temporary)
    os.replace(temporary, output)

    report = {
        "format_version": 1,
        "checkpoint": str(checkpoint),
        "output": str(output),
        "checkpoint_step": int(payload.get("step", 0)),
        "expert_index": args.expert_index,
        "source_tensor_count": len(state),
        "compacted_tensor_count": len(compacted),
        "interlayer_bias_norm": float(
            next(
                value
                for key, value in compacted.items()
                if key.endswith("recurrent_block.interlayer_bias")
            )
            .to(torch.float32)
            .norm()
        ),
    }
    report_path = output.with_suffix(output.suffix + ".json")
    temporary_report = report_path.with_name(
        f".{report_path.name}.tmp-{os.getpid()}"
    )
    temporary_report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_report, report_path)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
