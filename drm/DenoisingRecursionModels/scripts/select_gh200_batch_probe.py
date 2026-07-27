#!/usr/bin/env python3
"""Select the fastest successful GH200 batch under a memory headroom limit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pretrain", "eval"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-reserved-gib", type=float, default=90.0)
    args = parser.parse_args()

    result: dict[str, object] = {
        "mode": args.mode,
        "max_reserved_gib": args.max_reserved_gib,
    }
    if args.mode == "pretrain":
        candidates = []
        for path in sorted(args.root.glob("batch_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            reserved = float(payload["cuda_peak_reserved_gib"])
            if reserved <= args.max_reserved_gib:
                candidates.append(
                    {
                        "batch": int(payload["batch_size"]),
                        "throughput": float(payload["examples_per_second"]),
                        "reserved_gib": reserved,
                        "path": str(path),
                    }
                )
        if not candidates:
            raise SystemExit("no successful pretraining batch has safe memory headroom")
        result["candidates"] = candidates
        result["training_batch"] = max(
            candidates, key=lambda item: (item["throughput"], item["batch"])
        )["batch"]
    else:
        ttt_candidates = []
        for path in sorted(args.root.glob("ttt/batch_*/finetune_report.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            reserved = float(payload["memory"]["cuda_peak_reserved_gib"])
            if reserved > args.max_reserved_gib:
                continue
            batch = int(payload["adaptation"]["global_batch_size"])
            steps = int(payload["adaptation"]["optimizer_steps"])
            seconds = float(
                payload["runtime_seconds"]["training_loop_including_interval_saves"]
            )
            ttt_candidates.append(
                {
                    "batch": batch,
                    "throughput": batch * steps / seconds,
                    "reserved_gib": reserved,
                    "path": str(path),
                }
            )
        inference_candidates = []
        for path in sorted(args.root.glob("inference/batch_*/results/**/metrics.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            benchmark = payload["benchmark"]
            reserved = float(benchmark["cuda_peak_reserved_gib"])
            if reserved > args.max_reserved_gib:
                continue
            batch = int(path.parents[2].name.removeprefix("batch_"))
            inference_candidates.append(
                {
                    "batch": batch,
                    "throughput": batch / float(benchmark["evaluation_seconds"]),
                    "reserved_gib": reserved,
                    "path": str(path),
                }
            )
        if not ttt_candidates or not inference_candidates:
            raise SystemExit("eval probes did not produce safe TTT and inference batches")
        result["ttt_candidates"] = ttt_candidates
        result["inference_candidates"] = inference_candidates
        result["ttt_batch"] = max(
            ttt_candidates, key=lambda item: (item["throughput"], item["batch"])
        )["batch"]
        result["inference_batch"] = max(
            inference_candidates,
            key=lambda item: (item["throughput"], item["batch"]),
        )["batch"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f"{args.output.name}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
