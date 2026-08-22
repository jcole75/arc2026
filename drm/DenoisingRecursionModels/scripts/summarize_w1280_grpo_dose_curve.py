#!/usr/bin/env python3
"""Summarize replicated W1280 GRPO checkpoint-dose evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


PASS_KS = (1, 2, 5, 8)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(run_roots: list[Path], steps: list[int]) -> dict:
    runs = []
    for root in run_roots:
        terminal = json.loads((root / "summary.json").read_text())
        rows = []
        for step in steps:
            checkpoint = root / "arm" / f"step_{step}"
            metrics_path = root / "eval_airv8" / f"step_{step}" / "metrics.json"
            diagnostics_path = metrics_path.parent / "evaluators" / "ARC" / "candidate_diagnostics.json"
            metrics = json.loads(metrics_path.read_text())["metrics"]
            queries = json.loads(diagnostics_path.read_text())["queries"]
            combined = {f"pass@{k}": float(metrics[f"ARC/pass@{k}"]) for k in PASS_KS}
            rows.append(
                {
                    "step": step,
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": _sha256(checkpoint),
                    "combined": combined,
                    "delta_vs_source": {
                        key: value - float(terminal["source"]["combined"][key])
                        for key, value in combined.items()
                    },
                    "covered": sum(query.get("correct_rank") is not None for query in queries),
                    "cell_accuracy": float(metrics["all"]["accuracy"]),
                    "shape_accuracy": float(metrics["all"]["shape_accuracy"]),
                }
            )
        runs.append(
            {
                "run_root": str(root),
                "source_seed": terminal["source_seed"],
                "rl_seed": terminal["rl_seed"],
                "source": terminal["source"],
                "settings": terminal["settings"],
                "rows": rows,
            }
        )
    return {"status": "complete", "scope": "reduced dev50 AIRV-8", "steps": steps, "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_roots", nargs="+", type=Path)
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run_roots, args.steps)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
