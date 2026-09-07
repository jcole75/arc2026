#!/usr/bin/env python3
"""Run the standard frontier scorer and render frontiers lacking group-1 arms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from analyze_nvarc_qwen2b_groupwise_frontier import main


def render_single_group(root: Path) -> None:
    analysis = json.loads((root / "analysis.json").read_text(encoding="utf-8"))
    if analysis.get("status") != "complete" or not analysis.get("records"):
        raise ValueError("standard analyzer did not produce a complete analysis")
    lines = [
        "# NVARC Qwen 2B single-group TTT frontier",
        "",
        "Labels were opened only after every prediction arm finalized.",
        "",
        "| Arm | Group | Batch | Global updates | Exact | Macro cell | TTT s | Speedup | Ex/s | Peak GiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in analysis["records"]:
        score = record["score"]
        speedup = record.get("ttt_speedup_vs_group1")
        speedup_text = f"{speedup:.2f}x" if speedup is not None else "n/a"
        lines.append(
            f"| {record['arm']} | {record['task_group_size']} | "
            f"{record['physical_batch_size_full_group']} | {record['global_optimizer_updates']} | "
            f"{score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{record['ttt_seconds']:.2f} | {speedup_text} | "
            f"{record['ttt_examples_per_second']:.2f} | "
            f"{record['peak_ttt_allocated_bytes'] / 2**30:.2f} |"
        )
    (root / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TypeError as exc:
        if "NoneType.__format__" not in str(exc):
            raise
        try:
            root = Path(sys.argv[sys.argv.index("--run-root") + 1]).resolve()
        except (ValueError, IndexError) as arg_exc:
            raise RuntimeError("missing --run-root after analyzer fallback") from arg_exc
        render_single_group(root)
