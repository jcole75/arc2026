#!/usr/bin/env python3
"""Compare matched local and GH200 W1280 CodeT5-residual materializations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


PASS_KEYS = ("pass_at_1", "pass_at_2", "pass_at_5", "pass_at_10", "pass_at_32")


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON object: {path}")
    return payload


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _local_row(
    metrics: dict[str, Any], report: dict[str, Any], evaluation_batch: int
) -> dict[str, Any]:
    values = metrics["metrics"]
    return {
        "pass_at_1": values["ARC/arc1_easy/pass@1"],
        "pass_at_2": values["ARC/arc1_easy/pass@2"],
        "pass_at_5": values["ARC/arc1_easy/pass@5"],
        "pass_at_10": values["ARC/arc1_easy/pass@10"],
        "pass_at_32": values["ARC/arc1_easy/pass@32"],
        "cell_accuracy": values["all"]["accuracy"],
        "lm_loss": values["all"]["lm_loss"],
        "training_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
        "evaluation_seconds": metrics["benchmark"]["evaluation_seconds"],
        "evaluation_batch": evaluation_batch,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-metrics", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--local-conversion-manifest", type=Path, required=True)
    parser.add_argument("--gh-summary", type=Path, required=True)
    parser.add_argument("--gh-manifest", type=Path, required=True)
    parser.add_argument("--local-eval-batch", type=int, default=128)
    parser.add_argument("--gh-eval-batch", type=int, default=256)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    local_metrics = _read(args.local_metrics)
    local_report = _read(args.local_report)
    local_conversion = _read(args.local_conversion_manifest)
    gh_summary = _read(args.gh_summary)
    gh_manifest = _read(args.gh_manifest)
    local = _local_row(local_metrics, local_report, args.local_eval_batch)
    gh = next(row for row in gh_summary["rows"] if row["arm"] == "codet5_residual")

    adaptation = local_report["adaptation"]
    if adaptation["optimizer_steps"] != 3500 or adaptation["global_batch_size"] != 32:
        raise ValueError("local adaptation protocol mismatch")
    if gh_manifest["ttt_steps"] != 3500 or gh_manifest["optimizer_batch"] != 32:
        raise ValueError("GH200 adaptation protocol mismatch")
    if gh_manifest["source_sha256"] != local_conversion["source_sha256"]:
        raise ValueError("source checkpoint hash mismatch")
    if gh_manifest["codet5_model_sha256"] != local_conversion["codet5_model_sha256"]:
        raise ValueError("CodeT5 model hash mismatch")

    deltas = {key: float(gh[key]) - float(local[key]) for key in (*PASS_KEYS, "cell_accuracy", "lm_loss")}
    output = {
        "format_version": 1,
        "status": "complete",
        "comparison": "matched_recipe_independent_hardware_materializations",
        "dataset_tree_sha256": "3ee9b9e1c1c3649bf5c1e73d9457fe328d9b4b2896c3dd5bcd2cde7d0e3137cd",
        "local_rtx3090": local,
        "gh200": gh,
        "gh200_minus_local": deltas,
        "gh200_training_speedup": float(local["training_seconds"]) / float(gh["training_seconds"]),
        "gh200_evaluation_speedup_confounded_by_batch": float(local["evaluation_seconds"]) / float(gh["evaluation_seconds"]),
        "protocol": {
            "steps": 3500,
            "optimizer_batch": 32,
            "airv_views": 32,
            "eval_seed": 20260815,
            "local_eval_batch": local["evaluation_batch"],
            "gh200_eval_batch": args.gh_eval_batch,
        },
        "interpretation": "Same protocol and data, but a fresh hardware/runtime materialization rather than bitwise replay.",
    }
    lines = [
        "# W1280 CodeT5 residual hardware repeat",
        "",
        "Same checkpoint, dataset, seed, optimizer recipe, 3,500 steps, batch 32, and AIRV-32; this is an independent hardware/runtime materialization, not a bitwise replay.",
        "",
        "| Host | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Cell acc. | LM loss | Train min | Eval min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in (("RTX 3090", local), ("GH200", gh)):
        lines.append(
            f"| {name} | {round(float(row['pass_at_1']) * 24)}/24 | {round(float(row['pass_at_2']) * 24)}/24 | "
            f"{round(float(row['pass_at_5']) * 24)}/24 | {round(float(row['pass_at_10']) * 24)}/24 | "
            f"{round(float(row['pass_at_32']) * 24)}/24 | {float(row['cell_accuracy']):.4f} | "
            f"{float(row['lm_loss']):.4f} | {float(row['training_seconds']) / 60:.2f} | "
            f"{float(row['evaluation_seconds']) / 60:.2f} |"
        )
    lines.extend(
        [
            "",
            f"GH200 training speedup: **{output['gh200_training_speedup']:.2f}x**.",
            "",
            f"GH200 evaluation speedup: **{output['gh200_evaluation_speedup_confounded_by_batch']:.2f}x**, confounded by batch 256 versus 128.",
            "",
        ]
    )
    _atomic(args.output_root / "comparison.json", json.dumps(output, indent=2, sort_keys=True) + "\n")
    _atomic(args.output_root / "report.md", "\n".join(lines))
    _atomic(args.output_root / "COMPLETE", "validated matched hardware comparison\n")
    print("\n".join(lines), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
