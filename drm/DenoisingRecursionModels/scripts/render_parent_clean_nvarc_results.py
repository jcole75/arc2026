#!/usr/bin/env python3
"""Append the paired parent-clean NVARC result to the historical data report."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

from scripts.select_parent_clean_nvarc_mix import _load


START = "<!-- parent-clean-results-start -->"
END = "<!-- parent-clean-results-end -->"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--local-v2", type=Path, required=True)
    parser.add_argument("--local-original", type=Path, required=True)
    parser.add_argument("--gh200-v2", type=Path, required=True)
    parser.add_argument("--gh200-original", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _pair(v2_path: Path, original_path: Path, seed: int) -> dict[str, object]:
    v2 = _load(v2_path, "nvarc_v2")
    original = _load(original_path, "nvarc_original")
    if v2["training_seed"] != original["training_seed"] or v2["training_seed"] != seed:
        raise ValueError(f"training seed mismatch for seed {seed}")
    return {
        "seed": seed,
        "v2": v2,
        "original": original,
        "cell_gain": original["cell_accuracy"] - v2["cell_accuracy"],
        "loss_gain": v2["lm_loss"] - original["lm_loss"],
    }


def render(base: str, pairs: list[dict[str, object]], decision: dict[str, object]) -> str:
    if START in base:
        base = re.sub(
            rf"\n?{re.escape(START)}.*?{re.escape(END)}\n?",
            "\n",
            base,
            flags=re.DOTALL,
        ).rstrip()
    lines = [
        START,
        "## Parent-clean two-seed result",
        "",
        "Both arms use the 27-task AIRV-32 endpoint that excludes the three parents seen by the frozen encoder.",
        "",
        "| Training seed | Arm | Cell accuracy | LM loss | p@1 | p@2 | p@10 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for pair in pairs:
        for label, key in (("NVARC v2", "v2"), ("Original parent-clean", "original")):
            row = pair[key]
            lines.append(
                f"| {pair['seed']} | {label} | {float(row['cell_accuracy']):.6f} | "
                f"{float(row['lm_loss']):.6f} | {float(row['pass_at_1']):.3f} | "
                f"{float(row['pass_at_2']):.3f} | {float(row['pass_at_10']):.3f} |"
            )
        lines.append(
            f"| {pair['seed']} | Original minus v2 | {float(pair['cell_gain']):+.6f} | "
            f"{float(pair['loss_gain']):+.6f} loss improvement | -- | -- | -- |"
        )
    weights = ", ".join(
        f"{name}={float(weight):.6f}"
        for name, weight in zip(decision["data_paths"], decision["data_sampling_weights"], strict=True)
    )
    lines.extend(
        [
            "",
            f"Prespecified mixture decision: `{decision['decision']}`.",
            f"Final example-level weights: `{weights}`.",
            "",
            f"Decision artifact: `{decision.get('decision_artifact', 'data_mix_decision.json')}`",
            END,
            "",
        ]
    )
    return base.rstrip() + "\n\n" + "\n".join(lines)


def main() -> None:
    args = parse_args()
    decision = json.loads(args.decision.read_text(encoding="utf-8"))
    if decision.get("status") != "complete":
        raise ValueError("data mixture decision is incomplete")
    decision["decision_artifact"] = str(args.decision.resolve())
    pairs = [
        _pair(args.local_v2, args.local_original, 1),
        _pair(args.gh200_v2, args.gh200_original, 2),
    ]
    output = render(args.base_report.read_text(encoding="utf-8"), pairs, decision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".tmp-{os.getpid()}")
    temporary.write_text(output, encoding="utf-8")
    os.replace(temporary, args.output)


if __name__ == "__main__":
    main()
