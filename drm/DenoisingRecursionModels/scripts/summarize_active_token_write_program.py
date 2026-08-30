#!/usr/bin/env python3
"""Combine the registered screen and sequential confirmation decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def summarize(screen_path: Path, confirmation_paths: list[Path]) -> dict[str, Any]:
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    screen_passing = set(screen["screen_decision"]["passing_candidates"])
    confirmations = []
    survivors = set(screen_passing)
    futility = False
    for path in confirmation_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        passing = set(payload["screen_decision"]["passing_candidates"])
        survivors &= passing
        confirmations.append(
            {
                "path": str(path.resolve()),
                "eval_seed": payload["eval_seed"],
                "passing_candidates": sorted(passing),
                "candidates": [
                    {
                        key: row[key]
                        for key in (
                            "name",
                            "mean_lm_gain",
                            "mean_cell_accuracy_gain",
                            "positive_task_fraction",
                            "task_lm_bootstrap",
                            "screen_gate",
                        )
                    }
                    for row in payload["candidates"]
                ],
            }
        )
        if not survivors:
            futility = True
            break
    if futility:
        decision = "stop for futility before imitation or reinforcement learning"
    elif len(confirmations) < 2:
        decision = "run the second registered evaluation seed"
    else:
        decision = (
            "eligible for conservative imitation"
            if survivors
            else "stop before imitation or reinforcement learning"
        )
    return {
        "format_version": 1,
        "screen": {
            "path": str(screen_path.resolve()),
            "passing_candidates": sorted(screen_passing),
        },
        "confirmations": confirmations,
        "surviving_candidates": sorted(survivors),
        "sequential_futility": futility,
        "decision": decision,
        "imitation_authorized": len(confirmations) >= 2 and bool(survivors),
        "reinforcement_learning_authorized": False,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Conservative write-oracle program decision",
        "",
        f"Screen-passing sites: {', '.join(f'`{name}`' for name in summary['screen']['passing_candidates']) or 'none'}.",
        "",
        "| Evaluation seed | Site | LM gain | Cell-accuracy gain | Positive tasks | Gate |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for confirmation in summary["confirmations"]:
        for row in confirmation["candidates"]:
            lines.append(
                f"| {confirmation['eval_seed']} | `{row['name']}` | "
                f"{row['mean_lm_gain']:+.6f} | "
                f"{row['mean_cell_accuracy_gain']:+.6f} | "
                f"{row['positive_task_fraction']:.1%} | "
                f"{'PASS' if row['screen_gate']['passed'] else 'fail'} |"
            )
    lines.extend(
        [
            "",
            f"Decision: **{summary['decision']}**.",
            "",
            f"Imitation authorized: **{summary['imitation_authorized']}**. "
            f"Reinforcement learning authorized: **{summary['reinforcement_learning_authorized']}**.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--confirmation", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = summarize(args.screen, args.confirmation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    markdown = args.output.with_suffix(".md")
    markdown.write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "decision": summary["decision"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
