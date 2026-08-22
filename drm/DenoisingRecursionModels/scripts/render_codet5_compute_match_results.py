#!/usr/bin/env python3
"""Render the authoritative CodeT5 compute-match artifacts as Markdown."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from scripts.codet5_compute_match_registry import by_name


def fmt(value: object, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilots", type=Path, required=True)
    parser.add_argument("--lr-screen", type=Path, required=True)
    parser.add_argument("--finals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pilots = json.loads((args.pilots / "summary.json").read_text())
    json.loads((args.lr_screen / "summary.json").read_text())
    preliminary = json.loads((args.finals / "preliminary.json").read_text())
    replication = json.loads((args.finals / "replication.json").read_text())
    winner = json.loads((args.finals / "winner.json").read_text())
    frontier_path = Path(str(winner["policy_frontier"]))
    frontier = json.loads(frontier_path.read_text())
    aggregates = {row["candidate"]: row for row in winner["aggregate_candidates"]}
    candidate = winner["winner"]["candidate"]

    lines = [
        "# CodeT5/LongT5-conditioned DRM compute-match results (2026-08-17)",
        "",
        "## Selection contract",
        "",
        "Every eligible new hybrid received the same 900-second GH200 training "
        "budget per seed and two seeds. Pretrained native/base controls were "
        "excluded from winner eligibility. LR selection used 32 whole Forge tasks; "
        "final ranking used a separate 32-task holdout with zero task overlap. "
        "Inherited DRM and CodeT5 weights were not reinitialized.",
        "",
        "## Six-family tuned frontier",
        "",
        "| Candidate | Proposal | Wall s | Examples | Peak LR | LR min ratio | "
        "Weight decay | p@1 | p@2 | p@10 | Cell | Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    frontier_rows = sorted(
        frontier["best_by_family"],
        key=lambda row: (
            float(row["pass_at_2"]),
            float(row["pass_at_10"]),
            float(row["pass_at_1"]),
            float(row["cell_accuracy"]),
            -float(row["lm_loss"]),
        ),
        reverse=True,
    )
    for row in frontier_rows:
        proposal = row["proposal"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["candidate"]),
                    str(proposal["id"]),
                    fmt(row["wall_seconds"], 1),
                    str(row["examples"]),
                    f"{float(proposal['peak_lr']):.3e}",
                    fmt(proposal["lr_min_ratio"], 4),
                    fmt(proposal["weight_decay"], 4),
                    fmt(row["pass_at_1"], 2),
                    fmt(row["pass_at_2"], 2),
                    fmt(row["pass_at_10"], 2),
                    fmt(row["cell_accuracy"], 4),
                    fmt(row["lm_loss"], 4),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Frontier checks: "
            f"proposal batches agree={frontier['proposal_batches_agree_practically']}; "
            f"evaluation halves agree={frontier['evaluation_halves_agree_practically']}; "
            f"search doubling converged={frontier['search_doubling_converged']}; "
            f"primary boundary dimensions={frontier['boundary_dimensions'][frontier['primary']['candidate']]}",
            "",
            "## Tuning and two-seed aggregate",
            "",
            "| Candidate | Cap | Layers | Edit | Batch | Enc micro | Ex/s | Peak GiB | LR | "
            "Mean p@1 | Mean p@2 | Mean p@10 | Cell | Loss |",
            "|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in winner["eligible_candidates"]:
        specification = by_name(name)
        tuned = pilots["selected"][name]
        aggregate = aggregates[name]
        finalist_rows = [row for row in [*preliminary["rows"], *replication["rows"]] if row["candidate"] == name]
        frontier_peak_lr = {float(row["peak_lr"]) for row in finalist_rows}
        if len(frontier_peak_lr) != 1:
            raise RuntimeError(f"finalist peak-LR mismatch for {name}")
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    str(specification.max_prompt_tokens),
                    (
                        ",".join(str(index) for index in specification.encoder_layer_indices)
                        if specification.encoder_layer_indices
                        else str(specification.encoder_layer_limit or "all")
                    ),
                    "yes" if specification.edit_prior else "no",
                    str(tuned["batch"]),
                    str(tuned["encoder_microbatch"]),
                    fmt(tuned["training_examples_per_second"], 2),
                    fmt(tuned["peak_reserved_gib"], 2),
                    f"{frontier_peak_lr.pop():.3e}",
                    fmt(aggregate["pass_at_1"], 2),
                    fmt(aggregate["pass_at_2"], 2),
                    fmt(aggregate["pass_at_10"], 2),
                    fmt(aggregate["cell_accuracy"], 4),
                    fmt(aggregate["lm_loss"], 4),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Per-seed final endpoints",
            "",
            "| Candidate | Seed | Wall s | Steps | Examples | p@1 | p@2 | p@10 | Cell | Loss |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in [*preliminary["rows"], *replication["rows"]]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["candidate"]),
                    str(row["seed_label"]),
                    fmt(row["wall_seconds"], 1),
                    str(row["steps"]),
                    str(row["examples"]),
                    str(row["pass_at_1"]),
                    str(row["pass_at_2"]),
                    str(row["pass_at_10"]),
                    fmt(row["cell_accuracy"], 4),
                    fmt(row["lm_loss"], 4),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Winner",
            "",
            f"The prespecified two-seed rank selected `{candidate}`. The canonical "
            f"optimizer-bearing continuation checkpoint is "
            f"`{winner['canonical_continuation_checkpoint']}`.",
            "",
            "## Authoritative artifacts",
            "",
            f"- Batch/microbatch tuning: `{args.pilots}`",
            f"- LR screen: `{args.lr_screen}`",
            f"- Architecture frontier: `{winner['policy_frontier']}`",
            f"- Equal-time finals: `{args.finals}`",
            f"- Split manifest: `{winner['task_split_manifest']}`",
            "",
        ]
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, output)


if __name__ == "__main__":
    main()
