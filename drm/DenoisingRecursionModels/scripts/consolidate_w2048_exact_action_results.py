#!/usr/bin/env python3
"""Consolidate the reduced-suite exact-action RL study after cleanup."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from scripts.cleanup_w2048_exact_action_rl import ARMS


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def _format_passes(row: dict[str, Any], split: str) -> str:
    return "/".join(
        f"{100 * float(row[split][f'pass@{k}']):.2f}%" for k in (1, 2, 5, 8)
    )


def consolidate(run: Path) -> dict[str, Any]:
    if not (run / "EXACT_ACTION_RL_TERMINAL").is_file():
        raise ValueError("exact-action study is not terminal")
    if not (run / "EXACT_REPLAY_GUARD_COMPLETE").is_file():
        raise ValueError("exact-action replay guard is not complete")
    if (run / "EXACT_REPLAY_GUARD_FAILED.json").exists() or (run / "BLOCKED").exists():
        raise ValueError("exact-action study has a failure marker")

    source_selection = _read_json(run / "source_selection.json")
    if source_selection.get("status") != "pass":
        raise ValueError("source selection did not pass")
    if source_selection.get("selection_uses_query_labels") is not True:
        raise ValueError("source selection provenance is incomplete")
    source_record = _read_json(Path(source_selection["source_record"]))
    source_summary = _read_json(Path(source_record["selection_summary"]))
    source = source_summary["best_new_short"]
    if Path(source["checkpoint"]) != Path(source_selection["source_checkpoint"]):
        raise ValueError("selected source row does not match RL source")

    cleanup = _read_json(run / "postselection_checkpoint_cleanup.json")
    if cleanup.get("status") != "complete":
        raise ValueError("postselection checkpoint cleanup is not complete")
    cleanup_rows = {row["arm"]: row for row in cleanup["rows"]}
    if set(cleanup_rows) != set(ARMS):
        raise ValueError("cleanup record does not contain all matched arms")

    rows: list[dict[str, Any]] = [
        {
            "arm": "ttt_source",
            "checkpoint": source["checkpoint"],
            "checkpoint_retained": Path(source["checkpoint"]).is_file(),
            "combined": source["combined"],
            "arc15_hard20": source["arc15_hard20"],
            "arc2_holdout30": source["arc2_holdout30"],
            "cell_accuracy": float(source["cell_accuracy"]),
            "oracle_queries": int(source["oracle_queries"]),
            "training": None,
        }
    ]
    for arm in ARMS:
        cleanup_row = cleanup_rows[arm]
        history_path = run / "arms" / arm / "training_metrics.jsonl"
        history = [
            json.loads(line)
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(history) != 100 or [int(row["step"]) for row in history] != list(
            range(1, 101)
        ):
            raise ValueError(f"training history is incomplete: {arm}")
        activity = _read_json(run / "arms" / arm / "activity_audit.json")
        if activity.get("status") != "pass" or int(activity["optimizer_updates"]) != 100:
            raise ValueError(f"training activity did not pass: {arm}")
        diagnostics_path = (
            run
            / "evals"
            / arm
            / "airv8"
            / "step_100"
            / "evaluators"
            / "ARC"
            / "candidate_diagnostics.json"
        )
        queries = _read_json(diagnostics_path)["queries"]
        if len(queries) != 70:
            raise ValueError(f"candidate diagnostic query count is not 70: {arm}")
        training: dict[str, Any] = {
            "mean_reward": _mean(history, "rl/reward"),
            "mean_exact": _mean(history, "rl/exact"),
            "mean_cell_accuracy": _mean(history, "rl/cell_accuracy"),
            "mean_grad_norm": _mean(history, "train/grad_norm"),
            "mean_active_group_fraction": _mean(
                history, "rl/active_group_fraction"
            ),
        }
        if arm != "normalized":
            replay = _read_json(run / "arms" / arm / "exact_replay_audit.json")
            if replay.get("status") != "pass":
                raise ValueError(f"exact replay audit did not pass: {arm}")
            training["maximum_behavior_replay_delta_abs"] = float(
                replay["maximum_behavior_replay_delta_abs"]
            )
        if arm == "exact_augmented_dispo":
            for key in (
                "rl/fixed_state_active_fraction",
                "rl/fixed_state_action_count",
                "rl/fixed_state_branch_exact",
                "rl/fixed_state_log_ratio_abs_max",
            ):
                training[f"mean_{key.removeprefix('rl/')}"] = _mean(history, key)
        rows.append(
            {
                **cleanup_row,
                "checkpoint_retained": Path(cleanup_row["checkpoint"]).is_file(),
                "oracle_queries": sum(
                    query.get("correct_rank") is not None for query in queries
                ),
                "training": training,
            }
        )

    source_row = rows[0]
    for row in rows[1:]:
        row["delta_vs_source"] = {
            "combined_pass@1": float(row["combined"]["pass@1"])
            - float(source_row["combined"]["pass@1"]),
            "combined_pass@2": float(row["combined"]["pass@2"])
            - float(source_row["combined"]["pass@2"]),
            "combined_pass@8": float(row["combined"]["pass@8"])
            - float(source_row["combined"]["pass@8"]),
            "arc2_pass@2": float(row["arc2_holdout30"]["pass@2"])
            - float(source_row["arc2_holdout30"]["pass@2"]),
            "cell_accuracy": float(row["cell_accuracy"])
            - float(source_row["cell_accuracy"]),
            "oracle_queries": int(row["oracle_queries"])
            - int(source_row["oracle_queries"]),
        }

    rejected_path = run / "rejected_trainmode_replay" / "summary.json"
    rejected = _read_json(rejected_path)
    if rejected.get("status") != "rejected_before_comparison":
        raise ValueError("rejected recurrence-mismatch launch audit is missing")
    winner_arm = cleanup["winner"]["arm"]
    winner = next(row for row in rows if row["arm"] == winner_arm)
    if not winner["checkpoint_retained"]:
        raise ValueError("selected winner checkpoint was not retained")
    for row in rows[1:]:
        if row["arm"] != winner_arm and row["checkpoint_retained"]:
            raise ValueError("a losing checkpoint remains after cleanup")

    return {
        "schema_version": 1,
        "status": "complete",
        "evaluation_scope": "ARC-1.5 hard20 plus ARC-2 holdout30; AIRV-8",
        "query_count": 70,
        "source_selection_uses_query_labels": True,
        "rl_source_effective_ttt_examples": int(
            source_selection["effective_examples"]
        ),
        "rows": rows,
        "winner_arm": winner_arm,
        "winner": winner,
        "selection": cleanup["selection"],
        "checkpoint_cleanup": {
            "bytes_reclaimed": int(cleanup["bytes_reclaimed"]),
            "deleted_arms": [row["arm"] for row in cleanup["deleted"]],
        },
        "rejected_recurrence_mismatch_launch": rejected,
    }


def markdown_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Arm | Combined p1/p2/p5/p8 | ARC1.5 p1/p2/p5/p8 | ARC2 p1/p2/p5/p8 | Cell | Oracle queries | Retained |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        lines.append(
            "| {arm} | {combined} | {arc15} | {arc2} | {cell:.2f}% | {oracle}/70 | {retained} |".format(
                arm=row["arm"],
                combined=_format_passes(row, "combined"),
                arc15=_format_passes(row, "arc15_hard20"),
                arc2=_format_passes(row, "arc2_holdout30"),
                cell=100 * float(row["cell_accuracy"]),
                oracle=int(row["oracle_queries"]),
                retained="yes" if row["checkpoint_retained"] else "no",
            )
        )
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()
    run = args.run_root.resolve()
    summary = consolidate(run)
    output = args.output or run / "consolidated_summary.json"
    markdown_output = args.markdown_output or run / "consolidated_table.md"
    _atomic_write(output, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _atomic_write(markdown_output, markdown_table(summary))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
