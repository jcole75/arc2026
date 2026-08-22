from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.consolidate_w2048_exact_action_results import consolidate, markdown_table


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_exact_action_markdown_table_contains_all_splits() -> None:
    split = {f"pass@{k}": value for k, value in zip((1, 2, 5, 8), (0.1, 0.2, 0.3, 0.4))}
    summary = {
        "rows": [
            {
                "arm": "ttt_source",
                "combined": split,
                "arc15_hard20": split,
                "arc2_holdout30": split,
                "cell_accuracy": 0.75,
                "oracle_queries": 7,
                "checkpoint_retained": True,
            }
        ]
    }
    table = markdown_table(summary)
    assert "Combined p1/p2/p5/p8" in table
    assert "ARC1.5 p1/p2/p5/p8" in table
    assert "ARC2 p1/p2/p5/p8" in table
    assert "10.00%/20.00%/30.00%/40.00%" in table
    assert "75.00%" in table
    assert "7/70" in table


def test_exact_action_markdown_table_requires_all_pass_columns() -> None:
    row = {
        "arm": "broken",
        "combined": {"pass@1": 0.0},
        "arc15_hard20": {"pass@1": 0.0},
        "arc2_holdout30": {"pass@1": 0.0},
        "cell_accuracy": 0.0,
        "oracle_queries": 0,
        "checkpoint_retained": False,
    }
    with pytest.raises(KeyError):
        markdown_table({"rows": [row]})


def test_consolidate_exact_action_results_validates_cleanup_and_training(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "EXACT_ACTION_RL_TERMINAL").touch()
    (run / "EXACT_REPLAY_GUARD_COMPLETE").touch()
    source_checkpoint = tmp_path / "source.pt"
    source_checkpoint.write_bytes(b"source")
    source_summary = tmp_path / "source_summary.json"
    source_row = {
        "checkpoint": str(source_checkpoint),
        "combined": {f"pass@{k}": 0.1 for k in (1, 2, 5, 8)},
        "arc15_hard20": {f"pass@{k}": 0.2 for k in (1, 2, 5, 8)},
        "arc2_holdout30": {f"pass@{k}": 0.0 for k in (1, 2, 5, 8)},
        "cell_accuracy": 0.7,
        "oracle_queries": 5,
    }
    _write_json(source_summary, {"best_new_short": source_row})
    source_record = tmp_path / "source_record.json"
    _write_json(source_record, {"selection_summary": str(source_summary)})
    _write_json(
        run / "source_selection.json",
        {
            "status": "pass",
            "selection_uses_query_labels": True,
            "source_record": str(source_record),
            "source_checkpoint": str(source_checkpoint),
            "effective_examples": 50136,
        },
    )
    arm_rows = []
    for index, arm in enumerate(
        ("normalized", "exact_augmented", "exact_augmented_dispo")
    ):
        checkpoint = run / "arms" / arm / "step_100"
        if arm == "exact_augmented":
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(b"winner")
        split = {f"pass@{k}": 0.11 + 0.01 * index for k in (1, 2, 5, 8)}
        arm_rows.append(
            {
                "arm": arm,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": "digest",
                "checkpoint_bytes": 10,
                "combined": split,
                "arc15_hard20": split,
                "arc2_holdout30": split,
                "cell_accuracy": 0.71 + 0.01 * index,
            }
        )
        history = []
        for step in range(1, 101):
            history.append(
                {
                    "step": step,
                    "rl/reward": 1.0,
                    "rl/exact": 0.1,
                    "rl/cell_accuracy": 0.8,
                    "rl/active_group_fraction": 1.0,
                    "train/grad_norm": 0.5,
                    "rl/fixed_state_active_fraction": 0.25,
                    "rl/fixed_state_action_count": 10.0,
                    "rl/fixed_state_branch_exact": 0.2,
                    "rl/fixed_state_log_ratio_abs_max": 0.0,
                }
            )
        history_path = run / "arms" / arm / "training_metrics.jsonl"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(
            "".join(json.dumps(row) + "\n" for row in history), encoding="utf-8"
        )
        _write_json(
            run / "arms" / arm / "activity_audit.json",
            {"status": "pass", "optimizer_updates": 100},
        )
        if arm != "normalized":
            _write_json(
                run / "arms" / arm / "exact_replay_audit.json",
                {"status": "pass", "maximum_behavior_replay_delta_abs": 0.0},
            )
        queries = [
            {"correct_rank": 0 if query < 6 + index else None}
            for query in range(70)
        ]
        _write_json(
            run
            / "evals"
            / arm
            / "airv8"
            / "step_100"
            / "evaluators"
            / "ARC"
            / "candidate_diagnostics.json",
            {"queries": queries},
        )
    # Deliberately select the middle arm; cleanup provenance, not a recomputed
    # ad hoc rule, is authoritative after terminal deletion.
    _write_json(
        run / "postselection_checkpoint_cleanup.json",
        {
            "status": "complete",
            "selection": "combined pass@2, then pass@8, cell accuracy, pass@1",
            "winner": arm_rows[1],
            "rows": arm_rows,
            "deleted": [arm_rows[0], arm_rows[2]],
            "bytes_reclaimed": 20,
        },
    )
    _write_json(
        run / "rejected_trainmode_replay" / "summary.json",
        {"status": "rejected_before_comparison"},
    )

    summary = consolidate(run)

    assert summary["winner_arm"] == "exact_augmented"
    assert summary["checkpoint_cleanup"]["bytes_reclaimed"] == 20
    assert summary["rows"][0]["arm"] == "ttt_source"
    assert summary["rows"][2]["oracle_queries"] == 7
    assert summary["rows"][2]["delta_vs_source"]["oracle_queries"] == 2
