from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts import summarize_signal_rich_ttt


def _fake_row(path: Path) -> dict:
    parts = path.parts
    index = parts.index("evals")
    stage, arm = parts[index + 1 : index + 3]
    step = int(stage.removeprefix("step"))
    arm_score = {"uniform": 0.0, "middle": 0.05, "high": 0.10}[arm]
    task_scores = {
        group: {
            f"{group}::task{task}": {
                metric: arm_score
                for metric in ("pass@1", "pass@2", "pass@5", "pass@10", "pass@max")
            }
            for task in range(2)
        }
        for group in summarize_signal_rich_ttt.GROUPS
    }
    return {
        "stage": stage,
        "arm": arm,
        "airv_views": 32,
        "checkpoint": f"/checkpoints/{arm}/step_{step}",
        "step": step,
        **{
            group: {
                "pass@1": arm_score,
                "pass@2": arm_score,
                "pass@5": arm_score,
                "pass@10": arm_score,
                "pass@32": arm_score,
                "pass@max": arm_score,
            }
            for group in summarize_signal_rich_ttt.GROUPS
        },
        "cell_accuracy": 0.5 + arm_score,
        "shape_accuracy": 0.25 + arm_score,
        "coverage": {},
        "_task_pass_scores": task_scores,
    }


def test_signal_rich_summary_requires_prespecified_continuation_matrix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    for step, arms in summarize_signal_rich_ttt.EXPECTED.items():
        for arm in arms:
            metrics = (
                tmp_path
                / "evals"
                / f"step{step}"
                / arm
                / "airv32"
                / f"step_{step}"
                / "metrics.json"
            )
            metrics.parent.mkdir(parents=True, exist_ok=True)
            metrics.write_text("{}\n", encoding="utf-8")

    for arm, (minimum, maximum) in summarize_signal_rich_ttt.WINDOWS.items():
        report = tmp_path / "ttt" / arm / "finetune_report.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(
                {
                    "source": {"checkpoint": "/checkpoints/source"},
                    "adaptation": {
                        "optimizer_steps": 625 if arm == "middle" else 6250,
                        "config": {
                            "global_batch_size": 16,
                            "optimizer": "adam_atan2",
                            "lr": 3e-5,
                            "augment_train": True,
                            "augment_dihedral": True,
                            "augment_color": True,
                            "augment_translate": True,
                            "arch": {
                                "diffusion_training_timestep_min_fraction": minimum,
                                "diffusion_training_timestep_max_fraction": maximum,
                            },
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(summarize_signal_rich_ttt, "_row", _fake_row)
    summary = summarize_signal_rich_ttt.collect(tmp_path)

    assert len(summary["rows"]) == 7
    assert len(summary["paired_task_comparisons"]) == 4
    assert summary["query_labels_used_for_arm_continuation"] is False
    high_long = next(
        comparison
        for comparison in summary["paired_task_comparisons"]
        if comparison["comparison"] == "high-minus-uniform@6250"
    )
    assert high_long["groups"]["arc2_full120"]["pass@2"][
        "mean_delta"
    ] == pytest.approx(0.1)
    assert "| 6250 | high |" in summarize_signal_rich_ttt.render_markdown(summary)
