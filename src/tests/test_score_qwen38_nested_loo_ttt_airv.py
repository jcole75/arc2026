from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def _arm(prediction: list[list[int]]) -> dict:
    consensus = {
        "task": {
            "attempt_1": [prediction],
            "attempt_2": None,
            "accepted": True,
        }
    }
    return {
        "status": "complete",
        "consensus": consensus,
        "elapsed_seconds": 10.0,
        "parsed_rows": 4,
        "capped_rows": 0,
        "generated_tokens": 16,
    }


def test_offline_scorer_requires_nested_label_safe_contract(tmp_path: Path) -> None:
    run = {
        "status": "complete",
        "query_labels_used_for_training": False,
        "arms": {
            "base_airv4": _arm([[0]]),
            "nested_loo_airv4": _arm([[1]]),
        },
        "tasks": {"task": {"selected_budget": 1}},
    }
    protocol = {
        "query_labels_used_for_training": False,
        "solution_file_argument_supported": False,
        "outer_heldout_demo_used_for_adaptation": False,
        "final_refit_occurs_after_budget_selection": True,
        "task_ids": ["task"],
    }
    paths = {
        "run": tmp_path / "run.json",
        "protocol": tmp_path / "protocol.json",
        "solutions": tmp_path / "solutions.json",
        "output": tmp_path / "score.json",
    }
    paths["run"].write_text(json.dumps(run))
    paths["protocol"].write_text(json.dumps(protocol))
    paths["solutions"].write_text(json.dumps({"task": [[[1]]]}))

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/score_qwen38_nested_loo_ttt_airv.py"),
            "--run",
            str(paths["run"]),
            "--protocol",
            str(paths["protocol"]),
            "--solutions",
            str(paths["solutions"]),
            "--output",
            str(paths["output"]),
        ],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    score = json.loads(paths["output"].read_text())
    assert score["base_airv4"]["official_top1"] == 0.0
    assert score["nested_loo_airv4"]["official_top1"] == 1.0
    assert score["selected_budgets"] == {"task": 1}
    assert score["query_labels_used_for_training"] is False
