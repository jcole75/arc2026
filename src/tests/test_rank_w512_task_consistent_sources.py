from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "rank_w512_task_consistent_sources.py"


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_source_attempt_mode_accepts_two_attempts_from_one_run(tmp_path: Path) -> None:
    bank = {
        "selection_used_solution_labels": False,
        "solutions_present": False,
        "task_ids": ["task"],
        "sources": [{"name": "primary"}, {"name": "run"}],
        "tasks": {
            "task": [
                {
                    "candidates": [
                        {
                            "candidate_sha256": "a",
                            "grid": [[1]],
                            "origins": [{"source": "primary", "attempt": "attempt_1"}],
                        },
                        {
                            "candidate_sha256": "b",
                            "grid": [[2]],
                            "origins": [{"source": "run", "attempt": "attempt_1"}],
                        },
                        {
                            "candidate_sha256": "c",
                            "grid": [[3]],
                            "origins": [{"source": "run", "attempt": "attempt_2"}],
                        },
                    ]
                }
            ]
        },
    }
    bank_path = tmp_path / "bank.json"
    write_json(bank_path, bank)
    details = {
        "selection_used_solution_labels": False,
        "candidate_bank_sha256": sha256(bank_path),
        "checkpoint_sha256": "checkpoint",
        "task_ids": ["task"],
        "mask_rates": [1.0],
        "tasks": {
            "task": [
                {
                    "ranking": [
                        {
                            "candidate_sha256": candidate_id,
                            "mask_metrics": [
                                {
                                    "rate": 1.0,
                                    "input_masked_accuracy": accuracy,
                                    "input_loss": 1.0 - accuracy,
                                }
                            ],
                        }
                        for candidate_id, accuracy in (("a", 0.1), ("b", 0.8), ("c", 0.9))
                    ]
                }
            ]
        },
    }
    details_path = tmp_path / "details.json"
    write_json(details_path, details)
    plan = {
        "ranking_input": {
            "ranking_details_sha256": [sha256(details_path)],
            "candidate_bank_sha256": sha256(bank_path),
            "checkpoint_sha256": ["checkpoint"],
            "mask_rates": [1.0],
        },
        "selection": {"primary_source": "primary", "source_key_mode": "source_attempt"},
        "high_mask_threshold": 0.75,
        "formulas": [
            {
                "name": "accuracy",
                "metric": "accuracy_all",
                "aggregation": "task_mean",
                "direction": "maximize",
            }
        ],
    }
    plan_path = tmp_path / "plan.json"
    output = tmp_path / "rankings.json"
    receipt = tmp_path / "receipt.json"
    write_json(plan_path, plan)

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--plan",
            str(plan_path),
            "--details",
            str(details_path),
            "--candidate-bank",
            str(bank_path),
            "--output",
            str(output),
            "--receipt",
            str(receipt),
        ],
        check=True,
    )
    result = json.loads(output.read_text())
    assert result["source_key_mode"] == "source_attempt"
    assert result["tasks"]["task"][0]["formulas"]["accuracy"][0] == "c"
    assert result["diagnostics"]["task"]["accuracy"]["selected_source"] == "run::attempt_2"
