from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "freeze_sparse_candidate_verifier_bank.py"


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_sparse_aggregate_and_per_task_sources_ignore_fillers(tmp_path: Path) -> None:
    challenges = {
        "a": {"train": [], "test": [{"input": [[1]]}, {"input": [[2]]}]},
        "b": {"train": [], "test": [{"input": [[3]]}]},
    }
    panel = {
        "dev_task_ids": ["a", "b"],
        "selection_used_solution_labels": False,
    }
    write_json(tmp_path / "challenges.json", challenges)
    write_json(tmp_path / "panel.json", panel)

    aggregate = tmp_path / "aggregate"
    write_json(
        aggregate / "submission.json",
        {
            "a": [
                {"attempt_1": [[4]], "attempt_2": [[0]]},
                {"attempt_1": [[0]], "attempt_2": [[5]]},
            ],
            "b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
        },
    )
    write_json(
        aggregate / "records.json",
        {
            "records": [
                {"task_id": "a", "test_index": 0, "attempt_1_source": "final_code"},
                {"task_id": "a", "test_index": 1, "attempt_2_source": "frozen_precommit"},
            ]
        },
    )

    per_task = tmp_path / "per_task"
    write_json(
        per_task / "a" / "submission.json",
        {
            "a": [
                {"attempt_1": [[4]], "attempt_2": [[6]]},
                {"attempt_1": [[7]], "attempt_2": [[0]]},
            ]
        },
    )
    write_json(
        per_task / "a" / "records.json",
        {
            "records": [
                {"test_index": 0, "attempt_2_source": "final_code"},
                {"test_index": 1, "attempt_1_source": "final_code"},
            ]
        },
    )
    write_json(
        per_task / "b" / "submission.json",
        {"b": [{"attempt_1": [[8]], "attempt_2": [[0]]}]},
    )
    write_json(
        per_task / "b" / "records.json",
        {"records": [{"test_index": 0, "attempt_1_source": "final_code"}]},
    )

    output = tmp_path / "bank.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--challenges",
            str(tmp_path / "challenges.json"),
            "--panel",
            str(tmp_path / "panel.json"),
            "--source",
            f"aggregate={aggregate}",
            "--source",
            f"per_task={per_task}",
            "--output",
            str(output),
        ],
        check=True,
    )
    bank = json.loads(output.read_text())
    assert bank["selection_used_solution_labels"] is False
    assert bank["solutions_present"] is False
    assert bank["candidate_count"] == 5
    assert [len(row["candidates"]) for row in bank["tasks"]["a"]] == [2, 2]
    assert len(bank["tasks"]["b"][0]["candidates"]) == 1
    assert bank["source_coverage"]["aggregate"]["task_ids"] == ["a"]
    assert bank["source_coverage"]["per_task"]["task_count"] == 2
