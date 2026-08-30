from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "merge_w512_formula_rankings.py"


def write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_merge_preserves_preregistered_formula_order(tmp_path: Path) -> None:
    plan = {
        "ranking_input": {"candidate_bank_sha256": "bank"},
        "expected_formula_order": ["first", "second"],
    }
    plan_path = tmp_path / "plan.json"
    write(plan_path, plan)
    ranking_paths = []
    receipt_paths = []
    for name, order in (("first", ["a", "b"]), ("second", ["b", "a"])):
        ranking = {
            "selection_used_solution_labels": False,
            "candidate_bank_sha256": "bank",
            "task_ids": ["task"],
            "formula_order": [name],
            "tasks": {"task": [{"test_index": 0, "formulas": {name: order}}]},
        }
        ranking_path = tmp_path / f"{name}.json"
        receipt_path = tmp_path / f"{name}.receipt.json"
        write(ranking_path, ranking)
        write(
            receipt_path,
            {
                "selection_used_solution_labels": False,
                "rankings_sha256": sha(ranking_path),
            },
        )
        ranking_paths.append(ranking_path)
        receipt_paths.append(receipt_path)
    output = tmp_path / "merged.json"
    receipt = tmp_path / "merged.receipt.json"
    command = [sys.executable, str(SCRIPT), "--plan", str(plan_path)]
    for ranking_path in ranking_paths:
        command.extend(["--ranking", str(ranking_path)])
    for receipt_path in receipt_paths:
        command.extend(["--input-receipt", str(receipt_path)])
    command.extend(["--output", str(output), "--receipt", str(receipt)])
    subprocess.run(command, check=True)
    merged = json.loads(output.read_text())
    assert merged["formula_order"] == ["first", "second"]
    assert merged["tasks"]["task"][0]["formulas"]["second"] == ["b", "a"]
    assert json.loads(receipt.read_text())["status"] == "formula_rankings_frozen_without_query_labels"
