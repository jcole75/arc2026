from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "finalize_w512_expanded_policy_gate.py"


def write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(points: float, solved: int, hits: int) -> dict[str, float | int]:
    return {
        "official_points": points,
        "fully_solved_tasks": solved,
        "query_hits": hits,
    }


def test_promotes_frozen_policy_that_clears_all_gates(tmp_path: Path) -> None:
    plan = {
        "expected_formula_order": ["selected"],
        "promotion_gate": {
            "minimum_confirm15_hybrid_points": 10.0,
            "minimum_full30_hybrid_points": 19.5,
            "minimum_full30_fully_solved_tasks": 17,
        },
    }
    plan_path = tmp_path / "plan.json"
    rankings_path = tmp_path / "rankings.json"
    write(plan_path, plan)
    write(rankings_path, {"formula_order": ["selected"]})
    receipt_path = tmp_path / "receipt.json"
    write(
        receipt_path,
        {
            "status": "formula_rankings_frozen_without_query_labels",
            "selection_used_solution_labels": False,
            "rankings_sha256": sha(rankings_path),
            "plan_sha256": sha(plan_path),
        },
    )
    score = {
        "rankings_frozen_before_solution_access": True,
        "selected_formula": "selected",
        "formulas": {
            "selected": {
                "dev15": {"hybrid_top2": metric(9.5, 8, 15)},
                "confirm15": {"hybrid_top2": metric(10.0, 8, 16)},
                "full30": {
                    "hybrid_top2": metric(20.0, 17, 33),
                    "primary_top1": metric(15.166666666666666, 13, 24),
                    "candidate_oracle": metric(22.0, 20, 37),
                },
            }
        },
    }
    score_path = tmp_path / "score.json"
    write(score_path, score)
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--plan",
            str(plan_path),
            "--score",
            str(score_path),
            "--rankings",
            str(rankings_path),
            "--receipt",
            str(receipt_path),
            "--output-json",
            str(tmp_path / "result.json"),
            "--output-markdown",
            str(tmp_path / "README.md"),
        ],
        check=True,
    )
    assert json.loads((tmp_path / "result.json").read_text())["promoted"] is True
