from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/score_w512_grouped_source_policy.py"
RENDERER = ROOT / "scripts/render_w512_grouped_source_dashboard.py"


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_grouped_source_preserves_primary_and_uses_only_fixed_group(tmp_path: Path) -> None:
    primary, cap, excluded = "a" * 64, "b" * 64, "c" * 64
    bank = {
        "solutions_present": False,
        "selection_used_solution_labels": False,
        "task_ids": ["dev", "confirm"],
        "sources": [
            {"name": "primary"}, {"name": "cap_dev"},
            {"name": "cap_confirm"}, {"name": "excluded"},
        ],
        "tasks": {
            "dev": [{"input": [[0]], "candidates": [
                {"candidate_sha256": primary, "grid": [[1]], "origins": [{"source": "primary"}]},
                {"candidate_sha256": cap, "grid": [[2]], "origins": [{"source": "cap_dev"}]},
                {"candidate_sha256": excluded, "grid": [[3]], "origins": [{"source": "excluded"}]},
            ]}],
            "confirm": [{"input": [[0]], "candidates": [
                {"candidate_sha256": primary, "grid": [[1]], "origins": [{"source": "primary"}]},
                {"candidate_sha256": cap, "grid": [[2]], "origins": [{"source": "cap_confirm"}]},
                {"candidate_sha256": excluded, "grid": [[3]], "origins": [{"source": "excluded"}]},
            ]}],
        },
    }
    split = {"dev_task_ids": ["dev"], "confirm_task_ids": ["confirm"]}
    solutions = {"dev": [[[2]]], "confirm": [[[2]]]}
    for name, payload in (("bank", bank), ("split", split), ("solutions", solutions)):
        write_json(tmp_path / f"{name}.json", payload)
    rankings = {
        "selection_used_solution_labels": False,
        "candidate_bank_sha256": sha256(tmp_path / "bank.json"),
        "task_ids": bank["task_ids"],
        "formula_order": ["fixed"],
        "tasks": {
            task: [{"formulas": {"fixed": [excluded, cap, primary]}}]
            for task in bank["task_ids"]
        },
    }
    write_json(tmp_path / "rankings.json", rankings)
    receipt = {
        "status": "formula_rankings_frozen_without_query_labels",
        "selection_used_solution_labels": False,
        "rankings_sha256": sha256(tmp_path / "rankings.json"),
    }
    write_json(tmp_path / "receipt.json", receipt)
    plan = {
        "ranking_input": {
            "candidate_bank_sha256": sha256(tmp_path / "bank.json"),
            "paired_split_sha256": sha256(tmp_path / "split.json"),
        },
        "selection": {
            "fixed_formula": "fixed", "primary_source": "primary",
            "fixed_source_group": "cap",
        },
        "source_groups": [{"name": "cap", "sources": ["cap_dev", "cap_confirm"]}],
        "scoring": {"solution_sha256": sha256(tmp_path / "solutions.json")},
    }
    write_json(tmp_path / "plan.json", plan)
    output = tmp_path / "score.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--plan", str(tmp_path / "plan.json"),
         "--rankings", str(tmp_path / "rankings.json"), "--receipt", str(tmp_path / "receipt.json"),
         "--candidate-bank", str(tmp_path / "bank.json"), "--split", str(tmp_path / "split.json"),
         "--solutions", str(tmp_path / "solutions.json"), "--output", str(output)],
        check=True,
    )
    result = json.loads(output.read_text())
    assert result["selected"]["full30"]["primary_top1"]["official_points"] == 0
    assert result["selected"]["full30"]["hybrid_top2"]["official_points"] == 2
    assert result["coverage"]["cap"]["queries_with_distinct_candidate"] == 2

    write_json(tmp_path / "promotion.json", {"promoted": True, "checks": {"gain": True}})
    subprocess.run(
        [sys.executable, str(RENDERER), "--score", str(output),
         "--promotion", str(tmp_path / "promotion.json"),
         "--output-json", str(tmp_path / "dashboard.json"),
         "--output-html", str(tmp_path / "dashboard.html")],
        check=True,
    )
    dashboard = json.loads((tmp_path / "dashboard.json").read_text())
    assert dashboard["status"] == "promoted"
    assert dashboard["rows"][-1]["delta_points"] == 2
    assert "Attempt 1 remains the 32K primary" in (tmp_path / "dashboard.html").read_text()
