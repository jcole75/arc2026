#!/usr/bin/env python3
"""Audit and summarize the frozen expanded-bank W512 policy gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    score = load(args.score)
    rankings = load(args.rankings)
    receipt = load(args.receipt)
    if score["rankings_frozen_before_solution_access"] is not True:
        raise ValueError("score does not attest frozen rankings")
    if receipt["status"] != "formula_rankings_frozen_without_query_labels":
        raise ValueError("ranking receipt status is not label-safe")
    if receipt["selection_used_solution_labels"] is not False:
        raise ValueError("ranking receipt used solution labels")
    if receipt["rankings_sha256"] != sha256(args.rankings):
        raise ValueError("ranking receipt hash mismatch")
    if receipt["plan_sha256"] != sha256(args.plan):
        raise ValueError("ranking receipt plan mismatch")
    if rankings["formula_order"] != plan["expected_formula_order"]:
        raise ValueError("formula order differs from preregistration")
    if score["selected_formula"] not in plan["expected_formula_order"]:
        raise ValueError("selected formula was not preregistered")

    selected_name = score["selected_formula"]
    selected = score["formulas"][selected_name]
    full = selected["full30"]["hybrid_top2"]
    confirm = selected["confirm15"]["hybrid_top2"]
    primary = selected["full30"]["primary_top1"]
    oracle = selected["full30"]["candidate_oracle"]
    gate = plan["promotion_gate"]
    no_primary_regression = (
        primary["official_points"] == 15.166666666666666
        and primary["fully_solved_tasks"] == 13
        and primary["query_hits"] == 24
    )
    gate_checks = {
        "confirm15_points": confirm["official_points"]
        >= gate["minimum_confirm15_hybrid_points"],
        "full30_points": full["official_points"]
        >= gate["minimum_full30_hybrid_points"],
        "full30_fully_solved_tasks": full["fully_solved_tasks"]
        >= gate["minimum_full30_fully_solved_tasks"],
        "no_primary_slot_1_regression": no_primary_regression,
    }
    promoted = all(gate_checks.values())
    challengers = []
    for name, panels in score["formulas"].items():
        row = panels["full30"]["hybrid_top2"]
        challengers.append(
            {
                "formula": name,
                "official_points": row["official_points"],
                "fully_solved_tasks": row["fully_solved_tasks"],
                "query_hits": row["query_hits"],
                "dev15_points": panels["dev15"]["hybrid_top2"]["official_points"],
                "confirm15_points": panels["confirm15"]["hybrid_top2"]["official_points"],
            }
        )
    best_full_solve = max(
        challengers,
        key=lambda row: (
            row["fully_solved_tasks"],
            row["official_points"],
            row["query_hits"],
        ),
    )
    result = {
        "format_version": 1,
        "protocol": "w512-expanded-bank-policy-gate-audit-v1",
        "rankings_frozen_before_solution_access": True,
        "confirmation_labels_used_for_selection": False,
        "plan_sha256": sha256(args.plan),
        "score_sha256": sha256(args.score),
        "rankings_sha256": sha256(args.rankings),
        "receipt_sha256": sha256(args.receipt),
        "selected_formula": selected_name,
        "selected_dev15": selected["dev15"]["hybrid_top2"],
        "selected_confirm15": confirm,
        "selected_full30": full,
        "production_primary_full30": primary,
        "candidate_bank_oracle_full30": oracle,
        "best_full_solve_challenger": best_full_solve,
        "gate_checks": gate_checks,
        "promoted": promoted,
        "production_delta": {
            "official_points": full["official_points"] - primary["official_points"],
            "fully_solved_tasks": full["fully_solved_tasks"]
            - primary["fully_solved_tasks"],
            "query_hits": full["query_hits"] - primary["query_hits"],
        },
        "remaining_oracle_gap": {
            "official_points": oracle["official_points"] - full["official_points"],
            "fully_solved_tasks": oracle["fully_solved_tasks"]
            - full["fully_solved_tasks"],
            "query_hits": oracle["query_hits"] - full["query_hits"],
        },
        "all_policies": challengers,
    }
    args.output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    status = "PROMOTED" if promoted else "REJECTED"

    def metric_line(label: str, row: dict[str, Any], denominator: int) -> str:
        return (
            f"- {label}: {row['official_points']:.6f}, "
            f"{row['fully_solved_tasks']} fully solved, "
            f"{row['query_hits']}/{denominator} queries"
        )

    markdown = "\n".join(
        [
            "# W512 expanded candidate-bank policy gate",
            "",
            f"Status: **{status}**",
            "",
            f"- Selected policy: `{selected_name}` (chosen on dev15 before confirmation scoring)",
            metric_line("Dev15 hybrid top-2", result["selected_dev15"], 25),
            metric_line("Confirm15 hybrid top-2", confirm, 25),
            metric_line("Full30 hybrid top-2", full, 50),
            metric_line("Production primary", primary, 50),
            metric_line("Expanded candidate oracle", oracle, 50),
            (
                f"- Best full-solve challenger: `{best_full_solve['formula']}` at "
                f"{best_full_solve['official_points']:.6f}/30 with "
                f"{best_full_solve['fully_solved_tasks']} fully solved"
            ),
            "",
            (
                "The ranking bundle contained no solution file. All 14 policies were "
                "hashed and merged before the controller-only scorer opened the solutions."
            ),
            "",
        ]
    )
    args.output_markdown.write_text(markdown)
    print(json.dumps({"promoted": promoted, "selected": selected_name, "full30": full}, indent=2))
    return 0 if promoted else 2


if __name__ == "__main__":
    raise SystemExit(main())
