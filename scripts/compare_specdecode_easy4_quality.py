#!/usr/bin/env python3
"""Apply the preregistered real-OpenCode quality and wall-time promotion gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _audit_clean(audit: dict[str, Any]) -> bool:
    return bool(
        (audit.get("tool_trace_audit") or {}).get("successful_forbidden_count", 0) == 0
        and (audit.get("workspace_audit") or {}).get("issue_count", 0) == 0
        and (audit.get("runtime_tool_audit") or {}).get("clean")
    )


def compare(
    control: dict[str, Any],
    challenger: dict[str, Any],
    control_audit: dict[str, Any],
    challenger_audit: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    control_points = float(control["official_top2_points"])
    challenger_points = float(challenger["official_top2_points"])
    control_wall = float(control["orchestrator_wall_seconds"])
    challenger_wall = float(challenger["orchestrator_wall_seconds"])
    wall_speedup = control_wall / challenger_wall
    gates = {
        "synthetic_candidate_selected": selection.get("selected") is not None,
        "control_at_least_3_of_4": control_points >= 3.0,
        "challenger_at_least_3_of_4": challenger_points >= 3.0,
        "no_official_regression": challenger_points >= control_points,
        "control_strict_equals_official": float(control["strict_top2_points"]) == control_points,
        "challenger_strict_equals_official": float(challenger["strict_top2_points"]) == challenger_points,
        "control_zero_errors": int(control["error_queries"]) == 0,
        "challenger_zero_errors": int(challenger["error_queries"]) == 0,
        "control_four_protocol_clean_tasks": int(control["protocol_clean_tasks"]) == 4,
        "challenger_four_protocol_clean_tasks": int(challenger["protocol_clean_tasks"]) == 4,
        "control_sandbox_clean": _audit_clean(control_audit),
        "challenger_sandbox_clean": _audit_clean(challenger_audit),
        "wall_speedup_at_least_1_05": wall_speedup >= 1.05,
    }
    return {
        "format_version": 1,
        "promoted": all(gates.values()),
        "selected_candidate": selection.get("selected"),
        "gates": gates,
        "wall_speedup": wall_speedup,
        "control": {
            "official_top2_points": control_points,
            "strict_top2_points": float(control["strict_top2_points"]),
            "error_queries": int(control["error_queries"]),
            "wall_seconds": control_wall,
        },
        "challenger": {
            "official_top2_points": challenger_points,
            "strict_top2_points": float(challenger["strict_top2_points"]),
            "error_queries": int(challenger["error_queries"]),
            "wall_seconds": challenger_wall,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-score", type=Path, required=True)
    parser.add_argument("--challenger-score", type=Path, required=True)
    parser.add_argument("--control-audit", type=Path, required=True)
    parser.add_argument("--challenger-audit", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        json.loads(args.control_score.read_text()),
        json.loads(args.challenger_score.read_text()),
        json.loads(args.control_audit.read_text()),
        json.loads(args.challenger_audit.read_text()),
        json.loads(args.selection.read_text()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
