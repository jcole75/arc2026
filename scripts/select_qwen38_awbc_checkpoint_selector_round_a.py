#!/usr/bin/env python3
"""Select at most one AWBC checkpoint per learning-rate family.

This selector consumes only the independent host-side Round-A score report.
It has no model, challenge, or solution access and cannot launch work.  The
quality and executable metrics are compared only after the scorer has frozen
all 52 raw proposal records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


SELECTOR_PLAN_SHA256 = "ab144d16456256d5c3a7a333dab969f6afdb1ca20347005dc2df7fb8de664090"
SCHEMA = "qwen38-opencode-write-tool-awbc-checkpoint-selector-round-a-v1"
BASE_ARM = "base_no_thinking_4k"
CHECKPOINT_RE = re.compile(r"^write_awbc_(lr1e6|lr5e6|lr2e5)_s(4|8|16|32)$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def ranking_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        -int(row["all_demo_pass_count"]),
        -int(row["training_pair_pass_count"]),
        -float(row["official_top1"]),
        -float(row["official_top2"]),
        -int(row["exact_tasks"]),
        -int(row["query_hits"]),
        -int(row["native_write_valid_count"]),
        int(row["completion_tokens"]),
        int(row["checkpoint"]),
    )


def family(row: dict[str, Any]) -> str:
    match = CHECKPOINT_RE.fullmatch(str(row["arm_id"]))
    if match is None:
        raise ValueError(f"invalid checkpoint arm ID: {row.get('arm_id')}")
    return match.group(1)


def eligible(candidate: dict[str, Any], base: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if int(candidate["native_write_valid_count"]) < int(base["native_write_valid_count"]):
        failures.append("native_write_valid_count_below_base")
    if int(candidate["all_demo_pass_count"]) < 1:
        failures.append("no_all_demo_pass")
    if float(candidate["truncation_rate"]) > float(base["truncation_rate"]):
        failures.append("truncation_rate_above_base")
    if float(candidate["malformed_tool_rate"]) > float(base["malformed_tool_rate"]):
        failures.append("malformed_tool_rate_above_base")
    if int(candidate["request_errors"]) != 0:
        failures.append("transport_error")
    if int(candidate["protocol_failures"]) != 0:
        failures.append("protocol_failure")
    if int(candidate["label_safety_violations"]) != 0:
        failures.append("label_safety_violation")
    return not failures, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-report", type=Path, required=True)
    parser.add_argument("--selector-plan", type=Path, required=True)
    parser.add_argument("--expected-selector-plan-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite selector output: {args.output}")
    if args.expected_selector_plan_sha256 != SELECTOR_PLAN_SHA256:
        raise SystemExit("unexpected selector-plan hash argument")
    if sha256_file(args.selector_plan) != SELECTOR_PLAN_SHA256:
        raise SystemExit("selector plan hash mismatch")
    report = load_object(args.score_report)
    if (
        report.get("status") != "complete"
        or report.get("protocol") != "qwen38-native-write-proposal-round-a-host-score-v1"
    ):
        raise SystemExit("score report is not a complete Round-A report")
    boundary = report.get("label_boundary") or {}
    if boundary.get("raw_generation_records_frozen_before_solution_open") is not True:
        raise SystemExit("raw-generation label boundary is not proven")
    if boundary.get("solutions_used_by_generation_or_adaptation") is not False:
        raise SystemExit("solution label-safety receipt failed")

    plan = load_object(args.selector_plan)
    expected_ids = [BASE_ARM]
    for rate in ("lr1e6", "lr5e6", "lr2e5"):
        expected_ids.extend(f"write_awbc_{rate}_s{step}" for step in (4, 8, 16, 32))
    arms = report.get("arms") or {}
    if list(report.get("inputs", {}).get("arms") or []) != expected_ids:
        raise SystemExit("score report arm ordering differs from frozen Round-A grid")
    if set(arms) != set(expected_ids):
        raise SystemExit("score report does not contain exactly 13 arms")
    base = dict(arms[BASE_ARM])
    selected: list[dict[str, Any]] = []
    ranked_by_rate: dict[str, list[dict[str, Any]]] = {}
    for rate in ("lr1e6", "lr5e6", "lr2e5"):
        rows: list[dict[str, Any]] = []
        for step in (4, 8, 16, 32):
            arm_id = f"write_awbc_{rate}_s{step}"
            row = dict(arms[arm_id])
            passed, failures = eligible(row, base)
            row["learning_rate_family"] = rate
            row["checkpoint"] = step
            row["eligibility_pass"] = passed
            row["eligibility_failures"] = failures
            rows.append(row)
        rows.sort(key=lambda row: (not row["eligibility_pass"], ranking_key(row)))
        ranked_by_rate[rate] = rows
        eligible_rows = [row for row in rows if row["eligibility_pass"]]
        if eligible_rows:
            winner = dict(min(eligible_rows, key=ranking_key))
            selected.append(winner)

    result = {
        "schema_version": SCHEMA,
        "status": "complete",
        "stage": "round_a",
        "selector_plan_sha256": SELECTOR_PLAN_SHA256,
        "score_report_sha256": sha256_file(args.score_report),
        "task_ids": report["inputs"]["task_ids"],
        "base": base,
        "selected": selected,
        "ranking_by_learning_rate": ranked_by_rate,
        "selection": {
            "maximum_winners": 3,
            "winner_count": len(selected),
            "key": [
                "higher all_demo_pass_count",
                "higher training_pair_pass_count",
                "higher official_top1",
                "higher official_top2",
                "higher exact_tasks",
                "higher query_hits",
                "higher native_write_valid_count",
                "lower completion_tokens",
                "earlier checkpoint",
            ],
        },
        "decision": "REQUIRE_ROUND_B",
        "promotion": False,
        "reason": (
            "Round-A is development-only; every retained LR winner requires three fresh proposal seeds in Round B."
        ),
        "label_safety": plan.get("label_safety", {}),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
