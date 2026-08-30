#!/usr/bin/env python3
"""Audit relay events and compare the matched prefix-compaction dev4 arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


INVALID_LINKAGE_REASONS = {
    "orphan_tool_message",
    "invalid_tool_calls",
    "invalid_tool_call_ids",
    "mismatched_tool_result",
    "duplicate_tool_result",
    "incomplete_tool_round",
    "invalid_messages",
    "invalid_json",
    "missing_messages",
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _events(root: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for path in sorted(root.glob("scratch/**/.sandbox/context_compaction.jsonl")):
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"non-object relay event: {path}:{line_number}")
            value = dict(value)
            value["log"] = str(path.relative_to(root))
            value["line"] = line_number
            events.append(value)
    return events


def _event_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    invalid = [
        {
            "reason": str(event.get("reason")),
            "log": event.get("log"),
            "line": event.get("line"),
        }
        for event in events
        if str(event.get("reason")) in INVALID_LINKAGE_REASONS
    ]
    return {
        "request_events": len(events),
        "compacted_requests": sum(bool(event.get("compacted")) for event in events),
        "below_threshold_requests": sum(
            event.get("reason") == "below_threshold" for event in events
        ),
        "original_message_chars": sum(
            int(event.get("original_message_chars") or 0) for event in events
        ),
        "forwarded_message_chars": sum(
            int(
                event.get("retained_message_chars")
                if event.get("retained_message_chars") is not None
                else event.get("original_message_chars")
                or 0
            )
            for event in events
        ),
        "original_request_bytes": sum(
            int(event.get("original_request_bytes") or 0) for event in events
        ),
        "forwarded_request_bytes": sum(
            int(event.get("forwarded_request_bytes") or 0) for event in events
        ),
        "invalid_linkage_events": invalid,
    }


def _fully_solved(score: dict[str, Any], *, strict: bool, top: int) -> set[str]:
    solved = set()
    for row in score.get("tasks") or []:
        if not isinstance(row, dict):
            continue
        if strict and not row.get("strict_admitted"):
            continue
        if int(row.get(f"top{top}_hits") or 0) == int(row.get("queries") or -1):
            solved.add(str(row.get("task_id")))
    return solved


def _validate_score(score: dict[str, Any], name: str) -> None:
    required = {
        "task_count": 4,
        "query_count": 7,
        "protocol_clean_tasks": 4,
        "successful_forbidden_executions": 0,
    }
    for key, expected in required.items():
        if score.get(key) != expected:
            raise ValueError(
                f"{name} terminal score mismatch {key}: "
                f"{score.get(key)!r} != {expected!r}"
            )
    if not score.get("task_time_complete"):
        raise ValueError(f"{name} task times are incomplete")


def compare(
    control_score: dict[str, Any],
    candidate_score: dict[str, Any],
    control_records: dict[str, Any],
    candidate_records: dict[str, Any],
    control_events: list[dict[str, Any]],
    candidate_events: list[dict[str, Any]],
) -> dict[str, Any]:
    _validate_score(control_score, "control")
    _validate_score(candidate_score, "candidate")
    control_settings = control_records.get("metadata") or {}
    candidate_settings = candidate_records.get("metadata") or {}
    expected_settings = [
        (
            control_settings,
            "control",
            1_000_000_000,
            500_000_000,
        ),
        (candidate_settings, "candidate", 131_072, 65_536),
    ]
    for settings, name, threshold, tail in expected_settings:
        if int(settings.get("context_compaction_threshold_chars") or 0) != threshold:
            raise ValueError(f"{name} threshold drift")
        if int(settings.get("context_compaction_tail_chars") or 0) != tail:
            raise ValueError(f"{name} tail drift")

    control_relay = _event_summary(control_events)
    candidate_relay = _event_summary(candidate_events)
    control_intervention_clean = bool(control_events) and not control_relay["compacted_requests"]
    candidate_intervention_observed = candidate_relay["compacted_requests"] > 0
    linkage_clean = not (
        control_relay["invalid_linkage_events"]
        or candidate_relay["invalid_linkage_events"]
    )

    losses: dict[str, list[str]] = {}
    additions: dict[str, list[str]] = {}
    for strict in (False, True):
        for top in (1, 2):
            key = f"{'strict' if strict else 'official'}_top{top}"
            control_solved = _fully_solved(control_score, strict=strict, top=top)
            candidate_solved = _fully_solved(candidate_score, strict=strict, top=top)
            losses[key] = sorted(control_solved - candidate_solved)
            additions[key] = sorted(candidate_solved - control_solved)
    quality_no_loss = not any(losses.values())
    additive_exact = bool(additions["official_top1"] or additions["official_top2"])

    control_worker = float(control_score["task_time_sum_seconds"])
    candidate_worker = float(candidate_score["task_time_sum_seconds"])
    worker_ratio = candidate_worker / control_worker if control_worker else None
    control_chars = int(control_relay["forwarded_message_chars"])
    candidate_chars = int(candidate_relay["forwarded_message_chars"])
    message_char_ratio = candidate_chars / control_chars if control_chars else None
    speed_gate = bool(
        (worker_ratio is not None and worker_ratio <= 0.80)
        or (message_char_ratio is not None and message_char_ratio <= 0.80)
    )
    intervention_gate = (
        control_intervention_clean
        and candidate_intervention_observed
        and linkage_clean
    )
    promote = quality_no_loss and (speed_gate or additive_exact) and intervention_gate

    quality_keys = (
        "official_top1_points",
        "official_top2_points",
        "strict_top1_points",
        "strict_top2_points",
        "fully_solved_tasks_top1",
        "fully_solved_tasks_top2",
        "strict_fully_solved_tasks_top1",
        "strict_fully_solved_tasks_top2",
        "query_top1",
        "query_top2",
        "error_queries",
        "task_time_sum_seconds",
        "task_time_median_seconds",
        "orchestrator_wall_seconds",
    )
    return {
        "protocol": "qwen38-prefix-compaction-dev4-paired-comparison-v1",
        "status": "promote_to_label_free_confirm15" if promote else "do_not_promote",
        "panel_role": "biased_systems_development_gate_not_score_estimate",
        "control": {key: control_score.get(key) for key in quality_keys}
        | {"relay": control_relay},
        "candidate": {key: candidate_score.get(key) for key in quality_keys}
        | {"relay": candidate_relay},
        "paired": {
            "fully_solved_losses": losses,
            "fully_solved_additions": additions,
            "task_worker_seconds_ratio": worker_ratio,
            "forwarded_message_chars_ratio": message_char_ratio,
        },
        "gates": {
            "quality_no_loss": quality_no_loss,
            "additive_exact_task": additive_exact,
            "speed_gate_20_percent": speed_gate,
            "control_relay_events_present": bool(control_events),
            "control_zero_compactions": control_intervention_clean,
            "candidate_compaction_observed": candidate_intervention_observed,
            "tool_linkage_clean": linkage_clean,
            "protocol_and_sandbox_clean": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-score", type=Path, required=True)
    parser.add_argument("--candidate-score", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        _load(args.control_score),
        _load(args.candidate_score),
        _load(args.control_root / "final.records.json"),
        _load(args.candidate_root / "final.records.json"),
        _events(args.control_root),
        _events(args.candidate_root),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
