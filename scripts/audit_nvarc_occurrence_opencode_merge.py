#!/usr/bin/env python3
"""Audit a fixed occurrence-routed OpenCode candidate as NVARC attempt 2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.qwen_drm_ensemble import (  # noqa: E402
    grid_key,
    is_placeholder_grid,
    load_qwen_occurrence_counts,
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_grid(value: Any) -> bool:
    return grid_key(value) is not None


def task_ids_from_panel(panel: dict[str, Any], panel_name: str) -> list[str]:
    values = panel.get(f"{panel_name}_task_ids")
    if not isinstance(values, list) or not values:
        raise ValueError(f"panel has no {panel_name}_task_ids")
    task_ids = [str(value) for value in values]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("panel task IDs are not unique")
    return task_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvarc-root", type=Path, required=True)
    parser.add_argument("--opencode-root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--panel-name", choices=("dev", "confirm"), required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=2)
    parser.add_argument(
        "--opencode-candidate",
        choices=("attempt_1", "attempt_2"),
        default="attempt_1",
    )
    parser.add_argument("--include-hard-holes", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:  # noqa: PLR0912
    args = parse_args()
    if args.threshold < 0:
        raise ValueError("threshold must be nonnegative")
    if not (args.nvarc_root / "COMPLETE").is_file():
        raise FileNotFoundError("NVARC source is not complete")
    if not (args.nvarc_root / "SHA256SUMS").is_file():
        raise FileNotFoundError("NVARC source has no checksum manifest")
    if not (args.opencode_root / "final.records.json").is_file():
        raise FileNotFoundError("OpenCode source has no frozen records")

    panel = load(args.panel)
    task_ids = task_ids_from_panel(panel, args.panel_name)
    solutions = load(args.solutions)
    nvarc = load(args.nvarc_root / "submission.json")
    opencode = load(args.opencode_root / "submission.json")
    counts = load_qwen_occurrence_counts(args.nvarc_root / "inference_outputs")
    records_payload = load(args.opencode_root / "final.records.json")
    records = records_payload.get("records") or []
    metadata = records_payload.get("metadata") or {}
    settings = (metadata.get("resume_manifest") or {}).get("settings") or {}
    protocol_failures = []
    if settings.get("prompt_only_test_inputs") is not True:
        protocol_failures.append("prompt-only contract missing")
    if settings.get("opencode_sandbox") is not True:
        protocol_failures.append("sandbox contract missing")
    if settings.get("sandbox_network_mode") != "isolated":
        protocol_failures.append("isolated-network contract missing")
    if {str(row["task_id"]) for row in records} != set(task_ids):
        protocol_failures.append("record task coverage mismatch")

    baseline_points = routed_points = 0.0
    baseline_exact = routed_exact = 0
    baseline_hits_total = routed_hits_total = 0
    replaced_slots: list[str] = []
    gained_slots: list[str] = []
    lost_slots: list[str] = []
    task_rows = []
    for task_id in task_ids:
        baseline_rows = nvarc[task_id]
        opencode_rows = opencode[task_id]
        target_rows = solutions[task_id]
        if not (len(baseline_rows) == len(opencode_rows) == len(target_rows)):
            raise ValueError(f"{task_id}: query-count mismatch")
        baseline_hits = []
        routed_hits = []
        query_rows = []
        for query_index, (baseline, candidate_row, target) in enumerate(
            zip(baseline_rows, opencode_rows, target_rows, strict=True)
        ):
            attempt1 = baseline.get("attempt_1")
            attempt2 = baseline.get("attempt_2")
            replacement = candidate_row.get(args.opencode_candidate)
            key = grid_key(attempt2)
            occurrence = counts.get(f"{task_id}_{query_index}", {}).get(key, 0)
            hard_hole = not valid_grid(attempt2) or is_placeholder_grid(attempt2)
            soft_hole = (
                valid_grid(attempt2)
                and not is_placeholder_grid(attempt2)
                and occurrence <= args.threshold
            )
            eligible = soft_hole or (args.include_hard_holes and hard_hole)
            routed_attempt2 = replacement if eligible and valid_grid(replacement) else attempt2
            baseline_hit = target in (attempt1, attempt2)
            routed_hit = target in (attempt1, routed_attempt2)
            slot_key = f"{task_id}_{query_index}:attempt_2"
            if routed_attempt2 != attempt2:
                replaced_slots.append(slot_key)
            if routed_hit and not baseline_hit:
                gained_slots.append(slot_key)
            if baseline_hit and not routed_hit:
                lost_slots.append(slot_key)
            baseline_hits.append(baseline_hit)
            routed_hits.append(routed_hit)
            query_rows.append(
                {
                    "query_index": query_index,
                    "attempt_2_occurrences": occurrence,
                    "soft_hole": soft_hole,
                    "hard_hole": hard_hole,
                    "eligible": eligible,
                    "replacement_valid": valid_grid(replacement),
                    "replaced": routed_attempt2 != attempt2,
                    "baseline_hit": baseline_hit,
                    "routed_hit": routed_hit,
                }
            )
        baseline_task_points = sum(baseline_hits) / len(baseline_hits)
        routed_task_points = sum(routed_hits) / len(routed_hits)
        baseline_points += baseline_task_points
        routed_points += routed_task_points
        baseline_exact += int(all(baseline_hits))
        routed_exact += int(all(routed_hits))
        baseline_hits_total += sum(baseline_hits)
        routed_hits_total += sum(routed_hits)
        task_rows.append(
            {
                "task_id": task_id,
                "baseline_points": baseline_task_points,
                "routed_points": routed_task_points,
                "queries": query_rows,
            }
        )

    report = {
        "format_version": 1,
        "protocol": "nvarc-occurrence-opencode-fixed-candidate-merge-audit-v1",
        "status": "passed" if not protocol_failures else "failed",
        "policy": {
            "preserve_attempt_1": True,
            "replace_only_attempt_2": True,
            "maximum_occurrences": args.threshold,
            "opencode_candidate": args.opencode_candidate,
            "include_hard_holes": args.include_hard_holes,
        },
        "task_count": len(task_ids),
        "query_count": sum(len(row["queries"]) for row in task_rows),
        "baseline_official_points": baseline_points,
        "routed_official_points": routed_points,
        "delta_official_points": routed_points - baseline_points,
        "baseline_exact_tasks": baseline_exact,
        "routed_exact_tasks": routed_exact,
        "baseline_query_hits": baseline_hits_total,
        "routed_query_hits": routed_hits_total,
        "replaced_slot_count": len(replaced_slots),
        "gained_slot_keys": gained_slots,
        "lost_slot_keys": lost_slots,
        "zero_loss_positive_gain": bool(
            not protocol_failures and routed_points > baseline_points and not lost_slots
        ),
        "protocol_failures": protocol_failures,
        "label_safety": {
            "generation_used_query_labels": False,
            "routing_uses_only_nvarc_occurrence_and_structural_validity": True,
            "offline_scoring_used_query_labels_after_generation": True,
        },
        "sources": {
            "script_sha256": sha256(Path(__file__).resolve()),
            "panel_sha256": sha256(args.panel),
            "solutions_sha256": sha256(args.solutions),
            "nvarc_submission_sha256": sha256(args.nvarc_root / "submission.json"),
            "nvarc_sha256sums_sha256": sha256(args.nvarc_root / "SHA256SUMS"),
            "opencode_submission_sha256": sha256(args.opencode_root / "submission.json"),
            "opencode_records_sha256": sha256(args.opencode_root / "final.records.json"),
        },
        "tasks": task_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "baseline": baseline_points,
                "routed": routed_points,
                "gains": gained_slots,
                "losses": lost_slots,
                "status": report["status"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
