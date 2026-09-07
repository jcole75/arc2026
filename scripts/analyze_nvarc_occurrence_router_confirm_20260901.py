#!/usr/bin/env python3
"""Select an NVARC attempt-2 occurrence gate on dev and confirm it once."""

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

from src.modules.nvarc_opencode_ensemble import (  # noqa: E402
    grid_key,
    is_placeholder_grid,
    load_nvarc_occurrence_counts,
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_root(root: Path, marker: str) -> None:
    if not (root / marker).is_file() or not (root / "SHA256SUMS").is_file():
        raise FileNotFoundError(f"unsealed source: {root}")


def evaluate(
    submission: dict[str, Any],
    counts: dict[str, dict[tuple[tuple[int, ...], ...], int]],
    solutions: dict[str, Any],
    threshold: int,
) -> dict[str, Any]:
    task_rows: list[dict[str, Any]] = []
    vacated_slots: list[str] = []
    wrong_slots_vacated: list[str] = []
    correct_slots_vacated: list[str] = []
    original_points = 0.0
    retained_points = 0.0
    for task_id, predictions in submission.items():
        targets = solutions[task_id]
        original_hits: list[bool] = []
        retained_hits: list[bool] = []
        for query_index, (prediction, target) in enumerate(
            zip(predictions, targets, strict=True)
        ):
            attempt1 = prediction.get("attempt_1")
            attempt2 = prediction.get("attempt_2")
            original_hit = target in (attempt1, attempt2)
            key = grid_key(attempt2)
            occurrence = counts.get(f"{task_id}_{query_index}", {}).get(key, 0)
            eligible = (
                key is not None
                and not is_placeholder_grid(attempt2)
                and occurrence <= threshold
            )
            retained_hit = attempt1 == target or (not eligible and attempt2 == target)
            slot_key = f"{task_id}_{query_index}:attempt_2"
            if eligible:
                vacated_slots.append(slot_key)
                (correct_slots_vacated if attempt2 == target else wrong_slots_vacated).append(
                    slot_key
                )
            original_hits.append(original_hit)
            retained_hits.append(retained_hit)
        original_task_points = sum(original_hits) / len(original_hits)
        retained_task_points = sum(retained_hits) / len(retained_hits)
        original_points += original_task_points
        retained_points += retained_task_points
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": len(targets),
                "original_points": original_task_points,
                "retained_points": retained_task_points,
            }
        )
    return {
        "threshold": threshold,
        "task_count": len(task_rows),
        "query_count": sum(row["query_count"] for row in task_rows),
        "original_official_points": original_points,
        "retained_official_points": retained_points,
        "official_points_lost": original_points - retained_points,
        "vacated_slot_count": len(vacated_slots),
        "wrong_slots_vacated": len(wrong_slots_vacated),
        "correct_slots_vacated": len(correct_slots_vacated),
        "vacated_slots": vacated_slots,
        "wrong_slot_keys": wrong_slots_vacated,
        "correct_slot_keys": correct_slots_vacated,
        "tasks": task_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-root", type=Path, required=True)
    parser.add_argument("--confirm-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_root(args.dev_root, "QUALITY_EVIDENCE_COMPLETE")
    validate_root(args.confirm_root, "COMPLETE")
    solutions = load(args.solutions)
    dev_submission = load(args.dev_root / "submission.json")
    dev_counts = load_nvarc_occurrence_counts(args.dev_root / "inference_outputs")
    confirm_submission = load(args.confirm_root / "submission.json")
    confirm_counts = load_nvarc_occurrence_counts(args.confirm_root / "inference_outputs")

    dev_candidates = [
        evaluate(dev_submission, dev_counts, solutions, value) for value in range(17)
    ]
    eligible = [row for row in dev_candidates if row["official_points_lost"] == 0]
    if not eligible:
        raise RuntimeError("no zero-loss dev occurrence policy")
    selected = max(
        eligible,
        key=lambda row: (row["wrong_slots_vacated"], -row["threshold"]),
    )
    confirm = evaluate(
        confirm_submission,
        confirm_counts,
        solutions,
        int(selected["threshold"]),
    )
    report = {
        "schema_version": "nvarc-attempt2-occurrence-router-dev-confirm-v1",
        "status": "complete",
        "policy": {
            "scope": "attempt_2_only",
            "eligibility": "valid non-placeholder candidate with occurrence <= threshold",
            "selection": (
                "maximum wrong slots vacated on hard51-80 subject to zero official "
                "task-macro loss; lower threshold tie-break"
            ),
            "selected_threshold": selected["threshold"],
            "deployment_semantics": (
                "candidate becomes eligible for a secondary solver; original must remain "
                "available unless a separately validated replacement policy promotes it"
            ),
        },
        "dev": {
            "panel": "ARC1.5 hard51-80",
            "selected": selected,
            "all_thresholds": dev_candidates,
        },
        "confirm": {"panel": "ARC1.5 hard81-100", "selected": confirm},
        "decision": {
            "occurrence_gate_confirmed_zero_loss": confirm["official_points_lost"] == 0,
            "confirm_wrong_slots_exposed": confirm["wrong_slots_vacated"],
            "promote_for_secondary_routing": (
                confirm["official_points_lost"] == 0
                and confirm["wrong_slots_vacated"] > 0
            ),
            "does_not_authorize_replacement_without_secondary_evidence": True,
        },
        "label_safety": {
            "features_available_without_query_labels": True,
            "generation_used_query_labels": False,
            "dev_selection_used_labels_after_generation": True,
            "confirmation_scoring_used_labels_after_generation": True,
        },
        "sources": {
            "dev_submission_sha256": sha256(args.dev_root / "submission.json"),
            "dev_sha256sums_sha256": sha256(args.dev_root / "SHA256SUMS"),
            "confirm_submission_sha256": sha256(args.confirm_root / "submission.json"),
            "confirm_sha256sums_sha256": sha256(args.confirm_root / "SHA256SUMS"),
            "solutions_sha256": sha256(args.solutions),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
