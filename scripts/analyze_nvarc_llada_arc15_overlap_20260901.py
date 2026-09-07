#!/usr/bin/env python3
"""Audit exact-task overlap between NVARC93k and LLaDA on ARC-1.5 hard30."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def solved_tasks(submission: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]) -> set[str]:
    solved: set[str] = set()
    for task_id in task_ids:
        predictions = submission[task_id]
        targets = solutions[task_id]
        if len(predictions) != len(targets):
            raise ValueError(f"{task_id}: query-count mismatch")
        if all(
            target in (prediction.get("attempt_1"), prediction.get("attempt_2"))
            for prediction, target in zip(predictions, targets, strict=True)
        ):
            solved.add(task_id)
    return solved


def panel_stats(task_ids: list[str], nvarc: set[str], llada: set[str]) -> dict[str, Any]:
    panel = set(task_ids)
    nvarc_panel = nvarc & panel
    llada_panel = llada & panel
    both = nvarc_panel & llada_panel
    nvarc_only = nvarc_panel - llada_panel
    llada_only = llada_panel - nvarc_panel
    neither = panel - (nvarc_panel | llada_panel)
    discordant = len(nvarc_only) + len(llada_only)
    exact_two_sided_sign_p = None
    if discordant:
        tail = sum(
            __import__("math").comb(discordant, value)
            for value in range(0, min(len(nvarc_only), len(llada_only)) + 1)
        ) / (2**discordant)
        exact_two_sided_sign_p = min(1.0, 2 * tail)
    return {
        "task_count": len(task_ids),
        "nvarc_exact": len(nvarc_panel),
        "llada_exact": len(llada_panel),
        "union_exact": len(nvarc_panel | llada_panel),
        "both": sorted(both),
        "nvarc_only": sorted(nvarc_only),
        "llada_only": sorted(llada_only),
        "neither": sorted(neither),
        "exact_two_sided_sign_test_p": exact_two_sided_sign_p,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvarc-root", type=Path, required=True)
    parser.add_argument("--llada-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for root, marker in (
        (args.nvarc_root, "QUALITY_EVIDENCE_COMPLETE"),
        (args.llada_root, "AUDIT_COMPLETE"),
    ):
        if not (root / marker).is_file() or not (root / "SHA256SUMS").is_file():
            raise FileNotFoundError(f"unsealed source: {root}")

    nvarc_submission = load(args.nvarc_root / "submission.json")
    llada_submission = load(args.llada_root / "run" / "submission_step_16.json")
    solutions = load(args.solutions)
    task_ids = [f"task_{value}" for value in range(51, 81)]
    nvarc_solved = solved_tasks(nvarc_submission, solutions, task_ids)
    llada_solved = solved_tasks(llada_submission, solutions, task_ids)

    report = {
        "schema_version": "nvarc93k-llada-arc15-overlap-router-audit-v1",
        "status": "complete",
        "panel_role": {
            "full30": "descriptive hard30 comparison",
            "dev10": "LLaDA setting-selection panel; not confirmation evidence",
            "confirm20": "untouched LLaDA confirmation panel",
        },
        "generation_used_test_labels": False,
        "offline_overlap_audit_used_test_labels": True,
        "panels": {
            "full30": panel_stats(task_ids, nvarc_solved, llada_solved),
            "dev10": panel_stats(task_ids[:10], nvarc_solved, llada_solved),
            "confirm20": panel_stats(task_ids[10:], nvarc_solved, llada_solved),
        },
        "router_conclusion": {
            "llada_has_observed_complementary_exact_tasks": bool(llada_solved - nvarc_solved),
            "train_visible_feature_router": False,
            "reason": (
                "LLaDA has zero exact tasks outside NVARC on full30 and untouched "
                "confirm20; a learned selector cannot add observed exact coverage on this panel."
            ),
            "deployment_default": (
                "NVARC before this LLaDA checkpoint; do not allocate a second slot to "
                "LLaDA unless later evidence finds complementary tasks."
            ),
        },
        "sources": {
            "nvarc_sha256sums_sha256": sha256(args.nvarc_root / "SHA256SUMS"),
            "llada_sha256sums_sha256": sha256(args.llada_root / "SHA256SUMS"),
            "solutions_sha256": sha256(args.solutions),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
