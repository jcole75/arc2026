#!/usr/bin/env python3
"""Audit a selected LLaDA checkpoint merge against an exact NVARC93k run.

This is an offline, label-aware scorer.  The merge is constructed before
solutions are loaded.  ``hard-missing`` uses the same label-free NVARC
classifier as the conservative notebook.  ``fixed-second`` preserves NVARC
attempt 1 and places LLaDA attempt 1 in attempt 2 for every selected query.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "modules"))

from qwen_drm_ensemble import classify_qwen_slots, load_qwen_occurrence_counts  # noqa: E402

from build_llada_eligible_slots_from_nvarc import build_eligible_slots  # noqa: E402
from run_architects_llada_kaggle_parallel import merge_submission  # noqa: E402


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def score(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[Any]],
    task_ids: list[str],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for task_id in task_ids:
        predicted = submission[task_id]
        truth = solutions[task_id]
        if len(predicted) != len(truth):
            raise ValueError(f"{task_id}: query-count mismatch")
        first = [row.get("attempt_1") == target for row, target in zip(predicted, truth, strict=True)]
        second = [
            hit or row.get("attempt_2") == target
            for row, target, hit in zip(predicted, truth, first, strict=True)
        ]
        rows.append(
            {
                "task_id": task_id,
                "query_count": len(truth),
                "query_hits_top1": sum(first),
                "query_hits_top2": sum(second),
                "top1_points": sum(first) / len(first),
                "top2_points": sum(second) / len(second),
                "exact_top1": all(first),
                "exact_top2": all(second),
            }
        )
    return {
        "official_top1_points": sum(row["top1_points"] for row in rows),
        "official_top2_points": sum(row["top2_points"] for row in rows),
        "official_task_macro_top1": sum(row["top1_points"] for row in rows) / len(rows),
        "official_task_macro_top2": sum(row["top2_points"] for row in rows) / len(rows),
        "exact_top1_task_ids": [row["task_id"] for row in rows if row["exact_top1"]],
        "exact_top2_task_ids": [row["task_id"] for row in rows if row["exact_top2"]],
        "query_hits_top1": sum(row["query_hits_top1"] for row in rows),
        "query_hits_top2": sum(row["query_hits_top2"] for row in rows),
        "query_count": sum(row["query_count"] for row in rows),
        "tasks": rows,
    }


def changed_slots(
    before: dict[str, list[dict[str, Any]]],
    after: dict[str, list[dict[str, Any]]],
    eligible: dict[str, list[dict[str, bool]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    changes: list[dict[str, Any]] = []
    forbidden: list[dict[str, Any]] = []
    for task_id in sorted(before):
        for query_index, (old, new) in enumerate(zip(before[task_id], after[task_id], strict=True)):
            for attempt in ("attempt_1", "attempt_2"):
                if old.get(attempt) == new.get(attempt):
                    continue
                row = {"task_id": task_id, "query_index": query_index, "attempt": attempt}
                changes.append(row)
                if not eligible[task_id][query_index][attempt]:
                    forbidden.append(row)
    return changes, forbidden


def merge_fixed_second(
    primary: dict[str, list[dict[str, Any]]],
    llada: dict[str, list[dict[str, Any]]],
    task_ids: list[str],
    *,
    llada_attempt: str,
) -> dict[str, list[dict[str, Any]]]:
    if llada_attempt not in {"attempt_1", "attempt_2"}:
        raise ValueError(f"invalid LLaDA attempt: {llada_attempt}")
    return {
        task_id: [
            {
                "attempt_1": primary_row["attempt_1"],
                "attempt_2": llada_row[llada_attempt],
            }
            for primary_row, llada_row in zip(
                primary[task_id], llada[task_id], strict=True
            )
        ]
        for task_id in task_ids
    }


def canonical_default_missing_keys(
    summary: dict[str, Any],
    submission: dict[str, list[dict[str, Any]]],
    challenges: dict[str, Any],
    task_ids: list[str],
) -> list[str] | None:
    """Return deployable missing keys iff the notebook emitted its exact [[0]] defaults."""
    expected = {
        f"{task_id}_{query_index}"
        for task_id in task_ids
        for query_index in range(len(challenges[task_id]["test"]))
    }
    decoded = set(summary.get("decoded_result_keys") or [])
    raw_selected = summary.get("result_keys")
    # The independently sealed time-boxed source merger predates ``result_keys``.
    # It binds the same selected set as ``decoded_result_keys`` and records the
    # complement explicitly.  Accept that exact terminal schema only; do not
    # silently treat a missing field from any other source as decoded coverage.
    if raw_selected is None:
        unresolved = set(summary.get("unresolved_result_keys") or [])
        timeboxed_schema = (
            summary.get("status") == "complete_timeboxed_submission"
            and summary.get("run_valid") is True
            and summary.get("complete_decode_coverage") is False
            and summary.get("query_count") == len(expected)
            and unresolved == expected - decoded
            and not decoded.intersection(unresolved)
        )
        if not timeboxed_schema:
            return None
        selected = decoded
    else:
        selected = set(raw_selected or [])
    if decoded != selected or not decoded <= expected:
        return None
    missing = sorted(expected - decoded)
    if not missing:
        return None
    for key in missing:
        task_id, query_index_text = key.rsplit("_", 1)
        try:
            row = submission[task_id][int(query_index_text)]
        except (KeyError, IndexError, TypeError, ValueError):
            return None
        if row != {"attempt_1": [[0]], "attempt_2": [[0]]}:
            return None
    return missing


def validate_nvarc_run(
    summary: dict[str, Any],
    challenges: dict[str, Any],
    task_ids: list[str],
    *,
    submission: dict[str, list[dict[str, Any]]] | None = None,
    allow_canonical_default_missing: bool = False,
) -> list[str]:
    expected = sorted(
        f"{task_id}_{query_index}"
        for task_id in task_ids
        for query_index in range(len(challenges[task_id]["test"]))
    )
    failures: list[str] = []
    default_missing = (
        canonical_default_missing_keys(summary, submission, challenges, task_ids)
        if allow_canonical_default_missing and submission is not None
        else None
    )
    if summary.get("run_valid") is not True and default_missing is None:
        failures.append("summary.run_valid is not true")
    if summary.get("runtime_errors"):
        failures.append("summary contains runtime errors")
    if sorted(summary.get("expected_result_keys") or []) != expected:
        failures.append("expected result-key binding mismatch")
    if sorted(summary.get("decoded_result_keys") or []) != expected and default_missing is None:
        failures.append("decoded result-key coverage mismatch")
    if sorted(summary.get("result_keys") or []) != expected and default_missing is None:
        failures.append("selected result-key coverage mismatch")
    return failures


def seal_archive(root: Path) -> None:
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    sums = "".join(f"{sha256(path)}  {path.relative_to(root)}\n" for path in files)
    (root / "SHA256SUMS").write_text(sums, encoding="utf-8")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=root, check=True)
    (root / "AUDIT_COMPLETE").write_text(
        json.dumps({"sha256sums_sha256": sha256(root / "SHA256SUMS"), "status": "audited"}, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(0o444)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvarc-run", type=Path, required=True)
    parser.add_argument("--llada-archive", type=Path, required=True)
    parser.add_argument(
        "--llada-run-subdir",
        type=Path,
        default=Path("run"),
        help="Relative immutable archive directory containing submission_step_N.json.",
    )
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument(
        "--llada-step",
        type=int,
        default=16,
        help="Frozen LLaDA checkpoint whose submission is merged and scored.",
    )
    parser.add_argument(
        "--merge-policy",
        choices=("hard-missing", "fixed-second", "fixed-second-llada2"),
        default="hard-missing",
    )
    parser.add_argument(
        "--allow-canonical-default-missing",
        action="store_true",
        help=(
            "Accept missing decoded keys only when the exact notebook submission contains "
            "its canonical [[0]] placeholders and no runtime errors."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:  # noqa: PLR0912,PLR0915
    args = parse_args()
    task_ids = [value.strip() for value in args.task_ids.split(",") if value.strip()]
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("task ids must be nonempty and unique")
    if args.llada_step < 0:
        raise ValueError("LLaDA step must be nonnegative")
    if args.llada_run_subdir.is_absolute() or ".." in args.llada_run_subdir.parts:
        raise ValueError("LLaDA run subdir must be a safe relative path")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    source_marker = args.nvarc_run / "COMPLETE"
    if args.allow_canonical_default_missing:
        canonical_marker = args.nvarc_run / "CANONICAL_DEFAULT_DEPLOYABLE"
        source_audit_marker = args.nvarc_run / "SOURCE_AUDIT.json"
        if canonical_marker.is_file():
            source_marker = canonical_marker
        elif source_audit_marker.is_file() and source_marker.is_file():
            source_marker = source_audit_marker
        else:
            raise FileNotFoundError(
                "canonical-default NVARC source lacks a terminal source-audit marker"
            )
    for marker in (source_marker, args.llada_archive / "AUDIT_COMPLETE"):
        if not marker.is_file():
            raise FileNotFoundError(marker)
    subprocess.run(
        ["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=args.llada_archive, check=True
    )

    challenges_all = load(args.challenges)
    if any(task_id not in challenges_all for task_id in task_ids):
        raise ValueError("task panel is not contained in challenges")
    challenges = {task_id: challenges_all[task_id] for task_id in task_ids}
    for task_id, task in challenges.items():
        if any(set(row) != {"input"} for row in task.get("test") or []):
            raise ValueError(f"{task_id}: challenge contains a test label")

    nvarc_summary = load(args.nvarc_run / "summary.json")
    primary_all = load(args.nvarc_run / "submission.json")
    nvarc_validation_failures = validate_nvarc_run(
        nvarc_summary,
        challenges,
        task_ids,
        submission=primary_all,
        allow_canonical_default_missing=args.allow_canonical_default_missing,
    )
    if nvarc_validation_failures:
        raise RuntimeError(f"invalid NVARC source run: {nvarc_validation_failures}")

    default_missing_keys = canonical_default_missing_keys(
        nvarc_summary, primary_all, challenges, task_ids
    )
    llada_submission_path = (
        args.llada_archive
        / args.llada_run_subdir
        / f"submission_step_{args.llada_step}.json"
    )
    llada_all = load(llada_submission_path)
    primary = {task_id: primary_all[task_id] for task_id in task_ids}
    llada = {task_id: llada_all[task_id] for task_id in task_ids}
    counts = load_qwen_occurrence_counts(args.nvarc_run / "inference_outputs")
    slots = classify_qwen_slots(
        primary,
        challenges,
        occurrence_counts=counts,
        min_occurrences_attempt_1=1,
        min_occurrences_attempt_2=1,
    )
    if args.merge_policy == "hard-missing":
        eligible = build_eligible_slots({"slots": slots}, challenges)
    else:
        eligible = {
            task_id: [
                {"attempt_1": False, "attempt_2": True}
                for _ in challenges[task_id]["test"]
            ]
            for task_id in task_ids
        }
    # The fixed policy and every label-free eligibility decision are complete
    # before the scorer reads solutions below.
    if args.merge_policy == "hard-missing":
        merged = merge_submission(primary, llada, eligible)
    elif args.merge_policy == "fixed-second":
        merged = merge_fixed_second(
            primary, llada, task_ids, llada_attempt="attempt_1"
        )
    else:
        merged = merge_fixed_second(
            primary, llada, task_ids, llada_attempt="attempt_2"
        )
    changes, forbidden_changes = changed_slots(primary, merged, eligible)
    if forbidden_changes:
        raise ValueError(f"merge changed ineligible primary slots: {forbidden_changes}")

    solutions_all = load(args.solutions)
    solutions = {task_id: solutions_all[task_id] for task_id in task_ids}
    baseline_score = score(primary, solutions, task_ids)
    merged_score = score(merged, solutions, task_ids)
    llada_score = score(llada, solutions, task_ids)
    gained: list[str] = []
    lost: list[str] = []
    slot_rows: list[dict[str, Any]] = []
    for task_id in task_ids:
        for query_index, target in enumerate(solutions[task_id]):
            before = primary[task_id][query_index]
            after = merged[task_id][query_index]
            before_hit = target in (before.get("attempt_1"), before.get("attempt_2"))
            after_hit = target in (after.get("attempt_1"), after.get("attempt_2"))
            key = f"{task_id}_{query_index}"
            if after_hit and not before_hit:
                gained.append(key)
            if before_hit and not after_hit:
                lost.append(key)
            slot_rows.append(
                {
                    "query_key": key,
                    "eligible": eligible[task_id][query_index],
                    "nvarc_reasons": {
                        attempt: slots[task_id][query_index][attempt]["reason"]
                        for attempt in ("attempt_1", "attempt_2")
                    },
                    "baseline_hit": before_hit,
                    "merged_hit": after_hit,
                }
            )

    args.output_dir.mkdir(parents=True)
    atomic_json(args.output_dir / "nvarc_primary.json", primary)
    atomic_json(args.output_dir / f"llada_step{args.llada_step}.json", llada)
    atomic_json(args.output_dir / "slot_report.json", {"slots": slots})
    atomic_json(args.output_dir / "eligible_slots.json", eligible)
    atomic_json(args.output_dir / "merged_submission.json", merged)
    shutil.copy2(args.nvarc_run / "summary.json", args.output_dir / "nvarc_summary.json")
    report = {
        "protocol": f"nvarc93k-{args.merge_policy}-plus-llada-step{args.llada_step}-v1",
        "merge_policy": args.merge_policy,
        "llada_step": args.llada_step,
        "llada_run_subdir": str(args.llada_run_subdir),
        "panel_role": "development-only matched NVARC/LLaDA complementarity gate",
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": sum(len(solutions[task_id]) for task_id in task_ids),
        "generation_used_test_labels": False,
        "eligibility_used_test_labels": False,
        "offline_scorer_used_test_labels": True,
        "nvarc_occurrence_sidecar_count": len(counts),
        "nvarc_source_run_valid": nvarc_summary.get("run_valid") is True,
        "nvarc_canonical_default_missing_keys": default_missing_keys or [],
        "nvarc_canonical_default_missing_accepted": bool(
            args.allow_canonical_default_missing and default_missing_keys
        ),
        "eligible_attempt_1_count": sum(
            row["attempt_1"] for task_rows in eligible.values() for row in task_rows
        ),
        "eligible_attempt_2_count": sum(
            row["attempt_2"] for task_rows in eligible.values() for row in task_rows
        ),
        "changed_slots": changes,
        "forbidden_changes": forbidden_changes,
        "baseline": baseline_score,
        "raw_llada": llada_score,
        "merged": merged_score,
        "delta_official_top2_points": (
            merged_score["official_top2_points"] - baseline_score["official_top2_points"]
        ),
        "gained_query_keys": gained,
        "lost_query_keys": lost,
        "slot_rows": slot_rows,
        "promotion_gate": {
            "approved": bool(
                not lost
                and merged_score["official_top2_points"] > baseline_score["official_top2_points"]
            ),
            "requires_positive_delta": True,
            "requires_zero_lost_queries": True,
            "requires_zero_ineligible_changes": True,
            "requires_no_nvarc_runtime_errors": True,
            "accepts_exact_notebook_default_placeholders": bool(
                args.allow_canonical_default_missing
            ),
        },
        "sources": {
            "nvarc_submission_sha256": sha256(args.nvarc_run / "submission.json"),
            "nvarc_summary_sha256": sha256(args.nvarc_run / "summary.json"),
            "llada_submission_sha256": sha256(llada_submission_path),
            "llada_archive_sha256sums_sha256": sha256(args.llada_archive / "SHA256SUMS"),
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
        },
    }
    atomic_json(args.output_dir / "report.json", report)
    seal_archive(args.output_dir)
    print(json.dumps(report["promotion_gate"], sort_keys=True))
    print(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
