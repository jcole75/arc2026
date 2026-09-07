#!/usr/bin/env python3
"""Select a primary-preserving NVARC/LLaDA merge on dev and confirm it once."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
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


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def valid_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and bool(row) for row in value)
        and len({len(row) for row in value}) == 1
        and all(isinstance(cell, int) and 0 <= cell <= 9 for row in value for cell in row)
    )


def validate_nvarc_root(root: Path, marker: str) -> None:
    if not (root / marker).is_file() or not (root / "SHA256SUMS").is_file():
        raise FileNotFoundError(f"unsealed NVARC source: {root}")


def load_llada(paths: list[Path]) -> tuple[dict[str, Any], dict[str, str]]:
    merged: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for path in paths:
        payload = load(path)
        overlap = sorted(set(merged) & set(payload))
        if overlap:
            raise ValueError(f"duplicate LLaDA tasks in {path}: {overlap}")
        merged.update(payload)
        hashes[str(path)] = sha256(path)
    return merged, hashes


def score(
    *,
    nvarc: dict[str, Any],
    llada: dict[str, Any],
    counts: dict[str, dict[tuple[tuple[int, ...], ...], int]],
    solutions: dict[str, Any],
    threshold: int,
    candidate: str,
    include_hard_holes: bool,
) -> dict[str, Any]:
    task_rows: list[dict[str, Any]] = []
    replaced: list[str] = []
    gained: list[str] = []
    lost: list[str] = []
    baseline_points = merged_points = 0.0
    baseline_exact = merged_exact = 0
    baseline_query_hits = merged_query_hits = 0
    for task_id in sorted(nvarc):
        predictions = nvarc[task_id]
        llada_rows = llada[task_id]
        targets = solutions[task_id]
        if len(predictions) != len(llada_rows) or len(predictions) != len(targets):
            raise ValueError(f"query-count mismatch for {task_id}")
        baseline_hits: list[bool] = []
        merged_hits: list[bool] = []
        for query_index, (prediction, llada_row, target) in enumerate(
            zip(predictions, llada_rows, targets, strict=True)
        ):
            attempt1 = prediction.get("attempt_1")
            attempt2 = prediction.get("attempt_2")
            candidate_grid = llada_row.get(candidate)
            key = grid_key(attempt2)
            occurrence = counts.get(f"{task_id}_{query_index}", {}).get(key, 0)
            hard_hole = not valid_grid(attempt2) or is_placeholder_grid(attempt2)
            soft_hole = key is not None and not is_placeholder_grid(attempt2) and occurrence <= threshold
            eligible = soft_hole or (include_hard_holes and hard_hole)
            replacement = candidate_grid if eligible and valid_grid(candidate_grid) else attempt2
            baseline_hit = target in (attempt1, attempt2)
            merged_hit = target in (attempt1, replacement)
            slot_key = f"{task_id}_{query_index}:attempt_2"
            if replacement != attempt2:
                replaced.append(slot_key)
            if merged_hit and not baseline_hit:
                gained.append(slot_key)
            if baseline_hit and not merged_hit:
                lost.append(slot_key)
            baseline_hits.append(baseline_hit)
            merged_hits.append(merged_hit)
        baseline_task_points = sum(baseline_hits) / len(baseline_hits)
        merged_task_points = sum(merged_hits) / len(merged_hits)
        baseline_points += baseline_task_points
        merged_points += merged_task_points
        baseline_query_hits += sum(baseline_hits)
        merged_query_hits += sum(merged_hits)
        baseline_exact += int(all(baseline_hits))
        merged_exact += int(all(merged_hits))
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": len(targets),
                "baseline_points": baseline_task_points,
                "merged_points": merged_task_points,
            }
        )
    return {
        "candidate": candidate,
        "include_hard_holes": include_hard_holes,
        "threshold": threshold,
        "task_count": len(task_rows),
        "query_count": sum(row["query_count"] for row in task_rows),
        "baseline_official_points": baseline_points,
        "merged_official_points": merged_points,
        "delta_official_points": merged_points - baseline_points,
        "baseline_exact_tasks": baseline_exact,
        "merged_exact_tasks": merged_exact,
        "baseline_query_hits": baseline_query_hits,
        "merged_query_hits": merged_query_hits,
        "replaced_slot_count": len(replaced),
        "gained_slot_keys": gained,
        "lost_slot_keys": lost,
        "protocol_clean": True,
        "tasks": task_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-nvarc-root", type=Path, required=True)
    parser.add_argument("--dev-llada", type=Path, action="append", required=True)
    parser.add_argument("--confirm-nvarc-root", type=Path, required=True)
    parser.add_argument("--confirm-llada", type=Path, action="append", required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=2)
    parser.add_argument("--fixed-candidate", choices=("attempt_1", "attempt_2"))
    parser.add_argument("--candidate-selection-receipt", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.threshold < 0:
        raise ValueError("threshold must be nonnegative")
    if bool(args.fixed_candidate) != bool(args.candidate_selection_receipt):
        raise ValueError(
            "fixed candidate and its selection receipt must be supplied together"
        )

    validate_nvarc_root(args.dev_nvarc_root, "QUALITY_EVIDENCE_COMPLETE")
    validate_nvarc_root(args.confirm_nvarc_root, "COMPLETE")
    solutions = load(args.solutions)
    dev_nvarc = load(args.dev_nvarc_root / "submission.json")
    confirm_nvarc = load(args.confirm_nvarc_root / "submission.json")
    dev_llada, dev_llada_hashes = load_llada(args.dev_llada)
    confirm_llada, confirm_llada_hashes = load_llada(args.confirm_llada)
    if set(dev_nvarc) != set(dev_llada):
        raise ValueError("dev NVARC/LLaDA task sets differ")
    if set(confirm_nvarc) != set(confirm_llada):
        raise ValueError("confirm NVARC/LLaDA task sets differ")
    dev_counts = load_nvarc_occurrence_counts(args.dev_nvarc_root / "inference_outputs")
    confirm_counts = load_nvarc_occurrence_counts(
        args.confirm_nvarc_root / "inference_outputs"
    )

    dev_candidates = [
        score(
            nvarc=dev_nvarc,
            llada=dev_llada,
            counts=dev_counts,
            solutions=solutions,
            threshold=args.threshold,
            candidate=candidate,
            include_hard_holes=include_hard_holes,
        )
        for include_hard_holes in (False, True)
        for candidate in ("attempt_1", "attempt_2")
    ]
    zero_loss = [
        row
        for row in dev_candidates
        if not row["lost_slot_keys"]
        and (args.fixed_candidate is None or row["candidate"] == args.fixed_candidate)
    ]
    selected = max(
        zero_loss,
        key=lambda row: (
            row["delta_official_points"],
            row["merged_exact_tasks"],
            row["merged_query_hits"],
            -row["replaced_slot_count"],
            row["candidate"] == "attempt_1",
            not row["include_hard_holes"],
        ),
    )
    confirm = score(
        nvarc=confirm_nvarc,
        llada=confirm_llada,
        counts=confirm_counts,
        solutions=solutions,
        threshold=args.threshold,
        candidate=str(selected["candidate"]),
        include_hard_holes=bool(selected["include_hard_holes"]),
    )
    promoted = (
        (selected["delta_official_points"] > 0 or args.fixed_candidate is not None)
        and not selected["lost_slot_keys"]
        and confirm["delta_official_points"] > 0
        and not confirm["lost_slot_keys"]
    )
    report = {
        "schema_version": "nvarc-occurrence-llada-dev-confirm-v1",
        "status": "complete",
        "policy_selection": {
            "panel": "ARC1.5 hard51-80",
            "fixed_occurrence_threshold": args.threshold,
            "rule": (
                "use the externally preselected LLaDA candidate when supplied, then choose "
                "hard-hole inclusion by maximum dev official gain subject to zero lost "
                "primary hits; apply once to confirmation"
            ),
            "candidate_preselected_externally": args.fixed_candidate is not None,
            "selected": selected,
            "all_candidates": dev_candidates,
        },
        "confirmation": {"panel": "ARC1.5 hard81-100", "result": confirm},
        "decision": {
            "promote_primary_preserving_merge": promoted,
            "requires_actual_l4_runtime_gate": True,
            "preserve_attempt_1_always": True,
            "replace_only_attempt_2": True,
        },
        "label_safety": {
            "generation_used_query_labels": False,
            "routing_features_available_without_query_labels": True,
            "dev_selection_used_solutions_after_generation": True,
            "confirmation_scoring_used_solutions_after_generation": True,
        },
        "sources": {
            "analysis_script_sha256": sha256(Path(__file__).resolve()),
            "solutions_sha256": sha256(args.solutions),
            "dev_nvarc_submission_sha256": sha256(args.dev_nvarc_root / "submission.json"),
            "dev_nvarc_sha256sums_sha256": sha256(args.dev_nvarc_root / "SHA256SUMS"),
            "dev_llada_submission_sha256s": dev_llada_hashes,
            "confirm_nvarc_submission_sha256": sha256(
                args.confirm_nvarc_root / "submission.json"
            ),
            "confirm_nvarc_sha256sums_sha256": sha256(
                args.confirm_nvarc_root / "SHA256SUMS"
            ),
            "confirm_llada_submission_sha256s": confirm_llada_hashes,
            "candidate_selection_receipt_sha256": (
                sha256(args.candidate_selection_receipt)
                if args.candidate_selection_receipt is not None
                else None
            ),
        },
    }
    args.output_dir.mkdir(parents=True)
    report_path = args.output_dir / "report.json"
    atomic_json(report_path, report)
    provenance_dir = args.output_dir / "provenance"
    provenance_dir.mkdir()
    provenance_script = provenance_dir / Path(__file__).name
    shutil.copy2(Path(__file__).resolve(), provenance_script)
    manifest_paths = [report_path, provenance_script]
    (args.output_dir / "SHA256SUMS").write_text(
        "".join(
            f"{sha256(path)}  {path.relative_to(args.output_dir)}\n"
            for path in manifest_paths
        )
    )
    (args.output_dir / "AUDIT_COMPLETE").write_text(
        f"{sha256(args.output_dir / 'SHA256SUMS')}  SHA256SUMS\n"
    )
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
