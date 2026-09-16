#!/usr/bin/env python3
"""Audit Qwen3-4B NVARC plus the matched four-L4 OpenCode predictions.

This is a host-only comparison.  It reads the separate evaluation solutions
file only after the prediction artifacts are frozen, never changes a
prediction, and keeps submission-schema coverage separate from execution
records.  The L4 diagnostic archive contains placeholder rows for queries
that never acquired a solver record; those rows are unavailable here even if
the placeholder happens to be a valid-looking ARC grid.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any


PANEL_SHA256 = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
EXPECTED_TASKS = 15
EXPECTED_QUERIES = 23


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_archive_member(archive_path: Path, member_name: str) -> Any:
    wanted = member_name.lstrip("./")
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile() and member.name.lstrip("./") == wanted:
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"cannot read archive member {member_name}")
                return json.load(stream)
    raise FileNotFoundError(f"{member_name} not found in {archive_path}")


def archive_member_sha256(archive_path: Path, member_name: str) -> str:
    wanted = member_name.lstrip("./")
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile() and member.name.lstrip("./") == wanted:
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"cannot read archive member {member_name}")
                return hashlib.sha256(stream.read()).hexdigest()
    raise FileNotFoundError(f"{member_name} not found in {archive_path}")


def present(value: Any) -> Any | None:
    return value if value not in (None, []) else None


def task_key(task_id: str, index: int) -> str:
    return f"{task_id}_{index}"


def score_policy(
    panel: Mapping[str, Any],
    solutions: Mapping[str, Any],
    slots: Callable[[str, int], tuple[Any | None, Any | None]],
) -> dict[str, Any]:
    task_rows: list[dict[str, Any]] = []
    top1_points = top2_points = 0.0
    query_top1 = query_top2 = available = 0
    for task_id, task in panel.items():
        targets = solutions[task_id]
        hits1 = hits2 = 0
        query_rows: list[dict[str, Any]] = []
        for index, target in enumerate(targets):
            first, second = slots(task_id, index)
            hit1 = first is not None and first == target
            hit2 = hit1 or (second is not None and second == target)
            has_candidate = first is not None or second is not None
            hits1 += int(hit1)
            hits2 += int(hit2)
            query_top1 += int(hit1)
            query_top2 += int(hit2)
            available += int(has_candidate)
            query_rows.append(
                {
                    "test_index": index,
                    "available": has_candidate,
                    "top1": hit1,
                    "top2": hit2,
                }
            )
        query_count = len(targets)
        top1_points += hits1 / query_count
        top2_points += hits2 / query_count
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": query_count,
                "top1_hits": hits1,
                "top2_hits": hits2,
                "top1_points": hits1 / query_count,
                "top2_points": hits2 / query_count,
                "fully_solved_top1": hits1 == query_count,
                "fully_solved_top2": hits2 == query_count,
                "queries": query_rows,
            }
        )
    return {
        "official_top1_points": top1_points,
        "official_top2_points": top2_points,
        "official_top1_rate": top1_points / len(panel),
        "official_top2_rate": top2_points / len(panel),
        "query_top1_hits": query_top1,
        "query_top2_hits": query_top2,
        "available_candidate_queries": available,
        "fully_solved_tasks_top1": sum(row["fully_solved_top1"] for row in task_rows),
        "fully_solved_tasks_top2": sum(row["fully_solved_top2"] for row in task_rows),
        "exact_top1_task_ids": [row["task_id"] for row in task_rows if row["fully_solved_top1"]],
        "exact_top2_task_ids": [row["task_id"] for row in task_rows if row["fully_solved_top2"]],
        "task_rows": task_rows,
    }


def hit_sets(
    panel: Mapping[str, Any],
    solutions: Mapping[str, Any],
    nvarc_slots: Callable[[str, int], tuple[Any | None, Any | None]],
    l4_slots: Callable[[str, int], tuple[Any | None, Any | None]],
) -> dict[str, Any]:
    nvarc_top2: set[tuple[str, int]] = set()
    nvarc_attempt1: set[tuple[str, int]] = set()
    l4_attempt1: set[tuple[str, int]] = set()
    for task_id, task in panel.items():
        for index, target in enumerate(solutions[task_id]):
            n1, n2 = nvarc_slots(task_id, index)
            l1, _ = l4_slots(task_id, index)
            if n1 is not None and n1 == target:
                nvarc_attempt1.add((task_id, index))
            if (n1 is not None and n1 == target) or (n2 is not None and n2 == target):
                nvarc_top2.add((task_id, index))
            if l1 is not None and l1 == target:
                l4_attempt1.add((task_id, index))

    def exact_tasks(hits: set[tuple[str, int]]) -> set[str]:
        return {
            task_id
            for task_id, task in panel.items()
            if all((task_id, index) in hits for index in range(len(task["test"])))
        }

    nvarc_tasks = exact_tasks(nvarc_top2)
    l4_tasks = exact_tasks(l4_attempt1)
    return {
        "nvarc_attempt1_query_hits": len(nvarc_attempt1),
        "nvarc_top2_query_hits": len(nvarc_top2),
        "l4_actual_attempt1_query_hits": len(l4_attempt1),
        "nvarc_top2_and_l4_query_overlap": len(nvarc_top2 & l4_attempt1),
        "nvarc_top2_or_l4_query_union_upper_bound": len(nvarc_top2 | l4_attempt1),
        "nvarc_top2_exact_task_ids": sorted(nvarc_tasks),
        "l4_actual_attempt1_exact_task_ids": sorted(l4_tasks),
        "exact_task_overlap": sorted(nvarc_tasks & l4_tasks),
        "exact_task_union_upper_bound": sorted(nvarc_tasks | l4_tasks),
        "interpretation": (
            "The union counts are descriptive upper bounds over all frozen candidates. "
            "They are not a per-query selection policy and were not used to choose slots."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--nvarc-submission", type=Path, required=True)
    parser.add_argument("--nvarc-host-score", type=Path, required=True)
    parser.add_argument("--nvarc-run-root", type=Path, required=True)
    parser.add_argument("--l4-archive", type=Path, required=True)
    parser.add_argument("--l4-final-receipt", type=Path, required=True)
    parser.add_argument("--l4-host-score", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")

    panel = load(args.panel)
    nvarc = load(args.nvarc_submission)
    solutions = load(args.solutions)
    nvarc_host = load(args.nvarc_host_score)
    l4_host = load(args.l4_host_score)
    l4_panel = load_archive_member(args.l4_archive, "public_challenges.json")
    l4_submission = load_archive_member(args.l4_archive, "public_random15/submission.json")
    l4_records = load_archive_member(args.l4_archive, "public_random15/records.json").get("records") or []
    l4_receipt = load(args.l4_final_receipt)

    panel_hash = sha256(args.panel)
    assert panel_hash == PANEL_SHA256, panel_hash
    assert panel == l4_panel, "NVARC and L4 panel JSON differs"
    assert len(panel) == EXPECTED_TASKS
    assert sum(len(task["test"]) for task in panel.values()) == EXPECTED_QUERIES
    assert list(panel) == list(l4_host["panel"]["task_ids"])

    rank_summaries = []
    for rank in ("rank0", "rank1"):
        path = args.nvarc_run_root / rank / "summary.json"
        rank_summaries.append((path, load(path)))
    result_keys = {str(key) for _, summary in rank_summaries for key in summary["result_keys"]}
    fallback_keys = {str(key) for _, summary in rank_summaries for key in summary["fallback_result_keys"]}
    nvarc_actual_keys = result_keys - fallback_keys
    nvarc_nonempty_keys = {
        task_key(task_id, index)
        for task_id, rows in nvarc.items()
        for index, row in enumerate(rows)
        if present(row.get("attempt_1")) is not None or present(row.get("attempt_2")) is not None
    }
    assert nvarc_nonempty_keys == nvarc_actual_keys

    l4_records_by_key: dict[str, dict[str, Any]] = {}
    for record in l4_records:
        key = task_key(str(record["task_id"]), int(record["test_index"]))
        assert key not in l4_records_by_key
        assert record.get("error") is None
        assert record.get("training_ok_final") is True
        assert record.get("submission_candidate_available") is True
        assert record.get("attempt_1_source") == "final_code"
        assert present(record.get("attempt_1")) is not None
        l4_records_by_key[key] = record
    assert len(l4_records_by_key) == 7
    for task_id, rows in l4_submission.items():
        for index, row in enumerate(rows):
            record = l4_records_by_key.get(task_key(task_id, index))
            if record is not None:
                assert row.get("attempt_1") == record.get("attempt_1")

    def nvarc_slot(task_id: str, index: int, name: str) -> Any | None:
        key = task_key(task_id, index)
        if key not in nvarc_actual_keys:
            return None
        return present(nvarc[task_id][index].get(name))

    def l4_slot(task_id: str, index: int) -> Any | None:
        record = l4_records_by_key.get(task_key(task_id, index))
        return present(record.get("attempt_1")) if record else None

    nvarc1 = lambda task_id, index: (nvarc_slot(task_id, index, "attempt_1"), None)
    nvarc2 = lambda task_id, index: (
        nvarc_slot(task_id, index, "attempt_1"),
        nvarc_slot(task_id, index, "attempt_2"),
    )
    l4 = lambda task_id, index: (l4_slot(task_id, index), None)
    fixed = lambda task_id, index: (
        nvarc_slot(task_id, index, "attempt_1"),
        l4_slot(task_id, index),
    )
    alternate = lambda task_id, index: (
        nvarc_slot(task_id, index, "attempt_1"),
        l4_slot(task_id, index) or nvarc_slot(task_id, index, "attempt_2"),
    )

    def fill_only(task_id: str, index: int) -> tuple[Any | None, Any | None]:
        first = nvarc_slot(task_id, index, "attempt_1")
        second = nvarc_slot(task_id, index, "attempt_2")
        challenger = l4_slot(task_id, index)
        if first is None:
            first = challenger
        elif second is None:
            second = challenger
        return first, second

    scores = {
        "nvarc_attempt1": score_policy(panel, solutions, nvarc1),
        "nvarc_top2": score_policy(panel, solutions, nvarc2),
        "l4_attempt1_actual": score_policy(panel, solutions, l4),
        "fixed_nvarc1_l4_1": score_policy(panel, solutions, fixed),
        "alternate_nvarc1_l4_1_fallback_nvarc2": score_policy(panel, solutions, alternate),
        "fill_only_preserve_nvarc": score_policy(panel, solutions, fill_only),
    }

    nvarc_timing = nvarc_host.get("run", {})
    l4_timing = l4_host.get("timing", {})
    report = {
        "schema": "opencode-l4-nvarc-complementarity-audit-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Same frozen random15 public-evaluation panel; labels read only by the host scorer "
            "after prediction freeze; no label-based routing or candidate selection."
        ),
        "panel": {
            "task_count": len(panel),
            "query_count": sum(len(task["test"]) for task in panel.values()),
            "challenge_sha256": panel_hash,
            "nvarc_panel_path": str(args.panel),
            "l4_panel_member": "public_challenges.json",
            "nvarc_l4_panel_content_equal": True,
            "historical_untouched_claim": False,
        },
        "nvarc": {
            "model": "Qwen3-4B NVARC step93000",
            "topology": nvarc_timing.get("gpu_topology", "2x Vast L4; one process per GPU"),
            "global_wall_seconds": nvarc_timing.get("global_wall_seconds"),
            "global_budget_seconds": nvarc_timing.get("global_budget_seconds"),
            "coverage": {
                "submission_task_rows": len(nvarc),
                "actual_result_queries": len(nvarc_actual_keys),
                "actual_result_tasks": len({key.rsplit("_", 1)[0] for key in nvarc_actual_keys}),
                "missing_query_keys": sorted(set(
                    task_key(task_id, index)
                    for task_id, task in panel.items()
                    for index in range(len(task["test"]))
                ) - nvarc_actual_keys),
            },
            "partial_submission": str(args.nvarc_submission),
            "partial_submission_sha256": sha256(args.nvarc_submission),
            "host_score": str(args.nvarc_host_score),
            "host_score_sha256": sha256(args.nvarc_host_score),
            "result_keys_sha256_inputs": [str(path) for path, _ in rank_summaries],
            "label_safety": nvarc_host.get("label_handling"),
        },
        "l4": {
            "run_id": l4_receipt.get("run_id"),
            "model_id": l4_receipt.get("model_id"),
            "topology": "4x Kaggle NVIDIA L4",
            "startup_inclusive_wall_seconds": l4_timing.get("startup_inclusive_elapsed_seconds"),
            "public_phase_outcome": l4_host.get("run_outcome", {}).get("public_phase_outcome_class"),
            "artifact_archive": str(args.l4_archive),
            "artifact_archive_sha256": sha256(args.l4_archive),
            "final_receipt": str(args.l4_final_receipt),
            "final_receipt_sha256": sha256(args.l4_final_receipt),
            "submission_member_sha256": archive_member_sha256(
                args.l4_archive, "public_random15/submission.json"
            ),
            "records_member_sha256": archive_member_sha256(args.l4_archive, "public_random15/records.json"),
            "host_score": str(args.l4_host_score),
            "host_score_sha256": sha256(args.l4_host_score),
            "submission_schema": {
                "task_rows": len(l4_submission),
                "query_rows": sum(len(rows) for rows in l4_submission.values()),
            },
            "execution_records": {
                "task_count": len({str(row["task_id"]) for row in l4_records}),
                "query_count": len(l4_records),
                "task_ids": sorted({str(row["task_id"]) for row in l4_records}),
                "record_source": "public_random15/records.json; final_code, training_verified, no error",
            },
            "label_safety": {
                "query_labels_read": l4_receipt.get("query_labels_read"),
                "solver_query_labels_available": l4_receipt.get("solver_query_labels_available"),
                "host_scoring_performed": l4_receipt.get("host_scoring_performed"),
            },
        },
        "scoring": {
            "rule": "Each task contributes the fraction of its test queries hit; top2 is the union of the two fixed candidate slots; full 15-task denominator.",
            "solutions_path": str(args.solutions),
            "solutions_sha256": sha256(args.solutions),
            "query_labels_sent_to_solver": False,
            "policies": scores,
        },
        "solve_overlap": hit_sets(panel, solutions, nvarc2, l4),
        "interpretation": {
            "fixed_pair_delta_vs_nvarc_top2": scores["fixed_nvarc1_l4_1"]["official_top2_points"]
            - scores["nvarc_top2"]["official_top2_points"],
            "fixed_pair_is_deployable_policy": True,
            "fill_only_uses_provenance_distinguished_missing_slots": True,
            "descriptive_union_is_not_selection_policy": True,
            "full_competition_gain_claim": False,
            "caveats": [
                "The NVARC and L4 runs have different hardware, concurrency, model, and timing scopes.",
                "The L4 run is budget-censored and has only 7 execution records for 23 query slots; its 15-row submission is not full execution coverage.",
                "The panel is historically exposed and is not an independent confirmation panel.",
                "The fixed-pair result is a partial same-panel complementarity comparison, not a complete deployment score or combined solves-per-hour result.",
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "fixed_top2": scores["fixed_nvarc1_l4_1"]["official_top2_points"],
        "nvarc_top2": scores["nvarc_top2"]["official_top2_points"],
        "delta": report["interpretation"]["fixed_pair_delta_vs_nvarc_top2"],
        "l4_execution_queries": len(l4_records),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
