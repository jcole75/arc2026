#!/usr/bin/env python3
"""Cross-validate top-1 sidecar policies over saved Giotto diagnostics."""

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

from scripts import analyze_giotto_sidecar_reranker as rerank


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if out == out and abs(out) != float("inf") else default


def _base_task_key(task_key: str) -> tuple[str, int]:
    head, sep, tail = str(task_key).rpartition("_")
    if sep and tail.isdigit():
        return head, int(tail)
    return str(task_key), 0


def _grid_key(grid: Any) -> str:
    return json.dumps(grid, separators=(",", ":"))


def _features(raw: dict[str, Any]) -> dict[str, float]:
    return {
        "occurrence_count": _finite(raw.get("occurrence_count")),
        "occurrence_count_rankpct": _finite(raw.get("occurrence_rankpct")),
        "source_view_count": _finite(raw.get("source_view_count")),
        "score": _finite(raw.get("score")),
        "selection_score": _finite(raw.get("selection_score")),
        "score_per_cell": _finite(raw.get("score_per_cell")),
        "score_per_cell_rankpct": _finite(raw.get("score_per_cell_rankpct")),
        "beam_logprob": _finite(raw.get("beam_logprob")),
        "beam_logprob_rankpct": _finite(raw.get("beam_logprob_rankpct")),
        "same_shape_top1_sim": _finite(raw.get("same_shape_top1_similarity")),
        "shape_color_count_share": _finite(raw.get("shape_occurrence_fraction")),
        "is_consensus": float(bool(raw.get("is_consensus"))),
        "consensus_agreement": _finite(raw.get("consensus_agreement")),
        "consensus_group_size": _finite(raw.get("consensus_group_size")),
    }


def _load_records(diagnostics_dir: Path, solutions: dict[str, Any]) -> list[rerank.TaskRows]:
    records: list[rerank.TaskRows] = []
    for path in sorted(diagnostics_dir.glob("*.json")):
        payload = json.loads(path.read_text())
        task_key = str(payload.get("task_key") or path.stem)
        base, item_idx = _base_task_key(task_key)
        outputs = solutions.get(base)
        if not isinstance(outputs, list) or item_idx >= len(outputs):
            continue
        correct = outputs[item_idx]
        raw_pool = payload.get("candidate_pool") or payload.get("ranked_candidates") or []
        candidates: list[rerank.CandidateRow] = []
        seen: set[str] = set()
        for first_seen, raw in enumerate(raw_pool):
            if not isinstance(raw, dict) or not rerank._is_grid(raw.get("grid")):
                continue
            key = _grid_key(raw["grid"])
            if key in seen:
                continue
            seen.add(key)
            source = "consensus" if raw.get("is_consensus") else "raw"
            candidates.append(
                rerank.CandidateRow(
                    grid=raw["grid"],
                    source=source,
                    first_seen=first_seen,
                    raw=raw,
                    features=_features(raw),
                    symbolic_rejections=[],
                )
            )
        if candidates:
            records.append(
                rerank.TaskRows(
                    task_key=task_key,
                    correct=correct,
                    task=None,
                    raw_candidates=candidates,
                    all_candidates=candidates,
                )
            )
    return records


def _challenge_points(row: dict[str, Any], solutions: dict[str, Any]) -> dict[str, Any]:
    top1 = set(row.get("top1_solved_keys") or [])
    top2 = set(row.get("top2_solved_keys") or [])
    topmax = set(row.get("topmax_solved_keys") or [])
    points = {"top1": 0.0, "top2": 0.0, "topmax": 0.0}
    solved_ids = {"top1": set(), "top2": set(), "topmax": set()}
    for task_id, outputs in solutions.items():
        if not isinstance(outputs, list) or not outputs:
            continue
        weight = 1.0 / len(outputs)
        for idx in range(len(outputs)):
            key = f"{task_id}_{idx}"
            if key in top1:
                points["top1"] += weight
                solved_ids["top1"].add(task_id)
            if key in top2:
                points["top2"] += weight
                solved_ids["top2"].add(task_id)
            if key in topmax:
                points["topmax"] += weight
                solved_ids["topmax"].add(task_id)
    denom = float(len(solutions) or 1)
    return {
        "top1_points": points["top1"],
        "top2_points": points["top2"],
        "topmax_points": points["topmax"],
        "top1_score": points["top1"] / denom,
        "top2_score": points["top2"] / denom,
        "topmax_score": points["topmax"] / denom,
        "top1_ids": len(solved_ids["top1"]),
        "top2_ids": len(solved_ids["top2"]),
        "topmax_ids": len(solved_ids["topmax"]),
    }


def _policy_rows(records: list[rerank.TaskRows], policies: list[dict[str, Any]], solutions: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for policy in policies:
        row = rerank._evaluate_policy(records, policy, include_ranks=False)
        row.update(_challenge_points(row, solutions))
        rows.append(row)
    return rows


def _sort_key(row: dict[str, Any]) -> tuple[float, float, float, float, str]:
    return (
        float(row.get("top1_points", 0.0)),
        float(row.get("top2_points", 0.0)),
        float(row.get("topmax_points", 0.0)),
        float(row.get("pixel_top1", 0.0)),
        str(row.get("name", "")),
    )


def _fold_for(task_id: str, folds: int) -> int:
    digest = hashlib.md5(task_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def _subset(records: list[rerank.TaskRows], task_ids: set[str], *, in_set: bool) -> list[rerank.TaskRows]:
    out: list[rerank.TaskRows] = []
    for record in records:
        base, _idx = _base_task_key(record.task_key)
        if (base in task_ids) == in_set:
            out.append(record)
    return out


def _restricted_solutions(solutions: dict[str, Any], task_ids: set[str]) -> dict[str, Any]:
    return {task_id: outputs for task_id, outputs in solutions.items() if task_id in task_ids}


def _cross_validate(
    records: list[rerank.TaskRows],
    policies: list[dict[str, Any]],
    solutions: dict[str, Any],
    *,
    folds: int,
) -> dict[str, Any]:
    task_ids = sorted({_base_task_key(record.task_key)[0] for record in records})
    fold_rows: list[dict[str, Any]] = []
    total = {"top1": 0.0, "top2": 0.0, "topmax": 0.0}
    total_ids = {"top1": set(), "top2": set(), "topmax": set()}
    item_counts = {"top1": 0, "top2": 0, "topmax": 0, "items": 0}
    pixel_top1_sum = 0.0
    pixel_top2_sum = 0.0
    for fold in range(folds):
        heldout_ids = {task_id for task_id in task_ids if _fold_for(task_id, folds) == fold}
        train_ids = set(task_ids) - heldout_ids
        train_records = _subset(records, train_ids, in_set=True)
        test_records = _subset(records, heldout_ids, in_set=True)
        train_rows = _policy_rows(train_records, policies, _restricted_solutions(solutions, train_ids))
        selected = max(train_rows, key=_sort_key)
        policy = next(policy for policy in policies if policy["name"] == selected["name"])
        test_row = rerank._evaluate_policy(test_records, policy, include_ranks=False)
        test_row.update(_challenge_points(test_row, _restricted_solutions(solutions, heldout_ids)))
        for key, metric in (("top1", "top1_points"), ("top2", "top2_points"), ("topmax", "topmax_points")):
            total[key] += float(test_row[metric])
        for key, solved_key in (("top1", "top1_solved_keys"), ("top2", "top2_solved_keys"), ("topmax", "topmax_solved_keys")):
            for item_key in test_row.get(solved_key) or []:
                base, _idx = _base_task_key(item_key)
                total_ids[key].add(base)
        item_counts["top1"] += int(test_row["top1_count"])
        item_counts["top2"] += int(test_row["top2_count"])
        item_counts["topmax"] += int(test_row["top_max_count"])
        item_counts["items"] += int(test_row["items"])
        pixel_top1_sum += float(test_row["pixel_top1"]) * int(test_row["items"])
        pixel_top2_sum += float(test_row["pixel_top2"]) * int(test_row["items"])
        fold_rows.append(
            {
                "fold": fold,
                "heldout_challenges": len(heldout_ids),
                "heldout_items": len(test_records),
                "selected_policy": selected["name"],
                "train_top1_points": selected["top1_points"],
                "test_top1_points": test_row["top1_points"],
                "test_top2_points": test_row["top2_points"],
                "test_topmax_points": test_row["topmax_points"],
                "test_top1_items": test_row["top1_count"],
                "test_top2_items": test_row["top2_count"],
            }
        )
    denom = float(len(solutions) or 1)
    items = float(item_counts["items"] or 1)
    return {
        "folds": fold_rows,
        "aggregate": {
            "top1_points": total["top1"],
            "top2_points": total["top2"],
            "topmax_points": total["topmax"],
            "top1_score": total["top1"] / denom,
            "top2_score": total["top2"] / denom,
            "topmax_score": total["topmax"] / denom,
            "top1_ids": len(total_ids["top1"]),
            "top2_ids": len(total_ids["top2"]),
            "topmax_ids": len(total_ids["topmax"]),
            "top1_items": item_counts["top1"],
            "top2_items": item_counts["top2"],
            "topmax_items": item_counts["topmax"],
            "items": item_counts["items"],
            "pixel_top1": pixel_top1_sum / items,
            "pixel_top2": pixel_top2_sum / items,
        },
    }


def _write_summary(output_dir: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Sidecar Top1 ARC2 Eval Cross-Validation",
        "",
        "Posthoc replay over saved raw sidecar candidate pools. No candidates regenerated.",
        "",
        "## Fixed-Policy Replay",
        "",
        "| Policy | Top1 pts | IDs @1 | Top2 pts | IDs @2 | Top-Max pts | IDs @max | Items @1 | Items @2 | Pixel@1 | Pixel@2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["top_rows"]:
        lines.append(
            f"| {row['name']} | {row['top1_points']:.2f}/120 | {row['top1_ids']}/120 | "
            f"{row['top2_points']:.2f}/120 | {row['top2_ids']}/120 | "
            f"{row['topmax_points']:.2f}/120 | {row['topmax_ids']}/120 | "
            f"{row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['pixel_top1']:.4f} | {row['pixel_top2']:.4f} |"
        )
    cv = payload["cross_validation"]["aggregate"]
    lines.extend(
        [
            "",
            "## 5-Fold Policy-Selection CV",
            "",
            f"OOF aggregate: top1 `{cv['top1_points']:.2f}/120`, top2 `{cv['top2_points']:.2f}/120`, "
            f"top-max `{cv['topmax_points']:.2f}/120`; item top1 `{cv['top1_items']}/{cv['items']}`.",
            "",
            "| Fold | Heldout challenges | Heldout items | Selected policy | Test top1 pts | Test top2 pts | Test top-max pts |",
            "| ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for row in payload["cross_validation"]["folds"]:
        lines.append(
            f"| {row['fold']} | {row['heldout_challenges']} | {row['heldout_items']} | "
            f"{row['selected_policy']} | {row['test_top1_points']:.2f} | "
            f"{row['test_top2_points']:.2f} | {row['test_topmax_points']:.2f} |"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics_dir", type=Path)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--top-rows", type=int, default=30)
    parser.add_argument(
        "--all-top1-policies",
        action="store_true",
        help="Evaluate the full top1 policy grid instead of just the previous hard100 winners.",
    )
    args = parser.parse_args()

    solutions = json.loads(args.solutions.read_text())
    records = _load_records(args.diagnostics_dir, solutions)
    if not records:
        raise SystemExit(f"No records loaded from {args.diagnostics_dir}")
    policy_grid = rerank._policy_grid(include_top1=True)
    previous_top1_names = {
        "slot1_guard_score_rank4_ratio2_occ16_spc0p9_d0p4",
        "slot1_guard_distinct_rank4_ratio2_occ16_spc0p9_d0p4",
        "slot1_guard_score_rank4_ratio2_occ2_spc0p9_d0p4",
        "slot1_guard_distinct_rank4_ratio2_occ2_spc0p9_d0p4",
        "slot1_guard_score_rank4_ratio2_occ8_spc0p9_d0p4",
        "slot1_guard_distinct_rank4_ratio2_occ8_spc0p9_d0p4",
        "slot1_guard_score_rank4_ratio2_occ2_spc0p8_d0p2",
        "slot1_guard_score_rank4_ratio2_occ8_spc0p8_d0p2",
        "slot1_guard_score_rank4_ratio2_occ16_spc0p8_d0p2",
    }
    top1_names = {policy["name"] for policy in rerank._top1_policy_grid()} if args.all_top1_policies else set(previous_top1_names)
    top1_names.update(
        {
            "occurrence_first",
            "score_first",
            "beam_first",
            "hybrid_slot2_lowocc_neartop1_weakraw_smallcons_slot1swap",
            "hybrid_slot2_lowocc_neartop1_weakraw_smallcons_slot1guard",
        }
    )
    names_seen: set[str] = set()
    policies: list[dict[str, Any]] = []
    for policy in policy_grid:
        name = policy["name"]
        if name in names_seen:
            continue
        if name in top1_names:
            names_seen.add(name)
            policies.append(policy)

    rows = _policy_rows(records, policies, solutions)
    rows_sorted = sorted(rows, key=_sort_key, reverse=True)
    cv = _cross_validate(records, policies, solutions, folds=max(2, args.folds))
    payload = {
        "diagnostics_dir": str(args.diagnostics_dir),
        "solutions": str(args.solutions),
        "records": len(records),
        "challenge_count": len(solutions),
        "policy_count": len(policies),
        "top_rows": [
            {k: v for k, v in row.items() if k not in {"top1_solved_keys", "top2_solved_keys", "topmax_solved_keys"}}
            for row in rows_sorted[: args.top_rows]
        ],
        "fixed_rows_of_interest": [
            row
            for row in rows_sorted
            if row["name"]
            in {
                "occurrence_first",
                "hybrid_slot2_lowocc_neartop1_weakraw_smallcons_slot1swap",
                "hybrid_slot2_lowocc_neartop1_weakraw_smallcons_slot1guard",
                "slot1_guard_score_rank4_ratio2_occ16_spc0p9_d0p4",
                "slot1_guard_distinct_rank4_ratio2_occ16_spc0p9_d0p4",
            }
        ],
        "cross_validation": cv,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sidecar_top1_arc2_cv.json").write_text(json.dumps(payload, indent=2) + "\n")
    _write_summary(args.output_dir, payload)
    print(f"Loaded {len(records)} sidecar items; evaluated {len(policies)} policies.")
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
