#!/usr/bin/env python3
"""Search top-2 sidecar promotion policies over saved Giotto diagnostics."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.cross_validate_sidecar_top1 import _base_task_key, _grid_key, _load_records
from scripts import analyze_giotto_sidecar_reranker as rerank


@dataclass
class PreparedRecord:
    task_key: str
    challenge_id: str
    item_index: int
    weight: float
    correct: list[list[int]]
    grids: list[list[list[int]]]
    grid_keys: list[str]
    source_indices: list[int]
    occurrence_order: np.ndarray
    is_correct: np.ndarray
    occurrence: np.ndarray
    occurrence_rank: np.ndarray
    occurrence_rankpct: np.ndarray
    score: np.ndarray
    score_per_cell_rankpct: np.ndarray
    beam_logprob: np.ndarray
    beam_logprob_rankpct: np.ndarray
    same_shape_top1_sim: np.ndarray
    shape_share: np.ndarray
    topmax: bool


def _prepare_records(records: list[rerank.TaskRows], solutions: dict[str, Any]) -> list[PreparedRecord]:
    out: list[PreparedRecord] = []
    for record in records:
        challenge_id, item_idx = _base_task_key(record.task_key)
        outputs = solutions.get(challenge_id)
        if not isinstance(outputs, list) or item_idx >= len(outputs) or not outputs:
            continue
        candidates = [candidate for candidate in record.all_candidates if candidate.source == "raw"]
        if not candidates:
            continue
        occurrence_order = sorted(
            range(len(candidates)),
            key=lambda idx: (
                candidates[idx].features.get("occurrence_count", 0.0),
                candidates[idx].features.get("score", 0.0),
                candidates[idx].features.get("beam_logprob", 0.0),
                -candidates[idx].first_seen,
            ),
            reverse=True,
        )
        occurrence_rank = np.empty(len(candidates), dtype=np.float32)
        for rank, idx in enumerate(occurrence_order, start=1):
            occurrence_rank[idx] = rank
        grids = [candidate.grid for candidate in candidates]
        out.append(
            PreparedRecord(
                task_key=record.task_key,
                challenge_id=challenge_id,
                item_index=item_idx,
                weight=1.0 / len(outputs),
                correct=record.correct,
                grids=grids,
                grid_keys=[_grid_key(grid) for grid in grids],
                source_indices=[candidate.first_seen for candidate in candidates],
                occurrence_order=np.asarray(occurrence_order, dtype=np.int32),
                is_correct=np.asarray([candidate.grid == record.correct for candidate in candidates], dtype=bool),
                occurrence=np.asarray(
                    [candidate.features.get("occurrence_count", 0.0) for candidate in candidates],
                    dtype=np.float32,
                ),
                occurrence_rank=occurrence_rank,
                occurrence_rankpct=np.asarray(
                    [candidate.features.get("occurrence_count_rankpct", 0.0) for candidate in candidates],
                    dtype=np.float32,
                ),
                score=np.asarray([candidate.features.get("score", 0.0) for candidate in candidates], dtype=np.float32),
                score_per_cell_rankpct=np.asarray(
                    [candidate.features.get("score_per_cell_rankpct", 0.0) for candidate in candidates],
                    dtype=np.float32,
                ),
                beam_logprob=np.asarray(
                    [candidate.features.get("beam_logprob", 0.0) for candidate in candidates],
                    dtype=np.float32,
                ),
                beam_logprob_rankpct=np.asarray(
                    [candidate.features.get("beam_logprob_rankpct", 0.0) for candidate in candidates],
                    dtype=np.float32,
                ),
                same_shape_top1_sim=np.asarray(
                    [candidate.features.get("same_shape_top1_sim", 0.0) for candidate in candidates],
                    dtype=np.float32,
                ),
                shape_share=np.asarray(
                    [candidate.features.get("shape_color_count_share", 0.0) for candidate in candidates],
                    dtype=np.float32,
                ),
                topmax=bool(any(candidate.grid == record.correct for candidate in candidates)),
            )
        )
    return out


def _special_order(record: PreparedRecord, mode: str) -> np.ndarray:
    if mode == "occurrence":
        return record.occurrence_order
    if mode == "score":
        keys = (record.score, record.occurrence, record.beam_logprob, -np.asarray(record.source_indices))
    elif mode == "beam":
        keys = (record.beam_logprob, record.occurrence, record.score, -np.asarray(record.source_indices))
    else:
        keys = (record.occurrence, record.score, record.beam_logprob, -np.asarray(record.source_indices))
    return np.lexsort(tuple(-np.asarray(key) for key in reversed(keys)))


def _score(record: PreparedRecord, weights: dict[str, float]) -> np.ndarray:
    values = np.zeros(len(record.grids), dtype=np.float32)
    values += float(weights.get("occ", 0.0)) * record.occurrence_rankpct
    values += float(weights.get("spc", 0.0)) * record.score_per_cell_rankpct
    values += float(weights.get("beam", 0.0)) * record.beam_logprob_rankpct
    values += float(weights.get("sim", 0.0)) * record.same_shape_top1_sim
    values += float(weights.get("shape", 0.0)) * record.shape_share
    values -= float(weights.get("diverse", 0.0)) * record.same_shape_top1_sim
    return values


def _mask(record: PreparedRecord, policy: dict[str, Any], *, exclude: set[int] | None = None) -> np.ndarray:
    mask = np.ones(len(record.grids), dtype=bool)
    if exclude:
        for idx in exclude:
            if 0 <= idx < len(mask):
                mask[idx] = False
    max_occ_rank = policy.get("max_occ_rank")
    if max_occ_rank is not None:
        mask &= record.occurrence_rank <= float(max_occ_rank)
    mask &= record.occurrence >= float(policy.get("min_occ", 0.0) or 0.0)
    mask &= record.occurrence_rankpct >= float(policy.get("min_occ_pct", 0.0) or 0.0)
    mask &= record.score_per_cell_rankpct >= float(policy.get("min_spc", 0.0) or 0.0)
    mask &= record.beam_logprob_rankpct >= float(policy.get("min_beam", 0.0) or 0.0)
    mask &= record.same_shape_top1_sim >= float(policy.get("min_sim", 0.0) or 0.0)
    mask &= record.same_shape_top1_sim <= float(policy.get("max_sim", 1.0) or 1.0)
    mask &= record.shape_share >= float(policy.get("min_shape_share", 0.0) or 0.0)
    return mask


def _best_index(record: PreparedRecord, policy: dict[str, Any], *, exclude: set[int]) -> int | None:
    mask = _mask(record, policy, exclude=exclude)
    if not bool(mask.any()):
        return None
    scores = _score(record, policy.get("weights") or {})
    scores = scores.copy()
    scores[~mask] = -np.inf
    return int(np.argmax(scores))


def _select(record: PreparedRecord, policy: dict[str, Any]) -> list[int]:
    mode = policy.get("mode", "fixed_slot2")
    if mode == "special":
        return [int(idx) for idx in _special_order(record, str(policy.get("special", "occurrence")))[:2]]

    occurrence_order = [int(idx) for idx in record.occurrence_order]
    if not occurrence_order:
        return []
    if mode == "conditional_weighted_top2":
        if len(occurrence_order) < 2:
            return occurrence_order
        occ1 = float(record.occurrence[occurrence_order[0]])
        occ2 = float(record.occurrence[occurrence_order[1]])
        min_ratio = float(policy.get("min_ratio12", 2.5) or 2.5)
        if occ1 / max(1.0, occ2) <= min_ratio:
            return occurrence_order[:2]
        mode = "weighted_top2"

    if mode == "weighted_top2":
        mask = _mask(record, policy)
        if mask.sum() >= 2:
            scores = _score(record, policy.get("weights") or {}).copy()
            scores[~mask] = -np.inf
            order = [int(idx) for idx in np.argsort(scores)[::-1]]
        else:
            order = occurrence_order
    else:
        first_idx = occurrence_order[0]
        idx = _best_index(record, policy, exclude={first_idx})
        order = [first_idx]
        if idx is not None:
            order.append(idx)
        order.extend(occurrence_order)

    selected: list[int] = []
    seen: set[str] = set()
    for idx in order:
        key = record.grid_keys[idx]
        if key in seen:
            continue
        seen.add(key)
        selected.append(idx)
        if len(selected) >= 2:
            break
    return selected


def _evaluate(
    records: list[PreparedRecord],
    policy: dict[str, Any],
    *,
    compute_pixel: bool = True,
    include_selected: bool = True,
) -> dict[str, Any]:
    top1_points = top2_points = topmax_points = 0.0
    top1_items = top2_items = topmax_items = 0
    pixel1_sum = pixel2_sum = 0.0
    top1_ids: set[str] = set()
    top2_ids: set[str] = set()
    topmax_ids: set[str] = set()
    selected_by_task: dict[str, list[int]] = {}
    for record in records:
        selected = _select(record, policy)
        if include_selected:
            selected_by_task[record.task_key] = selected
        match1 = bool(selected and record.is_correct[selected[0]])
        match2 = bool(match1 or (len(selected) > 1 and record.is_correct[selected[1]]))
        if match1:
            top1_points += record.weight
            top1_items += 1
            top1_ids.add(record.challenge_id)
        if match2:
            top2_points += record.weight
            top2_items += 1
            top2_ids.add(record.challenge_id)
        if record.topmax:
            topmax_points += record.weight
            topmax_items += 1
            topmax_ids.add(record.challenge_id)
        if compute_pixel:
            pred1 = record.grids[selected[0]] if selected else []
            pred2 = record.grids[selected[1]] if len(selected) > 1 else []
            p1 = rerank._pixel_accuracy(pred1, record.correct)
            p2 = max(p1, rerank._pixel_accuracy(pred2, record.correct))
            pixel1_sum += p1
            pixel2_sum += p2
    denom = 120.0
    items = len(records) or 1
    return {
        "name": policy["name"],
        "mode": policy.get("mode"),
        "policy": policy,
        "top1_points": top1_points,
        "top2_points": top2_points,
        "topmax_points": topmax_points,
        "top1_score": top1_points / denom,
        "top2_score": top2_points / denom,
        "topmax_score": topmax_points / denom,
        "top1_ids": len(top1_ids),
        "top2_ids": len(top2_ids),
        "topmax_ids": len(topmax_ids),
        "top1_items": top1_items,
        "top2_items": top2_items,
        "topmax_items": topmax_items,
        "items": len(records),
        "pixel_top1": pixel1_sum / items,
        "pixel_top2": pixel2_sum / items,
        "selected_by_task": selected_by_task,
    }


def _policy_sort_key(row: dict[str, Any]) -> tuple[float, float, float, float, str]:
    return (
        float(row.get("top2_points", 0.0)),
        float(row.get("top1_points", 0.0)),
        float(row.get("pixel_top2", 0.0)),
        float(row.get("topmax_points", 0.0)),
        str(row.get("name", "")),
    )


def _policy_grid() -> list[dict[str, Any]]:
    policies = [
        {"name": "occurrence_first", "mode": "special", "special": "occurrence"},
        {"name": "score_first", "mode": "special", "special": "score"},
        {"name": "beam_first", "mode": "special", "special": "beam"},
    ]
    weights = [
        ("occ", {"occ": 1.0}),
        ("occ_spc01", {"occ": 1.0, "spc": 0.10}),
        ("occ_spc03", {"occ": 1.0, "spc": 0.30}),
        ("occ_beam03", {"occ": 1.0, "beam": 0.30}),
        ("occ_spc03_beam02", {"occ": 1.0, "spc": 0.30, "beam": 0.20}),
        ("spc_occ025", {"spc": 1.0, "occ": 0.25}),
        ("spc_beam_occ", {"spc": 1.0, "beam": 0.25, "occ": 0.25}),
        ("beam_occ", {"beam": 1.0, "occ": 0.35}),
    ]
    max_occ_ranks: list[int | None] = [4, 8, 16, 30, 50, None]
    min_occs = [0, 4, 8, 12]
    min_spcs = [0.0, 0.80, 0.95]
    min_beams = [0.0, 0.90, 0.95]
    for label, weight in weights:
        for max_rank in max_occ_ranks:
            for min_occ in min_occs:
                for min_spc in min_spcs:
                    for min_beam in min_beams:
                        if min_occ == 0 and min_spc == 0.0 and min_beam == 0.0 and max_rank is None:
                            continue
                        suffix = f"{label}_r{max_rank or 'all'}_occ{min_occ}_spc{min_spc:g}_beam{min_beam:g}"
                        policies.append(
                            {
                                "name": f"slot2_{suffix}".replace(".", "p"),
                                "mode": "fixed_slot2",
                                "weights": weight,
                                "max_occ_rank": max_rank,
                                "min_occ": min_occ,
                                "min_spc": min_spc,
                                "min_beam": min_beam,
                            }
                        )
    for label, weight in weights:
        for max_rank in (8, 16, 30, 50, None):
            for min_spc in (0.0, 0.70, 0.90, 0.95):
                policies.append(
                    {
                        "name": f"top2_{label}_r{max_rank or 'all'}_spc{min_spc:g}".replace(".", "p"),
                        "mode": "weighted_top2",
                        "weights": weight,
                        "max_occ_rank": max_rank,
                        "min_spc": min_spc,
                    }
                )
    for label, weight in weights:
        for max_rank in (8, 16, 30, 50, None):
            for min_spc in (0.0, 0.70):
                for ratio in (2.0, 2.5, 3.0):
                    policies.append(
                        {
                            "name": f"condtop2_{label}_r{max_rank or 'all'}_spc{min_spc:g}_ratio{ratio:g}".replace(".", "p"),
                            "mode": "conditional_weighted_top2",
                            "weights": weight,
                            "max_occ_rank": max_rank,
                            "min_spc": min_spc,
                            "min_ratio12": ratio,
                        }
                    )
    return policies


def _fold_for(task_id: str, folds: int) -> int:
    digest = hashlib.md5(task_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def _subset(records: list[PreparedRecord], task_ids: set[str]) -> list[PreparedRecord]:
    return [record for record in records if record.challenge_id in task_ids]


def _cross_validate(records: list[PreparedRecord], policies: list[dict[str, Any]], *, folds: int) -> dict[str, Any]:
    task_ids = sorted({record.challenge_id for record in records})
    total = {"top1": 0.0, "top2": 0.0, "topmax": 0.0, "top1_items": 0, "top2_items": 0, "items": 0}
    pixel_top1_sum = 0.0
    pixel_top2_sum = 0.0
    rows = []
    for fold in range(folds):
        heldout = {task_id for task_id in task_ids if _fold_for(task_id, folds) == fold}
        train = set(task_ids) - heldout
        train_records = _subset(records, train)
        test_records = _subset(records, heldout)
        train_rows = [
            _evaluate(train_records, policy, compute_pixel=False, include_selected=False)
            for policy in policies
        ]
        selected = max(train_rows, key=_policy_sort_key)
        policy = selected["policy"]
        test_row = _evaluate(test_records, policy, compute_pixel=True, include_selected=False)
        total["top1"] += test_row["top1_points"]
        total["top2"] += test_row["top2_points"]
        total["topmax"] += test_row["topmax_points"]
        total["top1_items"] += test_row["top1_items"]
        total["top2_items"] += test_row["top2_items"]
        total["items"] += test_row["items"]
        pixel_top1_sum += test_row["pixel_top1"] * test_row["items"]
        pixel_top2_sum += test_row["pixel_top2"] * test_row["items"]
        rows.append(
            {
                "fold": fold,
                "heldout_challenges": len(heldout),
                "heldout_items": len(test_records),
                "selected_policy": selected["name"],
                "train_top2_points": selected["top2_points"],
                "test_top1_points": test_row["top1_points"],
                "test_top2_points": test_row["top2_points"],
                "test_topmax_points": test_row["topmax_points"],
                "test_top1_items": test_row["top1_items"],
                "test_top2_items": test_row["top2_items"],
            }
        )
    items = max(1, int(total["items"]))
    return {
        "folds": rows,
        "aggregate": {
            "top1_points": total["top1"],
            "top2_points": total["top2"],
            "topmax_points": total["topmax"],
            "top1_score": total["top1"] / 120.0,
            "top2_score": total["top2"] / 120.0,
            "topmax_score": total["topmax"] / 120.0,
            "top1_items": total["top1_items"],
            "top2_items": total["top2_items"],
            "items": total["items"],
            "pixel_top1": pixel_top1_sum / items,
            "pixel_top2": pixel_top2_sum / items,
        },
    }


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in {"selected_by_task", "policy"}}


def _gains_losses(best: dict[str, Any], baseline: dict[str, Any], records: list[PreparedRecord]) -> dict[str, list[str]]:
    by_key = {record.task_key: record for record in records}
    out = {"top2_gains": [], "top2_losses": []}
    for key, record in by_key.items():
        best_sel = best["selected_by_task"].get(key, [])
        base_sel = baseline["selected_by_task"].get(key, [])
        best_hit = any(record.is_correct[idx] for idx in best_sel[:2])
        base_hit = any(record.is_correct[idx] for idx in base_sel[:2])
        if best_hit and not base_hit:
            out["top2_gains"].append(key)
        elif base_hit and not best_hit:
            out["top2_losses"].append(key)
    return out


def _write_summary(output_dir: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Sidecar Top2 ARC2 Eval Search",
        "",
        "Posthoc search over saved raw sidecar candidate pools. No candidates regenerated.",
        "",
        "## Best Full-Set Rows",
        "",
        "| Policy | Top1 pts | Top2 pts | Top-Max pts | Items @2 | Pixel@2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["top_rows"]:
        lines.append(
            f"| {row['name']} | {row['top1_points']:.2f}/120 | {row['top2_points']:.2f}/120 | "
            f"{row['topmax_points']:.2f}/120 | {row['top2_items']}/{row['items']} | {row['pixel_top2']:.4f} |"
        )
    base = payload["baseline"]
    best = payload["top_rows"][0]
    delta = best["top2_points"] - base["top2_points"]
    lines.extend(
        [
            "",
            "## Baseline Comparison",
            "",
            f"Occurrence-first: top2 `{base['top2_points']:.2f}/120`, top-max `{base['topmax_points']:.2f}/120`, pixel@2 `{base['pixel_top2']:.4f}`.",
            f"Best full-set row: top2 `{best['top2_points']:.2f}/120` (`{delta:+.2f}`), pixel@2 `{best['pixel_top2']:.4f}`.",
        ]
    )
    if payload.get("best_vs_baseline"):
        gl = payload["best_vs_baseline"]
        lines.append(
            f"Top2 gains/losses vs occurrence-first: +{len(gl['top2_gains'])}, -{len(gl['top2_losses'])}."
        )
        if gl["top2_gains"]:
            lines.append(f"Gains: {', '.join(f'`{key}`' for key in gl['top2_gains'])}.")
        if gl["top2_losses"]:
            lines.append(f"Losses: {', '.join(f'`{key}`' for key in gl['top2_losses'])}.")
    cv = payload["cross_validation"]["aggregate"]
    if payload["cross_validation"]["folds"]:
        lines.extend(
            [
                "",
                "## 5-Fold Policy-Selection CV",
                "",
                f"OOF aggregate: top1 `{cv['top1_points']:.2f}/120`, top2 `{cv['top2_points']:.2f}/120`, "
                f"top-max `{cv['topmax_points']:.2f}/120`, pixel@2 `{cv['pixel_top2']:.4f}`.",
                "",
                "| Fold | Heldout challenges | Heldout items | Selected policy | Test top2 pts | Test top-max pts |",
                "| ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for row in payload["cross_validation"]["folds"]:
            lines.append(
                f"| {row['fold']} | {row['heldout_challenges']} | {row['heldout_items']} | "
                f"{row['selected_policy']} | {row['test_top2_points']:.2f} | {row['test_topmax_points']:.2f} |"
            )
    else:
        lines.extend(["", "## Policy-Selection CV", "", "Skipped for this run (`--folds 0`)."])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics_dir", type=Path)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5, help="Policy-selection CV folds; use 0 to skip CV.")
    parser.add_argument("--top-rows", type=int, default=30)
    parser.add_argument(
        "--policy-regex",
        default=None,
        help="Optional regex filter for policy names, useful for narrow CV over a selected family.",
    )
    args = parser.parse_args()

    solutions = json.loads(args.solutions.read_text())
    task_rows = _load_records(args.diagnostics_dir, solutions)
    records = _prepare_records(task_rows, solutions)
    policies = _policy_grid()
    if args.policy_regex:
        pattern = re.compile(args.policy_regex)
        policies = [policy for policy in policies if pattern.search(policy["name"])]
        if not policies:
            raise SystemExit(f"No policies matched --policy-regex {args.policy_regex!r}")
    rows = [_evaluate(records, policy, compute_pixel=False, include_selected=False) for policy in policies]
    rows_sorted = sorted(rows, key=_policy_sort_key, reverse=True)
    top_detailed = [
        _evaluate(records, row["policy"], compute_pixel=True, include_selected=(idx == 0))
        for idx, row in enumerate(rows_sorted[: args.top_rows])
    ]
    baseline = _evaluate(
        records,
        next(row for row in rows if row["name"] == "occurrence_first")["policy"],
        compute_pixel=True,
        include_selected=True,
    )
    cv = (
        _cross_validate(records, policies, folds=max(2, args.folds))
        if args.folds > 0
        else {
            "folds": [],
            "aggregate": {
                "top1_points": 0.0,
                "top2_points": 0.0,
                "topmax_points": 0.0,
                "top1_score": 0.0,
                "top2_score": 0.0,
                "topmax_score": 0.0,
                "top1_items": 0,
                "top2_items": 0,
                "items": 0,
                "pixel_top1": 0.0,
                "pixel_top2": 0.0,
            },
        }
    )
    payload = {
        "diagnostics_dir": str(args.diagnostics_dir),
        "solutions": str(args.solutions),
        "items": len(records),
        "policy_count": len(policies),
        "baseline": _strip(baseline),
        "top_rows": [_strip(row) for row in top_detailed],
        "best_vs_baseline": _gains_losses(top_detailed[0], baseline, records),
        "cross_validation": cv,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sidecar_top2_search.json").write_text(json.dumps(payload, indent=2) + "\n")
    _write_summary(args.output_dir, payload)
    print(f"Loaded {len(records)} items; evaluated {len(policies)} policies.")
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
