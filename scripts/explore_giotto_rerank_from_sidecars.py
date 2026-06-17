#!/usr/bin/env python3
"""Fast targeted reranking sweeps over cached Giotto sidecar rows."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_giotto_sidecar_reranker import (  # noqa: E402
    CandidateRow,
    TaskRows,
    _grid_key,
    _pixel_accuracy,
)


def _load_records(path: Path) -> list[TaskRows]:
    with path.open("rb") as f:
        payload = pickle.load(f)
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise SystemExit(f"No records found in cache: {path}")
    return records


def _feature(candidate: CandidateRow, name: str) -> float:
    return float(candidate.features.get(name, 0.0) or 0.0)


def _fast_key(candidate: CandidateRow) -> str:
    key = candidate.raw.get("__fast_grid_key")
    if not isinstance(key, str):
        key = _grid_key(candidate.grid)
        candidate.raw["__fast_grid_key"] = key
    return key


def _score(candidate: CandidateRow, weights: dict[str, float]) -> float:
    return sum(float(weight) * _feature(candidate, feature) for feature, weight in weights.items())


def _allowed(candidate: CandidateRow, mask: dict[str, Any], *, pool: str) -> bool:
    if pool == "raw" and candidate.source != "raw":
        return False
    if pool == "consensus_only" and not bool(candidate.raw.get("is_consensus")):
        return False
    if mask.get("symbolic_ok") and candidate.symbolic_rejections:
        return False
    any_gte = mask.get("any_gte") or []
    if any_gte:
        passes_any = False
        for clause in any_gte:
            if not isinstance(clause, dict):
                continue
            if all(_feature(candidate, feature) >= float(threshold) for feature, threshold in clause.items()):
                passes_any = True
                break
        if not passes_any:
            return False
    for feature, threshold in mask.get("gte", {}).items():
        if _feature(candidate, feature) < float(threshold):
            return False
    for feature, threshold in mask.get("lte", {}).items():
        if _feature(candidate, feature) > float(threshold):
            return False
    return True


def _ranked(
    candidates: list[CandidateRow],
    *,
    weights: dict[str, float] | None = None,
    special: str | None = None,
    pool: str = "raw",
    mask: dict[str, Any] | None = None,
    exclude_keys: set[str] | None = None,
) -> list[int]:
    mask = mask or {}
    exclude_keys = exclude_keys or set()
    scored: list[tuple[tuple[float, ...], int]] = []
    for idx, candidate in enumerate(candidates):
        key = _fast_key(candidate)
        if key in exclude_keys or not _allowed(candidate, mask, pool=pool):
            continue
        occurrence = _feature(candidate, "occurrence_count")
        score_value = _feature(candidate, "score")
        beam = _feature(candidate, "beam_logprob")
        if special == "score_first":
            rank_key = (score_value, occurrence, beam, -float(candidate.first_seen))
        elif special == "beam_first":
            rank_key = (beam, occurrence, score_value, -float(candidate.first_seen))
        elif special == "occurrence_first" or special is not None:
            rank_key = (occurrence, score_value, beam, -float(candidate.first_seen))
        else:
            rank_key = (
                _score(candidate, weights or {}),
                occurrence,
                score_value,
                beam,
                -float(candidate.first_seen),
            )
        scored.append((rank_key, idx))
    scored.sort(reverse=True)
    return [idx for _key, idx in scored]


def _select_unique(candidates: list[CandidateRow], order: list[int], top_k: int = 2) -> list[int]:
    selected: list[int] = []
    seen: set[str] = set()
    for idx in order:
        key = _fast_key(candidates[idx])
        if key in seen:
            continue
        seen.add(key)
        selected.append(idx)
        if len(selected) >= top_k:
            break
    return selected


def _occurrence_slot1(candidates: list[CandidateRow]) -> int | None:
    order = _ranked(candidates, special="occurrence_first", pool="raw")
    return _select_unique(candidates, order, 1)[0] if order else None


def _slot1_guard(
    candidates: list[CandidateRow],
    *,
    base_idx: int,
    weights: dict[str, float],
    constraints: dict[str, Any],
) -> int:
    base = candidates[base_idx]
    base_occ = _feature(base, "occurrence_count")
    base_score_pct = _feature(base, "score_per_cell_rankpct")
    base_beam_pct = _feature(base, "beam_logprob_rankpct")
    occurrence_order = _ranked(candidates, special="occurrence_first", pool="raw")
    occurrence_rank = {idx: rank for rank, idx in enumerate(occurrence_order, start=1)}
    order = _ranked(candidates, weights=weights, pool="raw", exclude_keys={_fast_key(base)})
    for idx in order:
        candidate = candidates[idx]
        rank = occurrence_rank.get(idx, 10**9)
        if rank > int(constraints.get("max_occurrence_rank", 10**9)):
            continue
        occurrence = _feature(candidate, "occurrence_count")
        if occurrence < float(constraints.get("min_occurrence", 0.0)):
            continue
        if base_occ / max(1.0, occurrence) > float(constraints.get("max_occ_ratio", 10**9)):
            continue
        score_pct = _feature(candidate, "score_per_cell_rankpct")
        if score_pct < float(constraints.get("min_score_per_cell_rankpct", 0.0)):
            continue
        if score_pct - base_score_pct < float(constraints.get("min_score_per_cell_delta", -10**9)):
            continue
        beam_pct = _feature(candidate, "beam_logprob_rankpct")
        if beam_pct < float(constraints.get("min_beam_rankpct", 0.0)):
            continue
        if beam_pct - base_beam_pct < float(constraints.get("min_beam_delta", -10**9)):
            continue
        if _feature(candidate, "same_shape_top1_sim") < float(constraints.get("min_same_shape_top1_sim", 0.0)):
            continue
        if _feature(candidate, "same_shape_top1_sim") > float(constraints.get("max_same_shape_top1_sim", 1.0)):
            continue
        return idx
    return base_idx


def _evaluate(records: list[TaskRows], policy: dict[str, Any], *, base_top1: set[str] | None = None, base_top2: set[str] | None = None) -> dict[str, Any]:
    top1 = top2 = topmax = 0
    pixel1 = pixel2 = 0.0
    top1_keys: set[str] = set()
    top2_keys: set[str] = set()
    topmax_keys: set[str] = set()
    selected_sources: Counter[str] = Counter()
    correct_selected: dict[str, list[dict[str, Any]]] = {}

    for record in records:
        candidates = record.all_candidates
        first_idx = _occurrence_slot1(candidates)
        if first_idx is None:
            selected: list[int] = []
        else:
            if policy.get("slot1_guard"):
                first_idx = _slot1_guard(
                    candidates,
                    base_idx=first_idx,
                    weights=policy["slot1_guard"].get("weights", {}),
                    constraints=policy["slot1_guard"].get("constraints", {}),
                )
            first_key = _fast_key(candidates[first_idx])
            if policy.get("kind") == "special":
                rest_order = _ranked(
                    candidates,
                    special=str(policy.get("mode", "occurrence_first")),
                    pool=str(policy.get("pool", "raw")),
                    mask=policy.get("mask") or {},
                    exclude_keys={first_key},
                )
            else:
                rest_order = _ranked(
                    candidates,
                    weights=policy.get("slot2_weights") or policy.get("weights") or {},
                    pool=str(policy.get("slot2_pool", policy.get("pool", "raw"))),
                    mask=policy.get("mask") or {},
                    exclude_keys={first_key},
                )
                override = policy.get("slot2_override")
                if isinstance(override, dict):
                    current_idx = None
                    current_key = None
                    for idx in rest_order:
                        key = _fast_key(candidates[idx])
                        if key != first_key:
                            current_idx = idx
                            current_key = key
                            break
                    current = candidates[current_idx] if current_idx is not None else None
                    constraints = override.get("constraints") or {}
                    if current is not None and _feature(current, "occurrence_count") <= float(
                        constraints.get("max_current_occurrence", 0.0)
                    ):
                        override_order = _ranked(
                            candidates,
                            weights=override.get("weights") or {},
                            pool=str(override.get("pool", policy.get("slot2_pool", "raw"))),
                            mask=override.get("mask") or {},
                            exclude_keys={first_key},
                        )
                        for idx in override_order:
                            candidate = candidates[idx]
                            candidate_key = _fast_key(candidate)
                            if candidate_key == current_key:
                                continue
                            if _feature(candidate, "occurrence_count") < float(
                                constraints.get("min_occurrence", 0.0)
                            ):
                                continue
                            if _feature(candidate, "topk_weighted_sim") - _feature(current, "topk_weighted_sim") < float(
                                constraints.get("min_topk_sim_gain", -10**9)
                            ):
                                continue
                            if _feature(candidate, "same_shape_top1_sim") - _feature(current, "same_shape_top1_sim") < float(
                                constraints.get("min_same_shape_sim_gain", -10**9)
                            ):
                                continue
                            rest_order = [idx] + [
                                existing for existing in rest_order if _fast_key(candidates[existing]) != candidate_key
                            ]
                            break
            selected = _select_unique(candidates, [first_idx] + rest_order, 2)

        selected_grids = [candidates[idx].grid for idx in selected[:2]]
        while len(selected_grids) < 2:
            selected_grids.append([])
        for slot, idx in enumerate(selected[:2], start=1):
            selected_sources[f"slot{slot}:{candidates[idx].source}"] += 1

        match1 = selected_grids[0] == record.correct
        match2 = match1 or selected_grids[1] == record.correct
        if match1:
            top1 += 1
            top1_keys.add(record.task_key)
        if match2:
            top2 += 1
            top2_keys.add(record.task_key)
        pixel1 += _pixel_accuracy(selected_grids[0], record.correct)
        pixel2 += max(_pixel_accuracy(selected_grids[0], record.correct), _pixel_accuracy(selected_grids[1], record.correct))

        pool = str(policy.get("topmax_pool", "raw"))
        mask = policy.get("topmax_mask") or {}
        in_pool = any(candidate.grid == record.correct and _allowed(candidate, mask, pool=pool) for candidate in candidates)
        if in_pool:
            topmax += 1
            topmax_keys.add(record.task_key)
        if match2:
            correct_selected[record.task_key] = [
                _candidate_brief(candidates[idx], record.correct) for idx in selected[:2]
            ]

    items = len(records) or 1
    row = {
        "name": policy["name"],
        "items": len(records),
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "pixel_top1": pixel1 / items,
        "pixel_top2": pixel2 / items,
        "top1_solved_keys": sorted(top1_keys),
        "top2_solved_keys": sorted(top2_keys),
        "topmax_solved_keys": sorted(topmax_keys),
        "selected_sources": dict(selected_sources),
        "correct_selected": correct_selected,
        "policy": policy,
    }
    if base_top1 is not None:
        row["top1_gains_vs_base"] = sorted(top1_keys - base_top1)
        row["top1_losses_vs_base"] = sorted(base_top1 - top1_keys)
    if base_top2 is not None:
        row["top2_gains_vs_base"] = sorted(top2_keys - base_top2)
        row["top2_losses_vs_base"] = sorted(base_top2 - top2_keys)
    return row


def _candidate_brief(candidate: CandidateRow, correct: Any) -> dict[str, Any]:
    return {
        "source": candidate.source,
        "exact": candidate.grid == correct,
        "occurrence_count": _feature(candidate, "occurrence_count"),
        "occurrence_rankpct": _feature(candidate, "occurrence_count_rankpct"),
        "score_per_cell_rankpct": _feature(candidate, "score_per_cell_rankpct"),
        "beam_logprob_rankpct": _feature(candidate, "beam_logprob_rankpct"),
        "same_shape_top1_sim": _feature(candidate, "same_shape_top1_sim"),
        "topk_weighted_sim": _feature(candidate, "topk_weighted_sim"),
        "shape_color_count_share": _feature(candidate, "shape_color_count_share"),
        "symbolic_rejections": list(candidate.symbolic_rejections),
        "pixel_accuracy": _pixel_accuracy(candidate.grid, correct),
    }


def _policy_grid() -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = [
        {"name": "occurrence_first", "kind": "special", "mode": "occurrence_first", "pool": "raw"},
        {"name": "score_first_slot2", "slot2_pool": "raw", "slot2_weights": {"score_per_cell_rankpct": 1.0}},
        {"name": "beam_first_slot2", "slot2_pool": "raw", "slot2_weights": {"beam_logprob_rankpct": 1.0}},
    ]
    slot2_scores = {
        "occ": {"occurrence_count_rankpct": 1.0},
        "occ_score": {"occurrence_count_rankpct": 1.0, "score_per_cell_rankpct": 0.10, "beam_logprob_rankpct": 0.05},
        "occ_beam": {"occurrence_count_rankpct": 1.0, "beam_logprob_rankpct": 0.20},
        "score_occ": {"score_per_cell_rankpct": 1.0, "occurrence_count_rankpct": 0.25, "beam_logprob_rankpct": 0.05},
        "sim_occ": {"topk_weighted_sim": 1.0, "occurrence_count_rankpct": 0.20, "score_per_cell_rankpct": 0.10},
        "same_top1_occ": {"same_shape_top1_sim": 1.0, "occurrence_count_rankpct": 0.20, "score_per_cell_rankpct": 0.10},
        "shape_color_occ": {"shape_color_count_share": 1.0, "occurrence_count_rankpct": 0.50},
        "prior_occ": {
            "occurrence_count_rankpct": 1.0,
            "shape_prior_rankpct": -0.20,
            "color_prior_rankpct": -0.20,
            "size_prior_rankpct": -0.20,
        },
    }
    masks: dict[str, dict[str, Any]] = {"none": {}}
    for threshold in (0.80, 0.90, 0.95, 0.97, 0.98, 0.99):
        masks[f"topksim{threshold:g}".replace(".", "p")] = {"gte": {"topk_weighted_sim": threshold}}
    for threshold in (0.90, 0.95, 0.98, 0.995):
        masks[f"same1sim{threshold:g}".replace(".", "p")] = {"gte": {"same_shape_top1_sim": threshold}}
    for threshold in (0.80, 0.90, 0.95, 0.98):
        masks[f"spc{threshold:g}".replace(".", "p")] = {"gte": {"score_per_cell_rankpct": threshold}}
    for threshold in (0.80, 0.90, 0.95):
        masks[f"beam{threshold:g}".replace(".", "p")] = {"gte": {"beam_logprob_rankpct": threshold}}
    for threshold in (0.80, 0.90, 0.95):
        masks[f"occ{threshold:g}".replace(".", "p")] = {"gte": {"occurrence_count_rankpct": threshold}}
    masks["symbolic"] = {"symbolic_ok": True}
    masks["topksim0p97_symbolic"] = {"symbolic_ok": True, "gte": {"topk_weighted_sim": 0.97}}
    masks["beam0p95_or_topksim0p95"] = {
        "any_gte": [{"beam_logprob_rankpct": 0.95}, {"topk_weighted_sim": 0.95}]
    }
    masks["beam0p95_or_same1sim0p95"] = {
        "any_gte": [{"beam_logprob_rankpct": 0.95}, {"same_shape_top1_sim": 0.95}]
    }
    masks["beam0p95_or_topksim0p97"] = {
        "any_gte": [{"beam_logprob_rankpct": 0.95}, {"topk_weighted_sim": 0.97}]
    }
    masks["beam0p95_or_same1sim0p98"] = {
        "any_gte": [{"beam_logprob_rankpct": 0.95}, {"same_shape_top1_sim": 0.98}]
    }

    for label, weights in slot2_scores.items():
        for mask_label, mask in masks.items():
            policies.append(
                {
                    "name": f"slot2_{label}_{mask_label}",
                    "slot2_pool": "raw",
                    "slot2_weights": weights,
                    "mask": mask,
                }
            )
            if mask_label in {"none", "topksim0p97", "topksim0p98", "symbolic"}:
                policies.append(
                    {
                        "name": f"slot2all_{label}_{mask_label}",
                        "slot2_pool": "all",
                        "topmax_pool": "all",
                        "slot2_weights": weights,
                        "mask": mask,
                    }
                )

    for max_current_occurrence in (1.0, 2.0):
        for min_occurrence in (2.0, 4.0):
            for min_topk in (0.95, 0.97):
                for min_gain in (0.02, 0.05, 0.08):
                    policies.append(
                        {
                            "name": (
                                f"slot2_beam_then_sim_cur{max_current_occurrence:g}"
                                f"_occ{min_occurrence:g}_sim{min_topk:g}_gain{min_gain:g}"
                            ).replace(".", "p"),
                            "slot2_pool": "raw",
                            "slot2_weights": {"beam_logprob_rankpct": 1.0},
                            "slot2_override": {
                                "pool": "raw",
                                "weights": {
                                    "topk_weighted_sim": 1.0,
                                    "occurrence_count_rankpct": 0.20,
                                    "score_per_cell_rankpct": 0.10,
                                },
                                "mask": {"gte": {"topk_weighted_sim": min_topk}},
                                "constraints": {
                                    "max_current_occurrence": max_current_occurrence,
                                    "min_occurrence": min_occurrence,
                                    "min_topk_sim_gain": min_gain,
                                },
                            },
                        }
                    )
            for min_same in (0.95, 0.98):
                for min_gain in (0.02, 0.05, 0.08):
                    policies.append(
                        {
                            "name": (
                                f"slot2_beam_then_same1_cur{max_current_occurrence:g}"
                                f"_occ{min_occurrence:g}_sim{min_same:g}_gain{min_gain:g}"
                            ).replace(".", "p"),
                            "slot2_pool": "raw",
                            "slot2_weights": {"beam_logprob_rankpct": 1.0},
                            "slot2_override": {
                                "pool": "raw",
                                "weights": {
                                    "same_shape_top1_sim": 1.0,
                                    "occurrence_count_rankpct": 0.20,
                                    "score_per_cell_rankpct": 0.10,
                                },
                                "mask": {"gte": {"same_shape_top1_sim": min_same}},
                                "constraints": {
                                    "max_current_occurrence": max_current_occurrence,
                                    "min_occurrence": min_occurrence,
                                    "min_same_shape_sim_gain": min_gain,
                                },
                            },
                        }
                    )

    guard_weights = {"score_per_cell_rankpct": 1.0, "occurrence_count_rankpct": 0.25, "beam_logprob_rankpct": 0.05}
    for max_rank in (2, 4, 8):
        for max_ratio in (1.15, 2.0, 4.0):
            for min_score in (0.85, 0.90, 0.95):
                for min_delta in (0.05, 0.20, 0.40):
                    guard = {
                        "weights": guard_weights,
                        "constraints": {
                            "max_occurrence_rank": max_rank,
                            "max_occ_ratio": max_ratio,
                            "min_occurrence": 1.0,
                            "min_score_per_cell_rankpct": min_score,
                            "min_score_per_cell_delta": min_delta,
                            "min_beam_rankpct": 0.50,
                        },
                    }
                    policies.append(
                        {
                            "name": (
                                f"slot1guard_rank{max_rank}_ratio{max_ratio:g}_spc{min_score:g}_d{min_delta:g}"
                            ).replace(".", "p"),
                            "slot1_guard": guard,
                            "slot2_pool": "raw",
                            "slot2_weights": slot2_scores["occ_score"],
                        }
                    )
    return policies


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"top1_solved_keys", "top2_solved_keys", "topmax_solved_keys", "correct_selected"}
    }


def _write(output_dir: Path, rows: list[dict[str, Any]], baseline: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_sorted = sorted(
        rows,
        key=lambda row: (
            row["top2_count"],
            row["top1_count"],
            -len(row.get("top2_losses_vs_base", [])),
            row["pixel_top2"],
        ),
        reverse=True,
    )
    top1_sorted = sorted(
        rows,
        key=lambda row: (
            row["top1_count"],
            row["top2_count"],
            -len(row.get("top1_losses_vs_base", [])),
            row["pixel_top1"],
        ),
        reverse=True,
    )
    payload = {
        "baseline": _strip(baseline),
        "best_top2": [_strip(row) for row in rows_sorted[:30]],
        "best_top1": [_strip(row) for row in top1_sorted[:30]],
        "all": [_strip(row) for row in rows_sorted],
    }
    (output_dir / "giotto_targeted_rerank.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# CodeT5-Large Giotto Targeted Rerank",
        "",
        f"Baseline occurrence-first: {baseline['top1_count']}/{baseline['items']} top1, "
        f"{baseline['top2_count']}/{baseline['items']} top2, {baseline['top_max_count']}/{baseline['items']} top-max.",
        "",
        "## Best Top2 Policies",
        "",
        "| Policy | Top1 | Top2 | Top-max | Pixel@2 | Top2 gains | Top2 losses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows_sorted[:20]:
        lines.append(
            f"| {row['name']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top2']:.4f} | "
            f"{len(row.get('top2_gains_vs_base', []))} | {len(row.get('top2_losses_vs_base', []))} |"
        )
    lines.extend(["", "## Best Top1 Policies", ""])
    lines.extend(
        [
            "| Policy | Top1 | Top2 | Top-max | Pixel@1 | Top1 gains | Top1 losses |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in top1_sorted[:20]:
        lines.append(
            f"| {row['name']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top1']:.4f} | "
            f"{len(row.get('top1_gains_vs_base', []))} | {len(row.get('top1_losses_vs_base', []))} |"
        )
    best = rows_sorted[0]
    lines.extend(["", "## Best Gap", ""])
    remaining = sorted(set(best["topmax_solved_keys"]) - set(best["top2_solved_keys"]))
    lines.append(f"Best top-max-not-top2 count: `{len(remaining)}`.")
    if remaining:
        lines.append("")
        lines.append(", ".join(f"`{task}`" for task in remaining))
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    records = _load_records(args.cache)
    policies = _policy_grid()
    baseline_policy = {"name": "occurrence_first", "kind": "special", "mode": "occurrence_first", "pool": "raw"}
    baseline = _evaluate(records, baseline_policy)
    base_top1 = set(baseline["top1_solved_keys"])
    base_top2 = set(baseline["top2_solved_keys"])
    rows = [
        _evaluate(records, policy, base_top1=base_top1, base_top2=base_top2)
        for policy in policies
    ]
    _write(args.output_dir, rows, baseline)
    best = max(rows, key=lambda row: (row["top2_count"], row["top1_count"], -len(row.get("top2_losses_vs_base", []))))
    print(json.dumps(_strip(best), indent=2))
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
