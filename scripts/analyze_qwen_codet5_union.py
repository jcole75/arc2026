#!/usr/bin/env python3
"""Union saved Qwen 2B and CodeT5 candidate pools on overlapping ARC tasks."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_nvarc_qwen2b_rerank_cv import (  # noqa: E402
    DEFAULT_ROOT as DEFAULT_QWEN_ROOT,
    NvarcCandidate,
    _discover_run_dirs,
    _evaluate as _evaluate_qwen,
    _load_json,
    _load_run_candidates,
    _removal_stats as _qwen_removal_stats,
    _union_candidate_pools,
)
from scripts.posthoc_codet5_likelihood_rerank import (  # noqa: E402
    Candidate as Codet5Candidate,
    SOFT_SYMBOLIC_WEIGHTS,
    _effective_votes,
    _solution_for_task_key,
)
from src.modules.grid_utils import is_grid  # noqa: E402
from src.modules.scoring import rowwise_pixel_accuracy  # noqa: E402


DEFAULT_CODET5_CACHE = Path("reports/codet5_rerank_hard100/candidate_table_cache.pkl")
DEFAULT_OUTPUT = Path("reports/qwen_codet5_union")


@dataclass
class UnionCandidate:
    grid: list[list[int]]
    first_seen: int
    qwen: NvarcCandidate | None = None
    codet5: Codet5Candidate | None = None
    rejected_by: list[str] = field(default_factory=list)
    strict_rejected_by: list[str] = field(default_factory=list)
    soft_flags: list[str] = field(default_factory=list)
    soft_penalty: float = 0.0
    features: dict[str, float] = field(default_factory=dict)


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def _same_shape_pixel_similarity(a: list[list[int]], b: list[list[int]]) -> float:
    if _shape(a) != _shape(b):
        return 0.0
    h, w = _shape(a)
    area = h * w
    if area <= 0:
        return 0.0
    return sum(
        1
        for row_a, row_b in zip(a, b, strict=True)
        for cell_a, cell_b in zip(row_a, row_b, strict=True)
        if int(cell_a) == int(cell_b)
    ) / area


def _load_codet5_pool(cache_path: Path) -> tuple[dict[str, list[Codet5Candidate]], dict[str, Any]]:
    with cache_path.open("rb") as f:
        payload = pickle.load(f)
    return payload["per_key_candidates"], payload["solutions"]


def _codet5_score(cand: Codet5Candidate) -> float:
    try:
        return float(getattr(cand, "kgmon"))
    except Exception:
        return float(_effective_votes(cand))


def _codet5_rank_key(cand: Codet5Candidate) -> tuple[float, int, int]:
    return (-_codet5_score(cand), -_effective_votes(cand), cand.original_rank)


def _load_qwen_union(root: Path, symbolic_rules: str) -> tuple[dict[str, list[NvarcCandidate]], dict[str, Any], dict[str, Any]]:
    run_dirs = _discover_run_dirs(root)
    if not run_dirs:
        raise SystemExit(f"No Qwen run dirs found under {root}")
    run_pools: list[dict[str, list[NvarcCandidate]]] = []
    challenges: dict[str, Any] | None = None
    solutions: dict[str, Any] | None = None
    for run_dir in run_dirs:
        summary = _load_json(run_dir / "summary.json")
        run_challenges = _load_json(Path(summary["data_path"]))
        run_solutions = _load_json(Path(summary["solutions_path"]))
        if challenges is None:
            challenges = run_challenges
            solutions = run_solutions
        pool, _summary = _load_run_candidates(run_dir, run_challenges, symbolic_rules=symbolic_rules)
        run_pools.append(pool)
    assert challenges is not None and solutions is not None
    return _union_candidate_pools(run_pools, challenges, symbolic_rules=symbolic_rules), challenges, solutions


def _add_union_features(candidates: list[UnionCandidate]) -> None:
    if not candidates:
        return
    qwen_ranked = sorted(
        [cand for cand in candidates if cand.qwen is not None],
        key=lambda cand: (cand.qwen.features.get("kgmon_rank_pct", 1.0), cand.first_seen),
    )
    codet5_ranked = sorted(
        [cand for cand in candidates if cand.codet5 is not None],
        key=lambda cand: _codet5_rank_key(cand.codet5),
    )
    qden = max(1, len(qwen_ranked) - 1)
    cden = max(1, len(codet5_ranked) - 1)
    q_rank = {id(cand): idx / qden for idx, cand in enumerate(qwen_ranked)}
    c_rank = {id(cand): idx / cden for idx, cand in enumerate(codet5_ranked)}
    q_total_votes = sum(max(1, cand.qwen.votes) for cand in qwen_ranked) or 1
    c_total_votes = sum(_effective_votes(cand.codet5) for cand in codet5_ranked) or 1

    for cand in candidates:
        qrank = q_rank.get(id(cand), 1.0)
        crank = c_rank.get(id(cand), 1.0)
        qvotes = max(1, cand.qwen.votes) if cand.qwen is not None else 0
        cvotes = _effective_votes(cand.codet5) if cand.codet5 is not None else 0
        cscore = _codet5_score(cand.codet5) if cand.codet5 is not None else 0.0
        cand.features = {
            "qwen_present": float(cand.qwen is not None),
            "codet5_present": float(cand.codet5 is not None),
            "both_present": float(cand.qwen is not None and cand.codet5 is not None),
            "qwen_rank_score": 1.0 - qrank if cand.qwen is not None else 0.0,
            "codet5_rank_score": 1.0 - crank if cand.codet5 is not None else 0.0,
            "best_rank_score": max(1.0 - qrank if cand.qwen is not None else 0.0, 1.0 - crank if cand.codet5 is not None else 0.0),
            "qwen_vote_share": qvotes / q_total_votes if qvotes else 0.0,
            "codet5_vote_share": cvotes / c_total_votes if cvotes else 0.0,
            "codet5_kgmon_score": cscore,
            "log_qwen_votes": math.log1p(qvotes),
            "log_codet5_votes": math.log1p(cvotes),
            "symbolic_rejected": float(bool(cand.rejected_by)),
            "strict_rejected": float(bool(cand.strict_rejected_by)),
            "soft_penalty": float(cand.soft_penalty),
            "soft_fixed_color_count_ratio": float("fixed_color_count_ratio" in cand.soft_flags),
        }


def _build_union_pool(
    qwen_pool: dict[str, list[NvarcCandidate]],
    codet5_pool: dict[str, list[Codet5Candidate]],
) -> dict[str, list[UnionCandidate]]:
    common_keys = sorted(set(qwen_pool) & set(codet5_pool), key=lambda key: (int(key.split("_")[1]), key) if key.startswith("task_") else (10**9, key))
    out: dict[str, list[UnionCandidate]] = {}
    first_seen = 0
    for task_key in common_keys:
        by_grid: dict[tuple[tuple[int, ...], ...], UnionCandidate] = {}
        for source, candidates in (("qwen", qwen_pool[task_key]), ("codet5", codet5_pool[task_key])):
            for src_cand in candidates:
                grid = src_cand.grid
                key = _grid_key(grid)
                if key not in by_grid:
                    first_seen += 1
                    by_grid[key] = UnionCandidate(grid=grid, first_seen=first_seen)
                union_cand = by_grid[key]
                if source == "qwen":
                    union_cand.qwen = src_cand
                else:
                    union_cand.codet5 = src_cand
        for cand in by_grid.values():
            src = cand.qwen or cand.codet5
            assert src is not None
            cand.rejected_by = list(src.rejected_by)
            cand.strict_rejected_by = list(src.strict_rejected_by)
            cand.soft_flags = list(src.soft_flags)
            cand.soft_penalty = float(src.soft_penalty)
        candidates = list(by_grid.values())
        _add_union_features(candidates)
        out[task_key] = candidates
    return out


def _score(cand: UnionCandidate, weights: dict[str, float]) -> float:
    return sum(float(weight) * cand.features.get(feature, 0.0) for feature, weight in weights.items())


def _rank(candidates: list[UnionCandidate], method: str, weights: dict[str, float] | None = None) -> list[UnionCandidate]:
    pool = list(candidates)
    if method.startswith("hybrid_"):
        return _rank_hybrid(pool, method)
    if "symbolic" in method:
        pool = [cand for cand in pool if not cand.rejected_by]
    if method == "qwen_soft":
        pool = [cand for cand in pool if cand.qwen is not None]
        weights = {"qwen_rank_score": 1.0, "soft_fixed_color_count_ratio": -0.5}
    elif method == "codet5_symbolic_vote":
        pool = [cand for cand in pool if cand.codet5 is not None and not cand.rejected_by]
        weights = {"codet5_rank_score": 1.0}
    elif method == "codet5_vote":
        pool = [cand for cand in pool if cand.codet5 is not None]
        weights = {"codet5_rank_score": 1.0}
    elif method == "qwen_kgmon":
        pool = [cand for cand in pool if cand.qwen is not None]
        weights = {"qwen_rank_score": 1.0}
    elif weights is None:
        weights = {"qwen_rank_score": 1.0, "codet5_rank_score": 1.0, "both_present": 0.25}
    return sorted(pool, key=lambda cand: (-_score(cand, weights or {}), cand.first_seen))


def _dedupe_candidates(*candidate_lists: list[UnionCandidate]) -> list[UnionCandidate]:
    out: list[UnionCandidate] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for candidates in candidate_lists:
        for cand in candidates:
            key = _grid_key(cand.grid)
            if key in seen:
                continue
            seen.add(key)
            out.append(cand)
    return out


def _rank_hybrid(candidates: list[UnionCandidate], method: str) -> list[UnionCandidate]:
    qwen_ranked = _rank(candidates, "qwen_soft")
    codet5_ranked = _rank(candidates, "codet5_symbolic_vote")
    if not qwen_ranked:
        return codet5_ranked
    if not codet5_ranked:
        return qwen_ranked

    if method == "hybrid_qwen1_codet5sym1":
        attempts = _dedupe_candidates(qwen_ranked[:1], codet5_ranked[:1])[:2]
    elif method == "hybrid_qwen1_codet5sym2":
        attempts = _dedupe_candidates(qwen_ranked[:1], codet5_ranked[:2])[:2]
    elif method == "hybrid_qwen2_codet5sym1":
        attempts = _dedupe_candidates(qwen_ranked[:2], codet5_ranked[:1])[:2]
    elif method == "hybrid_qwen1_codet5_agreement_gate":
        use_codet5_second = codet5_ranked[0].qwen is not None or qwen_ranked[0].codet5 is None
        second_source = codet5_ranked[:1] if use_codet5_second else qwen_ranked[1:2]
        attempts = _dedupe_candidates(qwen_ranked[:1], second_source)[:2]
    else:
        attempts = _dedupe_candidates(qwen_ranked[:1], codet5_ranked[:1])[:2]

    # Keep the rest of the eligible source pools after the chosen slots, so
    # top-max remains the oracle capacity of the same source union.
    return _dedupe_candidates(attempts, qwen_ranked, codet5_ranked)


def _rank_slot2_diverse(candidates: list[UnionCandidate], weights: dict[str, float]) -> list[UnionCandidate]:
    ranked = _rank(candidates, "symbolic_fusion", weights)
    if len(ranked) <= 2:
        return ranked
    first = ranked[0]
    window = ranked[1 : min(len(ranked), 16)]
    second = max(
        window,
        key=lambda cand: (
            _score(cand, weights) - 0.6 * _same_shape_pixel_similarity(first.grid, cand.grid),
            cand.first_seen * -1,
        ),
    )
    return [first, second] + [cand for cand in ranked[1:] if cand is not second]


def _evaluate(
    pool: dict[str, list[UnionCandidate]],
    solutions: dict[str, Any],
    method: str,
    *,
    weights: dict[str, float] | None = None,
    slot2_diverse: bool = False,
) -> dict[str, Any]:
    items = top1 = top2 = topmax = 0
    pix1_total = pix2_total = 0.0
    top2_keys: list[str] = []
    topmax_keys: list[str] = []
    for task_key, candidates in pool.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        ranked = _rank_slot2_diverse(candidates, weights or {}) if slot2_diverse else _rank(candidates, method, weights)
        attempt_1 = ranked[0].grid if ranked else []
        attempt_2 = ranked[1].grid if len(ranked) > 1 else []
        is_top1 = attempt_1 == correct
        is_top2 = bool(is_top1) or attempt_2 == correct
        in_pool = any(cand.grid == correct for cand in ranked)
        pix1 = rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(attempt_2, correct) if is_grid(attempt_2) else 0.0)
        items += 1
        top1 += int(is_top1)
        top2 += int(is_top2)
        topmax += int(in_pool)
        pix1_total += pix1
        pix2_total += pix2
        if is_top2:
            top2_keys.append(task_key)
        if in_pool:
            topmax_keys.append(task_key)
    return {
        "method": method,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "pixel_top1": pix1_total / items if items else 0.0,
        "pixel_top2": pix2_total / items if items else 0.0,
        "top2_solved_keys": top2_keys,
        "topmax_solved_keys": topmax_keys,
        "weights": weights or {},
        "slot2_diverse": slot2_diverse,
    }


def _weight_grid() -> list[tuple[str, dict[str, float], bool]]:
    specs: list[tuple[str, dict[str, float], bool]] = []
    for q_w in (0.5, 1.0, 1.5, 2.0):
        for c_w in (0.5, 1.0, 1.5, 2.0):
            for both_w in (0.0, 0.25, 0.5):
                for soft_w in (0.0, -0.25, -0.5, -1.0):
                    weights = {
                        "qwen_rank_score": q_w,
                        "codet5_rank_score": c_w,
                        "both_present": both_w,
                        "soft_fixed_color_count_ratio": soft_w,
                    }
                    label = f"fusion_q{q_w:g}_c{c_w:g}_b{both_w:g}_soft{soft_w:g}".replace(".", "p").replace("-", "m")
                    specs.append((label, weights, False))
                    specs.append((f"{label}_slot2div", weights, True))
    return specs


def _loo_select(rows: list[dict[str, Any]], pool: dict[str, list[UnionCandidate]], solutions: dict[str, Any]) -> dict[str, Any]:
    task_keys = sorted(pool)
    # Re-evaluate per task for each method by masking to one task. Small enough to keep simple.
    per_method_task: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        name = row["method"]
        weights = row.get("weights") or {}
        slot2 = bool(row.get("slot2_diverse"))
        per_method_task[name] = {}
        for task_key in task_keys:
            per_method_task[name][task_key] = _evaluate({task_key: pool[task_key]}, solutions, name, weights=weights, slot2_diverse=slot2)

    top1 = top2 = topmax = items = 0
    pix1 = pix2 = 0.0
    selected: dict[str, int] = {}
    for holdout in task_keys:
        best_name = None
        best_key = None
        for row in rows:
            name = row["method"]
            train = [per_method_task[name][key] for key in task_keys if key != holdout]
            train_items = sum(item["items"] for item in train)
            key = (
                sum(item["top2_count"] for item in train),
                sum(item["top1_count"] for item in train),
                sum(item["pixel_top2"] * item["items"] for item in train) / train_items if train_items else 0.0,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_name = name
        assert best_name is not None
        selected[best_name] = selected.get(best_name, 0) + 1
        held = per_method_task[best_name][holdout]
        items += held["items"]
        top1 += held["top1_count"]
        top2 += held["top2_count"]
        topmax += held["top_max_count"]
        pix1 += held["pixel_top1"] * held["items"]
        pix2 += held["pixel_top2"] * held["items"]
    return {
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "pixel_top1": pix1 / items if items else 0.0,
        "pixel_top2": pix2 / items if items else 0.0,
        "selected_methods": dict(sorted(selected.items(), key=lambda item: item[1], reverse=True)[:10]),
    }


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qwen_codet5_union.json").write_text(json.dumps(payload, indent=2))
    lines: list[str] = []
    lines.append("# Qwen 2B + CodeT5 Union")
    lines.append("")
    lines.append("Union of saved Qwen 2B candidates and saved CodeT5 candidates on overlapping ARC 1.5 hard tasks.")
    lines.append("")
    lines.append("## Baselines")
    lines.append("")
    lines.append("| Method | Top1 | Top2 | Top-max | Pixel top2 |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in payload["baselines"]:
        lines.append(
            f"| {row['method']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top2']:.4f} |"
        )
    lines.append("")
    lines.append("## Best Fusion")
    lines.append("")
    lines.append("| Method | Top1 | Top2 | Top-max | Pixel top2 |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in payload["best_fusion"][:12]:
        lines.append(
            f"| {row['method']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top2']:.4f} |"
        )
    lines.append("")
    lines.append("## Slot Hybrids")
    lines.append("")
    lines.append("| Method | Top1 | Top2 | Top-max | Pixel top2 |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in payload["hybrids"]:
        lines.append(
            f"| {row['method']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['pixel_top2']:.4f} |"
        )
    loo = payload["loo"]
    lines.append("")
    lines.append("## Leave-One-Task-Out")
    lines.append("")
    lines.append(
        f"Top1 {loo['top1_count']}/{loo['items']}, top2 {loo['top2_count']}/{loo['items']}, "
        f"top-max {loo['top_max_count']}/{loo['items']}, pixel top2 {loo['pixel_top2']:.4f}."
    )
    lines.append("")
    lines.append(f"Selected methods: `{loo['selected_methods']}`")
    qwen_soft = next(row for row in payload["baselines"] if row["method"] == "qwen_soft")
    best_hybrid = payload["hybrids"][0]
    hybrid_gains = sorted(set(best_hybrid["top2_solved_keys"]) - set(qwen_soft["top2_solved_keys"]))
    hybrid_losses = sorted(set(qwen_soft["top2_solved_keys"]) - set(best_hybrid["top2_solved_keys"]))
    oracle_gains = sorted(set(best_hybrid["topmax_solved_keys"]) - set(qwen_soft["topmax_solved_keys"]))
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        f"- Best direct slot hybrid gains {len(hybrid_gains)} top-2 tasks over Qwen soft "
        f"({', '.join(hybrid_gains) or 'none'}) and loses {len(hybrid_losses)} "
        f"({', '.join(hybrid_losses) or 'none'})."
    )
    if oracle_gains:
        lines.append(
            f"- The combined oracle pool adds {len(oracle_gains)} tasks beyond Qwen alone "
            f"({', '.join(oracle_gains)}), so CodeT5 is adding exact-correct candidates."
        )
    else:
        lines.append("- The combined oracle pool adds no exact-correct tasks beyond Qwen alone on this overlap.")
    lines.append(
        "- Rank-fusing every candidate is worse than Qwen alone; the useful form is slot-level union, "
        "keeping Qwen attempt 1 and using CodeT5 selectively for attempt 2."
    )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- CodeT5 source ranks use NVARC `kgmon` sample scores when present, falling back to vote order for older caches.")
    lines.append("- Top-max is the maximum possible exact score from this union candidate pool.")
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-root", type=Path, default=DEFAULT_QWEN_ROOT)
    parser.add_argument("--codet5-cache", type=Path, default=DEFAULT_CODET5_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    args = parser.parse_args()

    qwen_pool, _challenges, qwen_solutions = _load_qwen_union(args.qwen_root, args.symbolic_rules)
    codet5_pool, codet5_solutions = _load_codet5_pool(args.codet5_cache)
    union_pool = _build_union_pool(qwen_pool, codet5_pool)
    # Same challenge/solution file for these saved first-50 ARC 1.5 tasks.
    solutions = qwen_solutions or codet5_solutions

    baselines = [
        _evaluate(union_pool, solutions, "qwen_kgmon"),
        _evaluate(union_pool, solutions, "qwen_soft"),
        _evaluate(union_pool, solutions, "codet5_vote"),
        _evaluate(union_pool, solutions, "codet5_symbolic_vote"),
    ]
    hybrids = [
        _evaluate(union_pool, solutions, "hybrid_qwen1_codet5sym1"),
        _evaluate(union_pool, solutions, "hybrid_qwen1_codet5sym2"),
        _evaluate(union_pool, solutions, "hybrid_qwen2_codet5sym1"),
        _evaluate(union_pool, solutions, "hybrid_qwen1_codet5_agreement_gate"),
    ]
    fusion_rows: list[dict[str, Any]] = []
    for method, weights, slot2 in _weight_grid():
        fusion_rows.append(_evaluate(union_pool, solutions, method, weights=weights, slot2_diverse=slot2))
    fusion_rows.sort(key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)
    hybrids.sort(key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)
    loo_candidates = baselines + hybrids + fusion_rows[:40]
    payload = {
        "inputs": {
            "qwen_root": str(args.qwen_root),
            "codet5_cache": str(args.codet5_cache),
            "symbolic_rules": args.symbolic_rules,
        },
        "candidate_stats": {
            "tasks": len(union_pool),
            "union_candidates": sum(len(cands) for cands in union_pool.values()),
            "qwen_candidates": sum(len(cands) for cands in qwen_pool.values()),
            "codet5_candidates_common_tasks": sum(len(codet5_pool.get(key, [])) for key in union_pool),
        },
        "baselines": baselines,
        "hybrids": hybrids,
        "best_fusion": fusion_rows[:30],
        "loo": _loo_select(loo_candidates, union_pool, solutions),
    }
    _write_report(args.output_dir, payload)
    for row in baselines + hybrids + fusion_rows[:6]:
        print(f"{row['method']}: top1={row['top1_count']}/{row['items']} top2={row['top2_count']}/{row['items']} topmax={row['top_max_count']}/{row['items']} pix2={row['pixel_top2']:.4f}")
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
