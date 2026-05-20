#!/usr/bin/env python3
"""Evaluate pixel-majority consensus synthesis for Qwen + CodeT5 pools."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_qwen_codet5_slot2_selector import DEFAULT_QWEN_ROOT, _load_pool  # noqa: E402
from scripts.analyze_qwen_codet5_union import _rank, _shape  # noqa: E402
from scripts.posthoc_codet5_likelihood_rerank import _effective_votes, _solution_for_task_key  # noqa: E402
from src.modules.grid_utils import is_grid  # noqa: E402
from src.modules.scoring import rowwise_pixel_accuracy  # noqa: E402


DEFAULT_CODET5_CACHE = Path("reports/codet5_rerank_arc15_qwen50_emit128/candidate_table_cache.pkl")
DEFAULT_OUTPUT = Path("reports/qwen_codet5_consensus_synthesis_emit128_qwen50")


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _qwen_votes(cand: Any) -> int:
    return int(cand.qwen.votes) if getattr(cand, "qwen", None) is not None else 0


def _codet5_votes(cand: Any) -> int:
    return int(_effective_votes(cand.codet5)) if getattr(cand, "codet5", None) is not None else 0


def _quality_score(cand: Any) -> float:
    features = getattr(cand, "features", {}) or {}
    return (
        2.0 * float(features.get("qwen_rank_score", 0.0))
        + 1.0 * float(features.get("codet5_rank_score", 0.0))
        + 0.25 * float(features.get("both_present", 0.0))
        - 0.10 * float(features.get("soft_penalty", 0.0))
    )


def _weight(cand: Any, mode: str) -> float:
    features = getattr(cand, "features", {}) or {}
    if mode == "votes":
        return float(max(1, _qwen_votes(cand) + _codet5_votes(cand)))
    if mode == "score":
        return max(0.01, _quality_score(cand) + 0.01)
    if mode == "flat":
        return 1.0
    rank_score = max(float(features.get("qwen_rank_score", 0.0)), float(features.get("codet5_rank_score", 0.0)))
    return math.exp(3.0 * rank_score)


def _ranked_source(candidates: list[Any], source: str) -> list[Any]:
    if source == "qwen":
        return [cand for cand in _rank(candidates, "qwen_soft") if cand.qwen is not None and not cand.rejected_by]
    if source == "codet5":
        return [cand for cand in _rank(candidates, "codet5_symbolic_vote") if cand.codet5 is not None and not cand.rejected_by]
    return [
        cand
        for cand in _rank(
            candidates,
            "symbolic_fusion",
            {"qwen_rank_score": 1.5, "codet5_rank_score": 1.0, "both_present": 0.2},
        )
        if not cand.rejected_by
    ]


def _consensus_candidates(
    ranked: list[Any],
    *,
    top_k: int,
    mode: str,
    min_group_size: int,
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[Any]] = defaultdict(list)
    for cand in ranked:
        if is_grid(cand.grid):
            groups[_shape(cand.grid)].append(cand)

    out: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for shape, group in groups.items():
        group = sorted(group, key=_quality_score, reverse=True)[:top_k]
        if len(group) < min_group_size:
            continue
        h, w = shape
        grid: list[list[int]] = []
        cell_agreement = 0.0
        for row_idx in range(h):
            row: list[int] = []
            for col_idx in range(w):
                counts: Counter[int] = Counter()
                for cand in group:
                    counts[int(cand.grid[row_idx][col_idx])] += _weight(cand, mode)
                total = sum(counts.values()) or 1.0
                color, votes = counts.most_common(1)[0]
                row.append(int(color))
                cell_agreement += float(votes) / float(total)
            grid.append(row)
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        weight_sum = sum(_weight(cand, mode) for cand in group)
        agreement = cell_agreement / max(1, h * w)
        out.append(
            {
                "grid": grid,
                "shape": list(shape),
                "group_size": len(group),
                "score": float(weight_sum * agreement / max(1, h * w)),
                "agreement": float(agreement),
                "weight_sum": float(weight_sum),
            }
        )
    return sorted(out, key=lambda row: (row["score"], row["agreement"], row["group_size"]), reverse=True)


def _dedupe_grids(grids: list[list[list[int]]]) -> list[list[list[int]]]:
    out: list[list[list[int]]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for grid in grids:
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        out.append(grid)
    return out


def _evaluate_method(
    pool: dict[str, list[Any]],
    solutions: dict[str, Any],
    *,
    source: str,
    top_k: int,
    mode: str,
    min_group_size: int,
    policy: str,
) -> dict[str, Any]:
    items = top1 = top2 = topmax = original_topmax = synthesized_exact = 0
    pix1_total = pix2_total = 0.0
    top2_solved: list[str] = []
    topmax_solved: list[str] = []
    synthesized_exact_keys: list[str] = []
    selected: dict[str, dict[str, Any]] = {}

    for task_key, candidates in pool.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        qwen_ranked = _rank(candidates, "qwen_soft")
        slot1 = qwen_ranked[0].grid if qwen_ranked else []
        source_ranked = _ranked_source(candidates, source)
        consensus = _consensus_candidates(
            source_ranked,
            top_k=top_k,
            mode=mode,
            min_group_size=min_group_size,
        )
        consensus_grids = [row["grid"] for row in consensus]
        qwen_grids = [cand.grid for cand in qwen_ranked[1:]]

        if policy == "consensus_only":
            slot2_pool = consensus_grids + qwen_grids
        elif policy == "qwen2_then_consensus":
            slot2_pool = qwen_grids[:1] + consensus_grids + qwen_grids[1:]
        else:
            slot2_pool = consensus_grids + qwen_grids[:1] + qwen_grids[1:]

        slot2_pool = [grid for grid in _dedupe_grids(slot2_pool) if grid != slot1]
        slot2 = slot2_pool[0] if slot2_pool else []

        is_top1 = slot1 == correct
        is_top2 = is_top1 or slot2 == correct
        original_has_exact = any(cand.grid == correct for cand in qwen_ranked) or any(
            cand.grid == correct for cand in source_ranked
        )
        consensus_has_exact = any(grid == correct for grid in consensus_grids)
        has_exact = original_has_exact or consensus_has_exact
        pix1 = rowwise_pixel_accuracy(slot1, correct) if is_grid(slot1) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(slot2, correct) if is_grid(slot2) else 0.0)

        items += 1
        top1 += int(is_top1)
        top2 += int(is_top2)
        original_topmax += int(original_has_exact)
        topmax += int(has_exact)
        synthesized_exact += int(consensus_has_exact)
        pix1_total += pix1
        pix2_total += pix2
        if is_top2:
            top2_solved.append(task_key)
        if has_exact:
            topmax_solved.append(task_key)
        if consensus_has_exact and not original_has_exact:
            synthesized_exact_keys.append(task_key)
        selected[task_key] = {
            "slot1_exact": bool(is_top1),
            "slot2_is_consensus": bool(slot2 in consensus_grids),
            "slot2_exact": bool(slot2 == correct),
            "slot2_shape": list(_shape(slot2)) if is_grid(slot2) else None,
            "best_consensus_exact": bool(consensus_has_exact),
            "best_consensus_score": consensus[0]["score"] if consensus else None,
            "consensus_count": len(consensus),
        }

    name = f"{source}_k{top_k}_{mode}_{policy}_ming{min_group_size}"
    return {
        "method": name,
        "source": source,
        "top_k": top_k,
        "mode": mode,
        "policy": policy,
        "min_group_size": min_group_size,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "original_top_max_count": original_topmax,
        "synthesized_exact_count": synthesized_exact,
        "pixel_top1": pix1_total / items if items else 0.0,
        "pixel_top2": pix2_total / items if items else 0.0,
        "top2_solved_keys": top2_solved,
        "topmax_solved_keys": topmax_solved,
        "synthesized_exact_new_keys": synthesized_exact_keys,
        "selected": selected,
    }


def _evaluate_agreement_hybrid(
    pool: dict[str, list[Any]],
    solutions: dict[str, Any],
    *,
    codet5_margin: float,
    codet5_min_agreement: float,
    min_group_size: int,
) -> dict[str, Any]:
    items = top1 = top2 = topmax = original_topmax = synthesized_exact = 0
    pix1_total = pix2_total = 0.0
    top2_solved: list[str] = []
    topmax_solved: list[str] = []
    synthesized_exact_keys: list[str] = []
    selected: dict[str, dict[str, Any]] = {}

    for task_key, candidates in pool.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        qwen_ranked = _rank(candidates, "qwen_soft")
        slot1 = qwen_ranked[0].grid if qwen_ranked else []
        qwen_source = _ranked_source(candidates, "qwen")
        codet5_source = _ranked_source(candidates, "codet5")
        qwen_consensus = _consensus_candidates(
            qwen_source,
            top_k=4,
            mode="rank",
            min_group_size=min_group_size,
        )
        codet5_consensus = _consensus_candidates(
            codet5_source,
            top_k=16,
            mode="votes",
            min_group_size=min_group_size,
        )

        options: list[tuple[str, list[list[int]], float]] = []
        if qwen_consensus:
            options.append(("qwen_consensus", qwen_consensus[0]["grid"], float(qwen_consensus[0]["agreement"])))
        if codet5_consensus and float(codet5_consensus[0]["agreement"]) >= codet5_min_agreement:
            options.append(
                (
                    "codet5_consensus",
                    codet5_consensus[0]["grid"],
                    float(codet5_consensus[0]["agreement"]) + codet5_margin,
                )
            )
        options.sort(key=lambda item: item[2], reverse=True)
        slot2_pool = [grid for _source, grid, _score in options] + [cand.grid for cand in qwen_ranked[1:]]
        slot2_pool = [grid for grid in _dedupe_grids(slot2_pool) if grid != slot1]
        slot2 = slot2_pool[0] if slot2_pool else []
        selected_source = next((source for source, grid, _score in options if grid == slot2), "qwen")

        consensus_grids = [row["grid"] for row in qwen_consensus] + [row["grid"] for row in codet5_consensus]
        is_top1 = slot1 == correct
        is_top2 = is_top1 or slot2 == correct
        original_has_exact = any(cand.grid == correct for cand in qwen_source) or any(cand.grid == correct for cand in codet5_source)
        consensus_has_exact = any(grid == correct for grid in consensus_grids)
        has_exact = original_has_exact or consensus_has_exact
        pix1 = rowwise_pixel_accuracy(slot1, correct) if is_grid(slot1) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(slot2, correct) if is_grid(slot2) else 0.0)

        items += 1
        top1 += int(is_top1)
        top2 += int(is_top2)
        original_topmax += int(original_has_exact)
        topmax += int(has_exact)
        synthesized_exact += int(consensus_has_exact)
        pix1_total += pix1
        pix2_total += pix2
        if is_top2:
            top2_solved.append(task_key)
        if has_exact:
            topmax_solved.append(task_key)
        if consensus_has_exact and not original_has_exact:
            synthesized_exact_keys.append(task_key)
        selected[task_key] = {
            "slot1_exact": bool(is_top1),
            "slot2_is_consensus": selected_source in {"qwen_consensus", "codet5_consensus"},
            "slot2_exact": bool(slot2 == correct),
            "slot2_shape": list(_shape(slot2)) if is_grid(slot2) else None,
            "selected_source": selected_source,
            "qwen_consensus_agreement": qwen_consensus[0]["agreement"] if qwen_consensus else None,
            "codet5_consensus_agreement": codet5_consensus[0]["agreement"] if codet5_consensus else None,
        }

    margin_label = str(codet5_margin).replace("-", "m").replace(".", "p")
    agree_label = str(codet5_min_agreement).replace(".", "p")
    return {
        "method": f"hybrid_agreement_q4rank_c16votes_m{margin_label}_min{agree_label}_ming{min_group_size}",
        "source": "hybrid_agreement",
        "top_k": 0,
        "mode": "agreement",
        "policy": "agreement_gate",
        "min_group_size": min_group_size,
        "codet5_margin": codet5_margin,
        "codet5_min_agreement": codet5_min_agreement,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "original_top_max_count": original_topmax,
        "synthesized_exact_count": synthesized_exact,
        "pixel_top1": pix1_total / items if items else 0.0,
        "pixel_top2": pix2_total / items if items else 0.0,
        "top2_solved_keys": top2_solved,
        "topmax_solved_keys": topmax_solved,
        "synthesized_exact_new_keys": synthesized_exact_keys,
        "selected": selected,
    }


def _baseline_qwen(pool: dict[str, list[Any]], solutions: dict[str, Any]) -> dict[str, Any]:
    row = _evaluate_method(
        pool,
        solutions,
        source="qwen",
        top_k=2,
        mode="rank",
        min_group_size=999999,
        policy="qwen2_then_consensus",
    )
    row["method"] = "qwen_soft"
    return row


def _method_grid() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for source in ("qwen", "codet5", "union"):
        for top_k in (4, 8, 16, 32, 64):
            for mode in ("rank", "score", "votes", "flat"):
                for min_group_size in (2, 3):
                    specs.append(
                        {
                            "source": source,
                            "top_k": top_k,
                            "mode": mode,
                            "min_group_size": min_group_size,
                            "policy": "consensus_then_qwen2",
                        }
                    )
    return specs


def _agreement_grid() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for codet5_margin in (-0.10, -0.05, 0.0, 0.03, 0.05, 0.08, 0.10):
        for codet5_min_agreement in (0.0, 0.85, 0.90, 0.92, 0.95):
            for min_group_size in (2, 3):
                specs.append(
                    {
                        "codet5_margin": codet5_margin,
                        "codet5_min_agreement": codet5_min_agreement,
                        "min_group_size": min_group_size,
                    }
                )
    return specs


def _leave_one_task_selector(rows: list[dict[str, Any]], baseline: dict[str, Any], task_keys: list[str]) -> dict[str, Any]:
    candidate_rows = [baseline] + rows
    top1 = top2 = topmax = items = 0
    pix1 = pix2 = 0.0
    selected_methods: Counter[str] = Counter()
    solved: list[str] = []
    for holdout in task_keys:
        best: dict[str, Any] | None = None
        best_key: tuple[float, float, float] | None = None
        train_keys = [key for key in task_keys if key != holdout]
        for row in candidate_rows:
            train_top2 = sum(1 for key in train_keys if key in row["top2_solved_keys"])
            train_top1 = sum(1 for key in train_keys if row["selected"][key]["slot1_exact"])
            train_pix = 0.0
            # Use global pixel as a stable tie-breaker. Exact top2 is the primary objective.
            train_pix = row["pixel_top2"]
            key_tuple = (float(train_top2), float(train_top1), float(train_pix))
            if best_key is None or key_tuple > best_key:
                best_key = key_tuple
                best = row
        assert best is not None
        selected_methods[best["method"]] += 1
        task_top1 = bool(best["selected"][holdout]["slot1_exact"])
        task_top2 = holdout in best["top2_solved_keys"]
        task_topmax = holdout in best["topmax_solved_keys"]
        # Pixel is not stored per task in the compact rows; exact counts are the useful CV signal here.
        items += 1
        top1 += int(task_top1)
        top2 += int(task_top2)
        topmax += int(task_topmax)
        if task_top2:
            solved.append(holdout)
        pix1 += baseline["pixel_top1"]
        pix2 += best["pixel_top2"]
    return {
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "pixel_top1_proxy": pix1 / items if items else 0.0,
        "pixel_top2_proxy": pix2 / items if items else 0.0,
        "top2_solved_keys": solved,
        "selected_methods": dict(selected_methods.most_common()),
    }


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"selected", "top2_solved_keys", "topmax_solved_keys"}}


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "consensus_synthesis_analysis.json").write_text(json.dumps(payload, indent=2))
    lines = [
        "# Qwen + CodeT5 Consensus Synthesis",
        "",
        "Pixel-majority consensus grids synthesized from saved candidates only. No GPU generation was run.",
        "",
        "## Baseline",
        "",
        f"- Qwen soft: {payload['baseline']['top1_count']}/{payload['baseline']['items']} top1, "
        f"{payload['baseline']['top2_count']}/{payload['baseline']['items']} top2, "
        f"{payload['baseline']['top_max_count']}/{payload['baseline']['items']} top-max, "
        f"pixel top2 {payload['baseline']['pixel_top2']:.4f}.",
        "",
        "## Best Consensus Methods",
        "",
        "| Method | Top1 | Top2 | Top-max | Original top-max | Synth exact | Pixel top2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["best_methods"][:16]:
        lines.append(
            f"| {row['method']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
            f"{row['top_max_count']}/{row['items']} | {row['original_top_max_count']}/{row['items']} | "
            f"{row['synthesized_exact_count']} | {row['pixel_top2']:.4f} |"
        )
    loo = payload["leave_one_task_selector"]
    lines.extend(
        [
            "",
            "## Leave-One-Task Selector",
            "",
            f"Top2 {loo['top2_count']}/{loo['items']}; selected methods: `{loo['selected_methods']}`.",
            "",
            "## Best Method Delta",
            "",
        ]
    )
    delta = payload["best_delta"]
    lines.append(f"- Gains over Qwen top2: {', '.join(delta['gains']) or 'none'}.")
    lines.append(f"- Losses vs Qwen top2: {', '.join(delta['losses']) or 'none'}.")
    lines.append(f"- Synthesized exact grids not present in the original union pool: {', '.join(delta['new_exact_synthesized']) or 'none'}.")
    if payload.get("best_no_loss_delta"):
        no_loss = payload["best_no_loss_delta"]
        lines.append(
            f"- Best no-loss method: `{no_loss['method']}` with "
            f"{no_loss['top2_count']}/{payload['baseline']['items']} top2; "
            f"gains {', '.join(no_loss['gains']) or 'none'}."
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- Consensus synthesis is a candidate-generation step, not just reranking, so it can raise top-max when the pixel majority is exact.")
    lines.append("- The best current result is still small, but it gives us a concrete path for near-miss tasks where many candidates share the right shape.")
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-root", type=Path, default=DEFAULT_QWEN_ROOT)
    parser.add_argument("--codet5-cache", type=Path, default=DEFAULT_CODET5_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    args = parser.parse_args()

    pool, solutions = _load_pool(args.qwen_root, args.codet5_cache, args.symbolic_rules)
    baseline = _baseline_qwen(pool, solutions)
    rows = [
        _evaluate_method(pool, solutions, **spec)
        for spec in _method_grid()
    ]
    rows.extend(_evaluate_agreement_hybrid(pool, solutions, **spec) for spec in _agreement_grid())
    rows.sort(key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"], row["top_max_count"]), reverse=True)
    best = rows[0]
    baseline_solved = set(baseline["top2_solved_keys"])
    best_solved = set(best["top2_solved_keys"])
    no_loss_rows = []
    for row in rows:
        solved = set(row["top2_solved_keys"])
        if not baseline_solved - solved:
            no_loss_rows.append(row)
    best_no_loss = no_loss_rows[0] if no_loss_rows else None
    task_keys = sorted(pool, key=lambda key: int(key.split("_")[1]) if key.startswith("task_") else 10**9)
    payload = {
        "inputs": {
            "qwen_root": str(args.qwen_root),
            "codet5_cache": str(args.codet5_cache),
            "symbolic_rules": args.symbolic_rules,
        },
        "baseline": _strip(baseline),
        "best_methods": [_strip(row) for row in rows[:40]],
        "leave_one_task_selector": _leave_one_task_selector(rows[:40], baseline, task_keys),
        "best_delta": {
            "method": best["method"],
            "gains": sorted(best_solved - baseline_solved),
            "losses": sorted(baseline_solved - best_solved),
            "new_exact_synthesized": sorted(best["synthesized_exact_new_keys"]),
        },
        "best_no_loss_delta": None
        if best_no_loss is None
        else {
            "method": best_no_loss["method"],
            "top2_count": best_no_loss["top2_count"],
            "gains": sorted(set(best_no_loss["top2_solved_keys"]) - baseline_solved),
            "new_exact_synthesized": sorted(best_no_loss["synthesized_exact_new_keys"]),
        },
    }
    _write_report(args.output_dir, payload)
    for row in payload["best_methods"][:10]:
        print(
            f"{row['method']}: top1={row['top1_count']}/{row['items']} "
            f"top2={row['top2_count']}/{row['items']} topmax={row['top_max_count']}/{row['items']} "
            f"pix2={row['pixel_top2']:.4f}"
        )
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
