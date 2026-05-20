#!/usr/bin/env python3
"""Ablate Qwen-only consensus synthesis on saved NVARC notebook outputs."""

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

from scripts.analyze_nvarc_qwen2b_rerank_cv import (  # noqa: E402
    DEFAULT_ROOT,
    NvarcCandidate,
    _base_order,
    _discover_run_dirs,
    _load_json,
    _load_run_candidates,
    _rank_candidates,
    _shape,
    _union_candidate_pools,
)
from scripts.posthoc_codet5_likelihood_rerank import _solution_for_task_key  # noqa: E402
from src.modules.grid_utils import is_grid  # noqa: E402
from src.modules.scoring import rowwise_pixel_accuracy  # noqa: E402


DEFAULT_OUTPUT = Path("reports/qwen4b_only_consensus_ablation")


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _dedupe_grids(grids: list[list[list[int]]]) -> list[list[list[int]]]:
    out: list[list[list[int]]] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for grid in grids:
        if not is_grid(grid):
            continue
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        out.append(grid)
    return out


def _rank_score(cand: NvarcCandidate) -> float:
    return 1.0 - float(cand.features.get("kgmon_rank_pct", 1.0))


def _quality_score(cand: NvarcCandidate) -> float:
    return _rank_score(cand)


def _weight(cand: NvarcCandidate, mode: str) -> float:
    if mode == "flat":
        return 1.0
    if mode == "votes":
        return float(max(1, cand.votes, len(cand.samples)))
    if mode == "score":
        return max(0.01, _quality_score(cand) + 0.01)
    return math.exp(3.0 * _rank_score(cand))


def _consensus_candidates(
    ranked: list[NvarcCandidate],
    *,
    top_k: int,
    weight_mode: str,
    min_group_size: int,
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[NvarcCandidate]] = defaultdict(list)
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
                    counts[int(cand.grid[row_idx][col_idx])] += _weight(cand, weight_mode)
                total = sum(counts.values()) or 1.0
                color, winning_weight = counts.most_common(1)[0]
                row.append(int(color))
                cell_agreement += float(winning_weight) / float(total)
            grid.append(row)
        key = _grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        agreement = cell_agreement / max(1, h * w)
        weight_sum = sum(_weight(cand, weight_mode) for cand in group)
        out.append(
            {
                "grid": grid,
                "shape": list(shape),
                "group_size": len(group),
                "agreement": float(agreement),
                "score": float(weight_sum * agreement / max(1, h * w)),
            }
        )
    return sorted(out, key=lambda row: (row["score"], row["agreement"], row["group_size"]), reverse=True)


def _baseline_attempts(candidates: list[NvarcCandidate]) -> list[list[list[int]]]:
    return [cand.grid for cand in _base_order(candidates, "kgmon")]


def _consensus_attempts(
    candidates: list[NvarcCandidate],
    *,
    top_k: int,
    min_group_size: int,
    weight_mode: str,
    min_agreement: float,
    exclude_symbolic_rejected: bool,
) -> tuple[list[list[list[int]]], list[dict[str, Any]], dict[str, Any]]:
    if not candidates:
        return [], [], {"slot2_source": "none"}

    ranked_all = _base_order(candidates, "kgmon")
    pool = [cand for cand in ranked_all if not cand.rejected_by] if exclude_symbolic_rejected else list(ranked_all)
    if not pool:
        pool = list(ranked_all)
    ranked_pool = _base_order(pool, "kgmon")
    vote_ranked = _base_order(candidates, "vote")

    slot1 = ranked_all[0].grid
    consensus = _consensus_candidates(
        ranked_pool,
        top_k=top_k,
        weight_mode=weight_mode,
        min_group_size=min_group_size,
    )
    eligible = [row for row in consensus if float(row["agreement"]) >= min_agreement]
    ranked_grids = (
        [slot1]
        + [row["grid"] for row in eligible]
        + [cand.grid for cand in ranked_pool if cand.grid != slot1]
        + [cand.grid for cand in ranked_all[1:]]
        + [cand.grid for cand in vote_ranked]
    )
    attempts = _dedupe_grids(ranked_grids)
    info = {
        "slot2_source": "qwen_consensus" if len(attempts) > 1 and eligible and attempts[1] == eligible[0]["grid"] else "fallback",
        "consensus_count": len(consensus),
        "eligible_consensus_count": len(eligible),
        "best_consensus_agreement": consensus[0]["agreement"] if consensus else None,
        "best_consensus_group_size": consensus[0]["group_size"] if consensus else None,
    }
    return attempts, consensus, info


def _pixel2(attempt_1: list[list[int]], attempt_2: list[list[int]], correct: list[list[int]]) -> float:
    pix1 = rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
    pix2 = rowwise_pixel_accuracy(attempt_2, correct) if is_grid(attempt_2) else 0.0
    return max(pix1, pix2)


def _evaluate_config(
    per_key_candidates: dict[str, list[NvarcCandidate]],
    solutions: dict[str, Any],
    *,
    label: str,
    top_k: int | None = None,
    min_group_size: int | None = None,
    weight_mode: str | None = None,
    min_agreement: float | None = None,
    exclude_symbolic_rejected: bool = True,
    baseline: bool = False,
) -> dict[str, Any]:
    items = top1 = top2 = topmax = original_topmax = synthesized_exact = 0
    pix1_total = pix2_total = 0.0
    solved: list[str] = []
    topmax_keys: list[str] = []
    synthesized_exact_keys: list[str] = []
    slot2_sources: Counter[str] = Counter()
    selected: dict[str, Any] = {}

    for task_key, candidates in per_key_candidates.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        if baseline:
            attempts = _baseline_attempts(candidates)
            consensus: list[dict[str, Any]] = []
            info = {"slot2_source": "baseline"}
        else:
            assert top_k is not None and min_group_size is not None and weight_mode is not None and min_agreement is not None
            attempts, consensus, info = _consensus_attempts(
                candidates,
                top_k=top_k,
                min_group_size=min_group_size,
                weight_mode=weight_mode,
                min_agreement=min_agreement,
                exclude_symbolic_rejected=exclude_symbolic_rejected,
            )
        while len(attempts) < 2:
            attempts.append([])
        attempt_1, attempt_2 = attempts[0], attempts[1]
        original_has_exact = any(cand.grid == correct for cand in candidates)
        consensus_has_exact = any(row["grid"] == correct for row in consensus)
        has_exact = original_has_exact or consensus_has_exact
        is_top1 = attempt_1 == correct
        is_top2 = is_top1 or attempt_2 == correct

        items += 1
        top1 += int(is_top1)
        top2 += int(is_top2)
        original_topmax += int(original_has_exact)
        topmax += int(has_exact)
        synthesized_exact += int(consensus_has_exact and not original_has_exact)
        pix1_total += rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
        pix2_total += _pixel2(attempt_1, attempt_2, correct)
        if is_top2:
            solved.append(task_key)
        if has_exact:
            topmax_keys.append(task_key)
        if consensus_has_exact and not original_has_exact:
            synthesized_exact_keys.append(task_key)
        slot2_sources[str(info.get("slot2_source", "unknown"))] += 1
        selected[task_key] = {
            "top1": bool(is_top1),
            "top2": bool(is_top2),
            "topmax": bool(has_exact),
            "original_topmax": bool(original_has_exact),
            "synthesized_exact": bool(consensus_has_exact and not original_has_exact),
            "slot2_source": info.get("slot2_source"),
            "best_consensus_agreement": info.get("best_consensus_agreement"),
            "best_consensus_group_size": info.get("best_consensus_group_size"),
            "consensus_count": info.get("consensus_count", 0),
            "eligible_consensus_count": info.get("eligible_consensus_count", 0),
        }

    return {
        "method": label,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "original_top_max_count": original_topmax,
        "synthesized_exact_new_count": synthesized_exact,
        "pixel_top1": pix1_total / items if items else 0.0,
        "pixel_top2": pix2_total / items if items else 0.0,
        "top2_solved_keys": solved,
        "topmax_solved_keys": topmax_keys,
        "synthesized_exact_new_keys": synthesized_exact_keys,
        "slot2_sources": dict(slot2_sources),
        "selected": selected,
        "config": {
            "top_k": top_k,
            "min_group_size": min_group_size,
            "weight_mode": weight_mode,
            "min_agreement": min_agreement,
            "exclude_symbolic_rejected": exclude_symbolic_rejected,
        },
    }


def _grid_configs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for top_k in (4, 8, 16):
        for min_group_size in (2, 3):
            for weight_mode in ("rank", "votes", "flat", "score"):
                for min_agreement in (0.0, 0.6, 0.7, 0.8, 0.9):
                    out.append(
                        {
                            "top_k": top_k,
                            "min_group_size": min_group_size,
                            "weight_mode": weight_mode,
                            "min_agreement": min_agreement,
                            "exclude_symbolic_rejected": True,
                        }
                    )
    return out


def _label(cfg: dict[str, Any]) -> str:
    agreement = str(cfg["min_agreement"]).replace(".", "p")
    return f"k{cfg['top_k']}_g{cfg['min_group_size']}_{cfg['weight_mode']}_a{agreement}"


def _evaluate_pool(per_key_candidates: dict[str, list[NvarcCandidate]], solutions: dict[str, Any]) -> dict[str, Any]:
    baseline = _evaluate_config(per_key_candidates, solutions, label="baseline_kgmon", baseline=True)
    rows = [baseline]
    for cfg in _grid_configs():
        rows.append(_evaluate_config(per_key_candidates, solutions, label=_label(cfg), **cfg))
    rows_sorted = sorted(rows[1:], key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)
    for row in rows_sorted:
        row["top2_gain_vs_baseline"] = row["top2_count"] - baseline["top2_count"]
        row["top2_gains"] = sorted(set(row["top2_solved_keys"]) - set(baseline["top2_solved_keys"]))
        row["top2_losses"] = sorted(set(baseline["top2_solved_keys"]) - set(row["top2_solved_keys"]))
    return {
        "baseline": baseline,
        "best": rows_sorted[:30],
        "all": [baseline] + rows_sorted,
    }


def _aggregate_runs(run_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in run_results:
        for row in run["results"]["all"]:
            by_method[row["method"]].append(row)
    out: list[dict[str, Any]] = []
    for method, rows in by_method.items():
        items = sum(row["items"] for row in rows)
        out.append(
            {
                "method": method,
                "runs": len(rows),
                "items": items,
                "top1_count": sum(row["top1_count"] for row in rows),
                "top2_count": sum(row["top2_count"] for row in rows),
                "top_max_count": sum(row["top_max_count"] for row in rows),
                "original_top_max_count": sum(row["original_top_max_count"] for row in rows),
                "synthesized_exact_new_count": sum(row["synthesized_exact_new_count"] for row in rows),
                "pixel_top1": sum(row["pixel_top1"] * row["items"] for row in rows) / items if items else 0.0,
                "pixel_top2": sum(row["pixel_top2"] * row["items"] for row in rows) / items if items else 0.0,
            }
        )
    return sorted(out, key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qwen_only_consensus_ablation.json").write_text(json.dumps(payload, indent=2))

    lines: list[str] = [
        "# Qwen-Only Consensus Ablation",
        "",
        "CPU-only postprocessing over saved NVARC notebook candidate pools. No GPU generation was run.",
        "",
        "## Aggregate Across Runs",
        "",
        "| Method | Runs | Top1 | Top2 | Top-max | Synth-new | Pixel top2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["aggregate"][:20]:
        lines.append(
            f"| {row['method']} | {row['runs']} | {row['top1_count']}/{row['items']} | "
            f"{row['top2_count']}/{row['items']} | {row['top_max_count']}/{row['items']} | "
            f"{row['synthesized_exact_new_count']} | {row['pixel_top2']:.4f} |"
        )

    if payload.get("union"):
        union = payload["union"]
        lines.extend(
            [
                "",
                "## Cross-Run Union",
                "",
                "| Method | Top1 | Top2 | Top-max | Orig top-max | Synth-new | Pixel top2 | Slot2 sources |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in [union["baseline"]] + union["best"][:12]:
            lines.append(
                f"| {row['method']} | {row['top1_count']}/{row['items']} | {row['top2_count']}/{row['items']} | "
                f"{row['top_max_count']}/{row['items']} | {row['original_top_max_count']}/{row['items']} | "
                f"{row['synthesized_exact_new_count']} | {row['pixel_top2']:.4f} | `{row['slot2_sources']}` |"
            )

    lines.extend(["", "## Per Run", ""])
    for run in payload["runs"]:
        baseline = run["results"]["baseline"]
        best = run["results"]["best"][0]
        lines.append(
            f"- `{run['label']}`: baseline {baseline['top2_count']}/{baseline['items']} top2, "
            f"best `{best['method']}` {best['top2_count']}/{best['items']} top2 "
            f"(gain {best['top2_gain_vs_baseline']:+d}; gains {best.get('top2_gains', [])}; "
            f"losses {best.get('top2_losses', [])})."
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Consensus synthesis preserves the original kgmon top candidate as attempt 1.",
            "- A top2 gain means the synthesized same-shape pixel-majority grid or its ordering improved attempt 2.",
            "- A synthesized-new top-max gain means consensus created an exact grid not present in the original raw candidate pool.",
            "- Prefer settings with positive top2 gain and no losses over settings with only pixel accuracy gains.",
            "",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--run-dir", action="append", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    parser.add_argument("--union", action="store_true", help="Also evaluate the cross-run union candidate pool.")
    args = parser.parse_args()

    run_dirs = args.run_dir or _discover_run_dirs(args.root)
    if not run_dirs:
        raise SystemExit("No run dirs found.")

    runs: list[dict[str, Any]] = []
    run_pools: list[dict[str, list[NvarcCandidate]]] = []
    first_challenges: dict[str, Any] | None = None
    first_solutions: dict[str, Any] | None = None
    for run_dir in run_dirs:
        summary = _load_json(run_dir / "summary.json")
        challenges = _load_json(Path(summary["data_path"]))
        solutions = _load_json(Path(summary["solutions_path"]))
        if first_challenges is None:
            first_challenges = challenges
            first_solutions = solutions
        candidates, summary = _load_run_candidates(run_dir, challenges, symbolic_rules=args.symbolic_rules)
        run_pools.append(candidates)
        results = _evaluate_pool(candidates, solutions)
        best = results["best"][0]
        baseline = results["baseline"]
        label = run_dir.parent.name
        print(
            f"{label}: baseline={baseline['top2_count']}/{baseline['items']} "
            f"best={best['method']} {best['top2_count']}/{best['items']} "
            f"gain={best['top2_gain_vs_baseline']:+d}"
        )
        runs.append(
            {
                "label": label,
                "run_dir": str(run_dir),
                "summary_score": summary.get("score"),
                "model_path": summary.get("model_path"),
                "task_ids": summary.get("task_ids"),
                "results": results,
            }
        )

    union_results = None
    if args.union and first_challenges is not None and first_solutions is not None:
        union_pool = _union_candidate_pools(run_pools, first_challenges, symbolic_rules=args.symbolic_rules)
        union_results = _evaluate_pool(union_pool, first_solutions)
        print(
            f"union: baseline={union_results['baseline']['top2_count']}/{union_results['baseline']['items']} "
            f"best={union_results['best'][0]['method']} {union_results['best'][0]['top2_count']}/{union_results['best'][0]['items']}"
        )

    payload = {
        "inputs": {
            "root": str(args.root),
            "run_dirs": [str(path) for path in run_dirs],
            "symbolic_rules": args.symbolic_rules,
            "union": args.union,
        },
        "aggregate": _aggregate_runs(runs),
        "union": union_results,
        "runs": runs,
    }
    _write_report(args.output_dir, payload)
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
