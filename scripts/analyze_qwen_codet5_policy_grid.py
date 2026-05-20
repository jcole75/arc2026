#!/usr/bin/env python3
"""Grid-search simple slot-2 policies over saved Qwen + CodeT5 candidates."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import permutations
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_qwen_codet5_consensus_synthesis import _consensus_candidates, _ranked_source
from scripts.analyze_qwen_codet5_slot2_selector import DEFAULT_QWEN_ROOT, _load_pool
from scripts.analyze_qwen_codet5_union import _rank, _rank_slot2_diverse
from scripts.posthoc_codet5_likelihood_rerank import _solution_for_task_key
from src.modules.grid_utils import is_grid
from src.modules.scoring import rowwise_pixel_accuracy


DEFAULT_CODET5_CACHE = Path("reports/codet5_large_rerank_hard100_ttt10k_airv5k_bf16_b8_power220/candidate_table_cache.pkl")
DEFAULT_OUTPUT = Path("reports/qwen_codet5_policy_grid")
FUSION_WEIGHTS = {
    "qwen_rank_score": 1.0,
    "codet5_rank_score": 1.0,
    "both_present": 0.0,
    "soft_fixed_color_count_ratio": -0.25,
}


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


def _one_grid(grid: list[list[int]] | None) -> list[list[list[int]]]:
    return [grid] if is_grid(grid) else []


def _build_components(candidates: list[Any]) -> dict[str, Any]:
    qwen_ranked = _rank(candidates, "qwen_soft")
    codet5_ranked = _rank(candidates, "codet5_symbolic_vote")
    fusion_diverse = _rank_slot2_diverse(candidates, FUSION_WEIGHTS)
    qwen_source = _ranked_source(candidates, "qwen")
    codet5_source = _ranked_source(candidates, "codet5")
    consensus_sources = {
        "qcons4v": _consensus_candidates(qwen_source, top_k=4, mode="votes", min_group_size=2),
        "qcons8v": _consensus_candidates(qwen_source, top_k=8, mode="votes", min_group_size=2),
        "qcons8r": _consensus_candidates(qwen_source, top_k=8, mode="rank", min_group_size=2),
        "ccons4f": _consensus_candidates(codet5_source, top_k=4, mode="flat", min_group_size=2),
        "ccons4v": _consensus_candidates(codet5_source, top_k=4, mode="votes", min_group_size=2),
        "ccons8v": _consensus_candidates(codet5_source, top_k=8, mode="votes", min_group_size=2),
    }
    components: dict[str, list[list[list[int]]]] = {
        "q2": _one_grid(qwen_ranked[1].grid if len(qwen_ranked) > 1 else None),
        "q3": _one_grid(qwen_ranked[2].grid if len(qwen_ranked) > 2 else None),
        "q4": _one_grid(qwen_ranked[3].grid if len(qwen_ranked) > 3 else None),
        "c1": _one_grid(codet5_ranked[0].grid if codet5_ranked else None),
        "c2": _one_grid(codet5_ranked[1].grid if len(codet5_ranked) > 1 else None),
        "c4": _one_grid(codet5_ranked[3].grid if len(codet5_ranked) > 3 else None),
        "fusion2div": _one_grid(fusion_diverse[1].grid if len(fusion_diverse) > 1 else None),
    }
    agreements: dict[str, float | None] = {}
    for name, rows in consensus_sources.items():
        agreements[name] = float(rows[0]["agreement"]) if rows else None
        components[name] = _one_grid(rows[0]["grid"] if rows else None)
        for threshold in (0.88, 0.90, 0.92, 0.94, 0.96, 0.98):
            suffix = f"{threshold:.2f}".rstrip("0").rstrip(".")
            components[f"{name}@{suffix}"] = _one_grid(
                rows[0]["grid"] if rows and float(rows[0]["agreement"]) >= threshold else None
            )
    return {
        "qwen_ranked": qwen_ranked,
        "candidates": candidates,
        "components": components,
        "agreements": agreements,
    }


def _policy_specs() -> list[tuple[str, ...]]:
    specs: list[tuple[str, ...]] = []
    primary = ("ccons4f", "ccons4v", "ccons8v", "qcons8v", "qcons4v", "qcons8r", "c1", "fusion2div", "c4", "q3")
    for name in primary:
        specs.append((name,))
    specs.extend(permutations(primary, 2))

    thresholds = ("0.88", "0.9", "0.92", "0.94", "0.96", "0.98")
    q_thresholded = [f"qcons8v@{value}" for value in thresholds] + [f"qcons4v@{value}" for value in thresholds]
    c_thresholded = ["ccons4f"] + [f"ccons4f@{value}" for value in thresholds] + ["c1", "fusion2div"]
    for q_name in q_thresholded:
        for c_name in c_thresholded:
            specs.append((q_name, c_name))
            specs.append((c_name, q_name))
    return sorted(set(specs))


def _evaluate_policy(
    name: str,
    sequence: tuple[str, ...],
    cache_by_key: dict[str, dict[str, Any]],
    solutions: dict[str, Any],
) -> dict[str, Any]:
    items = top1 = top2 = topmax = 0
    pixel_top1 = pixel_top2 = 0.0
    top2_solved: list[str] = []
    topmax_solved: list[str] = []
    selected: dict[str, dict[str, Any]] = {}

    for task_key, cached in cache_by_key.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        qwen_ranked = cached["qwen_ranked"]
        slot1 = qwen_ranked[0].grid if qwen_ranked else []
        slot1_key = _grid_key(slot1) if is_grid(slot1) else ()
        component_grids: list[tuple[str, list[list[int]]]] = []
        for component in sequence:
            for grid in cached["components"].get(component, []):
                component_grids.append((component, grid))
        for grid in cached["components"].get("q2", []):
            component_grids.append(("q2_fallback", grid))

        seen: set[tuple[tuple[int, ...], ...]] = set()
        slot2: list[list[int]] = []
        slot2_source = "none"
        for component, grid in component_grids:
            if not is_grid(grid):
                continue
            key = _grid_key(grid)
            if key == slot1_key or key in seen:
                continue
            seen.add(key)
            slot2 = grid
            slot2_source = component
            break

        is_top1 = slot1 == correct
        is_top2 = is_top1 or slot2 == correct
        original_has_exact = any(cand.grid == correct for cand in cached["candidates"])
        pix1 = rowwise_pixel_accuracy(slot1, correct) if is_grid(slot1) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(slot2, correct) if is_grid(slot2) else 0.0)

        items += 1
        top1 += int(is_top1)
        top2 += int(is_top2)
        topmax += int(original_has_exact)
        pixel_top1 += pix1
        pixel_top2 += pix2
        if is_top2:
            top2_solved.append(task_key)
        if original_has_exact:
            topmax_solved.append(task_key)
        selected[task_key] = {
            "slot1_exact": bool(is_top1),
            "slot2_exact": bool(slot2 == correct),
            "slot2_source": slot2_source,
            "top2": bool(is_top2),
        }

    return {
        "method": name,
        "sequence": list(sequence),
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "pixel_top1": pixel_top1 / items if items else 0.0,
        "pixel_top2": pixel_top2 / items if items else 0.0,
        "top2_solved_keys": top2_solved,
        "topmax_solved_keys": topmax_solved,
        "selected": selected,
    }


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"selected", "top2_solved_keys", "topmax_solved_keys"}}


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "policy_grid_analysis.json").write_text(json.dumps(payload, indent=2))

    baseline = payload["baseline"]
    best = payload.get("best_no_loss") or (payload.get("best_methods") or [{}])[0]
    best_sequence = best.get("sequence") or []
    component_summary = ", ".join(str(item) for item in best_sequence) or "no extra component"
    gains = ", ".join(best.get("gains") or []) or "none"
    losses = ", ".join(best.get("losses") or []) or "none"
    lines = [
        "# Qwen + CodeT5 Policy Grid",
        "",
        "CPU-only slot-2 policy search over saved Qwen and CodeT5 candidates.",
        "",
        "## Baseline",
        "",
        f"- Qwen top1/top2 baseline: {baseline['top1_count']}/{baseline['items']} top1, "
        f"{baseline['top2_count']}/{baseline['items']} top2. The full union candidate pool has top-max "
        f"{baseline['top_max_count']}/{baseline['items']}, "
        f"pixel top2 {baseline['pixel_top2']:.4f}.",
        "",
        "## Best Policies",
        "",
        "| Method | Sequence | Top1 | Top2 | Top-max | Pixel top2 | Gains | Losses |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in payload["best_methods"][:20]:
        lines.append(
            f"| {row['method']} | `{row['sequence']}` | {row['top1_count']}/{row['items']} | "
            f"{row['top2_count']}/{row['items']} | {row['top_max_count']}/{row['items']} | "
            f"{row['pixel_top2']:.4f} | {', '.join(row['gains']) or '-'} | {', '.join(row['losses']) or '-'} |"
        )
    lines.extend(
        [
            "",
            "## Best No-Loss Policy",
            "",
            f"- `{best['method']}` reaches {best['top2_count']}/{best['items']} top2.",
            f"- Sequence: `{best_sequence}`.",
            f"- Gains over Qwen: {gains}.",
            f"- Losses versus Qwen: {losses}.",
            "",
            "## Interpretation",
            "",
            f"- The policy keeps the Qwen-ranked attempt 1 and uses `{component_summary}` before falling back to Qwen attempt 2.",
            f"- This recovers {gains} versus the Qwen top2 baseline and loses {losses}.",
            "- This is still posthoc-selected on hard100, so it should be cross-checked on another split before treating it as submission-safe.",
            "",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-root", type=Path, default=DEFAULT_QWEN_ROOT)
    parser.add_argument("--codet5-cache", type=Path, default=DEFAULT_CODET5_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    args = parser.parse_args()

    pool, solutions = _load_pool(args.qwen_root, args.codet5_cache, args.symbolic_rules)
    cache_by_key = {task_key: _build_components(candidates) for task_key, candidates in pool.items()}
    baseline = _evaluate_policy("qwen2_baseline", ("q2",), cache_by_key, solutions)
    baseline_solved = set(baseline["top2_solved_keys"])

    rows: list[dict[str, Any]] = []
    for sequence in _policy_specs():
        method = "__".join(sequence)
        row = _evaluate_policy(method, sequence, cache_by_key, solutions)
        solved = set(row["top2_solved_keys"])
        row["gains"] = sorted(solved - baseline_solved)
        row["losses"] = sorted(baseline_solved - solved)
        rows.append(row)
    rows.sort(key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)
    no_loss_rows = [row for row in rows if not row["losses"]]
    payload = {
        "inputs": {
            "qwen_root": str(args.qwen_root),
            "codet5_cache": str(args.codet5_cache),
            "symbolic_rules": args.symbolic_rules,
        },
        "baseline": _strip(baseline),
        "best_methods": [_strip(row) | {"gains": row["gains"], "losses": row["losses"]} for row in rows[:40]],
        "best_no_loss": (_strip(no_loss_rows[0]) | {"gains": no_loss_rows[0]["gains"], "losses": no_loss_rows[0]["losses"]}) if no_loss_rows else None,
    }
    _write_report(args.output_dir, payload)
    for row in rows[:12]:
        print(
            f"{row['method']}: top1={row['top1_count']}/{row['items']} "
            f"top2={row['top2_count']}/{row['items']} pix2={row['pixel_top2']:.4f} "
            f"gains={row['gains']} losses={row['losses']}"
        )
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
