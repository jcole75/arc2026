#!/usr/bin/env python3
"""Analyze label-free top-2 ensembles across saved Qwen ARC15 runs.

The normal ensemble uses only candidate grids and run identities.  Gold grids
are used only for evaluation and for the explicitly diagnostic oracle-union
metric.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


EVAL_DIR = Path("/media/jcole75/8T/arc2026-models/qwen38/eval")
DEFAULT_OUTPUT = EVAL_DIR / "qwen38_arc15_ensemble_analysis"

# Higher-scoring complete runs first.  This priority is only a deterministic
# tie-break; it does not use labels.
SOURCE_FILES = {
    "airv4": "arc15_hard10_qwen38_27b_xhigh_tools_airv4.items.json",
    "v3": "arc15_hard10_qwen38_27b_adaptive_v3.items.json",
    "model_airv": "arc15_hard10_qwen38_27b_xhigh_tools_model_airv.items.json",
    "standard": "arc15_hard10_qwen38_27b_xhigh_tools_standard.items.json",
    "medium": "arc15_hard10_qwen38_27b_medium_budget8192.items.json",
    "low": "arc15_hard10_qwen38_27b_low_budget1536.items.json",
    "compact": "arc15_hard10_qwen38_27b_xhigh_compact_budget16384.items.json",
    "tools": "arc15_hard10_qwen38_27b_xhigh_tools.items.json",
    "baseline": "arc15_hard10_qwen38_27b.items.json",
}
PRIORITY = list(SOURCE_FILES)


def fingerprint(grid: Any) -> str:
    return json.dumps(grid, separators=(",", ":"), ensure_ascii=False)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def grid_cell_stats(grid: Any, gold: Any) -> tuple[int, int]:
    if not isinstance(grid, list) or not isinstance(gold, list):
        return 0, 0
    total = sum(len(row) for row in gold if isinstance(row, list))
    correct = 0
    for row_idx, gold_row in enumerate(gold):
        pred_row = grid[row_idx] if row_idx < len(grid) else []
        if not isinstance(gold_row, list) or not isinstance(pred_row, list):
            continue
        for col_idx, gold_value in enumerate(gold_row):
            if col_idx < len(pred_row) and pred_row[col_idx] == gold_value:
                correct += 1
    return correct, total


def load_sources() -> tuple[list[str], dict[str, dict[str, Any]], list[str]]:
    loaded: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    for name, filename in SOURCE_FILES.items():
        path = EVAL_DIR / filename
        if not path.exists():
            skipped.append(f"{name}: missing {path}")
            continue
        payload = json.loads(path.read_text())
        if len(payload.get("items", [])) != 10:
            skipped.append(f"{name}: skipped because it has {len(payload.get('items', []))} items, not 10")
            continue
        loaded[name] = {
            "path": str(path),
            "sha256": sha256(path),
            "summary": payload.get("summary", {}),
            "items": {item["task_id"]: item for item in payload["items"]},
        }
    names = [name for name in PRIORITY if name in loaded]
    task_ids = sorted(next(iter(loaded.values()))["items"])
    for source in loaded.values():
        if sorted(source["items"]) != task_ids:
            raise ValueError("source task sets differ; refusing to compare mismatched tasks")
    return names, loaded, skipped


def candidates(item: dict[str, Any]) -> list[tuple[str, Any, int]]:
    """Return distinct saved candidates with rank 0=attempt_1, 1=attempt_2."""
    result: list[tuple[str, Any, int]] = []
    seen: set[str] = set()
    for rank, field in enumerate(("attempt_1", "attempt_2")):
        grid = item.get(field)
        if not isinstance(grid, list):
            continue
        key = fingerprint(grid)
        if key not in seen:
            result.append((key, grid, rank))
            seen.add(key)
    if not result and isinstance(item.get("pred"), list):
        grid = item["pred"]
        result.append((fingerprint(grid), grid, 0))
    return result


def select_top2(source_names: list[str], sources: dict[str, dict[str, Any]], task_id: str) -> list[tuple[str, Any]]:
    """Select two candidates by source support, then rank-weighted support.

    A source contributes at most one vote to a candidate.  If support ties,
    earlier candidates from higher-priority sources win.  No gold fields are
    consulted here.
    """
    candidate_data: dict[str, dict[str, Any]] = {}
    for source_index, source_name in enumerate(source_names):
        for key, grid, rank in candidates(sources[source_name]["items"][task_id]):
            data = candidate_data.setdefault(
                key,
                {"grid": grid, "support": 0, "rank_score": 0.0, "best_order": (source_index, rank)},
            )
            data["support"] += 1
            data["rank_score"] += 1.0 / (rank + 1)
            data["best_order"] = min(data["best_order"], (source_index, rank))
    ordered = sorted(
        candidate_data.items(),
        key=lambda pair: (-pair[1]["support"], -pair[1]["rank_score"], pair[1]["best_order"], pair[0]),
    )
    return [(key, data["grid"]) for key, data in ordered[:2]]


def metrics(source_names: list[str], sources: dict[str, dict[str, Any]], task_ids: list[str]) -> dict[str, Any]:
    top1_exact = top2_exact = oracle_exact = 0
    top1_cells = top1_total = oracle_cells = oracle_total = 0
    task_rows: list[dict[str, Any]] = []
    for task_id in task_ids:
        gold = sources[source_names[0]]["items"][task_id]["gold"]
        chosen = select_top2(source_names, sources, task_id)
        all_candidates: dict[str, Any] = {}
        for source_name in source_names:
            for key, grid, _rank in candidates(sources[source_name]["items"][task_id]):
                all_candidates[key] = grid
        top1_grid = chosen[0][1] if chosen else None
        top1_hit = top1_grid == gold
        top2_hit = any(grid == gold for _key, grid in chosen)
        oracle_hit = fingerprint(gold) in all_candidates
        top1_correct, total = grid_cell_stats(top1_grid, gold)
        oracle_best = max((grid_cell_stats(grid, gold)[0] for grid in all_candidates.values()), default=0)
        top1_exact += int(top1_hit)
        top2_exact += int(top2_hit)
        oracle_exact += int(oracle_hit)
        top1_cells += top1_correct
        top1_total += total
        oracle_cells += oracle_best
        oracle_total += total
        task_rows.append({
            "task_id": task_id,
            "top1_exact": top1_hit,
            "top2_exact": top2_hit,
            "oracle_exact": oracle_hit,
            "candidate_count": len(all_candidates),
            "top1_support": next((sum(1 for source_name in source_names if any(key == chosen[0][0] for key, _grid, _rank in candidates(sources[source_name]["items"][task_id]))) for _ in [0]), 0) if chosen else 0,
        })
    elapsed = sum(float(sources[name]["summary"].get("elapsed_s", 0.0)) for name in source_names)
    return {
        "sources": source_names,
        "source_count": len(source_names),
        "top1_exact": top1_exact,
        "top2_exact": top2_exact,
        "oracle_exact": oracle_exact,
        "top1_cell_accuracy": top1_cells / top1_total if top1_total else 0.0,
        "oracle_best_candidate_cell_accuracy": oracle_cells / oracle_total if oracle_total else 0.0,
        "component_elapsed_s": elapsed,
        "tasks": task_rows,
    }


def fmt_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def render_markdown(report: dict[str, Any]) -> str:
    rows = report["results"]
    lines = [
        "# Qwen 27B ARC15 hard10 ensemble analysis",
        "",
        "The label-free combiner selects up to two distinct candidate grids by the number of source runs supporting each candidate. Ties use rank-weighted support and the fixed source priority in the JSON report. One source contributes at most one vote per candidate.",
        "",
        "The oracle columns are diagnostic only: they ask whether the gold grid appeared anywhere in the candidate union, and therefore use labels for evaluation/upper-bound calculation.",
        "",
        "## Best combinations",
        "",
        "| sources | top-1 exact | top-2 exact | oracle exact | top-1 cell | oracle-best cell | component time |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in rows[:20]:
        lines.append(
            f"| {' + '.join(result['sources'])} | {result['top1_exact']}/10 | {result['top2_exact']}/10 | {result['oracle_exact']}/10 | {fmt_pct(result['top1_cell_accuracy'])} | {fmt_pct(result['oracle_best_candidate_cell_accuracy'])} | {result['component_elapsed_s'] / 3600:.2f} h |"
        )
    lines += ["", "## Source provenance", ""]
    for name, source in report["sources"].items():
        summary = source["summary"]
        lines.append(
            f"- `{name}`: exact {summary.get('task_exact', '?')}/10, cell {fmt_pct(float(summary.get('cell_accuracy', 0.0)))}, `{source['path']}`, sha256 `{source['sha256'][:16]}...`"
        )
    if report["skipped"]:
        lines += ["", "## Skipped files", ""]
        lines.extend(f"- {entry}" for entry in report["skipped"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    names, sources, skipped = load_sources()
    task_ids = sorted(next(iter(sources.values()))["items"])

    results = []
    for size in range(1, len(names) + 1):
        for combo in itertools.combinations(names, size):
            results.append(metrics(list(combo), sources, task_ids))
    results.sort(key=lambda result: (
        -result["top2_exact"],
        -result["top1_exact"],
        -result["oracle_exact"],
        -result["top1_cell_accuracy"],
        result["source_count"],
        result["sources"],
    ))

    report = {
        "protocol": {
            "split": "arc15_hard10",
            "tasks": task_ids,
            "label_free_selection": "candidate support across source runs; at most one vote per source/candidate; deterministic tie-break",
            "oracle_definition": "gold appears in the union of saved candidates from the selected sources",
            "top2_definition": "at least one of the two selected distinct candidates equals gold",
        },
        "source_order": names,
        "sources": {
            name: {"path": sources[name]["path"], "sha256": sources[name]["sha256"], "summary": sources[name]["summary"]}
            for name in names
        },
        "skipped": skipped,
        "results": results,
    }
    args.output_prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    args.output_prefix.with_suffix(".md").write_text(render_markdown(report))
    print(render_markdown(report))


if __name__ == "__main__":
    main()
