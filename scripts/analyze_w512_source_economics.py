#!/usr/bin/env python3
"""Score frozen W512 source subsets against their historical generation costs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_names(candidate: dict[str, Any]) -> set[str]:
    return {str(origin["source"]) for origin in candidate["origins"]}


def metric(rows: list[tuple[int, int]]) -> dict[str, float | int]:
    return {
        "official_points": sum(hits / count for hits, count in rows),
        "fully_solved_tasks": sum(hits == count for hits, count in rows),
        "query_hits": sum(hits for hits, _ in rows),
        "task_count": len(rows),
        "query_count": sum(count for _, count in rows),
    }


def score_subset(
    *,
    bank: dict[str, Any],
    rankings: dict[str, Any],
    solutions: dict[str, Any],
    formula: str,
    primary_source: str,
    extras: tuple[str, ...],
    panels: dict[str, list[str]],
) -> dict[str, Any]:
    allowed = {primary_source, *extras}
    task_rows: dict[str, tuple[int, int]] = {}
    selected_by_source: dict[str, int] = {name: 0 for name in extras}
    for task_id in bank["task_ids"]:
        hits = 0
        count = 0
        for query_index, query in enumerate(bank["tasks"][task_id]):
            candidates = query["candidates"]
            by_hash = {candidate["candidate_sha256"]: candidate for candidate in candidates}
            primary = next(
                (
                    candidate
                    for candidate in candidates
                    if primary_source in source_names(candidate)
                ),
                None,
            )
            primary_grid = primary["grid"] if primary else query["input"]
            order = rankings["tasks"][task_id][query_index]["formulas"][formula]
            if set(order) != set(by_hash):
                raise ValueError(f"ranking mismatch: {task_id}/{query_index}")
            eligible = [
                candidate_hash
                for candidate_hash in order
                if source_names(by_hash[candidate_hash]) & allowed
            ]
            second_hash = next(
                (
                    candidate_hash
                    for candidate_hash in eligible
                    if by_hash[candidate_hash]["grid"] != primary_grid
                ),
                None,
            )
            second_grid = primary_grid
            if second_hash is not None:
                second = by_hash[second_hash]
                second_grid = second["grid"]
                origins = source_names(second) & set(extras)
                for source in origins:
                    selected_by_source[source] += 1
            gold = solutions[task_id][query_index]
            hits += int(primary_grid == gold or second_grid == gold)
            count += 1
        task_rows[task_id] = (hits, count)
    return {
        "extra_sources": list(extras),
        "selected_second_candidates_by_source": selected_by_source,
        "panels": {
            panel: metric([task_rows[task_id] for task_id in task_ids])
            for panel, task_ids in panels.items()
        },
    }


def record_path(root: Path) -> Path:
    for name in ("final.records.json", "aggregate.records.json", "records.json"):
        path = root / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"no records artifact in {root}")


def source_cost(source: dict[str, Any]) -> dict[str, Any]:
    records_path = record_path(Path(source["root"]))
    payload = load(records_path)
    by_task: dict[str, dict[str, Any]] = {}
    for record in payload["records"]:
        task_id = str(record["task_id"])
        prior = by_task.setdefault(task_id, record)
        for key in ("seconds", "stages"):
            if prior.get(key) != record.get(key):
                raise ValueError(f"task-group record drift for {source['name']}/{task_id}")
    records = list(by_task.values())
    stage_tokens = 0
    stage_seconds: dict[str, float] = {}
    for record in records:
        for stage in record.get("stages") or []:
            name = str(stage.get("name"))
            seconds = float(stage.get("seconds") or 0.0)
            stage_seconds[name] = stage_seconds.get(name, 0.0) + seconds
            usage = (stage.get("model_result") or {}).get("usage") or {}
            stage_tokens += int(
                usage.get("completion_tokens") or usage.get("output_tokens") or 0
            )
    metadata = payload.get("metadata") or {}
    return {
        "records_path": str(records_path),
        "records_sha256": sha256(records_path),
        "task_count": len(records),
        "query_record_count": len(payload["records"]),
        "orchestrator_wall_seconds": float(metadata.get("elapsed_seconds") or 0.0),
        "task_worker_seconds": sum(float(record.get("seconds") or 0.0) for record in records),
        "stage_completion_tokens": stage_tokens,
        "stage_seconds": dict(sorted(stage_seconds.items())),
        "context_size": metadata.get("context_size"),
        "output_limit": metadata.get("output_limit"),
        "stage_timeout": metadata.get("stage_timeout"),
        "precommit_timeout": metadata.get("precommit_timeout"),
        "concurrency": metadata.get("concurrency"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    inputs = plan["inputs"]
    paths = {
        key: Path(inputs[key])
        for key in ("candidate_bank", "rankings", "split", "solutions")
    }
    for key, path in paths.items():
        if sha256(path) != inputs[f"{key}_sha256"]:
            raise ValueError(f"{key} SHA-256 mismatch")
    bank = load(paths["candidate_bank"])
    rankings = load(paths["rankings"])
    split = load(paths["split"])
    solutions = load(paths["solutions"])
    if bank.get("selection_used_solution_labels") is not False:
        raise ValueError("candidate bank was not frozen label-free")
    if rankings.get("selection_used_solution_labels") is not False:
        raise ValueError("rankings were not frozen label-free")

    primary = str(plan["selection"]["primary_source"])
    formula = str(plan["selection"]["formula"])
    sources = {str(source["name"]): source for source in bank["sources"]}
    extras = sorted(set(sources) - {primary})
    panels = {
        "dev15": [str(value) for value in split["dev_task_ids"]],
        "confirm15": [str(value) for value in split["confirm_task_ids"]],
    }
    panels["full30"] = panels["dev15"] + panels["confirm15"]
    costs = {name: source_cost(source) for name, source in sources.items()}
    baseline = score_subset(
        bank=bank,
        rankings=rankings,
        solutions=solutions,
        formula=formula,
        primary_source=primary,
        extras=(),
        panels=panels,
    )
    baseline_full = float(baseline["panels"]["full30"]["official_points"])

    rows: list[dict[str, Any]] = []
    max_sources = int(plan["selection"]["maximum_extra_sources"])
    for count in range(1, max_sources + 1):
        for subset in itertools.combinations(extras, count):
            row = score_subset(
                bank=bank,
                rankings=rankings,
                solutions=solutions,
                formula=formula,
                primary_source=primary,
                extras=subset,
                panels=panels,
            )
            worker = sum(float(costs[name]["task_worker_seconds"]) for name in subset)
            wall = sum(float(costs[name]["orchestrator_wall_seconds"]) for name in subset)
            tokens = sum(int(costs[name]["stage_completion_tokens"]) for name in subset)
            marginal = float(row["panels"]["full30"]["official_points"]) - baseline_full
            row["historical_cost"] = {
                "summed_orchestrator_wall_seconds": wall,
                "summed_task_worker_seconds": worker,
                "summed_stage_completion_tokens": tokens,
            }
            row["economics"] = {
                "marginal_full30_points": marginal,
                "marginal_points_per_worker_hour": marginal * 3600.0 / worker if worker else 0.0,
                "marginal_points_per_million_stage_completion_tokens": (
                    marginal * 1_000_000.0 / tokens if tokens else 0.0
                ),
            }
            rows.append(row)

    top_n = int(plan["reporting"]["top_rows"])
    by_count = {
        str(count): [row for row in rows if len(row["extra_sources"]) == count]
        for count in range(1, max_sources + 1)
    }
    payload = {
        "format_version": 1,
        "protocol": plan["protocol"],
        "plan_sha256": sha256(args.plan),
        "candidate_selection_was_label_free": True,
        "retrospective_scoring_uses_solution_labels": True,
        "primary_source": primary,
        "selection_formula": formula,
        "baseline": baseline,
        "source_costs": costs,
        "by_extra_source_count": {
            count: {
                "subset_count": len(group),
                "top_by_full30_points": sorted(
                    group,
                    key=lambda row: (
                        row["panels"]["full30"]["official_points"],
                        row["panels"]["confirm15"]["official_points"],
                        -row["historical_cost"]["summed_task_worker_seconds"],
                    ),
                    reverse=True,
                )[:top_n],
                "top_by_points_per_worker_hour": sorted(
                    group,
                    key=lambda row: row["economics"]["marginal_points_per_worker_hour"],
                    reverse=True,
                )[:top_n],
                "top_by_points_per_million_tokens": sorted(
                    group,
                    key=lambda row: row["economics"]["marginal_points_per_million_stage_completion_tokens"],
                    reverse=True,
                )[:top_n],
            }
            for count, group in by_count.items()
        },
        "warning": plan["reporting"]["warning"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
