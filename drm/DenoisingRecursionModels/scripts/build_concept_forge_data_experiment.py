#!/usr/bin/env python3
"""Build matched DRM datasets for the Concept Forge data experiment.

The three arms have the same number of supervised support pairs:

* Concept Forge only: four support pairs per task.
* Prior NVARC only: five support pairs per task.
* A 50/50 support-pair mixture of those two sources.

Concept Forge is sampled with deterministic per-family quotas. NVARC keeps
only canonical (variation zero) episodes and samples distinct source tasks.
The evaluation-derived Concept Forge quarantine is never read.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import shutil
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.build_arc_dataset import DataProcessConfig, convert_dataset  # noqa: E402


def _hash_int(seed: int, namespace: str, value: str) -> int:
    material = f"{seed}\0{namespace}\0{value}".encode()
    return int.from_bytes(hashlib.sha256(material).digest(), "big")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_task(task: dict[str, Any], task_id: str) -> None:
    if not task.get("train") or not task.get("test"):
        raise ValueError(f"{task_id}: task must have train and test examples")
    if len(task["test"]) != 1:
        raise ValueError(f"{task_id}: expected exactly one test pair")
    for split in ("train", "test"):
        for pair in task[split]:
            if "input" not in pair or "output" not in pair:
                raise ValueError(f"{task_id}: missing {split} input/output")


def _quota_by_family(families: list[str], total: int, seed: int) -> dict[str, int]:
    if total < len(families):
        raise ValueError("Concept Forge sample must cover every family")
    base, remainder = divmod(total, len(families))
    ordered = sorted(families, key=lambda family: _hash_int(seed, "family-quota", family))
    return {family: base + int(index < remainder) for index, family in enumerate(ordered)}


def _sample_forge(
    tasks_path: Path,
    metadata_path: Path,
    manifest_path: Path,
    total: int,
    seed: int,
) -> list[tuple[str, dict[str, Any], str]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("training_safe") is not True:
        raise ValueError("Concept Forge manifest is not training-safe")
    family_counts = manifest.get("quality", {}).get("family_counts")
    if not isinstance(family_counts, dict) or not family_counts:
        raise ValueError("Concept Forge manifest has no family counts")
    quotas = _quota_by_family(sorted(family_counts), total, seed)
    heaps: dict[str, list[tuple[int, str, dict[str, Any]]]] = {family: [] for family in quotas}

    with tasks_path.open(encoding="utf-8") as tasks, metadata_path.open(encoding="utf-8") as metadata:
        count = 0
        for task_line, metadata_line in zip(tasks, metadata, strict=True):
            task_row = json.loads(task_line)
            metadata_row = json.loads(metadata_line)
            task_id = str(task_row["task_id"])
            if metadata_row.get("task_id") != task_id:
                raise ValueError(f"task/metadata order mismatch at {task_id}")
            family = str(metadata_row["family"])
            quota = quotas[family]
            score = _hash_int(seed, "forge-task", task_id)
            heap = heaps[family]
            entry = (-score, task_id, task_row["task"])
            if len(heap) < quota:
                heapq.heappush(heap, entry)
            elif score < -heap[0][0]:
                heapq.heapreplace(heap, entry)
            count += 1
        if tasks.readline() or metadata.readline():
            raise ValueError("Concept Forge task and metadata row counts differ")
    expected = int(manifest.get("quality", {}).get("task_count", -1))
    if count != expected:
        raise ValueError(f"Concept Forge row count mismatch: {count} != {expected}")

    selected: list[tuple[str, dict[str, Any], str]] = []
    for family, heap in heaps.items():
        if len(heap) != quotas[family]:
            raise ValueError(f"underfilled Concept Forge family {family}")
        for _neg_score, task_id, task in heap:
            _validate_task(task, task_id)
            selected.append((task_id, task, family))
    selected.sort(key=lambda row: _hash_int(seed, "forge-output", row[0]))
    if len(selected) != total:
        raise AssertionError((len(selected), total))
    return selected


def _select_exact_support_budget(
    candidates: list[tuple[int, str, str, int]], target: int
) -> list[tuple[int, str, str, int]]:
    """Select a deterministic hash-priority subset with exactly target pairs."""

    prefix: list[tuple[int, str, str, int]] = []
    total = 0
    index = 0
    while index < len(candidates) and total < target - 128:
        candidate = candidates[index]
        prefix.append(candidate)
        total += candidate[3]
        index += 1

    tail_count = min(64, len(prefix))
    fixed = prefix[:-tail_count] if tail_count else prefix
    fixed_total = sum(candidate[3] for candidate in fixed)
    needed = target - fixed_total
    window = (prefix[-tail_count:] if tail_count else []) + candidates[index : index + 1024]
    paths: dict[int, list[tuple[int, str, str, int]]] = {0: []}
    for candidate in window:
        count = candidate[3]
        for subtotal, path in sorted(paths.items(), reverse=True):
            updated = subtotal + count
            if updated <= needed and updated not in paths:
                paths[updated] = [*path, candidate]
        if needed in paths:
            break
    if needed not in paths:
        raise ValueError(f"cannot construct exact NVARC support-pair budget {target}")
    selected = [*fixed, *paths[needed]]
    if sum(candidate[3] for candidate in selected) != target:
        raise AssertionError("exact NVARC support-pair selection failed")
    return selected


def _sample_nvarc(
    path: Path, support_pair_budgets: dict[str, int], seed: int
) -> dict[str, list[tuple[str, dict[str, Any], str]]]:
    largest_budget = max(support_pair_budgets.values())
    candidate_limit = largest_budget // 2 + 2048
    heap: list[tuple[int, str, str, int]] = []
    seen_sources: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            metadata = row.get("metadata", {})
            if int(metadata.get("variation_index", -1)) != 0:
                continue
            source_id = str(metadata.get("source_distinct_id", ""))
            if not source_id or source_id in seen_sources:
                continue
            seen_sources.add(source_id)
            task_id = str(row["id"])
            train_count = len(row.get("train", []))
            if train_count <= 0:
                continue
            score = _hash_int(seed, "nvarc-task", source_id)
            entry = (-score, task_id, source_id, train_count)
            if len(heap) < candidate_limit:
                heapq.heappush(heap, entry)
            elif score < -heap[0][0]:
                heapq.heapreplace(heap, entry)

    candidates = sorted(
        [(-neg_score, task_id, source_id, count) for neg_score, task_id, source_id, count in heap]
    )
    selected_specs = {
        name: _select_exact_support_budget(candidates, budget)
        for name, budget in support_pair_budgets.items()
    }
    selected_ids = {
        task_id
        for specs in selected_specs.values()
        for _score, task_id, _source_id, _count in specs
    }
    selected_meta = {
        task_id: (score, source_id)
        for specs in selected_specs.values()
        for score, task_id, source_id, _count in specs
    }
    materialized: dict[str, tuple[dict[str, Any], str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            task_id = str(row.get("id", ""))
            if task_id not in selected_ids:
                continue
            _score, source_id = selected_meta[task_id]
            task = {"train": row["train"], "test": row["test"]}
            materialized[task_id] = (task, source_id)
    if len(materialized) != len(selected_ids):
        raise ValueError(
            f"failed to rematerialize all selected NVARC tasks: {len(materialized)} != {len(selected_ids)}"
        )
    for task_id, (task, _source_id) in materialized.items():
        _validate_task(task, task_id)
    return {
        name: [
            (task_id, materialized[task_id][0], source_id)
            for _score, task_id, source_id, _count in specs
        ]
        for name, specs in selected_specs.items()
    }


def _task_pair(task: dict[str, Any]) -> tuple[dict[str, Any], list[list[list[int]]]]:
    challenge = json.loads(json.dumps(task))
    solutions = [pair.pop("output") for pair in challenge["test"]]
    return challenge, solutions


def _write_source(
    root: Path,
    rows: Iterable[tuple[str, dict[str, Any], str]],
    prefix: str,
) -> tuple[Path, Path, dict[str, Any]]:
    challenges: dict[str, Any] = {}
    solutions: dict[str, Any] = {}
    source_counts: dict[str, int] = {}
    support_pairs = 0
    for task_id, task, source_label in rows:
        identifier = f"{prefix}::{task_id}"
        challenge, task_solutions = _task_pair(task)
        challenges[identifier] = challenge
        solutions[identifier] = task_solutions
        support_pairs += len(task["train"])
        source_counts[source_label] = source_counts.get(source_label, 0) + 1
    source = root / "source"
    source.mkdir(parents=True, exist_ok=True)
    stem = source / "sample"
    challenges_path = Path(f"{stem}_evaluation_challenges.json")
    solutions_path = Path(f"{stem}_evaluation_solutions.json")
    challenges_path.write_text(json.dumps(challenges, separators=(",", ":")) + "\n", encoding="utf-8")
    solutions_path.write_text(json.dumps(solutions, separators=(",", ":")) + "\n", encoding="utf-8")
    stats: dict[str, Any] = {
        "tasks": len(challenges),
        "support_pairs": support_pairs,
        "query_pairs": sum(len(value) for value in solutions.values()),
        "source_groups": len(source_counts),
        "challenges_sha256": _sha256(challenges_path),
        "solutions_sha256": _sha256(solutions_path),
    }
    if len(source_counts) <= 256:
        stats["source_counts"] = source_counts
    else:
        counts = list(source_counts.values())
        stats["source_count_summary"] = {
            "minimum": min(counts),
            "maximum": max(counts),
            "mean": sum(counts) / len(counts),
        }
    return challenges_path, solutions_path, stats


def _build_dataset(root: Path, rows: list[tuple[str, dict[str, Any], str]], prefix: str, seed: int) -> dict[str, Any]:
    challenges_path, _solutions_path, stats = _write_source(root, rows, prefix)
    convert_dataset(
        DataProcessConfig(
            input_file_prefix=str(challenges_path).removesuffix("_evaluation_challenges.json"),
            output_dir=str(root),
            subsets=["evaluation"],
            test_set_name="evaluation",
            seed=seed,
            num_aug=0,
            augmentation_rng_mode="per_puzzle_v1",
            color_permutation_mode="full_palette_balanced",
        )
    )
    return stats


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge-root", type=Path, required=True)
    parser.add_argument("--nvarc-jsonl-gz", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--support-pairs", type=int, default=32768)
    parser.add_argument("--probe-tasks", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _args()
    if args.support_pairs <= 0 or args.support_pairs % 2:
        raise ValueError("support-pairs must be a positive even number")
    forge_tasks = args.support_pairs // 4
    mix_half = args.support_pairs // 2
    mix_forge_tasks = mix_half // 4
    if forge_tasks * 4 != args.support_pairs or mix_forge_tasks * 4 != mix_half:
        raise ValueError("support-pairs must be divisible by eight")

    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(output_root)
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    forge_root = args.forge_root.resolve()
    max_forge = max(forge_tasks, mix_forge_tasks)
    forge = _sample_forge(
        forge_root / "train_safe" / "tasks.jsonl",
        forge_root / "train_safe" / "metadata.jsonl",
        forge_root / "train_safe" / "manifest.json",
        max_forge,
        args.seed,
    )
    nvarc = _sample_nvarc(
        args.nvarc_jsonl_gz.resolve(),
        {"full": args.support_pairs, "mix": mix_half},
        args.seed,
    )
    arms = {
        "forge": forge[:forge_tasks],
        "nvarc": nvarc["full"],
        "forge_nvarc_50_50": forge[:mix_forge_tasks] + nvarc["mix"],
    }
    manifest: dict[str, Any] = {
        "format_version": 1,
        "status": "complete",
        "seed": args.seed,
        "requested_support_pairs": args.support_pairs,
        "forge_partition": "train_safe",
        "quarantine_eval_derived_used": False,
        "sources": {
            "forge_root": str(forge_root),
            "forge_manifest_sha256": _sha256(forge_root / "train_safe" / "manifest.json"),
            "nvarc_jsonl_gz": str(args.nvarc_jsonl_gz.resolve()),
            "nvarc_sha256": _sha256(args.nvarc_jsonl_gz.resolve()),
        },
        "arms": {},
    }
    for name, rows in arms.items():
        root = output_root / name
        stats = _build_dataset(root, rows, name, args.seed)
        probe_rows = rows[: min(args.probe_tasks, len(rows))]
        probe_stats = _build_dataset(output_root / f"{name}_probe", probe_rows, name, args.seed)
        manifest["arms"][name] = {"path": str(root), **stats, "probe": probe_stats}

    manifest_path = output_root / "experiment_dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
