#!/usr/bin/env python3
"""Build matched lower-Forge and ARC-Mega follow-up datasets.

Every arm has exactly the same supervised support-pair budget. ARC-Mega is
sampled deterministically from a pinned Hugging Face revision across multiple
shards, filtered against the fixed ARC-2 holdout30 before selection, and then
audited again after all mixed arms are materialized.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

from datasets import load_dataset
from huggingface_hub import list_repo_files


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_concept_forge_data_experiment import (  # noqa: E402
    _build_dataset,
    _hash_int,
    _sample_forge,
    _sample_nvarc,
    _select_exact_support_budget,
    _sha256,
    _validate_task,
)


DEFAULT_MEGA_REPO = "mindware/arc-agi-mega"
DEFAULT_MEGA_REVISION = "36ad816f9cdde5ad34339cda119942f1c351ee6c"


def _valid_arc_grid(grid: Any) -> bool:
    if not isinstance(grid, list) or not 1 <= len(grid) <= 30:
        return False
    if not isinstance(grid[0], list) or not 1 <= len(grid[0]) <= 30:
        return False
    width = len(grid[0])
    return all(
        isinstance(row, list)
        and len(row) == width
        and all(isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 9 for value in row)
        for row in grid
    )


def _valid_arc_task_grids(task: dict[str, Any]) -> bool:
    return all(
        _valid_arc_grid(pair[key])
        for split in ("train", "test")
        for pair in task[split]
        for key in ("input", "output")
    )


def _arc_task(task_id: str, task: dict[str, Any], pair_class: Any, task_class: Any) -> Any:
    return task_class(
        task_id=task_id,
        family="audit",
        description="holdout overlap audit",
        train=tuple(pair_class.from_grids(pair["input"], pair["output"]) for pair in task["train"]),
        test=tuple(pair_class.from_grids(pair["input"], pair["output"]) for pair in task["test"]),
    )


def _coarse_signature(task: dict[str, Any]) -> tuple[Any, ...]:
    """Cheap invariant whose equality is required for color/D4/order equality."""

    def split_signature(pairs: list[dict[str, Any]]) -> tuple[Any, ...]:
        rows = []
        for pair in pairs:
            input_shape = (len(pair["input"]), len(pair["input"][0]))
            output_shape = (len(pair["output"]), len(pair["output"][0]))
            rows.append((tuple(sorted(input_shape)), tuple(sorted(output_shape))))
        return tuple(sorted(rows))

    colors = {
        value
        for split in ("train", "test")
        for pair in task[split]
        for key in ("input", "output")
        for row in pair[key]
        for value in row
    }
    return (
        len(task["train"]),
        len(task["test"]),
        split_signature(task["train"]),
        split_signature(task["test"]),
        len(colors),
    )


def _load_holdout(
    challenges_path: Path,
    solutions_path: Path,
    concept_code_root: Path,
) -> tuple[dict[tuple[Any, ...], set[str]], str]:
    sys.path.insert(0, str(concept_code_root))
    from arc_concepts import canonical
    from arc_concepts.model import ArcTask, Pair

    canonical.MAX_PAIR_ORDER_COMBINATIONS = 10_000

    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))
    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    by_coarse: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for task_id, challenge in challenges.items():
        task = json.loads(json.dumps(challenge))
        for pair, output in zip(task["test"], solutions[task_id], strict=True):
            pair["output"] = output
        model = _arc_task(task_id, task, Pair, ArcTask)
        by_coarse[_coarse_signature(task)].add(canonical.canonical_task_hash(model))
    if len(challenges) != 30:
        raise ValueError(f"expected 30 holdout tasks, found {len(challenges)}")
    return by_coarse, canonical.CANONICAL_FINGERPRINT_ALGORITHM


def _canonical_hash(task_id: str, task: dict[str, Any], concept_code_root: Path) -> str:
    if str(concept_code_root) not in sys.path:
        sys.path.insert(0, str(concept_code_root))
    from arc_concepts import canonical
    from arc_concepts.model import ArcTask, Pair

    canonical.MAX_PAIR_ORDER_COMBINATIONS = 10_000
    return canonical.canonical_task_hash(_arc_task(task_id, task, Pair, ArcTask))


def _sample_mega(
    *,
    repo: str,
    revision: str,
    shard_count: int,
    valid_per_shard: int,
    support_pair_budgets: dict[str, int],
    seed: int,
    holdout_by_coarse: dict[tuple[Any, ...], set[str]],
    concept_code_root: Path,
) -> tuple[dict[str, list[tuple[str, dict[str, Any], str]]], dict[str, Any]]:
    files = sorted(
        path
        for path in list_repo_files(repo, repo_type="dataset", revision=revision)
        if path.startswith("data/train/arc_json/train-") and path.endswith(".jsonl.gz")
    )
    if len(files) < shard_count:
        raise ValueError(f"requested {shard_count} shards, repository has {len(files)}")
    selected_shards = sorted(files, key=lambda path: _hash_int(seed, "mega-shard", path))[:shard_count]

    candidates: list[tuple[int, str, str, int]] = []
    materialized: dict[str, tuple[dict[str, Any], str]] = {}
    exact_seen: set[str] = set()
    scan_stats = {
        "rows_scanned": 0,
        "valid_candidates": 0,
        "duplicate_exact_tasks": 0,
        "invalid_or_out_of_scope": 0,
        "holdout_coarse_candidates": 0,
        "holdout_canonical_excluded": 0,
    }
    for shard_path in selected_shards:
        url = f"hf://datasets/{repo}@{revision}/{shard_path}"
        stream = load_dataset("json", data_files=url, split="train", streaming=True)
        accepted = 0
        for row in stream:
            scan_stats["rows_scanned"] += 1
            task = {"train": row.get("train"), "test": row.get("test")}
            metadata = row.get("metadata") or {}
            try:
                if metadata.get("is_multimodal") is True:
                    raise ValueError("multimodal")
                if not isinstance(task["train"], list) or not 2 <= len(task["train"]) <= 5:
                    raise ValueError("support count")
                _validate_task(task, "arc-mega-row")
                if not _valid_arc_task_grids(task):
                    raise ValueError("invalid ARC grid")
            except (KeyError, TypeError, ValueError):
                scan_stats["invalid_or_out_of_scope"] += 1
                continue
            content = json.dumps(task, separators=(",", ":"), sort_keys=True)
            digest = hashlib.sha256(content.encode()).hexdigest()
            if digest in exact_seen:
                scan_stats["duplicate_exact_tasks"] += 1
                continue
            exact_seen.add(digest)
            coarse = _coarse_signature(task)
            if coarse in holdout_by_coarse:
                scan_stats["holdout_coarse_candidates"] += 1
                if _canonical_hash(digest[:16], task, concept_code_root) in holdout_by_coarse[coarse]:
                    scan_stats["holdout_canonical_excluded"] += 1
                    continue
            task_id = f"mega_{digest[:24]}"
            source = f"mega_shard_{Path(shard_path).stem.removeprefix('train-')}"
            score = _hash_int(seed, "mega-task", digest)
            candidates.append((score, task_id, source, len(task["train"])))
            materialized[task_id] = (task, source)
            accepted += 1
            scan_stats["valid_candidates"] += 1
            if accepted >= valid_per_shard:
                break
        if accepted < valid_per_shard:
            raise ValueError(f"underfilled ARC-Mega shard {shard_path}: {accepted} < {valid_per_shard}")

    candidates.sort()
    selected_specs = {
        name: _select_exact_support_budget(candidates, budget)
        for name, budget in support_pair_budgets.items()
    }
    arms = {
        name: [
            (task_id, materialized[task_id][0], source)
            for _score, task_id, source, _count in specs
        ]
        for name, specs in selected_specs.items()
    }
    metadata = {
        "repo": repo,
        "revision": revision,
        "available_arc_json_train_shards": len(files),
        "sampled_shards": selected_shards,
        "valid_per_shard": valid_per_shard,
        **scan_stats,
    }
    return arms, metadata


def _audit_arm(
    rows: list[tuple[str, dict[str, Any], str]],
    holdout_by_coarse: dict[tuple[Any, ...], set[str]],
    concept_code_root: Path,
) -> dict[str, Any]:
    coarse_candidates = 0
    overlaps: list[str] = []
    for task_id, task, _source in rows:
        coarse = _coarse_signature(task)
        if coarse not in holdout_by_coarse:
            continue
        coarse_candidates += 1
        if _canonical_hash(task_id, task, concept_code_root) in holdout_by_coarse[coarse]:
            overlaps.append(task_id)
    return {
        "tasks": len(rows),
        "coarse_candidates": coarse_candidates,
        "canonical_overlap_count": len(overlaps),
        "canonical_overlaps": overlaps,
    }


def _probe_rows(
    sources: list[tuple[list[tuple[str, dict[str, Any], str]], int]], total: int = 64
) -> tuple[list[tuple[str, dict[str, Any], str]], list[int]]:
    requested = [count for _rows, count in sources]
    if sum(requested) != total:
        raise ValueError(f"probe allocation must total {total}: {requested}")
    probe: list[tuple[str, dict[str, Any], str]] = []
    for (rows, _count), count in zip(sources, requested, strict=True):
        if len(rows) < count:
            raise ValueError("probe source underfilled")
        probe.extend(rows[:count])
    return probe, requested


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge-root", type=Path, required=True)
    parser.add_argument("--nvarc-jsonl-gz", type=Path, required=True)
    parser.add_argument("--holdout-challenges", type=Path, required=True)
    parser.add_argument("--holdout-solutions", type=Path, required=True)
    parser.add_argument("--concept-code-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mega-repo", default=DEFAULT_MEGA_REPO)
    parser.add_argument("--mega-revision", default=DEFAULT_MEGA_REVISION)
    parser.add_argument("--mega-shards", type=int, default=16)
    parser.add_argument("--mega-valid-per-shard", type=int, default=1250)
    parser.add_argument("--support-pairs", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _args()
    if args.support_pairs != 32768:
        raise ValueError("this matched follow-up currently requires 32,768 support pairs")
    pair_budgets = {
        "forge25": 8192,
        "forge10": 3276,
        "nvarc75": 24576,
        "nvarc90": 29492,
        "nvarc45": 14746,
        "mega100": 32768,
        "mega75": 24576,
        "mega45": 14746,
    }
    if any(value <= 0 for value in pair_budgets.values()):
        raise AssertionError(pair_budgets)

    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(output_root)
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    holdout_by_coarse, audit_algorithm = _load_holdout(
        args.holdout_challenges.resolve(),
        args.holdout_solutions.resolve(),
        args.concept_code_root.resolve(),
    )
    forge_root = args.forge_root.resolve()
    forge = _sample_forge(
        forge_root / "train_safe" / "tasks.jsonl",
        forge_root / "train_safe" / "metadata.jsonl",
        forge_root / "train_safe" / "manifest.json",
        pair_budgets["forge25"] // 4,
        args.seed,
    )
    forge25 = forge[: pair_budgets["forge25"] // 4]
    forge10 = forge[: pair_budgets["forge10"] // 4]
    nvarc = _sample_nvarc(
        args.nvarc_jsonl_gz.resolve(),
        {name: pair_budgets[name] for name in ("nvarc75", "nvarc90", "nvarc45")},
        args.seed,
    )
    mega, mega_metadata = _sample_mega(
        repo=args.mega_repo,
        revision=args.mega_revision,
        shard_count=args.mega_shards,
        valid_per_shard=args.mega_valid_per_shard,
        support_pair_budgets={name: pair_budgets[name] for name in ("mega100", "mega75", "mega45")},
        seed=args.seed,
        holdout_by_coarse=holdout_by_coarse,
        concept_code_root=args.concept_code_root.resolve(),
    )

    arms = {
        "forge25_nvarc75": forge25 + nvarc["nvarc75"],
        "forge10_nvarc90": forge10 + nvarc["nvarc90"],
        "arc_mega": mega["mega100"],
        "forge25_mega75": forge25 + mega["mega75"],
        "forge10_nvarc45_mega45": forge10 + nvarc["nvarc45"] + mega["mega45"],
    }
    probe_specs = {
        "forge25_nvarc75": [(forge25, 16), (nvarc["nvarc75"], 48)],
        "forge10_nvarc90": [(forge10, 6), (nvarc["nvarc90"], 58)],
        "arc_mega": [(mega["mega100"], 64)],
        "forge25_mega75": [(forge25, 16), (mega["mega75"], 48)],
        "forge10_nvarc45_mega45": [
            (forge10, 6),
            (nvarc["nvarc45"], 29),
            (mega["mega45"], 29),
        ],
    }

    audit = {
        "algorithm": audit_algorithm,
        "holdout_tasks": sum(len(values) for values in holdout_by_coarse.values()),
        "arms": {},
    }
    manifest: dict[str, Any] = {
        "format_version": 1,
        "status": "complete",
        "seed": args.seed,
        "requested_support_pairs": args.support_pairs,
        "forge_partition": "train_safe",
        "quarantine_eval_derived_used": False,
        "nvarc_policy": "rebuilt_v2_balanced nvarc_training; variation_index=0; distinct sources",
        "mega_policy": "pinned multi-shard ARC JSON; non-multimodal; 2-5 support pairs; exact dedupe",
        "sources": {
            "forge_root": str(forge_root),
            "forge_manifest_sha256": _sha256(forge_root / "train_safe" / "manifest.json"),
            "nvarc_jsonl_gz": str(args.nvarc_jsonl_gz.resolve()),
            "nvarc_sha256": _sha256(args.nvarc_jsonl_gz.resolve()),
            "arc_mega": mega_metadata,
        },
        "pair_budgets": pair_budgets,
        "arms": {},
    }
    for name, rows in arms.items():
        support_pairs = sum(len(task["train"]) for _task_id, task, _source in rows)
        if support_pairs != args.support_pairs:
            raise AssertionError(f"{name}: {support_pairs} != {args.support_pairs}")
        arm_audit = _audit_arm(rows, holdout_by_coarse, args.concept_code_root.resolve())
        if arm_audit["canonical_overlap_count"]:
            raise ValueError(f"{name}: holdout overlap {arm_audit['canonical_overlaps']}")
        audit["arms"][name] = arm_audit
        stats = _build_dataset(output_root / name, rows, name, args.seed)
        probe, allocation = _probe_rows(probe_specs[name])
        probe_stats = _build_dataset(output_root / f"{name}_probe", probe, name, args.seed)
        manifest["arms"][name] = {
            "path": str(output_root / name),
            **stats,
            "probe": {**probe_stats, "source_task_allocation": allocation},
        }

    (output_root / "holdout30_overlap_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "experiment_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
