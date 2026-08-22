#!/usr/bin/env python3
"""Materialize the actual original-NVARC Qwen4B corpus as a DRM pool.

The Qwen4B run concatenated six ``datasets.load_from_disk`` directories.  This
builder reads those exact Arrow datasets, preserves every valid chat row as a
separate DRM family, and can remove rows whose source ``puzzle_name`` names an
ARC evaluation parent.  It does not repair the historical color-permutation
bug; the point of this pool is to reproduce the data distribution that the
Qwen4B model actually saw.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np
from datasets import load_from_disk

from dataset.build_hf_arc_mixture import (
    ARCMaxGridSize,
    encode_grid_pair,
    parse_messages_row,
)
from dataset.common import PuzzleDatasetMetadata


SPLITS = (
    "nvarc_full",
    "nvarc_training",
    "arc2_training",
    "rearc",
    "mini",
    "concept",
)
EXPECTED_ROWS = {
    "nvarc_full": 1_785_960,
    "nvarc_training": 1_132_633,
    "arc2_training": 155_904,
    "rearc": 102_392,
    "mini": 37_632,
    "concept": 40_960,
}
EXPECTED_TOTAL_ROWS = 3_255_481
VERSION = "drm-qwen4b-original-nvarc-v1-parent-clean"
HEX_PARENT_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{8})(?![0-9a-fA-F])")


def parent_ids(puzzle_name: str) -> set[str]:
    """Return delimiter-bounded ARC-style ids embedded in a puzzle name."""

    return {match.lower() for match in HEX_PARENT_RE.findall(puzzle_name)}


def stable_score(seed: int, split: str, row_index: int, puzzle_name: str) -> int:
    value = f"{seed}\0{split}\0{row_index}\0{puzzle_name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest(), "big")


def metadata_fingerprint(root: Path) -> str:
    """Fingerprint Arrow file names, sizes, and dataset metadata content."""

    digest = hashlib.sha256()
    for split in SPLITS:
        split_root = root / split
        for path in sorted(split_root.iterdir()):
            if path.name.endswith(".arrow"):
                payload = f"{split}/{path.name}\0{path.stat().st_size}\n".encode()
                digest.update(payload)
            elif path.name in {"dataset_info.json", "state.json"}:
                digest.update(f"{split}/{path.name}\0".encode())
                digest.update(path.read_bytes())
                digest.update(b"\n")
    return digest.hexdigest()


Family = tuple[str, list[tuple[np.ndarray, np.ndarray]], str]


def collect(
    source_root: Path,
    *,
    holdout_ids: set[str],
    seed: int,
    max_families: int | None,
) -> tuple[list[Family], dict[str, Any]]:
    families: list[Family] = []
    # The heap stores the negative score so its root is the worst retained row.
    sample_heap: list[tuple[int, str, int, Family]] = []
    split_rows: dict[str, int] = {}
    kept_by_split: Counter[str] = Counter()
    excluded_by_split: Counter[str] = Counter()
    invalid_by_split: Counter[str] = Counter()
    pairs_by_split: Counter[str] = Counter()
    matched_parent_counts: Counter[str] = Counter()
    matched_names_sha = hashlib.sha256()

    for split in SPLITS:
        dataset = load_from_disk(str(source_root / split))
        split_rows[split] = len(dataset)
        if len(dataset) != EXPECTED_ROWS[split]:
            raise RuntimeError(
                f"{split} has {len(dataset):,} rows; expected {EXPECTED_ROWS[split]:,}"
            )
        for row_index, row in enumerate(dataset):
            puzzle_name = str(row.get("puzzle_name") or "")
            matches = parent_ids(puzzle_name) & holdout_ids
            if matches:
                excluded_by_split[split] += 1
                matched_names_sha.update(f"{split}\0{row_index}\0{puzzle_name}\n".encode())
                matched_parent_counts.update(matches)
                continue
            pairs = parse_messages_row(row)
            if len(pairs) < 2:
                invalid_by_split[split] += 1
                continue
            # Row index is intentionally part of the identifier: the Qwen4B
            # corpus contains multiple augmented rows with the same parent name.
            identifier = f"nvarc_original_qwen4b:{split}:{row_index}:{puzzle_name}"
            family = (identifier, pairs, split)
            kept_by_split[split] += 1
            pairs_by_split[split] += len(pairs)
            if max_families is None:
                families.append(family)
            else:
                score = stable_score(seed, split, row_index, puzzle_name)
                entry = (-score, split, row_index, family)
                if len(sample_heap) < max_families:
                    heapq.heappush(sample_heap, entry)
                elif score < -sample_heap[0][0]:
                    heapq.heapreplace(sample_heap, entry)
            if (row_index + 1) % 100_000 == 0:
                print(
                    f"[{split}] scanned={row_index + 1:,}/{len(dataset):,} "
                    f"kept={kept_by_split[split]:,} excluded={excluded_by_split[split]:,}",
                    flush=True,
                )
        print(
            f"[{split}] complete rows={len(dataset):,} kept={kept_by_split[split]:,} "
            f"excluded={excluded_by_split[split]:,} invalid={invalid_by_split[split]:,}",
            flush=True,
        )

    if sum(split_rows.values()) != EXPECTED_TOTAL_ROWS:
        raise RuntimeError("six-split source total does not match the Qwen4B contract")
    if max_families is not None:
        families = [entry[3] for entry in sample_heap]
        families.sort(key=lambda item: stable_score(seed, item[2], int(item[0].split(":", 4)[2]), item[0]))

    selected_by_split = Counter(family[2] for family in families)
    selected_pairs_by_split = Counter(
        {split: sum(len(family[1]) for family in families if family[2] == split) for split in SPLITS}
    )
    stats = {
        "rows_before": sum(split_rows.values()),
        "rows_by_split": split_rows,
        "rows_parent_excluded": sum(excluded_by_split.values()),
        "parent_excluded_by_split": dict(excluded_by_split),
        "invalid_rows": sum(invalid_by_split.values()),
        "invalid_by_split": dict(invalid_by_split),
        "eligible_rows": sum(kept_by_split.values()),
        "eligible_by_split": dict(kept_by_split),
        "eligible_pairs_by_split": dict(pairs_by_split),
        "selected_families": len(families),
        "selected_by_split": dict(selected_by_split),
        "selected_pairs_by_split": dict(selected_pairs_by_split),
        "matched_parent_counts": dict(sorted(matched_parent_counts.items())),
        "matched_names_sha256": matched_names_sha.hexdigest(),
    }
    return families, stats


def write_dataset(output: Path, families: list[Family], stats: dict[str, Any], *, seed: int) -> dict[str, Any]:
    train = output / "train"
    train.mkdir(parents=True, exist_ok=False)
    total_examples = sum(len(pairs) for _identifier, pairs, _split in families)
    total_families = len(families)
    inputs = np.lib.format.open_memmap(
        train / "all__inputs.npy", mode="w+", dtype=np.uint8, shape=(total_examples, ARCMaxGridSize**2)
    )
    labels = np.lib.format.open_memmap(
        train / "all__labels.npy", mode="w+", dtype=np.uint8, shape=(total_examples, ARCMaxGridSize**2)
    )
    puzzle_indices = np.lib.format.open_memmap(
        train / "all__puzzle_indices.npy", mode="w+", dtype=np.int32, shape=(total_families + 1,)
    )
    puzzle_identifiers = np.lib.format.open_memmap(
        train / "all__puzzle_identifiers.npy", mode="w+", dtype=np.int32, shape=(total_families,)
    )
    group_indices = np.lib.format.open_memmap(
        train / "all__group_indices.npy", mode="w+", dtype=np.int32, shape=(total_families + 1,)
    )
    source_ids = np.lib.format.open_memmap(
        train / "all__source_ids.npy", mode="w+", dtype=np.int8, shape=(total_families,)
    )
    identifiers = ["<blank>"]
    split_to_id = {split: index for index, split in enumerate(SPLITS)}
    example_index = 0
    puzzle_indices[0] = 0
    group_indices[:] = np.arange(total_families + 1, dtype=np.int32)
    for family_index, (identifier, pairs, split) in enumerate(families):
        for input_grid, output_grid in pairs:
            encoded_input, encoded_output = encode_grid_pair(input_grid, output_grid)
            inputs[example_index] = encoded_input
            labels[example_index] = encoded_output
            example_index += 1
        puzzle_indices[family_index + 1] = example_index
        puzzle_identifiers[family_index] = family_index + 1
        source_ids[family_index] = split_to_id[split]
        identifiers.append(identifier)
        if (family_index + 1) % 100_000 == 0:
            print(
                f"[write] families={family_index + 1:,}/{total_families:,} "
                f"examples={example_index:,}/{total_examples:,}",
                flush=True,
            )
    if example_index != total_examples:
        raise AssertionError((example_index, total_examples))
    for array in (inputs, labels, puzzle_indices, puzzle_identifiers, group_indices, source_ids):
        array.flush()

    metadata = PuzzleDatasetMetadata(
        seq_len=ARCMaxGridSize**2,
        vocab_size=13,
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        mask_token_id=12,
        num_puzzle_identifiers=total_families + 1,
        total_groups=total_families,
        mean_puzzle_examples=total_examples / total_families,
        total_puzzles=total_families,
        sets=["all"],
    )
    (train / "dataset.json").write_text(
        json.dumps(metadata.model_dump(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "identifiers.json").write_text(
        json.dumps(identifiers, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (output / "test_puzzles.json").write_text("{}\n", encoding="utf-8")
    return {
        "version": VERSION,
        "status": "complete",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": seed,
        "sampling_unit": "qwen4b_chat_row_as_drm_family",
        "total_families": total_families,
        "total_examples": total_examples,
        "source_counts": [
            {
                "name": split,
                "families": int(stats["selected_by_split"].get(split, 0)),
                "examples": int(stats["selected_pairs_by_split"].get(split, 0)),
            }
            for split in SPLITS
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--holdout-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-families", type=int)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source_root = args.source_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    building = output.with_name(f".{output.name}.building-{os.getpid()}")
    if building.exists():
        shutil.rmtree(building)
    building.mkdir(parents=True)
    try:
        challenges = json.loads(args.holdout_challenges.read_text(encoding="utf-8"))
        holdout_ids = {str(task_id).lower() for task_id in challenges}
        if not holdout_ids or any(not re.fullmatch(r"[0-9a-f]{8}", task_id) for task_id in holdout_ids):
            raise ValueError("holdout challenges do not contain ARC-style task ids")
        families, stats = collect(
            source_root,
            holdout_ids=holdout_ids,
            seed=args.seed,
            max_families=args.max_families,
        )
        if not families:
            raise RuntimeError("no source families survived filtering")
        manifest = write_dataset(building, families, stats, seed=args.seed)
        manifest.update(
            {
                "source": {
                    "path": str(source_root),
                    "contract": "six exact load_from_disk paths used by run_nvarc_nemo_qwen4b_gh200.py",
                    "expected_rows": EXPECTED_ROWS,
                    "expected_total_rows": EXPECTED_TOTAL_ROWS,
                    "metadata_fingerprint_sha256": metadata_fingerprint(source_root),
                    "historical_color_permutation_bug_preserved": True,
                },
                "lineage_filter": {
                    "enabled": True,
                    "algorithm": "delimiter_bounded_8hex_parent_id_v1",
                    "holdout_parent_ids": len(holdout_ids),
                    **stats,
                },
                "selection": {
                    "max_families": args.max_families,
                    "algorithm": "all_eligible" if args.max_families is None else "global_smallest_sha256_v1",
                },
            }
        )
        (building / "mixture_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(building, output)
        print(json.dumps(manifest, indent=2, sort_keys=True))
    except Exception:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
