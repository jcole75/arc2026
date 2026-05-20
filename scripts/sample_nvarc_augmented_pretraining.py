#!/usr/bin/env python3
"""Sample NVARC augmented Arrow shards into notebook-format pretraining JSONL."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import random
import sys
from typing import Any, Iterable, TextIO

import pyarrow as pa


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.nvarc_pretraining import (  # noqa: E402
    NVARCPretrainingError,
    convert_messages_to_pretraining_record,
)


def _open_output(path: Path) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz"):
        return gzip.open(path, "wt", encoding="utf-8")
    return path.open("w", encoding="utf-8")


def _open_arrow_reader(path: Path):
    source = pa.memory_map(str(path), "r")
    try:
        return source, pa.ipc.open_file(source)
    except Exception:
        source.seek(0)
        return source, pa.ipc.open_stream(source)


def _iter_batches(path: Path) -> Iterable[pa.RecordBatch]:
    source, reader = _open_arrow_reader(path)
    try:
        if hasattr(reader, "num_record_batches"):
            for idx in range(reader.num_record_batches):
                yield reader.get_batch(idx)
        else:
            for batch in reader:
                yield batch
    finally:
        source.close()


def _subsets(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _arrow_files(input_root: Path, subsets: list[str]) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for subset in subsets:
        subset_dir = input_root / subset
        if not subset_dir.is_dir():
            raise FileNotFoundError(f"NVARC subset directory not found: {subset_dir}")
        subset_files = sorted(subset_dir.glob("*.arrow"))
        if not subset_files:
            raise FileNotFoundError(f"No Arrow files found in {subset_dir}")
        files.extend((subset, path) for path in subset_files)
    return files


def _batch_layout(files: list[tuple[str, Path]]) -> tuple[list[dict[str, Any]], int]:
    layout: list[dict[str, Any]] = []
    total_rows = 0
    for subset, path in files:
        batches: list[int] = []
        for batch in _iter_batches(path):
            count = int(batch.num_rows)
            batches.append(count)
            total_rows += count
        layout.append({"subset": subset, "path": path, "batches": batches, "rows": sum(batches)})
    return layout, total_rows


def _sample_positions(total_rows: int, sample_count: int, seed: int) -> set[int]:
    if sample_count > total_rows:
        raise ValueError(f"sample_count={sample_count} exceeds total_rows={total_rows}")
    return set(random.Random(seed).sample(range(total_rows), sample_count))


def _positions_by_file(layout: list[dict[str, Any]], sampled: set[int]) -> dict[Path, set[int]]:
    by_file: dict[Path, set[int]] = {}
    global_start = 0
    for item in layout:
        rows = int(item["rows"])
        global_end = global_start + rows
        positions = {pos - global_start for pos in sampled if global_start <= pos < global_end}
        if positions:
            by_file[Path(item["path"])] = positions
        global_start = global_end
    return by_file


def _extract_sampled_rows(
    *,
    layout: list[dict[str, Any]],
    sampled: set[int],
    prompt_format: str,
    holdout_mode: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_file = _positions_by_file(layout, sampled)
    records: list[dict[str, Any]] = []
    skipped = 0
    visited_sampled_rows = 0

    for item in layout:
        path = Path(item["path"])
        wanted = by_file.get(path)
        if not wanted:
            continue
        subset = str(item["subset"])
        local_start = 0
        for batch in _iter_batches(path):
            batch_rows = int(batch.num_rows)
            batch_positions = sorted(pos - local_start for pos in wanted if local_start <= pos < local_start + batch_rows)
            if batch_positions:
                selected = batch.take(pa.array(batch_positions)).to_pylist()
                visited_sampled_rows += len(selected)
                for row in selected:
                    try:
                        record = convert_messages_to_pretraining_record(
                            row.get("messages"),
                            prompt_format=prompt_format,
                            holdout_mode=holdout_mode,
                        )
                    except NVARCPretrainingError:
                        skipped += 1
                        continue
                    record["puzzle_name"] = row.get("puzzle_name")
                    record["source_subset"] = subset
                    record["source_shard"] = path.name
                    record["source_row_index"] = row.get("source_row_index")
                    records.append(record)
            local_start += batch_rows

    return records, {"sampled_rows": visited_sampled_rows, "rows_skipped": skipped}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("/media/jcole75/8T/1aaa-2026-arc-data/sources/extracted/nvarc-augmented-puzzles"),
    )
    parser.add_argument("--subsets", type=str, default="nvarc_training,nvarc_full")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--prompt-format", type=str, default="nvarc_chat")
    parser.add_argument("--holdout-mode", type=str, default="last")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subsets = _subsets(args.subsets)
    files = _arrow_files(args.input_root, subsets)
    layout, total_rows = _batch_layout(files)
    sampled = _sample_positions(total_rows, int(args.sample_count), int(args.seed))
    records, stats = _extract_sampled_rows(
        layout=layout,
        sampled=sampled,
        prompt_format=args.prompt_format,
        holdout_mode=args.holdout_mode,
    )
    random.Random(args.seed + 1).shuffle(records)

    with _open_output(args.output) as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    summary = {
        "input_root": str(args.input_root.resolve()),
        "subsets": subsets,
        "total_source_rows": total_rows,
        "source_files": [str(Path(item["path"]).resolve()) for item in layout],
        "sample_count": int(args.sample_count),
        "records_written": len(records),
        "seed": int(args.seed),
        "prompt_format": args.prompt_format,
        **stats,
    }
    summary_path = args.output.with_name(args.output.name + ".metadata.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
