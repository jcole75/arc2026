#!/usr/bin/env python3
"""Build a deterministic all-shard training sample from rebuilt balanced NVARC v2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_for(name: str, sources: list[str]) -> str:
    matches = [source for source in sources if name.startswith(source + "-")]
    if len(matches) != 1:
        raise ValueError(f"could not resolve unique source for {name!r}: {matches}")
    return matches[0]


def main() -> int:  # noqa: PLR0912,PLR0915 - fail-closed package validation is explicit
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--rows-per-shard", type=int, default=512)
    args = parser.parse_args()

    if args.output.exists() or args.receipt.exists():
        raise SystemExit("refusing to overwrite an existing sample or receipt")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "nvarc_augmented_rebuilt_v2_balanced":
        raise SystemExit("unexpected dataset manifest")
    holdout = manifest.get("holdout") or {}
    if holdout.get("excluded_arc_task_ids") != 30 or holdout.get("exact_pair_hashes_excluded") != 144:
        raise SystemExit("rebuilt-v2 holdout exclusion contract missing")
    sources = [str(value) for value in manifest["settings"]["sources"]]
    shards = sorted(args.parquet_dir.glob("*.parquet"))
    if len(shards) != 32:
        raise SystemExit(f"expected 32 Parquet shards, found {len(shards)}")
    if args.rows_per_shard <= 0:
        raise SystemExit("rows-per-shard must be positive")

    selected_tables: list[pa.Table] = []
    shard_rows: dict[str, int] = {}
    source_rows = {source: 0 for source in sources}
    selected_names: list[str] = []
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        if parquet.schema_arrow.names != ["puzzle_name", "messages"]:
            raise SystemExit(f"schema drift in {shard.name}: {parquet.schema_arrow}")
        # Reading one row group from every shard bounds I/O while guaranteeing
        # coverage across the physical rebuilt-v2 package. Evenly spaced rows
        # avoid a prefix-only sample from each row group.
        table = parquet.read_row_group(0, columns=["puzzle_name", "messages"])
        count = min(args.rows_per_shard, table.num_rows)
        if count != args.rows_per_shard:
            raise SystemExit(f"short first row group in {shard.name}: {table.num_rows}")
        indices = [min(table.num_rows - 1, (index * table.num_rows) // count) for index in range(count)]
        if len(set(indices)) != count:
            raise SystemExit(f"non-distinct deterministic indices for {shard.name}")
        selected = table.take(pa.array(indices, type=pa.int64()))
        names = [str(value) for value in selected.column("puzzle_name").to_pylist()]
        if len(set(names)) != len(names):
            raise SystemExit(f"duplicate puzzle names inside {shard.name}")
        for name in names:
            source_rows[source_for(name, sources)] += 1
        selected_names.extend(names)
        shard_rows[shard.name] = selected.num_rows
        selected_tables.append(selected)
        print(f"selected {selected.num_rows} rows from {shard.name}", flush=True)

    if len(set(selected_names)) != len(selected_names):
        raise SystemExit("duplicate puzzle names across deterministic sample")
    combined = pa.concat_tables(selected_tables)
    missing_sources = [source for source, count in source_rows.items() if count == 0]
    supplement_rows: dict[str, int] = {}
    for source in missing_sources:
        selected_for_source: list[pa.Table] = []
        remaining = args.rows_per_shard
        for shard in shards:
            parquet = pq.ParquetFile(shard)
            for group_index in range(parquet.metadata.num_row_groups):
                names_only = parquet.read_row_group(group_index, columns=["puzzle_name"])
                names = [str(value) for value in names_only.column("puzzle_name").to_pylist()]
                indices = [
                    index
                    for index, name in enumerate(names)
                    if name.startswith(source + "-") and name not in selected_names
                ][:remaining]
                if not indices:
                    continue
                full_group = parquet.read_row_group(group_index, columns=["puzzle_name", "messages"])
                selected = full_group.take(pa.array(indices, type=pa.int64()))
                selected_for_source.append(selected)
                chosen_names = [str(value) for value in selected.column("puzzle_name").to_pylist()]
                selected_names.extend(chosen_names)
                source_rows[source] += len(chosen_names)
                remaining -= len(chosen_names)
                if remaining == 0:
                    break
            if remaining == 0:
                break
        if remaining:
            raise SystemExit(f"could not supplement source {source}: short by {remaining} rows")
        supplement = pa.concat_tables(selected_for_source)
        selected_tables.append(supplement)
        supplement_rows[source] = supplement.num_rows
        print(f"supplemented {supplement.num_rows} rows for source {source}", flush=True)

    combined = pa.concat_tables(selected_tables)
    minimum_rows = len(shards) * args.rows_per_shard
    if combined.num_rows < minimum_rows:
        raise SystemExit(f"row count drift: {combined.num_rows} < {minimum_rows}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    pq.write_table(combined, temporary, compression="zstd", row_group_size=1024)
    temporary.replace(args.output)
    receipt = {
        "format_version": 1,
        "dataset": manifest["dataset"],
        "dataset_manifest": str(args.manifest.resolve()),
        "dataset_manifest_sha256": sha256(args.manifest),
        "holdout": holdout,
        "input_parquet_dir": str(args.parquet_dir.resolve()),
        "input_shard_count": len(shards),
        "rows_per_shard": args.rows_per_shard,
        "rows": combined.num_rows,
        "source_rows": source_rows,
        "source_supplement_rows": supplement_rows,
        "shard_rows": shard_rows,
        "selection": (
            "evenly spaced rows from row group 0 of every one of 32 physical shards, "
            "plus deterministic first matching rows for any source absent from that physical sample"
        ),
        "output": str(args.output.resolve()),
        "output_bytes": args.output.stat().st_size,
        "output_sha256": sha256(args.output),
    }
    atomic_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
