#!/usr/bin/env python3
"""Package accepted ARC SDG pairs with canonical deduplication and lineage."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_arc_sdg_pair_collisions import (  # noqa: E402
    canonical_pair_sha256,
    exact_pair_sha256,
)


def package_records(records: list[dict[str, Any]], paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    raw_pairs = 0
    for record, path in zip(records, paths, strict=True):
        if not record.get("accepted"):
            continue
        for pair_index, pair in enumerate(record.get("pairs") or []):
            raw_pairs += 1
            canonical_hash = canonical_pair_sha256(pair["input"], pair["output"])
            source = {
                "task_id": record.get("task_id"),
                "pair_index": pair_index,
                "artifact": str(path),
            }
            if canonical_hash in seen:
                duplicates.append(
                    {
                        "canonical_sha256": canonical_hash,
                        "source": source,
                        "kept_source": seen[canonical_hash],
                    }
                )
                continue
            seen[canonical_hash] = source
            rows.append(
                {
                    "input": pair["input"],
                    "output": pair["output"],
                    "exact_sha256": exact_pair_sha256(pair["input"], pair["output"]),
                    "canonical_sha256": canonical_hash,
                    "source": source,
                }
            )
    return rows, {
        "records": len(records),
        "accepted_records": sum(bool(record.get("accepted")) for record in records),
        "raw_pairs": raw_pairs,
        "canonical_unique_pairs": len(rows),
        "canonical_duplicates_removed": len(duplicates),
        "duplicates": duplicates,
        "canonicalization": "joint D4 transform plus first-occurrence color relabeling with color 0 preserved",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    paths = [Path(path) for path in sorted(glob.glob(args.input_glob))]
    if not paths:
        raise FileNotFoundError(f"no records match: {args.input_glob}")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    rows, manifest = package_records(records, paths)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    args.output_jsonl.write_text(payload, encoding="utf-8")
    manifest.update(
        {
            "input_glob": args.input_glob,
            "output_jsonl": str(args.output_jsonl),
            "output_bytes": len(payload.encode("utf-8")),
            "output_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        }
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "duplicates"}, indent=2))


if __name__ == "__main__":
    main()
