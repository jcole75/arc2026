#!/usr/bin/env python3
"""Split the 32-task CodeT5 LR cohort into independent policy-search halves."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np
from scripts.split_drm_eval_pool import (
    materialize,
    sha256,
    task_order,
    validate_materialized_contract,
)


def build_split(source: Path, output: Path, *, seed: int) -> dict[str, object]:
    if output.exists():
        manifest = json.loads((output / "split_manifest.json").read_text())
        validate_materialized_contract(output / "search_a16", expected_tasks=16)
        validate_materialized_contract(output / "search_b16", expected_tasks=16)
        if manifest.get("task_overlap") != 0 or manifest.get("seed") != seed:
            raise RuntimeError(f"existing frontier split has the wrong contract: {output}")
        return manifest

    identifiers = json.loads((source / "identifiers.json").read_text())
    task_ids = sorted(
        {int(value) for value in np.load(source / "test/all__puzzle_identifiers.npy")}
    )
    if len(task_ids) != 32:
        raise ValueError(f"expected 32 LR tasks, found {len(task_ids)} in {source}")
    ordered = sorted(task_ids, key=lambda value: task_order(identifiers[value], seed))
    search_a = ordered[:16]
    search_b = ordered[16:]
    staging = output.with_name(f"{output.name}.tmp-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        materialize(source, staging / "search_a16", search_a, identifiers)
        materialize(source, staging / "search_b16", search_b, identifiers)
        source_files = sorted(path for path in source.rglob("*") if path.is_file())
        manifest: dict[str, object] = {
            "format_version": 1,
            "protocol": "whole-task deterministic SHA256 split of lr_tune32",
            "seed": seed,
            "source": str(source),
            "source_file_sha256": {
                str(path.relative_to(source)): sha256(path) for path in source_files
            },
            "search_a": {
                "path": str(output / "search_a16"),
                "count": len(search_a),
                "identifiers": [identifiers[value] for value in search_a],
            },
            "search_b": {
                "path": str(output / "search_b16"),
                "count": len(search_b),
                "identifiers": [identifiers[value] for value in search_b],
            },
            "task_overlap": len(set(search_a).intersection(search_b)),
        }
        (staging / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    validate_materialized_contract(output / "search_a16", expected_tasks=16)
    validate_materialized_contract(output / "search_b16", expected_tasks=16)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260816)
    args = parser.parse_args()
    print(
        json.dumps(
            build_split(args.source.resolve(), args.output.resolve(), seed=args.seed),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
