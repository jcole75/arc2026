#!/usr/bin/env python3
"""Combine disjoint natural direct-code DPO pair corpora with hash checks."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from run_arc2_direct_code_screen_v1 import sha256_file


SCHEMA = "qwen38-natural-direct-dpo-combined-v1"


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def verify_manifest(root: Path) -> str:
    manifest = root / "SHA256SUMS"
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        path = root / relative.removeprefix("*").removeprefix("./")
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"manifest mismatch: {path}")
    return sha256_file(manifest)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-mixed-tasks", type=int, default=24)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if len(args.corpus) < 2:
        raise ValueError("at least two corpora are required")

    all_pairs: list[dict[str, Any]] = []
    all_diagnostics: list[dict[str, Any]] = []
    inputs = []
    seen_panel_tasks: set[str] = set()
    for root in args.corpus:
        manifest_sha = verify_manifest(root)
        receipt = json.loads((root / "receipt.json").read_text())
        diagnostics = load_jsonl(root / "task_diagnostics.jsonl")
        panel_tasks = {str(row["task_id"]) for row in diagnostics}
        overlap = seen_panel_tasks & panel_tasks
        if overlap:
            raise RuntimeError(f"source panels overlap: {sorted(overlap)}")
        seen_panel_tasks.update(panel_tasks)
        pairs = load_jsonl(root / "dpo_pairs.jsonl")
        all_pairs.extend(pairs)
        all_diagnostics.extend(diagnostics)
        inputs.append(
            {
                "root": str(root.resolve()),
                "manifest_sha256": manifest_sha,
                "receipt_sha256": sha256_file(root / "receipt.json"),
                "pairs_sha256": sha256_file(root / "dpo_pairs.jsonl"),
                "source_status": receipt["status"],
                "source_counts": receipt["counts"],
            }
        )

    mixed_tasks = {str(row["task_id"]) for row in all_diagnostics if row["mixed"]}
    pair_tasks = {str(row["task_id"]) for row in all_pairs}
    if pair_tasks != mixed_tasks:
        raise RuntimeError("pair tasks differ from mixed diagnostic tasks")
    splits_by_task: dict[str, set[str]] = {}
    for row in all_pairs:
        splits_by_task.setdefault(str(row["task_id"]), set()).add(str(row["split"]))
    if any(len(values) != 1 for values in splits_by_task.values()):
        raise RuntimeError("task appears in multiple splits")

    status = "PASS" if len(mixed_tasks) >= args.minimum_mixed_tasks else "INSUFFICIENT_MIXED_TASKS"
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "dpo_pairs.jsonl").open("w") as handle:
        for row in sorted(all_pairs, key=lambda item: (item["task_id"], item["rejected_sha256"])):
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    with (args.output_dir / "task_diagnostics.jsonl").open("w") as handle:
        for row in sorted(all_diagnostics, key=lambda item: item["task_id"]):
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    receipt = {
        "schema_version": SCHEMA,
        "status": status,
        "counts": {
            "panel_tasks": len(seen_panel_tasks),
            "mixed_tasks": len(mixed_tasks),
            "pairs": len(all_pairs),
            "train_tasks": sum(next(iter(value)) == "train" for value in splits_by_task.values()),
            "validation_tasks": sum(
                next(iter(value)) == "validation" for value in splits_by_task.values()
            ),
        },
        "pair_types": dict(Counter(str(row["pair_type"]) for row in all_pairs)),
        "gate": {
            "minimum_mixed_tasks": args.minimum_mixed_tasks,
            "passed": status == "PASS",
        },
        "policy": {
            "source_panels_disjoint": True,
            "task_disjoint_train_validation": True,
            "public_arc2_training_only": True,
            "evaluation_or_holdout_labels_used": False,
        },
        "inputs": inputs,
        "builder_sha256": sha256_file(Path(__file__)),
    }
    atomic_json(args.output_dir / "receipt.json", receipt)
    manifest = [
        f"{sha256_file(path)}  {path.name}"
        for path in sorted(args.output_dir.iterdir())
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
