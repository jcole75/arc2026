#!/usr/bin/env python3
"""Materialize a matched DRM episode set from the original public NVARC rows.

The source is the archived old public-NVARC chat sample used by the original
adapter comparison.  It intentionally preserves the historical augmentation
rows, including any augmentation bug.  The resulting arm is marked as
contaminated when its selected episodes canonically overlap ARC-2 holdout-30;
that score is diagnostic, not a clean generalization result.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_concept_forge_data_experiment import (  # noqa: E402
    _build_dataset,
    _hash_int,
    _select_exact_support_budget,
    _sha256,
    _validate_task,
)
from scripts.build_forge_mega_mix_followup import (  # noqa: E402
    _canonical_hash,
    _coarse_signature,
    _load_holdout,
)


TURN_RE = re.compile(r"<\|im_start\|>(user|assistant)\n(.*?)(?:<\|im_end\|>|$)", re.S)


def _grid(text: str) -> list[list[int]]:
    text = text.replace("<|im_end|>", "").strip()
    rows = [list(map(int, line.strip())) for line in text.splitlines() if line.strip()]
    if not rows or any(not row for row in rows) or len({len(row) for row in rows}) != 1:
        raise ValueError("NVARC grid is empty or ragged")
    if any(value < 0 or value > 9 for row in rows for value in row):
        raise ValueError("NVARC grid has an invalid color")
    return rows


def _parse_row(row: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    metadata = row.get("metadata") or {}
    train_count = int(metadata.get("num_train_pairs", 0))
    pair_count = int(metadata.get("num_pairs", 0))
    turns = TURN_RE.findall(str(row["prompt"]))
    users = [value for role, value in turns if role == "user"]
    assistants = [value for role, value in turns if role == "assistant"]
    if len(users) != pair_count or len(assistants) != train_count:
        raise ValueError(
            f"{row.get('puzzle_name')}: expected {pair_count}/{train_count} turns, got {len(users)}/{len(assistants)}"
        )
    if pair_count != train_count + 1:
        raise ValueError("original NVARC row is not holdout-last")
    train = [
        {"input": _grid(input_text), "output": _grid(output_text)}
        for input_text, output_text in zip(users[:train_count], assistants, strict=True)
    ]
    query_output = _grid(str(row["correct_answer"]))
    task = {"train": train, "test": [{"input": _grid(users[-1]), "output": query_output}]}
    task_id = str(row.get("puzzle_name") or hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()[:24])
    source = f"{row.get('source_subset', 'unknown')}::{row.get('source_shard', 'unknown')}"
    _validate_task(task, task_id)
    return task_id, task, source


def _load_rows(path: Path) -> list[tuple[str, dict[str, Any], str]]:
    rows: list[tuple[str, dict[str, Any], str]] = []
    seen: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            parsed = _parse_row(json.loads(line))
            if parsed[0] in seen:
                continue
            seen.add(parsed[0])
            rows.append(parsed)
    return rows


def _exclude_holdout_parent_lineage(
    rows: list[tuple[str, dict[str, Any], str]],
    holdout_ids: set[str],
) -> tuple[list[tuple[str, dict[str, Any], str]], list[str]]:
    """Remove generated rows whose identifier names a holdout parent task."""

    kept: list[tuple[str, dict[str, Any], str]] = []
    excluded: list[str] = []
    for row in rows:
        task_id = row[0]
        if holdout_ids.intersection(task_id.split("_")):
            excluded.append(task_id)
        else:
            kept.append(row)
    return kept, excluded


def _select(
    rows: list[tuple[str, dict[str, Any], str]], target: int, seed: int
) -> list[tuple[str, dict[str, Any], str]]:
    candidates = sorted(
        (
            _hash_int(seed, "original-nvarc-task", task_id),
            task_id,
            source,
            len(task["train"]),
        )
        for task_id, task, source in rows
        if 2 <= len(task["train"]) <= 5
    )
    specs = _select_exact_support_budget(candidates, target)
    by_id = {task_id: (task, source) for task_id, task, source in rows}
    return [(task_id, by_id[task_id][0], by_id[task_id][1]) for _score, task_id, _source, _count in specs]


def _audit(
    rows: list[tuple[str, dict[str, Any], str]], holdout: dict[tuple[Any, ...], set[str]], concept_root: Path
) -> dict[str, Any]:
    coarse = 0
    overlaps: list[str] = []
    for task_id, task, _source in rows:
        signature = _coarse_signature(task)
        if signature not in holdout:
            continue
        coarse += 1
        if _canonical_hash(task_id, task, concept_root) in holdout[signature]:
            overlaps.append(task_id)
    return {
        "tasks": len(rows),
        "coarse_candidates": coarse,
        "canonical_overlap_count": len(overlaps),
        "canonical_overlaps": overlaps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-jsonl-gz", type=Path, required=True)
    parser.add_argument("--holdout-challenges", type=Path, required=True)
    parser.add_argument("--holdout-solutions", type=Path, required=True)
    parser.add_argument("--concept-code-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--support-pairs", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument(
        "--exclude-holdout-parent-lineage",
        action="store_true",
        help="Exclude rows whose underscore-delimited task id contains a holdout task id.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.support_pairs <= 0:
        raise ValueError("support-pairs must be positive")
    output = args.output_root.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)
    all_rows = _load_rows(args.old_jsonl_gz.resolve())
    holdout_ids = set(json.loads(args.holdout_challenges.read_text(encoding="utf-8")))
    parent_clean_rows, lineage_matches = _exclude_holdout_parent_lineage(all_rows, holdout_ids)
    rows = parent_clean_rows if args.exclude_holdout_parent_lineage else all_rows
    lineage_filter: dict[str, Any] = {
        "enabled": args.exclude_holdout_parent_lineage,
        "algorithm": "underscore_component_exact_holdout_task_id_v1",
        "rows_before": len(all_rows),
        "matched_rows": len(lineage_matches),
        "excluded_rows": (len(lineage_matches) if args.exclude_holdout_parent_lineage else 0),
        "parent_clean_rows_available": len(parent_clean_rows),
        "rows_after": len(rows),
        "holdout_parent_ids": len(holdout_ids),
        "matched_task_ids_sha256": hashlib.sha256("\n".join(sorted(lineage_matches)).encode("utf-8")).hexdigest(),
    }
    if args.exclude_holdout_parent_lineage:
        assert not any(holdout_ids.intersection(task_id.split("_")) for task_id, _task, _source in rows)
    selected = _select(rows, args.support_pairs, args.seed)
    _selected_parent_clean, selected_lineage_matches = _exclude_holdout_parent_lineage(selected, holdout_ids)
    lineage_filter["selected_matched_rows"] = len(selected_lineage_matches)
    holdout, fingerprint = _load_holdout(
        args.holdout_challenges.resolve(), args.holdout_solutions.resolve(), args.concept_code_root.resolve()
    )
    audit = _audit(selected, holdout, args.concept_code_root.resolve())
    arm = output / "nvarc_original"
    stats = _build_dataset(arm, selected, "nvarc_original", args.seed)
    probe = _build_dataset(output / "nvarc_original_probe", selected[:64], "nvarc_original", args.seed)
    combined_audit = {
        **audit,
        "parent_lineage_overlap_count": len(selected_lineage_matches),
        "canonical_fingerprint_algorithm": fingerprint,
        "parent_lineage_algorithm": lineage_filter["algorithm"],
        "contaminated": bool(audit["canonical_overlap_count"] or selected_lineage_matches),
    }
    manifest = {
        "format_version": 1,
        "status": "complete",
        "seed": args.seed,
        "requested_support_pairs": args.support_pairs,
        "source_policy": "original public NVARC augmented chat rows; no bug correction",
        "source": {
            "path": str(args.old_jsonl_gz.resolve()),
            "sha256": _sha256(args.old_jsonl_gz.resolve()),
            "rows_available": len(all_rows),
        },
        "lineage_filter": lineage_filter,
        "holdout_audit": combined_audit,
        "arms": {"nvarc_original": {"path": str(arm), **stats, "probe": probe}},
    }
    (output / "experiment_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "holdout30_overlap_audit.json").write_text(
        json.dumps(
            {"arms": {"nvarc_original": combined_audit}},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
