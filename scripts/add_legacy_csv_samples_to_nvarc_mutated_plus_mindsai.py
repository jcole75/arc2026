#!/usr/bin/env python3
"""Add sampled legacy CSV rows to the NVARC mutated-plus-MindsAI dataset."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import time
from pathlib import Path
from typing import Any, Iterator
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_nvarc_mutated_plus_mindsai import (  # noqa: E402
    merge_task_sources,
    write_pair_count_histogram,
)
from scripts.build_nvarc_task_pretraining import build_pretraining_jsonl  # noqa: E402
from src.modules.grid_utils import is_grid, prompt_to_arc_task  # noqa: E402


DEFAULT_DATASET_DIR = PROJECT_ROOT / "nvarc_mutated_plus_mindsai"
DEFAULT_CODEIT_ZIP = Path("/media/jcole75/8T/codeit_auged.csv.zip")
DEFAULT_MUT_ZIP = Path("/media/jcole75/8T/mut_dataset_auged.csv.zip")


def _iter_zip_csv_rows(zip_path: Path) -> Iterator[tuple[int, str, dict[str, str]]]:
    with ZipFile(zip_path) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise RuntimeError(f"Expected exactly one CSV member in {zip_path}, found {csv_members}")
        member_name = csv_members[0]
        with archive.open(member_name) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            reader = csv.DictReader(text)
            for row_index, row in enumerate(reader):
                yield row_index, member_name, row


def _legacy_row_to_task(
    *,
    row: dict[str, str],
    row_index: int,
    valid_ordinal: int,
    source_label: str,
    zip_path: Path,
    csv_member: str,
    sample_seed: int,
    output_index: int,
) -> dict[str, Any] | None:
    prompt = row.get("prompt") or ""
    answer = row.get("correct_answer") or row.get("answer") or ""
    task = prompt_to_arc_task(prompt, answer)
    if not task or not task.get("train") or not task.get("test"):
        return None
    test0 = task["test"][0]
    if not isinstance(test0, dict) or not is_grid(test0.get("input")) or not is_grid(test0.get("output")):
        return None
    source_row_id = row.get("id") or row.get("") or str(row_index)
    task["id"] = f"nvarc-mutated-plus-mindsai-{source_label}-{output_index:09d}"
    task["metadata"] = {
        "kind": "legacy_csv_converted_task",
        "source_kind": source_label,
        "source_zip": str(zip_path),
        "source_csv_member": csv_member,
        "source_row_id": source_row_id,
        "source_row_index": row_index,
        "valid_ordinal": valid_ordinal,
        "sample_seed": sample_seed,
        "train_pair_count": len(task["train"]),
        "test_pair_count": len(task["test"]),
    }
    return task


def _count_valid_rows(zip_path: Path, *, source_label: str, progress_interval: int) -> dict[str, Any]:
    started = time.time()
    rows_seen = 0
    valid_rows = 0
    invalid_rows = 0
    csv_member = ""
    for row_index, member_name, row in _iter_zip_csv_rows(zip_path):
        rows_seen = row_index + 1
        csv_member = member_name
        task = prompt_to_arc_task(row.get("prompt") or "", row.get("correct_answer") or row.get("answer") or "")
        if task and task.get("train") and task.get("test") and is_grid(task["test"][0].get("output")):
            valid_rows += 1
        else:
            invalid_rows += 1
        if progress_interval and rows_seen % progress_interval == 0:
            elapsed = time.time() - started
            print(
                f"[{source_label}] counted {rows_seen} rows, valid={valid_rows} "
                f"({rows_seen / max(elapsed, 1e-9):.1f} rows/s)",
                flush=True,
            )
    return {
        "zip_path": str(zip_path),
        "csv_member": csv_member,
        "rows_seen": rows_seen,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "elapsed_seconds": round(time.time() - started, 3),
    }


def sample_legacy_csv_to_tasks(
    *,
    zip_path: Path,
    output_path: Path,
    source_label: str,
    sample_count: int,
    seed: int,
    progress_interval: int,
) -> dict[str, Any]:
    count_summary = _count_valid_rows(zip_path, source_label=source_label, progress_interval=progress_interval)
    valid_rows = int(count_summary["valid_rows"])
    if valid_rows < sample_count:
        raise RuntimeError(f"{source_label} has only {valid_rows} valid rows; need {sample_count}")

    rng = random.Random(seed)
    selected_ordinals = set(rng.sample(range(valid_rows), sample_count))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".tmp")
    if temp_path.exists():
        temp_path.unlink()

    started = time.time()
    rows_seen = 0
    valid_ordinal = 0
    written = 0
    skipped_selected = 0
    train_pair_counts: dict[str, int] = {}
    with temp_path.open("w", encoding="utf-8") as dest:
        for row_index, member_name, row in _iter_zip_csv_rows(zip_path):
            rows_seen = row_index + 1
            task_probe = prompt_to_arc_task(
                row.get("prompt") or "",
                row.get("correct_answer") or row.get("answer") or "",
            )
            if not (
                task_probe
                and task_probe.get("train")
                and task_probe.get("test")
                and is_grid(task_probe["test"][0].get("output"))
            ):
                continue
            current_ordinal = valid_ordinal
            valid_ordinal += 1
            if current_ordinal not in selected_ordinals:
                continue

            source_row_id = row.get("id") or row.get("") or str(row_index)
            task_probe["id"] = f"nvarc-mutated-plus-mindsai-{source_label}-{written:09d}"
            task_probe["metadata"] = {
                "kind": "legacy_csv_converted_task",
                "source_kind": source_label,
                "source_zip": str(zip_path),
                "source_csv_member": member_name,
                "source_row_id": source_row_id,
                "source_row_index": row_index,
                "valid_ordinal": current_ordinal,
                "sample_seed": seed,
                "train_pair_count": len(task_probe["train"]),
                "test_pair_count": len(task_probe["test"]),
            }
            if not is_grid(task_probe["test"][0].get("input")):
                skipped_selected += 1
                continue
            dest.write(json.dumps(task_probe, ensure_ascii=True) + "\n")
            train_pair_key = str(len(task_probe["train"]))
            train_pair_counts[train_pair_key] = train_pair_counts.get(train_pair_key, 0) + 1
            written += 1
            if progress_interval and written % progress_interval == 0:
                elapsed = time.time() - started
                print(
                    f"[{source_label}] wrote {written}/{sample_count} sampled tasks "
                    f"({written / max(elapsed, 1e-9):.1f}/s)",
                    flush=True,
                )
            if written >= sample_count:
                break

    temp_path.replace(output_path)
    if written != sample_count:
        raise RuntimeError(f"{source_label} wrote {written}/{sample_count} tasks")

    return {
        "source_label": source_label,
        "zip_path": str(zip_path),
        "output_path": str(output_path),
        "sample_count": sample_count,
        "sample_seed": seed,
        "count_summary": count_summary,
        "second_pass_rows_seen": rows_seen,
        "written_tasks": written,
        "skipped_selected": skipped_selected,
        "train_pair_counts": dict(sorted(train_pair_counts.items(), key=lambda kv: int(kv[0]))),
        "elapsed_seconds": round(time.time() - started, 3),
    }


def _write_readme(dataset_dir: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# NVARC Mutated Plus MindsAI",
        "",
        "Local merged NVARC-style ARC task dataset.",
        "",
        "Contents:",
        "- `tasks.jsonl`: merged raw ARC task records, deterministically shuffled.",
        "- `pretraining_nvarc_chat.jsonl.gz`: prompt/completion rows derived from `tasks.jsonl`.",
        "- `raw_augmented/rearc_eval_tasks.jsonl`: stochastic generator tasks from michod `re_arc_eval`.",
        "- `raw_augmented/arc15_tasks.jsonl`: stochastic generator tasks from ARC-1.5 `task_pairs`.",
        "- `legacy_converted/codeit_auged_50k_tasks.jsonl`: sampled and converted legacy CodeIt CSV rows.",
        "- `legacy_converted/mut_dataset_auged_100k_tasks.jsonl`: sampled and converted legacy mutated CSV rows.",
        "- `manifest.json`: counts, sources, checksums, and augmentation decisions.",
        "",
        "Current row counts:",
        f"- merged tasks: {manifest['merge']['written_tasks']}",
        f"- pretraining rows: {manifest['pretraining']['rows_written']}",
        "",
        "Augmentation decision:",
        manifest["augmentation_decision"],
        "",
    ]
    (dataset_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def add_samples(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    legacy_dir = dataset_dir / "legacy_converted"
    previous_tasks = dataset_dir / "tasks.jsonl"
    previous_manifest_path = dataset_dir / "manifest.json"
    if not previous_tasks.exists():
        raise FileNotFoundError(previous_tasks)
    previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))

    codeit_tasks = legacy_dir / "codeit_auged_50k_tasks.jsonl"
    mut_tasks = legacy_dir / "mut_dataset_auged_100k_tasks.jsonl"
    legacy_sources = {
        "codeit_auged": sample_legacy_csv_to_tasks(
            zip_path=args.codeit_zip,
            output_path=codeit_tasks,
            source_label="codeit_auged",
            sample_count=args.codeit_sample_count,
            seed=args.seed + 401,
            progress_interval=args.progress_interval,
        ),
        "mut_dataset_auged": sample_legacy_csv_to_tasks(
            zip_path=args.mut_zip,
            output_path=mut_tasks,
            source_label="mut_dataset_auged",
            sample_count=args.mut_sample_count,
            seed=args.seed + 402,
            progress_interval=args.progress_interval,
        ),
    }

    merged_tasks_path = dataset_dir / "tasks.jsonl"
    merged = merge_task_sources(
        sources=[
            ("previous_nvarc_mutated_plus_mindsai_500k", previous_tasks),
            ("codeit_auged_legacy_converted_50k", codeit_tasks),
            ("mut_dataset_auged_legacy_converted_100k", mut_tasks),
        ],
        output_path=merged_tasks_path,
        shuffle_seed=args.seed + 403,
        shuffle_buckets=args.shuffle_buckets,
    )
    write_pair_count_histogram(
        path=dataset_dir / "pair_count_histogram.csv",
        train_pair_counts=merged["train_pair_counts"],
        test_pair_counts=merged["test_pair_counts"],
    )
    pretraining_path = dataset_dir / "pretraining_nvarc_chat.jsonl.gz"
    pretraining = build_pretraining_jsonl(
        input_path=merged_tasks_path,
        output_path=pretraining_path,
        prompt_format="nvarc_chat",
        limit=None,
    )

    manifest = dict(previous_manifest)
    manifest["name"] = "nvarc_mutated_plus_mindsai"
    manifest["created_at_unix"] = int(time.time())
    manifest["outputs"] = {
        "output_dir": str(dataset_dir),
        "tasks_jsonl": str(merged_tasks_path),
        "pretraining_nvarc_chat": str(pretraining_path),
        "pair_count_histogram": str(dataset_dir / "pair_count_histogram.csv"),
        "raw_augmented_dir": str(dataset_dir / "raw_augmented"),
        "legacy_converted_dir": str(legacy_dir),
    }
    manifest["settings"] = dict(manifest.get("settings") or {})
    manifest["settings"]["legacy_csv_addition"] = {
        "seed": args.seed,
        "codeit_sample_count": args.codeit_sample_count,
        "mut_sample_count": args.mut_sample_count,
        "shuffle_buckets": args.shuffle_buckets,
        "shuffle_seed": args.seed + 403,
    }
    manifest["legacy_converted_sources"] = legacy_sources
    manifest["previous_merge_before_legacy_csv_addition"] = previous_manifest.get("merge")
    manifest["merge"] = merged
    manifest["pretraining"] = pretraining
    manifest["augmentation_decision"] = (
        str(manifest.get("augmentation_decision") or "").rstrip()
        + " CodeIt and mut_dataset legacy CSV rows were sampled deterministically, converted back "
        "to canonical ARC task JSON with prompt_to_arc_task, and added without extra augmentation."
    ).strip()
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    _write_readme(dataset_dir, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--codeit-zip", type=Path, default=DEFAULT_CODEIT_ZIP)
    parser.add_argument("--mut-zip", type=Path, default=DEFAULT_MUT_ZIP)
    parser.add_argument("--codeit-sample-count", type=int, default=50000)
    parser.add_argument("--mut-sample-count", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260504)
    parser.add_argument("--shuffle-buckets", type=int, default=256)
    parser.add_argument("--progress-interval", type=int, default=50000)
    args = parser.parse_args()
    args.shuffle_buckets = max(1, args.shuffle_buckets)
    args.progress_interval = max(0, args.progress_interval)
    return args


def main() -> None:
    manifest = add_samples(parse_args())
    print(
        json.dumps(
            {
                "output_dir": manifest["outputs"]["output_dir"],
                "tasks": manifest["merge"]["written_tasks"],
                "pretraining_rows": manifest["pretraining"]["rows_written"],
                "legacy_sources": {
                    key: value["written_tasks"]
                    for key, value in manifest["legacy_converted_sources"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
