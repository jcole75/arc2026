#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TextIO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.nvarc_pretraining import (  # noqa: E402
    DEFAULT_NVARC_TRAIN_SUBSETS,
    NVARCPretrainingError,
    convert_nvarc_augmented_corpus,
    convert_messages_to_pretraining_record,
)

try:
    from datasets import Dataset
except ImportError:  # pragma: no cover - optional dependency
    Dataset = None  # type: ignore


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return proc.stdout


def _list_dataset_files(dataset: str) -> list[dict[str, str]]:
    stdout = _run(["kaggle", "datasets", "files", dataset, "--page-size", "200", "--csv"])
    lines = [
        line
        for line in stdout.splitlines()
        if line.strip()
        and not line.startswith("Next Page Token = ")
        and not line.startswith("Warning:")
    ]
    return list(csv.DictReader(lines))


def _output_temp_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".tmp")


def _progress_state_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".state.json")


def _open_output_writer(path: Path, *, append: bool) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz") or ".jsonl.gz" in path.name:
        mode = "at" if append else "wt"
        return gzip.open(path, mode, encoding="utf-8")
    mode = "a" if append else "w"
    return path.open(mode, encoding="utf-8")


def _subset_file_records(records: list[dict[str, str]], subset: str) -> list[dict[str, str]]:
    subset_records = [row for row in records if str(row.get("name") or "").strip().startswith(f"{subset}/")]
    if not subset_records:
        raise SystemExit(f"No Kaggle files found for subset '{subset}'.")
    return subset_records


def _arrow_file_records(records: list[dict[str, str]], subset: str) -> list[dict[str, str]]:
    subset_records = _subset_file_records(records, subset)
    arrow_records = [
        row
        for row in subset_records
        if str(row.get("name") or "").strip().startswith(f"{subset}/data-")
        and str(row.get("name") or "").strip().endswith(".arrow")
    ]
    if not arrow_records:
        raise SystemExit(f"No Arrow data files found for subset '{subset}'.")
    return sorted(arrow_records, key=lambda row: str(row.get("name") or ""))


def _expected_size_bytes(record: dict[str, str]) -> int | None:
    value = str(record.get("size") or "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _download_file_via_kaggle(*, dataset: str, record: dict[str, str], raw_cache_root: Path) -> Path:
    rel_name = str(record.get("name") or "").strip()
    if not rel_name:
        raise SystemExit("Encountered a Kaggle dataset file record with no name.")

    local_path = raw_cache_root / rel_name
    expected_size = _expected_size_bytes(record)
    if local_path.exists() and local_path.is_file():
        local_size = local_path.stat().st_size
        if expected_size is None or local_size == expected_size:
            print(f"Reusing {rel_name} -> {local_path.parent}")
            return local_path
        local_path.unlink()

    parent = local_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {rel_name} -> {parent}")
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-f",
        rel_name,
        "-p",
        str(parent),
        "--force",
    ]
    attempts = 5
    for attempt in range(1, attempts + 1):
        try:
            subprocess.run(cmd, check=True)
            break
        except subprocess.CalledProcessError:
            if attempt >= attempts:
                raise
            wait_seconds = 5 * (2 ** (attempt - 1))
            print(
                f"Kaggle download failed for {rel_name} (attempt {attempt}/{attempts}). "
                f"Retrying in {wait_seconds}s..."
            )
            time.sleep(wait_seconds)

    if expected_size is not None and local_path.stat().st_size != expected_size:
        raise SystemExit(
            f"Downloaded file size mismatch for {rel_name}: expected {expected_size}, "
            f"got {local_path.stat().st_size}."
        )
    return local_path


def _subset_output_path(*, output_dir: Path, subset: str, compression: str) -> Path:
    suffix = ".jsonl.gz" if compression == "gzip" else ".jsonl"
    return output_dir / f"{subset}{suffix}"


def _load_subset_progress(state_path: Path) -> dict[str, object]:
    if not state_path.exists():
        return {
            "completed_files": [],
            "rows_seen": 0,
            "rows_written": 0,
            "rows_skipped": 0,
            "downloaded_files": [],
        }
    return json.loads(state_path.read_text(encoding="utf-8"))


def _write_subset_progress(
    *,
    state_path: Path,
    completed_files: list[str],
    rows_seen: int,
    rows_written: int,
    rows_skipped: int,
    downloaded_files: list[str],
) -> None:
    payload = {
        "completed_files": completed_files,
        "rows_seen": rows_seen,
        "rows_written": rows_written,
        "rows_skipped": rows_skipped,
        "downloaded_files": downloaded_files,
    }
    state_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _append_arrow_dataset_rows(
    *,
    arrow_path: Path,
    handle: TextIO,
    subset: str,
    prompt_format: str,
    holdout_mode: str,
) -> tuple[int, int, int]:
    if Dataset is None:  # pragma: no cover - import guarded above
        raise SystemExit("datasets package is required to stream-convert Kaggle Arrow shards.")

    dataset_obj = Dataset.from_file(str(arrow_path))
    rows_seen = 0
    rows_written = 0
    rows_skipped = 0

    for row in dataset_obj:
        rows_seen += 1
        try:
            record = convert_messages_to_pretraining_record(
                row.get("messages"),
                prompt_format=prompt_format,
                holdout_mode=holdout_mode,
            )
        except NVARCPretrainingError:
            rows_skipped += 1
            continue

        record["puzzle_name"] = row.get("puzzle_name")
        record["source_subset"] = subset
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")
        rows_written += 1

    handle.flush()
    return rows_seen, rows_written, rows_skipped


def _convert_subset_via_streamed_arrow_files(
    *,
    dataset: str,
    subset_records: list[dict[str, str]],
    raw_cache_root: Path,
    output_dir: Path,
    subset: str,
    prompt_format: str,
    holdout_mode: str,
    compression: str,
    cleanup_raw: bool,
) -> dict[str, object]:
    output_path = _subset_output_path(output_dir=output_dir, subset=subset, compression=compression)
    temp_output_path = _output_temp_path(output_path)
    state_path = _progress_state_path(output_path)
    subset_root = raw_cache_root / subset

    if temp_output_path.exists() ^ state_path.exists():
        if temp_output_path.exists():
            temp_output_path.unlink()
        if state_path.exists():
            state_path.unlink()

    progress = _load_subset_progress(state_path)
    completed_files = [str(item) for item in progress.get("completed_files", [])]
    completed_set = set(completed_files)
    downloaded_files = [str(item) for item in progress.get("downloaded_files", [])]
    rows_seen = int(progress.get("rows_seen", 0))
    rows_written = int(progress.get("rows_written", 0))
    rows_skipped = int(progress.get("rows_skipped", 0))

    if completed_set and not temp_output_path.exists():
        state_path.unlink(missing_ok=True)
        completed_files = []
        completed_set = set()
        downloaded_files = []
        rows_seen = 0
        rows_written = 0
        rows_skipped = 0

    append_mode = bool(completed_set and temp_output_path.exists())
    with _open_output_writer(temp_output_path, append=append_mode) as handle:
        for record in subset_records:
            rel_name = str(record.get("name") or "").strip()
            if rel_name in completed_set:
                local_path = raw_cache_root / rel_name
                if cleanup_raw and local_path.exists():
                    local_path.unlink()
                continue

            local_path = _download_file_via_kaggle(
                dataset=dataset,
                record=record,
                raw_cache_root=raw_cache_root,
            )
            if rel_name not in downloaded_files:
                downloaded_files.append(rel_name)

            shard_seen, shard_written, shard_skipped = _append_arrow_dataset_rows(
                arrow_path=local_path,
                handle=handle,
                subset=subset,
                prompt_format=prompt_format,
                holdout_mode=holdout_mode,
            )
            rows_seen += shard_seen
            rows_written += shard_written
            rows_skipped += shard_skipped
            completed_files.append(rel_name)
            completed_set.add(rel_name)
            _write_subset_progress(
                state_path=state_path,
                completed_files=completed_files,
                rows_seen=rows_seen,
                rows_written=rows_written,
                rows_skipped=rows_skipped,
                downloaded_files=downloaded_files,
            )

            if cleanup_raw and local_path.exists():
                local_path.unlink()

    temp_output_path.replace(output_path)
    state_path.unlink(missing_ok=True)
    if cleanup_raw and subset_root.exists():
        shutil.rmtree(subset_root, ignore_errors=True)

    return {
        "subset": subset,
        "input_dir": str(subset_root.resolve()),
        "output_path": str(output_path.resolve()),
        "rows_seen": rows_seen,
        "rows_written": rows_written,
        "rows_skipped": rows_skipped,
        "prompt_format": prompt_format,
        "holdout_mode": holdout_mode,
        "downloaded_files": downloaded_files,
        "skipped_existing": False,
    }


def _convert_sequential_with_optional_download(
    *,
    dataset: str,
    raw_cache_root: Path,
    output_dir: Path,
    subsets: list[str],
    prompt_format: str,
    holdout_mode: str,
    compression: str,
    download_via_kaggle: bool,
    cleanup_raw: bool,
    skip_existing: bool,
) -> dict[str, object]:
    subset_stats: list[dict[str, object]] = []
    total_rows_seen = 0
    total_rows_written = 0
    total_rows_skipped = 0
    dataset_records = _list_dataset_files(dataset) if download_via_kaggle else []

    for subset in subsets:
        output_path = _subset_output_path(output_dir=output_dir, subset=subset, compression=compression)
        if skip_existing and output_path.exists() and output_path.stat().st_size > 0:
            print(f"Skipping {subset}: existing output found at {output_path}")
            subset_stats.append(
                {
                    "subset": subset,
                    "input_dir": str((raw_cache_root / subset).resolve()),
                    "output_path": str(output_path.resolve()),
                    "rows_seen": 0,
                    "rows_written": 0,
                    "rows_skipped": 0,
                    "prompt_format": prompt_format,
                    "holdout_mode": holdout_mode,
                    "downloaded_files": [],
                    "skipped_existing": True,
                }
            )
            continue

        if download_via_kaggle:
            subset_records = _arrow_file_records(dataset_records, subset)
            stats = _convert_subset_via_streamed_arrow_files(
                dataset=dataset,
                subset_records=subset_records,
                raw_cache_root=raw_cache_root,
                output_dir=output_dir,
                subset=subset,
                prompt_format=prompt_format,
                holdout_mode=holdout_mode,
                compression=compression,
                cleanup_raw=cleanup_raw,
            )
        else:
            stats = convert_nvarc_augmented_corpus(
                raw_cache_root,
                output_dir,
                subsets=[subset],
                prompt_format=prompt_format,
                holdout_mode=holdout_mode,
                compression=compression,
            )["subset_stats"][0]

        subset_stats.append(stats)
        total_rows_seen += int(stats["rows_seen"])
        total_rows_written += int(stats["rows_written"])
        total_rows_skipped += int(stats["rows_skipped"])

        if cleanup_raw and not download_via_kaggle:
            subset_root = raw_cache_root / subset
            if subset_root.exists():
                shutil.rmtree(subset_root)

    summary = {
        "input_root": str(raw_cache_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "subsets": subsets,
        "prompt_format": prompt_format,
        "holdout_mode": holdout_mode,
        "compression": compression,
        "download_via_kaggle": download_via_kaggle,
        "cleanup_raw": cleanup_raw,
        "skip_existing": skip_existing,
        "kaggle_dataset": dataset if download_via_kaggle else None,
        "total_rows_seen": total_rows_seen,
        "total_rows_written": total_rows_written,
        "total_rows_skipped": total_rows_skipped,
        "subset_stats": subset_stats,
    }
    (output_dir / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the public NVARC augmented puzzle corpus into CodeT5-compatible pretraining JSONL shards."
    )
    parser.add_argument(
        "--input-root",
        default=None,
        help="Root directory of the downloaded NVARC augmented corpus. Supports either the dataset root or its grids_v15 subdir.",
    )
    parser.add_argument(
        "--download-via-kaggle",
        action="store_true",
        help="Fetch the requested subsets directly with the Kaggle CLI before converting them.",
    )
    parser.add_argument(
        "--kaggle-dataset",
        default="sorokin/nvarc-augmented-puzzles",
        help="Kaggle dataset slug used when --download-via-kaggle is set.",
    )
    parser.add_argument(
        "--raw-cache-root",
        default="data/raw/nvarc-augmented-puzzles",
        help="Where downloaded/raw NVARC subset folders should live during conversion.",
    )
    parser.add_argument(
        "--cleanup-raw",
        action="store_true",
        help="Delete each raw subset after it has been converted. Useful when disk space is tight.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip subsets whose converted output shard already exists.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/pretraining/nvarc_augmented_codet5",
        help="Destination directory for prompt/correct_answer JSONL shards.",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=list(DEFAULT_NVARC_TRAIN_SUBSETS),
        help="Subset directories to convert. Defaults to the full NVARC SFT mix.",
    )
    parser.add_argument(
        "--prompt-format",
        default="legacy",
        choices=["legacy", "nvarc_chat"],
        help="Target prompt format for the converted records.",
    )
    parser.add_argument(
        "--holdout-mode",
        default="last",
        choices=["last"],
        help="How to choose the supervised target pair from each NVARC message trace.",
    )
    parser.add_argument(
        "--compression",
        default="gzip",
        choices=["gzip", "none"],
        help="Shard compression mode. The repo loader supports .jsonl.gz directly.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.download_via_kaggle:
        raw_cache_root = Path(args.raw_cache_root).expanduser().resolve()
        raw_cache_root.mkdir(parents=True, exist_ok=True)
        summary = _convert_sequential_with_optional_download(
            dataset=args.kaggle_dataset,
            raw_cache_root=raw_cache_root,
            output_dir=output_dir,
            subsets=list(args.subsets),
            prompt_format=args.prompt_format,
            holdout_mode=args.holdout_mode,
            compression=args.compression,
            download_via_kaggle=True,
            cleanup_raw=args.cleanup_raw,
            skip_existing=args.skip_existing,
        )
    else:
        if not args.input_root:
            raise SystemExit("--input-root is required unless --download-via-kaggle is set.")
        summary = convert_nvarc_augmented_corpus(
            args.input_root,
            output_dir,
            subsets=args.subsets,
            prompt_format=args.prompt_format,
            holdout_mode=args.holdout_mode,
            compression=args.compression,
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
