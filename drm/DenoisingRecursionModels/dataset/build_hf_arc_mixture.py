"""Build a family-balanced DRM dataset from the ARC long-mix HF sources.

The T5Gemma long-mix consumes three Hugging Face datasets. DRM trains on task
families rather than prompt/answer records, so this builder converts one HF row
into one DRM puzzle family and allocates rows with exact source counts. The
default 80/15/5 mixture is enforced at the group/family unit sampled by DRM.
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import pathlib
import re
import shutil
import time
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

try:  # Optional fast path for multi-gigabyte ARC-Mega JSONL shards.
    import orjson
except ImportError:  # pragma: no cover - exercised on minimal local installs
    orjson = None

from dataset.common import PuzzleDatasetMetadata


MIXTURE_VERSION = "drm-hf-family-mixture-v3-manifest-stratified-shuffledmega"
ARCMaxGridSize = 30


def arc_grid_to_np(grid: Any) -> np.ndarray:
    array = np.asarray(grid)
    if array.ndim != 2 or not all(1 <= size <= ARCMaxGridSize for size in array.shape):
        raise ValueError(f"invalid ARC grid shape: {array.shape}")
    if not np.all((array >= 0) & (array <= 9)):
        raise ValueError("ARC grid colors must be in 0..9")
    return array.astype(np.uint8)


def encode_grid_pair(
    input_grid: np.ndarray, output_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Encode two top-left-aligned grids using DRM's PAD/EOS/color tokens."""
    encoded: list[np.ndarray] = []
    for grid in (input_grid, output_grid):
        height, width = grid.shape
        canvas = np.zeros((ARCMaxGridSize, ARCMaxGridSize), dtype=np.uint8)
        canvas[:height, :width] = grid + 2
        if height < ARCMaxGridSize:
            canvas[height, :width] = 1
        if width < ARCMaxGridSize:
            canvas[:height, width] = 1
        encoded.append(canvas.reshape(-1))
    return encoded[0], encoded[1]


@dataclass(frozen=True)
class SourceSpec:
    name: str
    dataset_name: str
    revision: str
    weight: float
    row_parser: str
    sampling_strategy: str = ""


DEFAULT_SOURCES = (
    SourceSpec(
        name="nvarc_v2",
        dataset_name="mindware/nvarc-augmented-rebuilt-v2-balanced",
        revision="a748322f698f816ca431861084efc8d7974eb2ac",
        weight=0.80,
        row_parser="messages",
        sampling_strategy="component_parquet",
    ),
    SourceSpec(
        name="arc_mega",
        dataset_name="mindware/arc-agi-mega",
        revision="d5c0d62456f7101b32446743c1c502de51b5f3ba",
        weight=0.15,
        row_parser="arc_json",
        sampling_strategy="mega_shuffled_gzip_prefix",
    ),
    SourceSpec(
        name="arc_gen_v2",
        dataset_name="mindware/nvarc-arc-gen-v2-addon",
        revision="434399a10f95ddcb62a09e16ecbbc9878ee1d818",
        weight=0.05,
        row_parser="messages",
        sampling_strategy="sharded_parquet",
    ),
    SourceSpec(
        name="concept_forge",
        dataset_name="jcole75/arc-concept-forge-validated-20260802",
        revision="main",
        weight=0.00,
        row_parser="concept_forge_jsonl",
        sampling_strategy="concept_forge_local_jsonl",
    ),
)


def allocate_weighted_counts(total: int, weights: Sequence[float]) -> list[int]:
    """Allocate an integer total with largest-remainder rounding."""
    if total <= 0:
        raise ValueError("total must be positive")
    positive = [max(0.0, float(weight)) for weight in weights]
    weight_sum = sum(positive)
    if weight_sum <= 0:
        raise ValueError("source weights must sum to > 0")
    exact = [total * weight / weight_sum for weight in positive]
    counts = [int(value) for value in exact]
    remaining = total - sum(counts)
    order = sorted(
        range(len(weights)),
        key=lambda idx: (exact[idx] - counts[idx], positive[idx], -idx),
        reverse=True,
    )
    for idx in order[:remaining]:
        counts[idx] += 1
    return counts


def parse_digit_grid(value: Any) -> np.ndarray:
    """Parse the compact newline-separated digit grids used by NVARC rows."""
    if not isinstance(value, str):
        raise ValueError("grid content must be a string")
    rows = [line.strip() for line in value.strip().splitlines() if line.strip()]
    if not rows or any(not row.isdigit() for row in rows):
        raise ValueError("grid must contain non-empty rows of digits")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError("grid rows must have equal width")
    if len(rows) > ARCMaxGridSize or width > ARCMaxGridSize:
        raise ValueError(f"grid exceeds {ARCMaxGridSize}x{ARCMaxGridSize}")
    return np.asarray(
        [[ord(char) - ord("0") for char in row] for row in rows],
        dtype=np.uint8,
    )


def parse_messages_row(row: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert alternating NVARC user/assistant messages into grid pairs."""
    messages = row.get("messages")
    if not isinstance(messages, list):
        return []
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    pending_input: np.ndarray | None = None
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role == "user":
            try:
                pending_input = parse_digit_grid(message.get("content"))
            except ValueError:
                pending_input = None
        elif role == "assistant" and pending_input is not None:
            try:
                output = parse_digit_grid(message.get("content"))
            except ValueError:
                pending_input = None
                continue
            pairs.append((pending_input, output))
            pending_input = None
    return pairs


def parse_arc_json_row(row: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert an ARC-Mega train/test row into one DRM family."""
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for section in ("train", "test"):
        examples = row.get(section)
        if not isinstance(examples, Iterable):
            continue
        for example in examples:
            if not isinstance(example, dict) or "input" not in example or "output" not in example:
                continue
            try:
                pairs.append(
                    (arc_grid_to_np(example["input"]), arc_grid_to_np(example["output"]))
                )
            except (AssertionError, TypeError, ValueError):
                continue
    return pairs


ROW_PARSERS: dict[
    str, Callable[[dict[str, Any]], list[tuple[np.ndarray, np.ndarray]]]
] = {
    "messages": parse_messages_row,
    "arc_json": parse_arc_json_row,
    "concept_forge_jsonl": parse_arc_json_row,
}


def _row_identifier(source: SourceSpec, row: dict[str, Any], row_index: int) -> str:
    raw = (
        row.get("puzzle_name")
        or row.get("task_id")
        or row.get("id")
        or row.get("challenge_id")
    )
    if raw is None:
        stable = json.dumps(row, sort_keys=True, default=str, separators=(",", ":"))
        raw = hashlib.sha1(stable.encode("utf-8")).hexdigest()[:20]
    # The source-provided name or content hash is the identity. Appending the
    # iterator offset would make duplicate detection ineffective.
    return f"{source.name}:{raw}"


def _component_name(source: SourceSpec, identifier: str) -> str:
    """Extract coarse generator provenance from NVARC-style puzzle names."""
    if source.row_parser != "messages":
        return source.row_parser
    raw = identifier.split(":", 1)[-1].rsplit(":", 1)[0]
    # Names follow forms such as nvarc_full-0934a4d8_... and
    # symbolic_offspring-00576224-.... Preserve unknown layouts verbatim but
    # cap their cardinality in the manifest.
    match = re.match(r"^(.+?)-[0-9a-fA-F]{8}(?:[_-]|$)", raw)
    return match.group(1) if match else raw[:80]


def _stable_rng(seed: int, *parts: str) -> np.random.Generator:
    payload = "\0".join((str(seed), *parts)).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return np.random.default_rng(entropy)


def _load_repo_json(source: SourceSpec, filename: str) -> dict[str, Any]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - integration-only failure
        raise RuntimeError("Install huggingface-hub to build the HF mixture") from exc
    path = hf_hub_download(
        source.dataset_name,
        filename,
        repo_type="dataset",
        revision=source.revision,
    )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _plan_hash(plan: Any) -> str:
    encoded = json.dumps(
        plan, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def plan_stratified_windows(
    *,
    start: int,
    rows: int,
    quota: int,
    seed: int,
    label: str,
    target_window_rows: int = 1024,
) -> list[dict[str, Any]]:
    """Plan deterministic, disjoint windows spread over a contiguous range."""
    if quota < 0 or rows < 0 or quota > rows:
        raise ValueError(f"invalid range/quota: start={start}, rows={rows}, quota={quota}")
    if quota == 0:
        return []
    strata = max(1, (quota + target_window_rows - 1) // target_window_rows)
    if quota >= 4:
        strata = max(4, strata)
    strata = min(quota, strata)
    bounds = [start + (rows * index) // strata for index in range(strata + 1)]
    widths = [bounds[index + 1] - bounds[index] for index in range(strata)]
    quotas = allocate_weighted_counts(quota, widths)
    rng = _stable_rng(seed, label, "stratified-windows")
    windows: list[dict[str, Any]] = []
    for index, (lower, upper, count) in enumerate(
        zip(bounds[:-1], bounds[1:], quotas)
    ):
        if count == 0:
            continue
        if count > upper - lower:
            raise AssertionError("window quota exceeds its stratum")
        max_start = upper - count
        window_start = (
            lower
            if max_start == lower
            else int(rng.integers(lower, max_start + 1))
        )
        windows.append(
            {
                "label": label,
                "stratum": index,
                "start": window_start,
                "count": count,
                "range_start": lower,
                "range_stop": upper,
            }
        )
    if sum(item["count"] for item in windows) != quota:
        raise AssertionError("stratified window plan does not match quota")
    return windows


def _ensure_positive_counts(counts: list[int]) -> list[int]:
    """Touch every shard when the requested total can support it."""
    if sum(counts) < len(counts):
        return counts
    for index, count in enumerate(counts):
        if count != 0:
            continue
        donor = max(range(len(counts)), key=lambda candidate: counts[candidate])
        if counts[donor] <= 1:
            raise AssertionError("cannot make all shard allocations positive")
        counts[donor] -= 1
        counts[index] = 1
    return counts


def _package_files(package_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    files = []
    for entry in package_manifest["files"]:
        name = Path(entry["output"]).name
        files.append(
            {
                "path": f"data/train/{name}",
                "rows": int(entry["rows"]),
            }
        )
    if not files or any(item["rows"] <= 0 for item in files):
        raise RuntimeError("package manifest has no usable train Parquet files")
    return files


def _read_parquet_selections(
    source: SourceSpec,
    files: Sequence[dict[str, Any]],
    selections: Sequence[tuple[int, str]],
) -> tuple[list[tuple[int, str, dict[str, Any]]], dict[str, Any]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - integration-only failure
        raise RuntimeError("Install pyarrow and huggingface-hub to sample Parquet") from exc

    file_ends: list[int] = []
    running = 0
    for item in files:
        running += int(item["rows"])
        file_ends.append(running)
    by_file: dict[int, list[tuple[int, int, str]]] = {}
    for global_index, expected_component in selections:
        file_index = bisect.bisect_right(file_ends, global_index)
        if file_index >= len(files):
            raise IndexError(f"global Parquet row {global_index} is out of range")
        file_start = 0 if file_index == 0 else file_ends[file_index - 1]
        by_file.setdefault(file_index, []).append(
            (global_index - file_start, global_index, expected_component)
        )

    output: list[tuple[int, str, dict[str, Any]]] = []
    row_groups_read = 0
    sampled_files: list[str] = []
    for file_index in sorted(by_file):
        item = files[file_index]
        local_path = hf_hub_download(
            repo_id=source.dataset_name,
            filename=item["path"],
            repo_type="dataset",
            revision=source.revision,
            token=os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_TOKEN"),
        )
        parquet = pq.ParquetFile(local_path)
        if parquet.metadata.num_rows != item["rows"]:
            raise RuntimeError(
                f"Parquet row mismatch for {item['path']}: "
                f"{parquet.metadata.num_rows} != {item['rows']}"
            )
        group_ends: list[int] = []
        group_running = 0
        for group_index in range(parquet.num_row_groups):
            group_running += parquet.metadata.row_group(group_index).num_rows
            group_ends.append(group_running)
        by_group: dict[int, list[tuple[int, int, str]]] = {}
        for local_index, global_index, component in by_file[file_index]:
            group_index = bisect.bisect_right(group_ends, local_index)
            group_start = 0 if group_index == 0 else group_ends[group_index - 1]
            by_group.setdefault(group_index, []).append(
                (local_index - group_start, global_index, component)
            )
        for group_index in sorted(by_group):
            records = by_group[group_index]
            table = parquet.read_row_group(group_index)
            offsets = pa.array([record[0] for record in records], type=pa.int64())
            rows = table.take(offsets).to_pylist()
            for (_, global_index, component), row in zip(records, rows):
                output.append((global_index, component, row))
            row_groups_read += 1
        sampled_files.append(item["path"])
        print(
            f"[{source.name}] read {len(by_file[file_index]):,} selected rows "
            f"from {item['path']}",
            flush=True,
        )
    return output, {
        "files_available": len(files),
        "files_sampled": sampled_files,
        "row_groups_read": row_groups_read,
    }


def _collect_parquet_source_families(
    source: SourceSpec,
    requested: int,
    *,
    seed: int,
    min_examples: int,
) -> tuple[list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]], dict[str, Any]]:
    package = _load_repo_json(source, "package_manifest.json")
    files = _package_files(package)
    file_rows = [int(item["rows"]) for item in files]
    if sum(file_rows) != int(package["rows"]):
        raise RuntimeError("Parquet package file rows do not match package total")

    windows: list[dict[str, Any]] = []
    component_quotas: dict[str, int] = {}
    if source.sampling_strategy == "component_parquet":
        manifest = _load_repo_json(source, "manifest.json")
        component_order = list(manifest["settings"]["sources"])
        rows_by_component = {
            name: int(manifest["written"]["rows_by_source"][name])
            for name in component_order
        }
        if sum(rows_by_component.values()) != sum(file_rows):
            raise RuntimeError("NVARC component rows do not match Parquet package rows")
        quotas = allocate_weighted_counts(
            requested, [rows_by_component[name] for name in component_order]
        )
        component_start = 0
        for name, quota in zip(component_order, quotas):
            component_quotas[name] = quota
            windows.extend(
                plan_stratified_windows(
                    start=component_start,
                    rows=rows_by_component[name],
                    quota=quota,
                    seed=seed,
                    label=name,
                )
            )
            component_start += rows_by_component[name]
    elif source.sampling_strategy == "sharded_parquet":
        quotas = _ensure_positive_counts(
            allocate_weighted_counts(requested, file_rows)
        )
        file_start = 0
        for item, quota in zip(files, quotas):
            component_quotas[item["path"]] = quota
            windows.extend(
                plan_stratified_windows(
                    start=file_start,
                    rows=int(item["rows"]),
                    quota=quota,
                    seed=seed,
                    label=item["path"],
                )
            )
            file_start += int(item["rows"])
    else:  # pragma: no cover - guarded by dispatcher
        raise ValueError(f"unsupported Parquet strategy: {source.sampling_strategy}")

    selections: list[tuple[int, str]] = []
    for window in windows:
        selections.extend(
            (index, str(window["label"]))
            for index in range(window["start"], window["start"] + window["count"])
        )
    if len(selections) != requested or len({item[0] for item in selections}) != requested:
        raise AssertionError("Parquet selection plan is not exact and unique")

    selected_rows, read_stats = _read_parquet_selections(source, files, selections)
    parser = ROW_PARSERS[source.row_parser]
    families: list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]] = []
    seen_ids: set[str] = set()
    components: Counter[str] = Counter()
    for global_index, expected_component, row in selected_rows:
        pairs = parser(row)
        if len(pairs) < min_examples:
            raise RuntimeError(
                f"pinned Parquet row {global_index} has only {len(pairs)} examples"
            )
        identifier = _row_identifier(source, row, global_index)
        if identifier in seen_ids:
            raise RuntimeError(f"duplicate selected family identifier: {identifier}")
        seen_ids.add(identifier)
        actual_component = _component_name(source, identifier)
        if source.sampling_strategy == "component_parquet":
            puzzle_name = str(row.get("puzzle_name") or "")
            if not puzzle_name.startswith(f"{expected_component}-"):
                raise RuntimeError(
                    f"NVARC manifest boundary mismatch at row {global_index}: "
                    f"expected prefix {expected_component!r}, found {puzzle_name!r}"
                )
            # Use the manifest component rather than attempting to infer it
            # from heterogeneous suffix layouts such as MINI-ARC concept names.
            actual_component = expected_component
        components[actual_component] += 1
        families.append((identifier, pairs))
    if len(families) != requested:
        raise RuntimeError(f"Parquet sampler produced {len(families)} / {requested} families")

    order = _stable_rng(seed, source.name, "output-order").permutation(len(families))
    families = [families[int(index)] for index in order]
    plan = {
        "strategy": source.sampling_strategy,
        "seed": seed,
        "files": files,
        "component_quotas": component_quotas,
        "windows": windows,
    }
    stats: dict[str, Any] = {
        "strategy": source.sampling_strategy,
        "plan_sha256": _plan_hash(plan),
        "rows_available": sum(file_rows),
        "rows_scanned": requested,
        "valid_rows_scanned": requested,
        "skipped_rows": 0,
        "sampled_shards": read_stats["files_sampled"],
        "files_available": read_stats["files_available"],
        "files_sampled": read_stats["files_sampled"],
        "row_groups_read": read_stats["row_groups_read"],
        "component_quotas": component_quotas,
        "component_counts": dict(sorted(components.items())),
        "windows": windows,
    }
    return families, stats


def _collect_mega_source_families(
    source: SourceSpec,
    requested: int,
    *,
    seed: int,
    min_examples: int,
) -> tuple[list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]], dict[str, Any]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - integration-only failure
        raise RuntimeError("Install huggingface-hub to sample ARC-Mega") from exc

    stats_manifest = _load_repo_json(source, "stats.json")
    files = [
        {"name": name, "rows": int(values["train_arc_json_rows"])}
        for name, values in stats_manifest["files"].items()
        if name.startswith("train-") and "train_arc_json_rows" in values
    ]
    files.sort(key=lambda item: item["name"])
    totals = stats_manifest["totals"]
    expected_total = totals.get("train_arc_json_rows", totals.get("train_arc_rows"))
    if expected_total is None or sum(item["rows"] for item in files) != int(expected_total):
        raise RuntimeError("ARC-Mega per-file rows do not match stats total")

    # Shuffle before largest-remainder allocation so very small smoke samples
    # do not always select the earliest/lexicographically tied files.
    permutation = _stable_rng(seed, source.name, "file-allocation").permutation(len(files))
    allocation_order = [files[int(index)] for index in permutation]
    quotas = allocate_weighted_counts(
        requested, [item["rows"] for item in allocation_order]
    )
    quota_by_name = {
        item["name"]: quota for item, quota in zip(allocation_order, quotas)
    }

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    selected_files = [
        item for item in files if int(quota_by_name[item["name"]]) > 0
    ]
    download_workers = max(1, int(os.environ.get("DRM_HF_DOWNLOAD_WORKERS", "8")))

    def download_shard(item: dict[str, Any]) -> tuple[str, str]:
        filename = f"data/train/arc_json/{item['name']}.jsonl.gz"
        return item["name"], hf_hub_download(
            repo_id=source.dataset_name,
            filename=filename,
            repo_type="dataset",
            revision=source.revision,
            token=token,
        )

    local_paths: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=download_workers) as executor:
        futures = {
            executor.submit(download_shard, item): item for item in selected_files
        }
        completed = 0
        for future in as_completed(futures):
            name, local_path = future.result()
            local_paths[name] = local_path
            completed += 1
            if completed == 1 or completed % 10 == 0 or completed == len(futures):
                print(
                    f"[{source.name}] cached {completed:,}/{len(futures):,} "
                    f"pinned gzip shards with {download_workers} workers",
                    flush=True,
                )

    parser = ROW_PARSERS[source.row_parser]
    all_seen_ids: set[str] = set()

    def parse_shard(
        item: dict[str, Any]
    ) -> tuple[
        list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]], int, int, int
    ]:
        quota = int(quota_by_name[item["name"]])
        selected: list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]] = []
        valid_seen = 0
        shard_scanned = 0
        shard_skipped = 0
        with gzip.open(local_paths[item["name"]], mode="rb") as handle:
            for row_index, line in enumerate(handle):
                if len(selected) >= quota:
                    break
                shard_scanned += 1
                try:
                    row = orjson.loads(line) if orjson is not None else json.loads(line)
                except (TypeError, ValueError):
                    shard_skipped += 1
                    continue
                pairs = parser(row)
                if len(pairs) < min_examples:
                    shard_skipped += 1
                    continue
                identifier = _row_identifier(source, row, row_index)
                if identifier in all_seen_ids:
                    shard_skipped += 1
                    continue
                all_seen_ids.add(identifier)
                valid_seen += 1
                selected.append((identifier, pairs))
        return selected, valid_seen, shard_scanned, shard_skipped

    all_families: list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]] = []
    per_shard: list[dict[str, Any]] = []
    total_scanned = 0
    total_skipped = 0
    for item in files:
        quota = int(quota_by_name[item["name"]])
        if quota == 0:
            continue
        selected, valid_seen, shard_scanned, shard_skipped = parse_shard(item)
        if len(selected) != quota:
            raise RuntimeError(
                f"ARC-Mega {item['name']} retained {len(selected)} / "
                f"{quota} families"
            )
        all_families.extend(selected)
        total_scanned += shard_scanned
        total_skipped += shard_skipped
        per_shard.append(
            {
                "name": item["name"],
                "rows_available": item["rows"],
                "quota": quota,
                "planned_prefix_rows": quota,
                "rows_scanned": shard_scanned,
                "valid_rows_scanned": valid_seen,
                "skipped_rows": shard_skipped,
            }
        )
        print(
            f"[{source.name}] {item['name']}: retained {quota:,} from "
            f"{shard_scanned:,} prefix rows ({len(all_families):,}/{requested:,})",
            flush=True,
        )

    if len(all_families) != requested:
        raise RuntimeError(f"ARC-Mega sampler produced {len(all_families)} / {requested}")
    order = _stable_rng(seed, source.name, "output-order").permutation(len(all_families))
    all_families = [all_families[int(index)] for index in order]
    plan = {
        "strategy": source.sampling_strategy,
        "within_file": "first_valid_unique_from_upstream_shuffled_order",
        "seed": seed,
        "files": [
            {
                "name": item["name"],
                "rows": item["rows"],
                "quota": int(quota_by_name[item["name"]]),
            }
            for item in files
        ],
    }
    sampled_names = [item["name"] for item in per_shard]
    return all_families, {
        "strategy": source.sampling_strategy,
        "plan_sha256": _plan_hash(plan),
        "rows_available": sum(item["rows"] for item in files),
        "rows_scanned": total_scanned,
        "valid_rows_scanned": total_scanned - total_skipped,
        "skipped_rows": total_skipped,
        "sampled_shards": sampled_names,
        "files_available": len(files),
        "files_sampled": sampled_names,
        "component_quotas": {"arc_json": requested},
        "component_counts": {"arc_json": requested},
        "per_shard": per_shard,
        "gzip_sampling_assumption": (
            "ARC-Mega rows are shuffled upstream; take the first valid unique rows "
            "up to each proportional per-file quota."
        ),
    }


def collect_hf_source_families(
    source: SourceSpec,
    requested: int,
    *,
    seed: int,
    min_examples: int = 2,
) -> tuple[list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]], dict[str, Any]]:
    """Collect a pinned, manifest-planned family sample from one HF source."""
    if requested == 0:
        return [], {
            "strategy": source.sampling_strategy,
            "sampled_shards": [],
            "rows_scanned": 0,
            "valid_rows_scanned": 0,
            "skipped_rows": 0,
            "component_counts": {},
        }
    if requested < 0:
        raise ValueError("requested must be non-negative")
    if source.sampling_strategy in {"component_parquet", "sharded_parquet"}:
        return _collect_parquet_source_families(
            source, requested, seed=seed, min_examples=min_examples
        )
    if source.sampling_strategy == "mega_shuffled_gzip_prefix":
        return _collect_mega_source_families(
            source, requested, seed=seed, min_examples=min_examples
        )
    if source.sampling_strategy == "concept_forge_local_jsonl":
        return _collect_concept_forge_local_families(
            source, requested, seed=seed, min_examples=min_examples
        )
    raise ValueError(
        f"source {source.name} has unsupported sampling strategy "
        f"{source.sampling_strategy!r}"
    )


def _collect_concept_forge_local_families(
    source: SourceSpec,
    requested: int,
    *,
    seed: int,
    min_examples: int = 2,
) -> tuple[list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]], dict[str, Any]]:
    """Collect from local Kaggle concept-forge JSONL (validated train_safe)."""
    import gzip
    import pathlib
    # Prefer the downloaded Kaggle snapshot at /tmp/cf if present, else fallback to HF path
    candidates = [
        pathlib.Path("/tmp/cf/train_safe_tasks.jsonl"),
        pathlib.Path("/tmp/cf/train_safe_tasks.jsonl.gz"),
        pathlib.Path("data/concept_forge_train_safe_tasks.jsonl"),
        pathlib.Path("../../data/concept_forge_train_safe_tasks.jsonl"),
        pathlib.Path("C:/Users/jcole/Documents/arc2026/data/concept_forge_train_safe_tasks.jsonl"),
        pathlib.Path("C:/Users/jcole/Documents/arc2026/data/train_safe_tasks.jsonl"),
    ]
    local_path = next((p for p in candidates if p.exists()), None)
    if local_path is None:
        # Fallback: try HF hub download if dataset was mirrored
        from huggingface_hub import hf_hub_download
        local_path = pathlib.Path(hf_hub_download(source.dataset_name, "train_safe_tasks.jsonl", repo_type="dataset", revision=source.revision))
    # Load holdout IDs to filter (if present)
    holdout_ids = set()
    for holdout_path in [pathlib.Path("data/holdout30_ids.txt"), pathlib.Path("/tmp/cf/../holdout30_ids.txt")]:
        if holdout_path.exists():
            holdout_ids.update(line.strip() for line in holdout_path.read_text().splitlines() if line.strip())
    # Deterministic sampling: read all valid rows, shuffle with seed, take requested
    families = []
    skipped = 0
    seen = set()
    # Stream file
    opener = gzip.open if str(local_path).endswith(".gz") else open
    all_rows = []
    with opener(local_path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line=line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                skipped += 1
                continue
            # row has {"task": {"train": [...], "test": [...]}, "task_id": "..."}
            pairs = ROW_PARSERS[source.row_parser](row.get("task", row))
            if len(pairs) < min_examples:
                skipped += 1
                continue
            identifier = _row_identifier(source, row, idx)
            # Holdout filter
            raw_id = row.get("task_id") or row.get("puzzle_name") or identifier
            if raw_id in holdout_ids or identifier.split(":")[-1] in holdout_ids:
                skipped += 1
                continue
            if identifier in seen:
                skipped += 1
                continue
            seen.add(identifier)
            all_rows.append((identifier, pairs))
    # Deterministic shuffle via seed and source name
    rng = _stable_rng(seed, source.name, "concept-forge-shuffle")
    perm = rng.permutation(len(all_rows))
    selected = [all_rows[i] for i in perm[:requested]]
    # Deduplicate by identifier already, but keep order shuffled
    plan = {"source": source.name, "requested": requested, "seed": seed, "strategy": source.sampling_strategy, "local_path": str(local_path)}
    return selected, {
        "strategy": source.sampling_strategy,
        "sampled_shards": [str(local_path)],
        "rows_scanned": len(all_rows) + skipped,
        "valid_rows_scanned": len(all_rows),
        "skipped_rows": skipped,
        "component_counts": {source.name: len(selected)},
        "plan_sha256": _plan_hash(plan),
        "component_quotas": {source.name: requested},
        "files_available": 1,
    }

def collect_source_families(
    source: SourceSpec,
    requested: int,
    *,
    seed: int,
    shuffle_buffer: int,
    rows: Iterable[dict[str, Any]] | None = None,
    min_examples: int = 2,
) -> tuple[list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]], int]:
    """Collect valid task families from one source, returning skipped row count."""
    if requested == 0:
        return [], 0
    if requested < 0:
        raise ValueError("requested must be non-negative")
    if rows is None:
        families, stats = collect_hf_source_families(
            source,
            requested,
            seed=seed,
            min_examples=min_examples,
        )
        return families, int(stats["skipped_rows"])
    parser = ROW_PARSERS[source.row_parser]
    iterator = iter(rows)
    families: list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]] = []
    skipped = 0
    seen_ids: set[str] = set()
    for row_index, row in enumerate(iterator):
        if not isinstance(row, dict):
            skipped += 1
            continue
        pairs = parser(row)
        if len(pairs) < min_examples:
            skipped += 1
            continue
        identifier = _row_identifier(source, row, row_index)
        if identifier in seen_ids:
            skipped += 1
            continue
        seen_ids.add(identifier)
        families.append((identifier, pairs))
        if len(families) % 1000 == 0 or len(families) == requested:
            print(
                f"[{source.name}] collected {len(families):,}/{requested:,} families "
                f"(skipped={skipped:,})",
                flush=True,
            )
        if len(families) >= requested:
            break
    if len(families) != requested:
        raise RuntimeError(
            f"{source.name} produced {len(families):,} valid families; "
            f"requested {requested:,}"
        )
    return families, skipped


def _write_dataset(
    output_dir: Path,
    source_families: Sequence[
        tuple[
            SourceSpec,
            list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]],
            dict[str, Any],
        ]
    ],
    *,
    total_requested: int,
    seed: int,
    shuffle_buffer: int,
) -> dict[str, Any]:
    train_dir = output_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=False)

    inputs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    puzzle_indices = [0]
    puzzle_identifiers: list[int] = []
    identifiers = ["<blank>"]
    source_ids: list[int] = []
    source_counts: list[dict[str, Any]] = []

    family_id = 1
    for source_id, (source, families, sampling) in enumerate(source_families):
        example_count = 0
        for identifier, pairs in families:
            for input_grid, output_grid in pairs:
                encoded_input, encoded_output = encode_grid_pair(
                    input_grid, output_grid
                )
                inputs.append(np.asarray(encoded_input, dtype=np.uint8))
                labels.append(np.asarray(encoded_output, dtype=np.uint8))
                example_count += 1
            puzzle_indices.append(len(inputs))
            puzzle_identifiers.append(family_id)
            identifiers.append(identifier)
            source_ids.append(source_id)
            family_id += 1
        source_counts.append(
            {
                "name": source.name,
                "dataset_name": source.dataset_name,
                "revision": source.revision,
                "weight": source.weight,
                "families": len(families),
                "examples": example_count,
                "sampling": sampling,
                "skipped_rows": int(sampling["skipped_rows"]),
            }
        )

    if len(puzzle_identifiers) != total_requested:
        raise AssertionError(
            f"built {len(puzzle_identifiers)} families, expected {total_requested}"
        )
    if not inputs:
        raise RuntimeError("mixture did not produce any examples")

    arrays = {
        "inputs": np.stack(inputs).astype(np.uint8, copy=False),
        "labels": np.stack(labels).astype(np.uint8, copy=False),
        "puzzle_identifiers": np.asarray(puzzle_identifiers, dtype=np.int32),
        "puzzle_indices": np.asarray(puzzle_indices, dtype=np.int32),
        "group_indices": np.arange(total_requested + 1, dtype=np.int32),
        "source_ids": np.asarray(source_ids, dtype=np.int8),
    }
    for name, value in arrays.items():
        np.save(train_dir / f"all__{name}.npy", value)

    metadata = PuzzleDatasetMetadata(
        seq_len=ARCMaxGridSize * ARCMaxGridSize,
        vocab_size=13,
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        mask_token_id=12,
        num_puzzle_identifiers=total_requested + 1,
        total_groups=total_requested,
        mean_puzzle_examples=len(inputs) / total_requested,
        total_puzzles=total_requested,
        sets=["all"],
    )
    (train_dir / "dataset.json").write_text(
        json.dumps(metadata.model_dump(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "identifiers.json").write_text(
        json.dumps(identifiers, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (output_dir / "test_puzzles.json").write_text("{}\n", encoding="utf-8")

    manifest = {
        "version": MIXTURE_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": seed,
        # Retained for command/config provenance; v2 sampling does not rely on
        # a bounded shuffle buffer.
        "shuffle_buffer": shuffle_buffer,
        "sampling_unit": "task_family",
        "total_families": total_requested,
        "total_examples": len(inputs),
        "source_counts": source_counts,
    }
    manifest["mixture_plan_sha256"] = _plan_hash(
        {
            "version": manifest["version"],
            "seed": seed,
            "sources": [
                {
                    "name": item["name"],
                    "dataset_name": item["dataset_name"],
                    "revision": item["revision"],
                    "families": item["families"],
                    "plan_sha256": item["sampling"].get("plan_sha256"),
                }
                for item in source_counts
            ],
        }
    )
    (output_dir / "mixture_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def validate_built_dataset(
    output_dir: Path,
    expected_counts: dict[str, int],
    *,
    expected_seed: int | None = None,
    expected_sources: Sequence[SourceSpec] | None = None,
) -> dict[str, Any]:
    manifest_path = output_dir / "mixture_manifest.json"
    metadata_path = output_dir / "train" / "dataset.json"
    if not manifest_path.is_file() or not metadata_path.is_file():
        raise RuntimeError(f"incomplete DRM dataset at {output_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != MIXTURE_VERSION:
        raise RuntimeError(
            f"dataset at {output_dir} uses sampling version "
            f"{manifest.get('version')!r}; expected {MIXTURE_VERSION!r}. "
            "Rebuild it with --overwrite."
        )
    if expected_seed is not None and manifest.get("seed") != expected_seed:
        raise RuntimeError(
            f"dataset seed is {manifest.get('seed')!r}; expected {expected_seed!r}"
        )
    metadata = PuzzleDatasetMetadata(
        **json.loads(metadata_path.read_text(encoding="utf-8"))
    )
    actual_counts = {
        item["name"]: int(item["families"]) for item in manifest["source_counts"]
    }
    if actual_counts != expected_counts:
        raise AssertionError(
            f"source counts differ: actual={actual_counts}, expected={expected_counts}"
        )
    fingerprint_payload = {
        "version": manifest["version"],
        "seed": manifest["seed"],
        "sources": [
            {
                "name": item["name"],
                "dataset_name": item["dataset_name"],
                "revision": item["revision"],
                "families": item["families"],
                "plan_sha256": (item.get("sampling") or {}).get("plan_sha256"),
            }
            for item in manifest["source_counts"]
        ],
    }
    if manifest.get("mixture_plan_sha256") != _plan_hash(fingerprint_payload):
        raise AssertionError("mixture plan fingerprint is invalid")
    expected_source_map = (
        {source.name: source for source in expected_sources}
        if expected_sources is not None
        else {}
    )
    for item in manifest["source_counts"]:
        sampling = item.get("sampling") or {}
        expected_source = expected_source_map.get(item["name"])
        if expected_source is not None and (
            item.get("dataset_name") != expected_source.dataset_name
            or item.get("revision") != expected_source.revision
            or sampling.get("strategy") != expected_source.sampling_strategy
        ):
            raise AssertionError(
                f"{item['name']} source revision or sampling strategy differs"
            )
        plan_sha = sampling.get("plan_sha256")
        if item["families"] and (
            not isinstance(plan_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", plan_sha)
        ):
            raise AssertionError(f"{item['name']} has no valid sampling plan hash")
        sampled_shards = sampling.get("sampled_shards") or []
        if item["families"] and not sampled_shards:
            raise AssertionError(f"{item['name']} has no sampled-shard provenance")
        if sum((sampling.get("component_counts") or {}).values()) != item["families"]:
            raise AssertionError(f"{item['name']} component counts are not exact")
        if sampling.get("strategy") in {"component_parquet", "mega_shuffled_gzip_prefix"}:
            positive_quotas = {
                name: int(count)
                for name, count in (sampling.get("component_quotas") or {}).items()
                if int(count) > 0
            }
            if sampling.get("component_counts") != positive_quotas:
                raise AssertionError(
                    f"{item['name']} component quotas were not preserved"
                )
        files_available = sampling.get("files_available")
        if (
            isinstance(files_available, int)
            and item["families"] >= files_available
            and sampling.get("strategy") in {"sharded_parquet", "mega_shuffled_gzip_prefix"}
            and len(sampled_shards) != files_available
        ):
            raise AssertionError(f"{item['name']} did not cover every source shard")
    source_ids = np.load(
        output_dir / "train" / "all__source_ids.npy", mmap_mode="r"
    )
    if len(source_ids) != metadata.total_groups:
        raise AssertionError("source_ids and total_groups differ")
    puzzle_indices = np.load(
        output_dir / "train" / "all__puzzle_indices.npy", mmap_mode="r"
    )
    inputs = np.load(output_dir / "train" / "all__inputs.npy", mmap_mode="r")
    labels = np.load(output_dir / "train" / "all__labels.npy", mmap_mode="r")
    if len(puzzle_indices) != metadata.total_puzzles + 1:
        raise AssertionError("puzzle index count is invalid")
    if len(inputs) != len(labels) or int(puzzle_indices[-1]) != len(inputs):
        raise AssertionError("example arrays and puzzle indices are inconsistent")
    if inputs.shape[1:] != (ARCMaxGridSize * ARCMaxGridSize,):
        raise AssertionError(f"unexpected input shape: {inputs.shape}")
    return manifest


def build_mixture(
    output_dir: Path,
    *,
    total_families: int,
    sources: Sequence[SourceSpec] = DEFAULT_SOURCES,
    source_family_counts: dict[str, int] | None = None,
    seed: int = 42,
    shuffle_buffer: int = 8192,
    overwrite: bool = False,
) -> dict[str, Any]:
    if source_family_counts is None:
        counts = allocate_weighted_counts(
            total_families, [source.weight for source in sources]
        )
    else:
        unknown = set(source_family_counts) - {source.name for source in sources}
        if unknown:
            raise ValueError(f"unknown source family counts: {sorted(unknown)}")
        counts = [int(source_family_counts.get(source.name, 0)) for source in sources]
        if any(count < 0 for count in counts):
            raise ValueError("source family counts must be non-negative")
        total_families = sum(counts)
        if total_families <= 0:
            raise ValueError("explicit source family counts must sum to > 0")
        sources = tuple(
            source for source, count in zip(sources, counts) if count > 0
        )
        counts = [count for count in counts if count > 0]
    expected_counts = {
        source.name: count for source, count in zip(sources, counts)
    }
    if output_dir.exists():
        if not overwrite:
            return validate_built_dataset(
                output_dir,
                expected_counts,
                expected_seed=seed,
                expected_sources=sources,
            )
        shutil.rmtree(output_dir)

    building_dir = output_dir.with_name(
        f".{output_dir.name}.building-{os.getpid()}-{int(time.time())}"
    )
    if building_dir.exists():
        shutil.rmtree(building_dir)
    building_dir.mkdir(parents=True)
    try:
        collected = []
        for index, (source, requested) in enumerate(zip(sources, counts)):
            families, sampling = collect_hf_source_families(
                source,
                requested,
                seed=seed + index * 997,
            )
            collected.append((source, families, sampling))
        manifest = _write_dataset(
            building_dir,
            collected,
            total_requested=total_families,
            seed=seed,
            shuffle_buffer=shuffle_buffer,
        )
        validate_built_dataset(
            building_dir,
            expected_counts,
            expected_seed=seed,
            expected_sources=sources,
        )
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(building_dir, output_dir)
        return manifest
    except Exception:
        shutil.rmtree(building_dir, ignore_errors=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-families", type=int, default=50_000)
    parser.add_argument(
        "--source-count",
        action="append",
        default=[],
        metavar="NAME=COUNT",
        help=(
            "Build explicit independent source pools instead of allocating "
            "--total-families by mixture weight. May be repeated."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-buffer", type=int, default=8192)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source_family_counts: dict[str, int] | None = None
    if args.source_count:
        source_family_counts = {}
        for item in args.source_count:
            name, separator, raw_count = item.partition("=")
            if not separator or not name:
                raise ValueError(f"invalid --source-count value: {item!r}")
            if name in source_family_counts:
                raise ValueError(f"duplicate --source-count source: {name}")
            source_family_counts[name] = int(raw_count.replace("_", ""))
    manifest = build_mixture(
        args.output_dir.expanduser().resolve(),
        total_families=args.total_families,
        source_family_counts=source_family_counts,
        seed=args.seed,
        shuffle_buffer=args.shuffle_buffer,
        overwrite=args.overwrite,
    )
    counts = ", ".join(
        f"{item['name']}={item['families']:,}"
        for item in manifest["source_counts"]
    )
    print(
        f"Built {manifest['total_families']:,} DRM families / "
        f"{manifest['total_examples']:,} examples ({counts})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
