from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterable

from .grid_utils import (
    grid_to_nvarc_string,
    grid_to_string,
    is_grid,
    makeprompt,
    output_prefix,
    output_to_grid,
    prompt_style_uses_compact_suffix,
)

try:
    from datasets import load_from_disk
except ImportError:  # pragma: no cover - optional dependency
    load_from_disk = None  # type: ignore


DEFAULT_NVARC_TRAIN_SUBSETS: tuple[str, ...] = (
    "arc2_training",
    "mini",
    "concept",
    "rearc",
    "nvarc_training",
    "nvarc_full",
)


class NVARCPretrainingError(RuntimeError):
    """Raised when the NVARC augmented corpus cannot be converted."""


def resolve_nvarc_augmented_root(path_like: str | Path) -> Path:
    """Resolve a Kaggle/local NVARC augmented corpus root."""
    root = Path(path_like).expanduser().resolve()
    if (root / "grids_v15").is_dir():
        return root / "grids_v15"
    if root.is_dir():
        return root
    raise NVARCPretrainingError(f"NVARC augmented root not found: {path_like}")


def _open_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz") or ".jsonl.gz" in path.name:
        return gzip.open(path, "wt", encoding="utf-8")
    return path.open("w", encoding="utf-8")


def _normalize_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list):
        raise NVARCPretrainingError("NVARC row is missing a valid 'messages' list.")
    normalized: list[dict[str, Any]] = []
    for item in messages:
        if isinstance(item, dict):
            normalized.append(item)
    if not normalized:
        raise NVARCPretrainingError("NVARC row contains no usable messages.")
    return normalized


def _message_grid(content: Any) -> list[list[int]]:
    grid = output_to_grid("" if content is None else str(content))
    if not is_grid(grid):
        raise NVARCPretrainingError("Message content could not be parsed into a valid ARC grid.")
    return grid


def _messages_to_pairs(messages: list[dict[str, Any]]) -> list[dict[str, list[list[int]]]]:
    if len(messages) < 4:
        raise NVARCPretrainingError("Need at least two user/assistant pairs to build a seq2seq ARC sample.")
    if len(messages) % 2 != 0:
        raise NVARCPretrainingError("Expected an even number of alternating user/assistant messages.")

    pairs: list[dict[str, list[list[int]]]] = []
    for idx in range(0, len(messages), 2):
        user = messages[idx]
        assistant = messages[idx + 1]
        if str(user.get("role") or "").strip().lower() != "user":
            raise NVARCPretrainingError(f"Expected message {idx} to be a user turn.")
        if str(assistant.get("role") or "").strip().lower() != "assistant":
            raise NVARCPretrainingError(f"Expected message {idx + 1} to be an assistant turn.")
        pairs.append(
            {
                "input": _message_grid(user.get("content")),
                "output": _message_grid(assistant.get("content")),
            }
        )
    return pairs


def convert_messages_to_pretraining_record(
    messages: list[dict[str, Any]],
    *,
    prompt_format: str = "legacy",
    holdout_mode: str = "last",
) -> dict[str, Any]:
    """
    Convert one NVARC chat sample into a single prompt/target record.

    The default `holdout_mode="last"` maps the final pair to the ARC test item
    and treats all previous pairs as demonstrations.
    """
    if str(holdout_mode).strip().lower() != "last":
        raise NVARCPretrainingError(f"Unsupported holdout_mode: {holdout_mode}")

    pairs = _messages_to_pairs(_normalize_messages(messages))
    if len(pairs) < 2:
        raise NVARCPretrainingError("Need at least two valid pairs to produce a pretraining record.")

    train_pairs = pairs[:-1]
    target_pair = pairs[-1]
    task = {
        "train": train_pairs,
        "test": [{"input": target_pair["input"]}],
    }

    prompt_base = makeprompt(task, style=prompt_format).rstrip()
    prompt = prompt_base if prompt_style_uses_compact_suffix(prompt_format) else f"{prompt_base} "

    if str(prompt_format or "").strip().lower() == "nvarc_chat":
        target = f"{grid_to_nvarc_string(target_pair['output'])}<|im_end|>"
    else:
        target = " " + output_prefix(target_pair["output"]) + grid_to_string(target_pair["output"]) + "."

    return {
        "prompt": prompt,
        "correct_answer": target,
        "metadata": {
            "source_format": "nvarc_augmented_messages",
            "holdout_mode": "last",
            "num_pairs": len(pairs),
            "num_train_pairs": len(train_pairs),
        },
    }


def _dataset_rows(dataset_obj: Any) -> Iterable[dict[str, Any]]:
    if hasattr(dataset_obj, "keys") and "train" in dataset_obj:
        dataset_obj = dataset_obj["train"]
    for row in dataset_obj:
        if isinstance(row, dict):
            yield row


def convert_subset_to_pretraining_jsonl(
    input_root: str | Path,
    output_dir: str | Path,
    *,
    subset: str,
    prompt_format: str = "legacy",
    holdout_mode: str = "last",
    compression: str = "gzip",
) -> dict[str, Any]:
    if load_from_disk is None:  # pragma: no cover - import guarded above
        raise NVARCPretrainingError("datasets package is required to convert NVARC augmented corpora.")

    normalized_root = resolve_nvarc_augmented_root(input_root)
    subset_dir = normalized_root / subset
    if not subset_dir.exists():
        raise NVARCPretrainingError(f"NVARC subset not found: {subset_dir}")

    dataset_obj = load_from_disk(str(subset_dir))
    suffix = ".jsonl.gz" if compression == "gzip" else ".jsonl"
    output_path = Path(output_dir).expanduser().resolve() / f"{subset}{suffix}"
    temp_output_path = output_path.with_name(output_path.name + ".tmp")

    rows_seen = 0
    rows_written = 0
    rows_skipped = 0

    if temp_output_path.exists():
        temp_output_path.unlink()

    with _open_writer(temp_output_path) as handle:
        for row in _dataset_rows(dataset_obj):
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

    temp_output_path.replace(output_path)

    return {
        "subset": subset,
        "input_dir": str(subset_dir),
        "output_path": str(output_path),
        "rows_seen": rows_seen,
        "rows_written": rows_written,
        "rows_skipped": rows_skipped,
        "prompt_format": prompt_format,
        "holdout_mode": holdout_mode,
    }


def convert_nvarc_augmented_corpus(
    input_root: str | Path,
    output_dir: str | Path,
    *,
    subsets: Iterable[str] = DEFAULT_NVARC_TRAIN_SUBSETS,
    prompt_format: str = "legacy",
    holdout_mode: str = "last",
    compression: str = "gzip",
) -> dict[str, Any]:
    subset_names = [str(item).strip() for item in subsets if str(item).strip()]
    if not subset_names:
        raise NVARCPretrainingError("At least one NVARC subset must be provided.")

    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    subset_stats = []
    total_rows_written = 0
    total_rows_seen = 0
    total_rows_skipped = 0

    for subset in subset_names:
        stats = convert_subset_to_pretraining_jsonl(
            input_root,
            output_root,
            subset=subset,
            prompt_format=prompt_format,
            holdout_mode=holdout_mode,
            compression=compression,
        )
        subset_stats.append(stats)
        total_rows_seen += int(stats["rows_seen"])
        total_rows_written += int(stats["rows_written"])
        total_rows_skipped += int(stats["rows_skipped"])

    summary = {
        "input_root": str(resolve_nvarc_augmented_root(input_root)),
        "output_dir": str(output_root),
        "subsets": subset_names,
        "prompt_format": prompt_format,
        "holdout_mode": holdout_mode,
        "compression": compression,
        "total_rows_seen": total_rows_seen,
        "total_rows_written": total_rows_written,
        "total_rows_skipped": total_rows_skipped,
        "subset_stats": subset_stats,
    }

    metadata_path = output_root / "metadata.json"
    metadata_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


__all__ = [
    "DEFAULT_NVARC_TRAIN_SUBSETS",
    "NVARCPretrainingError",
    "convert_messages_to_pretraining_record",
    "convert_nvarc_augmented_corpus",
    "convert_subset_to_pretraining_jsonl",
    "resolve_nvarc_augmented_root",
]
