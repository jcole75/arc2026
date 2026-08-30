#!/usr/bin/env python3
"""Build deterministic Qwen/NVARC chat rows from lineage-rich ARC SDG pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
from typing import Any, TextIO


def format_grid(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(cell) for cell in row) for row in grid)


def _turn(role: str, content: str, *, close: bool = True) -> str:
    suffix = "<|im_end|>" if close else ""
    return f"<|im_start|>{role}\n{content}{suffix}"


VIEWS = ("identity", "rot90", "rot180", "rot270", "hmirror", "vmirror", "dmirror", "cmirror")


def transform_grid(grid: list[list[int]], view: str) -> list[list[int]]:
    copied = [list(row) for row in grid]
    if view == "identity":
        return copied
    if view == "rot90":
        return [list(row) for row in zip(*copied[::-1], strict=True)]
    if view == "rot180":
        return [row[::-1] for row in copied[::-1]]
    if view == "rot270":
        return [list(row) for row in zip(*copied, strict=True)][::-1]
    if view == "hmirror":
        return [row[::-1] for row in copied]
    if view == "vmirror":
        return copied[::-1]
    if view == "dmirror":
        return [list(row) for row in zip(*copied, strict=True)]
    if view == "cmirror":
        transposed = [list(row) for row in zip(*copied, strict=True)]
        return [row[::-1] for row in transposed[::-1]]
    raise ValueError(f"unknown view: {view}")


def _color_map(*, seed: int, task_id: str, target_hash: str, augmentation_index: int) -> dict[int, int]:
    mapping = {value: value for value in range(10)}
    if augmentation_index == 0:
        return mapping
    colors = list(range(1, 10))
    rng = random.Random(f"{seed}:{task_id}:{target_hash}:{augmentation_index}")
    shuffled = colors.copy()
    rng.shuffle(shuffled)
    mapping.update(zip(colors, shuffled, strict=True))
    return mapping


def _mapped_grid(grid: list[list[int]], *, view: str, color_map: dict[int, int]) -> list[list[int]]:
    transformed = transform_grid(grid, view)
    return [[color_map[cell] for cell in row] for row in transformed]


def build_chat_records(
    pairs: list[dict[str, Any]],
    *,
    demonstrations: int,
) -> list[dict[str, Any]]:
    if demonstrations < 1:
        raise ValueError("demonstrations must be positive")
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        task_id = str((pair.get("source") or {}).get("task_id") or "")
        if task_id:
            by_task[task_id].append(pair)

    records: list[dict[str, Any]] = []
    for task_id in sorted(by_task):
        task_pairs = by_task[task_id]
        if len(task_pairs) <= demonstrations:
            continue
        for target_index, target in enumerate(task_pairs):
            demo_indices = [
                (target_index + offset) % len(task_pairs)
                for offset in range(1, demonstrations + 1)
            ]
            prompt_parts: list[str] = []
            for demo_index in demo_indices:
                demo = task_pairs[demo_index]
                prompt_parts.extend(
                    (
                        _turn("user", format_grid(demo["input"])),
                        _turn("assistant", format_grid(demo["output"])),
                    )
                )
            prompt_parts.append(_turn("user", format_grid(target["input"])))
            prompt_parts.append(_turn("assistant", "", close=False))
            records.append(
                {
                    "prompt": "".join(prompt_parts),
                    "correct_answer": format_grid(target["output"]) + "<|im_end|>",
                    "metadata": {
                        "source_format": "arc_sdg_canonical_pairs",
                        "source_task_id": task_id,
                        "num_pairs": demonstrations + 1,
                        "num_train_pairs": demonstrations,
                        "target_canonical_sha256": target["canonical_sha256"],
                        "demonstration_canonical_sha256": [
                            task_pairs[index]["canonical_sha256"] for index in demo_indices
                        ],
                        "source": target.get("source"),
                    },
                }
            )
    return records


def build_augmented_chat_records(
    pairs: list[dict[str, Any]],
    *,
    demonstrations: int,
    augmentations: int,
    seed: int,
) -> list[dict[str, Any]]:
    if demonstrations < 1:
        raise ValueError("demonstrations must be positive")
    if augmentations < 1:
        raise ValueError("augmentations must be positive")
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        task_id = str((pair.get("source") or {}).get("task_id") or "")
        if task_id:
            by_task[task_id].append(pair)

    records: list[dict[str, Any]] = []
    for task_id in sorted(by_task):
        task_pairs = by_task[task_id]
        if len(task_pairs) <= demonstrations:
            continue
        for target_index, target in enumerate(task_pairs):
            demo_indices = [
                (target_index + offset) % len(task_pairs)
                for offset in range(1, demonstrations + 1)
            ]
            for augmentation_index in range(augmentations):
                view = VIEWS[augmentation_index % len(VIEWS)]
                color_map = _color_map(
                    seed=seed,
                    task_id=task_id,
                    target_hash=target["canonical_sha256"],
                    augmentation_index=augmentation_index,
                )
                prompt_parts: list[str] = []
                for demo_index in demo_indices:
                    demo = task_pairs[demo_index]
                    prompt_parts.extend(
                        (
                            _turn(
                                "user",
                                format_grid(_mapped_grid(demo["input"], view=view, color_map=color_map)),
                            ),
                            _turn(
                                "assistant",
                                format_grid(_mapped_grid(demo["output"], view=view, color_map=color_map)),
                            ),
                        )
                    )
                target_input = _mapped_grid(target["input"], view=view, color_map=color_map)
                target_output = _mapped_grid(target["output"], view=view, color_map=color_map)
                prompt_parts.extend(
                    (
                        _turn("user", format_grid(target_input)),
                        _turn("assistant", "", close=False),
                    )
                )
                records.append(
                    {
                        "prompt": "".join(prompt_parts),
                        "correct_answer": format_grid(target_output) + "<|im_end|>",
                        "metadata": {
                            "source_format": "arc_sdg_canonical_pairs_augmented",
                            "source_task_id": task_id,
                            "num_pairs": demonstrations + 1,
                            "num_train_pairs": demonstrations,
                            "target_canonical_sha256": target["canonical_sha256"],
                            "demonstration_canonical_sha256": [
                                task_pairs[index]["canonical_sha256"] for index in demo_indices
                            ],
                            "source": target.get("source"),
                            "augmentation_index": augmentation_index,
                            "view": view,
                            "color_map": color_map,
                        },
                    }
                )
    return records


def _open_output(path: Path) -> TextIO:
    if path.name.endswith(".gz"):
        raw = path.open("wb")
        compressed = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
        return io.TextIOWrapper(compressed, encoding="utf-8")
    return path.open("w", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--demonstrations", type=int, default=2)
    parser.add_argument("--augmentations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260824)
    args = parser.parse_args()

    input_bytes = args.input_jsonl.read_bytes()
    pairs = [json.loads(line) for line in input_bytes.splitlines() if line.strip()]
    if args.augmentations == 1:
        records = build_chat_records(pairs, demonstrations=args.demonstrations)
    else:
        records = build_augmented_chat_records(
            pairs,
            demonstrations=args.demonstrations,
            augmentations=args.augmentations,
            seed=args.seed,
        )
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with _open_output(args.output_jsonl) as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")

    output_bytes = args.output_jsonl.read_bytes()
    source_tasks = sorted(
        {
            str((pair.get("source") or {}).get("task_id"))
            for pair in pairs
            if (pair.get("source") or {}).get("task_id")
        }
    )
    pairs_per_task: dict[str, int] = defaultdict(int)
    for pair in pairs:
        task_id = str((pair.get("source") or {}).get("task_id") or "")
        if task_id:
            pairs_per_task[task_id] += 1
    eligible_tasks = sorted(
        task_id for task_id, count in pairs_per_task.items() if count > args.demonstrations
    )
    excluded_tasks = sorted(set(source_tasks) - set(eligible_tasks))
    manifest = {
        "input_jsonl": str(args.input_jsonl),
        "input_bytes": len(input_bytes),
        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "input_pairs": len(pairs),
        "source_tasks": source_tasks,
        "pairs_per_source_task": dict(sorted(pairs_per_task.items())),
        "eligible_source_tasks": eligible_tasks,
        "excluded_source_tasks": excluded_tasks,
        "excluded_pairs": sum(pairs_per_task[task_id] for task_id in excluded_tasks),
        "demonstrations_per_record": args.demonstrations,
        "augmentations_per_target": args.augmentations,
        "augmentation_seed": args.seed,
        "augmentation_policy": (
            "Joint D4 view plus deterministic color permutation preserving color 0; "
            "the same transform is applied to demonstrations and target."
            if args.augmentations > 1
            else "None"
        ),
        "records": len(records),
        "output_jsonl": str(args.output_jsonl),
        "output_bytes": len(output_bytes),
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "selection": "For target i, use the next N same-source pairs cyclically as demonstrations.",
        "evaluation_boundary": (
            "Training-only SDG pairs; fixed holdout30 solutions were used only by prior "
            "collision audits."
        ),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
