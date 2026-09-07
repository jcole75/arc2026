#!/usr/bin/env python3
"""Freeze exact production-context OpenCode AWBC train/validation rows.

This combines two already immutable, task-disjoint trajectory archives without
normalizing their messages, tool schemas, or assistant targets.  It accepts no
solutions file and derives weights only from training-demonstration verifier
states recorded by the source builders.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any


SCHEMA = "qwen38-opencode-full-context-awbc-corpus-v3"
OBJECTIVE = "full_production_context_native_action_verifier_awbc"

EXPECTED_SOURCES = {
    "train": {
        "archive_manifest_sha256": "3a455859284c4c04285ca9517f1a62c1ef7f824d55557b26f54f2cbe5bf9a9af",
        "corpus_manifest_sha256": "a4a648ce283941629de2a664c9791acfcf72cc51e6c72f9461017a18f6e45f7d",
        "jsonl_sha256": "f3e19267b077ea46895f73e6ea718a5d59fddd7ea18515d744236a969a3fbf88",
        "summary_sha256": "37aa9553c489e2f6a815a64e9cb779562a04246c843c0dccc6818d95d39d278a",
    },
    "validation": {
        "archive_manifest_sha256": "4cb6f6d24cea44d1b46de7813ccf0934672259f98c244847d9856f5ba431b293",
        "corpus_manifest_sha256": "bb94eb6bda5d06b2a18bd5d2dadb0f878ded8cab7ab52db0107d849843382465",
        "jsonl_sha256": "aa80017792aea5a97b1eec7560a759978b7b695cbd3bde5bf0310619535ddea7",
        "summary_sha256": "42e0adff0bd29d0efda3c81161952b9717a510ffc5c143db79e8034fa73beabc",
    },
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return sha256_bytes(payload)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"non-object JSONL row at {path}:{line_number}")
        rows.append(row)
    if not rows:
        raise ValueError(f"empty JSONL source: {path}")
    return rows


def verify_manifest(root: Path, expected_sha256: str) -> None:
    manifest = root / "SHA256SUMS"
    if sha256_file(manifest) != expected_sha256:
        raise ValueError(f"manifest identity mismatch: {manifest}")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative_text = line.split(maxsplit=1)
        relative = Path(relative_text.removeprefix("*").removeprefix("./"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe manifest path: {relative}")
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"manifest entry mismatch: {path}")


def verifier_rank(vector: dict[str, Any]) -> tuple[int, int, float]:
    return (
        int(bool(vector.get("passed"))),
        int(vector.get("pair_passes") or 0),
        float(vector.get("mean_pair_cell_accuracy") or 0.0),
    )


def expected_selection_and_weight(metadata: dict[str, Any]) -> tuple[str, float]:
    before = metadata.get("before_verifier") or {}
    after = metadata.get("after_verifier") or {}
    before_rank = verifier_rank(before)
    after_rank = verifier_rank(after)
    before_bytes = int(metadata.get("before_solver_bytes") or 0)
    after_bytes = int(metadata.get("after_solver_bytes") or 0)
    if after_rank > before_rank:
        pair_gain = max(0, after_rank[1] - before_rank[1])
        accuracy_gain = max(0.0, after_rank[2] - before_rank[2])
        new_full_pass = after_rank[0] > before_rank[0]
        brevity_bonus = min(1.0, 1024.0 / max(1024, after_bytes)) if after_rank[0] else 0.0
        weight = 1.0 + 2.0 * pair_gain + accuracy_gain + 4.0 * new_full_pass + brevity_bonus
        return "verifier_improvement", round(weight, 6)
    if before_rank[0] and after_rank[0] and 0 < after_bytes < before_bytes:
        saved_fraction = 1.0 - after_bytes / before_bytes
        return "shorter_full_pass", round(1.0 + min(2.0, 4.0 * saved_fraction), 6)
    raise ValueError("row does not improve the training-only verifier")


def validate_rows(rows: list[dict[str, Any]], *, split: str) -> tuple[set[str], set[str]]:
    task_ids: set[str] = set()
    tool_hashes: set[str] = set()
    seen_examples: set[str] = set()
    for index, row in enumerate(rows):
        label = f"{split}[{index}]"
        messages = row.get("messages")
        tools = row.get("tools")
        metadata = row.get("metadata") or {}
        task_id = metadata.get("task_id")
        if (
            not isinstance(messages, list)
            or len(messages) < 3
            or not isinstance(tools, list)
            or len(tools) != 9
            or not isinstance(task_id, str)
            or not task_id
            or metadata.get("split") != split
            or not isinstance(messages[-1], dict)
            or messages[-1].get("role") != "assistant"
            or not messages[-1].get("tool_calls")
        ):
            raise ValueError(f"invalid exact-context row: {label}")
        if task_id in json.dumps(messages, ensure_ascii=False, sort_keys=True):
            raise ValueError(f"task ID leaked into messages: {label}")
        example_sha = canonical_sha256({"messages": messages, "tools": tools})
        if example_sha != metadata.get("example_sha256") or example_sha in seen_examples:
            raise ValueError(f"example identity mismatch or duplicate: {label}")
        seen_examples.add(example_sha)
        reason, weight = expected_selection_and_weight(metadata)
        if metadata.get("selection_reason") != reason or not math.isclose(
            float(row.get("advantage_weight") or 0.0), weight, abs_tol=1e-6
        ):
            raise ValueError(f"selection/weight mismatch: {label}")
        if Counter(metadata.get("tool_call_ids") or []) != Counter(metadata.get("journal_tool_call_ids") or []):
            raise ValueError(f"captured/journal tool-call mismatch: {label}")
        task_ids.add(task_id)
        tool_hashes.add(canonical_sha256(tools))
    return task_ids, tool_hashes


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.pending")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-archive", type=Path, required=True)
    parser.add_argument("--validation-archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output_root.exists():
        raise SystemExit(f"refusing to overwrite output root: {args.output_root}")
    sources = {"train": args.train_archive, "validation": args.validation_archive}
    loaded: dict[str, tuple[Path, Path, list[dict[str, Any]]]] = {}
    all_tool_hashes: set[str] = set()
    tasks: dict[str, set[str]] = {}
    for split, archive in sources.items():
        expected = EXPECTED_SOURCES[split]
        verify_manifest(archive, expected["archive_manifest_sha256"])
        corpus = archive / "corpus"
        verify_manifest(corpus, expected["corpus_manifest_sha256"])
        jsonl = corpus / f"{split}.jsonl"
        summary_path = corpus / "summary.json"
        if sha256_file(jsonl) != expected["jsonl_sha256"] or sha256_file(summary_path) != expected["summary_sha256"]:
            raise ValueError(f"source corpus identity mismatch: {split}")
        summary = load_json(summary_path)
        if (
            summary.get("status") != "PASS"
            or summary.get("protocol") != "opencode-full-context-verifier-awbc-corpus-v1"
            or summary.get("split") != split
            or summary.get("label_safety", {}).get("solutions_file_accepted") is not False
            or summary.get("label_safety", {}).get("test_outputs_available_to_builder") is not False
            or summary.get("label_safety", {}).get("verifier_feedback_returned_to_collection_model") is not False
        ):
            raise ValueError(f"source label-safety contract failed: {split}")
        rows = load_jsonl(jsonl)
        split_tasks, tool_hashes = validate_rows(rows, split=split)
        if len(rows) != int(summary.get("counts", {}).get("selected_examples") or -1):
            raise ValueError(f"source row count mismatch: {split}")
        tasks[split] = split_tasks
        all_tool_hashes.update(tool_hashes)
        loaded[split] = (jsonl, summary_path, rows)
    if tasks["train"] & tasks["validation"]:
        raise ValueError("train/validation task overlap")
    if len(all_tool_hashes) != 1:
        raise ValueError(f"tool schemas differ across exact-context rows: {all_tool_hashes}")

    args.output_root.mkdir(parents=True)
    for split, (jsonl, _, _) in loaded.items():
        shutil.copy2(jsonl, args.output_root / f"{split}.jsonl")
    manifest = {
        "schema_version": SCHEMA,
        "status": "PASS",
        "objective": OBJECTIVE,
        "action_alignment": {
            "full_production_context_alignment": True,
            "opencode_version": "1.18.21",
            "tools_per_request": 9,
            "tool_schema_list_sha256": next(iter(all_tool_hashes)),
            "target": "exact captured final assistant action on an improving solver-mutation turn",
        },
        "split": {
            "disjoint": True,
            "train_tasks": sorted(tasks["train"]),
            "validation_tasks": sorted(tasks["validation"]),
        },
        "counts": {
            "train_examples": len(loaded["train"][2]),
            "train_tasks": len(tasks["train"]),
            "validation_examples": len(loaded["validation"][2]),
            "validation_tasks": len(tasks["validation"]),
            "full_pass_train_examples": sum(
                bool(row["metadata"]["after_verifier"]["passed"]) for row in loaded["train"][2]
            ),
            "full_pass_validation_examples": sum(
                bool(row["metadata"]["after_verifier"]["passed"]) for row in loaded["validation"][2]
            ),
        },
        "label_safety": {
            "solutions_file_accepted": False,
            "test_inputs_may_be_visible_in_messages": True,
            "test_outputs_available_to_builder": False,
            "test_inputs_executed_by_builder": False,
            "training_outputs_used_for_verifier_weights_only": True,
            "verifier_feedback_returned_to_collection_model": False,
            "task_ids_in_model_messages": False,
        },
        "source_archives": {
            split: {
                "path": str(archive),
                **EXPECTED_SOURCES[split],
            }
            for split, archive in sources.items()
        },
        "files": {f"{split}.jsonl": sha256_file(args.output_root / f"{split}.jsonl") for split in sources},
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "promotion": False,
        "next_step": (
            "Run a small checkpointed full-context LoRA sweep, select only from task-disjoint "
            "validation loss/native-action checks, then require a new task-disjoint matched "
            "production OpenCode generation gate."
        ),
    }
    atomic_json(args.output_root / "manifest.json", manifest)
    files = [path for path in sorted(args.output_root.iterdir()) if path.is_file()]
    (args.output_root / "SHA256SUMS").write_text(
        "\n".join(f"{sha256_file(path)}  {path.name}" for path in files) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "PASS", **manifest["counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
