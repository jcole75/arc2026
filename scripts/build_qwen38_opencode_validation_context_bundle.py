#!/usr/bin/env python3
"""Seal target-free OpenCode validation contexts for a separate generator."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any


SOURCE_SCHEMA = "qwen38-opencode-full-context-awbc-corpus-v3"
BUNDLE_SCHEMA = "qwen38-opencode-target-free-validation-context-bundle-v1"
PROHIBITED_METADATA_KEYS = {
    "action_sha256s",
    "after_solver_bytes",
    "after_solver_sha256",
    "after_verifier",
    "advantage_weight",
    "executed_action_sha256s",
    "finish_reason",
    "journal_tool_call_ids",
    "message_id",
    "response_body_sha256",
    "response_evidence",
    "response_id",
    "selection_reason",
    "stage_file",
    "tool_call_ids",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(encoded)


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def verify_source(root: Path, expected_sha256s_sha256: str) -> dict[str, Any]:
    sums = root / "SHA256SUMS"
    if sha256_file(sums) != expected_sha256s_sha256:
        raise RuntimeError("source SHA256SUMS identity mismatch")
    expected_names = {"manifest.json", "train.jsonl", "validation.jsonl"}
    seen: set[str] = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        if name in seen or name not in expected_names or sha256_file(root / name) != digest:
            raise RuntimeError(f"source identity mismatch: {name}")
        seen.add(name)
    if seen != expected_names:
        raise RuntimeError("source manifest is incomplete")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != SOURCE_SCHEMA
        or manifest.get("status") != "PASS"
        or manifest.get("split", {}).get("disjoint") is not True
        or manifest.get("label_safety", {}).get("solutions_file_accepted") is not False
        or manifest.get("label_safety", {}).get("test_outputs_available_to_builder") is not False
    ):
        raise RuntimeError("source corpus contract failed")
    return manifest


def build_rows(source: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, line in enumerate((source / "validation.jsonl").read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        source_row = json.loads(line)
        messages = source_row.get("messages")
        tools = source_row.get("tools")
        metadata = source_row.get("metadata") or {}
        if (
            not isinstance(messages, list)
            or len(messages) < 2
            or messages[-1].get("role") != "assistant"
            or not messages[-1].get("tool_calls")
            or not isinstance(tools, list)
            or len(tools) != 9
            or metadata.get("split") != "validation"
        ):
            raise RuntimeError(f"validation source row {index} structure mismatch")
        context_messages = copy.deepcopy(messages[:-1])
        task_id = metadata.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise RuntimeError(f"validation source row {index} lacks task identity")
        context = {
            "messages": context_messages,
            "tools": copy.deepcopy(tools),
            "metadata": {
                "task_id": task_id,
                "split": "validation",
                "capture_sequence": int(metadata["capture_sequence"]),
                "request_body_sha256": metadata["request_body_sha256"],
                "prompt_tokens": int((metadata.get("usage") or {})["prompt_tokens"]),
                "before_solver_sha256": metadata["before_solver_sha256"],
                "before_solver_bytes": int(metadata["before_solver_bytes"]),
                "context_sha256": canonical_sha256(
                    {"messages": context_messages, "tools": tools}
                ),
            },
        }
        if set(context["metadata"]) & PROHIBITED_METADATA_KEYS:
            raise RuntimeError("target-derived metadata survived sanitization")
        rows.append(context)
    if len(rows) != 5 or len({row["metadata"]["task_id"] for row in rows}) != 5:
        raise RuntimeError("unexpected validation context counts")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-corpus", type=Path, required=True)
    parser.add_argument("--expected-source-sha256s-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")
    source_manifest = verify_source(args.source_corpus, args.expected_source_sha256s_sha256)
    rows = build_rows(args.source_corpus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.", dir=args.output.parent))
    try:
        contexts = temporary / "contexts.jsonl"
        write_jsonl(contexts, rows)
        manifest = {
            "schema_version": BUNDLE_SCHEMA,
            "status": "PASS",
            "objective": "task_disjoint_native_action_generation_and_training_only_verification",
            "source": {
                "corpus_path": str(args.source_corpus),
                "sha256s_sha256": args.expected_source_sha256s_sha256,
                "manifest_sha256": sha256_file(args.source_corpus / "manifest.json"),
                "validation_jsonl_sha256": source_manifest["files"]["validation.jsonl"],
            },
            "files": {"contexts.jsonl": sha256_file(contexts)},
            "counts": {"contexts": len(rows), "tasks": len(rows)},
            "task_ids": [row["metadata"]["task_id"] for row in rows],
            "separation": {
                "final_assistant_response_present": False,
                "target_tool_calls_present": False,
                "target_action_hashes_present": False,
                "target_response_hashes_present": False,
                "advantage_weights_present": False,
                "post_action_verifier_results_present": False,
                "mounted_by_training_process": False,
            },
            "label_safety": {
                "query_labels_present": False,
                "test_outputs_present": False,
                "training_pair_tool_feedback_may_be_present_in_context": True,
                "generation_must_freeze_before_host_verification": True,
                "verification_feedback_returned_to_model": False,
            },
            "promotion": False,
        }
        write_json(temporary / "manifest.json", manifest)
        with (temporary / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
            for name in ("contexts.jsonl", "manifest.json"):
                handle.write(f"{sha256_file(temporary / name)}  {name}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, args.output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(args.output),
                "sha256s_sha256": sha256_file(args.output / "SHA256SUMS"),
                "contexts": len(rows),
                "tasks": len(rows),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
