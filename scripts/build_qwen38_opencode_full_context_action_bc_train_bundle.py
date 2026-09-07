#!/usr/bin/env python3
"""Build a training-only bundle from the immutable full-context action corpus.

The output intentionally contains no validation rows, validation actions, or
validation response hashes. This lets the GPU training process mount only the
18 training examples while checkpoint selection is performed later by a
separate generation-and-verification job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


SOURCE_SCHEMA = "qwen38-opencode-full-context-awbc-corpus-v3"
BUNDLE_SCHEMA = "qwen38-opencode-full-context-action-bc-train-bundle-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-corpus", type=Path, required=True)
    parser.add_argument("--expected-source-sha256s-sha256", required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify_source(root: Path, expected_sha: str) -> dict:
    sums = root / "SHA256SUMS"
    if sha256_file(sums) != expected_sha:
        raise RuntimeError("source SHA256SUMS identity mismatch")
    expected_names = {"manifest.json", "train.jsonl", "validation.jsonl"}
    seen = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        if name in seen or name not in expected_names:
            raise RuntimeError(f"unexpected source manifest entry: {name}")
        seen.add(name)
        if sha256_file(root / name) != digest:
            raise RuntimeError(f"source identity mismatch: {name}")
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


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite output: {args.output}")
    source_manifest = verify_source(args.source_corpus, args.expected_source_sha256s_sha256)
    train_source = args.source_corpus / "train.jsonl"
    train_rows = [json.loads(line) for line in train_source.read_text(encoding="utf-8").splitlines() if line.strip()]
    task_ids = sorted({row.get("metadata", {}).get("task_id") for row in train_rows})
    if (
        len(train_rows) != 18
        or len(task_ids) != 15
        or None in task_ids
        or any(row.get("metadata", {}).get("split") != "train" for row in train_rows)
    ):
        raise RuntimeError("unexpected source training split")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.", dir=args.output.parent))
    try:
        shutil.copyfile(train_source, temporary / "train.jsonl")
        audit_script = Path(__file__).resolve().parent / "audit_opencode_full_context_action_only_tokenization.py"
        subprocess.run(
            [
                str(Path(os.environ.get("VIRTUAL_ENV", "")) / "bin/python")
                if os.environ.get("VIRTUAL_ENV")
                else os.sys.executable,
                str(audit_script),
                "--tokenizer-path",
                str(args.tokenizer_path),
                "--train-jsonl",
                str(temporary / "train.jsonl"),
                "--output",
                str(temporary / "action_only_tokenization_audit.json"),
            ],
            check=True,
        )
        audit = json.loads((temporary / "action_only_tokenization_audit.json").read_text(encoding="utf-8"))
        if (
            audit.get("status") != "PASS"
            or audit.get("counts", {}).get("train_rows") != 18
            or audit.get("counts", {}).get("validation_rows") != 0
            or audit.get("counts", {}).get("over_context_rows") != 0
        ):
            raise RuntimeError("training-only tokenization audit failed")
        manifest = {
            "schema_version": BUNDLE_SCHEMA,
            "status": "PASS",
            "objective": "full_context_native_mutation_productive_action_bc",
            "source": {
                "corpus_path": str(args.source_corpus),
                "sha256s_sha256": args.expected_source_sha256s_sha256,
                "manifest_sha256": sha256_file(args.source_corpus / "manifest.json"),
                "train_jsonl_sha256": sha256_file(train_source),
                "validation_jsonl_sha256": source_manifest["files"]["validation.jsonl"],
            },
            "files": {
                "train.jsonl": sha256_file(temporary / "train.jsonl"),
                "action_only_tokenization_audit.json": sha256_file(temporary / "action_only_tokenization_audit.json"),
            },
            "counts": {"examples": 18, "tasks": 15},
            "task_ids": task_ids,
            "target": {
                "context": "exact captured production messages before final assistant response",
                "supervision": "native final write/edit tool calls plus terminal boundary only",
                "reasoning_supervised": False,
                "tool_call_ids_supervised": False,
            },
            "label_safety": {
                "validation_rows_present": False,
                "validation_actions_present": False,
                "validation_response_hashes_present": False,
                "query_labels_present": False,
                "test_outputs_present": False,
            },
            "promotion": False,
        }
        write_json(temporary / "manifest.json", manifest)
        with (temporary / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
            for name in (
                "action_only_tokenization_audit.json",
                "manifest.json",
                "train.jsonl",
            ):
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
                "examples": 18,
                "tasks": 15,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
