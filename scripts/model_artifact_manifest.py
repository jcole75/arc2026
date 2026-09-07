#!/usr/bin/env python3
"""Create and verify complete hash manifests for local model directories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any


SCHEMA = "arc2026.model-artifact-manifest.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular_files(root: Path) -> dict[str, Path]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"model root is not a directory: {root}")
    return {
        path.relative_to(root).as_posix(): path
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def create_manifest(root: Path) -> dict[str, Any]:
    resolved = root.resolve()
    files = regular_files(resolved)
    if not files:
        raise ValueError("model root contains no files")
    return {
        "schema": SCHEMA,
        "root": str(resolved),
        "files": {
            relative: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for relative, path in files.items()
        },
    }


def verify_manifest(  # noqa: PLR0912
    manifest: dict[str, Any],
    root: Path,
    *,
    required_files: tuple[str, ...] = (),
) -> dict[str, Any]:
    resolved = root.resolve()
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unexpected model-manifest schema")
    if Path(str(manifest.get("root", ""))).resolve() != resolved:
        raise ValueError("model-manifest root mismatch")
    entries = manifest.get("files")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("model manifest has no file entries")
    for relative in entries:
        pure = PurePosixPath(str(relative))
        if pure.is_absolute() or ".." in pure.parts or pure.as_posix() != str(relative):
            raise ValueError(f"unsafe model-manifest path: {relative}")
    actual = regular_files(resolved)
    if set(entries) != set(actual):
        missing = sorted(set(actual) - set(entries))
        extra = sorted(set(entries) - set(actual))
        raise ValueError(f"model-manifest file set mismatch: missing={missing}, extra={extra}")
    absent_required = sorted(set(required_files) - set(entries))
    if absent_required:
        raise ValueError(f"model manifest lacks required files: {absent_required}")
    checked: dict[str, Any] = {}
    for relative, path in actual.items():
        entry = entries[relative]
        if not isinstance(entry, dict):
            raise ValueError(f"invalid manifest entry: {relative}")
        expected_size = entry.get("bytes")
        expected_hash = entry.get("sha256")
        if not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(f"invalid byte count: {relative}")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError(f"invalid SHA-256: {relative}")
        size = path.stat().st_size
        if size != expected_size:
            raise ValueError(f"model file size mismatch: {relative}")
        digest = sha256(path)
        if digest != expected_hash:
            raise ValueError(f"model file SHA-256 mismatch: {relative}")
        checked[relative] = {"bytes": size, "sha256": digest}
    return {"schema": SCHEMA, "root": str(resolved), "files": checked}


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        payload = json.loads(args.output.read_text())
        verify_manifest(payload, args.root)
        print(f"verified {len(payload['files'])} files", flush=True)
        return 0
    payload = create_manifest(args.root)
    atomic_json(args.output, payload)
    print(f"wrote {args.output} with {len(payload['files'])} files", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
