#!/usr/bin/env python3
"""Resumably download and verify one pinned Spark-X2.5-4B HF snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys


REPO_ID = "XHToken/Spark-X2.5-4B"
REVISION = "1e4c2477f330d1f11304d0dc092a9dbf4075f470"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path, size: int) -> str:
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, row: dict[str, object]) -> None:
    expected_size = int(row["size"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(f"size mismatch for {path}: {actual_size} != {expected_size}")
    expected_lfs = row.get("lfs_sha256")
    expected_blob = row.get("git_blob_sha1")
    if bool(expected_lfs) == bool(expected_blob):
        raise RuntimeError(f"manifest needs exactly one digest type for {path}")
    if expected_lfs and sha256(path) != expected_lfs:
        raise RuntimeError(f"LFS SHA-256 mismatch for {path}")
    if expected_blob and git_blob_sha1(path, expected_size) != expected_blob:
        raise RuntimeError(f"Git blob SHA-1 mismatch for {path}")


def safe_relative(raw: object) -> Path:
    posix = PurePosixPath(str(raw))
    if posix.is_absolute() or ".." in posix.parts or not posix.parts:
        raise RuntimeError(f"unsafe manifest path: {raw!r}")
    return Path(*posix.parts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--partial-dir", required=True, type=Path)
    parser.add_argument("--final-dir", required=True, type=Path)
    args = parser.parse_args()

    manifest_bytes = args.manifest.read_bytes()
    actual_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_manifest_sha != args.manifest_sha256:
        raise RuntimeError(
            f"manifest SHA-256 mismatch: {actual_manifest_sha} != {args.manifest_sha256}"
        )
    manifest = json.loads(manifest_bytes)
    if manifest.get("repo_id") != REPO_ID or manifest.get("revision") != REVISION:
        raise RuntimeError("manifest repository or revision differs from pinned contract")
    rows = manifest.get("files")
    if not isinstance(rows, list) or len(rows) != 23:
        raise RuntimeError("expected exactly 23 snapshot files")
    if args.partial_dir == args.final_dir or args.final_dir.exists():
        raise RuntimeError("final snapshot already exists or paths collide")
    args.partial_dir.mkdir(parents=True, exist_ok=True)

    verified_rows: list[dict[str, object]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise RuntimeError("manifest file row is not an object")
        relative = safe_relative(row["path"])
        target = args.partial_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        if target.exists():
            verify(target, row)
            print(f"[{index}/{len(rows)}] verified existing {relative}", flush=True)
        else:
            url = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{relative.as_posix()}"
            print(f"[{index}/{len(rows)}] downloading {relative}", flush=True)
            subprocess.run(
                [
                    "curl",
                    "-fL",
                    "--retry",
                    "30",
                    "--retry-all-errors",
                    "--retry-delay",
                    "3",
                    "--connect-timeout",
                    "30",
                    "-C",
                    "-",
                    "-o",
                    str(partial),
                    url,
                ],
                check=True,
            )
            verify(partial, row)
            os.replace(partial, target)
            print(f"[{index}/{len(rows)}] verified downloaded {relative}", flush=True)
        verified_rows.append(
            {
                "path": relative.as_posix(),
                "size": target.stat().st_size,
                "sha256": sha256(target),
                "git_blob_sha1": git_blob_sha1(target, target.stat().st_size),
            }
        )

    snapshot_manifest = args.partial_dir / "PINNED_SOURCE_MANIFEST.json"
    snapshot_manifest.write_bytes(manifest_bytes)
    receipt = {
        "schema_version": "spark-x25-4b-snapshot-complete-v1",
        "status": "complete",
        "repo_id": REPO_ID,
        "revision": REVISION,
        "source_manifest_sha256": actual_manifest_sha,
        "file_count": len(verified_rows),
        "total_source_bytes": sum(int(row["size"]) for row in verified_rows),
        "files": verified_rows,
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    pending = args.partial_dir / "SNAPSHOT_COMPLETE.json.pending"
    pending.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(pending, args.partial_dir / "SNAPSHOT_COMPLETE.json")
    os.replace(args.partial_dir, args.final_dir)
    print(f"published verified snapshot at {args.final_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
