#!/usr/bin/env python3
"""Stable, content-addressed manifests for an offline OpenCode runtime tree.

The manifest deliberately excludes the absolute root path so a source
``node_modules`` tree and a task-local copy can be compared.  Directory and
file modes are retained, regular-file bytes are hashed, and symlink targets
are recorded without following them.  A symlink which resolves outside the
supplied tree is rejected because it would make the runtime depend on an
unbound host path.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any


SCHEMA = "opencode-repl-runtime-manifest-v1"
_CHUNK_SIZE = 1024 * 1024


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _mode(mode: int) -> int:
    return stat.S_IMODE(mode)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _symlink_target(path: Path, root: Path) -> str:
    target = os.readlink(path)
    # Resolve only for the containment check.  The recorded target remains the
    # exact link text so the receipt captures the runtime bytes faithfully.
    try:
        resolved = path.parent.joinpath(target).resolve(strict=False)
    except RuntimeError as exc:
        raise ValueError(f"symlink resolution loop in runtime tree: {path}") from exc
    if not _inside(resolved, root):
        raise ValueError(
            f"runtime symlink escapes supplied node_modules tree: "
            f"{path.relative_to(root).as_posix()} -> {target}"
        )
    return target


def runtime_manifest(node_modules: str | os.PathLike[str] | Path) -> dict[str, Any]:
    """Return a JSON-serializable stable manifest for ``node_modules``.

    The returned ``sha256`` covers the schema, root directory mode, and every
    sorted entry.  Absolute paths are intentionally omitted from the hashed
    payload, allowing a copied runtime to be compared with its source.  A
    regular-file entry includes its byte hash and size; directories include
    their modes; symlinks include their exact link text and mode.
    """

    root = Path(node_modules).expanduser()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"runtime node_modules must be a regular directory: {root}")
    root = root.resolve()

    entries: list[dict[str, Any]] = []

    def visit(directory: Path) -> None:
        try:
            with os.scandir(directory) as iterator:
                children = sorted(iterator, key=lambda item: item.name)
        except OSError as exc:
            raise OSError(f"cannot enumerate runtime directory: {directory}") from exc
        for item in children:
            path = Path(item.path)
            relative = path.relative_to(root).as_posix()
            try:
                info = item.stat(follow_symlinks=False)
            except OSError as exc:
                raise OSError(f"cannot stat runtime entry: {path}") from exc
            entry: dict[str, Any] = {
                "path": relative,
                "mode": _mode(info.st_mode),
            }
            if stat.S_ISDIR(info.st_mode):
                entry["kind"] = "directory"
                entries.append(entry)
                visit(path)
            elif stat.S_ISREG(info.st_mode):
                digest, size = _sha256_file(path)
                entry.update({"kind": "file", "sha256": digest, "size": size})
                entries.append(entry)
            elif stat.S_ISLNK(info.st_mode):
                entry.update({"kind": "symlink", "target": _symlink_target(path, root)})
                entries.append(entry)
            else:
                raise ValueError(f"unsupported runtime entry type: {path}")

    root_info = root.stat()
    visit(root)
    payload = {
        "schema": SCHEMA,
        "root": {"kind": "directory", "mode": _mode(root_info.st_mode)},
        "entries": entries,
    }
    return {
        **payload,
        "entry_count": len(entries),
        "sha256": hashlib.sha256(_canonical_json(payload)).hexdigest(),
    }


def runtime_manifest_sha256(node_modules: str | os.PathLike[str] | Path) -> str:
    """Return only the stable digest for a runtime tree."""

    return str(runtime_manifest(node_modules)["sha256"])


__all__ = ["SCHEMA", "runtime_manifest", "runtime_manifest_sha256"]
