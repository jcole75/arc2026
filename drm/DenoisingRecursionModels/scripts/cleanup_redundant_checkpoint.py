#!/usr/bin/env python3
"""Hash-record and delete one redundant checkpoint after durable analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cleanup(
    checkpoint: Path,
    *,
    expected_sha256: str,
    required_artifacts: list[Path],
    output: Path,
    reason: str,
) -> dict:
    for artifact in required_artifacts:
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise FileNotFoundError(f"required durable artifact is missing: {artifact}")
    if output.exists() and not checkpoint.exists():
        previous = json.loads(output.read_text())
        if (
            previous.get("status") == "complete"
            and previous.get("checkpoint_sha256") == expected_sha256
        ):
            return previous
        if (
            previous.get("status") == "ready"
            and previous.get("checkpoint_sha256") == expected_sha256
        ):
            previous["status"] = "complete"
            _atomic_json(output, previous)
            return previous
        raise RuntimeError("checkpoint is absent without a matching cleanup record")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint is missing: {checkpoint}")
    actual_sha256 = _sha256(checkpoint)
    if actual_sha256 != expected_sha256:
        raise ValueError("checkpoint SHA-256 mismatch")
    payload = {
        "status": "ready",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": actual_sha256,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "required_artifacts": [str(path.resolve()) for path in required_artifacts],
        "reason": reason,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output, payload)
    checkpoint.unlink()
    if checkpoint.exists():
        raise RuntimeError("checkpoint deletion failed")
    payload["status"] = "complete"
    _atomic_json(output, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--required-artifact", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    if len(args.expected_sha256) != 64:
        raise ValueError("expected SHA-256 must contain 64 hexadecimal characters")
    payload = cleanup(
        args.checkpoint,
        expected_sha256=args.expected_sha256,
        required_artifacts=args.required_artifact,
        output=args.output,
        reason=args.reason,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
