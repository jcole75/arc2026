#!/usr/bin/env python3
"""Verify one ARC-2 ``transform(grid)`` candidate in the pinned executor.

The candidate and expected pairs arrive only on JSON stdin from the host-side
scorer.  Nothing is returned except pass/fail metadata and query-level booleans.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import verify_transformer_code
from verify_transformer_code import (
    VerificationError,
    _validate_entrypoint_signature,
    validate_code_ast,
    validate_grid,
)
import verify_transformer_code_dataset_v2
from verify_transformer_code_dataset_v2 import _execute_code_group, _runtime_identity


SCHEMA_VERSION = "arc2-direct-candidate-verification-v1"


class CandidateInputError(ValueError):
    """The host supplied a malformed candidate-verification payload."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file() or file_sha256(path) != expected:
        raise CandidateInputError(f"{label}:sha256_mismatch")


def validate_pairs(value: Any, label: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise CandidateInputError(f"{label}:not_nonempty_list")
    pairs: list[dict[str, Any]] = []
    for index, pair in enumerate(value):
        if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
            raise CandidateInputError(f"{label}:{index}:pair_shape")
        pairs.append(
            {
                "input": validate_grid(pair["input"]),
                "output": validate_grid(pair["output"]),
            }
        )
    return pairs


def verify(payload: dict[str, Any], timeout: float, memory_mb: int) -> dict[str, Any]:
    code = payload.get("code")
    if not isinstance(code, str):
        raise CandidateInputError("code:not_string")
    train = validate_pairs(payload.get("train"), "train")
    test = validate_pairs(payload.get("test"), "test")
    started = time.monotonic()
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "code_chars": len(code),
        "syntax_ok": False,
        "contract_ok": False,
        "execution_ok": False,
        "demo_exact": False,
        "test_exact": False,
        "solved": False,
        "test_query_exact": [False] * len(test),
    }
    try:
        ast.parse(code, filename="<model_response>")
        result["syntax_ok"] = True
    except SyntaxError as exc:
        result["error"] = f"syntax_error:{exc.msg}"
        result["wall_seconds"] = time.monotonic() - started
        return result
    try:
        tree = validate_code_ast(code, required_functions=("transform",))
        _validate_entrypoint_signature(tree, "transform")
        result["contract_ok"] = True
    except Exception as exc:
        result["error"] = f"contract_error:{type(exc).__name__}:{exc}"[:1000]
        result["wall_seconds"] = time.monotonic() - started
        return result

    pairs = train + test
    outputs = _execute_code_group(
        code,
        [pair["input"] for pair in pairs],
        timeout=timeout,
        memory_mb=memory_mb,
        entrypoint="transform",
    )
    if len(outputs) != len(pairs):
        raise CandidateInputError("executor:output_count")
    execution_ok = all(bool(row.get("ok")) for row in outputs)
    exact = [
        bool(output.get("ok")) and output.get("output") == pair["output"]
        for output, pair in zip(outputs, pairs, strict=True)
    ]
    train_exact = exact[: len(train)]
    test_exact = exact[len(train) :]
    result.update(
        {
            "execution_ok": execution_ok,
            "demo_exact": all(train_exact),
            "test_exact": all(test_exact),
            "solved": all(train_exact) and all(test_exact),
            "train_pair_exact": train_exact,
            "test_query_exact": test_exact,
            "wall_seconds": time.monotonic() - started,
        }
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executor-runtime-manifest", type=Path, required=True)
    parser.add_argument("--expected-runtime-manifest-sha256", required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--memory-mb", type=int, default=2048)
    args = parser.parse_args()
    if args.timeout <= 0 or args.memory_mb < 128:
        raise SystemExit("invalid resource limits")
    runtime_manifest = args.executor_runtime_manifest.resolve()
    require_hash(runtime_manifest, args.expected_runtime_manifest_sha256, "runtime_manifest")
    require_hash(
        Path(verify_transformer_code_dataset_v2.__file__).resolve(),
        args.expected_verifier_sha256,
        "verifier",
    )
    require_hash(
        Path(verify_transformer_code.__file__).resolve(),
        args.expected_sandbox_sha256,
        "sandbox",
    )
    runtime = _runtime_identity(runtime_manifest)
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise CandidateInputError("payload:not_object")
        result = verify(payload, args.timeout, args.memory_mb)
    except (CandidateInputError, VerificationError) as exc:
        print(
            json.dumps(
                {"schema_version": SCHEMA_VERSION, "infrastructure_error": str(exc)},
                sort_keys=True,
            )
        )
        return 2
    result["runtime"] = {
        "manifest_sha256": args.expected_runtime_manifest_sha256,
        "python_version": runtime["python_version"],
        "numpy_version": runtime["numpy_version"],
        "per_call_timeout_clock": "process_cpu",
        "timeout": args.timeout,
        "memory_mb": args.memory_mb,
    }
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
