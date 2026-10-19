#!/usr/bin/env python3
"""Run each visible ARC training input independently and preserve raw outputs.

This is diagnostic feedback for a repair model, not the authoritative scorer.
Candidate code is still AST checked and each call runs in a fresh, killable child.
The diagnostic normalizes NumPy containers/scalars only so malformed-but-visible
outputs can be shown to the model instead of being replaced by ``null``.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import signal
import sys
import time
from typing import Any

from verify_transformer_code import (
    SAFE_BUILTINS,
    VerificationError,
    _validate_entrypoint_signature,
    safe_import,
    validate_code_ast,
    validate_grid,
)
from verify_transformer_code_dataset_v2 import _BoundedOutput


SCHEMA_VERSION = "arc2-candidate-output-diagnostic-v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _set_limit(which: int, requested: int) -> None:
    try:
        _soft, hard = resource.getrlimit(which)
        if hard != resource.RLIM_INFINITY:
            requested = min(requested, hard)
        resource.setrlimit(which, (requested, hard))
    except (OSError, ValueError):
        pass


def _jsonable(value: Any, *, depth: int = 0, budget: list[int] | None = None) -> Any:
    """Convert common candidate values to bounded JSON without invoking repr."""
    if budget is None:
        budget = [4096]
    if budget[0] <= 0:
        return "<diagnostic-truncated>"
    budget[0] -= 1
    if depth > 40:
        return "<diagnostic-depth-limit>"
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            return f"<unserializable:{type(value).__name__}>"
    if hasattr(value, "item") and type(value).__module__.startswith("numpy"):
        try:
            value = value.item()
        except Exception:
            return f"<unserializable:{type(value).__name__}>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value if not isinstance(value, str) or len(value) <= 1000 else value[:1000] + "<truncated>"
    if isinstance(value, (list, tuple)):
        values = list(value)
        kept = values[:64]
        result = [_jsonable(item, depth=depth + 1, budget=budget) for item in kept]
        if len(values) > len(kept):
            result.append(f"<truncated:{len(values) - len(kept)} items>")
        return result
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 64:
                result["<truncated>"] = f"{len(value) - 64} items"
                break
            result[str(key)[:200]] = _jsonable(item, depth=depth + 1, budget=budget)
        return result
    return f"<unserializable:{type(value).__name__}>"


def _worker(code: str, grid: list[list[int]], memory_mb: int, connection: Any) -> None:
    try:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        import numpy as np

        _set_limit(resource.RLIMIT_AS, memory_mb * 1024 * 1024)
        _set_limit(resource.RLIMIT_FSIZE, 0)
        _set_limit(resource.RLIMIT_CPU, 4)
        builtins = dict(SAFE_BUILTINS)
        builtins["__import__"] = safe_import
        scope: dict[str, Any] = {"__builtins__": builtins, "np": np}
        stdout = _BoundedOutput()
        stderr = _BoundedOutput()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            tree = ast.parse(code, filename="<candidate_transformer>")
            exec(compile(tree, "<candidate_transformer>", "exec"), scope)
            output = scope["transform"](np.array(grid, dtype=np.int8))
        try:
            strict_output = output.tolist() if hasattr(output, "tolist") else output
            validate_grid(strict_output)
            output_contract_ok = True
            output_contract_error = None
        except Exception as exc:
            output_contract_ok = False
            output_contract_error = f"{type(exc).__name__}:{exc}"
        raw = _jsonable(output)
        try:
            normalized = validate_grid(raw)
            validation_error = None
        except Exception as exc:
            normalized = None
            validation_error = f"{type(exc).__name__}:{exc}"
        connection.send(
            {
                "ok": True,
                "raw_output": raw,
                "output_contract_ok": output_contract_ok,
                "output_contract_error": output_contract_error,
                "normalized_grid": normalized,
                "validation_error": validation_error,
                "stdout": str(stdout.getvalue())[:2000],
                "stderr": str(stderr.getvalue())[:2000],
            }
        )
    except BaseException as exc:
        try:
            connection.send({"ok": False, "error": f"{type(exc).__name__}:{exc}"[:1000]})
        except BaseException:
            pass
    finally:
        connection.close()


def execute_one(code: str, grid: list[list[int]], timeout: float, memory_mb: int) -> dict[str, Any]:
    context = mp.get_context("fork")
    parent, child_connection = context.Pipe(duplex=False)
    child = context.Process(target=_worker, args=(code, grid, memory_mb, child_connection))
    child.start()
    child_connection.close()
    payload: dict[str, Any] | None = None
    deadline = time.monotonic() + timeout + 3.0
    try:
        while time.monotonic() < deadline:
            if parent.poll(0.05):
                payload = parent.recv()
                break
            if not child.is_alive():
                if parent.poll(0.2):
                    payload = parent.recv()
                break
        if payload is None and child.is_alive():
            child.kill()
        child.join(1.0)
        if child.is_alive():
            child.kill()
            child.join()
    finally:
        parent.close()
    if payload is None:
        return {"ok": False, "error": "worker:wall_clock_timeout_or_no_result"}
    return payload


def pixel_metrics(prediction: Any, target: list[list[int]]) -> tuple[bool, int, int, float]:
    shape = (
        isinstance(prediction, list)
        and len(prediction) == len(target)
        and all(isinstance(row, list) for row in prediction)
        and all(len(row) == len(target[index]) for index, row in enumerate(prediction))
    )
    total = sum(len(row) for row in target)
    if not shape:
        return False, 0, total, 0.0
    matched = sum(
        actual == expected
        for actual_row, expected_row in zip(prediction, target, strict=True)
        for actual, expected in zip(actual_row, expected_row, strict=True)
    )
    return True, matched, total, matched / total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier-module", type=Path, required=True)
    parser.add_argument("--sandbox-module", type=Path, required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--memory-mb", type=int, default=2048)
    args = parser.parse_args()
    if file_sha256(args.verifier_module) != args.expected_verifier_sha256:
        raise SystemExit("verifier sha256 mismatch")
    if file_sha256(args.sandbox_module) != args.expected_sandbox_sha256:
        raise SystemExit("sandbox sha256 mismatch")
    payload = json.load(sys.stdin)
    code = payload.get("code")
    train = payload.get("train")
    if not isinstance(code, str) or not isinstance(train, list) or not train:
        raise SystemExit("invalid payload")
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "syntax_ok": False,
        "contract_ok": False,
        "pairs": [],
    }
    try:
        ast.parse(code, filename="<model_response>")
        result["syntax_ok"] = True
        tree = validate_code_ast(code, required_functions=("transform",))
        _validate_entrypoint_signature(tree, "transform")
        result["contract_ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}:{exc}"[:1000]
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
        return 0
    for index, pair in enumerate(train):
        input_grid = validate_grid(pair["input"])
        target = validate_grid(pair["output"])
        row = execute_one(code, input_grid, args.timeout, args.memory_mb)
        prediction = row.get("normalized_grid") if row.get("ok") else None
        shape, matched, total, pixel = pixel_metrics(prediction, target)
        row.update(
            {
                "pair_index": index,
                "expected_output": target,
                "shape_match": shape,
                "matched_pixels": matched,
                "total_pixels": total,
                "pixel_accuracy": pixel,
                "exact": prediction == target,
                "contract_exact": bool(row.get("output_contract_ok")) and prediction == target,
            }
        )
        result["pairs"].append(row)
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
