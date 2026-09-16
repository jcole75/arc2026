#!/usr/bin/env python3
"""Run a CPU-only Bubblewrap canary in the capture service's exact context.

The registered candidate capture uses the same Bubblewrap builder as the
worker.  On this host, that builder needs the ``chatgpt`` AppArmor profile
when it creates an isolated network namespace.  This checker fails closed
before starting Bubblewrap if the caller has another profile, then runs a
synthetic child with ``--unshare-net``.  It does not read ARC data, start a
model, use a GPU, or write a candidate receipt.

Use it as a preflight for a future capture service, for example::

    systemd-run --user --wait --collect \
      --unit=arc-capture-sandbox-canary-20260909 \
      --property=AppArmorProfile=chatgpt \
      /usr/bin/python3 scripts/check_opencode_capture_sandbox_context_20260909.py

The capture service itself should carry the same ``AppArmorProfile=chatgpt``
property.  Keeping the network namespace isolation enabled is part of the
check; disabling ``--unshare-net`` is not a valid repair.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any


try:
    from scripts import opencode_early_answer_worker as worker
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    import opencode_early_answer_worker as worker


SCHEMA = "opencode-registered-capture-sandbox-canary-v1"
CANARY_MARKER = "OPENCODE_CAPTURE_SANDBOX_CANARY=pass"
DEFAULT_APPARMOR_PROFILE = "chatgpt"
DEFAULT_BWRAP = "/usr/bin/bwrap"
DEFAULT_PYTHON = "/usr/bin/python3"
MAX_OUTPUT_CHARS = 4000


def _tail(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return str(value or "")[-MAX_OUTPUT_CHARS:]


def _profile_name(value: str) -> str:
    # AppArmor reports an unconfined child profile as ``chatgpt (unconfined)``.
    # Only the actual profile name is relevant to this gate.
    return value.split(maxsplit=1)[0] if value else ""


def read_apparmor_profile(path: Path = Path("/proc/self/attr/current")) -> str:
    """Read the current process profile without guessing a fallback."""
    try:
        value = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"unable to read AppArmor profile: {type(exc).__name__}") from exc
    if not value:
        raise RuntimeError("current AppArmor profile is empty")
    return value


def _valid_positive_timeout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout_seconds must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("timeout_seconds must be a positive finite number")
    return result


def _receipt_base(*, started_unix: float, expected_profile: str,
                  observed_profile: str | None, bwrap_bin: str,
                  python_bin: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "status": "failed",
        "started_unix": started_unix,
        "finished_unix": None,
        "elapsed_seconds": None,
        "cpu_only": True,
        "gpu_requests": 0,
        "query_labels_or_solutions_loaded": False,
        "scoring_performed": False,
        "expected_apparmor_profile": expected_profile,
        "observed_apparmor_profile": observed_profile,
        "bwrap_bin": bwrap_bin,
        "python_bin": python_bin,
        "sandbox_network": "unshare-net",
        "stdout_tail": "",
        "stderr_tail": "",
        "error": None,
    }


def run_canary(*, expected_apparmor_profile: str = DEFAULT_APPARMOR_PROFILE,
               bwrap_bin: str = DEFAULT_BWRAP, python_bin: str = DEFAULT_PYTHON,
               timeout_seconds: float = 5.0,
               profile_reader: Callable[[], str] = read_apparmor_profile,
               command_builder: Callable[..., list[str]] = worker.build_sandbox_command,
               command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
               temp_directory: Callable[..., Any] = tempfile.TemporaryDirectory) -> dict[str, Any]:
    """Check profile and execute one synthetic isolated Python child."""
    started = time.time()
    expected = str(expected_apparmor_profile).strip()
    receipt = _receipt_base(
        started_unix=started, expected_profile=expected,
        observed_profile=None, bwrap_bin=str(bwrap_bin), python_bin=str(python_bin),
    )
    try:
        if not expected or any(char.isspace() for char in expected) or "\x00" in expected:
            raise ValueError("expected AppArmor profile must be a single non-empty name")
        observed = profile_reader()
        receipt["observed_apparmor_profile"] = observed
        if _profile_name(observed) != expected:
            receipt["error"] = (
                f"AppArmor profile mismatch: expected {expected!r}, observed {observed!r}"
            )
            return _finish(receipt, started)

        timeout = _valid_positive_timeout(timeout_seconds)
        with temp_directory(prefix="opencode-capture-sandbox-canary-") as temporary:
            fixture = Path(temporary)
            command = command_builder(
                fixture,
                [str(python_bin), "-c", f"print({CANARY_MARKER!r})"],
                worker.WorkerConfig(timeout_seconds=timeout, bwrap_bin=str(bwrap_bin)),
            )
            if "--unshare-net" not in command:
                receipt["error"] = "sandbox command omitted required --unshare-net"
                return _finish(receipt, started)
            try:
                result = command_runner(
                    command,
                    cwd="/",
                    env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8"},
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=max(1.0, timeout + 2.0),
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                receipt["error"] = "sandbox canary timed out"
                receipt["stdout_tail"] = _tail(getattr(exc, "stdout", ""))
                receipt["stderr_tail"] = _tail(getattr(exc, "stderr", ""))
                return _finish(receipt, started)
            receipt["returncode"] = result.returncode
            receipt["stdout_tail"] = _tail(result.stdout)
            receipt["stderr_tail"] = _tail(result.stderr)
            if result.returncode != 0:
                receipt["error"] = f"sandbox canary exited with returncode {result.returncode}"
                return _finish(receipt, started)
            if CANARY_MARKER not in str(result.stdout):
                receipt["error"] = "sandbox canary child did not emit its success marker"
                return _finish(receipt, started)
            receipt["status"] = "passed"
            return _finish(receipt, started)
    except (OSError, RuntimeError, TypeError, ValueError, worker.WorkerError) as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        return _finish(receipt, started)


def _finish(receipt: dict[str, Any], started: float) -> dict[str, Any]:
    finished = time.time()
    receipt["finished_unix"] = finished
    receipt["elapsed_seconds"] = max(0.0, finished - started)
    return receipt


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(data, encoding="utf-8")
    os.replace(temporary, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apparmor-profile", default=DEFAULT_APPARMOR_PROFILE)
    parser.add_argument("--bwrap-bin", default=DEFAULT_BWRAP)
    parser.add_argument("--python-bin", default=DEFAULT_PYTHON)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    parser.add_argument("--output", type=Path, help="optional JSON receipt path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    receipt = run_canary(
        expected_apparmor_profile=args.apparmor_profile,
        bwrap_bin=args.bwrap_bin,
        python_bin=args.python_bin,
        timeout_seconds=args.timeout_seconds,
    )
    if args.output:
        _write_receipt(args.output, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
