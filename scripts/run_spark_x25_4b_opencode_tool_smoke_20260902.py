#!/usr/bin/env python3
"""Run a synthetic native OpenCode tool smoke against Spark's OpenAI API.

This intentionally contains no ARC data.  It uses the repository's real
OpenCode/Bubblewrap runner and checks the complete provider -> OpenCode -> tool
execution path.  It is not a model-quality or ARC score test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, NoReturn


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_OPENCODE_VERSION = "1.18.23"
EXPECTED_SOLVER = b"def transform(grid):\n    return grid\n"
MODEL = "spark/spark25"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fail(message: str) -> NoReturn:
    print(f"SPARK_OPENCODE_SMOKE_FAIL={message}", file=sys.stderr)
    raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--opencode-bin", type=Path, required=True)
    parser.add_argument("--bwrap-bin", type=Path, default=Path("/usr/bin/bwrap"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-opencode-sha256", required=True)
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser.parse_args()


def assert_version(opencode_bin: Path, expected_sha256: str) -> str:
    if not opencode_bin.is_file():
        fail(f"OpenCode binary missing: {opencode_bin}")
    try:
        completed = subprocess.run(
            [str(opencode_bin), "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        fail(f"OpenCode version probe failed: {exc}")
    version = (completed.stdout or completed.stderr).strip()
    if version != EXPECTED_OPENCODE_VERSION:
        fail(f"OpenCode version={version!r}, expected {EXPECTED_OPENCODE_VERSION}")
    if len(expected_sha256) != 64 or any(char not in "0123456789abcdef" for char in expected_sha256):
        fail("expected OpenCode SHA-256 must be a full lowercase 64-hex digest")
    actual_sha256 = sha256_file(opencode_bin)
    if actual_sha256 != expected_sha256:
        fail(f"OpenCode SHA-256={actual_sha256!r}, expected {expected_sha256!r}")
    return version


def write_project_config(workspace: Path, base_url: str) -> None:
    # `spark` is only the OpenCode provider namespace.  The vLLM served model
    # and tool parser remain `spark25`; do not conflate the two identifiers.
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": MODEL,
        "provider": {
            "spark": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Spark isolated vLLM",
                "options": {"baseURL": base_url.rstrip("/") + "/v1"},
                "models": {
                    "spark25": {
                        "name": "Spark-X2.5-4B",
                        "limit": {"context": 32768, "output": 2048},
                    }
                },
            }
        },
        "permission": {
            "*": "allow",
            "external_directory": "deny",
            "webfetch": "deny",
            "websearch": "deny",
        },
    }
    (workspace / "opencode.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def normalized_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            fail(f"tool arguments are not JSON: {exc}")
        if isinstance(parsed, dict):
            return parsed
    fail(f"tool arguments are not an object: {value!r}")


def require_write_trace(trace: list[dict[str, Any]]) -> dict[str, Any]:
    if not trace:
        fail("OpenCode emitted no tool trace")
    names = [str(row.get("name") or "") for row in trace]
    if "opencode_harness" in names:
        fail("tool trace fell back to opaque opencode_harness event")
    if names != ["write"]:
        fail(f"expected exactly one native write tool, saw {names!r}")
    forbidden = {"bash", "edit", "read", "run_python", "external_directory", "webfetch", "websearch"}
    observed_forbidden = sorted(forbidden.intersection(names))
    if observed_forbidden:
        fail(f"unexpected tools in write smoke: {observed_forbidden}")
    writes = [row for row in trace if row.get("name") == "write"]
    if len(writes) != 1:
        fail(f"expected one native write call, saw {len(writes)} ({names!r})")
    args = normalized_arguments(writes[0].get("arguments"))
    path = str(args.get("filePath") or "")
    if path != "/workspace/solver.py":
        fail(f"write path escaped workspace: {path!r}")
    if str(args.get("content") or "").encode() != EXPECTED_SOLVER:
        fail("write content was not the exact expected solver")
    return {"name": "write", "filePath": path, "content_sha256": hashlib.sha256(EXPECTED_SOLVER).hexdigest()}


def require_read_trace(trace: list[dict[str, Any]]) -> dict[str, Any]:
    if not trace:
        fail("OpenCode emitted no read trace")
    names = [str(row.get("name") or "") for row in trace]
    if "opencode_harness" in names:
        fail("read trace fell back to opaque opencode_harness event")
    if names != ["read"]:
        fail(f"expected exactly one native read tool, saw {names!r}")
    forbidden = {"bash", "write", "edit", "run_python", "external_directory", "webfetch", "websearch"}
    observed_forbidden = sorted(forbidden.intersection(names))
    if observed_forbidden:
        fail(f"unexpected tools in read smoke: {observed_forbidden}")
    reads = [row for row in trace if row.get("name") == "read"]
    if len(reads) != 1:
        fail(f"expected one native read call, saw {len(reads)} ({names!r})")
    args = normalized_arguments(reads[0].get("arguments"))
    path = str(args.get("filePath") or "")
    if path != "/workspace/solver.py":
        fail(f"read path escaped workspace: {path!r}")
    return {"name": "read", "filePath": path}


def main() -> int:
    args = parse_args()
    output_root = args.output_root.resolve()
    if output_root.exists():
        fail(f"refusing to overwrite existing output root: {output_root}")
    if not args.base_url.startswith(("http://127.0.0.1:", "http://localhost:")):
        fail(f"base URL is not loopback: {args.base_url!r}")
    if not args.bwrap_bin.is_file():
        fail(f"Bubblewrap missing: {args.bwrap_bin}")

    version = assert_version(args.opencode_bin, args.expected_opencode_sha256)
    output_root.mkdir(parents=True)
    workspace = output_root / "workspace"
    workspace.mkdir()
    (workspace / "README.md").write_text(
        "This is a synthetic offline tool-contract smoke.\n",
        encoding="utf-8",
    )
    write_project_config(workspace, args.base_url)

    # Import only after creating the output root so any runner artifacts remain
    # inside this immutable run directory.
    sys.path.insert(0, str(ROOT))
    from src.modules.opencode_arc_runner import run_opencode_agent

    write_prompt = (
        "Use the native write tool exactly once with filePath=/workspace/solver.py. "
        "The file must contain exactly these bytes:\n\n"
        "def transform(grid):\n"
        "    return grid\n\n"
        "Do not use any other tool. Do not explain; stop after write succeeds."
    )
    write_meta, write_content, write_trace = run_opencode_agent(
        workspace,
        base_url=args.base_url,
        model=MODEL,
        timeout_s=args.timeout,
        opencode_bin=str(args.opencode_bin),
        sandbox=True,
        bwrap_bin=str(args.bwrap_bin),
        prompt=write_prompt,
        variant="xhigh",
        sandbox_network_mode="isolated",
    )
    write_summary = require_write_trace(write_trace)
    solver_path = workspace / "solver.py"
    if not solver_path.is_file() or solver_path.read_bytes() != EXPECTED_SOLVER:
        fail("actual OpenCode write did not create exact solver.py bytes")
    solver_sha = sha256_file(solver_path)

    read_prompt = (
        "Use the native read tool exactly once with filePath=/workspace/solver.py. Do not "
        "write, edit, execute, or use any other tool. Stop after the read succeeds."
    )
    read_meta, read_content, read_trace = run_opencode_agent(
        workspace,
        base_url=args.base_url,
        model=MODEL,
        timeout_s=args.timeout,
        opencode_bin=str(args.opencode_bin),
        sandbox=True,
        bwrap_bin=str(args.bwrap_bin),
        prompt=read_prompt,
        variant="xhigh",
        sandbox_network_mode="isolated",
    )
    read_summary = require_read_trace(read_trace)
    if solver_path.read_bytes() != EXPECTED_SOLVER:
        fail("read-only smoke changed solver.py")

    result = {
        "status": "PASS",
        "quality_claim": False,
        "base_url": args.base_url,
        "opencode": {
            "version": version,
            "sha256": sha256_file(args.opencode_bin),
            "model": MODEL,
        },
        "server_model_id_expected": "spark25",
        "write": {
            "summary": write_summary,
            "metadata": write_meta,
            "content_excerpt_sha256": hashlib.sha256(write_content.encode()).hexdigest(),
            "trace": write_trace,
        },
        "read": {
            "summary": read_summary,
            "metadata": read_meta,
            "content_excerpt_sha256": hashlib.sha256(read_content.encode()).hexdigest(),
            "trace": read_trace,
        },
        "solver_sha256": solver_sha,
        "network_policy": "bubblewrap isolated relay to loopback only",
        "arc_labels_or_hidden_outputs_supplied": False,
    }
    (output_root / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_root / "SMOKE_COMPLETE").write_text(
        "status=PASS\nquality_claim=false\n" + solver_sha + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "PASS", "solver_sha256": solver_sha}, sort_keys=True))
    print("SPARK_OPENCODE_SMOKE_PASS=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
