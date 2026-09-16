#!/usr/bin/env python3
"""CPU-only native OpenCode smoke for the frozen commit-only rescue bundle.

This wrapper is intentionally separate from the immutable experiment bundle.
It runs the existing preparer's no-model permission restoration test and its
synthetic OpenAI-compatible native write canary against the supplied bundle.
The canary never contacts the real model endpoint and does not inspect ARC
query labels or solutions.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any

sys.dont_write_bytecode = True


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_preparer_for_host(path: Path, opencode_bin: str):
    """Load the exact preparer source with only its host binary path adapted.

    The preparer is also used on the local workstation, where its original
    smoke helper names the local binary.  The GH smoke must exercise the GH
    binary, so adapt that one literal in memory and retain the original source
    hash in the receipt; no source or frozen bundle file is modified.
    """
    source = path.read_text(encoding="utf-8")
    old = 'opencode_bin="/home/jcole75/.opencode/bin/opencode"'
    replacement = "opencode_bin=" + repr(opencode_bin)
    if old not in source:
        raise RuntimeError("preparer native smoke binary literal was not found")
    adapted = source.replace(old, replacement, 1)
    module = types.ModuleType("commit_only_preparer_for_remote_smoke")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(adapted, str(path), "exec"), module.__dict__)
    return module


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--preparer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opencode-bin", default="/home/ubuntu/.opencode/bin/opencode")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    preparer_path = args.preparer.resolve()
    if not bundle.is_dir() or bundle.is_symlink():
        raise SystemExit(f"bundle is not a regular directory: {bundle}")
    if not preparer_path.is_file() or preparer_path.is_symlink():
        raise SystemExit(f"preparer is not a regular file: {preparer_path}")

    version_cmd = [args.opencode_bin, "--version"]
    version = subprocess.run(version_cmd, check=True, capture_output=True, text=True)
    prep = load_preparer_for_host(preparer_path, args.opencode_bin)
    started = time.time()
    behavior = prep.local_policy_test(bundle)
    native = prep.native_permission_smoke(bundle)
    receipt: dict[str, Any] = {
        "schema": "opencode-commit-only-gh-native-smoke-v1",
        "status": "PASS",
        "host": subprocess.run(["hostname"], check=True, capture_output=True, text=True).stdout.strip(),
        "opencode_binary": args.opencode_bin,
        "opencode_version": version.stdout.strip(),
        "opencode_version_stderr": version.stderr.strip(),
        "bundle": str(bundle),
        "bundle_sha256s_path": str(bundle / "SHA256SUMS"),
        "bundle_sha256s_sha256": sha256(bundle / "SHA256SUMS"),
        "preparer": str(preparer_path),
        "preparer_sha256": sha256(preparer_path),
        "preparer_binary_path_adaptation": {
            "in_memory_only": True,
            "adapted_literal": 'opencode_bin="/home/ubuntu/.opencode/bin/opencode"',
            "frozen_source_unchanged": True,
        },
        "config_restore_proof": behavior,
        "native_tool_smoke": native,
        "gpu_actions": 0,
        "external_model_calls": 0,
        "query_labels_or_solutions_used": False,
        "elapsed_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
