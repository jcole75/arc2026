#!/usr/bin/env python3
"""Check the notebook's actual readable source and launch contract without a GPU."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from verify_opencode_kaggle_bundle_20260922 import verify_written_runtime


def _literal_assignment(cells: list[str], name: str):
    values = []
    for source in cells:
        if source.startswith("%%writefile "):
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets
            ):
                values.append(ast.literal_eval(node.value))
    if len(values) != 1:
        raise ValueError(f"expected one notebook {name}, found {len(values)}")
    return values[0]


def _materialize_source(cells: list[str], root: Path, expected: dict[str, str]):  # noqa: PLR0912
    written = set()
    for source in cells:
        if source.startswith("%%writefile ") and "/bundle/" in source.splitlines()[0]:
            header, body = source.split("\n", 1)
            name = header.split("/bundle/", 1)[1]
            if name in written:
                raise ValueError(f"duplicate inline file: {name}")
            written.add(name)
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body.encode())
        elif "(INLINE_ROOT / " in source and ").write_bytes(" in source:
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr != "write_bytes" or not isinstance(node.func.value, ast.BinOp):
                    continue
                target = node.func.value
                if not isinstance(target.left, ast.Name) or target.left.id != "INLINE_ROOT":
                    continue
                name = ast.literal_eval(target.right)
                payload = ast.literal_eval(node.args[0])
                if name in written:
                    raise ValueError(f"duplicate inline file: {name}")
                written.add(name)
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() and digest == hashlib.sha256(b"").hexdigest():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            written.add(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"inline source hash mismatch: {name}")
    if written != set(expected):
        raise ValueError("inline source file list differs from checksum manifest")


def _verify_kaggle_nvarc_writefile(cells: list[str]) -> list[dict]:
    """Model IPython's final newline and check the notebook's own hash gate."""
    if not any("expected_runtime_hashes = " in source for source in cells):
        return []
    accepted = _literal_assignment(cells, "expected_runtime_hashes")
    observed = []
    for cell in cells:
        if not cell.startswith("%%writefile "):
            continue
        header, body = cell.split("\n", 1)
        name = header.removeprefix("%%writefile ")
        if name not in accepted:
            continue
        written = body if body.endswith("\n") else body + "\n"
        digest = hashlib.sha256(written.encode()).hexdigest()
        if digest not in accepted[name]:
            raise ValueError(f"Kaggle-written NVARC source hash rejected: {name}")
        observed.append({"path": name, "kaggle_written_sha256": digest, "accepted": True})
    if {row["path"] for row in observed} != set(accepted):
        raise ValueError("NVARC runtime hash gate has missing writefile cells")
    return observed


CHILD = r'''
import importlib.util, inspect, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "scripts")]
arguments = json.loads(sys.argv[2])
path = root / "scripts/run_nvarc_opencode_fallback.py"
sys.argv = [str(path)] + arguments
spec = importlib.util.spec_from_file_location("readable_fallback", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
args = module.parse_args()
autonomous_contract = module.protocol.autonomous_artifact_identity(args)
if getattr(args, "autonomous_artifact_contract", False):
    assert autonomous_contract.get("autonomous_artifact_contract"), "readable autonomous contract unavailable"
signature = inspect.signature(module.protocol.harness.run_opencode_agent)
assert args.proot_rlm_bridge
assert "proot_rlm_bridge" in signature.parameters
assert args.sandbox_network_mode == "proot" and args.proot_allow_bash
print(json.dumps({"parsed": True, "autonomous_contract": bool(autonomous_contract),
                  "proot_rlm_bridge": args.proot_rlm_bridge,
                  "global_stop_unix": args.global_stop_unix}))
'''


def verify(notebook_path: Path) -> dict:
    notebook = json.loads(notebook_path.read_text())
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    settings = _literal_assignment(cells, "SETTINGS")
    manifest = _literal_assignment(cells, "INLINE_SOURCE_SHA256")
    runtime = next(value for value in cells if "def runner_command(" in value and "def main(" in value)
    if "BUNDLE_B64" in runtime:
        raise ValueError("runtime still contains opaque source archive")
    written_runtime = verify_written_runtime(notebook)
    kaggle_written_runtime = _verify_kaggle_nvarc_writefile(cells)
    with tempfile.TemporaryDirectory(prefix="readable-opencode-check-") as directory:
        root = Path(directory)
        bundle = root / "bundle"
        bundle.mkdir()
        _materialize_source(cells, bundle, manifest)
        scope = {
            "Path": Path, "sys": sys, "math": math, "json": json,
            "META": settings, "SETTINGS": settings,
            "STATE": {"bundle": {"path": str(bundle)}, "runtime": {
                "binaries": {name: "/not-started/" + name for name in ("opencode", "bwrap", "proot")}
            }},
            "SERVER_PORT": 8042, "MODEL_ID": "audit-no-server", "STARTED": time.time(),
            "MAX_SECONDS": 3600, "ARCHIVE_RESERVE": 120, "now": time.time,
        }
        tree = ast.parse(runtime)
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"runner_command", "publication_deadline"}]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "readable-notebook-functions", "exec"), scope)
        argv = scope["runner_command"](root / "challenges.json", root / "baseline.json",
                                       root / "output", ["fixture"], 4, 600)
        script = bundle / "scripts/run_nvarc_opencode_fallback.py"
        arguments = argv[argv.index(str(script)) + 1:]
        child = subprocess.run(
            [sys.executable, "-c", CHILD, str(bundle), json.dumps(arguments)],
            cwd=bundle, capture_output=True, text=True, timeout=60,
        )
        if child.returncode:
            raise RuntimeError(f"readable notebook parser failed ({child.returncode}):\n{child.stderr[-12000:]}")
        parsed = json.loads(child.stdout.splitlines()[-1])
    return {
        "notebook": str(notebook_path.resolve()),
        "sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        "source_files": len(manifest), "source_manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "nvarc_written_runtime": written_runtime,
        "kaggle_written_runtime": kaggle_written_runtime,
        "actual_runner_argv_valid": True, "packed_parser": parsed,
        "gpu_process_started": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    receipt = verify(options.notebook)
    value = json.dumps(receipt, indent=2) + "\n"
    if options.output:
        options.output.write_text(value)
    print(value, end="")
