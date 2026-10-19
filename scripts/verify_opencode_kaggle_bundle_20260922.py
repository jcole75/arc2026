#!/usr/bin/env python3
"""Verify the launch command against the parser/API actually packed in a notebook.

This never starts a model, solver, sandbox, or GPU process. It checks the frozen
artifact, which can differ substantially from the workspace's Python modules.
"""

import argparse
import ast
import base64
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time


def verify_written_runtime(notebook):
    """Bind NVARC's writefile cells to its independently checked receipt gate."""
    written = {}
    expected = None
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("%%writefile "):
            header, body = source.split("\n", 1)
            name = header.split(None, 1)[1].strip()
            if name in written:
                raise ValueError(f"duplicate runtime writefile cell: {name}")
            written[name] = {"cell": index, "path": name,
                             "sha256": hashlib.sha256(body.encode()).hexdigest()}
            continue
        if "expected_runtime_hashes" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if (isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name)
                            and target.id == "expected_runtime_hashes"
                            for target in node.targets)):
                if expected is not None:
                    raise ValueError("multiple runtime hash contracts")
                expected = ast.literal_eval(node.value)
    if expected is None:
        return []
    receipts = []
    for name, allowed in expected.items():
        if name not in written:
            raise ValueError(f"runtime contract has no writefile cell: {name}")
        row = written[name]
        if row["sha256"] not in allowed:
            raise ValueError(f"written runtime hash rejected by receipt gate: {name}")
        receipts.append({**row, "accepted": True})
    return receipts


def verify(notebook_path):
    notebook_path = Path(notebook_path)
    notebook = json.loads(notebook_path.read_text())
    written_runtime = verify_written_runtime(notebook)
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell.get("cell_type") == "code"
                  and "def runner_command(" in "".join(cell["source"]))
    tree = ast.parse(source)
    constants = next(ast.literal_eval(node.value) for node in tree.body
                     if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == "CONSTANTS"
                             for target in node.targets))
    packed = gzip.decompress(base64.b64decode(constants["BUNDLE_B64"]))
    assert hashlib.sha256(packed).hexdigest() == constants["METADATA"]["bundle_archive_sha256"]
    with tempfile.TemporaryDirectory(prefix="opencode-bundle-check-") as temporary:
        root = Path(temporary)
        bundle = root / "bundle"
        bundle.mkdir()
        with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
            archive.extractall(bundle, filter="data")
        manifest_names = []
        for line in (bundle / "SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ", 1)
            manifest_names.append(name)
            assert (bundle / name).resolve().is_relative_to(bundle)
            assert hashlib.sha256((bundle / name).read_bytes()).hexdigest() == sha
        actual_names = {str(path.relative_to(bundle)) for path in bundle.rglob("*")
                        if path.is_file() and path.name != "SHA256SUMS"}
        assert len(manifest_names) == len(set(manifest_names)), "duplicate manifest entry"
        assert set(manifest_names) == actual_names, "manifest coverage differs from packed files"
        scope = {"Path": Path, "sys": sys, "math": math, "json": json,
                 "META": constants["METADATA"], "STATE": {
            "bundle": {"path": str(bundle)},
            "runtime": {"binaries": {name: "/not-started/" + name for name in ("opencode", "bwrap", "proot")}}},
            "SERVER_PORT": 8042, "MODEL_ID": "audit-no-server", "STARTED": time.time(),
            "MAX_SECONDS": 3600, "ARCHIVE_RESERVE": 120, "now": time.time}
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"runner_command", "publication_deadline"}]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "packed-notebook-functions", "exec"), scope)
        argv = scope["runner_command"](root / "challenges.json", root / "baseline.json",
                                        root / "output", ["fixture"], 4, 600)
        runner_path = bundle / "scripts/run_nvarc_opencode_fallback.py"
        index = argv.index(str(runner_path))
        arguments = argv[index + 1:]
        child = r'''
import importlib.util, inspect, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "scripts")]
arguments = json.loads(sys.argv[2])
path = root / "scripts/run_nvarc_opencode_fallback.py"
sys.argv = [str(path)] + arguments
spec = importlib.util.spec_from_file_location("packed_fallback", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
args = module.parse_args()
autonomous_contract = module.protocol.autonomous_artifact_identity(args)
if getattr(args, "autonomous_artifact_contract", False):
    assert autonomous_contract.get("autonomous_artifact_contract"), "packed autonomous contract unavailable"
signature = inspect.signature(module.protocol.harness.run_opencode_agent)
if getattr(args, "proot_rlm_bridge", False):
    assert "proot_rlm_bridge" in signature.parameters, "packed agent API lacks PRoot RLM bridge"
    assert args.sandbox_network_mode == "proot" and args.rlm_training_context
    assert args.single_code_only and args.prompt_only_test_inputs and args.proot_allow_bash
print(json.dumps({"parsed": True, "network_mode": args.sandbox_network_mode,
                  "rlm": args.rlm_training_context,
                  "autonomous_contract": bool(autonomous_contract),
                  "proot_rlm_bridge": getattr(args, "proot_rlm_bridge", False),
                  "global_stop_unix": getattr(args, "global_stop_unix", None)}))
'''
        result = subprocess.run([sys.executable, "-c", child, str(bundle), json.dumps(arguments)],
                                cwd=bundle, capture_output=True, text=True, timeout=45)
        if result.returncode:
            raise RuntimeError(f"packed launch command failed ({result.returncode}):\n{result.stderr[-12000:]}")
        return {"notebook": str(notebook_path.resolve()),
                "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
                "bundle_sha256": hashlib.sha256(packed).hexdigest(),
                "manifest_file_count": len(manifest_names),
                "nvarc_written_runtime": written_runtime,
                "launch_argv_valid": True, "gpu_process_started": False,
                "packed_parser": json.loads(result.stdout.splitlines()[-1])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    receipt = verify(options.notebook)
    payload = json.dumps(receipt, indent=2) + "\n"
    if options.output:
        options.output.write_text(payload)
    print(payload, end="")
