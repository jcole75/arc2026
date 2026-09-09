#!/usr/bin/env python3
"""Prepare/validate an autonomous-artifact OpenCode ablation without inference.

The important command is produced by the frozen driver's ``generation_command``
function, rather than reconstructed from ``COMMANDS.json``.  ``--write-commands``
refreshes the static receipt from that command and rewrites the bundle manifest;
all other runtime files remain untouched.  This utility never starts a model,
queue, proxy, solver, Docker container, or remote process.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(bundle: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in entries:
            raise ValueError(f"unsafe or duplicate manifest path: {name}")
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle.resolve()) or not path.is_file():
            raise ValueError(f"manifest path is missing or escapes bundle: {name}")
        observed = sha256_file(path)
        if observed != digest:
            raise ValueError(f"manifest mismatch for {name}: {observed} != {digest}")
        entries[name] = digest
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.name == "SHA256SUMS":
            continue
        rows.append(f"{sha256_file(path)}  {path.relative_to(bundle).as_posix()}")
    manifest = "\n".join(rows) + "\n"
    (bundle / "SHA256SUMS").write_text(manifest, encoding="utf-8")
    return sha256_bytes(manifest.encode("utf-8"))


def load_runner(bundle: Path, tag: str) -> ModuleType:
    source = bundle / "scripts" / "run_rlm_vision_pair.py"
    spec = importlib.util.spec_from_file_location(f"_autonomous_runner_{tag}", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen driver: {source}")
    module = importlib.util.module_from_spec(spec)
    # The driver only uses standard-library imports for the text command path.
    spec.loader.exec_module(module)
    return module


def actual_generation_command(bundle: Path, tag: str) -> tuple[dict, list[str]]:
    bundle = bundle.resolve()
    plan = load_json(bundle / "PLAN.json")
    arms = plan.get("arms")
    if not isinstance(arms, list) or len(arms) != 1:
        raise ValueError("autonomous ablation must contain exactly one arm")
    arm = arms[0]
    runner = load_runner(bundle, tag)
    output = Path(plan["remote_output"]) / str(arm["name"])
    command = [str(value) for value in runner.generation_command(
        plan, arm, output, Path(plan["remote_bundle"])
    )]
    return plan, command


def normalized_command(command: list[str], *, bundle: str, output: str, capture: str) -> list[str]:
    replacements = {
        bundle: "<BUNDLE>",
        output: "<OUTPUT>",
        capture: "<CAPTURE>",
    }
    normalized = []
    for value in command:
        item = value
        for source, target in replacements.items():
            item = item.replace(source, target)
        normalized.append(item)
    return normalized


def validate(bundle: Path, baseline_bundle: Path) -> dict:
    bundle = bundle.resolve()
    baseline_bundle = baseline_bundle.resolve()
    manifest = verify_manifest(bundle)
    baseline_manifest = verify_manifest(baseline_bundle)
    plan, actual = actual_generation_command(bundle, "treatment")
    baseline_plan, baseline_actual = actual_generation_command(baseline_bundle, "baseline")
    static = load_json(bundle / "COMMANDS.json")
    baseline_static = load_json(baseline_bundle / "COMMANDS.json")
    if plan.get("autonomous_artifact_contract") is not True:
        raise ValueError("treatment PLAN must explicitly set autonomous_artifact_contract=true")
    if baseline_plan.get("autonomous_artifact_contract", False):
        raise ValueError("baseline PLAN unexpectedly enables autonomous_artifact_contract")
    if actual != [str(value) for value in static["argv"]]:
        raise ValueError("COMMANDS.json does not match the frozen driver's actual generation_command")
    if baseline_actual != [str(value) for value in baseline_static["argv"]]:
        raise ValueError("baseline COMMANDS.json does not match its frozen driver's generation_command")
    if actual.count("--autonomous-artifact-contract") != 1:
        raise ValueError("treatment command must contain exactly one autonomous contract flag")
    if "--autonomous-artifact-contract" in baseline_actual:
        raise ValueError("baseline command unexpectedly contains autonomous contract flag")
    treatment_norm = normalized_command(
        [value for value in actual if value != "--autonomous-artifact-contract"],
        bundle=plan["remote_bundle"], output=plan["remote_output"], capture="127.0.0.1:8037",
    )
    baseline_norm = normalized_command(
        baseline_actual, bundle=baseline_plan["remote_bundle"],
        output=baseline_plan["remote_output"], capture="127.0.0.1:8011",
    )
    if treatment_norm != baseline_norm:
        raise ValueError("normalized actual treatment command differs from baseline beyond the flag/identity")
    return {
        "schema": "opencode-autonomous-artifact-ablation-validation-v1",
        "status": "passed",
        "inference_executed": False,
        "query_solutions_read": False,
        "bundle": str(bundle),
        "baseline_bundle": str(baseline_bundle),
        "manifest_sha256": sha256_file(bundle / "SHA256SUMS"),
        "baseline_manifest_sha256": sha256_file(baseline_bundle / "SHA256SUMS"),
        "manifest_files": len(manifest),
        "baseline_manifest_files": len(baseline_manifest),
        "driver_sha256": sha256_file(bundle / "scripts/run_rlm_vision_pair.py"),
        "baseline_driver_sha256": sha256_file(baseline_bundle / "scripts/run_rlm_vision_pair.py"),
        "actual_argv": actual,
        "baseline_actual_argv": baseline_actual,
        "actual_argv_sha256": sha256_bytes(json.dumps(actual, separators=(",", ":")).encode()),
        "baseline_actual_argv_sha256": sha256_bytes(json.dumps(baseline_actual, separators=(",", ":")).encode()),
        "normalized_actual_commands_equal": True,
        "autonomous_flag_count": actual.count("--autonomous-artifact-contract"),
    }


def write_commands(bundle: Path, command: list[str]) -> None:
    path = bundle / "COMMANDS.json"
    data = load_json(path)
    data["argv"] = command
    data["argv_sha256"] = sha256_bytes(json.dumps(command, separators=(",", ":")).encode())
    data["source_runner_sha256"] = sha256_file(bundle / "scripts/run_rlm_vision_pair.py")
    data["generated_by"] = "scripts/prepare_opencode_autonomous_artifact_ablation.py:generation_command"
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--baseline-bundle", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--write-commands", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if args.write_commands:
        plan, command = actual_generation_command(bundle, "treatment")
        if plan.get("autonomous_artifact_contract") is not True:
            raise ValueError("refusing to write commands without explicit treatment plan field")
        write_commands(bundle, command)
        rewrite_manifest(bundle)
    result = validate(bundle, args.baseline_bundle.resolve())
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps({key: result[key] for key in (
        "status", "bundle", "manifest_sha256", "actual_argv_sha256",
        "baseline_actual_argv_sha256", "normalized_actual_commands_equal",
    )}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
