#!/usr/bin/env python3
"""Prepare the one-off original-run predecessor revision without inference.

The existing original random15 bundle is immutable.  This utility copies it
to a new 8T bundle, changes only the queue predecessor, the remote bundle
identity, and explicit scheduling metadata, then rebuilds the content
manifest.  It never contacts the GH host, starts a process, or changes the
existing prepared bundle.

Use ``--write`` to create the local revision.  Without it the script only
validates the source binding and prints the intended paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any


RUN_ID = "opencode_original_current_source_random15_20260909"
SOURCE_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_original_current_source_random15_20260909_prepared"
)
REVISION_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_original_current_source_random15_20260909_schedule_revision_early"
)
REMOTE_BUNDLE = (
    "/lambda/nfs/east-3/arc2026-drm/bundles/"
    "opencode_original_current_source_random15_20260909_schedule_revision_early"
)
EARLY_PREDECESSOR = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1"
)
OLD_PREDECESSOR = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "opencode_single_call_teacher_coders_random15_20260909_importfix2"
)
OLD_REMOTE_BUNDLE = (
    "/lambda/nfs/east-3/arc2026-drm/bundles/"
    "opencode_original_current_source_random15_20260909"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _manifest_entries(path: Path) -> list[str]:
    entries: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {line!r}")
        entries.append(fields[1].lstrip("*"))
    return entries


def _rewrite_commands(value: Any, old_bundle: str, new_bundle: str) -> Any:
    if isinstance(value, str):
        return value.replace(old_bundle, new_bundle)
    if isinstance(value, list):
        return [_rewrite_commands(item, old_bundle, new_bundle) for item in value]
    if isinstance(value, dict):
        return {
            key: _rewrite_commands(item, old_bundle, new_bundle)
            for key, item in value.items()
        }
    return value


def _rebuild_manifest(bundle: Path, entries: list[str]) -> str:
    lines: list[str] = []
    for name in entries:
        if name == "SHA256SUMS":
            continue
        path = bundle / name
        if not path.is_file():
            raise FileNotFoundError(f"Manifest entry is missing from copied bundle: {name}")
        lines.append(f"{digest(path)}  {name}")
    manifest = "\n".join(lines) + "\n"
    (bundle / "SHA256SUMS").write_text(manifest, encoding="utf-8")
    return digest(bundle / "SHA256SUMS")


def prepare(*, source_root: Path, revision_root: Path, write: bool) -> dict[str, Any]:
    source_bundle = source_root / "bundle"
    source_plan_path = source_bundle / "PLAN.json"
    source_commands_path = source_bundle / "COMMANDS.json"
    source_manifest_path = source_bundle / "SHA256SUMS"
    for path in (source_plan_path, source_commands_path, source_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    source_plan = _load_json(source_plan_path)
    if source_plan.get("run_id") != RUN_ID:
        raise ValueError("source run_id does not match the frozen original run")
    if source_plan.get("predecessor") != OLD_PREDECESSOR:
        raise ValueError("source predecessor is not the expected single-call waiter")
    if source_plan.get("remote_bundle") != OLD_REMOTE_BUNDLE:
        raise ValueError("source remote_bundle is not the expected original path")
    entries = _manifest_entries(source_manifest_path)
    source_plan_sha = digest(source_plan_path)
    source_manifest_sha = digest(source_manifest_path)
    source_commands_sha = digest(source_commands_path)

    if not write:
        return {
            "status": "validated_no_write",
            "source_root": str(source_root),
            "revision_root": str(revision_root),
            "source_plan_sha256": source_plan_sha,
            "source_manifest_sha256": source_manifest_sha,
            "source_commands_sha256": source_commands_sha,
            "old_predecessor": OLD_PREDECESSOR,
            "new_predecessor": EARLY_PREDECESSOR,
            "new_remote_bundle": REMOTE_BUNDLE,
        }

    if revision_root.exists():
        raise FileExistsError(
            f"Refusing to replace existing scheduling revision: {revision_root}"
        )
    revision_root.mkdir(parents=True)
    revision_bundle = revision_root / "bundle"
    shutil.copytree(source_bundle, revision_bundle, symlinks=True)

    plan = json.loads(json.dumps(source_plan))
    plan["predecessor"] = EARLY_PREDECESSOR
    plan["remote_bundle"] = REMOTE_BUNDLE
    plan["dispatch_status"] = "schedule_revision_early_prepared_not_yet_dispatched"
    plan["scheduling_revision"] = {
        "schema": "arc2-pre-inference-schedule-revision-v1",
        "revision_id": "predecessor-early-hypothesis",
        "pre_inference_only": True,
        "same_run_id": True,
        "source_plan_sha256": source_plan_sha,
        "source_manifest_sha256": source_manifest_sha,
        "old_predecessor": OLD_PREDECESSOR,
        "new_predecessor": EARLY_PREDECESSOR,
        "old_remote_bundle": OLD_REMOTE_BUNDLE,
        "new_remote_bundle": REMOTE_BUNDLE,
        "changed_plan_fields": [
            "predecessor",
            "remote_bundle",
            "dispatch_status",
            "scheduling_revision",
        ],
    }
    _write_json(revision_bundle / "PLAN.json", plan)

    commands = _load_json(revision_bundle / "COMMANDS.json")
    commands = _rewrite_commands(commands, OLD_REMOTE_BUNDLE, REMOTE_BUNDLE)
    _write_json(revision_bundle / "COMMANDS.json", commands)
    revision_manifest_sha = _rebuild_manifest(revision_bundle, entries)
    revision_plan_sha = digest(revision_bundle / "PLAN.json")
    revision_commands_sha = digest(revision_bundle / "COMMANDS.json")

    # The queue card reads this receipt without treating it as a dispatch.
    # The intervention script replaces the local queue receipt only after its
    # remote archive/identity gates have passed.
    receipt = {
        "schema": "arc2-pre-inference-schedule-revision-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "revision_id": "predecessor-early-hypothesis",
        "pre_inference_only": True,
        "source_root": str(source_root),
        "revision_root": str(revision_root),
        "source_bundle": str(source_bundle),
        "revision_bundle": str(revision_bundle),
        "source_plan_sha256": source_plan_sha,
        "revision_plan_sha256": revision_plan_sha,
        "source_manifest_sha256": source_manifest_sha,
        "revision_manifest_sha256": revision_manifest_sha,
        "source_commands_sha256": source_commands_sha,
        "revision_commands_sha256": revision_commands_sha,
        "old_predecessor": OLD_PREDECESSOR,
        "new_predecessor": EARLY_PREDECESSOR,
        "old_remote_bundle": OLD_REMOTE_BUNDLE,
        "new_remote_bundle": REMOTE_BUNDLE,
        "remote_output": plan["remote_output"],
        "solver_settings_unchanged": True,
        "remote_mutation_performed": False,
        "created_unix": time.time(),
    }
    _write_json(revision_root / "SCHEDULING_REVISION_RECEIPT.json", receipt)
    _write_json(revision_root / "QUEUE_ASSIGNMENT.json", {
        "schema": "arc2-pre-inference-schedule-revision-v1",
        "state": "prepared_no_dispatch",
        "run_id": RUN_ID,
        "revision_id": receipt["revision_id"],
        "local_gate": plan.get("local_dispatch_gate"),
        "remote_predecessor": EARLY_PREDECESSOR,
        "remote_bundle": REMOTE_BUNDLE,
        "remote_output": plan["remote_output"],
        "plan_sha256": revision_plan_sha,
        "manifest_sha256": revision_manifest_sha,
        "old_plan_sha256": source_plan_sha,
        "old_manifest_sha256": source_manifest_sha,
        "model_port": plan.get("model_port"),
        "capture_port": plan.get("capture_port"),
        "ports_verified_free_before_dispatch": False,
        "remote_mutation_performed": False,
    })
    _write_json(revision_root / "GATE_STATUS.json", {
        "schema": "arc2-pre-inference-schedule-revision-v1",
        "state": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "revision_id": receipt["revision_id"],
        "plan_sha256": revision_plan_sha,
        "remote_model_started": False,
        "remote_mutation_performed": False,
        "observed_unix": time.time(),
    })
    return {
        **receipt,
        "status": "prepared_not_dispatched",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--revision-root", type=Path, default=REVISION_ROOT)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Create the local revision bundle; still performs no remote action.",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(
        source_root=args.source_root,
        revision_root=args.revision_root,
        write=args.write,
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
