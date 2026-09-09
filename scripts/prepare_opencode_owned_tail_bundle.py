"""Freeze the owned tail runtime without changing the solver implementation.

Only the explicitly listed lifecycle modules may replace source-bundle files.
The old plan and command receipts are preserved under source_provenance/.
This utility neither contacts a GPU nor launches any process.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.run_rlm_mixed_helper_gpu_smoke import verify_sha256sums


LIFECYCLE_MODULES = (
    "opencode_owned_tail_runtime.py",
    "opencode_tail_public_inputs.py",
    "validate_arc_image_admission.py",
    "run_opencode_owned_tail.py",
    "run_opencode_owned_server.py",
    "smoke_opencode_owned_tail_transport.py",
    "opencode_shared_server_supervisor.py",
    "opencode_shared_slots.py",
    "opencode_captured_task.py",
    "capture_openai_http_traffic.py",
    "opencode_tail_backfill.py",
    "opencode_tail_task_checkpoints.py",
    "opencode_early_answer_worker.py",
    "run_rlm_mixed_helper_gpu_smoke.py",
)


def prepare(*, source, destination, code_root, metadata, tail_plan, generation_plans, server_spec,
            canary_server_spec=None):
    source, destination, code_root = Path(source), Path(destination), Path(code_root)
    verified = verify_sha256sums(source)
    if destination.exists():
        raise ValueError("refusing to overwrite an existing runtime bundle")
    payloads = {}
    for entry in verified["entries"]:
        name = entry["path"]
        target_name = f"source_provenance/{name}" if name in {"PLAN.json", "COMMANDS.json"} else name
        payloads[target_name] = (source / name).read_bytes()
    payloads["source_provenance/SOURCE_SHA256SUMS.txt"] = (source / "SHA256SUMS").read_bytes()
    changes = []
    for name in LIFECYCLE_MODULES:
        relative = f"scripts/{name}"
        path = code_root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing lifecycle module: {relative}")
        raw = path.read_bytes()
        before = payloads.get(relative)
        if before != raw:
            changes.append(
                {
                    "path": relative,
                    "before_sha256": hashlib.sha256(before).hexdigest() if before is not None else None,
                    "after_sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        payloads[relative] = raw
    for name, value in (
        ("PLAN.json", metadata),
        ("TAIL_PLAN.json", tail_plan),
        ("GENERATION_PLANS.json", generation_plans),
        ("SERVER_SPEC.json", server_spec),
    ):
        payloads[name] = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    if canary_server_spec is not None:
        if canary_server_spec.get("container_name") == server_spec.get("container_name"):
            raise ValueError("canary must have a separate owned container name")
        payloads["CANARY_SERVER_SPEC.json"] = (
            json.dumps(canary_server_spec, sort_keys=True, indent=2) + "\n"
        ).encode()
    receipt = {
        "schema": "opencode-owned-tail-bundle-provenance-v1",
        "status": "prepared_not_dispatched",
        "source_manifest_sha256": verified["sha256"],
        "source_bundle": str(source.resolve()),
        "lifecycle_changes": changes,
        "solver_source_modified": False,
        "gpu_action": False,
        "limitations": [
            "Shared resource scheduling changes runtime conditions; not an isolated timing comparison.",
            "A real owned-server transport canary is still required before an ARC throughput trial.",
        ],
    }
    payloads["OWNED_TAIL_BUNDLE_PROVENANCE.json"] = (json.dumps(receipt, indent=2) + "\n").encode()
    destination.mkdir(parents=True)
    for name, raw in payloads.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = "".join(f"{hashlib.sha256(raw).hexdigest()}  {name}\n" for name, raw in sorted(payloads.items()))
    (destination / "SHA256SUMS").write_text(manifest)
    final = verify_sha256sums(destination)
    return {**receipt, "manifest_sha256": final["sha256"], "file_count": final["entry_count"]}
