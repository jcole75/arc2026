#!/usr/bin/env python3
"""Prepare the authoritative public-eval single-call importfix2 bundle.

The source is intentionally the frozen metadata_v2 public-eval bundle.  The
same-name non-metadata_v2 preparation is rejected to prevent provenance drift.
This utility is prepare-only: no queue, remote, GPU, inference, or scoring
action is performed.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from typing import Any

RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_ROOT = RUNS / "opencode_single_call_teacher_coders_random15_20260909_metadata_v2"
TARGET_ROOT = RUNS / "opencode_single_call_teacher_coders_random15_20260909_importfix2"
RUN_ID = "opencode_single_call_teacher_coders_random15_20260909_importfix2"
PREDECESSOR = "/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1"
IMPORT_PATH = "scripts/eval_opencode_precommit_reconcile_arc2.py"
OLD_IMPORT = (
    "from arc_rlm_support import CONFIG_NAME, RLM_PROMPT, "
    "RLM_STATE_PROMPT, external_context_readme"
)
NEW_IMPORT = (
    "from arc_rlm_support import CONFIG_NAME, RLM_PROMPT, "
    "external_context_readme"
)
OLD_LEDGER = (
    "if rlm_state_ledger:\n"
    "            RLM_PROMPT += '\\n\\n' + RLM_STATE_PROMPT"
)
NEW_LEDGER = (
    "if rlm_state_ledger:\n"
    "            from arc_rlm_support import RLM_STATE_PROMPT\n"
    "            RLM_PROMPT += '\\n\\n' + RLM_STATE_PROMPT"
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    return sha(path.read_bytes())


def canonical(value: Any) -> str:
    return sha(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_manifest(bundle: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or name in entries:
            raise ValueError(f"unsafe or duplicate manifest entry: {name}")
        path = (bundle / rel).resolve()
        if not path.is_relative_to(bundle.resolve()) or not path.is_file():
            raise ValueError(f"manifest path missing or escapes bundle: {name}")
        if file_sha(path) != digest:
            raise ValueError(f"manifest mismatch: {name}")
        entries[name] = digest
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS" or "__pycache__" in path.parts:
            continue
        rows.append(f"{file_sha(path)}  {path.relative_to(bundle).as_posix()}")
    content = "\n".join(rows) + "\n"
    (bundle / "SHA256SUMS").write_text(content, encoding="utf-8")
    return sha(content.encode())


def source_snapshot(bundle: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for root in (bundle / "scripts", bundle / "src"):
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            files[path.relative_to(bundle).as_posix()] = file_sha(path)
    return {"count": len(files), "files": files, "sha256": canonical(files)}


def patch_evaluator(bundle: Path) -> dict[str, str]:
    path = bundle / IMPORT_PATH
    before = path.read_text(encoding="utf-8")
    if before.count(OLD_IMPORT) != 1 or before.count(OLD_LEDGER) != 1:
        raise ValueError("authoritative evaluator does not have the expected unfixed import")
    after = before.replace(OLD_IMPORT, NEW_IMPORT, 1).replace(OLD_LEDGER, NEW_LEDGER, 1)
    compile(after, str(path), "exec")
    path.write_text(after, encoding="utf-8")
    return {"before": sha(before.encode()), "after": file_sha(path)}


def validate_public_binding(plan_path: Path, challenge_path: Path) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as observer
    plan, challenges, task_ids, binding = observer.validate_public_binding(
        plan_path, challenge_path, run_id=RUN_ID
    )
    return {
        "public_eval": plan["public_eval"],
        "query_labels_deployed": plan["query_labels_deployed"],
        "query_outputs_available": plan["query_outputs_available"],
        "query_solution_file_read": plan["query_solution_file_read"],
        "task_count": len(task_ids),
        "query_count": binding["query_count"],
        "challenge_sha256": binding["challenge_sha256"],
    }


def main() -> None:
    if SOURCE_ROOT.name != "opencode_single_call_teacher_coders_random15_20260909_metadata_v2":
        raise AssertionError("source family guard failed")
    if not SOURCE_ROOT.is_dir() or not (SOURCE_ROOT / "bundle").is_dir():
        raise FileNotFoundError(SOURCE_ROOT)
    if TARGET_ROOT.exists():
        raise FileExistsError(f"refusing to overwrite {TARGET_ROOT}")

    source_plan = read_json(SOURCE_ROOT / "bundle/PLAN.json")
    if source_plan.get("public_eval") is not True:
        raise ValueError("authoritative source must have public_eval=true")
    if source_plan.get("query_labels_deployed") is not False:
        raise ValueError("authoritative source must keep query labels unavailable")
    if source_plan.get("query_outputs_available") is not False:
        raise ValueError("authoritative source must keep query outputs unavailable")
    if source_plan.get("query_solution_file_read") is not False:
        raise ValueError("authoritative source must not read query solutions")
    source_entries = verify_manifest(SOURCE_ROOT / "bundle")
    source_manifest_sha = file_sha(SOURCE_ROOT / "bundle/SHA256SUMS")
    prepared_utc = datetime.now(timezone.utc).isoformat()

    TARGET_ROOT.mkdir(parents=True)
    bundle = TARGET_ROOT / "bundle"
    shutil.copytree(
        SOURCE_ROOT / "bundle",
        bundle,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    copied_entries = verify_manifest(bundle)
    if set(copied_entries) != set(source_entries):
        raise AssertionError("copied bundle membership differs from authoritative source")

    source_info = patch_evaluator(bundle)
    plan = read_json(bundle / "PLAN.json")
    original_run_id = plan.get("run_id")
    if original_run_id != "opencode_single_call_teacher_coders_random15_20260909":
        raise ValueError(f"unexpected source run_id: {original_run_id!r}")

    plan["run_id"] = RUN_ID
    plan["output"] = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
    predecessor = plan.get("predecessor")
    if not isinstance(predecessor, dict):
        raise ValueError("single-call predecessor schema changed")
    predecessor["path"] = PREDECESSOR
    predecessor["summary_path"] = f"{PREDECESSOR}/COMPLETED"
    plan["import_fix_revision"] = "importfix2"
    plan["import_fix"] = {
        "source_family": SOURCE_ROOT.name,
        "scope": "lazy import of RLM_STATE_PROMPT only when rlm_state_ledger is enabled",
        "source_file": IMPORT_PATH,
        "source_before_sha256": source_info["before"],
        "source_after_sha256": source_info["after"],
        "generation_settings_changed": False,
        "public_eval_binding_preserved": True,
        "query_labels_read": False,
        "remote_action": False,
        "gpu_action": False,
    }
    snap = source_snapshot(bundle)
    plan["source_snapshot"] = snap
    plan["source_snapshot_sha256"] = snap["sha256"]
    stages = plan.get("stages")
    if not isinstance(stages, dict):
        raise ValueError("single-call stages schema changed")
    for stage in stages.values():
        if isinstance(stage, dict) and isinstance(stage.get("container_name"), str):
            stage["container_name"] += "-i2"
    write_json(bundle / "PLAN.json", plan)

    # Verify public binding against the actual corrected plan and copied panel
    # before writing the final receipts.
    binding = validate_public_binding(bundle / "PLAN.json", bundle / "challenges.json")

    manifest_sha = rewrite_manifest(bundle)
    final_entries = verify_manifest(bundle)
    receipt = {
        "schema": "opencode-importfix2-public-single-call-preparation-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "source_root": str(SOURCE_ROOT),
        "target_root": str(TARGET_ROOT),
        "source_family": SOURCE_ROOT.name,
        "source_manifest_sha256": source_manifest_sha,
        "source_manifest_file_count": len(source_entries),
        "new_bundle_manifest_sha256": manifest_sha,
        "new_bundle_manifest_file_count": len(final_entries),
        "plan_sha256": file_sha(bundle / "PLAN.json"),
        "source_file": IMPORT_PATH,
        "source_before_sha256": source_info["before"],
        "source_after_sha256": source_info["after"],
        "predecessor": PREDECESSOR,
        "public_binding": binding,
        "generation_settings_changed": False,
        "query_labels_read": False,
        "query_outputs_read": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
        "supersedes_incorrect_clone": str(
            RUNS / "opencode_single_call_teacher_coders_random15_20260909_importfix1"
        ),
    }
    write_json(TARGET_ROOT / "IMPORT_FIX_RECEIPT.json", receipt)
    write_json(TARGET_ROOT / "IMPORT_FIX_CHAIN.json", {
        "schema": "opencode-importfix2-public-single-call-chain-v1",
        "status": "prepared_not_dispatched",
        "source_family": SOURCE_ROOT.name,
        "predecessor": PREDECESSOR,
        "run_id": RUN_ID,
        "supersedes_incorrect_clone": str(
            RUNS / "opencode_single_call_teacher_coders_random15_20260909_importfix1"
        ),
        "generation_settings_preserved": True,
        "query_outputs_read": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
    })
    (TARGET_ROOT / "PREPARATION_NOTES.md").write_text(
        "Prepared from the authoritative metadata_v2 public-eval bundle.\n"
        "Only the evaluator's RLM_STATE_PROMPT import was made lazy.\n"
        "The public_eval=true binding and query-label isolation were validated before receipt.\n"
        "This root is not queued or dispatched; parent agent must retire the incorrect importfix1 clone.\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "prepared_not_dispatched",
        "target_root": str(TARGET_ROOT),
        "plan_sha256": file_sha(bundle / "PLAN.json"),
        "manifest_sha256": file_sha(bundle / "SHA256SUMS"),
        "public_binding": binding,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
