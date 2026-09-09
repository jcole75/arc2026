#!/usr/bin/env python3
"""Prepare importfix1 clones for the paused early/single-call queue.

This is prepare-only. It copies known frozen bundles, applies the narrowly
scoped lazy RLM_STATE_PROMPT import fix, rewrites operational identities and
predecessor paths, and regenerates source/bundle hashes. It never queues,
launches, contacts a remote host, starts a model, or reads query solutions.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import Any

RUNS = Path("/media/jcole75/8T/arc2026-runs")
REMOTE_RUNS = "/lambda/nfs/east-3/arc2026-drm/runs"
REMOTE_BUNDLES = "/lambda/nfs/east-3/arc2026-drm/bundles"

EARLY_CONTROL_OLD = "opencode_rlm_27b_early_hypothesis_control_random15_20260909"
EARLY_TREATMENT_OLD = "opencode_rlm_27b_early_hypothesis_random15_20260909"
SINGLE_OLD = "opencode_single_call_teacher_coders_random15_20260909"
NATIVE_OLD_TREATMENT = "opencode_rlm_27b_native_continue_random15_20260909"

EARLY_CONTROL = EARLY_CONTROL_OLD + "_importfix1"
EARLY_TREATMENT = EARLY_TREATMENT_OLD + "_importfix1"
SINGLE = SINGLE_OLD + "_importfix1"
NATIVE_CONTROL = "opencode_rlm_27b_native_continue_control_random15_20260909_importfix1"
NATIVE_TREATMENT = "opencode_rlm_27b_native_continue_random15_20260909_importfix1"

EARLY_CONTROL_ROOT = RUNS / EARLY_CONTROL
EARLY_TREATMENT_ROOT = RUNS / EARLY_TREATMENT
SINGLE_ROOT = RUNS / SINGLE

EARLY_CONTROL_OLD_ROOT = RUNS / EARLY_CONTROL_OLD
EARLY_TREATMENT_OLD_ROOT = RUNS / EARLY_TREATMENT_OLD
# The single-call public-eval queue is bound to the authoritative metadata_v2
# bundle.  The ordinary same-name root is an older/non-public preparation and
# must never be used as the source for another clone.
SINGLE_SOURCE_ROOT = RUNS / (SINGLE_OLD + "_metadata_v2")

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


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical(value: Any) -> str:
    return sha_bytes(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_manifest(bundle: Path) -> dict[str, str]:
    manifest = bundle / "SHA256SUMS"
    entries: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or name in entries:
            raise ValueError(f"unsafe/duplicate manifest entry: {name}")
        path = (bundle / rel).resolve()
        if not path.is_relative_to(bundle.resolve()) or not path.is_file():
            raise ValueError(f"manifest path missing/escaping bundle: {name}")
        observed = sha_file(path)
        if observed != digest:
            raise ValueError(f"manifest mismatch {name}: {observed} != {digest}")
        entries[name] = digest
    return entries


def rewrite_manifest(bundle: Path) -> str:
    rows = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS" or "__pycache__" in path.parts:
            continue
        rows.append(f"{sha_file(path)}  {path.relative_to(bundle).as_posix()}")
    content = "\n".join(rows) + "\n"
    (bundle / "SHA256SUMS").write_text(content, encoding="utf-8")
    return sha_bytes(content.encode())


def source_snapshot(bundle: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for root in (bundle / "scripts", bundle / "src"):
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            files[path.relative_to(bundle).as_posix()] = sha_file(path)
    return {"count": len(files), "files": files, "sha256": canonical(files)}


def patch_eval(bundle: Path) -> dict[str, str]:
    path = bundle / IMPORT_PATH
    original = path.read_text(encoding="utf-8")
    if original.count(OLD_IMPORT) != 1:
        raise ValueError(f"expected one old import in {path}")
    if original.count(OLD_LEDGER) != 1:
        raise ValueError(f"expected one ledger block in {path}")
    patched = original.replace(OLD_IMPORT, NEW_IMPORT, 1).replace(OLD_LEDGER, NEW_LEDGER, 1)
    compile(patched, str(path), "exec")
    path.write_text(patched, encoding="utf-8")
    return {"before": sha_bytes(original.encode()), "after": sha_file(path)}


def set_predecessor(plan: dict[str, Any], predecessor: str) -> None:
    completed = f"{predecessor}/COMPLETED"
    plan["predecessor"] = predecessor
    plan["predecessor_summary_path"] = completed
    contract = plan.get("predecessor_contract")
    if isinstance(contract, dict):
        contract["path"] = predecessor
        contract["summary_path"] = completed


def update_early_plan(
    plan: dict[str, Any],
    *,
    role: str,
    run_id: str,
    pair_id: str,
    root: Path,
    predecessor: str,
    container: str,
    source_info: dict[str, str],
    prepared_utc: str,
) -> None:
    plan["run_id"] = run_id
    plan["experiment"] = run_id
    plan["matched_pair_id"] = pair_id
    plan["matched_control_run_id"] = EARLY_CONTROL
    plan["matched_treatment_run_id"] = EARLY_TREATMENT
    # Preserve the runner's existing pair-role schema.  The preparation
    # receipt uses the more descriptive early_control/early_treatment labels,
    # but PLAN/COMMANDS consumers expect control/treatment here.
    plan["matched_pair_role"] = "control" if role == "early_control" else "treatment"
    plan["container"] = container
    set_predecessor(plan, predecessor)
    plan["prepared_artifact_root"] = str(root)
    plan["remote_bundle"] = f"{REMOTE_BUNDLES}/{run_id}"
    plan["remote_output"] = f"{REMOTE_RUNS}/{run_id}"
    plan["dispatch_status"] = "prepared_not_dispatched"
    plan["status_at_freeze"] = "prepared_not_dispatched"
    plan["import_fix_revision"] = "importfix1"
    plan["import_fix"] = {
        "scope": "lazy import of RLM_STATE_PROMPT only when rlm_state_ledger is enabled",
        "source_file": IMPORT_PATH,
        "source_before_sha256": source_info["before"],
        "source_after_sha256": source_info["after"],
        "generation_settings_changed": False,
        "query_labels_read": False,
        "remote_action": False,
        "gpu_action": False,
    }
    snap = source_snapshot(root / "bundle")
    plan["source_snapshot"] = snap
    plan["source_snapshot_sha256"] = snap["sha256"]
    overrides = plan.get("source_overrides")
    if isinstance(overrides, dict):
        overrides["source_snapshot_sha256"] = snap["sha256"]
        patched = overrides.get("patched_files")
        if isinstance(patched, dict) and IMPORT_PATH in patched:
            patched[IMPORT_PATH]["patched_sha256"] = source_info["after"]
            changes = patched[IMPORT_PATH].setdefault("changes", [])
            if "importfix1 lazy RLM_STATE_PROMPT import" not in changes:
                changes.append("importfix1 lazy RLM_STATE_PROMPT import")


def rewrite_argv(argv: list[str], replacements: dict[str, str]) -> list[str]:
    out: list[str] = []
    for value in argv:
        text = value
        for old, new in replacements.items():
            text = text.replace(old, new)
        out.append(text)
    return out


def update_early_commands(
    bundle: Path,
    *,
    old_run: str,
    new_run: str,
    old_pair: str,
    new_pair: str,
    old_predecessor: str,
    new_predecessor: str,
    role: str,
) -> dict[str, Any]:
    path = bundle / "COMMANDS.json"
    commands = load_json(path)
    replacements = {
        old_run: new_run,
        old_pair: new_pair,
        old_predecessor: new_predecessor,
    }
    commands["argv"] = rewrite_argv(commands["argv"], replacements)
    receipt = commands.get("parser_receipt")
    if isinstance(receipt, dict):
        receipt["argv"] = rewrite_argv(receipt["argv"], replacements)
    commands["run_id"] = new_run
    commands["matched_pair_id"] = new_pair
    commands["matched_pair_role"] = role
    commands["predecessor"] = new_predecessor
    commands["generated_by"] = "scripts/prepare_opencode_importfix1_followons_20260909.py"
    digest = canonical(commands["argv"])
    commands["argv_sha256"] = digest
    if isinstance(receipt, dict):
        receipt["argv_sha256"] = canonical(receipt["argv"])
    write_json(path, commands)
    return commands


def update_single_plan(plan: dict[str, Any], *, root: Path, predecessor: str,
                       source_info: dict[str, str]) -> None:
    plan["run_id"] = SINGLE
    plan["output"] = f"{REMOTE_RUNS}/{SINGLE}"
    pred = plan.get("predecessor")
    if not isinstance(pred, dict):
        raise ValueError("single-call predecessor schema changed")
    pred["path"] = predecessor
    pred["summary_path"] = f"{predecessor}/COMPLETED"
    plan["import_fix_revision"] = "importfix1"
    plan["import_fix"] = {
        "scope": "lazy import of RLM_STATE_PROMPT only when rlm_state_ledger is enabled",
        "source_file": IMPORT_PATH,
        "source_before_sha256": source_info["before"],
        "source_after_sha256": source_info["after"],
        "generation_settings_changed": False,
        "query_labels_read": False,
        "remote_action": False,
        "gpu_action": False,
    }
    # The single-call plan historically omitted a source snapshot. Add one so
    # the changed evaluator is bound by content rather than only the bundle sum.
    plan["source_snapshot"] = source_snapshot(root / "bundle")
    plan["source_snapshot_sha256"] = plan["source_snapshot"]["sha256"]
    stages = plan.get("stages")
    if not isinstance(stages, dict):
        raise ValueError("single-call stages schema changed")
    for stage in stages.values():
        if isinstance(stage, dict) and isinstance(stage.get("container_name"), str):
            stage["container_name"] += "-i1"


def update_single_scripts(plan: dict[str, Any]) -> None:
    # Keep stage server arguments and all model/generation settings unchanged.
    script_hash = plan.get("script_sha256")
    if isinstance(script_hash, dict):
        plan["script_sha256"] = dict(script_hash)


def receipt(root: Path, old_root: Path, run_id: str, role: str,
            source_info: dict[str, str], old_manifest_sha: str,
            predecessor: str, prepared_utc: str) -> dict[str, Any]:
    bundle = root / "bundle"
    return {
        "schema": "opencode-importfix1-preparation-v1",
        "status": "prepared_not_dispatched",
        "run_id": run_id,
        "role": role,
        "prepared_utc": prepared_utc,
        "old_source_root": str(old_root),
        "new_source_root": str(root),
        "source_file": IMPORT_PATH,
        "source_before_sha256": source_info["before"],
        "source_after_sha256": source_info["after"],
        "old_bundle_manifest_sha256": old_manifest_sha,
        # The copied manifest is deliberately stale while this record is
        # being assembled; the final manifest is written after both matched
        # plans receive their cross-command hashes.  Bind those final values
        # in main() below.
        "new_bundle_manifest_sha256": None,
        "new_bundle_manifest_file_count": None,
        "plan_sha256": sha_file(bundle / "PLAN.json"),
        "command_sha256": sha_file(bundle / "COMMANDS.json") if (bundle / "COMMANDS.json").exists() else None,
        "source_snapshot_sha256": source_snapshot(bundle)["sha256"],
        "predecessor": predecessor,
        "generation_settings_changed": False,
        "query_labels_read": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
    }


def chain() -> dict[str, Any]:
    return {
        "schema": "opencode-importfix1-followon-chain-v1",
        "status": "prepared_not_dispatched",
        "reference_native_prepared_root": str(
            RUNS / "opencode_rlm_27b_native_continue_random15_20260909_importfix1_prepared"
        ),
        "runs": [
            {
                "run_id": NATIVE_CONTROL,
                "role": "native_control",
                "root": str(RUNS / "opencode_rlm_27b_native_continue_control_random15_20260909_importfix1_prepared"),
                "predecessor": "/lambda/nfs/east-3/arc2026-drm/runs/opencode_owned_tail_transport_canary_after_autonomous_20260908",
            },
            {
                "run_id": NATIVE_TREATMENT,
                "role": "native_treatment",
                "root": str(RUNS / "opencode_rlm_27b_native_continue_random15_20260909_importfix1_prepared"),
                "predecessor": f"{REMOTE_RUNS}/{NATIVE_CONTROL}",
            },
            {
                "run_id": EARLY_CONTROL,
                "role": "early_control",
                "root": str(EARLY_CONTROL_ROOT),
                "predecessor": f"{REMOTE_RUNS}/{NATIVE_TREATMENT}",
            },
            {
                "run_id": EARLY_TREATMENT,
                "role": "early_treatment",
                "root": str(EARLY_TREATMENT_ROOT),
                "predecessor": f"{REMOTE_RUNS}/{EARLY_CONTROL}",
            },
            {
                "run_id": SINGLE,
                "role": "single_call_teacher_coders",
                "root": str(SINGLE_ROOT),
                "predecessor": f"{REMOTE_RUNS}/{EARLY_TREATMENT}",
            },
        ],
        "all_generation_settings_preserved": True,
        "query_outputs_read": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
    }


def clone_bundle(old_root: Path, new_root: Path) -> tuple[Path, str]:
    if new_root.exists():
        raise FileExistsError(f"refusing to overwrite {new_root}")
    old_bundle = old_root / "bundle"
    if not old_bundle.is_dir():
        raise FileNotFoundError(old_bundle)
    old_entries = verify_manifest(old_bundle)
    old_manifest_sha = sha_file(old_bundle / "SHA256SUMS")
    new_root.mkdir(parents=True)
    new_bundle = new_root / "bundle"
    shutil.copytree(old_bundle, new_bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Copying a verified bundle should preserve membership before the deliberate
    # evaluator patch.
    copied_entries = {line.split(maxsplit=1)[1] for line in (new_bundle / "SHA256SUMS").read_text().splitlines() if line.strip()}
    if set(copied_entries) != set(old_entries):
        raise AssertionError("copied bundle membership changed")
    return new_bundle, old_manifest_sha


def main() -> None:
    old_roots = [EARLY_CONTROL_OLD_ROOT, EARLY_TREATMENT_OLD_ROOT, SINGLE_SOURCE_ROOT]
    new_roots = [EARLY_CONTROL_ROOT, EARLY_TREATMENT_ROOT, SINGLE_ROOT]
    for root in old_roots:
        if not (root / "bundle").is_dir():
            raise FileNotFoundError(root)
    authoritative_plan = load_json(SINGLE_SOURCE_ROOT / "bundle/PLAN.json")
    if SINGLE_SOURCE_ROOT.name != SINGLE_OLD + "_metadata_v2":
        raise AssertionError("single-call source root must be the frozen metadata_v2 bundle")
    if authoritative_plan.get("public_eval") is not True:
        raise ValueError("single-call source must explicitly declare public_eval=true")
    for root in new_roots:
        if root.exists():
            raise FileExistsError(f"destination already exists: {root}")
    prepared_utc = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []

    specs = [
        (EARLY_CONTROL_OLD_ROOT, EARLY_CONTROL_ROOT, "early_control", EARLY_CONTROL,
         EARLY_TREATMENT, f"{REMOTE_RUNS}/{NATIVE_TREATMENT}",
         "arc-rlm-27b-early-hypothesis-control-random15-20260909-i1"),
        (EARLY_TREATMENT_OLD_ROOT, EARLY_TREATMENT_ROOT, "early_treatment", EARLY_TREATMENT,
         EARLY_TREATMENT, f"{REMOTE_RUNS}/{EARLY_CONTROL}",
         "arc-rlm-27b-early-hypothesis-treatment-random15-20260909-i1"),
    ]
    for old_root, new_root, role, run_id, pair_id, predecessor, container in specs:
        bundle, old_manifest_sha = clone_bundle(old_root, new_root)
        source_info = patch_eval(bundle)
        plan = load_json(bundle / "PLAN.json")
        update_early_plan(
            plan, role=role, run_id=run_id, pair_id=pair_id, root=new_root,
            predecessor=predecessor, container=container,
            source_info=source_info, prepared_utc=prepared_utc,
        )
        old_run = EARLY_CONTROL_OLD if role == "early_control" else EARLY_TREATMENT_OLD
        old_pair = EARLY_TREATMENT_OLD if role == "early_control" else EARLY_TREATMENT_OLD
        old_pred = (
            NATIVE_OLD_TREATMENT if role == "early_control" else EARLY_CONTROL_OLD
        )
        commands = update_early_commands(
            bundle, old_run=old_run, new_run=run_id,
            old_pair=old_pair, new_pair=EARLY_TREATMENT,
            old_predecessor=old_pred, new_predecessor=predecessor,
            role="control" if role == "early_control" else "treatment",
        )
        plan["generator_argv_sha256"] = canonical(commands["argv"])
        plan["preflight_runner_sha256"] = sha_file(bundle / "scripts/run_rlm_vision_pair.py")
        plan["dispatch_copy_runtime_runner_sha256"] = plan["preflight_runner_sha256"]
        plan["source_snapshot"] = source_snapshot(bundle)
        plan["source_snapshot_sha256"] = plan["source_snapshot"]["sha256"]
        if isinstance(plan.get("source_overrides"), dict):
            plan["source_overrides"]["source_snapshot_sha256"] = plan["source_snapshot"]["sha256"]
        write_json(bundle / "PLAN.json", plan)
        records.append(receipt(new_root, old_root, run_id, role, source_info,
                               old_manifest_sha, predecessor, prepared_utc))

    bundle, old_manifest_sha = clone_bundle(SINGLE_SOURCE_ROOT, SINGLE_ROOT)
    source_info = patch_eval(bundle)
    plan = load_json(bundle / "PLAN.json")
    update_single_plan(
        plan, root=SINGLE_ROOT, predecessor=f"{REMOTE_RUNS}/{EARLY_TREATMENT}",
        source_info=source_info,
    )
    update_single_scripts(plan)
    write_json(bundle / "PLAN.json", plan)
    records.append(receipt(SINGLE_ROOT, SINGLE_SOURCE_ROOT, SINGLE, "single_call_teacher_coders",
                           source_info, old_manifest_sha,
                           f"{REMOTE_RUNS}/{EARLY_TREATMENT}", prepared_utc))

    # Recompute the matched early command hashes after both bundles exist.
    control_plan_path = EARLY_CONTROL_ROOT / "bundle/PLAN.json"
    treatment_plan_path = EARLY_TREATMENT_ROOT / "bundle/PLAN.json"
    control_plan = load_json(control_plan_path)
    treatment_plan = load_json(treatment_plan_path)
    control_cmd = load_json(EARLY_CONTROL_ROOT / "bundle/COMMANDS.json")["argv"]
    treatment_cmd = load_json(EARLY_TREATMENT_ROOT / "bundle/COMMANDS.json")["argv"]
    control_sha = canonical(control_cmd)
    treatment_sha = canonical(treatment_cmd)
    for plan, path in [(control_plan, control_plan_path), (treatment_plan, treatment_plan_path)]:
        plan["control_generator_argv_sha256"] = control_sha
        plan["treatment_generator_argv_sha256"] = treatment_sha
        write_json(path, plan)

    # Bundle manifests are last because plans and commands are now final.
    for root in new_roots:
        bundle = root / "bundle"
        rewrite_manifest(bundle)
        verify_manifest(bundle)
    for root in new_roots:
        write_json(root / "IMPORT_FIX_CHAIN.json", chain())
    # Receipts are outside the bundle manifest and can therefore bind final hashes.
    for rec in records:
        root = Path(rec["new_source_root"])
        rec["new_bundle_manifest_sha256"] = sha_file(root / "bundle/SHA256SUMS")
        rec["new_bundle_manifest_file_count"] = len(verify_manifest(root / "bundle"))
        rec["plan_sha256"] = sha_file(root / "bundle/PLAN.json")
        rec["command_sha256"] = sha_file(root / "bundle/COMMANDS.json") if (root / "bundle/COMMANDS.json").exists() else None
        write_json(root / "IMPORT_FIX_RECEIPT.json", rec)
        (root / "PREPARATION_NOTES.md").write_text(
            "Prepared importfix1 clone; not queued or dispatched.\n"
            "Only the evaluator's RLM_STATE_PROMPT import was made lazy.\n"
            "All generation settings, panel inputs, and model assets remain frozen.\n"
            "Parent agent must independently review and queue this root.\n",
            encoding="utf-8",
        )
    print(json.dumps({
        "status": "prepared_not_dispatched",
        "roots": [str(p) for p in new_roots],
        "run_ids": [EARLY_CONTROL, EARLY_TREATMENT, SINGLE],
        "manifest_sha256": {
            str(root): sha_file(root / "bundle/SHA256SUMS") for root in new_roots
        },
        "plan_sha256": {
            str(root): sha_file(root / "bundle/PLAN.json") for root in new_roots
        },
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
