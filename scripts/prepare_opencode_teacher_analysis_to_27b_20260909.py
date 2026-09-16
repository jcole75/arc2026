#!/usr/bin/env python3
"""Prepare the matched 27B coder control for the frozen teacher notes.

This is a preparation-only companion to the hashfix1 9B pilot.  It copies
the exact status-aware teacher handoff and label-safe panel, then binds the
existing isolated coder runner to the frozen Qwen3.8-27B server profile.  It
does not start a server, contact a model, queue a run, or inspect query labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_RUN_ID = "opencode_teacher_analysis_to_9b_random15_20260909_hashfix1"
RUN_ID = "opencode_teacher_analysis_to_27b_random15_20260909"
REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
HANDOFF_SHA256 = "be8f3a49d103336a545949fb51fca3c6b0d584e23c5371235511826f9a0795e0"
EXPECTED_PANEL_SHA256 = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
EXPECTED_SEED = 20260910
EXPECTED_TASK_COUNT = 15
EXPECTED_QUERY_COUNT = 23
EXPECTED_MODEL_ID = "qwen38-nvfp4"
CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS = 3600.0


class PreparationError(ValueError):
    """Raised when the frozen control source cannot be safely reused."""


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PreparationError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError(f"invalid {label}: {exc}") from exc


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verify_manifest(bundle: Path) -> None:
    manifest = bundle / "SHA256SUMS"
    if manifest.is_symlink() or not manifest.is_file():
        raise PreparationError(f"source manifest is missing: {manifest}")
    try:
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PreparationError(f"source manifest verification failed: {exc}") from exc


def _panel_and_handoff(source: Path) -> tuple[bytes, dict[str, Any], dict[str, Any], dict[str, Any]]:
    plan = _read_json(source / "PLAN.json", "hashfix1 PLAN.json")
    if not isinstance(plan, dict) or plan.get("run_id") != SOURCE_RUN_ID:
        raise PreparationError("source is not the frozen hashfix1 teacher-analysis pilot")
    if plan.get("status_at_freeze") != "prepared_not_dispatched" or plan.get("seed") != EXPECTED_SEED:
        raise PreparationError("source pilot status/seed differs")
    if plan.get("challenge_sha256") != EXPECTED_PANEL_SHA256 or plan.get("task_count") != EXPECTED_TASK_COUNT:
        raise PreparationError("source panel binding differs")
    panel_path = source / str(plan.get("challenges"))
    panel_raw = panel_path.read_bytes()
    if _sha(panel_raw) != EXPECTED_PANEL_SHA256:
        raise PreparationError("source challenge bytes differ")
    try:
        from scripts.opencode_rlm_pseudocode_handoff import _checked_panel
        from scripts.opencode_teacher_analysis_notes import validate_payload
        panel = _checked_panel(json.loads(panel_raw))
        handoff_raw = (source / "teacher_analysis_handoff.json").read_bytes()
        handoff = validate_payload(json.loads(handoff_raw), panel_raw)
    except (ImportError, OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise PreparationError(f"source panel/handoff failed label-safe validation: {exc}") from exc
    if _sha(handoff_raw) != HANDOFF_SHA256:
        raise PreparationError("hashfix1 teacher handoff bytes differ")
    if len(panel) != EXPECTED_TASK_COUNT or sum(len(task["test"]) for task in panel.values()) != EXPECTED_QUERY_COUNT:
        raise PreparationError("source panel count differs")
    if handoff["coverage"] != EXPECTED_TASK_COUNT or handoff["original_query_count"] != EXPECTED_QUERY_COUNT:
        raise PreparationError("source handoff denominator differs")
    counts = {status: sum(row["status"] == status for row in handoff["entries"])
              for status in ("natural_final", "unfinished_reasoning", "unavailable")}
    if counts != {"natural_final": 1, "unfinished_reasoning": 14, "unavailable": 0}:
        raise PreparationError(f"unexpected frozen teacher status counts: {counts}")
    for key in ("query_labels_deployed", "query_outputs_available", "query_solution_file_read",
                "prior_prediction_artifacts_attached"):
        if plan.get(key) is not False:
            raise PreparationError(f"source plan has unsafe provenance: {key}")
    stage = plan.get("server_profile")
    if not isinstance(stage, dict):
        raise PreparationError("hashfix1 has no frozen source server profile")
    return panel_raw, panel, handoff, stage


def _patch_coder(source: Path, target: Path) -> None:
    text = source.read_text(encoding="utf-8")
    text = text.replace("status-aware teacher-analysis OpenCode 9B coder arm", "status-aware teacher-analysis OpenCode 27B coder arm")
    text = text.replace("opencode-teacher-analysis-9b-coder-arm-v1", "opencode-teacher-analysis-27b-coder-arm-v1")
    text = text.replace("DEFAULT_CONTEXT_SIZE = 131072", "DEFAULT_CONTEXT_SIZE = 262144")
    text = text.replace("9B coder", "27B coder")
    target.write_text(text, encoding="utf-8")


def _copy_controller(target: Path) -> None:
    """Copy the maintained 27B controller template into the frozen bundle."""
    template = ROOT / "scripts/run_teacher_analysis_to_27b_server_controller.py"
    if template.is_symlink() or not template.is_file():
        raise PreparationError(f"27B controller template is missing or symlinked: {template}")
    shutil.copy2(template, target)


def _manifest(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        if path.is_symlink() or "__pycache__" in path.parts or path.suffix == ".pyc":
            raise PreparationError(f"bundle contains an unsafe/cache file: {path}")
        rows.append(f"{_sha(path.read_bytes())}  {path.relative_to(bundle).as_posix()}")
    data = ("\n".join(rows) + "\n").encode()
    (bundle / "SHA256SUMS").write_bytes(data)
    return _sha(data)


def prepare(source: Path, output: Path) -> dict[str, Any]:
    source = source.resolve()
    output = output.resolve()
    if output.exists():
        raise PreparationError(f"refusing to reuse output: {output}")
    _verify_manifest(source)
    panel_raw, panel, handoff, old_stage = _panel_and_handoff(source)
    output.mkdir(parents=True)
    bundle = output / "bundle"
    shutil.copytree(source, bundle, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(bundle / "PLAN.json", bundle / "SOURCE_HASHFIX1_PLAN.json")

    stage_source = json.loads((source / "SOURCE_PLAN.json").read_text(encoding="utf-8"))
    stage = dict(stage_source["stages"]["coder27"])
    stage["container_name"] = "arc-teacher-analysis-coder27-20260909-control"
    stage["model_port"] = int(stage["model_port"])
    stage["capture_port"] = int(stage["capture_port"])
    stage["model_id"] = EXPECTED_MODEL_ID
    if stage.get("max_model_len") != 262144 or stage.get("max_num_seqs") != 15:
        raise PreparationError("frozen coder27 server dimensions differ")

    _patch_coder(bundle / "scripts/run_teacher_analysis_to_9b_coder.py",
                 bundle / "scripts/run_teacher_analysis_to_27b_coder.py")
    _copy_controller(bundle / "scripts/run_teacher_analysis_to_27b_server_controller.py")
    (bundle / "run_metadata.json").write_text(json.dumps({
        "schema": "opencode-teacher-analysis-27b-source-metadata-v1",
        "protocol": "opencode-teacher-analysis-to-27b-v1",
        "coder_model": EXPECTED_MODEL_ID,
        "teacher_analysis_handoff": "teacher_analysis_handoff.json",
        "source_hashfix1_run": SOURCE_RUN_ID,
        "query_labels_in_bundle": False,
        "query_outputs_available": False,
        "prior_prediction_artifacts_attached": False,
        "training_selected_candidates_retained": True,
        "candidate_policy": "retain each coder's training-verified transform candidate in its own output; no prior query prediction is attached",
        "coder_startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "no_task_timeout": True,
        "budget_policy": "controller censors the whole coder stage at 3600 seconds from STARTED, preserving incremental outputs; per-task timeout remains disabled",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    remote_root = f"{REMOTE_ROOT}/{RUN_ID}"
    new_plan = {
        "schema": "opencode-teacher-analysis-to-27b-plan-v1",
        "run_id": RUN_ID,
        "status_at_freeze": "prepared_not_dispatched",
        "dispatch_mode": "server_controller_then_direct_existing_coder_arm",
        "purpose": "Matched control: feed the exact frozen 27B teacher final-or-unfinished analysis to a Qwen3.8-27B coder on the same public random15 panel.",
        "source": "ARC-AGI-2 public evaluation",
        "public_eval": True,
        "board_encoding": "digits",
        "python": stage_source.get("python"),
        "opencode": stage_source.get("opencode"),
        "bwrap": stage_source.get("bwrap"),
        "remote_output": remote_root,
        "seed": EXPECTED_SEED,
        "concurrency": 15,
        "context_size": 262144,
        "output_limit": 32768,
        "opencode_variant": "xhigh",
        "no_task_timeout": True,
        "coder_startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "budget_owner": "scripts/run_teacher_analysis_to_27b_server_controller.py",
        "budget_policy": "startup-inclusive 60-minute coder horizon; budget_censored is separate from completed and failed; incremental output is retained",
        "single_code_only": True,
        "prompt_only_test_inputs": True,
        "sandbox_network_mode": "isolated",
        "challenges": "challenges.json",
        "challenge_sha256": EXPECTED_PANEL_SHA256,
        "empty_baseline": "empty_baseline.json",
        "empty_baseline_sha256": _sha((bundle / "empty_baseline.json").read_bytes()),
        "nvarc_submission": "empty_baseline.json",
        "task_count": EXPECTED_TASK_COUNT,
        "query_count": EXPECTED_QUERY_COUNT,
        "task_ids": sorted(panel),
        "original_task_denominator": EXPECTED_TASK_COUNT,
        "teacher_analysis_handoff": "teacher_analysis_handoff.json",
        "teacher_analysis_handoff_sha256": HANDOFF_SHA256,
        "teacher_analysis_status_counts": {status: sum(row["status"] == status for row in handoff["entries"])
                                            for status in ("natural_final", "unfinished_reasoning", "unavailable")},
        "teacher": handoff["teacher"],
        "teacher_cost_charge": "all 15 teacher tasks and 582720 raw-response tokens are charged to this matched control; no score is implied",
        "teacher_cost": handoff["teacher"],
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "prior_prediction_artifacts_attached": False,
        "official_score_claimed": False,
        "training_selected_candidates_retained": True,
        "candidate_policy": "training-verified coder candidates are retained by the existing output-first runner; the input baseline is byte-identical empty_baseline.json",
        "source_hashfix1_plan_sha256": _sha((source / "PLAN.json").read_bytes()),
        "source_hashfix1_manifest_sha256": _sha((source / "SHA256SUMS").read_bytes()),
        "server_profile": stage,
        "scripts": {
            "coder_arm": "scripts/run_teacher_analysis_to_27b_coder.py",
            "fallback": "scripts/run_nvarc_opencode_fallback.py",
            "evaluator": "scripts/eval_opencode_precommit_reconcile_arc2.py",
            "analysis_protocol": "scripts/opencode_teacher_analysis_notes.py",
            "server_controller": "scripts/run_teacher_analysis_to_27b_server_controller.py",
            "source_9b_control_arm": "scripts/run_teacher_analysis_to_9b_coder.py",
        },
        "comparison_limits": [
            "The teacher analysis bytes and panel are identical to hashfix1; only the coder/server profile changes.",
            "The 14 length-finished entries remain explicitly unfinished reasoning, never pseudocode.",
            "The full 15-task denominator and full teacher startup-inclusive time/tokens are retained.",
            "Training-verified coder candidates remain output artifacts; no prior query predictions or labels are attached.",
            "The 27B coder stage has a 3600-second startup-inclusive global budget; per-task timeouts remain disabled and budget_censored is a distinct terminal outcome.",
        ],
    }
    _write_json(bundle / "PLAN.json", new_plan)

    coder_argv = [
        new_plan["python"], "-u", f"{remote_root}/bundle/scripts/run_teacher_analysis_to_27b_coder.py",
        "--challenges", f"{remote_root}/bundle/challenges.json",
        "--teacher-analysis-handoff", f"{remote_root}/bundle/teacher_analysis_handoff.json",
        "--panel-sha256", EXPECTED_PANEL_SHA256, "--analysis-handoff-sha256", HANDOFF_SHA256,
        "--nvarc-submission", f"{remote_root}/bundle/empty_baseline.json",
        "--output", f"{remote_root}/coder27/output", "--scratch-root", f"{remote_root}/coder27/scratch",
        "--base-url", f"http://127.0.0.1:{stage['capture_port']}", "--model-id", EXPECTED_MODEL_ID,
        "--arm-name", "teacher_analysis_to_27b", "--fallback-script",
        f"{remote_root}/bundle/scripts/run_nvarc_opencode_fallback.py",
        "--python-executable", new_plan["python"], "--repo-root", f"{remote_root}/bundle",
        "--opencode-bin", new_plan["opencode"], "--bwrap-bin", new_plan["bwrap"],
        "--board-encoding", "digits", "--seed", str(EXPECTED_SEED), "--concurrency", "15",
        "--context-size", "262144", "--output-limit", "32768", "--opencode-variant", "xhigh",
        "--sandbox-network-mode", "isolated", "--opencode-sandbox",
    ]
    controller_argv = [
        new_plan["python"], "-u", f"{remote_root}/bundle/scripts/run_teacher_analysis_to_27b_server_controller.py",
        "--bundle", f"{remote_root}/bundle", "--run",
    ]
    _write_json(bundle / "SERVER_COMMAND.json", {
        "schema": "opencode-teacher-analysis-27b-server-command-v1",
        "prepared_only": True,
        "run_id": RUN_ID,
        "controller_argv": controller_argv,
        "validate_argv": controller_argv[:-1],
        "coder_argv": coder_argv,
        "server_profile": stage,
        "source_container": stage["source_container"],
        "owned_container": stage["container_name"],
        "model_port": stage["model_port"],
        "capture_port": stage["capture_port"],
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "lifecycle": "explicit controller --run validates the source image/mounts and frozen 27B argv, starts the owned read-only server and capture proxy, then invokes the status-aware coder arm under a 3600-second startup-inclusive global budget; incremental outputs are retained and budget_censored is distinct from completed/failed",
        "coder_startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "no_task_timeout": True,
    })
    _write_json(output / "PREPARED_COMMAND.json", {
        "schema": "opencode-teacher-analysis-27b-command-v1",
        "prepared_only": True,
        "run_id": RUN_ID,
        "controller_argv": controller_argv,
        "validate_argv": controller_argv[:-1],
        "coder_argv": coder_argv,
        "server_profile": stage,
        "coder_startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "no_task_timeout": True,
        "query_labels_deployed": False,
        "official_score_claimed": False,
    })
    manifest_sha = _manifest(bundle)
    receipt = {
        "schema": "opencode-teacher-analysis-27b-preparation-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "source_hashfix1": str(source),
        "bundle": str(bundle),
        "plan_sha256": _sha((bundle / "PLAN.json").read_bytes()),
        "bundle_manifest_sha256": manifest_sha,
        "server_command": str(bundle / "SERVER_COMMAND.json"),
        "challenge_sha256": EXPECTED_PANEL_SHA256,
        "handoff_sha256": HANDOFF_SHA256,
        "task_count": EXPECTED_TASK_COUNT,
        "query_count": EXPECTED_QUERY_COUNT,
        "teacher_status_counts": new_plan["teacher_analysis_status_counts"],
        "teacher_cost": handoff["teacher"],
        "context_size": 262144,
        "output_limit": 32768,
        "concurrency": 15,
        "coder_startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "startup_inclusive_budget_seconds": CODER_STARTUP_INCLUSIVE_BUDGET_SECONDS,
        "no_task_timeout": True,
        "model_id": EXPECTED_MODEL_ID,
        "server_profile_sha256": _sha(_canonical(stage)),
        "training_selected_candidates_retained": True,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "prior_prediction_artifacts_attached": False,
        "official_score_claimed": False,
        "remote_action": False,
        "queue_action": False,
        "gpu_action": False,
        "inference_executed": False,
    }
    _write_json(output / "PREPARATION_RECEIPT.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/media/jcole75/8T/arc2026-runs/opencode_teacher_analysis_to_9b_random15_20260909_hashfix1_prepared/bundle"))
    parser.add_argument("--output", type=Path, default=Path("/media/jcole75/8T/arc2026-runs/opencode_teacher_analysis_to_27b_random15_20260909_prepared"))
    args = parser.parse_args()
    try:
        receipt = prepare(args.source, args.output)
    except (OSError, PreparationError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
