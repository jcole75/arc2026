#!/usr/bin/env python3
"""Freeze a new full-panel teacher/coder experiment; never dispatch it."""

import copy
import hashlib
import json
from pathlib import Path
import shutil

from scripts.opencode_rlm_pseudocode_handoff import _checked_panel
from scripts.prepare_opencode_pseudocode_handoff_ablation import rewrite_manifest, verify_manifest
from scripts.run_rlm_pseudocode_crossmodel_queue import validate_plan


ARCHIVE = Path("/media/jcole75/8T/arc2026-runs")
SOURCE = ARCHIVE / "opencode_rlm_pseudocode_recovery_coders_random15_20260909/bundle"
RUN_ID = "opencode_single_call_teacher_coders_random15_20260909"
ROOT = ARCHIVE / (RUN_ID + "_metadata_v2")
BUNDLE = ROOT / "bundle"
REPO = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    verify_manifest(SOURCE)
    old = json.loads((SOURCE / "PLAN.json").read_text())
    raw = (SOURCE / "original_challenges.json").read_bytes()
    panel = _checked_panel(json.loads(raw))
    assert len(panel) == 15 and sum(len(t["test"]) for t in panel.values()) == 23
    assert hashlib.sha256(raw).hexdigest() == "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
    ROOT.mkdir(exist_ok=False)
    BUNDLE.mkdir()
    for name in ("scripts", "src"):
        shutil.copytree(SOURCE / name, BUNDLE / name)
    for name in ("MODEL_ASSET_RECEIPT.json", "SOURCE_RUNTIME_RECEIPT.json", "SOURCE_PANEL_MANIFEST.json"):
        shutil.copy2(SOURCE / name, BUNDLE / name)
    (BUNDLE / "challenges.json").write_bytes(raw)
    write(
        BUNDLE / "empty_baseline.json",
        {key: [{"attempt_1": [], "attempt_2": []} for _ in task["test"]] for key, task in panel.items()},
    )
    for name in ("run_opencode_single_call_pseudocode_teacher.py", "run_rlm_pseudocode_crossmodel_queue.py"):
        shutil.copy2(REPO / "scripts" / name, BUNDLE / "scripts" / name)
    keys = (
        "schema",
        "python",
        "opencode",
        "runtime",
        "bwrap",
        "sandbox_network_mode",
        "concurrency",
        "context_size",
        "output_limit",
        "seed",
        "variant",
        "board_encoding",
        "capture_proxy_stream_mode",
        "scripts",
        "script_sha256",
        "stages",
        "model_asset_receipt",
        "model_asset_receipt_sha256",
        "source_runtime_receipt",
        "source_runtime_receipt_sha256",
        "fallback_script",
        "fallback_script_sha256",
    )
    plan = {key: copy.deepcopy(old[key]) for key in keys}
    predecessor = "/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_early_hypothesis_random15_20260909"
    plan.update(
        run_id=RUN_ID,
        output="/lambda/nfs/east-3/arc2026-drm/runs/" + RUN_ID,
        teacher_mode="single_call",
        challenges="challenges.json",
        challenge_sha256=digest(BUNDLE / "challenges.json"),
        nvarc_submission="empty_baseline.json",
        empty_baseline="empty_baseline.json",
        empty_baseline_sha256=digest(BUNDLE / "empty_baseline.json"),
        query_labels_deployed=False,
        query_outputs_available=False,
        query_solution_file_read=False,
        public_eval=True,
        official_score_claimed=False,
        task_count=15,
        query_count=23,
        task_ids=list(panel),
        stage_order=["teacher27", "coder27", "coder9"],
        status_at_freeze="prepared_not_dispatched",
        predecessor=dict(
            path=predecessor,
            summary_path=predecessor + "/COMPLETED",
            terminal_marker="TERMINAL",
            success_marker="COMPLETED",
        ),
        source="ARC-AGI-2 public evaluation",
        panel_selection=dict(
            panel="random15",
            historically_untouched=False,
            task_count=15,
            query_count=23,
            known_training_collection_overlap_ids=old["panel_selection"]["known_training_collection_overlap_ids"],
        ),
        comparison_limits=[
            "The new teacher changes prompt and interaction procedure; this is a combined teacher-policy comparison.",
            "The recovered older teacher cohort contains 14 tasks, while this run attempts all 15. It is not a matched full-panel teacher comparison.",
            "The two new coders share one frozen full-panel handoff; each is charged the complete teacher startup-inclusive time.",
            "27B and 9B coder precision and MTP differ; results compare deployed configurations.",
            "Same random15 has prior evaluation history; promotion requires untouched confirmation.",
        ],
    )
    plan["scripts"]["teacher_panel"] = "scripts/run_opencode_single_call_pseudocode_teacher.py"
    plan["script_sha256"]["teacher_panel"] = digest(BUNDLE / plan["scripts"]["teacher_panel"])
    for key, stage in plan["stages"].items():
        stage["container_name"] = "arc-singlecall-" + key + "-20260909"
    validate_plan(plan)
    write(BUNDLE / "PLAN.json", plan)
    manifest = rewrite_manifest(BUNDLE)
    verify_manifest(BUNDLE)
    write(
        ROOT / "PREPARATION_RECEIPT.json",
        dict(
            status="prepared_not_dispatched",
            plan_sha256=digest(BUNDLE / "PLAN.json"),
            manifest_sha256=manifest,
            source_manifest_sha256=digest(SOURCE / "SHA256SUMS"),
            query_labels_deployed=False,
            remote_actions=[],
            gpu_actions=[],
            predecessor=predecessor,
            script_sha256=digest(Path(__file__)),
        ),
    )
    print(ROOT)


if __name__ == "__main__":
    main()
