#!/usr/bin/env python3
"""Freeze the latest winning OpenCode harness with a dense-reward RL campaign."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "arc2_rlvr_harness_dense_r16_20260920"
PREDECESSOR_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1"
SOURCE_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1_prepared/bundle"
)
OLD_RLVR = Path("/media/jcole75/8T/arc2026-runs/arc2_rlvr_native_r4")
DESTINATION = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared/bundle"
REMOTE_ROOT = Path("/lambda/nfs/east-3/arc2026-drm/runs") / RUN_ID
RLVR_FILES = (
    "capture_openai_http_traffic.py",
    "run_rlvr_harness_adaptation_20260919.py",
    "orchestrate_rlvr_harness_adaptation_20260919.py",
    "rlvr_harness_adaptation_update.py",
    "rlvr_training_kernels.py",
    "rlvr_harness_contract.py",
    "rlvr_harness_reward.py",
    "rlvr_harness_capture.py",
    "rlvr_harness_native_entry.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=SOURCE_BUNDLE, check=True)
    (DESTINATION / "harness").mkdir(parents=True)
    ignored = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
    shutil.copytree(
        SOURCE_BUNDLE / "scripts", DESTINATION / "harness/scripts", ignore=ignored
    )
    shutil.copytree(SOURCE_BUNDLE / "src", DESTINATION / "harness/src", ignore=ignored)
    shutil.copy2(SOURCE_BUNDLE / "PLAN.json", DESTINATION / "harness/SOURCE_PLAN.json")
    shutil.copy2(SOURCE_BUNDLE / "SHA256SUMS", DESTINATION / "harness/SOURCE_SHA256SUMS")
    (DESTINATION / "rlvr").mkdir()
    shutil.copy2(OLD_RLVR / "rlvr_core.py", DESTINATION / "rlvr/rlvr_core.py")
    for name in RLVR_FILES:
        shutil.copy2(ROOT / "scripts" / name, DESTINATION / "rlvr" / name)
    plan = {
        "schema": "arc2-rlvr-harness-dense-r16-v1",
        "run_id": RUN_ID,
        "status": "prepared_not_dispatched",
        "predecessor_run_id": PREDECESSOR_ID,
        "predecessor": str(Path("/lambda/nfs/east-3/arc2026-drm/runs") / PREDECESSOR_ID),
        "remote_root": str(REMOTE_ROOT),
        "source_harness_bundle": str(SOURCE_BUNDLE),
        "source_harness_manifest_sha256": sha(SOURCE_BUNDLE / "SHA256SUMS"),
        "source_harness_policy": "current quick-conclusion, solver-first, repeated-observation guard, digits, no-write rescue",
        "initial_policy": "frozen zero-effect base LoRA; failed update-2 excluded",
        "smoke": {
            "updates": 1,
            "source": "r15 immutable campaign group 1",
            "max_sequence_tokens": 20000,
            "reason": "r15 OOMed on 28k-35k-token individual requests",
        },
        "campaign": {"updates": 12, "max_groups": 40, "episode_seconds": 600},
        "training_split": "official ARC2 training tasks excluding fixed held-out30 and task-disjoint development32",
        "reward": "query exact dominates; dense all-training-pair verifier metrics; token penalty",
        "promotion": "no automatic promotion; checkpoint must beat frozen base on task-disjoint development in score and solves/hour",
        "lego_relationship": "LEGO-RL pinned runtime and patched vLLM/verl environment; sequential custom PPO because one GH200 cannot collect and update concurrently",
        "query_labels_model_visible": False,
    }
    (DESTINATION / "PLAN.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    entries = []
    for path in sorted(p for p in DESTINATION.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        entries.append(f"{sha(path)}  {path.relative_to(DESTINATION)}")
    (DESTINATION / "SHA256SUMS").write_text("\n".join(entries) + "\n")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=DESTINATION, check=True)
    receipt = {
        **plan,
        "status": "prepared_and_manifest_verified",
        "bundle": str(DESTINATION),
        "bundle_manifest_sha256": sha(DESTINATION / "SHA256SUMS"),
        "files": len(entries),
    }
    output = ROOT / "docs/experiments/arc2_rlvr_harness_dense_r16_preparation_20260920.json"
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
