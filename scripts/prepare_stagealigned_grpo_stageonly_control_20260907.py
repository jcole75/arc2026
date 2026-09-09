#!/usr/bin/env python3
"""Freeze a pseudocode-only adapter ablation behind the matched base control."""

from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
ADAPTER_SOURCE_NAME = "arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907"
MATCHED_SOURCE_NAME = "arc2_eval_support_fold_hard15_stagealigned_matched_base27_v1_20260907"
NAME = "arc2_eval_support_fold_hard15_stagealigned_stageonly_adapter27_v1_20260907"
SLUG = NAME.replace("_", "-")
UNIT = SLUG + ".service"
REMOTE_BUNDLE = "/home/ubuntu/arc2026-staged/" + SLUG
REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs/" + NAME
RUNTIME = "/home/ubuntu/arc2026-staged/opencode-pseudocode-joint-runtime-v50-disconnect-cancel-20260907"
MATCHED_REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs/" + MATCHED_SOURCE_NAME
MATCHED_UNIT = "arc2-eval-support-fold-hard15-stagealigned-matched-base27-v1-20260907.service"
STAGEONLY_ARM = "stagealignedstageonly27-r0"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"expected one source fragment: {old!r}")
    return text.replace(old, new, 1)


def build(destination: Path) -> dict:
    adapter_source = ROOT / "eval_out" / ADAPTER_SOURCE_NAME
    matched_source = ROOT / "eval_out" / MATCHED_SOURCE_NAME
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(exist_ok=False, parents=True)

    # These are the same label-free challenge/panel inputs and workstation-only
    # scorer used by the matched control.  The scorer is deliberately kept out
    # of SHA256SUMS, which is the manifest checked on the GH200.
    shutil.copytree(matched_source / "data", destination / "data")
    shutil.copytree(matched_source / "local_scoring", destination / "local_scoring")
    tasks = json.loads((destination / "data/challenges.json").read_text())
    split = json.loads((destination / "data/split_manifest.json").read_text())
    assert len(tasks) == 15
    assert set(tasks) == set(split["task_ids"])
    assert all(set(q) == {"input"} for task in tasks.values() for q in task["test"])
    assert not set(split["task_ids"]).intersection(split["excluded_holdout30_ids"])
    assert not set(split["task_ids"]).intersection(split["excluded_official_eval15_ids"])
    assert not set(split["task_ids"]).intersection(split["excluded_prior_support_fold_ids"])

    original = (matched_source / "run_one.sh").read_text()
    script = original
    script = replace_once(
        script,
        "server=qwen38-stagealigned-matched-base27-hard-support15;",
        "server=qwen38-stagealigned-stageonly27-hard-support15;",
    )
    script = replace_once(
        script,
        "arc2-eval-support-fold-hard15-stagealigned-matched-base27-v1",
        "arc2-eval-support-fold-hard15-stagealigned-stageonly-adapter27-v1",
    )
    # Keep the adapter loaded in the same LoRA-capable server.  The adapter
    # alias is selected explicitly for pseudocode; the base alias is selected
    # explicitly for the no-thinking pseudocode-to-Python translation.
    script = replace_once(
        script,
        '"model":"qwen38-nvfp4-base","checkpoint":"unadapted_base_adapter_loaded_not_selected","adapter_applied":false',
        '"model":"qwen38-nvfp4-base","checkpoint":"stage_aligned_grpo_qwen38_27b_rank8","adapter_applied_to":["pseudocode_prepass"],"pseudocode_model":"$served","pseudocode_code_seed_model":"qwen38-nvfp4-base"',
    )
    script = replace_once(
        script,
        '"$python" "$runtime/scripts/run_nvarc_opencode_fallback.py" --help|grep -q -- \'--joint-pseudocode-code\';',
        '"$python" "$runtime/scripts/run_nvarc_opencode_fallback.py" --help|grep -q -- \'--joint-pseudocode-code\'; "$python" "$runtime/scripts/run_nvarc_opencode_fallback.py" --help|grep -q -- \'--pseudocode-model-id\'; "$python" "$runtime/scripts/run_nvarc_opencode_fallback.py" --help|grep -q -- \'--pseudocode-code-seed-model-id\';',
    )
    script = replace_once(
        script,
        '--model-id qwen38-nvfp4-base --opencode-variant xhigh',
        '--model-id qwen38-nvfp4-base --pseudocode-base-url http://127.0.0.1:8001 --pseudocode-model-id "$served" --pseudocode-code-seed-base-url http://127.0.0.1:8001 --pseudocode-code-seed-model-id qwen38-nvfp4-base --opencode-variant xhigh',
    )
    (destination / "run_one.sh").write_text(script)
    (destination / "RUNNER_DIFF.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                script.splitlines(True),
                fromfile="matched-base-control/run_one.sh",
                tofile="stage-only-adapter/run_one.sh",
            )
        )
    )

    run_all = f'''#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${{1:?bundle}}; runtime=${{2:?runtime}}
base={REMOTE_ROOT}
[[ ! -e "$base" ]]
mkdir "$base"
"$bundle/run_one.sh" "$bundle" "$runtime" "$base/{STAGEONLY_ARM}" {UNIT} 0
date -Is > "$base/ALL_ARMS_FROZEN"
'''
    (destination / "run_all.sh").write_text(run_all)

    # This arm is deliberately serialized after the matched unadapted control.
    # It requires terminal success and frozen artifacts, and never restarts the
    # preceding unit when the wait window expires or it fails.
    (destination / "wait_and_run.sh").write_text(
        f'''#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${{1:?bundle}}; runtime=${{2:?runtime}}
previous={MATCHED_REMOTE_ROOT}
unit={MATCHED_UNIT}
for _ in $(seq 1 960); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  if [[ "$state" == inactive ]]; then
    [[ -f "$previous/ALL_ARMS_FROZEN" && -f "$previous/stagealignedmatchedbase27-r0/GENERATION_FROZEN" ]]
    [[ -s "$previous/stagealignedmatchedbase27-r0/pilot/records.json" && -s "$previous/stagealignedmatchedbase27-r0/pilot/submission.json" ]]
    [[ ! -e "$previous/stagealignedmatchedbase27-r0/FAILED" ]]
    exec "$bundle/run_all.sh" "$bundle" "$runtime"
  fi
  if [[ "$state" == failed ]]; then
    echo 'Preceding matched-base control failed; preserve it for inspection.' >&2
    exit 1
  fi
  sleep 15
done
echo 'Observation limit reached; do not restart the preceding matched-base control.' >&2
exit 1
'''
    )
    (destination / UNIT).write_text(
        f'''[Unit]
Description=Stage-only 27B adapter ablation after the matched base control

[Service]
Type=oneshot
TimeoutStartSec=16200
KillMode=control-group
ExecStart=/bin/bash {REMOTE_BUNDLE}/wait_and_run.sh {REMOTE_BUNDLE} {RUNTIME}
'''
    )

    matched_plan = json.loads((matched_source / "PLAN.json").read_text())
    plan = dict(matched_plan)
    plan.update(
        schema="arc2-stagealigned-stageonly-adapter-control-v1",
        status="frozen_waiting_for_matched_base_terminal_success",
        objective=(
            "Measure a stage-only intervention: apply the deployed stage-aligned "
            "adapter to pseudocode_prepass while keeping the unadapted NVFP4 base "
            "for pseudocode_code_seed."
        ),
        arms=[STAGEONLY_ARM],
    )
    plan["comparison"] = {
        "matched_base_arm": MATCHED_SOURCE_NAME + "/stagealignedmatchedbase27-r0",
        "active_adapter_arm": ADAPTER_SOURCE_NAME + "/stagealigned-grpo27-r0",
        "adapter_loaded": True,
        "adapter_alias": "stagealigned-grpo27-hard-support15",
        "adapter_applied_stage": "pseudocode_prepass",
        "base_applied_stage": "pseudocode_code_seed",
        "same_serving_envelope_as_matched_base": True,
        "same_model_weights_server_flags_runtime_panel_budget_and_seed": True,
        "only_intended_factor": "stage-specific model routing",
        "replicates": 1,
        "interpretation": (
            "A diagnostic ablation for translation interference; it is not a "
            "statistically reliable GRPO claim by itself."
        ),
        "runs_after_matched_base_terminal_success": True,
        "frozen_before_current_adapter_scored": True,
    }
    plan["source_active_adapter_run_one_sha256"] = digest(adapter_source / "run_one.sh")
    plan["source_matched_base_run_one_sha256"] = digest(matched_source / "run_one.sh")
    plan["stageonly_run_one_sha256"] = digest(destination / "run_one.sh")
    plan.pop("source_run_one_sha256", None)
    plan["remote_bundle"] = REMOTE_BUNDLE
    plan["remote_root"] = REMOTE_ROOT
    plan["unit"] = UNIT
    (destination / "PLAN.json").write_text(json.dumps(plan, indent=2) + "\n")

    finalizer = (matched_source / "finalize_local.py").read_text()
    finalizer = replace_once(
        finalizer,
        "arc2-stagealigned-serving-matched-base-result-v1",
        "arc2-stagealigned-stageonly-adapter-result-v1",
    )
    finalizer = finalizer.replace(
        '"""Score the frozen evaluation-support-fold arm using workstation-only solutions."""',
        '"""Score the frozen stage-only adapter arm using workstation-only solutions."""',
    )
    (destination / "finalize_local.py").write_text(finalizer)

    for path in destination.glob("*.sh"):
        path.chmod(0o755)
    host_only = {"finalize_local.py", "local_scoring/solutions.json"}
    files = sorted(path for path in destination.rglob("*") if path.is_file())
    for manifest, host in (("SHA256SUMS", False), ("HOST_ONLY_SHA256SUMS", True)):
        entries = [
            f"{digest(path)}  {path.relative_to(destination)}\n"
            for path in files
            if (str(path.relative_to(destination)) in host_only) == host
        ]
        (destination / manifest).write_text("".join(entries))
    return plan


if __name__ == "__main__":
    output = ROOT / "eval_out" / NAME
    print(json.dumps({"bundle": str(output), "plan": build(output)}, indent=2))
