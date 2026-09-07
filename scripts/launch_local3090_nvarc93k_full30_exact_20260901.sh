#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runtime=$repo/work/runtime/nvarc93k-kaggle2025-py311
python=$runtime/venv/bin/python
ptxas=$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas
plan=$repo/docs/experiments/nvarc93k_llada_step8_candidate2_full30_merge_audit_plan_20260901.json
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
runner=$repo/scripts/run_nvarc_notebook_local.py
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
root=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_full30_local3090_20260901
task_ids=16b78196,16de56c4,221dfab4,247ef758,2d0172a1,332f06d7,36a08778,3dc255db,409aa875,446ef5d2,4a21e3da,4c416de3,53fb4810,581f7754,62593bfd,7666fa5d,78332cb0,7b0280bc,7b3084d4,88bcf3b4,8f215267,9385bd28,9bbf930d,abc82100,b6f77b65,c7f57c3e,d35bdbdc,dd6b8c4b,e12f9a14,f560132c

[[ ! -e "$root" ]]
[[ -x "$python" && -x "$ptxas" ]]
[[ "$(sha256sum "$plan" | cut -d' ' -f1)" == 5b8ffd827d00119096b3a887d55f41925b05371854954cd1b615ad27b60445d3 ]]
[[ "$(sha256sum "$notebook" | cut -d' ' -f1)" == b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19 ]]
[[ "$(sha256sum "$runner" | cut -d' ' -f1)" == 01f20aff6515af7e6188a169cac7519a7a54d4e4c6a76055ee9ce14d702c2e33 ]]
[[ "$(sha256sum "$challenge" | cut -d' ' -f1)" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(sha256sum "$solutions" | cut -d' ' -f1)" == ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58 ]]
[[ "$(sha256sum "$model/model-00001-of-00002.safetensors" | cut -d' ' -f1)" == cc31de813e8b60b4171c679ae41ea2b5ad3540ebaff78709309e9b9db9f4dbab ]]
[[ "$(sha256sum "$model/model-00002-of-00002.safetensors" | cut -d' ' -f1)" == fa7c9a84270bc2c620068842b534403770d5b4fca2a1101d4ccc005d1f157244 ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]

mkdir -p "$root"
cp "$plan" "$root/plan.json"
sha256sum "$plan" >"$root/PLAN_SHA256"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
date -Is >"$root/STARTED"

set +e
CUDA_VISIBLE_DEVICES=0 \
UNSLOTH_DISABLE_STATISTICS=1 \
TRITON_PTXAS_PATH="$ptxas" \
PYTHONDONTWRITEBYTECODE=1 \
timeout --signal=TERM --kill-after=60 9000 \
  "$python" -u "$runner" \
    --notebook "$notebook" \
    --extract-dir "$root/extracted" \
    --data-path "$challenge" \
    --solutions-path "$solutions" \
    --task-ids "$task_ids" \
    --model-path "$model" \
    --output-dir "$root" \
    --end-seconds 8400 \
    >"$root/run.log" 2>&1
runner_rc=$?
set -e
printf '%s\n' "$runner_rc" >"$root/RUNNER_EXIT_CODE"

"$python" - "$root" "$challenge" <<'PY'
import json
import math
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
challenges = json.loads(Path(sys.argv[2]).read_text())
summary = json.loads((root / "summary.json").read_text())
submission = json.loads((root / "submission.json").read_text())
expected_tasks = list(challenges)
expected_keys = sorted(
    f"{task_id}_{query_index}"
    for task_id in expected_tasks
    for query_index in range(len(challenges[task_id]["test"]))
)
assert summary["task_ids"] == expected_tasks
assert summary["expected_result_keys"] == expected_keys
assert summary["runtime_errors"] == []
assert set(summary["decoded_result_keys"]) == set(summary["result_keys"])
assert set(summary["result_keys"]) <= set(expected_keys)
assert summary["train_aug_count"] == 32
assert set(submission) == set(expected_tasks)
for task_id in expected_tasks:
    assert len(submission[task_id]) == len(challenges[task_id]["test"])
losses = [
    float(value)
    for value in re.findall(r"training_loss=([^, )]+)", (root / "run.log").read_text())
]
assert len(losses) == len(expected_tasks), len(losses)
assert all(math.isfinite(value) for value in losses)
receipt = {
    "status": "complete_with_exact_notebook_placeholders_allowed",
    "runner_exit_code": int((root / "RUNNER_EXIT_CODE").read_text()),
    "task_count": len(expected_tasks),
    "query_count": len(expected_keys),
    "decoded_query_count": len(summary["decoded_result_keys"]),
    "missing_query_keys": sorted(set(expected_keys) - set(summary["decoded_result_keys"])),
    "runtime_errors": summary["runtime_errors"],
    "training_losses": losses,
    "notebook_score": summary["score"],
}
(root / "SOURCE_AUDIT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
date -Is >"$root/COMPLETE"
manifest=$(mktemp /tmp/nvarc93k-full30-sha256sums.XXXXXX)
(
  cd "$root"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >"$manifest"
)
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$root"
printf '[%s] exact NVARC93k full30 terminal and sealed at %s\n' "$(date -Is)" "$root"
