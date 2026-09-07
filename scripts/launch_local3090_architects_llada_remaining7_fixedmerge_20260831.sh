#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/architects_llada_nvarc_v2_step16_ttt_remaining7_fixedmerge_local3090_20260831
plan=$repo/docs/experiments/architects_llada_nvarc_v2_step16_ttt_remaining7_fixedmerge_local3090_plan_20260831.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
model=/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC
adapter=$repo/work/staging/architects_llada_nvarc_v2_step16_adapter_20260831
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
runner=$repo/scripts/run_architects_llada_ttt_curve.py
python=$repo/.venv/bin/python

fail_marker() {
  rc=$?
  if [[ "$rc" -ne 0 && -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap fail_marker EXIT

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ ! -e "$root" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == 7bb601b88696b90e0abe8f48816b5fdf65dcbfa370cb34cc654657b6a3446c9e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 796911abe2a7b18b66b4c642e8b27ac1c5ffe4eaf6918f3f736fc50a53b8afa5 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
[[ "$(stat -c %s "$model/model.safetensors")" == 13960604928 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
(cd "$adapter" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$adapter/SHA256SUMS" | awk '{print $1}')" == 532eed6991669395e2758c29b9937cad0cdb3a50c037282b712450fb1ad8c934 ]]
[[ "$(sha256sum "$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/receipt.json" | awk '{print $1}')" == f0caa4bc7e7c95f39f7ca5ef24163db3d0233a89f63e3271b10a8efa2b2c6052 ]]
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; then
  echo 'refusing to launch: local CUDA compute process is already active' >&2
  exit 17
fi

PYTHONPATH="$overlay:$repo" "$python" - "$plan" "$challenges" <<'PY'
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
challenges = json.loads(Path(sys.argv[2]).read_text())
expected = ["16b78196", "16de56c4", "36a08778", "4a21e3da", "7b3084d4", "9385bd28", "f560132c"]
if plan["panel"]["task_ids"] != expected:
    raise SystemExit("remaining7 panel drift")
if sum(len(challenges[task_id]["test"]) for task_id in expected) != 12:
    raise SystemExit("remaining7 query count drift")
if any(set(row) != {"input"} for task_id in expected for row in challenges[task_id]["test"]):
    raise SystemExit("test label present in generator challenge file")
if plan["ttt"]["steps"] != 64 or plan["ttt"]["evaluation_checkpoints"] != [0, 16, 64]:
    raise SystemExit("TTT horizon contract drift")
if plan["ttt"]["training_pairs_per_step"] != 2:
    raise SystemExit("pairwise leave-one-out contract drift")
if metadata.version("transformers") != "4.57.0" or metadata.version("peft") != "0.20.0":
    raise SystemExit("isolated runtime version drift")
PY

mkdir -p "$root"
cp --reflink=auto "$plan" "$root/plan.json"
cp --reflink=auto "$adapter/SHA256SUMS" "$root/INITIAL_ADAPTER_SHA256SUMS"
date -Is >"$root/STARTED"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
PYTHONPATH="$overlay:$repo" "$python" - <<'PY' >"$root/RUNTIME.json"
import importlib.metadata as metadata
import json
import platform
import torch

payload = {name: metadata.version(name) for name in ("torch", "transformers", "peft", "accelerate", "safetensors")}
payload.update({"python": platform.python_version(), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)})
print(json.dumps(payload, sort_keys=True))
PY

(
  cd "$root"
  timeout --signal=TERM --kill-after=60 5400 \
    env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 "$python" -u "$runner" \
      --plan "$plan" --challenges "$challenges" --model "$model" \
      --initial-adapter "$adapter" --output-dir "$root"
) >"$root/training.log" 2>&1

"$python" - "$root/run.json" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
expected = ["16b78196", "16de56c4", "36a08778", "4a21e3da", "7b3084d4", "9385bd28", "f560132c"]
if run["status"] != "complete" or run["task_ids"] != expected or run["query_count"] != 12:
    raise SystemExit("remaining7 terminal contract failed")
if run["ttt_steps"] != 64 or run["checkpoints"] != [0, 16, 64]:
    raise SystemExit("remaining7 checkpoint receipt drift")
if run["query_labels_used_for_training"] is not False or run.get("initial_adapter") is None:
    raise SystemExit("label-safety or adapter receipt missing")
for task in run["task_reports"]:
    for checkpoint in task["checkpoints"]:
        if checkpoint.get("wall_seconds", 0) <= 0 or checkpoint.get("task_elapsed_seconds", 0) <= 0:
            raise SystemExit("checkpoint wall instrumentation missing")
    for row in task["training"]:
        if row.get("wall_seconds", 0) <= 0:
            raise SystemExit("training-step wall instrumentation missing")
PY
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
