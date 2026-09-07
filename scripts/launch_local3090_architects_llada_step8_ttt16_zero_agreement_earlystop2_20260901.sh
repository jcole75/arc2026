#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/architects_llada_step8_ttt16_zero_agreement_earlystop2_local3090_20260901
plan=$repo/docs/experiments/architects_llada_step8_ttt16_zero_agreement_earlystop2_local3090_plan_20260901.json
challenges=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
model=/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC
adapter=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901/run/checkpoint-000008
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
runner=$repo/scripts/run_architects_llada_ttt_curve.py
python=$repo/.venv/bin/python

on_exit() {
  rc=$?
  if [[ "$rc" -ne 0 && -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ ! -e "$root" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == cae9dd2f6831b89aed3adffc01ec0d3543ed701150e5a5db8ffa735a3f0779f7 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 95b1993592181470bd769423d1f1df197da886f1067b4faa946e347e37c287cd ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 ]]
[[ "$(stat -c %s "$model/model.safetensors")" == 13960604928 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a ]]
[[ "$(sha256sum "$adapter/adapter_config.json" | awk '{print $1}')" == 459fa0441678ad7060987ad46ff87f629be81de6170e707f01c958150df1b589 ]]
[[ "$(sha256sum "$adapter/checkpoint_receipt.json" | awk '{print $1}')" == ba366ae016d1b5a31aa8600ead38c96661af5d0289bce5be83dbddce5302ae99 ]]

if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; then
  echo "refusing to launch: local CUDA compute process is active" >&2
  exit 17
fi

mkdir -p "$root"
cp --reflink=auto "$plan" "$root/plan.json"
date -Is >"$root/STARTED"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
(
  cd "$root"
  timeout --signal=TERM --kill-after=60 1800 \
    env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 "$python" -u "$runner" \
      --plan "$plan" --challenges "$challenges" --model "$model" \
      --initial-adapter "$adapter" --output-dir "$root/run"
) >"$root/run.log" 2>&1
nvidia-smi -q -x >"$root/GPU_AFTER.xml"

"$python" - "$root/run/run.json" "$root/run/submission_step_0.json" "$root/run/submission_step_16.json" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
zero = json.loads(Path(sys.argv[2]).read_text())
final = json.loads(Path(sys.argv[3]).read_text())
if run["status"] != "complete" or run["task_ids"] != ["task_85", "task_100"]:
    raise SystemExit("terminal task coverage mismatch")
if run["early_stopped_task_ids"] != ["task_85"]:
    raise SystemExit("early-stop decision mismatch")
if final["task_85"] != zero["task_85"]:
    raise SystemExit("early-stopped final candidate changed")
if not any(row["task_id"] == "task_100" and row["training"] for row in run["task_reports"]):
    raise SystemExit("disagreeing task did not execute TTT")
if [int(row["step"]) for row in run["task_reports"][0]["checkpoints"]] != [0, 16]:
    raise SystemExit("early-stopped checkpoint coverage mismatch")
PY

date -Is >"$root/COMPLETE"
trap - EXIT
