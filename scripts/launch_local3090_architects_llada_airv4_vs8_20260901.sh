#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=$repo/eval_out/architects_llada_airv4_vs8_task82_100_local3090_20260901
prepared=$repo/eval_out/architects_llada_airv4_vs8_prepared_local3090_20260901
challenges=$repo/data/arc-agi-1-5_eval_set_100_hard_challenges.json
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
model=/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC
adapter=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_seed20260901_curve200_confirm15_gh200b_20260901/run/checkpoint-000008
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
runner=$repo/scripts/run_architects_llada_ttt_curve.py
auditor=$repo/scripts/audit_architects_llada_airv4_vs8_local3090_20260901.py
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
[[ "$(sha256sum "$prepared/plan_airv8.json" | awk '{print $1}')" == a85810a3551834efc7ed4a0c23b83cc231312ba7d7e375ceafe55405259bc901 ]]
[[ "$(sha256sum "$prepared/plan_airv4.json" | awk '{print $1}')" == f2713a30ea3aeacce5ae5630544d04b37c1df5fdd50fa50e6c26a03daef51074 ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 95b1993592181470bd769423d1f1df197da886f1067b4faa946e347e37c287cd ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014 ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == aaf516e0611e11dd447eb7d5f043df4f588a60b6e5fd4772b9fa09b217a04e7a ]]
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]; then
  echo "refusing to launch: local CUDA compute process is active" >&2
  exit 17
fi

mkdir -p "$root"
cp --reflink=auto "$prepared"/plan_airv*.json "$root/"
date -Is >"$root/STARTED"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
for arm in airv8 airv4; do
  mkdir "$root/$arm"
  timeout --signal=TERM --kill-after=60 1800 \
    env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 "$python" -u "$runner" \
      --plan "$prepared/plan_${arm}.json" \
      --challenges "$challenges" \
      --model "$model" \
      --initial-adapter "$adapter" \
      --output-dir "$root/$arm" \
      >"$root/$arm.log" 2>&1
done
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
"$python" "$auditor" --root "$root" --solutions "$solutions" --output "$root/INDEPENDENT_AUDIT.json"
date -Is >"$root/COMPLETE"
trap - EXIT
