#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
root=/media/jcole75/8T/arc2026-runs/architects_lladamix_s175k_4bit_bf16_step16_adapter_positive3_local3090_retry2_20260901
plan=$repo/docs/experiments/architects_lladamix_s175k_4bit_bf16_step16_adapter_positive3_local3090_plan_20260901.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
model=/media/jcole75/8T/arc2026-models/kaggle/dfranzen-lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit-v1/model
adapter=$repo/work/staging/architects_llada_nvarc_v2_step16_adapter_public86_20260901
overlay=$repo/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay
python=$repo/.venv/bin/python
runner=$repo/scripts/run_architects_llada_ttt_curve.py
scorer=$repo/scripts/score_architects_llada_holdout.py

fail_marker() {
  local rc=$?
  if [[ $rc -ne 0 && -d "$root" ]]; then
    printf 'rc=%s\n' "$rc" >"$root/FAILED"
  fi
  exit "$rc"
}
trap fail_marker EXIT
cd "$repo"
[[ ! -e "$root" ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')" ]]
[[ "$(sha256sum "$plan" | awk '{print $1}')" == 72c6c81944d5839a7cdc81374c4d9f59c502c51a656fd9925f27f1b0a4b0ef6e ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 7010dca6b2085c6e54f4998a3e7efc191472a39a6f17de6e5c18ae5e20df62c4 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 682c68f03ca5710877b27009a22bd239dc009eea81f47a6d76d118398d16053e ]]
[[ "$(sha256sum "$adapter/adapter_model.safetensors" | awk '{print $1}')" == 7927c3f7bcc40fb06c8af547e81d0ba56c8f6eef5297e6ceba30a566ad956e59 ]]
mkdir -p "$root"
cp --reflink=auto "$plan" "$root/plan.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
timeout --signal=TERM --kill-after=30 1200 env PYTHONPATH="$overlay:$repo" CUDA_VISIBLE_DEVICES=0 \
  "$python" -u "$runner" --plan "$plan" --challenges "$challenges" --model "$model" \
  --initial-adapter "$adapter" --output-dir "$root/run" >"$root/run.log" 2>&1
for step in 0 1; do
  "$python" "$scorer" --submission "$root/run/submission_step_${step}.json" \
    --solutions "$solutions" --plan "$plan" \
    --output "$root/score_step_${step}.json"
done
nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >../SHA256SUMS.tmp)
mv "$(dirname "$root")/SHA256SUMS.tmp" "$root/SHA256SUMS"
chmod -R a-w "$root"
