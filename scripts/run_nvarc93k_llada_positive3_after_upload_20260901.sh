#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
upload_unit=arc-stage-upload-kaggle-architects-llada-recursive-step16-20260831.service
model_ref=jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1
model_parent=/media/jcole75/8T/arc2026-models/nvarc
model_stage=$model_parent/qwen3-4b-step93000.partial
model_root=$model_parent/qwen3-4b-step93000
run_root=$repo/eval_out/nvarc93k_llada_positive3_local3090_20260901
audit_root=/media/jcole75/8T/arc2026-runs/nvarc93k_llada_step16_positive3_gate_20260901
llada_archive=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_20260901
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
task_ids=3dc255db,c7f57c3e,d35bdbdc

cd "$repo"
mkdir -p "$model_parent"
while systemctl --user is-active --quiet "$upload_unit"; do
  sleep 30
done
upload_result=$(systemctl --user show "$upload_unit" -p Result --value 2>/dev/null || true)
[[ "$upload_result" == success ]]

if [[ ! -e "$model_root/MODEL_STAGED" ]]; then
  [[ ! -e "$model_root" ]]
  [[ ! -e "$model_stage" ]]
  mkdir -p "$model_stage"
  "$repo/.venv/bin/python" -m kaggle models instances versions download \
    "$model_ref" --path "$model_stage" --untar
  mapfile -t configs < <(find "$model_stage" -type f -name config.json -print)
  [[ ${#configs[@]} -eq 1 ]]
  downloaded_root=$(dirname "${configs[0]}")
  [[ -s "$downloaded_root/config.json" ]]
  [[ -s "$downloaded_root/tokenizer.json" ]]
  compgen -G "$downloaded_root/*.safetensors" >/dev/null
  (
    cd "$downloaded_root"
    find . -type f ! -name SHA256SUMS ! -name MODEL_STAGED -print0 \
      | sort -z | xargs -0 sha256sum >SHA256SUMS
    sha256sum -c --quiet SHA256SUMS
    printf '%s\n' "$model_ref" >MODEL_STAGED
  )
  if [[ "$downloaded_root" == "$model_stage" ]]; then
    mv "$model_stage" "$model_root"
  else
    mv "$downloaded_root" "$model_root"
    rm -rf -- "$model_stage"
  fi
fi

[[ ! -e "$run_root" ]]
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=60 14400 \
  "$repo/.venv/bin/python" -u scripts/run_nvarc_notebook_local.py \
  --notebook "$notebook" \
  --extract-dir "$run_root/extracted" \
  --data-path "$challenge" \
  --solutions-path "$solutions" \
  --task-ids "$task_ids" \
  --model-path "$model_root" \
  --output-dir "$run_root" \
  --end-seconds 10800

[[ -s "$run_root/submission.json" ]]
[[ -s "$run_root/summary.json" ]]
touch "$run_root/COMPLETE"

[[ ! -e "$audit_root" ]]
"$repo/.venv/bin/python" -u scripts/audit_nvarc93k_llada_positive3_gate.py \
  --nvarc-run "$run_root" \
  --llada-archive "$llada_archive" \
  --challenges "$challenge" \
  --solutions "$solutions" \
  --task-ids "$task_ids" \
  --output-dir "$audit_root"
