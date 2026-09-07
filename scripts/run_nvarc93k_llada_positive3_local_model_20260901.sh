#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
model_root=/media/jcole75/8T/arc2026-models/nvarc/qwen3_4b_nemo_nvarc_qwen3_4b_70orig_20rebuilt_5arcmega_5arcgen_lr8e6_cos_wd005_pairs7_fast_fro_step93000_hf
model_ref=jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1
run_root=$repo/eval_out/nvarc93k_llada_positive3_local3090_20260901
audit_root=/media/jcole75/8T/arc2026-runs/nvarc93k_llada_step16_positive3_gate_20260901
llada_archive=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_20260901
challenge=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
notebook=$repo/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb
task_ids=3dc255db,c7f57c3e,d35bdbdc

cd "$repo"
[[ ! -e "$run_root" ]]
[[ ! -e "$audit_root" ]]
for file_and_size in \
  'added_tokens.json 68' \
  'config.json 1532' \
  'conversion_summary.json 406' \
  'generation_config.json 113' \
  'model-00001-of-00002.safetensors 4996836472' \
  'model-00002-of-00002.safetensors 2270397024' \
  'model.safetensors.index.json 32913' \
  'special_tokens_map.json 367' \
  'tokenizer.json 1731' \
  'tokenizer_config.json 988' \
  'vocab.json 94'; do
  read -r file expected_size <<<"$file_and_size"
  [[ -f "$model_root/$file" ]]
  [[ "$(stat -c %s "$model_root/$file")" == "$expected_size" ]]
done

mkdir -p "$run_root"
(
  cd "$model_root"
  sha256sum \
    added_tokens.json config.json conversion_summary.json generation_config.json \
    model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
    model.safetensors.index.json special_tokens_map.json tokenizer.json \
    tokenizer_config.json vocab.json
) >"$run_root/MODEL_SHA256SUMS"
"$repo/.venv/bin/python" - "$run_root/MODEL_IDENTITY.json" "$model_root" "$model_ref" <<'PY'
import json
import sys
from pathlib import Path

output, model_root, model_ref = sys.argv[1:]
root = Path(model_root)
summary = json.loads((root / "conversion_summary.json").read_text())
value = {
    "published_model_ref": model_ref,
    "local_root": str(root),
    "file_names_and_sizes_match_published_kaggle_instance": True,
    "published_creation_date": "2026-07-14T22:36:04.880000",
    "conversion_summary": summary,
    "source_step": 93000,
    "dtype": "bfloat16",
}
Path(output).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
PY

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

"$repo/.venv/bin/python" -u scripts/audit_nvarc93k_llada_positive3_gate.py \
  --nvarc-run "$run_root" \
  --llada-archive "$llada_archive" \
  --challenges "$challenge" \
  --solutions "$solutions" \
  --task-ids "$task_ids" \
  --output-dir "$audit_root"
