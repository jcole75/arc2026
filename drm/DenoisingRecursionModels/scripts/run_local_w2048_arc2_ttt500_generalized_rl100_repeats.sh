#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k}"
SOURCE="$SOURCE_ROOT/step_300000"
SOURCE_CONFIG="$SOURCE_ROOT/all_config.yaml"
DATA="${DRM_EVAL_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug1000}"
RUN_BASE="${DRM_RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_generalized_rl_arc2_eval
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-4}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-32}"
EVAL_SEED="${DRM_EVAL_SEED:-626262}"
cd "$ROOT"
[[ -s "$SOURCE" && -s "$SOURCE_CONFIG" && -s "$DATA/eval_suite_manifest.json" ]]

checkpoint_from_pointer() {
  "$PY" - "$1/latest_checkpoint.json" "$1" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[2]); path=root/json.loads(Path(sys.argv[1]).read_text())["checkpoint"]
assert path.is_file() and path.stat().st_size
print(path)
PY
}

finetune() {
  local parent="$1" output="$2" steps="$3" seed="$4" warmup="$5"
  [[ -s "$output/latest_checkpoint.json" && -s "$output/finetune_report.json" ]] && return
  mkdir -p "$output"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" --checkpoint "$parent" \
      --data-path "$DATA" --output-dir "$output" --adapt-epochs "$steps" --max-steps "$steps" \
      --log-every 10 --checkpoint-every "$steps" --recovery-keep 1 --wandb-mode disabled \
      "global_batch_size=$TTT_BATCH" "seed=$seed" "lr_warmup_steps=$warmup"
}

train_rl() {
  local parent="$1" output="$2" seed="$3"
  [[ -s "$output/step_100" && -s "$output/rl_run.json" ]] && return
  mkdir -p "$output"
  env PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u train_drm_rl.py --source-config "$SOURCE_CONFIG" --load-checkpoint "$parent" \
      --data-path "$DATA" --output-dir "$output" --run-name "$(basename "$(dirname "$output")")_grl100" \
      --steps 100 --prompt-batch-size 4 --group-size 2 --augmentation-views 4 \
      --generalization-minimum-weight 0.5 --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 --checkpoint-interval 100 \
      --checkpoint-keep 1 --max-grad-norm 1.0 --seed "$seed" \
      --wandb-project ARC-2026-DRM-Generalized-RL --wandb-mode disabled --disable-compile
}

evaluate() {
  local checkpoint="$1" output="$2" step="$3" metrics="$2/step_$3/metrics.json"
  [[ -s "$metrics" ]] && return
  mkdir -p "$output"
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_w2048_arc2_eval}" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$output" --step "$step" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA]" "data_paths_test=[$DATA]" "eval_seed=$EVAL_SEED"
  [[ -s "$metrics" ]]
}

summarize() {
  "$PY" - "$1" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for label,step in (('foundation_ttt500',500),('generalized_rl100',100),('control_ttt600',100)):
 p=root/'evals'/label/f'step_{step}'/'metrics.json'; x=json.loads(p.read_text()); m=x['metrics']
 row={'label':label,'checkpoint':x['checkpoint'],'cell_accuracy':m['all']['accuracy']}
 for k in (1,2,5,10,100,1000): row[f'pass@{k}']=m.get(f'ARC/arc2_holdout30/pass@{k}',m.get(f'ARC/pass@{k}'))
 rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n'); print(json.dumps(rows,indent=2))
PY
}

run_repeat() {
  local name="$1" foundation_seed="$2" branch_seed="$3" out="$RUN_BASE/$1"
  mkdir -p "$out/evals"
  printf 'run_id=%s\nstarted_at=%s\nsource=%s\ndata=%s\nprotocol=TTT500 -> generalized-view RL100 versus TTT600\nfoundation_seed=%s\nbranch_seed=%s\neval_seed=%s\n' \
    "$name" "$(date -Is)" "$SOURCE" "$DATA" "$foundation_seed" "$branch_seed" "$EVAL_SEED" | tee "$out/manifest.txt"
  finetune "$SOURCE" "$out/foundation_ttt500" 500 "$foundation_seed" 50
  local foundation control
  foundation="$(checkpoint_from_pointer "$out/foundation_ttt500")"
  train_rl "$foundation" "$out/generalized_rl100" "$branch_seed"
  finetune "$foundation" "$out/control_ttt600" 100 "$branch_seed" 10
  control="$(checkpoint_from_pointer "$out/control_ttt600")"
  evaluate "$foundation" "$out/evals/foundation_ttt500" 500
  evaluate "$out/generalized_rl100/step_100" "$out/evals/generalized_rl100" 100
  evaluate "$control" "$out/evals/control_ttt600" 100
  summarize "$out"
}

run_repeat drm_w2048_step300k_arc2_ttt500_grl100_repeat1_20260725 565001 565002
run_repeat drm_w2048_step300k_arc2_ttt500_grl100_repeat2_20260725 575001 575002
