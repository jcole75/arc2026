#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
DATA=/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300
EVAL=/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites/aug64
BASE=/media/jcole75/8T/arc2026-runs
RL_PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-1}"
RL_GROUP_SIZE="${DRM_RL_GROUP_SIZE:-2}"
RL_VIEWS="${DRM_RL_VIEWS:-1}"
cd "$ROOT"

run_arm() {
  local name="$1" source="$2" source_config="$3" config="$4" seed="$5"
  local out="$BASE/drm_w2048_${name}_step1150000_rl100_airv64_20260803"
  mkdir -p "$out"
  if [[ ! -s "$out/step_100" || ! -s "$out/rl_run.json" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u train_drm_rl.py --source-config "$source_config" --load-checkpoint "$source" \
      --data-path "$DATA" --output-dir "$out" --run-name "w2048-${name}-step1150k-rl100" \
      --steps 100 --prompt-batch-size "$RL_PROMPT_BATCH" --group-size "$RL_GROUP_SIZE" --augmentation-views "$RL_VIEWS" \
      --generalization-minimum-weight 0.5 --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 --checkpoint-interval 100 \
      --checkpoint-keep 1 --max-grad-norm 1.0 --seed "$seed" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode disabled --disable-compile
  fi
  local metrics="$out/eval/step_100/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$out/eval"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$config" --checkpoint "$out/step_100" \
      --output-dir "$out/eval" --step 100 global_batch_size=128 \
      "data_paths=[$EVAL]" "data_paths_test=[$EVAL]" eval_seed=20260803 \
      evaluators.0.pass_Ks='[1,2,5,10,64]'
  fi
}

run_arm elastic \
  /media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1150000_ttt_curve_airv64_20260803/checkpoints/step_2000 \
  /media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1150000_ttt_curve_airv64_20260803/checkpoints/all_config.yaml \
  cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval 71001
run_arm regular \
  /media/jcole75/8T/arc2026-runs/drm_w2048_fixed_c4_step1150000_ttt_curve_20260803/checkpoints/step_2000 \
  /media/jcole75/8T/arc2026-runs/drm_w2048_fixed_c4_step1150000_ttt_curve_20260803/checkpoints/all_config.yaml \
  cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval 71002

"$PY" - "$BASE" <<'PY'
import json,sys
from pathlib import Path
base=Path(sys.argv[1]); rows=[]
for name in ('elastic','regular'):
 p=base/f'drm_w2048_{name}_step1150000_rl100_airv64_20260803/eval/step_100/metrics.json'
 m=json.loads(p.read_text())['metrics']; row={'arm':name}
 for k in (1,2,5,10,64): row[f'pass@{k}']=m.get(f'ARC/arc2_holdout30/pass@{k}')
 row.update(dense_accuracy=m['all']['accuracy'],exact_accuracy=m['all']['exact_accuracy'],lm_loss=m['all']['lm_loss']); rows.append(row)
out=base/'drm_w2048_rl100_from_2k_pair_airv64_20260803.json'; out.write_text(json.dumps(rows,indent=2)+'\n'); print(json.dumps(rows,indent=2))
PY
