#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_path_critic_pool_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_hierarchical_exact_bonus_screen_20260811/HIERARCHICAL_REWARD_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_annealed_path_critic_pool_screen_20260811}"
SOURCE_RUN="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
SOURCE_CONFIG="$SOURCE_RUN/ttt/input_denoising_lite_annealed_aux/all_config.yaml"
SOURCE_CHECKPOINT="$SOURCE_RUN/ttt/input_denoising_lite_annealed_aux/step_6250"
SOURCE_SHA256="9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"

cd "$ROOT"
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q '[0-9]'; do
  echo "[$(date -Is)] predecessor marker exists; waiting for CUDA context exit"
  sleep 15
done

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="$RUN_ROOT/wandb"
mkdir -p "$WANDB_DIR"

for required in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/eval_suite_manifest.json"; do
  test -e "$required" || { echo "missing required artifact: $required" >&2; exit 1; }
done
actual_sha="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
test "$actual_sha" = "$SOURCE_SHA256" || {
  echo "source checkpoint SHA-256 mismatch: $actual_sha" >&2; exit 1;
}

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q \
    tests/test_path_critic_pool_screen.py \
    tests/test_path_critic_calibration.py \
    tests/test_analyze_path_critic_decision_time.py \
    tests/test_drm_rl.py \
    tests/test_train_drm_rl.py
  "$PY" -m py_compile \
    scripts/train_drm_path_critic_pool_screen.py \
    scripts/analyze_path_critic_decision_time.py \
    scripts/train_drm_path_critic_calibration.py \
    train_drm_rl.py models/drm_rl.py
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
expected={'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
          'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172}}
assert d['task_groups']==expected,d['task_groups']
PY
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/cuda_smoke"
  if test -e "$smoke" && ! test -f "$smoke/PATH_CRITIC_POOL_SCREEN_COMPLETE"; then
    echo "refusing to overwrite incomplete CUDA smoke: $smoke" >&2
    exit 1
  fi
  "$PY" -u scripts/train_drm_path_critic_pool_screen.py \
    --source-config "$SOURCE_CONFIG" \
    --load-checkpoint "$SOURCE_CHECKPOINT" \
    --expected-checkpoint-sha256 "$SOURCE_SHA256" \
    --data-path "$TRAIN_DATA" --output-dir "$smoke" \
    --steps 1 --checkpoint-interval 1 \
    --prompt-batch-size 2 --group-size 2 --augmentation-views 2 \
    --gradient-boundaries 2 --inner-prompts 4 --outer-prompts 4 \
    --critic-hidden-size 32 --seed 820180 \
    --wandb-mode disabled --run-name drm_w2048_path_critic_pool_cuda_smoke
  "$PY" - "$smoke/summary.json" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1]); d=json.load(open(p))
assert d['protocol']['drm_parameter_updates']==0
assert d['protocol']['query_labels_loaded'] is False
assert d['protocol']['outer_gate_decision_mode']=='mean_path'
assert set(d['protocol']['feature_pools'])=={'mean','uncertainty','unresolved','instability','confidence'}
assert (p.parent/'PATH_CRITIC_POOL_SCREEN_COMPLETE').is_file()
PY
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

if test -f "$RUN_ROOT/PATH_CRITIC_POOL_SCREEN_COMPLETE"; then
  echo "path-critic pool screen already complete"
  exit 0
fi

"$PY" -u scripts/train_drm_path_critic_pool_screen.py \
  --source-config "$SOURCE_CONFIG" \
  --load-checkpoint "$SOURCE_CHECKPOINT" \
  --expected-checkpoint-sha256 "$SOURCE_SHA256" \
  --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT" \
  --steps 200 --checkpoint-interval 25 \
  --prompt-batch-size 8 --group-size 4 --augmentation-views 2 \
  --gradient-boundaries 4 --inner-prompts 64 --outer-prompts 64 \
  --critic-hidden-size 256 --critic-learning-rate 3e-4 \
  --critic-epochs 1 --critic-polyak 0.995 --seed 820181 \
  --wandb-project ARC-2026-DRM-RL --wandb-mode online \
  --run-name drm_w2048_annealed_path_critic_pool_screen_20260811

test -s "$RUN_ROOT/summary.json"
test -f "$RUN_ROOT/PATH_CRITIC_POOL_SCREEN_COMPLETE"
