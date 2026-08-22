#!/usr/bin/env bash
set -euo pipefail

# Current-source answer-correctness head diagnostic. The width-2048 DRM stays
# frozen; only a small path-state value head learns from official support
# outputs. Whole tasks are held out from head updates, and no query labels are
# loaded. A failed calibration gate terminates the idea before policy RL.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
REFERENCE_RUN="${DRM_REFERENCE_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_conjoint50k_spatial_frontier_screen_20260810/SPATIAL_FRONTIER_SCREEN_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_annealed_current_path_critic_calibration_20260810}"
SOURCE_CONFIG="$REFERENCE_RUN/ttt/input_denoising_lite_annealed_aux/all_config.yaml"
SOURCE_CHECKPOINT="$REFERENCE_RUN/ttt/input_denoising_lite_annealed_aux/step_6250"
SOURCE_SHA256=9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another current path-critic launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized clean-tail predecessor"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for its CUDA context to exit"
  sleep 10
done

for path in "$PY" "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing current path-critic input: $path" >&2; exit 1; }
done
test "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" = "$SOURCE_SHA256"

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_path_critic_calibration.py \
    tests/test_current_path_critic_launcher.py
  "$PY" -m py_compile scripts/train_drm_path_critic_calibration.py
  bash -n scripts/run_gh200_w2048_current_path_critic_calibration.sh
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" <<'PY_PREFLIGHT'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['num_aug']==0
assert x['task_groups']=={
 'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
 'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
PY_PREFLIGHT
  if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
    smoke="$RUN_ROOT/cuda_smoke"
    test ! -e "$smoke/protocol.json" || {
      echo "refusing to overwrite incomplete path-critic CUDA smoke" >&2; exit 1;
    }
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u scripts/train_drm_path_critic_calibration.py \
        --source-config "$SOURCE_CONFIG" \
        --load-checkpoint "$SOURCE_CHECKPOINT" \
        --expected-checkpoint-sha256 "$SOURCE_SHA256" \
        --data-path "$TRAIN_DATA" --output-dir "$smoke" \
        --steps 1 --prompt-batch-size 2 --group-size 2 \
        --augmentation-views 2 --gradient-boundaries 2 \
        --calibration-prompts 4 --holdout-fraction 0.20 \
        --critic-hidden-size 64 --critic-learning-rate 3e-4 \
        --critic-epochs 1 --critic-polyak 0.995 \
        --token-temperature 0.9 --position-temperature 0.5 \
        --checkpoint-interval 1 --seed 820081 \
        --calibration-selection terminal --wandb-mode disabled
    "$PY" - "$smoke/protocol.json" "$smoke/critic_step_1.pt" <<'PY_SMOKE'
import json,sys,torch
protocol=json.load(open(sys.argv[1]))
assert protocol['drm_parameter_updates']==0
assert set(protocol['heads'])=={'reward_critic','exact_critic'}
assert protocol['exact_reward_mode']=='decoded'
assert protocol['exact_label_semantics']==(
 'evaluator_maximum_color_rectangle_at_augmented_output_origin')
checkpoint=torch.load(sys.argv[2],map_location='cpu',weights_only=False)
for key in ('critic','target_critic','exact_critic','target_exact_critic'):
 assert checkpoint.get(key),key
assert checkpoint['step']==1
PY_SMOKE
    touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
  fi
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA256
source_role=practical annealed-conjoint post-TTT width-2048 checkpoint
drm_parameter_updates=0
heads=matched 256-wide shaped-reward regressor and evaluator-decoded-exact classifier
exact_reward_mode=decoded
training_data=758 official support pairs with dynamic online complete augmentation
split=deterministic whole-task 80/20 train/held-out split
query_labels_loaded=false
steps=200
prompt_batch=8
group_size=4
augmentation_views=2
trajectory_rows_per_update=64
gradient_boundaries=4
held_out_calibration_prompts=64
gate=decoded-exact head AUC and recall must beat reward head plus label-free baselines; reward Pearson must beat label-free baselines
calibration_selection=prespecified terminal checkpoint at step 200
policy_rl=not authorized by this diagnostic; requires a passing gate and separate decision
EOF

if ! test -f "$RUN_ROOT/PATH_CRITIC_CALIBRATION_COMPLETE"; then
  test ! -e "$RUN_ROOT/protocol.json" || {
    echo "refusing to overwrite incomplete current path-critic run" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online \
    "$PY" -u scripts/train_drm_path_critic_calibration.py \
      --source-config "$SOURCE_CONFIG" \
      --load-checkpoint "$SOURCE_CHECKPOINT" \
      --expected-checkpoint-sha256 "$SOURCE_SHA256" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT" \
      --steps 200 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --gradient-boundaries 4 \
      --calibration-prompts 64 --holdout-fraction 0.20 \
      --critic-hidden-size 256 --critic-learning-rate 3e-4 \
      --critic-epochs 1 --critic-polyak 0.995 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --checkpoint-interval 25 --seed 820081 \
      --calibration-selection terminal \
      --wandb-project ARC-2026-DRM-RL \
      --run-name drm_w2048_annealed_current_path_critic_calibration_20260810 \
      --wandb-mode online
fi

test -s "$RUN_ROOT/summary.json"
test -f "$RUN_ROOT/PATH_CRITIC_CALIBRATION_COMPLETE"
test -f "$RUN_ROOT/VGB_GATE_PASSED" -o -f "$RUN_ROOT/VGB_GATE_REJECTED"
echo "[$(date -Is)] current frozen-DRM correctness-head calibration complete"
