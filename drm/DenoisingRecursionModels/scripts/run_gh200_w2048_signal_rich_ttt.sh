#!/usr/bin/env bash
set -euo pipefail

# Paper-grounded mask-time TTT screen.  The middle window is the paper's
# recognition/perplexity setting; the high-noise window is its best setting for
# generative reasoning.  Uniform and high are continued by design, so query
# labels never choose the long arm.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_signal_rich_ttt_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_signal_rich_ttt_20260810}"
SOURCE="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000"
SOURCE_SHA256=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL_DATA="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
FACTORIAL_MARKER="$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE"
RL_QUEUE_MARKER="$BASE/runs/drm_w2048_step1600k_ttt5k_tp_grpo_inspired_rl_20260810/TP_GRPO_INSPIRED_RL_COMPLETE"
TTT_BATCH=16
EVAL_BATCH=192
EVAL_SEED=20260808

mkdir -p "$RUN_ROOT" "$RUN_ROOT/ttt" "$RUN_ROOT/evals" \
  "$RUN_ROOT/torchinductor_cache" "$RUN_ROOT/wandb"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another signal-rich TTT launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

for marker in "$FACTORIAL_MARKER" "$RL_QUEUE_MARKER"; do
  while ! test -f "$marker"; do
    echo "[$(date -Is)] waiting for serialized predecessor: $marker"
    sleep 60
  done
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] CUDA compute process present after predecessor; waiting"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
export WANDB_DIR="$RUN_ROOT/wandb"
source "$BASE/secrets.env" 2>/dev/null || true

test -x "$PY"
test -s "$SOURCE"
echo "$SOURCE_SHA256  $SOURCE" | sha256sum -c -
for path in \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$TRAIN_DATA/train/all__inputs.npy" \
  "$TRAIN_DATA/train/all__labels.npy" \
  "$EVAL_DATA/eval_suite_manifest.json" \
  scripts/summarize_signal_rich_ttt.py; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_signal_rich_ttt.sh
  "$PY" -m py_compile scripts/summarize_signal_rich_ttt.py
  "$PY" scripts/audit_ttt_data_separation.py \
    --finetune-source finetune_checkpoint.py \
    --data-root "$TRAIN_DATA" \
    --output "$RUN_ROOT/ttt_data_separation_audit.json"
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL_DATA/eval_suite_manifest.json" <<'PY_PREFLIGHT'
import json,sys
train=json.load(open(sys.argv[1])); evaluation=json.load(open(sys.argv[2]))
expected={
    'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
    'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert train['num_aug']==0 and evaluation['num_aug']==32
assert train['task_groups']==evaluation['task_groups']==expected
PY_PREFLIGHT
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

declare -A MINIMUM=( [uniform]=0.0 [middle]=0.45 [high]=0.5 )
declare -A MAXIMUM=( [uniform]=1.0 [middle]=0.55 [high]=1.0 )

train_to() {
  local arm="$1" target="$2"
  local out="$RUN_ROOT/ttt/$arm"
  local checkpoint="$out/step_$target"
  mkdir -p "$out"
  if ! test -s "$checkpoint"; then
    echo "[$(date -Is)] TTT arm=$arm target=$target window=[${MINIMUM[$arm]},${MAXIMUM[$arm]}]"
    env DISABLE_COMPILE=1 WANDB_MODE=online \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
        --output-dir "$out" --adapt-epochs "$target" --max-steps "$target" \
        --resume --log-every 25 --checkpoint-every "$target" \
        --recovery-keep 3 --ema-snapshot-steps "$target" --ema-rate 0.99 \
        --wandb-mode online --wandb-project arc2026-drm-signal-rich-ttt \
        --wandb-run-name "drm_w2048_signal_rich_${arm}_ttt6250_20260810" \
        --wandb-run-id "drm-w2048-signal-rich-${arm}-ttt6250-20260810" \
        global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
        lr=3e-5 lr_min_ratio=1.0 lr_warmup_steps=400 \
        augment_train=true augment_dihedral=true augment_color=true \
        augment_translate=true \
        +arch.diffusion_training_timestep_min_fraction="${MINIMUM[$arm]}" \
        +arch.diffusion_training_timestep_max_fraction="${MAXIMUM[$arm]}"
  fi
  test -s "$checkpoint"
}

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" <<'PY_METRICS'
import sys
from pathlib import Path
from scripts.summarize_conjoint_full_eval import _row
row=_row(Path(sys.argv[1]))
assert row['checkpoint']==sys.argv[2]
assert row['step']==int(sys.argv[3])
assert row['airv_views']==32
PY_METRICS
}

evaluate_one() {
  local arm="$1" step="$2"
  local checkpoint="$RUN_ROOT/ttt/$arm/step_$step"
  local out="$RUN_ROOT/evals/step$step/$arm/airv32"
  local metrics="$out/step_$step/metrics.json"
  if ! metrics_valid "$metrics" "$checkpoint" "$step"; then
    mkdir -p "$out"
    env DISABLE_COMPILE=1 \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
        "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        "evaluators.0.pass_Ks=[1,2,5,10,32]"
  fi
  metrics_valid "$metrics" "$checkpoint" "$step"
}

# Short mechanistic screen.  All three arms are run and reported.
for arm in uniform middle high; do
  train_to "$arm" 625
  evaluate_one "$arm" 625
done

# Prespecified long comparison: high-noise is the paper's generative arm.
# Middle is not promoted based on these query results.
for target in 3500 6250; do
  for arm in uniform high; do
    train_to "$arm" "$target"
    evaluate_one "$arm" "$target"
  done
done

"$PY" scripts/summarize_signal_rich_ttt.py --run-root "$RUN_ROOT"
test -s "$RUN_ROOT/summary.json"
test -s "$RUN_ROOT/summary.md"
touch "$RUN_ROOT/SIGNAL_RICH_TTT_COMPLETE"
echo "[$(date -Is)] signal-rich mask-time TTT experiment complete"
