#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
CONFIG="${DRM_SOURCE_CONFIG:-/media/jcole75/8T/arc2026-models/drm_w2048_ttt5k_20260808/all_config.yaml}"
CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm_w2048_ttt5k_20260808/step_5000}"
CHECKPOINT_SHA="${DRM_SOURCE_SHA256:-f603c5d8033712b4df3a2a5260482b157b9fedb4c2a8993efa88a185ce2b4d0b}"
DATA="${DRM_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
OUT="${DRM_OUTPUT_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_rollout_temperature_frontier_20260810}"

mkdir -p "$OUT" "$OUT/torchinductor_cache"
exec 9>"$OUT/launcher.lock"
flock -n 9 || { echo "temperature-frontier launcher already owns the lock"; exit 0; }
exec > >(tee -a "$OUT/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export WANDB_MODE=disabled
export DISABLE_COMPILE=1
export TORCHINDUCTOR_CACHE_DIR="$OUT/torchinductor_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for path in "$PY" "$CONFIG" "$CHECKPOINT" "$DATA/train/all__inputs.npy" \
  scripts/analyze_drm_rollout_temperature_frontier.py; do
  test -s "$path" || { echo "missing rollout-temperature input: $path" >&2; exit 1; }
done
echo "$CHECKPOINT_SHA  $CHECKPOINT" | sha256sum -c -

if ! test -f "$OUT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_local_w2048_rollout_temperature_frontier.sh
  "$PY" -m py_compile scripts/analyze_drm_rollout_temperature_frontier.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_rollout_temperature_frontier.py
  touch "$OUT/PREFLIGHT_COMPLETE"
fi

cat >"$OUT/manifest.txt" <<EOF
run_id=$(basename "$OUT")
started_at=$(date -Is)
protocol=frozen support-only 3x3 token/position rollout-temperature frontier
source_checkpoint=$CHECKPOINT
source_sha256=$CHECKPOINT_SHA
source_stage=width-2048 TTT-5000 before RL
data=$DATA
data_split=deterministic whole-task 20% holdout from official support reconstructions
query_labels_loaded=false
model_updates=0
dynamic_online_complete_augmentations=true
common_prompts=true
common_rollout_seed=true
prompts=48
group_size=4
token_temperatures=0.6 0.9 1.2
position_temperatures=0.25 0.5 1.0
baseline=token 0.9 position 0.5
quality_guards=at most 2pp trajectory-exact and 0.5pp cell-accuracy regression
selection=mixed exact groups, oracle group exact, shaped reward std, trajectory exact, distance to baseline
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then exit 0; fi

if ! test -f "$OUT/ROLLOUT_TEMPERATURE_FRONTIER_COMPLETE"; then
  "$PY" -u scripts/analyze_drm_rollout_temperature_frontier.py \
    --source-config "$CONFIG" --load-checkpoint "$CHECKPOINT" \
    --expected-checkpoint-sha256 "$CHECKPOINT_SHA" \
    --data-path "$DATA" --output-dir "$OUT" \
    --prompts 48 --prompt-batch-size 4 --group-size 4 \
    --holdout-fraction 0.20 --seed 826105 \
    --baseline-arm t09_p05 \
    --maximum-exact-regression 0.02 --maximum-cell-regression 0.005 \
    --arm t06_p025:0.6:0.25 \
    --arm t06_p05:0.6:0.5 \
    --arm t06_p10:0.6:1.0 \
    --arm t09_p025:0.9:0.25 \
    --arm t09_p05:0.9:0.5 \
    --arm t09_p10:0.9:1.0 \
    --arm t12_p025:1.2:0.25 \
    --arm t12_p05:1.2:0.5 \
    --arm t12_p10:1.2:1.0
fi

"$PY" - "$OUT/summary.json" <<'PY_VALIDATE'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['status']=='complete'
assert x['model_updates']==0 and x['query_labels_loaded'] is False
assert x['dynamic_online_complete_augmentations'] is True
assert x['prompts']==48 and x['group_size']==4 and len(x['arms'])==9
assert x['quality_guards']['baseline_arm']=='t09_p05'
for row in x['arms']:
    assert row['metrics']['groups']==48 and row['metrics']['trajectories']==192
    for value in row['metrics'].values():
        if isinstance(value,float): assert math.isfinite(value)
print(json.dumps(x['selected'],indent=2))
PY_VALIDATE

echo "[$(date -Is)] rollout-temperature frontier complete"
