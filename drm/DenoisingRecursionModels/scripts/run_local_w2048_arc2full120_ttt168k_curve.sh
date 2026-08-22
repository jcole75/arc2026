#!/usr/bin/env bash
set -euo pipefail

# Repeat the ARC2-full120 matched-exposure TTT run, preserving materialized EMA
# checkpoints every 2k updates.  AIRV-8 screens the curve; exactly one point is
# promoted by the predeclared metric order to AIRV-32.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
RUN_ROOT="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_arc2full120_ttt168k_curve_20260811}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt}"
CHALLENGES="${DRM_ARC2_CHALLENGES:-/home/jcole75/arc2026/data/arc-agi-2_evaluation_challenges.json}"
SOLUTIONS="${DRM_ARC2_SOLUTIONS:-/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json}"
TTT_DATA="$EXTERNAL/arc2026-data/drm/arc2_full120_ttt_aug0_seed20260810"
EVAL8_DATA="$EXTERNAL/arc2026-data/drm/arc2_full120_airv8_seed20260811"
EVAL32_DATA="$EXTERNAL/arc2026-data/drm/arc2_full120_airv32_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2full_only_eval
TTT_BATCH=12
TTT_STEPS=14000
TTT_EXAMPLES=168000
EVAL_BATCH=128
SEED=20260810
SNAPSHOTS=(2000 4000 6000 8000 10000 12000 14000)

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2; exit 1;
}
test -x "$PY" && test -s "$SOURCE" && test -s "$CHALLENGES" && test -s "$SOLUTIONS" || {
  echo "missing local runner prerequisite" >&2; exit 1;
}
mkdir -p "$RUN_ROOT" "$RUN_ROOT/ttt" "$RUN_ROOT/evals/airv8" "$RUN_ROOT/evals/airv32" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another launcher owns $RUN_ROOT"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="$RUN_ROOT/wandb"
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] waiting for local CUDA compute process"
  sleep 30
done

build_data() {
  local output="$1" aug="$2"
  if ! test -s "$output/eval_suite_manifest.json"; then
    "$PY" dataset/build_arc_eval_suite.py \
      --arc2-challenges "$CHALLENGES" --arc2-solutions "$SOLUTIONS" \
      --arc2-group-name arc2_full120 --arc2-only --num-aug "$aug" \
      --seed "$SEED" --output-dir "$output"
  fi
}
build_data "$TTT_DATA" 0
build_data "$EVAL8_DATA" 8
build_data "$EVAL32_DATA" 32

"$PY" - "$TTT_DATA" "$EVAL8_DATA" "$EVAL32_DATA" "$RUN_ROOT/protocol.json" <<'PY'
import json
import sys
from pathlib import Path
ttt, eval8, eval32, output = map(Path, sys.argv[1:])
expected = {'arc2_full120': {'tasks': 120, 'support_pairs': 358, 'query_outputs': 172}}
for root, aug in ((ttt, 0), (eval8, 8), (eval32, 32)):
    manifest = json.loads((root / 'eval_suite_manifest.json').read_text())
    assert manifest['task_groups'] == expected, manifest['task_groups']
    assert manifest['num_aug'] == aug, manifest['num_aug']
payload = {
  'status': 'validated', 'task_group': 'arc2_full120', 'arc15_included': False,
  'ttt_steps': 14000, 'ttt_batch': 12, 'ttt_examples': 168000,
  'ema_snapshot_steps': [2000, 4000, 6000, 8000, 10000, 12000, 14000],
  'screen': {'airv': 8, 'selection_order': ['pass@2','pass@1','pass@8','dense_accuracy']},
  'confirmation': {'airv': 32},
  'note': 'adaptation-on-evaluation-set protocol; not held-out generalization',
}
tmp = output.with_suffix('.tmp')
tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
tmp.replace(output)
PY

FINAL="$RUN_ROOT/ttt/step_$TTT_STEPS"
if ! test -s "$FINAL"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$TTT_DATA" \
    --output-dir "$RUN_ROOT/ttt" --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" \
    --log-every 25 --checkpoint-every 500 --recovery-keep 28 \
    --ema-snapshot-steps "${SNAPSHOTS[@]}" --ema-rate 0.99 \
    --wandb-mode online --wandb-project arc2026-drm-full-eval \
    --wandb-run-name drm_w2048_arc2full120_ttt168k_curve_20260811 \
    --wandb-run-id drm-w2048-arc2full120-ttt168k-curve-20260811 \
    global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
    lr=3e-5 lr_min_ratio=0.1 lr_warmup_steps=500 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi
for step in "${SNAPSHOTS[@]}"; do
  test -s "$RUN_ROOT/ttt/step_$step" || { echo "missing EMA snapshot $step" >&2; exit 1; }
done
touch "$RUN_ROOT/TTT_COMPLETE"

for step in "${SNAPSHOTS[@]}"; do
  out="$RUN_ROOT/evals/airv8/step_$step"
  metrics="$out/step_$step/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=online "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$RUN_ROOT/ttt/step_$step" --output-dir "$out" \
      --step "$step" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL8_DATA]" "data_paths_test=[$EVAL8_DATA]" eval_seed="$SEED" \
      "evaluators.0.pass_Ks=[1,2,5,8]"
  fi
done

WINNER="$($PY - "$RUN_ROOT" "${SNAPSHOTS[@]}" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1]); steps = [int(x) for x in sys.argv[2:]]
rows = []
for step in steps:
    path = root / 'evals' / 'airv8' / f'step_{step}' / f'step_{step}' / 'metrics.json'
    m = json.loads(path.read_text())['metrics']
    rows.append({'step': step, 'pass@1': m['ARC/arc2_full120/pass@1'], 'pass@2': m['ARC/arc2_full120/pass@2'], 'pass@8': m['ARC/arc2_full120/pass@8'], 'dense_accuracy': m['all']['accuracy']})
winner = max(rows, key=lambda row: (row['pass@2'], row['pass@1'], row['pass@8'], row['dense_accuracy']))
payload = {'status': 'screen_complete', 'selection_order': ['pass@2','pass@1','pass@8','dense_accuracy'], 'rows': rows, 'winner': winner}
out = root / 'airv8_screen.json'; tmp = out.with_suffix('.tmp')
tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n'); tmp.replace(out)
print(winner['step'])
PY
)"
test -n "$WINNER"
touch "$RUN_ROOT/AIRV8_COMPLETE"

OUT="$RUN_ROOT/evals/airv32/step_$WINNER"
METRICS="$OUT/step_$WINNER/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$RUN_ROOT/ttt/step_$WINNER" --output-dir "$OUT" \
    --step "$WINNER" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL32_DATA]" "data_paths_test=[$EVAL32_DATA]" eval_seed="$SEED" \
    "evaluators.0.pass_Ks=[1,2,5,10,32]"
fi
"$PY" - "$METRICS" "$RUN_ROOT/protocol.json" "$RUN_ROOT/airv8_screen.json" <<'PY'
import json
import sys
from pathlib import Path
metrics, protocol, screen = map(Path, sys.argv[1:])
m = json.loads(metrics.read_text())['metrics']; p = json.loads(protocol.read_text()); s = json.loads(screen.read_text())
assert p['arc15_included'] is False and p['ttt_examples'] == 168000
assert s['winner']['step'] == int(metrics.parent.name.removeprefix('step_'))
assert all(not key.startswith('ARC/arc15') for key in m)
for key in ('ARC/arc2_full120/pass@1','ARC/arc2_full120/pass@2','ARC/arc2_full120/pass@32'):
    assert key in m, key
PY
touch "$RUN_ROOT/AIRV32_COMPLETE"
touch "$RUN_ROOT/COMPLETE"
echo "[$(date -Is)] ARC2 full120 TTT curve complete; AIRV32 winner=$WINNER"
