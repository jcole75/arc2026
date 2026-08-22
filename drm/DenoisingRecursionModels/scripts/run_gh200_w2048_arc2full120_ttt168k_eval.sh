#!/usr/bin/env bash
set -euo pipefail

# Matched-exposure ARC-AGI-2-only evaluation.  The previous local TTT run used
# 3,500 x batch-12 samples on ARC2 holdout30.  This applies the same per-task
# exposure to all 120 ARC2 tasks: 14,000 x batch-12 = 168,000 samples.  ARC1.5
# is intentionally absent from both the TTT pool and evaluator.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_arc2full120_ttt168k_eval_20260811}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000}"
CHALLENGES="$BASE/data/eval_sources/arc-agi-2_evaluation_challenges.json"
SOLUTIONS="$BASE/data/eval_sources/arc-agi-2_evaluation_solutions.json"
TTT_DATA="$BASE/data/arc2_full120_ttt_aug0_seed20260811"
EVAL_DATA="$BASE/data/arc2_full120_airv32_seed20260811"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2full_only_eval
TTT_BATCH=12
TTT_STEPS=14000
TTT_EXAMPLES=168000
EVAL_BATCH=192
SEED=20260811

test -x "$PY" || { echo "missing Python: $PY" >&2; exit 1; }
test -s "$SOURCE" || { echo "missing source checkpoint: $SOURCE" >&2; exit 1; }
test -s "$CHALLENGES" && test -s "$SOLUTIONS" || { echo "missing ARC2 source JSON" >&2; exit 1; }
mkdir -p "$RUN_ROOT" "$RUN_ROOT/ttt" "$RUN_ROOT/eval" "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="$RUN_ROOT/wandb"
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"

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
build_data "$EVAL_DATA" 32

"$PY" - "$TTT_DATA" "$EVAL_DATA" "$RUN_ROOT/protocol.json" <<'PY'
import json
import sys
from pathlib import Path
ttt, evaluation, output = map(Path, sys.argv[1:])
tm = json.loads((ttt / 'eval_suite_manifest.json').read_text())
em = json.loads((evaluation / 'eval_suite_manifest.json').read_text())
expected = {'arc2_full120': {'tasks': 120, 'support_pairs': 358, 'query_outputs': 172}}
assert tm['task_groups'] == expected, tm['task_groups']
assert em['task_groups'] == expected, em['task_groups']
assert tm['num_aug'] == 0 and em['num_aug'] == 32
payload = {
  'status': 'validated', 'source_checkpoint': '/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000',
  'task_group': 'arc2_full120', 'arc15_included': False,
  'ttt_steps': 14000, 'ttt_batch': 12, 'ttt_examples': 168000,
  'ttt_data': str(ttt), 'evaluation_data': str(evaluation),
  'evaluation_views': 32,
  'note': 'adaptation-on-evaluation-set protocol; not held-out generalization',
}
tmp = output.with_suffix('.tmp')
tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
tmp.replace(output)
PY

ADAPTED="$RUN_ROOT/ttt/step_$TTT_STEPS"
if ! test -s "$ADAPTED"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$TTT_DATA" \
    --output-dir "$RUN_ROOT/ttt" --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" \
    --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
    --ema-snapshot-steps "$TTT_STEPS" --ema-rate 0.99 \
    --wandb-mode online --wandb-project arc2026-drm-full-eval \
    --wandb-run-name drm_w2048_arc2full120_ttt168k_20260811 \
    --wandb-run-id drm-w2048-arc2full120-ttt168k-20260811 \
    global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
    lr=3e-5 lr_min_ratio=0.1 lr_warmup_steps=500 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi
test -s "$ADAPTED" || { echo "missing adapted checkpoint: $ADAPTED" >&2; exit 1; }
touch "$RUN_ROOT/TTT_COMPLETE"

METRICS="$RUN_ROOT/eval/step_$TTT_STEPS/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$ADAPTED" --output-dir "$RUN_ROOT/eval" \
    --step "$TTT_STEPS" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" eval_seed="$SEED" \
    "evaluators.0.pass_Ks=[1,2,5,10,32]"
fi
"$PY" - "$METRICS" "$RUN_ROOT/protocol.json" <<'PY'
import json
import sys
from pathlib import Path
metrics, protocol = map(Path, sys.argv[1:])
m = json.loads(metrics.read_text())['metrics']
p = json.loads(protocol.read_text())
assert p['arc15_included'] is False and p['ttt_examples'] == 168000
assert all(not key.startswith('ARC/arc15') for key in m), sorted(m)
for key in ('ARC/arc2_full120/pass@1', 'ARC/arc2_full120/pass@2', 'ARC/arc2_full120/pass@32'):
    assert key in m, key
print(json.dumps({key: m[key] for key in m if key.startswith('ARC/')}, indent=2, sort_keys=True))
PY
touch "$RUN_ROOT/EVAL_COMPLETE"
touch "$RUN_ROOT/COMPLETE"
echo "[$(date -Is)] ARC2 full120 matched-exposure evaluation complete"
