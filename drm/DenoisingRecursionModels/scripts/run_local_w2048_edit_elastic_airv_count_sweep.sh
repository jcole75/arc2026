#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_ROOT=/media/jcole75/8T/arc2026-data/drm
CHALLENGES=/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30/arc-agi-2_evaluation_holdout30_challenges.json
SOLUTIONS=/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30/arc-agi-2_evaluation_holdout30_solutions.json
BASE=/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802
CHECKPOINT="$BASE/checkpoints/step_2000"
RUN="$BASE/airv_count_sweep_seed20260803"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
EVAL_BATCH=128
EVAL_SEED=20260803
COUNTS=(8 16 32 64 128)

cd "$ROOT"
for path in "$PY" "$CHECKPOINT" "$CHALLENGES" "$SOLUTIONS"; do [[ -s "$path" ]]; done
mkdir -p "$RUN/suites" "$RUN/evals"
exec > >(tee -a "$RUN/run.log") 2>&1

printf '%s\n' 'checkpoint_ttt_steps=2000' 'checkpoint_ttt_examples=24000' \
  "airv_counts=${COUNTS[*]}" "suite_seed=$EVAL_SEED" "eval_batch=$EVAL_BATCH" \
  "started_at=$(date -Is)"

for count in "${COUNTS[@]}"; do
  suite="$RUN/suites/aug$count"
  if [[ ! -s "$suite/eval_suite_manifest.json" ]]; then
    mkdir -p "$suite"
    PYTHONPATH="$ROOT" "$PY" dataset/build_arc_eval_suite.py --arc2-only \
      --arc2-challenges "$CHALLENGES" --arc2-solutions "$SOLUTIONS" \
      --output-dir "$suite" --seed "$EVAL_SEED" --num-aug "$count"
  fi
  [[ -s "$suite/eval_suite_manifest.json" ]]
done

for count in "${COUNTS[@]}"; do
  suite="$RUN/suites/aug$count"
  output="$RUN/evals/aug$count"
  metrics="$output/step_2000/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$output"
    pass_list="1,2,5"
    (( count >= 8 )) && pass_list="$pass_list,${count}"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$CHECKPOINT" --output-dir "$output" --step 2000 \
        "global_batch_size=$EVAL_BATCH" "data_paths=[$suite]" \
        "data_paths_test=[$suite]" "eval_seed=$EVAL_SEED" \
        "evaluators.0.pass_Ks=[$pass_list]"
  fi
  [[ -s "$metrics" ]]
done

"$PY" - "$RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); rows=[]
for count in (8,16,32,64,128):
    manifest=json.loads((root/'suites'/f'aug{count}'/'eval_suite_manifest.json').read_text())
    m=json.loads((root/'evals'/f'aug{count}'/'step_2000'/'metrics.json').read_text())['metrics']
    row={'airv_count':count,'suite_seed':manifest['seed'],'ttt_steps':2000,'ttt_examples':24000,
         'dense_accuracy':m['all']['accuracy'],'exact_accuracy':m['all']['exact_accuracy'],'lm_loss':m['all']['lm_loss']}
    for k in (1,2,5,10,32,64,128):
        key=f'ARC/arc2_holdout30/pass@{k}'
        if key in m: row[f'pass@{k}']=m[key]
    rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
PY
touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
