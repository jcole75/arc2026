#!/usr/bin/env bash
set -euo pipefail

# Build the fixed low-cost development benchmark used for iterative DRM
# selection: established ARC-2 holdout30 plus the first 20 tasks in the
# checksummed ARC-1.5 hard100 source. Selection never inspects solutions.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SEED="${DRM_DEV50_SEED:-20260810}"
ARC2_C="$BASE/data/arc2_holdout30_sources/challenges.json"
ARC2_S="$BASE/data/arc2_holdout30_sources/solutions.json"
ARC15_C="$BASE/data/eval_sources/arc-agi-1-5_eval_set_100_hard_challenges.json"
ARC15_S="$BASE/data/eval_sources/arc-agi-1-5_eval_set_100_hard_solutions.json"

cd "$ROOT"
export PYTHONPATH="$ROOT"

validate_suite() {
  local output="$1" augmentations="$2"
  "$PY" - "$output/eval_suite_manifest.json" "$augmentations" "$ARC15_C" <<'PY_VALIDATE'
import json,sys
manifest=json.load(open(sys.argv[1])); source=json.load(open(sys.argv[3]))
assert manifest['num_aug']==int(sys.argv[2])
assert manifest['arc2_group_name']=='arc2_holdout30'
assert manifest['arc15_group_name']=='arc15_hard20'
assert manifest['arc15_selection']=={
  'rule':'checksummed_source_order_prefix',
  'task_limit':20,
  'selected_task_ids':list(source)[:20],
}
groups=manifest['task_groups']
assert groups['arc2_holdout30']['tasks']==30
assert groups['arc2_holdout30']['support_pairs']==94
assert groups['arc2_holdout30']['query_outputs']==50
assert groups['arc15_hard20']['tasks']==20
assert groups['arc15_hard20']['query_outputs']==20
assert sum(group['tasks'] for group in groups.values())==50
assert sum(group['query_outputs'] for group in groups.values())==70
PY_VALIDATE
  test -s "$output/test_puzzles.json"
  test -s "$output/train/dataset.json"
}

for augmentations in 0 32; do
  output="$BASE/data/arc15_hard20_arc2_holdout30_aug${augmentations}_seed${SEED}"
  if validate_suite "$output" "$augmentations" 2>/dev/null; then
    echo "[$(date -Is)] reusing $output"
    continue
  fi
  staging="${output}.building.$$"
  rm -rf "$staging"
  "$PY" dataset/build_arc_eval_suite.py \
    --arc2-challenges "$ARC2_C" --arc2-solutions "$ARC2_S" \
    --arc2-group-name arc2_holdout30 \
    --arc15-challenges "$ARC15_C" --arc15-solutions "$ARC15_S" \
    --arc15-group-name arc15_hard20 --arc15-task-limit 20 \
    --output-dir "$staging" --seed "$SEED" --num-aug "$augmentations"
  validate_suite "$staging" "$augmentations"
  rm -rf "$output"
  mv "$staging" "$output"
  echo "[$(date -Is)] built $output"
done

touch "$BASE/data/ARC_DEV50_SUITES_COMPLETE"
