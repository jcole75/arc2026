#!/usr/bin/env bash
set -euo pipefail

# Zero-update SRPO-style feasibility gate on the annealed conjoint post-TTT
# checkpoint. It is serialized behind the current full-suite and RL queue and
# never reads query labels.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_srpo_reset_diagnostic_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
MASKGRPO_RUN="${DRM_MASKGRPO_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_maskgrpo_truncation_rl_20260810}"
CONFIDENCE_RUN="${DRM_CONFIDENCE_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_confidence_reference_scheduler_rl_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_self_reset_suffix_diagnostic_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
MAX_PROMPTS="${DRM_MAX_PROMPTS:-64}"
PROMPT_BATCH="${DRM_PROMPT_BATCH:-2}"
SEED="${DRM_SEED:-820102}"

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another self-reset diagnostic launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

for marker in \
  "$CONJOINT_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE" \
  "$MASKGRPO_RUN/MASKGRPO_TRUNCATION_RL_COMPLETE" \
  "$CONFIDENCE_RUN/CONFIDENCE_REFERENCE_SCHEDULER_COMPLETE"; do
  while ! test -f "$marker"; do
    echo "[$(date -Is)] waiting for serialized predecessor: $marker"
    sleep 60
  done
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] CUDA compute process present after predecessors; waiting"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DISABLE_COMPILE=1

for path in \
  "$CONJOINT_RUN/combined_summary.json" \
  "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$TRAIN_DATA/train/all__inputs.npy" \
  "$TRAIN_DATA/train/all__labels.npy" \
  scripts/diagnose_self_reset_suffixes.py \
  scripts/select_conjoint_rl_transfer_sources.py; do
  test -s "$path" || { echo "missing self-reset input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_self_reset_suffix_diagnostic.sh
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py \
    scripts/diagnose_self_reset_suffixes.py
  "$PY" -m pytest -q tests/test_diagnose_self_reset_suffixes.py \
    tests/test_train_drm_rl.py tests/test_drm_rl.py -k self_reset
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

"$PY" scripts/select_conjoint_rl_transfer_sources.py \
  --summary "$CONJOINT_RUN/combined_summary.json" \
  --output "$RUN_ROOT/selected_sources.json"
eval "$("$PY" - "$RUN_ROOT/selected_sources.json" <<'PY_SOURCE'
import json,shlex,sys
rows={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
row=rows['input_denoising_lite_annealed_aux']
print('SOURCE_CHECKPOINT='+shlex.quote(row['checkpoint']))
print('SOURCE_CONFIG='+shlex.quote(row['source_config']))
print('SOURCE_SHA256='+shlex.quote(row['checkpoint_sha256']))
PY_SOURCE
)"
test -s "$SOURCE_CHECKPOINT"
test -s "$SOURCE_CONFIG"
echo "$SOURCE_SHA256  $SOURCE_CHECKPOINT" | sha256sum -c -

"$PY" - "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" <<'PY_PROVENANCE'
import json,sys
audit=json.load(open(sys.argv[1])); manifest=json.load(open(sys.argv[2]))
assert audit['status']=='pass' and audit['adaptation_split']=='train'
assert audit['adaptation_test_set_mode'] is False
assert audit['query_labels_loaded_by_adaptation'] is False
assert audit['train_rows']==758 and audit['test_query_rows']==272
assert manifest['num_aug']==0
assert manifest['task_groups']=={
  'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
  'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
PY_PROVENANCE

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
protocol=zero-update SRPO-style self-localized suffix diagnostic
source_arm=input_denoising_lite_annealed_aux
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA256
source_config=$SOURCE_CONFIG
training_data=$TRAIN_DATA
data_split=train support only; query labels never loaded
optimizer_updates=0
candidate_arms=8 full; 4 base plus 4 random-reset suffix; 4 base plus 4 self-reset suffix
source_trajectory=failed among first 4 when available; same source for random and self-reset
self_reset_signal=normalized entropy plus confidence regression plus proposal revision
reset_endpoints=excluded
max_prompts=$MAX_PROMPTS
prompt_batch=$PROMPT_BATCH
base_rollouts=8
retained_base_rollouts=4
suffix_branches=4
token_temperature=0.9
position_temperature=0.5
seed=$SEED
promotion_gate=self-reset strictly improves mixed-outcome frequency over both controls without reducing mean max support reward
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then exit 0; fi

if ! test -f "$RUN_ROOT/SELF_RESET_SUFFIX_DIAGNOSTIC_COMPLETE"; then
  "$PY" -u scripts/diagnose_self_reset_suffixes.py \
    --source-config "$SOURCE_CONFIG" \
    --load-checkpoint "$SOURCE_CHECKPOINT" \
    --data-path "$TRAIN_DATA" \
    --output-dir "$RUN_ROOT" \
    --max-prompts "$MAX_PROMPTS" \
    --prompt-batch-size "$PROMPT_BATCH" \
    --base-rollouts 8 --retained-base-rollouts 4 --suffix-branches 4 \
    --token-temperature 0.9 --position-temperature 0.5 \
    --seed "$SEED" --disable-compile
fi

"$PY" - "$RUN_ROOT/summary.json" "$MAX_PROMPTS" <<'PY_VALIDATE'
import json,math,sys
x=json.load(open(sys.argv[1])); expected=int(sys.argv[2])
assert x['status']=='complete' and x['optimizer_updates']==0
assert x['query_labels_loaded'] is False and x['prompt_count']==expected
assert set(x['arms'])=={
  'eight_full_rollouts',
  'four_base_four_random_suffix',
  'four_base_four_self_reset_suffix',
}
for row in x['arms'].values():
  assert row['candidates_per_prompt']==8
  for key,value in row.items():
    if isinstance(value,float): assert math.isfinite(value),(key,value)
PY_VALIDATE

echo "[$(date -Is)] self-reset suffix diagnostic complete"
