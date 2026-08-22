#!/usr/bin/env bash
set -euo pipefail

# Step-GRPO eligibility gate for DRM diffusion early exit.  This produces no
# updates and is serialized after the existing joined terminal cell-credit
# screen. A later RL launcher may consume the selected support-calibrated
# threshold only when the diagnostic explicitly promotes it.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_step_grpo_halting_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
PREDECESSOR="${DRM_PREDECESSOR:-$BASE/runs/drm_w2048_token_exact_small_conflict_20260810/TOKEN_EXACT_SMALL_CONFLICT_COMPLETE}"
DATA="${DRM_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step_grpo_halting_diagnostic_20260810}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval

mkdir -p "$RUN_ROOT" "$RUN_ROOT/trace" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/queue.lock"
flock -n 9 || { echo "another Step-GRPO diagnostic owns the queue lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$PREDECESSOR"; do
  echo "[$(date -Is)] waiting for unique joined queue predecessor: $PREDECESSOR"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] CUDA compute process present after predecessor; waiting"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

test -f "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" || {
  echo "missing Step-GRPO factorial completion marker" >&2
  exit 1
}
for path in "$FACTORIAL_RUN/selected_sources.json" \
  "$DATA/eval_suite_manifest.json" "$DATA/train/all__inputs.npy" \
  "$DATA/train/all__labels.npy" scripts/diagnose_step_grpo_halting.py; do
  test -s "$path" || { echo "missing Step-GRPO diagnostic input: $path" >&2; exit 1; }
done

eval "$("$PY" - "$FACTORIAL_RUN/selected_sources.json" <<'PY_SOURCE'
import json,shlex,sys
rows={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
row=rows['input_denoising_lite_annealed_aux']
print('SOURCE='+shlex.quote(row['checkpoint']))
print('SOURCE_SHA='+shlex.quote(row['checkpoint_sha256']))
PY_SOURCE
)"

"$PY" - "$SOURCE" "$SOURCE_SHA" "$DATA/eval_suite_manifest.json" <<'PY_AUDIT'
import hashlib,json,sys
source,expected,manifest_path=sys.argv[1:]
h=hashlib.sha256()
with open(source,'rb') as handle:
    for block in iter(lambda:handle.read(8<<20),b''): h.update(block)
assert h.hexdigest()==expected
manifest=json.load(open(manifest_path))
assert manifest['num_aug']==0
assert manifest['task_groups']=={
    'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
    'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
PY_AUDIT

"$PY" -m pytest -q tests/test_step_grpo_halting_diagnostic.py
"$PY" -m py_compile scripts/diagnose_step_grpo_halting.py

TRACE="$RUN_ROOT/trace/step_6250/trajectories/all.json"
if ! test -s "$TRACE"; then
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --split train --skip-evaluators --checkpoint "$SOURCE" \
      --output-dir "$RUN_ROOT/trace" --step 6250 \
      global_batch_size=192 "data_paths=[$DATA]" "data_paths_test=[$DATA]" \
      eval_seed=820210 eval_trajectory_mode=all max_eval_batches=4 \
      arch.diffusion_inference_confidence_masking=false
fi

"$PY" scripts/diagnose_step_grpo_halting.py \
  --trajectories "$TRACE" --output "$RUN_ROOT/summary.json" \
  --source-checkpoint "$SOURCE" --source-checkpoint-sha256 "$SOURCE_SHA" \
  --data-path "$DATA" --minimum-exit-step 4 \
  --thresholds 0.5,0.7,0.8,0.9,0.95 \
  --minimum-exact-retention 0.99 --minimum-compute-saving 0.10 \
  --minimum-calibration-auc 0.60

"$PY" - "$RUN_ROOT/summary.json" <<'PY_VALIDATE'
import json,math,sys
p=json.load(open(sys.argv[1])); assert p['status']=='complete'
assert p['protocol']=='support-only zero-update Step-GRPO halting eligibility diagnostic'
assert p['data_split']=='official train support pairs only'
assert p['query_labels_loaded'] is False and p['optimizer_updates']==0
assert p['inference_policy_changed'] is False
m=p['metrics']; assert m['trajectory_count']==758 and m['denoising_steps']==16
for key in ('q_halt_step_exact_auc','answer_confidence_step_exact_auc'):
    value=m['calibration'][key]
    assert value is None or math.isfinite(float(value))
for prefix in ('q_halt','answer_confidence'):
    boundary=m['calibration'][f'{prefix}_boundary_exact_auc']
    assert len(boundary)==16
    finite=[float(value) for value in boundary if value is not None]
    assert len(finite)==m['calibration'][f'{prefix}_valid_boundary_auc_count']
    macro=m['calibration'][f'{prefix}_step_exact_auc']
    assert (macro is None) == (not finite)
    if finite:
        assert math.isclose(float(macro),sum(finite)/len(finite),rel_tol=0,abs_tol=1e-12)
    pooled=m['calibration'][f'{prefix}_pooled_step_exact_auc']
    assert pooled is None or math.isfinite(float(pooled))
assert m['promotion_gate']['calibration_auc_definition']==(
    'macro mean of within-boundary exact AUCs'
)
assert isinstance(m['promotion_gate']['promote_step_grpo_halt_arm'],bool)
PY_VALIDATE

touch "$RUN_ROOT/STEP_GRPO_HALTING_DIAGNOSTIC_COMPLETE"
echo "[$(date -Is)] Step-GRPO halting diagnostic complete: $RUN_ROOT/summary.json"
