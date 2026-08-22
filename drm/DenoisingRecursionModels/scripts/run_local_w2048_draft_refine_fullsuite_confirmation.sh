#!/usr/bin/env bash
set -euo pipefail

# Prespecified confirmation of the selected draft-8 + score + random-25%
# refine-8 policy.  Selection occurred on ARC-2 holdout30; this run evaluates
# only the selected treatment and its matched 17-call control on the complete
# ARC-1.5 hard100 + ARC-2 full120 suite.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_capo_post_ttt_sequence_calibration_20260810/CAPO_SEQUENCE_CALIBRATION_DIAGNOSTIC_COMPLETE}"
CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-runs/drm_w2048_step1600k_dynamic_eval_20260808/checkpoints/step_3500}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$EXTERNAL/arc2026-runs/drm_w2048_step1600k_dynamic_eval_20260808/checkpoints/all_config.yaml}"
SUITE="${DRM_EVAL_SUITE:-$EXTERNAL/arc2026-data/drm/arc15_hard100_arc2_full120_aug32_seed20260808}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_draft_refine_fullsuite_confirmation_20260810}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-128}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
for path in "$PY" "$CHECKPOINT" "$SOURCE_CONFIG" \
  "$SUITE/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done
mkdir -p "$RUN/evals" "$RUN/analysis" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another full-suite draft/refine launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized post-TTT CAPO diagnostic"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] local CUDA is active; waiting"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$EXTERNAL/arc2026-cache/huggingface"
export TORCH_HOME="$EXTERNAL/arc2026-cache/torch"
export TMPDIR="$EXTERNAL/arc2026-cache/tmp"
export WANDB_DIR="$EXTERNAL/arc2026-cache/wandb"
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$WANDB_DIR"

"$PY" - "$SUITE/eval_suite_manifest.json" "$CHECKPOINT" \
  "$RUN/protocol.json" <<'PY_AUDIT'
import hashlib,json,sys
from pathlib import Path
manifest_path,checkpoint,output=map(Path,sys.argv[1:])
m=json.loads(manifest_path.read_text())
assert m['num_aug']==32
assert m['task_groups']['arc15_hard100']['tasks']==100
assert m['task_groups']['arc2_full120']['tasks']==120
h=hashlib.sha256()
with checkpoint.open('rb') as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
x={'protocol':'prespecified full-suite draft/refine confirmation',
   'source_checkpoint':str(checkpoint.resolve()),'source_checkpoint_sha256':h.hexdigest(),
   'selection_source':'ARC-2 holdout30 AIRV8 screen',
   'evaluation_tasks':{'arc15_hard100':100,'arc2_full120':120},
   'airv':32,'model_calls_per_view':17,'query_labels_used_for_selection_in_this_run':False,
   'arms':['ordinary17','draft8_refine8_random25']}
output.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
print(json.dumps(x,indent=2,sort_keys=True))
PY_AUDIT

evaluate_arm() {
  local arm="$1" steps="$2" passes="$3"
  local out="$RUN/evals/$arm"
  local metrics="$out/step_3500/metrics.json"
  if test -s "$metrics"; then
    echo "[$(date -Is)] reusing completed arm=$arm"
    return
  fi
  local score_pass=false
  test "$passes" -eq 1 && score_pass=true
  echo "[$(date -Is)] evaluating arm=$arm full-suite AIRV32 calls=17"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$out" --step 3500 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITE]" \
      "data_paths_test=[$SUITE]" eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps="$steps" \
      +eval_drm_refinement_passes="$passes" \
      +eval_drm_refinement_initial_mask_fraction=0.25 \
      +eval_drm_refinement_mask_mode=random \
      +eval_drm_refinement_score_pass="$score_pass" \
      +eval_drm_refinement_sampling_temperature=0.1 \
      arch.diffusion_inference_confidence_masking=false \
      'evaluators.0.pass_Ks=[1,2,5,10,32]'
  test -s "$metrics"
}

# The ordinary control uses 17 consecutive denoising calls.  The treatment
# uses 8 draft calls + 1 scoring call + 8 refinement calls: exactly 17 calls.
evaluate_arm ordinary17 17 0
evaluate_arm draft8_refine8_random25 8 1

"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$RUN/evals/ordinary17/step_3500/evaluators/ARC/candidate_diagnostics.json" \
  --treatment "$RUN/evals/draft8_refine8_random25/step_3500/evaluators/ARC/candidate_diagnostics.json" \
  --output "$RUN/analysis/draft8_refine8_random25_minus_ordinary17.json" \
  --paired-samples 100000 --seed 20260810

"$PY" - "$RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows={}
for arm in ('ordinary17','draft8_refine8_random25'):
    p=root/f'evals/{arm}/step_3500/metrics.json'; x=json.loads(p.read_text()); m=x['metrics']
    rows[arm]={'metrics_path':str(p),'cell_accuracy':float(m['all']['accuracy']),
      'shape_accuracy':float(m['all']['shape_accuracy']),
      **{f'combined_pass@{k}':float(m[f'ARC/pass@{k}']) for k in (1,2,5,10,32)},
      **{f'arc15_pass@{k}':float(m[f'ARC/arc15_hard100/pass@{k}']) for k in (1,2,5,10,32)},
      **{f'arc2_pass@{k}':float(m[f'ARC/arc2_full120/pass@{k}']) for k in (1,2,5,10,32)}}
comparison=json.loads((root/'analysis/draft8_refine8_random25_minus_ordinary17.json').read_text())
x={'protocol':'prespecified full-suite draft/refine confirmation at matched 17 calls',
   'selection_is_independent_of_this_full_suite_run':True,'rows':rows,
   'paired_candidate_audit':comparison}
(root/'summary.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
print(json.dumps(x,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN/DRAFT_REFINE_FULLSUITE_COMPLETE"
echo "[$(date -Is)] full-suite draft/refine confirmation complete"
