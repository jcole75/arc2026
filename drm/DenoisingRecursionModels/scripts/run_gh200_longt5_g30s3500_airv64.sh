#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_ttt_scheduler_20260822}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PARENT="$BASE/runs/drm_longt51800k_w2048fullmask_latest_g30s3500_holdout30_20260823/longt5_w1280_step1800000"
RUN="$PARENT/airv64"
CHECKPOINT="$PARENT/output/cohorts/cohort_0000/runs/4ac072ed5d9ea8cb2893647068598d8edc0adca4f8665a8c96522c99a6682030/adapt/step_3500"
CHALLENGES="$PARENT/suite/challenges.json"
SOLUTIONS="$PARENT/suite/solutions.json"
DATA="$RUN/data"
OUT="$RUN/eval"
CONFIG=cfg_eval_support_w1280_edit_longt5_large_arc2_holdout30
LONGT5_MODEL="$BASE/models/longt5_large_layerdo_gcs_20260816"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "AIRV-64 already owns $RUN"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local s=$?; trap - ERR INT TERM; printf '[%s] blocked status=%s\n' "$(date -Is)" "$s" >"$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM

test -x "$PY"
test -s "$CHECKPOINT"
test -s "$CHALLENGES"
test -s "$SOLUTIONS"
test -d "$LONGT5_MODEL"
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if ! test -s "$DATA/eval_suite_manifest.json"; then
  staging="$DATA.building.$$"
  rm -rf "$staging"
  "$PY" dataset/build_arc_eval_suite.py \
    --arc2-challenges "$CHALLENGES" \
    --arc2-solutions "$SOLUTIONS" \
    --arc2-group-name arc2_holdout30 --arc2-only \
    --output-dir "$staging" --seed 20260817 --num-aug 64
  mv "$staging" "$DATA"
fi

"$PY" - "$DATA/eval_suite_manifest.json" <<'PY_VALIDATE'
import json, sys
x = json.load(open(sys.argv[1]))
assert x["num_aug"] == 64 and x["seed"] == 20260817
assert x["task_groups"]["arc2_holdout30"]["tasks"] == 30
assert x["task_groups"]["arc2_holdout30"]["query_outputs"] == 50
PY_VALIDATE

if ! test -s "$OUT/step_3500/metrics.json"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$CHECKPOINT" \
    --output-dir "$OUT" --step 3500 \
    global_batch_size=128 "data_paths=[$DATA]" "data_paths_test=[$DATA]" \
    eval_seed=20260817 'evaluators.0.pass_Ks=[1,2,5,10,32,64]' \
    +evaluators.0.save_view_diagnostics=true \
    "arch.support_codet5_model_path=$LONGT5_MODEL" \
    arch.support_codet5_max_length=3400 \
    arch.support_codet5_prompt_format=legacy \
    arch.support_codet5_truncation_side=left \
    arch.support_codet5_sort_by_length=true \
    arch.support_codet5_attention_backend=eager \
    arch.support_codet5_encoder_layer_limit=0 \
    'arch.support_codet5_encoder_layer_indices=[]' \
    arch.support_codet5_encoder_microbatch_size=16
fi

NESTED_SUBMISSION="$(find "$OUT/step_3500" -type f -path '*/ARC/submission.json' -print -quit)"
test -s "$NESTED_SUBMISSION"
"$PY" - "$NESTED_SUBMISSION" "$RUN/submission.json" <<'PY_SUBMISSION'
import json, sys
source, target = sys.argv[1:]
payload = json.load(open(source))
normalized = {key.split("::", 1)[-1]: value for key, value in payload.items()}
with open(target, "w") as handle:
    json.dump(normalized, handle, indent=2)
    handle.write("\n")
PY_SUBMISSION
"$PY" scripts/score_holdout30_official.py \
  --submission "$RUN/submission.json" --solutions "$SOLUTIONS" \
  --challenges "$CHALLENGES" --output "$RUN/official_score.json"

rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] LongT5 g30/3500 AIRV-64 complete"
