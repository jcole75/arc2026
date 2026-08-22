#!/usr/bin/env bash
set -Eeuo pipefail

# Independent replication of the short-horizon EMA-TTT -> DiSPO experiment.
# The original selected run's EMA payload was deleted after durable metrics were
# written. Re-running the identical CUDA training recipe did not reproduce the
# weights bit-for-bit, so this launcher deliberately treats the recovered EMA
# as an independent TTT replicate rather than as the deleted checkpoint.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
ROW_RUN="${DRM_ROW_RUN:-$BASE/runs/drm_w2048_reduced_row_exact_factorial_20260812}"
FAILED_RECON="${DRM_FAILED_RECON:-$BASE/runs/drm_w2048_dispo_coverage_source_control_20260812}"
SHORT="${DRM_SHORT_RUN:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
RAW_RL="${DRM_RAW_RL_RUN:-$BASE/runs/drm_w2048_short_horizon_dispo_coef_sweep_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_dispo_independent_ema_replication_20260812}"
SOURCE_IMPORT="$FAILED_RECON/recreated_ema/step_400"
SOURCE_REPORT_IMPORT="$FAILED_RECON/recreated_ema/finetune_report.json"
SOURCE="$RUN/source/step_400"
SOURCE_REPORT="$RUN/source/finetune_report.json"
SOURCE_SHA=6d38d9ae0cc1a50fd6e6b2df547c4bc63bdc689b4a9502cb4ae32ab2c74ce92c
SOURCE_CONFIG="$SHORT/checkpoints/all_config.yaml"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_SEED=820231
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another independent EMA replication owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  touch "$RUN/DISPO_INDEPENDENT_EMA_REPLICATION_TERMINAL"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_dispo_independent_ema_replication.sh
  "$PY" -m py_compile train_drm_rl.py evaluate_checkpoint.py \
    scripts/compare_arc_candidate_ranks.py scripts/audit_rl_training_activity.py \
    scripts/audit_ttt_eval_lineage.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_dispo_independent_ema_replication_launcher.py \
    tests/test_train_drm_rl.py -k 'fixed_state or exact_augmented'
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

while ! test -f "$ROW_RUN/REDUCED_ROW_EXACT_FACTORIAL_TERMINAL"; do
  echo "[$(date -Is)] waiting for reduced row-reward factorial"
  sleep 60
done
test -f "$ROW_RUN/REDUCED_ROW_EXACT_FACTORIAL_COMPLETE"

mkdir -p "$RUN/source"
if ! test -s "$SOURCE"; then
  echo "$SOURCE_SHA  $SOURCE_IMPORT" | sha256sum -c -
  mv "$SOURCE_IMPORT" "$SOURCE"
fi
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
if ! test -s "$SOURCE_REPORT"; then
  test -s "$SOURCE_REPORT_IMPORT"
  ln "$SOURCE_REPORT_IMPORT" "$SOURCE_REPORT"
fi
# A relocated TTT checkpoint is not a complete source package without its
# adjacent report. Prove the TTT/AIRV cohort match before acquiring CUDA or
# performing any RL update.
"$PY" scripts/audit_ttt_eval_lineage.py \
  --training-artifact "$SOURCE_REPORT" --eval-data-root "$EVAL8" \
  --output "$RUN/source/ttt_cohort_lineage_audit.json" >/dev/null
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

SOURCE_OUT="$RUN/evals/independent_ema_source/airv8"
SOURCE_METRICS="$SOURCE_OUT/step_400/metrics.json"
if ! test -s "$SOURCE_METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" \
    --output-dir "$SOURCE_OUT" --step 400 global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed=20260810 \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' \
    +evaluators.0.save_view_diagnostics=true
fi

ARM="$RUN/arm/independent_ema_c0125_seed820231"
if ! test -s "$ARM/step_100"; then
  test ! -e "$ARM/rl_run.json" || { echo "refusing incomplete RL arm" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$DATA" --steps 100 --policy-epochs 1 \
      --reinforce-token-normalization boundary_mean \
      --reinforce-action-score exact_augmented \
      --exact-augmented-action-scale 0.0011111111111111111 \
      --fixed-state-branches 2 --fixed-state-late-power 4 \
      --fixed-state-step-coef 0.125 \
      --gradient-boundary-selection uniform --gradient-boundaries 4 \
      --prompt-batch-size 8 --group-size 4 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0 --token-temperature 0.9 \
      --position-temperature 0.5 --checkpoint-interval 100 \
      --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" \
      --disable-compile --output-dir "$ARM" \
      --run-name w2048_dispo_independent_ema_c0125_seed820231 \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
fi

"$PY" scripts/audit_rl_training_activity.py \
  --source "$SOURCE" --checkpoint "$ARM/step_100" \
  --metadata "$ARM/rl_run.json" --metrics "$ARM/training_metrics.jsonl" \
  --objective reinforce --expected-checkpoint-step 100 \
  --expected-total-steps 100 --expected-optimizer-updates 100 \
  --output "$ARM/activity_audit.json" >/dev/null
"$PY" scripts/audit_ttt_eval_lineage.py \
  --training-artifact "$ARM/rl_run.json" --eval-data-root "$EVAL8" \
  --output "$ARM/cohort_lineage_audit.json" >/dev/null

RL_OUT="$RUN/evals/independent_ema_dispo/airv8"
RL_METRICS="$RL_OUT/step_100/metrics.json"
if ! test -s "$RL_METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$ARM/step_100" \
    --output-dir "$RL_OUT" --step 100 global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed=20260810 \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' \
    +evaluators.0.save_view_diagnostics=true
fi

SOURCE_DIAG="$SOURCE_OUT/step_400/evaluators/ARC/candidate_diagnostics.json"
RL_DIAG="$RL_OUT/step_100/evaluators/ARC/candidate_diagnostics.json"
RAW_SOURCE_DIAG="$SHORT/evals/raw/step_400/evaluators/ARC/candidate_diagnostics.json"
RAW_RL_DIAG="$RAW_RL/evals/c0125/airv8/step_100/evaluators/ARC/candidate_diagnostics.json"
for spec in \
  "own_source_vs_rl:$SOURCE_DIAG:$RL_DIAG" \
  "raw_source_vs_independent_source:$RAW_SOURCE_DIAG:$SOURCE_DIAG" \
  "raw_dispo_vs_independent_dispo:$RAW_RL_DIAG:$RL_DIAG"; do
  IFS=: read -r name control treatment <<<"$spec"
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$control" --treatment "$treatment" \
    --output "$RUN/${name}_paired_rank.json" \
    --paired-samples 100000 --seed 820251 >/dev/null
done

"$PY" - "$SOURCE_METRICS" "$RL_METRICS" "$SOURCE_DIAG" "$RL_DIAG" \
  "$SOURCE" "$ARM/step_100" "$RUN/summary.json" <<'PY_SUMMARY'
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
sm=json.load(open(sys.argv[1])); rm=json.load(open(sys.argv[2]))
sq=json.load(open(sys.argv[3]))["queries"]; rq=json.load(open(sys.argv[4]))["queries"]
source,checkpoint,out=map(Path,sys.argv[5:])
for q in (sq,rq):
 assert len(q)==70 and Counter(x["task_group"] for x in q)=={"arc15_hard20":20,"arc2_holdout30":50}
def row(tag,payload,queries,path):
 m=payload["metrics"]
 return {"tag":tag,"combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
  "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
  "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
  "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
  "oracle_queries":sum(x.get("correct_rank") is not None for x in queries),
  "checkpoint":str(path),"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
rows=[row("independent_ema_ttt_source",sm,sq,source),row("independent_ema_dispo",rm,rq,checkpoint)]
payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "provenance":"independent recreation of identical TTT recipe; not the deleted original EMA checkpoint",
 "controlled_change":"100 DiSPO updates from the independently recreated EMA source",
 "selection_uses_query_labels":True,"source_higher_coverage_than_retained_raw":rows[0]["oracle_queries"]>14,
 "rows":rows,"paired_rank_files":[str(out.parent/f"{x}_paired_rank.json") for x in
 ("own_source_vs_rl","raw_source_vs_independent_source","raw_dispo_vs_independent_dispo")]}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_SUMMARY

find "$RUN" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/DISPO_INDEPENDENT_EMA_REPLICATION_COMPLETE" \
  "$RUN/DISPO_INDEPENDENT_EMA_REPLICATION_TERMINAL"
echo "[$(date -Is)] independent EMA-TTT DiSPO replication complete"
