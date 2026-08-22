#!/usr/bin/env bash
set -euo pipefail

# Corrected full-suite port of Algorithm-2-style continuous-time reward-to-go.
# It uses the same post-TTT source and 220-task cohort as the Holder study.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_continuous_time_fullsuite_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
HOLDER_RUN="${DRM_HOLDER_RUN:-$BASE/runs/drm_w2048_source_high_oracle_holderpo_rl_20260810}"
IGPO_RUN="${DRM_IGPO_RUN:-$BASE/runs/drm_w2048_igpo_support_diagnostic_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$IGPO_RUN/IGPO_DIAGNOSTIC_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_continuous_time_rtg_fullsuite_20260811}"
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
SOURCE_REPORT="$CONJOINT_RUN/ttt/source/finetune_report.json"
SOURCE_SHA="6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808"
GEOMETRIC32="$HOLDER_RUN/evals/geometric_p0/airv32/step_50/metrics.json"
STATIC32="$HOLDER_RUN/evals/static_p2/airv32/step_50/metrics.json"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEPS=200
MILESTONES=(25 50 125 200)
RL_SEED=820141
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

if test "${DRM_PREFLIGHT_ONLY:-0}" != 1; then
  while ! test -f "$WAIT_MARKER"; do
    echo "[$(date -Is)] waiting for corrected full-suite queue: $WAIT_MARKER"
    sleep 60
  done
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    2>/dev/null | grep -q .; do
    echo "[$(date -Is)] predecessor complete; waiting for CUDA context exit"
    sleep 10
  done
fi

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" "$SOURCE_REPORT" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json" "$GEOMETRIC32" "$STATIC32"; do
  test -s "$path" || { echo "missing continuous-time full-suite input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another continuous-time full-suite launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_continuous_time_rtg_fullsuite.sh
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_ttt_eval_lineage.py scripts/audit_rl_training_activity.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_w2048_continuous_time_fullsuite_launcher.py \
    -k 'continuous_time or random_boundary or fullsuite_launcher'
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$SOURCE_REPORT" --eval-data-root "$EVAL32" \
    --output "$RUN_ROOT/source_lineage_audit.json"
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2607.14522
protocol=Algorithm-2-style group-and-time normalized reward-to-go
source_checkpoint=$SOURCE
source_sha256=$SOURCE_SHA
training_data=$TRAIN_DATA
evaluation_data_airv32=$EVAL32
evaluation_data_airv128=$EVAL128
cohort=arc15_hard100 plus arc2_full120; 220 tasks; 272 query outputs
query_labels_loaded_by_training=false
dynamic_online_complete_augmentations=true
rollout_batches=$RL_STEPS
policy_epochs=1
optimizer_updates=$RL_STEPS
gradient_boundaries=4 random_uniform_all
optimizer=adamw
learning_rate=1e-6
group_size=4
augmentation_views=2
milestones=${MILESTONES[*]}
selection=full-suite AIRV32 p2,p1,p5,p10,p32,cell
airv128_gate=(p2>geometric and p32>=geometric) or (p32>static and p2>=static)
source_selection=label-informed mechanistic source
deployable_source_selection=false
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then exit 0; fi

# Measure the actual continuous-time replay path. Select throughput only,
# requiring at least 8 GiB allocator headroom when such a candidate exists.
SCREEN="$RUN_ROOT/batch_screen"
if ! test -s "$SCREEN/selection.json"; then
  mkdir -p "$SCREEN"
  for candidate in 4 8 12; do
    probe="$SCREEN/prompt$candidate"
    if test -s "$probe/step_1"; then continue; fi
    if test -e "$probe/rl_run.json"; then
      find "$probe" -depth -delete
    fi
    if ! env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$probe" \
        --run-name "continuous_time_fullsuite_batch_probe_$candidate" \
        --steps 1 --policy-epochs 1 --continuous-time-rtg-coef 1 \
        --prompt-batch-size "$candidate" --group-size 4 --augmentation-views 2 \
        --augmentation-view-mode full --exact-reward-mode decoded \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 4 \
        --gradient-boundary-selection random_uniform_all \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --wandb-mode disabled --disable-compile; then
      find "$probe" -depth -delete 2>/dev/null || true
      touch "$SCREEN/prompt${candidate}_FAILED"
    fi
  done
  # A matched one-step full-boundary reference quantifies the actual
  # throughput/memory value of subsampling. It never selects the formal
  # policy or consumes reward metrics.
  for candidate in 1 2 4; do
    probe="$SCREEN/full16_prompt$candidate"
    if test -s "$probe/step_1"; then continue; fi
    if test -e "$probe/rl_run.json"; then
      find "$probe" -depth -delete
    fi
    if ! env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$probe" \
        --run-name "continuous_time_full16_batch_probe_$candidate" \
        --steps 1 --policy-epochs 1 --continuous-time-rtg-coef 1 \
        --prompt-batch-size "$candidate" --group-size 4 --augmentation-views 2 \
        --augmentation-view-mode full --exact-reward-mode decoded \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 16 \
        --gradient-boundary-selection random_uniform_all \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --wandb-mode disabled --disable-compile; then
      find "$probe" -depth -delete 2>/dev/null || true
      touch "$SCREEN/full16_prompt${candidate}_FAILED"
    fi
  done
  "$PY" - "$SCREEN" "$SOURCE" "$SOURCE_SHA" "$TRAIN_DATA" <<'PY_SCREEN'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); source, source_sha, data=sys.argv[2:]
rows=[]
for batch in (4,8,12):
    probe=root/f"prompt{batch}"; metrics=probe/"training_metrics.jsonl"
    if not (probe/"step_1").is_file() or not metrics.is_file():
        rows.append({"prompt_batch":batch,"status":"failed"}); continue
    last=json.loads(metrics.read_text().splitlines()[-1])
    row={"prompt_batch":batch,"status":"passed","rollout_rows":batch*4*2,
         "steps_per_second":float(last["train/steps_per_second"]),
         "max_cuda_memory_allocated_gib":float(last["train/max_cuda_memory_allocated_gib"]),
         "max_cuda_memory_reserved_gib":float(last["train/max_cuda_memory_reserved_gib"])}
    row["rollout_rows_per_second"]=row["rollout_rows"]*row["steps_per_second"]
    rows.append(row)
passed=[r for r in rows if r["status"]=="passed"]
assert passed, rows
safe=[r for r in passed if r["max_cuda_memory_reserved_gib"]<=88.0] or passed
winner=max(safe,key=lambda r:(r["rollout_rows_per_second"],-r["max_cuda_memory_reserved_gib"]))
full_rows=[]
for batch in (1,2,4):
    probe=root/f"full16_prompt{batch}"; metrics=probe/"training_metrics.jsonl"
    if not (probe/"step_1").is_file() or not metrics.is_file():
        full_rows.append({"prompt_batch":batch,"gradient_boundaries":16,"status":"failed"}); continue
    last=json.loads(metrics.read_text().splitlines()[-1])
    row={"prompt_batch":batch,"gradient_boundaries":16,"status":"passed",
         "rollout_rows":batch*4*2,
         "steps_per_second":float(last["train/steps_per_second"]),
         "max_cuda_memory_allocated_gib":float(last["train/max_cuda_memory_allocated_gib"]),
         "max_cuda_memory_reserved_gib":float(last["train/max_cuda_memory_reserved_gib"])}
    row["rollout_rows_per_second"]=row["rollout_rows"]*row["steps_per_second"]
    full_rows.append(row)
full_passed=[r for r in full_rows if r["status"]=="passed"]
assert full_passed, full_rows
full_safe=[r for r in full_passed if r["max_cuda_memory_reserved_gib"]<=88.0] or full_passed
full_reference=max(full_safe,key=lambda r:(r["rollout_rows_per_second"],-r["max_cuda_memory_reserved_gib"]))
payload={"selection":"max rollout rows/s with >=8 GiB headroom when available",
         "selection_uses_reward_metrics":False,"source_checkpoint":source,
         "source_sha256":source_sha,"data_path":data,
         "subsampled_candidates":[4,8,12],"full_boundary_candidates":[1,2,4],
         "rows":rows,"winner":winner,
         "full_boundary_reference_rows":full_rows,
         "full_boundary_reference":full_reference,
         "subsampling_speedup_at_selected_points":winner["rollout_rows_per_second"]/full_reference["rollout_rows_per_second"]}
(root/"selection.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SCREEN
fi
"$PY" - "$SCREEN/selection.json" "$SOURCE" "$SOURCE_SHA" "$TRAIN_DATA" <<'PY_SCREEN_GUARD'
import json,sys
x=json.load(open(sys.argv[1]))
assert x["source_checkpoint"]==sys.argv[2] and x["source_sha256"]==sys.argv[3]
assert x["data_path"]==sys.argv[4] and x["selection_uses_reward_metrics"] is False
assert x["subsampled_candidates"]==[4,8,12]
assert x["full_boundary_candidates"]==[1,2,4]
assert x["winner"]["prompt_batch"] in x["subsampled_candidates"]
PY_SCREEN_GUARD
PROMPT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["prompt_batch"])' "$SCREEN/selection.json")"
echo "selected_prompt_batch=$PROMPT_BATCH" >>"$RUN_ROOT/manifest.txt"
if ! test -f "$SCREEN/TEMPORARY_CHECKPOINTS_CLEANED"; then
  for candidate in 4 8 12; do rm -f "$SCREEN/prompt$candidate/step_1"; done
  for candidate in 1 2 4; do rm -f "$SCREEN/full16_prompt$candidate/step_1"; done
  touch "$SCREEN/TEMPORARY_CHECKPOINTS_CLEANED"
fi

OUT="$RUN_ROOT/arm"
if ! test -s "$OUT/step_$RL_STEPS"; then
  test ! -e "$OUT/rl_run.json" || {
    echo "refusing to overwrite incomplete continuous-time arm" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$OUT" \
      --run-name "$(basename "$RUN_ROOT")" --steps "$RL_STEPS" \
      --policy-epochs 1 --continuous-time-rtg-coef 1 \
      --prompt-batch-size "$PROMPT_BATCH" --group-size 4 --augmentation-views 2 \
      --augmentation-view-mode full --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --gradient-boundary-selection random_uniform_all \
      --checkpoint-interval 25 --checkpoint-keep 8 --max-grad-norm 1 \
      --seed "$RL_SEED" --wandb-project ARC-2026-DRM-RL \
      --wandb-mode online --disable-compile
fi

"$PY" scripts/audit_rl_training_activity.py \
  --source "$SOURCE" --checkpoint "$OUT/step_$RL_STEPS" \
  --metadata "$OUT/rl_run.json" --metrics "$OUT/training_metrics.jsonl" \
  --objective reinforce --expected-checkpoint-step "$RL_STEPS" \
  --expected-total-steps "$RL_STEPS" --expected-optimizer-updates "$RL_STEPS" \
  --output "$OUT/activity_audit.json" >/dev/null

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
p,checkpoint,step,views=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
x=json.load(open(p)); assert x["step"]==step and Path(x["checkpoint"])==checkpoint
for group in ("ARC","ARC/arc15_hard100","ARC/arc2_full120"):
 for k in (1,2,5,10,views): assert math.isfinite(float(x["metrics"][f"{group}/pass@{k}"]))
q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==272 and len({r["task_name"] for r in q})==220
assert Counter(r["task_group"] for r in q)=={"arc15_hard100":100,"arc2_full120":172}
PY_METRICS
}

evaluate() {
  local views="$1" step="$2" data="$EVAL32"
  test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/airv$views/step_$step"
  if metrics_valid "$out/metrics.json" "$OUT/step_$step" "$step" "$views" 2>/dev/null; then return; fi
  test ! -e "$out/metrics.json" || {
    echo "refusing invalid existing continuous-time metrics: $out/metrics.json" >&2
    exit 1
  }
  mkdir -p "$(dirname "$out")"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$OUT/step_$step" --output-dir "$(dirname "$out")" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
      +evaluators.0.save_view_diagnostics=true
  "$PY" scripts/audit_ttt_eval_lineage.py --training-artifact "$OUT/rl_run.json" \
    --eval-data-root "$data" --output "$out/cohort_lineage_audit.json"
  metrics_valid "$out/metrics.json" "$OUT/step_$step" "$step" "$views"
}

for step in "${MILESTONES[@]}"; do evaluate 32 "$step"; done

"$PY" - "$RUN_ROOT" "$GEOMETRIC32" "$STATIC32" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for step in (25,50,125,200):
    path=root/f"evals/airv32/step_{step}/metrics.json"; x=json.load(open(path)); m=x["metrics"]
    row={"step":step,"checkpoint":x["checkpoint"],"cell_accuracy":float(m["all"]["accuracy"])}
    for k in (1,2,5,10,32): row[f"pass@{k}"]=float(m[f"ARC/pass@{k}"])
    rows.append(row)
winner=max(rows,key=lambda r:tuple(r[k] for k in ("pass@2","pass@1","pass@5","pass@10","pass@32","cell_accuracy")))
def baseline(path):
    m=json.load(open(path))["metrics"]
    return {f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,10,32)}
geometric,static=baseline(sys.argv[2]),baseline(sys.argv[3])
advance=((winner["pass@2"]>geometric["pass@2"] and winner["pass@32"]>=geometric["pass@32"]) or
         (winner["pass@32"]>static["pass@32"] and winner["pass@2"]>=static["pass@2"]))
payload={"status":"airv32_complete","selection_is_label_informed":True,
         "rows":rows,"winner":winner,"baselines":{"geometric":geometric,"static":static},
         "advance_to_airv128":advance,
         "gate":"(p2>geometric and p32>=geometric) or (p32>static and p2>=static)"}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SUMMARY

WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["step"])' "$RUN_ROOT/summary.json")"
if "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["advance_to_airv128"] else 1)' "$RUN_ROOT/summary.json"; then
  evaluate 128 "$WINNER_STEP"
fi
if ! test -f "$RUN_ROOT/UNSELECTED_CHECKPOINTS_CLEANED"; then
  for step in 25 50 75 100 125 150 175 200; do
    if test "$step" != "$WINNER_STEP" && test "$step" != 200; then
      rm -f "$OUT/step_$step"
    fi
  done
  touch "$RUN_ROOT/UNSELECTED_CHECKPOINTS_CLEANED"
fi
touch "$RUN_ROOT/CONTINUOUS_TIME_FULLSUITE_TERMINAL"
echo "[$(date -Is)] continuous-time full-suite terminal"
