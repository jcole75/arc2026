#!/usr/bin/env bash
set -euo pipefail

# Paper-faithful PMPO follow-up to the fixed Holder study. Each rollout row
# selects p in [0.01, 0.99] by matching a clipping-derived target ESS, then
# uses per-action advantage-sign-aware log clipping before the power mean.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_pmpo_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
GEOMETRIC_REPLICATION_RUN="${DRM_GEOMETRIC_REPLICATION_RUN:-$BASE/runs/drm_w2048_holderpo_geometric_p0_replication_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$GEOMETRIC_REPLICATION_RUN/HOLDER_GEOMETRIC_REPLICATION_TERMINAL}"
STATIC_REPLICATION_RUN="${DRM_STATIC_REPLICATION_RUN:-$BASE/runs/drm_w2048_holderpo_static_p2_replication_20260811}"
ORIGINAL_HOLDER_RUN="${DRM_ORIGINAL_HOLDER_RUN:-$BASE/runs/drm_w2048_source_high_oracle_holderpo_rl_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_pmpo_rl_20260811}"
ONLINE_TTT_RUN="${DRM_ONLINE_TTT_RUN:-$BASE/runs/drm_w2048_dev50_online_loo_ttt_source_20260811}"
ONLINE_TTT_RECORD="$ONLINE_TTT_RUN/source.json"
TRAIN_DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
EVAL32="$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_STEPS=50
POLICY_EPOCHS=4
OPTIMIZER_UPDATES=$((RL_STEPS * POLICY_EPOCHS))
RL_SEED=820121
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for matched geometric Holder replication: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for CUDA context to exit"
  sleep 10
done

# Recompute the predecessor's complete 2x2 seed-by-Holder-power analysis from
# checkpoint-bound AIRV-32/128 diagnostics. The terminal marker alone is not
# sufficient authority for a successor that will claim the GPU.
mkdir -p "$RUN_ROOT"
GEOMETRIC_FACTORIAL="$GEOMETRIC_REPLICATION_RUN/analysis/matched_holder_factorial.json"
GEOMETRIC_REVALIDATED="$RUN_ROOT/holder_factorial_revalidated.json"
test -s "$GEOMETRIC_FACTORIAL"
test -f "$GEOMETRIC_REPLICATION_RUN/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"
test -s "$GEOMETRIC_REPLICATION_RUN/arm/step_50"
if find "$GEOMETRIC_REPLICATION_RUN/arm" -type f \
  -name 'training_state_step_*.pt' -print -quit | grep -q .; then
  echo "geometric Holder terminal retained optimizer recovery state" >&2
  exit 1
fi
"$PY" "$ROOT/scripts/analyze_holder_seed_factorial.py" \
  --original-run "$ORIGINAL_HOLDER_RUN" \
  --static-replication-run "$STATIC_REPLICATION_RUN" \
  --geometric-replication-run "$GEOMETRIC_REPLICATION_RUN" \
  --output "$GEOMETRIC_REVALIDATED" >/dev/null
cmp "$GEOMETRIC_FACTORIAL" "$GEOMETRIC_REVALIDATED"
GEOMETRIC_FACTORIAL_SHA="$(sha256sum "$GEOMETRIC_FACTORIAL" | awk '{print $1}')"

# Preserve the completed historical Holder comparison, but do not feed its
# epoch-driven full-suite TTT source into new experiments.  Build one common
# bounded source with true complete-group online leave-one-out TTT instead.
bash "$ROOT/scripts/run_gh200_w2048_dev50_online_loo_ttt_source.sh"
"$PY" "$ROOT/scripts/validate_online_ttt_source.py" "$ONLINE_TTT_RECORD" \
  --minimum-examples 100000
SOURCE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$ONLINE_TTT_RECORD")"
SOURCE_SHA="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$ONLINE_TTT_RECORD")"
TTT_SOURCE_STEP="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["optimizer_steps"]))' "$ONLINE_TTT_RECORD")"
SOURCE_CONFIG="$(dirname "$SOURCE")/all_config.yaml"
GEOMETRIC_CHECKPOINT="$RUN_ROOT/controls/geometric_p0/step_$RL_STEPS"
STATIC_CHECKPOINT="$RUN_ROOT/controls/static_p2/step_$RL_STEPS"

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL8/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing PMPO input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another PMPO launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_pmpo_rl.sh
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_rl_training_activity.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_pmpo.py tests/test_train_drm_rl.py \
    tests/test_train_drm_rl_views.py tests/test_audit_rl_training_activity.py \
    -k 'pmpo or online_complete_group_padding'
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL8/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" <<'PY_COHORT'
import json, sys
expected = {
    "arc15_hard20": {"tasks": 20, "support_pairs": 80, "query_outputs": 20},
    "arc2_holdout30": {"tasks": 30, "support_pairs": 94, "query_outputs": 50},
}
train, eval8, eval32 = (json.load(open(path)) for path in sys.argv[1:])
assert train["num_aug"] == 0 and train["task_groups"] == expected
assert eval8["num_aug"] == 8 and eval8["task_groups"] == expected
assert eval32["num_aug"] == 32 and eval32["task_groups"] == expected
PY_COHORT
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2601.22521
protocol=clip-aware ESS-matched PMPO on retained selected-cell ratios
source_checkpoint=$SOURCE
source_sha256=$SOURCE_SHA
source_protocol=dynamic online complete-group leave-one-out TTT
source_effective_examples_at_least=100000
source_selection=label-free fixed TTT recipe from immutable step-1.6M pretraining
deployable_source_selection=true
historical_predecessor_factorial=$GEOMETRIC_FACTORIAL
historical_predecessor_factorial_sha256=$GEOMETRIC_FACTORIAL_SHA
training_data=$TRAIN_DATA
evaluation_data_airv8=$EVAL8
evaluation_data_airv32=$EVAL32
query_labels_loaded_by_training=false
dynamic_online_complete_augmentations=true
rollout_batches=$RL_STEPS
policy_epochs=$POLICY_EPOCHS
optimizer_updates=$OPTIMIZER_UPDATES
pmpo_ess_clip_threshold=0.1
pmpo_log_clip=0.4
pmpo_p_bounds=0.01,0.99
pmpo_bisection_steps=10
position_estimator=existing length-normalized GSPO control
optimizer=adamw
learning_rate=1e-6
group_size=4
augmentation_views=2
evaluation_scope=arc15_hard20_plus_arc2_holdout30
ttt_only_control=$SOURCE
airv32_gate=((p2>geometric and p8>=geometric) or (oracle>static and p2>=static)) and p2>=ttt_only and oracle>=ttt_only
EOF

metrics_valid() {
  local path="$1" expected_checkpoint="$2" views="$3" expected_step="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$expected_checkpoint" "$views" "$expected_step" <<'PY_METRICS'
import json, math, sys
from collections import Counter
from pathlib import Path

path, checkpoint = Path(sys.argv[1]), Path(sys.argv[2])
views, expected_step = int(sys.argv[3]), int(sys.argv[4])
payload = json.loads(path.read_text()); metrics = payload["metrics"]
assert payload["step"] == expected_step and Path(payload["checkpoint"]) == checkpoint
for group in ("ARC", "ARC/arc15_hard20", "ARC/arc2_holdout30"):
    for cutoff in (1, 2, 5, 10, views):
        assert math.isfinite(float(metrics[f"{group}/pass@{cutoff}"]))
queries = json.loads(
    (path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text()
)["queries"]
assert len(queries) == 70
assert Counter(row["task_group"] for row in queries) == {
    "arc15_hard20": 20, "arc2_holdout30": 50,
}
assert len({row["task_name"] for row in queries}) == 50
PY_METRICS
}

evaluate() {
  local label="$1" checkpoint="$2" views="$3" checkpoint_step="$4" data="$EVAL8"
  test "$views" = 32 && data="$EVAL32"
  local out="$RUN_ROOT/evals/$label/airv$views"
  local metrics="$out/step_$checkpoint_step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$views" "$checkpoint_step" 2>/dev/null; then return; fi
  test ! -e "$metrics" || {
    echo "refusing invalid existing PMPO metrics: $metrics" >&2; exit 1;
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$checkpoint_step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
      +evaluators.0.save_view_diagnostics=true
  metrics_valid "$metrics" "$checkpoint" "$views" "$checkpoint_step"
}

if test -z "$EVAL_BATCH"; then EVAL_BATCH=192; fi
# Establish the corrected TTT-only baseline before any RL compute. Besides
# giving the RL gate a proper control, this immediately tests whether true
# complete-group LOO TTT repaired the legacy ARC-2 collapse.
evaluate ttt_only "$SOURCE" 8 "$TTT_SOURCE_STEP"

if test -f "$RUN_ROOT/PMPO_DEGENERATE_PREFLIGHT"; then
  "$PY" - "$RUN_ROOT/adaptive_smoke_summary.json" <<'PY_DEGENERATE_RECOVERY'
import json, sys
x=json.load(open(sys.argv[1]))
assert x["status"]=="degenerate" and x["interior_steps"]==[]
PY_DEGENERATE_RECOVERY
  test -f "$RUN_ROOT/ADAPTIVE_SMOKE_CHECKPOINT_CLEANED"
  rm -rf "$RUN_ROOT/torchinductor_cache"
  touch "$RUN_ROOT/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"
  touch "$RUN_ROOT/PMPO_TERMINAL"
  echo "[$(date -Is)] recovered validated boundary-degenerate PMPO terminal"
  exit 0
fi

# One-step, two-inner-epoch probes measure the actual PMPO replay path and
# choose rollout rows/second while retaining at least 8 GiB allocator headroom.
BATCH_SCREEN="$RUN_ROOT/batch_screen"
if ! test -s "$BATCH_SCREEN/selection.json"; then
  mkdir -p "$BATCH_SCREEN"
  for candidate in 4 8 12; do
    probe="$BATCH_SCREEN/prompt$candidate"
    if test -s "$probe/step_1"; then continue; fi
    test ! -e "$probe/rl_run.json" || {
      echo "refusing incomplete PMPO batch probe: $probe" >&2; exit 1;
    }
    if ! env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$probe" \
        --run-name "pmpo_batch_probe_$candidate" \
        --steps 1 --policy-epochs 2 \
        --pmpo-ess-clip-threshold 0.1 --pmpo-log-clip 0.4 \
        --pmpo-p-min 0.01 --pmpo-p-max 0.99 --pmpo-bisection-steps 10 \
        --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
        --prompt-batch-size "$candidate" --group-size 4 --augmentation-views 2 \
        --augmentation-view-mode full --local-advantage-coef 1 \
        --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 4 \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --wandb-mode disabled --disable-compile; then
      touch "$probe/FAILED"
    fi
  done
  "$PY" - "$BATCH_SCREEN" "$SOURCE" "$SOURCE_SHA" "$TRAIN_DATA" <<'PY_BATCH'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); source, source_sha, data=sys.argv[2:]
rows=[]
for batch in (4, 8, 12):
    probe=root/f"prompt{batch}"; metrics=probe/"training_metrics.jsonl"
    if not (probe/"step_1").is_file() or not metrics.is_file():
        rows.append({"prompt_batch":batch,"status":"failed"}); continue
    last=json.loads(metrics.read_text().splitlines()[-1])
    effective_prompts=int(last["train/effective_prompt_batch"])
    assert 0 < effective_prompts <= batch
    row={"prompt_batch":batch,"status":"passed",
         "effective_prompt_batch":effective_prompts,
         "rollout_rows":effective_prompts*4*2,
         "steps_per_second":float(last["train/steps_per_second"]),
         "max_cuda_memory_allocated_gib":float(last["train/max_cuda_memory_allocated_gib"]),
         "max_cuda_memory_reserved_gib":float(last["train/max_cuda_memory_reserved_gib"]),
         "pmpo_p_mean":float(last["rl/pmpo_p_mean"]),
         "pmpo_achieved_ess_fraction":float(last["rl/pmpo_achieved_ess_fraction"])}
    row["rollout_rows_per_second"]=row["rollout_rows"]*row["steps_per_second"]
    rows.append(row)
passed=[r for r in rows if r["status"]=="passed"]
assert passed, rows
safe=[r for r in passed if r["max_cuda_memory_reserved_gib"] <= 88.0] or passed
winner=max(safe,key=lambda r:(r["rollout_rows_per_second"],-r["max_cuda_memory_reserved_gib"]))
payload={"selection":"max rollout rows/s with >=8 GiB headroom when available",
         "selection_uses_reward_metrics":False,"source_checkpoint":source,
         "source_sha256":source_sha,"data_path":data,
         "candidates":[4,8,12],"rows":rows,"winner":winner}
(root/"selection.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_BATCH
fi
"$PY" - "$BATCH_SCREEN/selection.json" "$SOURCE" "$SOURCE_SHA" "$TRAIN_DATA" <<'PY_BATCH_GUARD'
import json, sys
x=json.load(open(sys.argv[1]))
assert x["source_checkpoint"]==sys.argv[2] and x["source_sha256"]==sys.argv[3]
assert x["data_path"]==sys.argv[4] and x["candidates"]==[4,8,12]
assert x["selection_uses_reward_metrics"] is False
assert x["winner"]["prompt_batch"] in x["candidates"]
PY_BATCH_GUARD
PROMPT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["prompt_batch"])' "$BATCH_SCREEN/selection.json")"
echo "selected_prompt_batch=$PROMPT_BATCH" >>"$RUN_ROOT/manifest.txt"
if ! test -f "$BATCH_SCREEN/TEMPORARY_CHECKPOINTS_CLEANED"; then
  for candidate in 4 8 12; do rm -f "$BATCH_SCREEN/prompt$candidate/step_1"; done
  touch "$BATCH_SCREEN/TEMPORARY_CHECKPOINTS_CLEANED"
fi

# The paper defaults are meaningful only if DRM's replay ratios induce an
# interior exponent. A five-batch matched smoke is cheap relative to formal
# AIRV and prevents a boundary-degenerate p~=0.99 or p~=0.01 run.
ADAPTIVE_SMOKE="$RUN_ROOT/adaptive_smoke"
if ! test -f "$RUN_ROOT/ADAPTIVE_SMOKE_COMPLETE"; then
  if ! test -s "$ADAPTIVE_SMOKE/step_5"; then
    test ! -e "$ADAPTIVE_SMOKE/rl_run.json" || {
      echo "refusing incomplete PMPO adaptive smoke" >&2; exit 1;
    }
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$ADAPTIVE_SMOKE" \
        --run-name pmpo_adaptive_smoke --steps 5 --policy-epochs 4 \
        --pmpo-ess-clip-threshold 0.1 --pmpo-log-clip 0.4 \
        --pmpo-p-min 0.01 --pmpo-p-max 0.99 --pmpo-bisection-steps 10 \
        --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
        --prompt-batch-size "$PROMPT_BATCH" --group-size 4 --augmentation-views 2 \
        --augmentation-view-mode full --local-advantage-coef 1 \
        --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 4 \
        --checkpoint-interval 5 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --wandb-mode disabled --disable-compile
  fi
  if ! "$PY" - "$ADAPTIVE_SMOKE/training_metrics.jsonl" \
    "$RUN_ROOT/adaptive_smoke_summary.json" <<'PY_ADAPTIVE'
import json, math, sys
from pathlib import Path
rows=[json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
assert len(rows)==5 and [r["step"] for r in rows]==[1,2,3,4,5]
observed=[]
for row in rows:
    item={"step":row["step"],
          "active_row_fraction":float(row["rl/pmpo_active_row_fraction"]),
          "active_p_mean":float(row["rl/pmpo_active_p_mean"]),
          "active_clip_fraction":float(row["rl/pmpo_active_clip_fraction"]),
          "active_achieved_ess":float(row["rl/pmpo_active_achieved_ess_fraction"]),
          "active_lower_bound_fraction":float(row["rl/pmpo_active_lower_bound_fraction"]),
          "active_upper_bound_fraction":float(row["rl/pmpo_active_upper_bound_fraction"])}
    assert all(math.isfinite(v) for k,v in item.items() if k!="step")
    observed.append(item)
informative=[r for r in observed if r["active_row_fraction"]>0]
interior=[r for r in informative if 0.02 < r["active_p_mean"] < 0.98]
status="pass" if interior else "degenerate"
payload={"status":status,"criterion":"at least one active batch has 0.02 < mean p < 0.98",
         "rows":observed,"interior_steps":[r["step"] for r in interior]}
Path(sys.argv[2]).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
raise SystemExit(0 if interior else 1)
PY_ADAPTIVE
  then
    rm -f "$ADAPTIVE_SMOKE/step_5"
    touch "$RUN_ROOT/ADAPTIVE_SMOKE_CHECKPOINT_CLEANED"
    rm -rf "$RUN_ROOT/torchinductor_cache"
    touch "$RUN_ROOT/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"
    touch "$RUN_ROOT/PMPO_DEGENERATE_PREFLIGHT" "$RUN_ROOT/PMPO_TERMINAL"
    echo "[$(date -Is)] PMPO paper defaults are boundary-degenerate; formal run skipped"
    exit 0
  fi
  touch "$RUN_ROOT/ADAPTIVE_SMOKE_COMPLETE"
fi
if ! test -f "$RUN_ROOT/ADAPTIVE_SMOKE_CHECKPOINT_CLEANED"; then
  rm -f "$ADAPTIVE_SMOKE/step_5"
  touch "$RUN_ROOT/ADAPTIVE_SMOKE_CHECKPOINT_CLEANED"
fi

# Rebuild both fixed-power controls from the same corrected online-LOO source.
# Historical Holder checkpoints remain preserved, but mixing their old TTT
# lineage into this gate would not be a matched comparison.
train_holder_control() {
  local label="$1" power="$2"
  local out="$RUN_ROOT/controls/$label"
  local checkpoint="$out/step_$RL_STEPS"
  if ! test -s "$checkpoint"; then
    test ! -e "$out/rl_run.json" || {
      echo "refusing incomplete matched Holder control: $label" >&2; exit 1;
    }
    mkdir -p "$out"
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$out" \
        --run-name "w2048_online_loo_${label}_seed${RL_SEED}" \
        --steps "$RL_STEPS" --policy-epochs "$POLICY_EPOCHS" \
        --holder-p-start "$power" --holder-p-end "$power" \
        --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
        --prompt-batch-size "$PROMPT_BATCH" --group-size 4 --augmentation-views 2 \
        --augmentation-view-mode full --local-advantage-coef 1 \
        --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 4 \
        --checkpoint-interval "$RL_STEPS" --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --wandb-project ARC-2026-DRM-RL \
        --wandb-mode online --disable-compile
  fi
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective holder --expected-checkpoint-step "$RL_STEPS" \
    --expected-total-steps "$RL_STEPS" \
    --expected-optimizer-updates "$OPTIMIZER_UPDATES" \
    --output "$out/activity_audit.json" >/dev/null
}
train_holder_control geometric_p0 0
train_holder_control static_p2 2
test -s "$GEOMETRIC_CHECKPOINT" && test -s "$STATIC_CHECKPOINT"

OUT="$RUN_ROOT/arm"
CHECKPOINT="$OUT/step_$RL_STEPS"
if ! test -s "$CHECKPOINT"; then
  test ! -e "$OUT/rl_run.json" || {
    echo "refusing to overwrite incomplete PMPO arm" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$OUT" \
      --run-name "$(basename "$RUN_ROOT")" \
      --steps "$RL_STEPS" --policy-epochs "$POLICY_EPOCHS" \
      --pmpo-ess-clip-threshold 0.1 --pmpo-log-clip 0.4 \
      --pmpo-p-min 0.01 --pmpo-p-max 0.99 --pmpo-bisection-steps 10 \
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
      --prompt-batch-size "$PROMPT_BATCH" --group-size 4 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval "$RL_STEPS" --checkpoint-keep 1 \
      --max-grad-norm 1 --seed "$RL_SEED" --wandb-project ARC-2026-DRM-RL \
      --wandb-mode online --disable-compile
fi

"$PY" scripts/audit_rl_training_activity.py \
  --source "$SOURCE" --checkpoint "$CHECKPOINT" \
  --metadata "$OUT/rl_run.json" --metrics "$OUT/training_metrics.jsonl" \
  --objective pmpo --expected-checkpoint-step "$RL_STEPS" \
  --expected-total-steps "$RL_STEPS" \
  --expected-optimizer-updates "$OPTIMIZER_UPDATES" \
  --output "$OUT/activity_audit.json" >/dev/null

evaluate pmpo "$CHECKPOINT" 8 "$RL_STEPS"
evaluate geometric "$GEOMETRIC_CHECKPOINT" 8 "$RL_STEPS"
evaluate static "$STATIC_CHECKPOINT" 8 "$RL_STEPS"
"$PY" - "$RUN_ROOT" "$TTT_SOURCE_STEP" <<'PY_GATE'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); source_step=int(sys.argv[2])
paths={name:root/f"evals/{name}/airv8/step_50/metrics.json"
       for name in ("pmpo","geometric","static")}
paths["ttt_only"]=root/f"evals/ttt_only/airv8/step_{source_step}/metrics.json"
rows={}
for name,path in paths.items():
    payload=json.load(open(path)); metrics=payload["metrics"]
    diagnostics=json.load(open(path.parent/"evaluators/ARC/candidate_diagnostics.json"))
    row={"checkpoint":payload["checkpoint"],"cell_accuracy":metrics["all"]["accuracy"],
         "oracle_queries":sum(q.get("correct_rank") is not None for q in diagnostics["queries"])}
    for group,prefix in (("ARC","combined"),("ARC/arc15_hard20","arc15"),("ARC/arc2_holdout30","arc2")):
        for k in (1,2,5,8): row[f"{prefix}_pass@{k}"]=metrics[f"{group}/pass@{k}"]
    rows[name]=row
t,g,s,b=rows["pmpo"],rows["geometric"],rows["static"],rows["ttt_only"]
method_gate=((t["combined_pass@2"]>g["combined_pass@2"] and t["combined_pass@8"]>=g["combined_pass@8"]) or
             (t["oracle_queries"]>s["oracle_queries"] and t["combined_pass@2"]>=s["combined_pass@2"]))
ttt_gate=(t["combined_pass@2"]>=b["combined_pass@2"] and
          t["oracle_queries"]>=b["oracle_queries"])
gate=method_gate and ttt_gate
summary={"status":"airv8_complete","selection_is_label_informed":True,
 "deployable":False,"evaluation_scope":"arc15_hard20_plus_arc2_holdout30",
 "rows":rows,"method_gate":method_gate,"ttt_only_noninferiority_gate":ttt_gate,
 "advance_to_airv32":gate,
 "gate":"((p2>geometric and p8>=geometric) or (oracle>static and p2>=static)) and p2>=ttt_only and oracle>=ttt_only"}
(root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print(json.dumps(summary,indent=2,sort_keys=True))
PY_GATE
touch "$RUN_ROOT/PMPO_AIRV8_COMPLETE"

if "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["advance_to_airv32"] else 1)' "$RUN_ROOT/summary.json"; then
  evaluate ttt_only "$SOURCE" 32 "$TTT_SOURCE_STEP"
  evaluate pmpo "$CHECKPOINT" 32 "$RL_STEPS"
  evaluate geometric "$GEOMETRIC_CHECKPOINT" 32 "$RL_STEPS"
  evaluate static "$STATIC_CHECKPOINT" 32 "$RL_STEPS"
  touch "$RUN_ROOT/PMPO_AIRV32_COMPLETE"
fi

test -s "$CHECKPOINT"
find "$OUT" "$RUN_ROOT/controls" -type f -name 'training_state_step_*.pt' -delete
rm -rf "$RUN_ROOT/torchinductor_cache"
touch "$RUN_ROOT/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"
touch "$RUN_ROOT/PMPO_TERMINAL"
echo "[$(date -Is)] PMPO terminal"
