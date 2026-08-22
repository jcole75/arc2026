#!/usr/bin/env bash
set -Eeuo pipefail

# Matched likelihood-accounting control. The first two arms use one-epoch flat
# REINFORCE; the sole treatment is whether replay scores the legacy normalized
# retained-token/position action or the exact augmented DRM action (all token
# proposals plus the unnormalized Plackett-Luce commit prefix). By default a
# third arm adds paper-matched DiSPO fixed-state credit to the exact-action arm:
# two cached-logit branches, degree-4 late sampling, and coefficient 0.5.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_LINEAGE_ROOT="${DRM_SOURCE_LINEAGE_ROOT:-$BASE/repo_w2048_pmpo_20260811}"
PMPO_RUN="${DRM_PMPO_RUN:-$BASE/runs/drm_w2048_pmpo_rl_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$PMPO_RUN/PMPO_TERMINAL}"
ONLINE_TTT_RUN="${DRM_ONLINE_TTT_RUN:-$BASE/runs/drm_w2048_dev50_online_loo_ttt_source_20260811}"
ONLINE_TTT_RECORD="${DRM_ONLINE_TTT_RECORD:-$ONLINE_TTT_RUN/source.json}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_exact_augmented_action_rl_20260811}"
TRAIN_DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
EVAL32="$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_STEPS=100
RL_SEED=820231
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MINIMUM_TTT_EXAMPLES="${DRM_MINIMUM_TTT_EXAMPLES:-100000}"
MAX_AIRV="${DRM_MAX_AIRV:-32}"
INCLUDE_DISPO="${DRM_INCLUDE_DISPO:-1}"
SOURCE_CONTRACT="${DRM_SOURCE_CONTRACT:-online_ema999}"

case "$MAX_AIRV" in
  8|32) ;;
  *) echo "DRM_MAX_AIRV must be 8 or 32" >&2; exit 2 ;;
esac
case "$INCLUDE_DISPO" in
  0|1) ;;
  *) echo "DRM_INCLUDE_DISPO must be 0 or 1" >&2; exit 2 ;;
esac

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for bounded PMPO terminal: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

case "$SOURCE_CONTRACT" in
  online_ema999)
    "$PY" "$ROOT/scripts/validate_online_ttt_source.py" "$ONLINE_TTT_RECORD" \
      --minimum-examples "$MINIMUM_TTT_EXAMPLES" ;;
  short_horizon)
    "$PY" "$ROOT/scripts/validate_short_horizon_ttt_source.py" \
      "$ONLINE_TTT_RECORD" --minimum-examples "$MINIMUM_TTT_EXAMPLES" \
      --maximum-examples 27000 ;;
  *) echo "unknown DRM_SOURCE_CONTRACT: $SOURCE_CONTRACT" >&2; exit 2 ;;
esac
SOURCE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$ONLINE_TTT_RECORD")"
SOURCE_SHA="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$ONLINE_TTT_RECORD")"
SOURCE_CONFIG="$(dirname "$SOURCE")/all_config.yaml"

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$SOURCE_LINEAGE_ROOT/models/recursive_reasoning/rm.py" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL8/eval_suite_manifest.json" \
  "$EVAL32/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing exact-action input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another exact-action launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_exact_augmented_action_rl.sh
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_rl_training_activity.py scripts/audit_ttt_eval_lineage.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q tests/test_drm_rl.py \
    tests/test_train_drm_rl.py tests/test_train_drm_rl_views.py \
    tests/test_audit_ttt_eval_lineage.py \
    tests/test_w2048_exact_augmented_action_launcher.py \
    -k 'exact_augmented or exact_action or fixed_state or online_complete_group_padding'
  "$PY" - "$ROOT" "$SOURCE_LINEAGE_ROOT" "$RUN/implementation_parity.json" <<'PY_PARITY'
import hashlib, json, sys
from pathlib import Path
root,reference,out=map(Path,sys.argv[1:])
names=("pretrain.py","puzzle_dataset.py","models/losses.py",
       "models/recursive_reasoning/rm.py","diffusion/schedulers.py")
rows={}
for name in names:
    current=(root/name).read_bytes(); expected=(reference/name).read_bytes()
    if current != expected:
        raise AssertionError(f"exact-action model lineage drift: {name}")
    rows[name]=hashlib.sha256(current).hexdigest()
out.write_text(json.dumps({"status":"pass","reference":str(reference),
                           "identical_sha256":rows},indent=2,sort_keys=True)+"\n")
PY_PARITY
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL8/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" <<'PY_COHORT'
import json, sys
expected={"arc15_hard20":{"tasks":20,"support_pairs":80,"query_outputs":20},
          "arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50}}
for path,views in zip(sys.argv[1:],(0,8,32)):
    x=json.load(open(path)); assert x["seed"]==20260810
    assert x["num_aug"]==views and x["task_groups"]==expected
PY_COHORT
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

common_args=(
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE"
  --data-path "$TRAIN_DATA" --steps "$RL_STEPS" --policy-epochs 1
  --reinforce-token-normalization boundary_mean
  --gradient-boundary-selection uniform --gradient-boundaries 4
  --prompt-batch-size 8 --group-size 4 --augmentation-views 2
  --augmentation-view-mode full --local-advantage-coef 1
  --generalization-advantage-coef 1 --generalization-minimum-weight 0.5
  --generalization-consistency-weight 0.25 --exact-reward-mode decoded
  --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25
  --position-coef 1 --entropy-coef 0 --token-temperature 0.9
  --position-temperature 0.5 --checkpoint-interval "$RL_STEPS"
  --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" --disable-compile
)

# Real CUDA smoke exercises exact proposal and Plackett-Luce replay before the
# formal matched pair. It uses the production scoring options at small width.
SMOKE="$RUN/exact_cuda_smoke"
if ! test -f "$RUN/EXACT_CUDA_SMOKE_COMPLETE"; then
  test ! -e "$SMOKE/rl_run.json" || {
    echo "refusing incomplete exact-action smoke" >&2; exit 1;
  }
  smoke_args=("${common_args[@]}")
  smoke_args+=(--output-dir "$SMOKE" --run-name exact_action_cuda_smoke
    --reinforce-action-score exact_augmented --exact-augmented-action-scale 0.0011111111111111111
    --wandb-mode disabled)
  # Replace only the formal horizon/checkpoint values in the copied argument vector.
  for i in "${!smoke_args[@]}"; do
    test "${smoke_args[$i]}" != "$RL_STEPS" || smoke_args[i]=1
  done
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py "${smoke_args[@]}"
  "$PY" - "$SMOKE/rl_run.json" "$SMOKE/training_metrics.jsonl" <<'PY_SMOKE'
import json, math, sys
m=json.load(open(sys.argv[1])); rows=[json.loads(x) for x in open(sys.argv[2]) if x.strip()]
assert m["reinforce_action_score"]=="exact_augmented" and m["policy_epochs"]==1
assert len(rows)==1 and rows[0]["rl/exact_augmented_action_scoring"]==1
assert math.isfinite(float(rows[0]["train/grad_norm"])) and float(rows[0]["train/grad_norm"])>0
delta=float(rows[0]["rl/exact_augmented_behavior_delta_abs"])
assert math.isfinite(delta) and delta <= 1e-3, delta
PY_SMOKE
  rm -f "$SMOKE/step_1" "$SMOKE"/training_state_step_*.pt
  touch "$RUN/EXACT_CUDA_SMOKE_COMPLETE"
fi

# DiSPO retains one row-local intermediate state and performs one additional
# action-only replay. Exercise that path at the complete formal prompt/group/
# view batch before committing to the treatment arm.
DISPO_SMOKE="$RUN/dispo_cuda_smoke"
if test "$INCLUDE_DISPO" = 1 && ! test -f "$RUN/DISPO_CUDA_SMOKE_COMPLETE"; then
  test ! -e "$DISPO_SMOKE/rl_run.json" || {
    echo "refusing incomplete DiSPO CUDA smoke" >&2; exit 1;
  }
  dispo_smoke_args=("${common_args[@]}")
  dispo_smoke_args+=(--output-dir "$DISPO_SMOKE" --run-name dispo_cuda_smoke
    --reinforce-action-score exact_augmented
    --exact-augmented-action-scale 0.0011111111111111111
    --fixed-state-step-coef 0.5 --fixed-state-branches 2
    --fixed-state-late-power 4 --wandb-mode disabled)
  for i in "${!dispo_smoke_args[@]}"; do
    test "${dispo_smoke_args[$i]}" != "$RL_STEPS" || dispo_smoke_args[i]=1
  done
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
    "${dispo_smoke_args[@]}"
  "$PY" - "$DISPO_SMOKE/rl_run.json" \
    "$DISPO_SMOKE/training_metrics.jsonl" <<'PY_DISPO_SMOKE'
import json, math, sys
m=json.load(open(sys.argv[1])); rows=[json.loads(x) for x in open(sys.argv[2]) if x.strip()]
assert m["reinforce_action_score"]=="exact_augmented" and m["policy_epochs"]==1
assert m["fixed_state_step_coef"]==0.5 and m["fixed_state_branches"]==2
assert m["fixed_state_late_power"]==4 and len(rows)==1
assert m["fixed_state_source"]=="https://arxiv.org/abs/2602.06462"
assert m["fixed_state_gradient_scope"]=="only_cells_masked_in_selected_state"
r=rows[0]
for key in ("train/grad_norm","train/max_cuda_memory_allocated_gib",
            "train/max_cuda_memory_reserved_gib","rl/fixed_state_policy_loss",
            "rl/fixed_state_ratio","rl/fixed_state_active_fraction",
            "rl/fixed_state_action_count",
            "rl/fixed_state_log_ratio_abs_max"):
    assert math.isfinite(float(r[key])), key
assert float(r["train/grad_norm"])>0
assert abs(float(r["rl/fixed_state_ratio"])-1) <= 1e-3
assert float(r["rl/fixed_state_log_ratio_abs_max"]) <= 1e-3
assert float(r["rl/fixed_state_action_count"])>0
PY_DISPO_SMOKE
  rm -f "$DISPO_SMOKE/step_1" "$DISPO_SMOKE"/training_state_step_*.pt
  touch "$RUN/DISPO_CUDA_SMOKE_COMPLETE"
fi

training_arms=(normalized exact_augmented)
if test "$INCLUDE_DISPO" = 1; then
  training_arms+=(exact_augmented_dispo)
fi

for arm in "${training_arms[@]}"; do
  out="$RUN/arms/$arm"
  checkpoint="$out/step_$RL_STEPS"
  if ! test -s "$checkpoint"; then
    test ! -e "$out/rl_run.json" || {
      echo "refusing incomplete exact-action arm: $arm" >&2; exit 1;
    }
    extra=(--reinforce-action-score normalized)
    if test "$arm" != normalized; then
      extra=(--reinforce-action-score exact_augmented
        --exact-augmented-action-scale 0.0011111111111111111)
    fi
    if test "$arm" = exact_augmented_dispo; then
      extra+=(--fixed-state-step-coef 0.5 --fixed-state-branches 2
        --fixed-state-late-power 4)
    fi
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
      "$PY" -u train_drm_rl.py "${common_args[@]}" \
      --output-dir "$out" --run-name "w2048_${arm}_action_score_seed${RL_SEED}" \
      "${extra[@]}" --wandb-project ARC-2026-DRM-RL --wandb-mode online
  fi
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" --metadata "$out/rl_run.json" \
    --metrics "$out/training_metrics.jsonl" --objective reinforce \
    --expected-checkpoint-step "$RL_STEPS" --expected-total-steps "$RL_STEPS" \
    --expected-optimizer-updates "$RL_STEPS" --output "$out/activity_audit.json" >/dev/null
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$out/rl_run.json" --eval-data-root "$EVAL8" \
    --output "$out/cohort_lineage_audit.json" >/dev/null
  expected_score="$arm"
  test "$arm" = exact_augmented_dispo && expected_score=exact_augmented
  "$PY" - "$out/rl_run.json" "$expected_score" "$arm" <<'PY_METADATA'
import json, sys
x=json.load(open(sys.argv[1])); assert x["reinforce_action_score"]==sys.argv[2]
assert x["policy_epochs"]==1 and x["reinforce_token_normalization"]=="boundary_mean"
assert x["position_coef"]==1 and x["entropy_coef"]==0
if sys.argv[3]=="exact_augmented_dispo":
    assert x["fixed_state_step_coef"]==0.5
    assert x["fixed_state_branches"]==2 and x["fixed_state_late_power"]==4
    assert x["fixed_state_source"]=="https://arxiv.org/abs/2602.06462"
    assert x["fixed_state_gradient_scope"]=="only_cells_masked_in_selected_state"
    assert x["fixed_state_branch_generation"].startswith("independent_complete_fills")
else:
    assert x["fixed_state_step_coef"]==0
PY_METADATA
  if test "$arm" != normalized; then
    "$PY" - "$out/training_metrics.jsonl" "$out/exact_replay_audit.json" <<'PY_REPLAY_AUDIT'
import json, math, sys
from pathlib import Path
rows=[json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
assert len(rows)==100 and [int(r["step"]) for r in rows]==list(range(1,101))
deltas=[float(r["rl/exact_augmented_behavior_delta_abs"]) for r in rows]
scores=[float(r["rl/exact_augmented_action_log_prob"]) for r in rows]
assert all(math.isfinite(x) for x in deltas+scores)
assert all(float(r["rl/exact_augmented_action_scoring"])==1.0 for r in rows)
assert max(deltas) <= 1e-3, max(deltas)
payload={"status":"pass","steps":len(rows),"maximum_behavior_replay_delta_abs":max(deltas),
         "mean_behavior_replay_delta_abs":sum(deltas)/len(deltas),
         "mean_exact_augmented_action_log_prob":sum(scores)/len(scores),
         "tolerance":1e-3,
         "scope":"uniformly retained sampled boundaries; not full-trajectory marginal likelihood"}
Path(sys.argv[2]).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_REPLAY_AUDIT
  fi
done

metrics_valid() {
  local path="$1" checkpoint="$2" views="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$views" <<'PY_METRICS'
import json, math, sys
from collections import Counter
from pathlib import Path
path,checkpoint,views=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
x=json.load(open(path)); assert x["step"]==100 and Path(x["checkpoint"])==checkpoint
m=x["metrics"]
for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
    for k in (1,2,5,views): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
q=json.load(open(path.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
PY_METRICS
}

evaluate() {
  local model="$1" checkpoint="$2" views="$3" data="$EVAL8"
  test "$views" = 32 && data="$EVAL32"
  local out="$RUN/evals/$model/airv$views"
  local metrics="$out/step_$RL_STEPS/metrics.json"
  metrics_valid "$metrics" "$checkpoint" "$views" 2>/dev/null && return
  test ! -e "$metrics" || { echo "refusing invalid metrics: $metrics" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$out" \
    --step "$RL_STEPS" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$data]" "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
    arch.diffusion_inference_confidence_masking=false \
    "evaluators.0.pass_Ks=[1,2,5,$views]" +evaluators.0.save_view_diagnostics=true
  metrics_valid "$metrics" "$checkpoint" "$views"
}

for arm in "${training_arms[@]}"; do
  evaluate "$arm" "$RUN/arms/$arm/step_$RL_STEPS" 8
done
"$PY" - "$RUN" <<'PY_GATE'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows={}
for arm in ("normalized","exact_augmented"):
    p=root/f"evals/{arm}/airv8/step_100/metrics.json"; x=json.load(open(p)); m=x["metrics"]
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    rows[arm]={"pass@1":m["ARC/pass@1"],"pass@2":m["ARC/pass@2"],
               "pass@5":m["ARC/pass@5"],"pass@8":m["ARC/pass@8"],
               "cell_accuracy":m["all"]["accuracy"],
               "oracle_queries":sum(r.get("correct_rank") is not None for r in q)}
n,e=rows["normalized"],rows["exact_augmented"]
advance=(e["pass@2"]>n["pass@2"] or
         (e["pass@2"]==n["pass@2"] and (e["pass@8"],e["cell_accuracy"])>(n["pass@8"],n["cell_accuracy"])))
result={"status":"airv8_complete","evaluation_scope":"arc15_hard20_plus_arc2_holdout30",
        "rows":rows,"advance_to_airv32":advance,
        "gate":"exact pass@2; pass@8 then cell accuracy break ties"}
(root/"summary.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_GATE
touch "$RUN/EXACT_ACTION_AIRV8_COMPLETE"

if test "$INCLUDE_DISPO" = 1; then
  "$PY" - "$RUN" <<'PY_DISPO'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows={}
for arm in ("exact_augmented","exact_augmented_dispo"):
    p=root/f"evals/{arm}/airv8/step_100/metrics.json"; x=json.load(open(p)); m=x["metrics"]
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    rows[arm]={"pass@1":m["ARC/pass@1"],"pass@2":m["ARC/pass@2"],
               "pass@5":m["ARC/pass@5"],"pass@8":m["ARC/pass@8"],
               "cell_accuracy":m["all"]["accuracy"],
               "oracle_queries":sum(r.get("correct_rank") is not None for r in q)}
b,d=rows["exact_augmented"],rows["exact_augmented_dispo"]
history=[json.loads(line) for line in
         (root/"arms/exact_augmented_dispo/training_metrics.jsonl").read_text().splitlines()
         if line.strip()]
assert len(history)==100 and [int(row["step"]) for row in history]==list(range(1,101))
diagnostic_keys=("rl/fixed_state_active","rl/fixed_state_active_fraction",
                 "rl/fixed_state_action_count","rl/fixed_state_boundary_index",
                 "rl/fixed_state_branch_exact")
training_diagnostics={key:sum(float(row[key]) for row in history)/len(history)
                      for key in diagnostic_keys}
assert training_diagnostics["rl/fixed_state_active_fraction"]==training_diagnostics["rl/fixed_state_active"]
advance=(d["pass@2"]>b["pass@2"] or
         (d["pass@2"]==b["pass@2"] and
          (d["pass@8"],d["cell_accuracy"])>(b["pass@8"],b["cell_accuracy"])))
result={"status":"airv8_complete","evaluation_scope":"arc15_hard20_plus_arc2_holdout30",
        "paper_recipe":{"fixed_state_step_coef":0.5,"fixed_state_branches":2,
                        "fixed_state_late_power":4},
        "rows":rows,"training_diagnostics":training_diagnostics,
        "dispo_improves":advance,
        "gate":"exact pass@2; pass@8 then cell accuracy break ties"}
(root/"dispo_summary.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_DISPO
  touch "$RUN/DISPO_AIRV8_COMPLETE"
fi

if test "$MAX_AIRV" = 32 && \
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["advance_to_airv32"] else 1)' "$RUN/summary.json"; then
  for arm in normalized exact_augmented; do evaluate "$arm" "$RUN/arms/$arm/step_$RL_STEPS" 32; done
  touch "$RUN/EXACT_ACTION_AIRV32_COMPLETE"
fi

find "$RUN/arms" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/EXACT_ACTION_RL_TERMINAL"
echo "[$(date -Is)] exact augmented-action likelihood control terminal"
