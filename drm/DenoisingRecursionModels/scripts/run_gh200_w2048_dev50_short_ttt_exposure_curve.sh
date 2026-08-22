#!/usr/bin/env bash
set -Eeuo pipefail

# Run a hash-matched stochastic replicate of the first half of the corrected
# dev50 online-LOO recipe and evaluate every early EMA snapshot. The existing
# 102k-example endpoint is a read-only reference. This tests whether excessive
# TTT exposure, rather than the RL objective, plausibly caused weak ARC-2.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_short_ttt_curve_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_ROOT="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5"
SOURCE="$SOURCE_ROOT/step_1600000"
SOURCE_SHA=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
PRIOR_RUN="$BASE/runs/drm_w2048_dev50_online_loo_ttt_source_20260811"
PRIOR_RECORD="$PRIOR_RUN/source.json"
CAPACITY_RECORD="$PRIOR_RUN/batch_selection.json"
PROVENANCE_ROOT="$BASE/repo_w2048_pmpo_20260811"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_dev50_short_ttt_exposure_curve_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_exact_augmented_action_rl_20260811/SUPERSEDED_BY_SHORT_TTT_EXPOSURE_CURVE}"
TTT_BATCH=64
TTT_LR="${DRM_TTT_LR:-1e-4}"
FINAL_STEP=800
SNAPSHOT_STEPS=(50 100 200 400 800)
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
EVAL_SEED=20260810

for path in "$PY" "$SOURCE" "$SOURCE_ROOT/all_config.yaml" "$PRIOR_RECORD" \
  "$CAPACITY_RECORD" "$DATA/eval_suite_manifest.json" \
  "$EVAL8/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing short-TTT input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN/checkpoints" "$RUN/evals" "$RUN/wandb" \
  "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another short-TTT curve owns the lock"; exit 0; }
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

# An exposure curve is interpretable only if its train/inference implementation
# matches the original 102k trajectory.  The sole allowed finetune difference
# is the report-only effective-exposure field added to EMA snapshot metadata.
"$PY" - "$ROOT" "$PROVENANCE_ROOT" "$RUN/implementation_parity.json" <<'PY_PARITY'
import difflib, hashlib, json, sys
from pathlib import Path
root,reference,out=map(Path,sys.argv[1:])
identical=("pretrain.py","puzzle_dataset.py","models/losses.py",
           "models/recursive_reasoning/rm.py","diffusion/schedulers.py")
rows={}
for name in identical:
    a=(root/name).read_bytes(); b=(reference/name).read_bytes()
    assert a==b, f"implementation drift from 102k TTT source: {name}"
    rows[name]=hashlib.sha256(a).hexdigest()
current=(root/"finetune_checkpoint.py").read_text()
prior=(reference/"finetune_checkpoint.py").read_text()
exposure_line='"invocation_effective_examples": invocation_effective_examples,'
changes=[line for line in difflib.ndiff(prior.splitlines(),current.splitlines())
         if line.startswith(("+ ","- "))]
assert len(changes)==3 and all(
    line.startswith("+ ") and line[2:].strip()==exposure_line for line in changes
), "finetune implementation differs beyond snapshot exposure reporting"
payload={"status":"pass","reference":str(reference),"identical_sha256":rows,
         "allowed_finetune_delta":"EMA snapshot metadata only: invocation_effective_examples",
         "finetune_sha256":hashlib.sha256(current.encode()).hexdigest(),
         "reference_finetune_sha256":hashlib.sha256(prior.encode()).hexdigest()}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_PARITY

# All CPU/static checks and the label-free capacity reuse audit happen before
# this job is allowed to acquire CUDA.
if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_dev50_short_ttt_exposure_curve.sh
  "$PY" -m py_compile finetune_checkpoint.py puzzle_dataset.py \
    scripts/audit_ttt_data_separation.py scripts/validate_online_ttt_source.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_puzzle_augmentation.py tests/test_online_ttt_protocol.py \
    tests/test_audit_ttt_data_separation.py \
    tests/test_w2048_dev50_short_ttt_exposure_curve_launcher.py
  "$PY" - "$DATA/eval_suite_manifest.json" \
    "$EVAL8/eval_suite_manifest.json" "$CAPACITY_RECORD" <<'PY_PREFLIGHT'
import json, sys
expected={"arc15_hard20":{"tasks":20,"support_pairs":80,"query_outputs":20},
          "arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50}}
for path,views in zip(sys.argv[1:3],(0,8)):
    x=json.load(open(path)); assert x["seed"]==20260810
    assert x["num_aug"]==views and x["task_groups"]==expected
capacity=json.load(open(sys.argv[3]))
assert capacity["selection_uses_labels"] is False
assert capacity["selected_batch"]==64
safe=[r for r in capacity["rows"] if r["status"]=="complete" and r["batch"]==64]
assert len(safe)==1 and safe[0]["peak_reserved_gib"]<86
PY_PREFLIGHT
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

SEPARATION_AUDIT="$RUN/ttt_data_separation_audit.json"
if ! test -s "$SEPARATION_AUDIT"; then
  "$PY" scripts/audit_ttt_data_separation.py \
    --finetune-source "$ROOT/finetune_checkpoint.py" \
    --data-root "$DATA" --output "$SEPARATION_AUDIT" >/dev/null
fi
"$PY" - "$SEPARATION_AUDIT" <<'PY_SEPARATION'
import json, sys
x=json.load(open(sys.argv[1]))
assert x["status"]=="pass"
assert x["adaptation_split"]=="train" and x["adaptation_test_set_mode"] is False
assert x["train_rows"]==174 and x["test_query_rows"]==70
assert x["query_labels_loaded_by_adaptation"] is False
PY_SEPARATION

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for superseded 100k-source RL marker"
  sleep 30
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

CHECKPOINTS="$RUN/checkpoints"
if ! test -s "$CHECKPOINTS/step_$FINAL_STEP"; then
  test ! -e "$CHECKPOINTS/finetune_report.json" || {
    echo "refusing incomplete short-TTT trajectory" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$CHECKPOINTS" \
      --online-steps "$FINAL_STEP" --log-every 25 --checkpoint-every 200 \
      --recovery-keep 2 --ema-snapshot-steps 50 100 200 400 \
      --ema-rate 0.999 --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name "drm_w2048_dev50_online_loo_ttt_early_curve_lr${TTT_LR}_20260811" \
      global_batch_size="$TTT_BATCH" optimizer=adam_atan2 lr="$TTT_LR" \
      lr_warmup_steps=0 lr_min_ratio=1.0 weight_decay=0.1 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true
fi

"$PY" - "$CHECKPOINTS/finetune_report.json" "$FINAL_STEP" "$TTT_LR" \
  "${SNAPSHOT_STEPS[@]}" <<'PY_TRAJECTORY'
import json, sys
from pathlib import Path
report=json.load(open(sys.argv[1])); final=int(sys.argv[2]); expected_lr=float(sys.argv[3])
expected=list(map(int,sys.argv[4:])); a=report["adaptation"]; cfg=a["config"]
assert a["optimizer_steps"]==final and a["support_complete_puzzles"] is True
assert cfg["online_train_steps"]==final and cfg["epochs"]==1
assert cfg["global_batch_size"]==64 and cfg["optimizer"]=="adam_atan2"
assert float(cfg["lr"])==expected_lr and int(cfg["lr_warmup_steps"])==0
assert a["ema"]["enabled"] is True and float(a["ema"]["rate"])==0.999
rows={int(s["optimizer_step"]):s for s in a["snapshots"]}
assert sorted(rows)==expected, (sorted(rows),expected)
exposures=[]
for step in expected:
    row=rows[step]; path=Path(row["checkpoint"])
    assert path.is_file() and path.name==f"step_{step}"
    exposures.append(int(row["invocation_effective_examples"]))
assert exposures==sorted(exposures) and len(set(exposures))==len(exposures)
assert 45000 <= exposures[-1] <= 51200, exposures[-1]
PY_TRAJECTORY

metrics_valid() {
  local path="$1" checkpoint="$2" embedded_step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$embedded_step" "$views" <<'PY_METRICS'
import json, math, sys
from collections import Counter
from pathlib import Path
p,checkpoint,step,views=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
x=json.load(open(p)); assert x["step"]==step and Path(x["checkpoint"])==checkpoint
m=x["metrics"]
for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
    for k in (1,2,5,views): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==70
assert Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
PY_METRICS
}

evaluate_one() {
  local tag="$1" checkpoint="$2" embedded_step="$3"
  local out="$RUN/evals/$tag"
  local metrics="$out/step_$embedded_step/metrics.json"
  metrics_valid "$metrics" "$checkpoint" "$embedded_step" 8 2>/dev/null && return
  test ! -e "$metrics" || { echo "refusing invalid short-TTT metrics: $metrics" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$out" \
    --step "$embedded_step" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed="$EVAL_SEED" \
    arch.diffusion_inference_confidence_masking=false \
    "evaluators.0.pass_Ks=[1,2,5,8]" +evaluators.0.save_view_diagnostics=true
  metrics_valid "$metrics" "$checkpoint" "$embedded_step" 8
}

PRIOR_CHECKPOINT="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$PRIOR_RECORD")"
PRIOR_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["optimizer_steps"])' "$PRIOR_RECORD")"
PRIOR_SHA="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$PRIOR_RECORD")"
echo "$PRIOR_SHA  $PRIOR_CHECKPOINT" | sha256sum -c -

evaluate_one pretrain_ttt0 "$SOURCE" 1600000
for step in "${SNAPSHOT_STEPS[@]}"; do
  evaluate_one "short_step$step" "$CHECKPOINTS/step_$step" "$step"
done
evaluate_one prior_102k "$PRIOR_CHECKPOINT" "$PRIOR_STEP"

"$PY" - "$RUN" "$CHECKPOINTS/finetune_report.json" "$SOURCE" "$SOURCE_SHA" \
  "$PRIOR_RECORD" "$SEPARATION_AUDIT" "$TTT_LR" <<'PY_SUMMARY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1]); report=json.load(open(sys.argv[2])); source=Path(sys.argv[3])
source_sha=sys.argv[4]; prior=json.load(open(sys.argv[5])); separation=Path(sys.argv[6])
ttt_lr=float(sys.argv[7])
snapshots={int(s["optimizer_step"]):s for s in report["adaptation"]["snapshots"]}
specs=[("pretrain_ttt0",source,1_600_000,0,"pretraining_source")]
for step in (50,100,200,400,800):
    s=snapshots[step]
    specs.append((f"short_step{step}",Path(s["checkpoint"]),step,
                  int(s["invocation_effective_examples"]),"new_short_curve"))
specs.append(("prior_102k",Path(prior["checkpoint"]),int(prior["optimizer_steps"]),
              int(prior["effective_examples"]),"prior_corrected_endpoint"))
rows=[]
for tag,checkpoint,step,examples,kind in specs:
    p=root/f"evals/{tag}/step_{step}/metrics.json"; x=json.load(open(p)); m=x["metrics"]
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    row={"tag":tag,"kind":kind,"checkpoint":str(checkpoint),
         "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
         "optimizer_steps":step if kind!="pretraining_source" else 0,
         "effective_ttt_examples":examples,
         "mean_augmented_presentations_per_support_row":examples/174,
         "ema_cumulative_update_weight":(
             0.0 if kind=="pretraining_source" else 1.0-0.999**step
         ),
         "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
         "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
         "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
         "cell_accuracy":float(m["all"]["accuracy"]),
         "shape_accuracy":float(m["all"]["shape_accuracy"]),
         "oracle_queries":sum(r.get("correct_rank") is not None for r in q)}
    rows.append(row)
winner=max(rows,key=lambda r:(r["arc2_holdout30"]["pass@2"],
                              r["arc2_holdout30"]["pass@8"],
                              r["combined"]["pass@2"],r["cell_accuracy"],
                              -r["effective_ttt_examples"]))
best_new_short=max(
    (r for r in rows if r["kind"]=="new_short_curve"),
    key=lambda r:(r["arc2_holdout30"]["pass@2"],
                  r["arc2_holdout30"]["pass@8"],
                  r["combined"]["pass@2"],r["cell_accuracy"],
                  -r["effective_ttt_examples"]),
)
prior_row=next(r for r in rows if r["tag"]=="prior_102k")
payload={"status":"complete","evaluation_scope":"reduced dev50 only: ARC-1.5 hard20 plus ARC-2 holdout30",
 "airv":8,"ttt_data":"174 support rows: 80 ARC-1.5 hard20 plus 94 ARC-2 holdout30",
 "query_rows_excluded_from_ttt":70,
 "protocol":"hash-matched stochastic replicate; dynamic online complete-task-group true leave-one-out; fresh augmentation; no replay",
 "optimizer":"adam_atan2","learning_rate":ttt_lr,"warmup_steps":0,"ema_rate":0.999,
 "selection":"ARC-2 holdout30 pass@2, then ARC-2 pass@8, combined pass@2, cell accuracy, lower exposure",
 "selection_uses_query_labels":True,"rows":rows,"winner":winner,
 "best_new_short":best_new_short,
 "winner_minus_prior_102k_arc2_pass@2":winner["arc2_holdout30"]["pass@2"]-prior_row["arc2_holdout30"]["pass@2"]}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
def new_short_record(row):
    return {"status":"complete",
     "protocol":"dynamic_online_complete_group_leave_one_out",
     "source_pretraining_checkpoint":str(source),"source_pretraining_sha256":source_sha,
     "checkpoint":row["checkpoint"],"checkpoint_sha256":row["checkpoint_sha256"],
     "optimizer_steps":row["optimizer_steps"],"effective_examples":row["effective_ttt_examples"],
     "selected_batch":64,"optimizer":"adam_atan2","learning_rate":ttt_lr,
     "warmup_steps":0,"ema":True,"ema_rate":0.999,
     "evaluation_scope":"arc15_hard20_plus_arc2_holdout30_support_only",
     "held_target_excluded_from_support_context":True,
     "complete_task_groups_are_atomic":True,
     "task_shared_augmentation_components":["dihedral","color_permutation"],
     "pair_shared_augmentation_components":["input_output_translation"],
     "augmentation_implementation":prior["augmentation_implementation"],
     "augmentation_implementation_sha256":prior["augmentation_implementation_sha256"],
     "augmentation_regression_tests":prior["augmentation_regression_tests"],
     "ttt_data_separation_audit":str(separation),
     "ttt_data_separation_audit_sha256":hashlib.sha256(separation.read_bytes()).hexdigest(),
     "stored_augmented_replay":False,"query_labels_loaded_by_ttt":False,
     "selection_uses_query_labels":True,
     "selection_summary":str(root/"summary.json")}
if winner["kind"]=="prior_corrected_endpoint":
    # Preserve the inherited checkpoint's actual optimizer/LR/audit lineage;
    # the current curve's LR did not create this reference checkpoint.
    record=dict(prior)
elif winner["kind"]=="new_short_curve":
    record=new_short_record(winner)
else:
    record={"status":"complete","protocol":"pretraining_no_ttt",
     "source_pretraining_checkpoint":str(source),"source_pretraining_sha256":source_sha,
     "checkpoint":winner["checkpoint"],"checkpoint_sha256":winner["checkpoint_sha256"],
     "optimizer_steps":0,"effective_examples":0,"selected_batch":None,
     "optimizer":None,"learning_rate":None,"warmup_steps":None,
     "ema":False,"ema_rate":None,
     "evaluation_scope":"arc15_hard20_plus_arc2_holdout30_inference_only",
     "held_target_excluded_from_support_context":None,
     "complete_task_groups_are_atomic":None,
     "task_shared_augmentation_components":[],
     "pair_shared_augmentation_components":[],
     "augmentation_implementation":None,
     "augmentation_implementation_sha256":None,
     "augmentation_regression_tests":[],"ttt_data_separation_audit":None,
     "ttt_data_separation_audit_sha256":None,
     "stored_augmented_replay":False,"query_labels_loaded_by_ttt":False}
record.update({"selection_uses_query_labels":True,
               "selection_summary":str(root/"summary.json")})
(root/"source.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
short_record=new_short_record(best_new_short)
(root/"best_new_short_source.json").write_text(
    json.dumps(short_record,indent=2,sort_keys=True)+"\n"
)
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SUMMARY

# Keep the overall winner plus one best new model for cross-LR selection.
# Source/prior checkpoints live outside this run and are never touched.
# Metrics and diagnostics for every point remain.
WINNER_CHECKPOINT="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["checkpoint"])' "$RUN/summary.json")"
SHORT_WINNER_CHECKPOINT="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_new_short"]["checkpoint"])' "$RUN/summary.json")"
for step in "${SNAPSHOT_STEPS[@]}"; do
  candidate="$CHECKPOINTS/step_$step"
  test "$candidate" = "$WINNER_CHECKPOINT" || \
    test "$candidate" = "$SHORT_WINNER_CHECKPOINT" || rm -f "$candidate"
done
find "$CHECKPOINTS" -type f -name 'training_state_step_*.pt' -delete
# These convenience pointers refer to the terminal trajectory rather than the
# selected source and can become dangling after nonwinning weights are pruned.
rm -f "$CHECKPOINTS/latest_checkpoint.json" \
  "$CHECKPOINTS/latest_training_state.json"
rm -rf "$RUN/torchinductor_cache"
rm -f "$RUN/BLOCKED"
touch "$RUN/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE" "$RUN/TTT_EXPOSURE_CURVE_TERMINAL"
echo "[$(date -Is)] reduced-dev50 short-TTT exposure curve terminal"
