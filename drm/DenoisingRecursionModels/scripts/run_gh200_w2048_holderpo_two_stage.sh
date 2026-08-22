#!/usr/bin/env bash
set -euo pipefail

# Evidence-driven HolderPO follow-up: positive-power discovery for the first
# half of rollout batches, then geometric consolidation. It reuses the exact
# source, optimizer budget, support cohort, and evaluator of the completed
# Holder screen.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_holder_two_stage_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
HOLDER_RUN="${DRM_HOLDER_RUN:-$BASE/runs/drm_w2048_source_high_oracle_holderpo_rl_20260810}"
REPLICATION_RUN="${DRM_REPLICATION_RUN:-$BASE/runs/drm_w2048_holderpo_static_p2_replication_20260811}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$CONJOINT_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE}"
REPLICATION_MARKER="${DRM_REPLICATION_MARKER:-$REPLICATION_RUN/HOLDER_STATIC_REPLICATION_TERMINAL}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_holderpo_two_stage_20260811}"
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
SOURCE_SHA="6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808"
GEOMETRIC32="$HOLDER_RUN/evals/geometric_p0/airv32/step_50/metrics.json"
STATIC32="$HOLDER_RUN/evals/static_p2/airv32/step_50/metrics.json"
GEOMETRIC128="$HOLDER_RUN/evals/geometric_p0/airv128/step_50/metrics.json"
STATIC128="$HOLDER_RUN/evals/static_p2/airv128/step_50/metrics.json"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEPS=50
POLICY_EPOCHS=4
OPTIMIZER_UPDATES=$((RL_STEPS * POLICY_EPOCHS))
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for final conjoint AIRV128 cell: $WAIT_MARKER"
  sleep 60
done
while ! test -f "$REPLICATION_MARKER"; do
  echo "[$(date -Is)] waiting for static Holder replication terminal: $REPLICATION_MARKER"
  sleep 60
done
"$PY" "$ROOT/scripts/audit_holder_static_replication_terminal.py" \
  --run "$REPLICATION_RUN" --original-run "$HOLDER_RUN" \
  --source "$SOURCE" --source-sha256 "$SOURCE_SHA" \
  --output "$REPLICATION_RUN/analysis/terminal_audit.json" >/dev/null
touch "$REPLICATION_RUN/HOLDER_STATIC_REPLICATION_VALIDATED"
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for CUDA context to exit"
  sleep 10
done

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" "$GEOMETRIC32" "$STATIC32" \
  "$GEOMETRIC128" "$STATIC128" "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL32/eval_suite_manifest.json" "$EVAL128/eval_suite_manifest.json" \
  "$BATCH_RUN/summary.json"; do
  test -s "$path" || { echo "missing two-stage Holder input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

if test -z "$EVAL_BATCH"; then
  EVAL_BATCH="$($PY - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json, sys
batch = int(json.load(open(sys.argv[1]))["recommended_inference_batch"])
assert batch in {192, 256, 384, 512, 768}
print(batch)
PY_BATCH
)"
fi

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another two-stage Holder launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_holderpo_two_stage.sh
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_drm_rl.py tests/test_train_drm_rl.py -k 'holder or gspo'
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL32/eval_suite_manifest.json" <<'PY_COHORT'
import json, sys
expected = {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}
train, evaluation = (json.load(open(path)) for path in sys.argv[1:])
assert train["num_aug"] == 0 and train["task_groups"] == expected
assert evaluation["num_aug"] == 32 and evaluation["task_groups"] == expected
PY_COHORT
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
protocol=matched HolderPO positive-power discovery then geometric consolidation
source_checkpoint=$SOURCE
source_sha256=$SOURCE_SHA
source_selection=label-informed high-AIRV32-oracle mechanistic diagnostic
deployable_source_selection=false
training_data=$TRAIN_DATA
evaluation_data_airv32=$EVAL32
evaluation_data_airv128=$EVAL128
query_labels_loaded_by_training=false
dynamic_online_complete_augmentations=true
rollout_batches=50
policy_epochs=4
optimizer_updates=200
holder_p_schedule=two_stage
holder_p_start=2
holder_p_end=0
holder_p_switch_fraction=0.5
discovery_batches=25
consolidation_batches=25
optimizer=adamw
learning_rate=1e-6
prompt_batch_size=8
group_size=4
augmentation_views=2
evaluation_batch_size=$EVAL_BATCH
airv128_gate=(p2>geometric and p32>=geometric) or (oracle>geometric and p2>=static)
EOF

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/cuda_smoke"
  test ! -e "$smoke/rl_run.json" || {
    echo "refusing to overwrite incomplete two-stage smoke" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name holderpo_two_stage_cuda_smoke \
      --steps 2 --policy-epochs 2 \
      --holder-p-start 2 --holder-p-end 0 \
      --holder-p-schedule two_stage --holder-p-switch-fraction 0.5 \
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 2 \
      --checkpoint-interval 2 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$RL_SEED" --wandb-mode disabled --disable-compile
  "$PY" - "$smoke/rl_run.json" "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json, math, sys
m=json.load(open(sys.argv[1])); rows=[json.loads(x) for x in open(sys.argv[2]) if x.strip()]
assert m["holder_p_schedule"] == "two_stage"
assert m["holder_p_start"] == 2.0 and m["holder_p_end"] == 0.0
assert m["holder_p_switch_fraction"] == 0.5
assert len(rows) == 2 and all(math.isfinite(float(r["train/grad_norm"])) for r in rows)
assert float(rows[0]["rl/holder_p"]) == 2.0
assert float(rows[1]["rl/holder_p"]) == 0.0
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi
if ! test -f "$RUN_ROOT/CUDA_SMOKE_CHECKPOINT_CLEANED"; then
  rm -f "$RUN_ROOT/cuda_smoke/step_2"
  touch "$RUN_ROOT/CUDA_SMOKE_CHECKPOINT_CLEANED"
fi

OUT="$RUN_ROOT/arm"
CHECKPOINT="$OUT/step_$RL_STEPS"
if ! test -s "$CHECKPOINT"; then
  test ! -e "$OUT/rl_run.json" || {
    echo "refusing to overwrite incomplete two-stage Holder arm" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$OUT" \
      --run-name "$(basename "$RUN_ROOT")" \
      --steps "$RL_STEPS" --policy-epochs "$POLICY_EPOCHS" \
      --holder-p-start 2 --holder-p-end 0 \
      --holder-p-schedule two_stage --holder-p-switch-fraction 0.5 \
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
      --prompt-batch-size 8 --group-size 4 --augmentation-views 2 \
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

"$PY" - "$OUT/rl_run.json" "$OUT/training_metrics.jsonl" <<'PY_TRAIN'
import json, math, sys
m=json.load(open(sys.argv[1])); rows=[json.loads(x) for x in open(sys.argv[2]) if x.strip()]
assert m["holder_p_schedule"] == "two_stage" and m["holder_p_switch_fraction"] == 0.5
assert m["holder_p_start"] == 2.0 and m["holder_p_end"] == 0.0
assert m["optimizer"] == "adamw" and m["learning_rate"] == 1e-6
assert m["steps"] == 50 and m["policy_epochs"] == 4 and len(rows) == 50
assert sum(float(r["rl/holder_p"]) == 2.0 for r in rows) == 25
assert sum(float(r["rl/holder_p"]) == 0.0 for r in rows) == 25
assert all(math.isfinite(float(r["train/grad_norm"])) for r in rows)
PY_TRAIN

"$PY" scripts/audit_rl_training_activity.py \
  --source "$SOURCE" --checkpoint "$CHECKPOINT" \
  --metadata "$OUT/rl_run.json" --metrics "$OUT/training_metrics.jsonl" \
  --objective holder --expected-checkpoint-step "$RL_STEPS" \
  --expected-total-steps "$RL_STEPS" \
  --expected-optimizer-updates "$OPTIMIZER_UPDATES" \
  --output "$OUT/activity_audit.json" >/dev/null

metrics_valid() {
  local path="$1" expected_checkpoint="$2" views="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$expected_checkpoint" "$views" <<'PY_METRICS'
import json, math, sys
from collections import Counter
from pathlib import Path
path, checkpoint, views=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
x=json.load(open(path)); assert x["step"]==50 and Path(x["checkpoint"])==checkpoint
for group in ("ARC","ARC/arc15_hard100","ARC/arc2_full120"):
 for k in (1,2,5,10,views): assert math.isfinite(float(x["metrics"][f"{group}/pass@{k}"]))
q=json.load(open(path.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==272 and len({r["task_name"] for r in q})==220
assert Counter(r["task_group"] for r in q)=={"arc15_hard100":100,"arc2_full120":172}
PY_METRICS
}

evaluate() {
  local views="$1" data="$EVAL32"
  test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/airv$views"
  local metrics="$out/step_$RL_STEPS/metrics.json"
  if metrics_valid "$metrics" "$CHECKPOINT" "$views" 2>/dev/null; then return; fi
  test ! -e "$metrics" || {
    echo "refusing invalid existing two-stage Holder metrics: $metrics" >&2
    exit 1
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$out" --step "$RL_STEPS" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
      +evaluators.0.save_view_diagnostics=true
  metrics_valid "$metrics" "$CHECKPOINT" "$views"
}

evaluate 32
"$PY" - "$RUN_ROOT" "$GEOMETRIC32" "$STATIC32" <<'PY_GATE'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); treatment_path=root/"evals/airv32/step_50/metrics.json"
paths={"two_stage":treatment_path,"geometric":Path(sys.argv[2]),"static":Path(sys.argv[3])}
rows={}
for name,path in paths.items():
 p=json.load(open(path)); m=p["metrics"]
 diagnostics=json.load(open(path.parent/"evaluators/ARC/candidate_diagnostics.json"))
 rows[name]={"checkpoint":p["checkpoint"],"cell_accuracy":m["all"]["accuracy"],
  "oracle_queries":sum(q.get("correct_rank") is not None for q in diagnostics["queries"])}
 for group,prefix in (("ARC","combined"),("ARC/arc15_hard100","arc15"),("ARC/arc2_full120","arc2")):
  for k in (1,2,5,10,32): rows[name][f"{prefix}_pass@{k}"]=m[f"{group}/pass@{k}"]
t,g,s=rows["two_stage"],rows["geometric"],rows["static"]
gate=((t["combined_pass@2"]>g["combined_pass@2"] and t["combined_pass@32"]>=g["combined_pass@32"]) or
      (t["oracle_queries"]>g["oracle_queries"] and t["combined_pass@2"]>=s["combined_pass@2"]))
summary={"status":"airv32_complete","selection_is_label_informed":True,"deployable":False,
 "rows":rows,"advance_to_airv128":gate,
 "gate":"(p2>geometric and p32>=geometric) or (oracle>geometric and p2>=static)"}
(root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print(json.dumps(summary,indent=2,sort_keys=True))
PY_GATE
touch "$RUN_ROOT/HOLDER_TWO_STAGE_AIRV32_COMPLETE"

if "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1]))["advance_to_airv128"] else 1)' "$RUN_ROOT/summary.json"; then
  evaluate 128
  "$PY" - "$RUN_ROOT" "$GEOMETRIC128" "$STATIC128" <<'PY_128'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); paths={"two_stage":root/"evals/airv128/step_50/metrics.json",
 "geometric":Path(sys.argv[2]),"static":Path(sys.argv[3])}; rows={}
for name,path in paths.items():
 p=json.load(open(path)); m=p["metrics"]; row={"checkpoint":p["checkpoint"],
  "cell_accuracy":m["all"]["accuracy"],"shape_accuracy":m["all"]["shape_accuracy"]}
 for group,prefix in (("ARC","combined"),("ARC/arc15_hard100","arc15"),("ARC/arc2_full120","arc2")):
  for k in (1,2,5,10,128): row[f"{prefix}_pass@{k}"]=m[f"{group}/pass@{k}"]
 rows[name]=row
(root/"airv128_summary.json").write_text(json.dumps({"status":"complete","rows":rows},indent=2,sort_keys=True)+"\n")
PY_128
  touch "$RUN_ROOT/HOLDER_TWO_STAGE_AIRV128_COMPLETE"
fi

touch "$RUN_ROOT/HOLDER_TWO_STAGE_TERMINAL"
echo "[$(date -Is)] two-stage HolderPO terminal"
