#!/usr/bin/env bash
set -euo pipefail

# Matched multi-epoch cell-HolderPO screen.  The p=0 arm is the exact
# geometric-mean GSPO control.  Static p=2 and linear p=2->-2 change only the
# aggregation of selected-cell importance ratios inside the same replay.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_holderpo_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
SPATIAL_RUN="${DRM_SPATIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_spatial_frontier_screen_20260810}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$SPATIAL_RUN/SPATIAL_FRONTIER_SCREEN_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_source_high_oracle_holderpo_rl_20260810}"
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
SOURCE_DIAGNOSTICS="$CONJOINT_RUN/evals/post_ttt/source/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEPS=50
POLICY_EPOCHS=4
OPTIMIZER_UPDATES=$((RL_STEPS * POLICY_EPOCHS))
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for its CUDA context to exit"
  sleep 10
done

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" "$SOURCE_DIAGNOSTICS" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json" "$BATCH_RUN/summary.json"; do
  test -s "$path" || { echo "missing HolderPO input: $path" >&2; exit 1; }
done
if test -z "$EVAL_BATCH"; then
  EVAL_BATCH="$($PY - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json, sys
batch = int(json.load(open(sys.argv[1]))["recommended_inference_batch"])
assert batch in {192, 256, 384, 512, 768}, batch
print(batch)
PY_BATCH
)"
fi

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/analysis" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another HolderPO launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_audit_rl_training_activity.py \
    tests/test_drm_rl.py tests/test_train_drm_rl.py -k 'holder or gspo'
  "$PY" -m pytest -q tests/test_audit_ttt_eval_lineage.py
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_rl_training_activity.py scripts/audit_ttt_eval_lineage.py
  bash -n scripts/run_gh200_w2048_holderpo_rl.sh
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$CONJOINT_RUN/ttt/source/finetune_report.json" \
    --eval-data-root "$EVAL32" \
    --output "$RUN_ROOT/ttt_eval_lineage_audit.json"
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL32/eval_suite_manifest.json" "$SOURCE_DIAGNOSTICS" \
    "$RUN_ROOT/preflight.json" <<'PY_PREFLIGHT'
import json, sys
from collections import Counter
from pathlib import Path

train, evaluation, diagnostics, output = map(Path, sys.argv[1:])
train_manifest = json.loads(train.read_text())
eval_manifest = json.loads(evaluation.read_text())
expected = {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}
assert train_manifest["num_aug"] == 0
assert train_manifest["task_groups"] == expected
assert eval_manifest["num_aug"] == 32
assert eval_manifest["task_groups"] == expected
queries = json.loads(diagnostics.read_text())["queries"]
assert len(queries) == 272
assert Counter(row["task_group"] for row in queries) == {
    "arc15_hard100": 100,
    "arc2_full120": 172,
}
oracle = sum(row.get("correct_rank") is not None for row in queries)
assert oracle == 48, oracle
payload = {
    "status": "pass",
    "paper": "https://arxiv.org/abs/2605.12058",
    "source_selection": "label-informed high-AIRV32-oracle diagnostic",
    "source_oracle_queries": oracle,
    "deployable_source_selection": False,
    "training_rows": 758,
    "evaluation_queries": 272,
    "dynamic_online_complete_augmentation": True,
    "arms": {
        "geometric_p0": [0.0, 0.0],
        "static_p2": [2.0, 2.0],
        "linear_p2_m2": [2.0, -2.0],
    },
    "rollout_batches": 50,
    "policy_epochs": 4,
    "optimizer_updates": 200,
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_PREFLIGHT
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/cuda_smoke"
  test ! -e "$smoke/rl_run.json" || {
    echo "refusing to overwrite incomplete HolderPO CUDA smoke" >&2
    exit 1
  }
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name holderpo_two_view_cuda_smoke \
      --steps 1 --policy-epochs 2 --holder-p-start 2 --holder-p-end -2 \
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 2 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$RL_SEED" --wandb-mode disabled --disable-compile
  "$PY" - "$smoke/rl_run.json" "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,math,sys
metadata=json.load(open(sys.argv[1]))
rows=[json.loads(line) for line in open(sys.argv[2]) if line.strip()]
assert metadata['exact_reward_mode']=='decoded'
assert metadata['holder_p_start']==2.0 and metadata['holder_p_end']==-2.0
assert metadata['augmentation_views']==2 and metadata['policy_epochs']==2
assert len(rows)==1 and rows[0]['step']==1
assert math.isfinite(float(rows[0]['train/grad_norm']))
assert float(rows[0]['train/steps_per_second'])>0
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

validate_arm() {
  local arm="$1" p_start="$2" p_end="$3"
  local out="$RUN_ROOT/arms/$arm"
  local checkpoint="$out/step_$RL_STEPS"
  test -s "$checkpoint" && test -s "$out/rl_run.json" \
    && test -s "$out/training_metrics.jsonl" || return 1
  "$PY" - "$out/rl_run.json" "$p_start" "$p_end" <<'PY_METADATA'
import json, sys
m=json.load(open(sys.argv[1])); start=float(sys.argv[2]); end=float(sys.argv[3])
assert m["token_objective"] == "reinforce"
assert m["exact_reward_mode"] == "decoded"
assert m["exact_reward_semantics"] == (
 "evaluator_maximum_color_rectangle_at_augmented_output_origin"
)
assert int(m["steps"]) == 50 and int(m["policy_epochs"]) == 4
assert float(m["holder_p_start"]) == start
assert float(m["holder_p_end"]) == end
assert m["optimizer"] == "adamw" and float(m["learning_rate"]) == 1e-6
assert int(m["group_size"]) == 4 and int(m["augmentation_views"]) == 2
assert float(m["sft_coef"]) == 0.25 and float(m["entropy_coef"]) == 0.001
PY_METADATA
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective holder --expected-checkpoint-step "$RL_STEPS" \
    --expected-total-steps "$RL_STEPS" \
    --expected-optimizer-updates "$OPTIMIZER_UPDATES" \
    --output "$out/activity_audit.json" >/dev/null
}

train_arm() {
  local arm="$1" p_start="$2" p_end="$3"
  local out="$RUN_ROOT/arms/$arm"
  if validate_arm "$arm" "$p_start" "$p_end" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete HolderPO arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete HolderPO arm: $out" >&2
    exit 1
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEPS" --policy-epochs "$POLICY_EPOCHS" \
      --holder-p-start "$p_start" --holder-p-end "$p_end" \
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
      --prompt-batch-size 8 --group-size 4 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval "$RL_STEPS" --checkpoint-keep 1 \
      --max-grad-norm 1 --seed "$RL_SEED" --wandb-project ARC-2026-DRM-RL \
      --wandb-mode online --disable-compile
  validate_arm "$arm" "$p_start" "$p_end"
}

metrics_valid() {
  local path="$1" checkpoint="$2" views="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$views" <<'PY_METRICS'
import json, math, sys
from collections import Counter
from pathlib import Path
path=Path(sys.argv[1]); payload=json.loads(path.read_text()); views=int(sys.argv[3])
assert payload["checkpoint"] == sys.argv[2] and int(payload["step"]) == 50
metrics=payload["metrics"]
for group in ("arc15_hard100", "arc2_full120"):
    for k in (1, 2, 5, 10, views):
        assert math.isfinite(float(metrics[f"ARC/{group}/pass@{k}"]))
queries=json.loads((path.parent/"evaluators/ARC/candidate_diagnostics.json").read_text())["queries"]
assert len(queries) == 272
assert Counter(row["task_group"] for row in queries) == {
    "arc15_hard100": 100, "arc2_full120": 172,
}
PY_METRICS
}

evaluate_arm() {
  local arm="$1" views="$2"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEPS"
  local data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/$arm/airv$views"
  local metrics="$out/step_$RL_STEPS/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$views" 2>/dev/null; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEPS" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
      +evaluators.0.save_view_diagnostics=true
  metrics_valid "$metrics" "$checkpoint" "$views"
}

train_arm geometric_p0 0 0
train_arm static_p2 2 2
train_arm linear_p2_m2 2 -2
"$PY" scripts/analyze_apmpo_holder_trace.py \
  --run-root "$RUN_ROOT" --expected-steps "$RL_STEPS" \
  --output "$RUN_ROOT/apmpo_trace_diagnostic.json"
"$PY" - "$RUN_ROOT/apmpo_trace_diagnostic.json" <<'PY_APMPO'
import json, sys
payload=json.load(open(sys.argv[1]))
assert payload['diagnostic_only'] is True
assert payload['optimizer_updates']==0
assert payload['reward_source']=='decoded_exact_binary_batch_mean'
assert set(payload['arms'])=={'geometric_p0','static_p2','linear_p2_m2'}
assert all(row['complete'] and row['rows']==50 for row in payload['arms'].values())
PY_APMPO
for arm in geometric_p0 static_p2 linear_p2_m2; do evaluate_arm "$arm" 32; done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for arm in ("geometric_p0", "static_p2", "linear_p2_m2"):
    path=root/f"evals/{arm}/airv32/step_50/metrics.json"
    payload=json.loads(path.read_text()); m=payload["metrics"]
    diagnostics=json.loads((path.parent/"evaluators/ARC/candidate_diagnostics.json").read_text())
    row={"arm":arm,"checkpoint":payload["checkpoint"]}
    for group in ("ARC", "ARC/arc15_hard100", "ARC/arc2_full120"):
        prefix={"ARC":"combined","ARC/arc15_hard100":"arc15_hard100","ARC/arc2_full120":"arc2_full120"}[group]
        for k in (1,2,5,10,32): row[f"{prefix}_pass@{k}"]=m[f"{group}/pass@{k}"]
    row["cell_accuracy"]=m["all"]["accuracy"]
    row["oracle_queries"]=sum(q.get("correct_rank") is not None for q in diagnostics["queries"])
    rows.append(row)
control=rows[0]
winner=max(rows[1:],key=lambda r:(r["combined_pass@2"],r["arc2_full120_pass@2"],r["combined_pass@32"],r["oracle_queries"],r["cell_accuracy"]))
gate=(winner["combined_pass@2"]>control["combined_pass@2"] or winner["arc2_full120_pass@2"]>control["arc2_full120_pass@2"] or winner["arc2_full120_pass@32"]>control["arc2_full120_pass@32"] or winner["oracle_queries"]>control["oracle_queries"])
summary={"schema_version":1,"status":"airv32_complete","selection_is_label_informed":True,"deployable":False,"rows":rows,"control":control,"treatment_winner":winner,"advance_winner_to_airv128":gate}
(root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SUMMARY

if "$PY" - "$RUN_ROOT/summary.json" <<'PY_GATE'
import json,sys
raise SystemExit(0 if json.load(open(sys.argv[1]))["advance_winner_to_airv128"] else 1)
PY_GATE
then
  WINNER="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["treatment_winner"]["arm"])' "$RUN_ROOT/summary.json")"
  # Compare the selected treatment to a matched AIRV-128 geometric control.
  evaluate_arm geometric_p0 128
  evaluate_arm "$WINNER" 128
  "$PY" - "$RUN_ROOT" "$WINNER" <<'PY_AIRV128_SUMMARY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
winner = sys.argv[2]
rows = []
for arm in ("geometric_p0", winner):
    path = root / f"evals/{arm}/airv128/step_50/metrics.json"
    payload = json.loads(path.read_text())
    metrics = payload["metrics"]
    row = {"arm": arm, "checkpoint": payload["checkpoint"]}
    for group, prefix in (
        ("ARC", "combined"),
        ("ARC/arc15_hard100", "arc15_hard100"),
        ("ARC/arc2_full120", "arc2_full120"),
    ):
        for k in (1, 2, 5, 10, 128):
            row[f"{prefix}_pass@{k}"] = metrics[f"{group}/pass@{k}"]
    row["cell_accuracy"] = metrics["all"]["accuracy"]
    rows.append(row)
control, treatment = rows
summary = {
    "schema_version": 1,
    "status": "matched_airv128_complete",
    "selection_is_label_informed": True,
    "deployable": False,
    "control": control,
    "treatment": treatment,
    "treatment_minus_control": {
        key: treatment[key] - control[key]
        for key in control
        if key not in {"arm", "checkpoint"}
    },
}
(root / "airv128_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY_AIRV128_SUMMARY
fi

touch "$RUN_ROOT/HOLDERPO_COMPLETE" "$RUN_ROOT/HOLDERPO_MATCHED_AIRV128_COMPLETE"
echo "[$(date -Is)] HolderPO screen complete"
