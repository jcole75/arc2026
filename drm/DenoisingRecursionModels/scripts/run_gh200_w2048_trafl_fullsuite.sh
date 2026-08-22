#!/usr/bin/env bash
set -Eeuo pipefail

# Full-suite causal comparison of ordinary generalized REINFORCE against
# reference-anchored TraFL.  AIRV-16 is a cheap screen; AIRV-32 and AIRV-128
# are gated confirmations on the corrected nested augmentation ladder.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_mosc_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_mosc_fullsuite_20260811/MOSC_FORMAL_TERMINAL}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_trafl_fullsuite_20260811}"
SOURCE="$CONJOINT/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT/ttt/source/all_config.yaml"
SOURCE_SHA="6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL16="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug16_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug128_seed20260808"
NESTED_AUDIT="$BASE/data/arc15_hard100_arc2_full120_nestedv1_prefix_audit.json"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEPS=125
RL_SEED=820231
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MEMORY_CAP_GIB="${DRM_MEMORY_CAP_GIB:-86}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for completed MOSC formal experiment"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] MOSC complete; waiting for CUDA context to exit"
  sleep 10
done

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL16/eval_suite_manifest.json" \
  "$EVAL32/eval_suite_manifest.json" "$EVAL128/eval_suite_manifest.json" \
  "$NESTED_AUDIT"; do
  test -s "$path" || { echo "missing TraFL full-suite input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another TraFL full-suite launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export WANDB_DIR="$RUN/wandb"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_trafl_fullsuite.sh
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py \
    scripts/audit_rl_training_activity.py scripts/select_airv_screen_frontier.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_audit_rl_training_activity.py \
    tests/test_select_airv_screen_frontier.py \
    tests/test_w2048_trafl_fullsuite_launcher.py \
    -k 'trafl or trajectory_flow or activity_audit or airv8_frontier'
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL16/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
    "$EVAL128/eval_suite_manifest.json" "$NESTED_AUDIT" \
    "$RUN/preflight.json" <<'PY_PREFLIGHT'
import json, sys
from pathlib import Path

train, *evaluation, audit_path, output = map(Path, sys.argv[1:])
train_manifest = json.load(open(train))
assert train_manifest["num_aug"] == 0 and train_manifest["seed"] == 20260808
expected = {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}
assert train_manifest["task_groups"] == expected
for path, budget in zip(evaluation, (16, 32, 128)):
    manifest = json.load(open(path))
    assert manifest["num_aug"] == budget and manifest["seed"] == 20260808
    assert manifest["augmentation_rng_mode"] == "per_puzzle_v1"
    assert manifest["task_groups"] == expected
audit = json.load(open(audit_path))
for budget in (16, 32):
    assert audit[str(budget)]["nested_prefix_groups"] == 220
payload = {
    "status": "pass",
    "paper": "https://arxiv.org/abs/2605.13935",
    "hypothesis": "trajectory balancing preserves correct-candidate coverage",
    "source_sha256": "6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca",
    "source_selection_is_label_informed": True,
    "training_uses_query_labels": False,
    "screening_uses_query_labels": True,
    "tasks": 220,
    "queries": 272,
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_PREFLIGHT
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

common_args=(
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE"
  --data-path "$TRAIN_DATA" --steps "$RL_STEPS" --policy-epochs 1
  --group-size 4 --augmentation-views 2 --augmentation-view-mode full
  --generalization-minimum-weight 0.5
  --generalization-consistency-weight 0.25
  --generalization-advantage-coef 1 --local-advantage-coef 1
  --exact-reward-mode decoded --optimizer adamw --learning-rate 1e-6
  --sft-coef 0.25 --position-coef 0 --entropy-coef 0
  --token-temperature 0.9 --position-temperature 0.5
  --gradient-boundaries 4 --checkpoint-interval 25 --checkpoint-keep 5
  --max-grad-norm 1 --seed "$RL_SEED" --disable-compile
)

if ! test -f "$RUN/BATCH_SCREEN_COMPLETE"; then
  mkdir -p "$RUN/batch_screen"
  for batch in 2 4 8; do
    out="$RUN/batch_screen/batch$batch"
    test ! -e "$out/rl_run.json" || { echo "incomplete TraFL batch screen" >&2; exit 1; }
    mkdir -p "$out"
    if env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$out" --steps 1 \
        --run-name "w2048_trafl_batch${batch}_screen" \
        --prompt-batch-size "$batch" --group-size 4 --augmentation-views 2 \
        --augmentation-view-mode full --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 \
        --generalization-advantage-coef 1 --local-advantage-coef 1 \
        --exact-reward-mode decoded --token-objective trafl --trafl-beta 1 \
        --trafl-hidden-size 256 --trafl-head-learning-rate 3e-4 \
        --trafl-mask-samples 4 --optimizer adamw --learning-rate 1e-6 \
        --sft-coef 0.25 --position-coef 0 --entropy-coef 0 \
        --token-temperature 0.9 --position-temperature 0.5 \
        --gradient-boundaries 4 --checkpoint-interval 1 --checkpoint-keep 1 \
        --max-grad-norm 1 --seed "$RL_SEED" --wandb-mode disabled \
        --disable-compile; then
      "$PY" - "$batch" "$out/training_metrics.jsonl" \
        "$out/screen.json" <<'PY_BATCH'
import json, math, sys
from pathlib import Path
b = int(sys.argv[1]); rows = [json.loads(x) for x in open(sys.argv[2]) if x.strip()]
assert len(rows) == 1; r = rows[0]
x = {"status":"pass", "prompt_batch":b,
     "steps_per_second":float(r["train/steps_per_second"]),
     "peak_reserved_gib":float(r["train/max_cuda_memory_reserved_gib"]),
     "trafl_active_fraction":float(r["rl/trafl_active_fraction"]),
     "grad_norm":float(r["train/grad_norm"])}
assert all(math.isfinite(v) for v in x.values() if isinstance(v, float))
assert x["steps_per_second"] > 0 and x["trafl_active_fraction"] > 0 and x["grad_norm"] > 0
Path(sys.argv[3]).write_text(json.dumps(x, indent=2, sort_keys=True) + "\n")
PY_BATCH
    else
      printf '{"status":"failed","prompt_batch":%s}\n' "$batch" > "$out/screen.json"
    fi
  done
  "$PY" - "$RUN/batch_screen" "$MEMORY_CAP_GIB" \
    "$RUN/batch_selection.json" <<'PY_SELECT_BATCH'
import json, sys
from pathlib import Path
root, cap, output = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
rows = [json.load(open(root / f"batch{b}/screen.json")) for b in (2,4,8)]
eligible = [r for r in rows if r["status"] == "pass" and r["peak_reserved_gib"] <= cap]
assert eligible, "no TraFL batch satisfies the GH200 memory cap"
best = max(eligible, key=lambda r:(r["steps_per_second"], r["prompt_batch"]))
output.write_text(json.dumps({"rows":rows,"memory_cap_gib":cap,
    "selected_prompt_batch":best["prompt_batch"]}, indent=2, sort_keys=True) + "\n")
PY_SELECT_BATCH
  touch "$RUN/BATCH_SCREEN_COMPLETE"
fi
PROMPT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_prompt_batch"])' "$RUN/batch_selection.json")"

train_arm() {
  local arm="$1" objective="$2"
  local out="$RUN/arms/$arm"
  if ! test -s "$out/step_$RL_STEPS"; then
    test ! -e "$out/rl_run.json" || { echo "incomplete TraFL formal arm: $arm" >&2; exit 1; }
    mkdir -p "$out"
    extra=(--token-objective "$objective")
    if test "$objective" = trafl; then
      extra+=(--trafl-beta 1 --trafl-hidden-size 256 \
        --trafl-head-learning-rate 3e-4 --trafl-mask-samples 4)
    fi
    env DISABLE_COMPILE=1 WANDB_MODE=online \
      "$PY" -u train_drm_rl.py "${common_args[@]}" \
        --output-dir "$out" --run-name "w2048_${arm}_fullsuite_125" \
        --prompt-batch-size "$PROMPT_BATCH" "${extra[@]}" \
        --wandb-project ARC-2026-DRM-RL --wandb-mode online
  fi
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$out/step_$RL_STEPS" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective "$objective" --expected-checkpoint-step "$RL_STEPS" \
    --expected-total-steps "$RL_STEPS" --expected-optimizer-updates "$RL_STEPS" \
    --output "$out/activity_audit.json" >/dev/null
}

train_arm reinforce reinforce
train_arm trafl trafl
touch "$RUN/TRAFL_TRAINING_COMPLETE"

evaluate_one() {
  local arm="$1" step="$2" views="$3" checkpoint data out metrics
  data="$EVAL16"; test "$views" = 32 && data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  if test "$arm" = control; then checkpoint="$SOURCE"; else checkpoint="$RUN/arms/$arm/step_$step"; fi
  out="$RUN/evals/$arm/airv$views"; metrics="$out/step_$step/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
        "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
        +evaluators.0.save_view_diagnostics=true
  fi
  "$PY" - "$metrics" "$views" <<'PY_EVAL'
import json, math, sys
from collections import Counter
from pathlib import Path
p, views = Path(sys.argv[1]), int(sys.argv[2]); x=json.load(open(p)); m=x["metrics"]
for prefix in ("ARC","ARC/arc15_hard100","ARC/arc2_full120"):
    for k in (1,2,5,10,views): assert math.isfinite(float(m[f"{prefix}/pass@{k}"]))
q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==272 and Counter(x["task_group"] for x in q)=={"arc15_hard100":100,"arc2_full120":172}
PY_EVAL
}

evaluate_one control 6250 16
for arm in reinforce trafl; do for step in 25 125; do evaluate_one "$arm" "$step" 16; done; done

"$PY" - "$RUN" <<'PY_GATE16'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
def row(arm,step,budget):
 p=root/f"evals/{arm}/airv{budget}/step_{step}/metrics.json"; m=json.load(open(p))["metrics"]
 return {"arm":arm,"step":step,"metrics_path":str(p),**{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,10,budget)}}
control=row("control",6250,16)
families={a:[row(a,s,16) for s in (25,125)] for a in ("reinforce","trafl")}
best={a:max(rows,key=lambda r:(r["pass@2"],r["pass@1"],r["pass@5"],r["pass@16"])) for a,rows in families.items()}
t=best["trafl"]; baselines=[control,best["reinforce"]]
bp2=max(r["pass@2"] for r in baselines); bdeep=max(r["pass@16"] for r in baselines)
advance=(t["pass@2"]>bp2 or t["pass@16"]>bdeep) and t["pass@2"]>=bp2-0.01 and t["pass@16"]>=bdeep-0.01
out={"selection_uses_query_labels":True,"epsilon":0.01,"control":control,
     "rows":[r for rows in families.values() for r in rows],"best":best,
     "advance_to_airv32":advance}
(root/"airv16_gate.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
PY_GATE16

ADVANCE32="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["advance_to_airv32"]))' "$RUN/airv16_gate.json")"
if test "$ADVANCE32" = 1; then
  REINFORCE_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"]["reinforce"]["step"])' "$RUN/airv16_gate.json")"
  TRAFL_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"]["trafl"]["step"])' "$RUN/airv16_gate.json")"
  evaluate_one control 6250 32
  evaluate_one reinforce "$REINFORCE_STEP" 32
  evaluate_one trafl "$TRAFL_STEP" 32
  "$PY" - "$RUN" "$REINFORCE_STEP" "$TRAFL_STEP" <<'PY_GATE32'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rs,ts=map(int,sys.argv[2:])
def row(a,s):
 p=root/f"evals/{a}/airv32/step_{s}/metrics.json";m=json.load(open(p))["metrics"]
 return {"arm":a,"step":s,**{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,10,32)}}
rows=[row("control",6250),row("reinforce",rs),row("trafl",ts)];t=rows[-1];b=rows[:-1]
bp2=max(r["pass@2"] for r in b);bd=max(r["pass@32"] for r in b)
advance=(t["pass@2"]>bp2 or t["pass@32"]>bd) and t["pass@2"]>=bp2-0.01 and t["pass@32"]>=bd-0.01
(root/"airv32_gate.json").write_text(json.dumps({"selection_uses_query_labels":True,
 "epsilon":0.01,"rows":rows,"advance_to_airv128":advance},indent=2,sort_keys=True)+"\n")
PY_GATE32
  ADVANCE128="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["advance_to_airv128"]))' "$RUN/airv32_gate.json")"
  if test "$ADVANCE128" = 1; then
    evaluate_one control 6250 128
    evaluate_one reinforce "$REINFORCE_STEP" 128
    evaluate_one trafl "$TRAFL_STEP" 128
  fi
fi

"$PY" - "$RUN" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); gate16=json.load(open(root/"airv16_gate.json")); gate32=None
if (root/"airv32_gate.json").exists(): gate32=json.load(open(root/"airv32_gate.json"))
summary={"schema_version":1,"status":"complete","paper":"https://arxiv.org/abs/2605.13935",
 "protocol":"matched full-suite REINFORCE versus TraFL with nested AIRV screening",
 "airv16_gate":gate16,"airv32_gate":gate32,
 "airv128_completed":bool(list((root/"evals/trafl/airv128").glob("step_*/metrics.json"))) if (root/"evals/trafl/airv128").exists() else False}
(root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
PY_SUMMARY
touch "$RUN/TRAFL_FULLSUITE_TERMINAL"
echo "[$(date -Is)] TraFL full-suite protocol complete"
