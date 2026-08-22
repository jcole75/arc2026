#!/usr/bin/env bash
set -Eeuo pipefail

# Matched support-only masked-subproblem RL experiment.  This launcher is not
# the CUDA smoke: it may start only after the three-arm smoke passes.  It then
# selects a safe prompt batch on the actual GH200, trains revealed, mixed
# answer-free/answer-guided, and zero-reveal arms from the same source with
# common seeds, and uses corrected nested AIRV-16/32/128 suites as a
# preregistered all-arm screening funnel.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_mosc_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
SMOKE_RUN="${DRM_SMOKE_RUN:-$BASE/runs/drm_w2048_mosc_cuda_smoke_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$SMOKE_RUN/MOSC_CUDA_SMOKE_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_mosc_fullsuite_20260811}"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/all_config.yaml"
SOURCE="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/step_6250"
SOURCE_SHA="9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL16="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug16_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug128_seed20260808"
NESTED_AUDIT="$BASE/data/arc15_hard100_arc2_full120_nestedv1_prefix_audit.json"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEPS=125
RL_SEED=820191
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MEMORY_CAP_GIB="${DRM_MEMORY_CAP_GIB:-86}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for passed MOSC CUDA smoke: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] MOSC smoke complete; waiting for CUDA context to exit"
  sleep 10
done

for path in "$PY" "$SOURCE_CONFIG" "$SOURCE" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL16/eval_suite_manifest.json" \
  "$EVAL32/eval_suite_manifest.json" "$EVAL128/eval_suite_manifest.json" \
  "$NESTED_AUDIT" "$SMOKE_RUN/summary.json"; do
  test -s "$path" || { echo "missing MOSC formal input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN_ROOT" "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another MOSC formal launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
export WANDB_DIR="$RUN_ROOT/wandb"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_mosc_fullsuite.sh
  "$PY" -m py_compile models/mosc_curriculum.py models/drm_rl.py \
    train_drm_rl.py scripts/audit_rl_training_activity.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_mosc_curriculum.py tests/test_drm_rl.py \
    tests/test_train_drm_rl.py tests/test_audit_rl_training_activity.py \
    tests/test_w2048_mosc_launcher.py tests/test_w2048_mosc_fullsuite_launcher.py \
    -k 'mosc or masked_selected_action or training_activity'
  "$PY" - "$SMOKE_RUN/summary.json" "$RUN_ROOT/preflight.json" <<'PY_PREFLIGHT'
import json, sys
from pathlib import Path

smoke = json.load(open(sys.argv[1]))
assert smoke["status"] == "pass" and set(smoke["arms"]) == {
    "reveal", "mixed", "zero_reveal"
}
for row in smoke["arms"].values():
    assert row["steps_per_second"] > 0
    assert row["peak_allocated_gib"] < 86
    assert row["mean_active_group_fraction"] > 0
payload = {
    "status": "pass",
    "source_sha256": "9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9",
    "support_rows": 758,
    "tasks": 220,
    "queries_used_for_training": 0,
    "steps": 125,
    "curriculum": ["cell", "patch", "row", "column", "full"],
    "final_clean_full_fraction": 0.2,
    "formal_arms": ["reveal", "mixed", "zero_reveal"],
}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_PREFLIGHT
  "$PY" - "$EVAL16/eval_suite_manifest.json" \
    "$EVAL32/eval_suite_manifest.json" \
    "$EVAL128/eval_suite_manifest.json" "$NESTED_AUDIT" <<'PY_AIRV_PREFIX'
import json, sys

small, medium, large = (json.load(open(path)) for path in sys.argv[1:4])
for manifest, budget in ((small, 16), (medium, 32), (large, 128)):
    assert manifest["num_aug"] == budget
    assert manifest["seed"] == 20260808
    assert manifest["augmentation_rng_mode"] == "per_puzzle_v1"
    assert manifest["task_groups"]["arc15_hard100"]["tasks"] == 100
    assert manifest["task_groups"]["arc2_full120"]["tasks"] == 120
audit = json.load(open(sys.argv[4]))
for budget in (16, 32):
    assert audit[str(budget)]["nested_prefix_groups"] == 220
PY_AIRV_PREFIX
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

common_train_args=(
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE"
  --data-path "$TRAIN_DATA" --steps "$RL_STEPS" --policy-epochs 1
  --group-size 4 --augmentation-views 2 --augmentation-view-mode full
  --generalization-minimum-weight 0.5
  --generalization-consistency-weight 0.25
  --generalization-advantage-coef 1 --local-advantage-coef 1
  --mosc --mosc-patch-cells 4 --mosc-cell-reward-weight 0.5
  --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25
  --position-coef 0 --entropy-coef 0.001 --token-temperature 0.9
  --position-temperature 0.5 --gradient-boundaries 4
  --checkpoint-interval "$RL_STEPS" --checkpoint-keep 1 --max-grad-norm 1
  --seed "$RL_SEED" --disable-compile
)

if ! test -f "$RUN_ROOT/BATCH_SCREEN_COMPLETE"; then
  mkdir -p "$RUN_ROOT/batch_screen"
  for batch in 2 4 8; do
    out="$RUN_ROOT/batch_screen/batch$batch"
    test ! -e "$out/rl_run.json" || {
      echo "refusing to overwrite incomplete MOSC batch screen: $out" >&2
      exit 1
    }
    mkdir -p "$out"
    # The one-update endpoint is deliberately the full zero-hint stage.  The
    # predecessor smoke already exercises the four partial-context stages.
    if env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$out" \
        --run-name "w2048_mosc_batch${batch}_screen" \
        --steps 1 --prompt-batch-size "$batch" --group-size 4 \
        --augmentation-views 2 --augmentation-view-mode full \
        --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 \
        --generalization-advantage-coef 1 --local-advantage-coef 1 \
        --mosc --mosc-reveal-context --mosc-mixed-context \
        --mosc-patch-cells 4 --mosc-cell-reward-weight 0.5 \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 0 --entropy-coef 0.001 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 4 \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --wandb-mode disabled --disable-compile; then
      "$PY" - "$batch" "$out/training_metrics.jsonl" \
        "$out/screen_summary.json" <<'PY_BATCH'
import json, math, sys
from pathlib import Path

batch = int(sys.argv[1])
rows = [json.loads(line) for line in open(sys.argv[2]) if line.strip()]
assert len(rows) == 1
row = rows[0]
payload = {
    "status": "pass",
    "prompt_batch": batch,
    "steps_per_second": float(row["train/steps_per_second"]),
    "peak_allocated_gib": float(row["train/max_cuda_memory_allocated_gib"]),
    "peak_reserved_gib": float(row["train/max_cuda_memory_reserved_gib"]),
    "active_group_fraction": float(row["rl/active_group_fraction"]),
    "grad_norm": float(row["train/grad_norm"]),
}
assert all(math.isfinite(v) for k, v in payload.items() if isinstance(v, float))
assert payload["steps_per_second"] > 0 and payload["active_group_fraction"] > 0
Path(sys.argv[3]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_BATCH
    else
      printf '{"status":"failed","prompt_batch":%s}\n' "$batch" \
        >"$out/screen_summary.json"
    fi
  done
  "$PY" - "$RUN_ROOT/batch_screen" "$MEMORY_CAP_GIB" \
    "$RUN_ROOT/batch_selection.json" <<'PY_SELECT'
import json, sys
from pathlib import Path

root, cap, output = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
rows = [json.load(open(root / f"batch{b}/screen_summary.json")) for b in (2, 4, 8)]
eligible = [r for r in rows if r["status"] == "pass" and r["peak_reserved_gib"] <= cap]
assert eligible, "no MOSC prompt batch passed the GH200 memory cap"
best = max(eligible, key=lambda r: (r["steps_per_second"], r["prompt_batch"]))
output.write_text(json.dumps({"memory_cap_gib": cap, "rows": rows,
                              "selected_prompt_batch": best["prompt_batch"]},
                             indent=2, sort_keys=True) + "\n")
PY_SELECT
  touch "$RUN_ROOT/BATCH_SCREEN_COMPLETE"
fi
PROMPT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_prompt_batch"])' "$RUN_ROOT/batch_selection.json")"

run_arm() {
  local arm="$1"; shift
  local flags=("$@")
  local out="$RUN_ROOT/arms/$arm" checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEPS"
  if ! test -s "$checkpoint"; then
    test ! -e "$out/rl_run.json" || {
      echo "refusing incomplete MOSC formal arm: $out" >&2; exit 1;
    }
    mkdir -p "$out"
    env DISABLE_COMPILE=1 WANDB_MODE=online \
      "$PY" -u train_drm_rl.py "${common_train_args[@]}" \
        --output-dir "$out" --run-name "w2048_mosc_${arm}_125" \
        --prompt-batch-size "$PROMPT_BATCH" "${flags[@]}" \
        --wandb-project ARC-2026-DRM-RL --wandb-mode online
  fi
  "$PY" - "$arm" "$PROMPT_BATCH" "$out/rl_run.json" \
    "$out/training_metrics.jsonl" <<'PY_ARM_AUDIT'
import collections, json, sys

arm, prompt_batch = sys.argv[1], int(sys.argv[2])
metadata = json.load(open(sys.argv[3]))
rows = [json.loads(line) for line in open(sys.argv[4]) if line.strip()]
assert metadata["mosc"] is True and metadata["steps"] == 125
assert metadata["policy_epochs"] == 1 and metadata["position_coef"] == 0
assert metadata["prompt_batch_size"] == prompt_batch
assert metadata["group_size"] == 4 and metadata["augmentation_views"] == 2
assert metadata["seed"] == 820191 and len(rows) == 125
expected_reveal = arm != "zero_reveal"
expected_mixed = arm == "mixed"
assert metadata["mosc_reveal_context"] is expected_reveal
assert metadata["mosc_mixed_context"] is expected_mixed
stages = [int(row["rl/mosc_region_stage"]) for row in rows]
assert collections.Counter(stages) == {0: 25, 1: 25, 2: 25, 3: 25, 4: 25}
assert stages[-1] == 4
assert all(float(row["rl/mosc_enabled"]) == 1 for row in rows)
assert all(float(row["rl/active_group_fraction"]) > 0 for row in rows)
PY_ARM_AUDIT
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective reinforce --expected-checkpoint-step "$RL_STEPS" \
    --expected-total-steps "$RL_STEPS" --expected-optimizer-updates "$RL_STEPS" \
    --output "$out/activity_audit.json" >/dev/null
}

run_arm reveal --mosc-reveal-context
run_arm mixed --mosc-reveal-context --mosc-mixed-context
run_arm zero_reveal --no-mosc-reveal-context
touch "$RUN_ROOT/MOSC_TRAINING_COMPLETE"

evaluate_arm() {
  local arm="$1" views="$2" data="$EVAL16"
  test "$views" = 32 && data="$EVAL32"
  test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/$arm/airv$views"
  local metrics="$out/step_$RL_STEPS/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$RUN_ROOT/arms/$arm/step_$RL_STEPS" \
        --output-dir "$out" --step "$RL_STEPS" \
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

path, views = Path(sys.argv[1]), int(sys.argv[2])
payload = json.loads(path.read_text())
assert payload["step"] == 125
metrics = payload["metrics"]
for group in ("ARC", "ARC/arc15_hard100", "ARC/arc2_full120"):
    for k in (1, 2, 5, 10, views):
        assert math.isfinite(float(metrics[f"{group}/pass@{k}"]))
queries = json.loads((path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text())["queries"]
assert len(queries) == 272
assert Counter(q["task_group"] for q in queries) == {
    "arc15_hard100": 100, "arc2_full120": 172
}
PY_EVAL
}

for arm in reveal mixed zero_reveal; do evaluate_arm "$arm" 16; done

"$PY" - "$RUN_ROOT" <<'PY_GATE16'
import json, sys
from pathlib import Path

root = Path(sys.argv[1]); rows = []
for arm in ("reveal", "mixed", "zero_reveal"):
    path = root / f"evals/{arm}/airv16/step_125/metrics.json"
    metrics = json.load(open(path))["metrics"]
    rows.append({"arm": arm, **{f"pass@{k}": metrics[f"ARC/pass@{k}"]
                                for k in (1, 2, 5, 10, 16)}})
control = next(r for r in rows if r["arm"] == "zero_reveal")
treatments = [r for r in rows if r["arm"] != "zero_reveal"]
advance = any(
    any(r[f"pass@{k}"] > control[f"pass@{k}"] for k in (1, 2, 5, 16))
    and r["pass@2"] >= control["pass@2"] - 0.01
    and r["pass@16"] >= control["pass@16"] - 0.01
    for r in treatments
)
payload = {
    "selection_uses_query_labels": True,
    "epsilon": 0.01,
    "criterion": "a context arm improves p1/p2/p5/p16 and is within 1 point at p2/p16",
    "airv16": rows,
    "advance_all_arms_to_airv32": advance,
}
(root / "airv16_gate.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_GATE16
touch "$RUN_ROOT/MOSC_AIRV16_COMPLETE"

ADVANCE32="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["advance_all_arms_to_airv32"]))' "$RUN_ROOT/airv16_gate.json")"
if test "$ADVANCE32" = 1; then
  for arm in reveal mixed zero_reveal; do evaluate_arm "$arm" 32; done
  "$PY" - "$RUN_ROOT" <<'PY_GATE32'
import json, sys
from pathlib import Path

root = Path(sys.argv[1]); rows = []
for arm in ("reveal", "mixed", "zero_reveal"):
    path = root / f"evals/{arm}/airv32/step_125/metrics.json"
    metrics = json.load(open(path))["metrics"]
    rows.append({"arm": arm, **{f"pass@{k}": metrics[f"ARC/pass@{k}"]
                                for k in (1, 2, 5, 10, 32)}})
control = next(r for r in rows if r["arm"] == "zero_reveal")
treatments = [r for r in rows if r["arm"] != "zero_reveal"]
advance = any(r["pass@2"] > control["pass@2"] or
              r["pass@32"] > control["pass@32"] for r in treatments)
payload = {
    "selection_uses_query_labels": True,
    "criterion": "either context arm strictly improves zero-reveal pass@2 or pass@32",
    "airv32": rows,
    "advance_all_arms_to_airv128": advance,
}
(root / "airv32_gate.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_GATE32
  touch "$RUN_ROOT/MOSC_AIRV32_COMPLETE"
  ADVANCE128="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["advance_all_arms_to_airv128"]))' "$RUN_ROOT/airv32_gate.json")"
  if test "$ADVANCE128" = 1; then
    for arm in reveal mixed zero_reveal; do evaluate_arm "$arm" 128; done
    touch "$RUN_ROOT/MOSC_AIRV128_COMPLETE"
  fi
fi

mkdir -p "$RUN_ROOT/analysis"
for views in 16 32; do
  test "$views" = 16 || test -f "$RUN_ROOT/MOSC_AIRV32_COMPLETE" || continue
  for arm in reveal mixed; do
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$RUN_ROOT/evals/zero_reveal/airv$views/step_125/evaluators/ARC/candidate_diagnostics.json" \
      --treatment "$RUN_ROOT/evals/$arm/airv$views/step_125/evaluators/ARC/candidate_diagnostics.json" \
      --paired-samples 100000 --seed "$RL_SEED" \
      --output "$RUN_ROOT/analysis/${arm}_minus_zero_reveal_airv${views}.json" >/dev/null
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
payload = {
    "status": "complete",
    "protocol": "matched MOSC three-arm nested AIRV funnel",
    "airv16_gate": json.load(open(root / "airv16_gate.json")),
    "airv32_gate": json.load(open(root / "airv32_gate.json"))
        if (root / "airv32_gate.json").exists() else None,
    "airv128_completed": (root / "MOSC_AIRV128_COMPLETE").exists(),
}
(root / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_SUMMARY

touch "$RUN_ROOT/MOSC_FORMAL_TERMINAL"
echo "[$(date -Is)] MOSC formal full-suite experiment complete"
