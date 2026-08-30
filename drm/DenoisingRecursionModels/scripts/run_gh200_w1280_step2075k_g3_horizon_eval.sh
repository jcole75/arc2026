#!/usr/bin/env bash
set -Eeuo pipefail

# Evaluate the stopped W1280 edit+elastic step-2.075M checkpoint on one shared
# g3 trajectory per cohort extending beyond the completed dose-matched sweep.
# At batch 64, 984/1312/1968 updates correspond to approximately
# 5248/6997/10496 batch-12 updates by example exposure. Preserve EMA
# checkpoints at 984 and 1312, finish at 1968, and score each at AIRV-8.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_edit_elastic_eval_20260824}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="$BASE/checkpoints/drm_w1280_second_epoch_edit_elastic_from1800k_to3200k_20260820/step_2075000"
SOURCE_SHA256=03c23e887052f54040b5b4fdb26664ddfdf952d4998cae8637a96c2e8ecb547d
SCHEDULE_ROOT="$BASE/runs/drm_w1280_step1600k_g1_g3_schedule_frontier_20260822_v3_parallel"
FROZEN_ARM="$SCHEDULE_ROOT/g3_s1400_total14000_constant6e5_nowarm"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_edit_elastic_step2075k_g3_extended_b64_airv8_20260824}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_elastic_edit_anchored_arc2_holdout30_eval
SCORER="$ROOT/scripts/score_holdout30_official.py"
RUNNER="$ROOT/kaggle_drm_runner.py"
STEPS=1968
SNAPSHOT_STEPS=(984 1312)
REQUESTED_BATCH=64
OVERRIDES="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=1.0 +lr_schedule=constant"

mkdir -p "$RUN"/{suite,output}
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another launcher owns $RUN" >&2; exit 0; }
exec > >(tee -a "$RUN/chain.log") 2>&1
blocked() {
  status=$?
  trap - ERR INT TERM
  printf 'status=%s time=%s\n' "$status" "$(date -Is)" >"$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

test -x "$PY"
test -s "$SOURCE"
test -s "$RUNNER"
test -s "$SCORER"
test -s "$ROOT/configs/$CONFIG.yaml"
test -s "$FROZEN_ARM/suite/challenges.json"
test -s "$FROZEN_ARM/suite/solutions.json"
test "$(sha256sum "$SOURCE" | awk '{print $1}')" = "$SOURCE_SHA256"
test "$(sha256sum "$ROOT/models/recursive_reasoning/rm.py" | awk '{print $1}')" = d721580dab6c355f1369c647112cb64e0c28a6d1e2d392a16ec192186882df78
test "$(sha256sum "$ROOT/models/losses.py" | awk '{print $1}')" = 4ec7db93a440e7b21a8b1f35868dfeabb61e95451cb2f1c452cac23e331680b0

cp -f "$FROZEN_ARM/suite/challenges.json" "$RUN/suite/challenges.json"
cp -f "$FROZEN_ARM/suite/solutions.json" "$RUN/suite/solutions.json"
shopt -s nullglob
sources=("$FROZEN_ARM"/output/cohorts/cohort_*)
test "${#sources[@]}" -eq 10
for source in "${sources[@]}"; do
  cohort="$(basename "$source")"
  mkdir -p "$RUN/output/cohorts/$cohort/data"
  for split in ttt airv; do
    target="$RUN/output/cohorts/$cohort/data/$split"
    original="$source/data/$split"
    test -d "$original"
    if test -L "$target"; then
      test "$(readlink -f "$target")" = "$(readlink -f "$original")"
    elif test -e "$target"; then
      echo "refusing non-symlink frozen-data target: $target" >&2
      exit 1
    else
      ln -s "$original" "$target"
    fi
  done
done
shopt -u nullglob

cat >"$RUN/protocol.json" <<JSON
{
  "checkpoint": "$SOURCE",
  "checkpoint_sha256": "$SOURCE_SHA256",
  "frozen_source_arm": "$FROZEN_ARM",
  "group_size": 3,
  "single_trajectory": true,
  "reference_batch": 12,
  "lower_dose_anchor_batch64_steps": 656,
  "lower_dose_anchor_official_score": 5.0,
  "horizon_steps": [984, 1312, 1968],
  "actual_examples_per_cohort": [62976, 83968, 125952],
  "batch12_step_equivalents": [5248.0, 6997.333333333333, 10496.0],
  "requested_ttt_batch": $REQUESTED_BATCH,
  "optimizer": "adam_atan2",
  "lr": 0.00006,
  "lr_schedule": "constant",
  "warmup_fraction": 0.0,
  "ema": 0.999,
  "airv": 8,
  "eval_batch": 64,
  "seed": 20260817
}
JSON

export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DRM_CHECKPOINT_PATH="$SOURCE"
export DRM_CHALLENGES_PATH="$RUN/suite/challenges.json"
export DRM_SOLUTIONS_PATH="$RUN/suite/solutions.json"
export DRM_OUTPUT_DIR="$RUN/output"
export DRM_SUBMISSION_PATH="$RUN/submission.json"
export DRM_SCORE_REPORT_PATH="$RUN/score_report.json"
export DRM_CONFIG_NAME="$CONFIG" DRM_HYDRA_OVERRIDES="$OVERRIDES"
export DRM_TASK_GROUP_SIZE=3 DRM_MAX_GROUP_SIZE=3 DRM_NUM_GPUS=1
export DRM_BALANCE_COHORT_COSTS=false DRM_PUBLIC_MAX_TASKS=0
# Make the treatment budget true optimizer steps at every requested batch size.
# The large parent-epoch value is used only by the runner's ETA planner; the
# trainer receives a deliberately overprovisioned epoch budget and stops at the
# hard 1,968-update cap even after an OOM batch-size backoff.
export DRM_TTT_TASK_EPOCHS_PER_PARENT=100000 DRM_TTT_MAX_STEPS="$STEPS"
export DRM_TTT_ADAPT_EPOCHS=100000 DRM_TTT_BUDGET_MODE=per-cohort
export DRM_TTT_BATCH_SIZE="$REQUESTED_BATCH" DRM_TTT_AUGMENTATION_POOL_PER_PARENT=0
export DRM_TTT_SNAPSHOT_EVERY=0 DRM_TTT_SNAPSHOT_STEPS=984,1312
export DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=8 DRM_EVAL_BATCH_SIZE=64
export DRM_SEED=20260817 DRM_EVAL_SEED=20260817 DRM_TTT_EMA_RATE=0.999
export DRM_LR_WARMUP_FRACTION=0 DRM_OOM_RETRIES=2 DRM_COMPILE=false DRM_RESUME=true
export DRM_DEADLINE_SECONDS=0 DRM_DEADLINE_BUFFER_SECONDS=0
export DRM_PROGRESS_INTERVAL_SECONDS=60 DRM_TTT_DETERMINISTIC=true
export DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash
unset KAGGLE_IS_COMPETITION_RERUN

if ! test -f "$RUN/FINAL_TRAJECTORY_COMPLETE"; then
  echo "[$(date -Is)] starting extended g3 trajectory: batch=$REQUESTED_BATCH horizons=984,1312,1968"
  (cd "$ROOT" && "$PY" -u "$RUNNER") 2>&1 | tee -a "$RUN/runner.log"
  touch "$RUN/FINAL_TRAJECTORY_COMPLETE"
fi

"$PY" - "$RUN/output/run_report.json" "$STEPS" <<'PY'
import json
import pathlib
import sys

report_path = pathlib.Path(sys.argv[1])
expected = int(sys.argv[2])
report = json.loads(report_path.read_text())
errors = {}
for cohort, row in report["cohorts"].items():
    final = pathlib.Path(row.get("adapted_checkpoint", ""))
    snapshots = {step: list(final.parent.glob(f"step_{step}")) for step in (984, 1312)}
    if row.get("effective_max_steps") != expected or final.name != f"step_{expected}" or not final.is_file():
        errors[cohort] = {"final": str(final), "effective_max_steps": row.get("effective_max_steps")}
        continue
    for step, matches in snapshots.items():
        if len(matches) != 1 or not matches[0].is_file():
            errors.setdefault(cohort, {})[f"snapshot_{step}"] = [str(x) for x in matches]
if errors:
    raise SystemExit(f"trajectory validation failed: {errors}")
(report_path.parent.parent / "TRAJECTORY_VALIDATED").write_text("horizons=984,1312,1968\n")
PY

evaluate_horizon() {
  local step="$1"
  local merged="$RUN/horizons/step_${step}/submission.json"
  mkdir -p "$(dirname "$merged")"
  for cohort_dir in "$RUN"/output/cohorts/cohort_*; do
    adapt_dir="$(find "$cohort_dir/runs" -type d -path '*/adapt' -print -quit)"
    checkpoint="$adapt_dir/step_$step"
    test -s "$checkpoint"
    out="$cohort_dir/horizon_evals/step_$step"
    if ! test -s "$out/step_$step/evaluators/ARC/submission.json"; then
      (cd "$ROOT" && env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
        --config-name "$CONFIG" --checkpoint "$checkpoint" \
        --output-dir "$out" --step "$step" \
        global_batch_size=64 \
        "data_paths=[$cohort_dir/data/airv]" \
        "data_paths_test=[$cohort_dir/data/airv]" \
        eval_seed=20260817 "evaluators.0.pass_Ks=[1,2,5,8]" \
        $OVERRIDES) 2>&1 | tee -a "$RUN/horizons/step_${step}/eval.log"
    fi
  done
  "$PY" - "$RUN" "$step" "$merged" <<'PY'
import json
import pathlib
import sys

run, step, output = pathlib.Path(sys.argv[1]), int(sys.argv[2]), pathlib.Path(sys.argv[3])
merged = {}
paths = sorted(run.glob(f"output/cohorts/cohort_*/horizon_evals/step_{step}/step_{step}/evaluators/ARC/submission.json"))
assert len(paths) == 10, paths
for path in paths:
    for key, value in json.loads(path.read_text()).items():
        task_id = key.split("::")[-1]
        assert task_id not in merged, task_id
        merged[task_id] = value
challenges = json.loads((run / "suite/challenges.json").read_text())
assert set(merged) == set(challenges), (set(challenges) - set(merged), set(merged) - set(challenges))
output.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
PY
  "$PY" "$SCORER" --submission "$merged" \
    --solutions "$RUN/suite/solutions.json" \
    --challenges "$RUN/suite/challenges.json" \
    --output "$RUN/horizons/step_${step}/official_score.json"
}

evaluate_horizon 984
evaluate_horizon 1312
mkdir -p "$RUN/horizons/step_1968"
cp -f "$RUN/submission.json" "$RUN/horizons/step_1968/submission.json"
"$PY" "$SCORER" --submission "$RUN/horizons/step_1968/submission.json" \
  --solutions "$RUN/suite/solutions.json" \
  --challenges "$RUN/suite/challenges.json" \
  --output "$RUN/horizons/step_1968/official_score.json"

"$PY" - "$RUN" <<'PY'
import json
import pathlib
import sys

run = pathlib.Path(sys.argv[1])
scores = {}
for step in (984, 1312, 1968):
    scores[str(step)] = json.loads((run / f"horizons/step_{step}/official_score.json").read_text())
winner = max(scores, key=lambda step: (scores[step]["points"], -int(step)))
summary = {"status": "complete", "scores": scores, "winner_step": int(winner)}
(run / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] W1280 step-2.075M g3 horizon evaluation complete"
