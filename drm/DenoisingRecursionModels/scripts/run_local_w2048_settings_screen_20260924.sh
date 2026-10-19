#!/usr/bin/env bash
set -Eeuo pipefail

# Matched, challenge-only W2048 settings screen on a fixed ARC-2 development panel.
# The 12-task screen is exploratory; confirm a selected arm on a disjoint panel.
ROOT=/home/jcole75/arc2026/drm/DenoisingRecursionModels
PY=/home/jcole75/arc2026/.venv/bin/python
RUN_ROOT=/home/jcole75/arc2026-local-runs/drm_w2048_settings_screen_20260924
CHECKPOINT=/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt
CHECKPOINT_SHA=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
CHALLENGES_SHA=ee3e43d24fa3097dc6069cf5e87ad5d0a721047c40ca06cc29aeca9345118787
SOLUTIONS_SHA=d39ac6ff9c30e73e4ee082e1d23cd3a427f4d53e0ba3a7451da0cee681887160

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "W2048 settings screen already running" >&2; exit 1; }
if [[ -f "$RUN_ROOT/INTENTIONALLY_STOPPED_AFTER_HISTORICAL_AUDIT.json" ]]; then
  echo "W2048 settings screen was intentionally stopped after prior-results audit; refusing to resume" >&2
  exit 1
fi
exec > >(tee -a "$RUN_ROOT/queue.log") 2>&1
test -x "$PY" && test -s "$CHECKPOINT"
test "$(sha256sum "$CHECKPOINT" | cut -d ' ' -f 1)" = "$CHECKPOINT_SHA"
test "$(sha256sum "$RUN_ROOT/suite/challenges.json" | cut -d ' ' -f 1)" = "$CHALLENGES_SHA"
test "$(sha256sum "$RUN_ROOT/suite/solutions.json" | cut -d ' ' -f 1)" = "$SOLUTIONS_SHA"
test "$(findmnt -n -o FSTYPE -T "$RUN_ROOT")" = ext4

export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled USE_TF=0 TRANSFORMERS_NO_TF=1 DISABLE_COMPILE=1
export DRM_CHECKPOINT_PATH="$CHECKPOINT"
export DRM_CHALLENGES_PATH="$RUN_ROOT/suite/challenges.json"
export DRM_SOLUTIONS_PATH="$RUN_ROOT/suite/solutions.json"
export DRM_CONFIG_NAME=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
export DRM_NUM_GPUS=1 DRM_BALANCE_COHORT_COSTS=false DRM_PUBLIC_MAX_TASKS=0
export DRM_TTT_TASK_EPOCHS_PER_PARENT=3500 DRM_TTT_ADAPT_EPOCHS=10000
export DRM_TTT_BUDGET_MODE=per-cohort DRM_TTT_AUGMENTATION_POOL_PER_PARENT=0
export DRM_TTT_SAMPLING_MODE=materialized_epochs
export DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=8 DRM_EVAL_BATCH_SIZE=32
export DRM_TTT_SNAPSHOT_EVERY=0 DRM_SEED=20260817 DRM_EVAL_SEED=20260817
export DRM_TTT_EMA_RATE=0.999 DRM_OOM_RETRIES=0 DRM_COMPILE=false DRM_RESUME=true
export DRM_DEADLINE_SECONDS=0 DRM_DEADLINE_BUFFER_SECONDS=0
export DRM_PROGRESS_INTERVAL_SECONDS=60 DRM_TTT_DETERMINISTIC=true
export DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash
unset KAGGLE_IS_COMPETITION_RERUN

CURRENT_RUN=
on_error() {
  local status=$?
  if [[ -n "$CURRENT_RUN" ]]; then
    printf '%s exit_status=%s\n' "$(date -Is)" "$status" > "$CURRENT_RUN/FAILED"
  fi
  printf '[%s] settings screen failed (status %s)\n' "$(date -Is)" "$status" >&2
  exit "$status"
}
trap on_error ERR

run_arm() {
  local arm="$1" group steps micro accumulation schedule warmup min_ratio
  case "$arm" in
    g3_s1750_b12_cosine)
      group=3; steps=1750; micro=12; accumulation=1; schedule=cosine
      warmup=0.14285714285714285; min_ratio=0.1 ;;
    g6_s3500_b12_cosine)
      group=6; steps=3500; micro=12; accumulation=1; schedule=cosine
      warmup=0.14285714285714285; min_ratio=0.1 ;;
    g3_s1750_b32_cosine)
      group=3; steps=1750; micro=8; accumulation=4; schedule=cosine
      warmup=0.14285714285714285; min_ratio=0.1 ;;
    g3_s1750_b12_constant)
      group=3; steps=1750; micro=12; accumulation=1; schedule=constant
      warmup=0; min_ratio=1.0 ;;
    *) echo "unknown arm: $arm" >&2; return 2 ;;
  esac
  local run="$RUN_ROOT/$arm"
  mkdir -p "$run"
  if [[ -f "$run/COMPLETE" ]]; then
    echo "[$(date -Is)] already complete: $arm"
    return
  fi
  CURRENT_RUN="$run"
  rm -f "$run/FAILED"
  local busy
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  [[ -z "$busy" ]] || { echo "GPU busy before $arm: $busy" >&2; return 1; }
  "$PY" - "$run/protocol.json" "$arm" "$group" "$steps" "$micro" "$accumulation" "$schedule" "$warmup" <<'PY'
import json, pathlib, sys
path, arm, group, steps, micro, accum, schedule, warmup = sys.argv[1:]
pathlib.Path(path).write_text(json.dumps({
    'arm': arm, 'checkpoint_sha256': '760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81',
    'challenge_sha256': 'ee3e43d24fa3097dc6069cf5e87ad5d0a721047c40ca06cc29aeca9345118787',
    'solutions_sha256': 'd39ac6ff9c30e73e4ee082e1d23cd3a427f4d53e0ba3a7451da0cee681887160',
    'group_size': int(group), 'optimizer_steps_per_cohort': int(steps),
    'microbatch_size': int(micro), 'gradient_accumulation_steps': int(accum),
    'effective_batch_size': int(micro) * int(accum), 'lr': 6e-5,
    'lr_schedule': schedule, 'warmup_fraction': float(warmup),
    'ema': 0.999, 'airv_augmentations': 8, 'seed': 20260817,
    'note': '12-task exploratory screen; host exact-output scoring only',
}, indent=2, sort_keys=True) + '\n')
PY
  export DRM_OUTPUT_DIR="$run/output" DRM_SUBMISSION_PATH="$run/submission.json"
  export DRM_SCORE_REPORT_PATH="$run/score_report.json"
  export DRM_TASK_GROUP_SIZE="$group" DRM_MAX_GROUP_SIZE="$group"
  export DRM_TTT_MAX_STEPS="$steps" DRM_TTT_BATCH_SIZE="$micro"
  export DRM_TTT_GRADIENT_ACCUMULATION_STEPS="$accumulation"
  export DRM_LR_WARMUP_FRACTION="$warmup"
  export DRM_HYDRA_OVERRIDES="augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=$min_ratio +lr_schedule=$schedule"
  printf '[%s] starting %s\n' "$(date -Is)" "$arm"
  (cd "$ROOT" && "$PY" -u kaggle_drm_runner.py) 2>&1 | tee -a "$run/run.log"
  "$PY" - "$run/output/run_report.json" "$run/score_report.json" "$steps" "$micro" "$accumulation" "$group" <<'PY'
import json, pathlib, sys
report_path, score_path = map(pathlib.Path, sys.argv[1:3])
steps, micro, accum, group = map(int, sys.argv[3:])
r = json.loads(report_path.read_text())
s = json.loads(score_path.read_text())
assert r['completed_task_count'] == 12 and not r['incomplete_cohorts'], r
assert len(r['cohorts']) == 12 // group, r['cohorts'].keys()
assert s['query_count'] == 19 and s['task_count'] == 12, s
for label, row in r['cohorts'].items():
    ck = pathlib.Path(row['adapted_checkpoint'])
    fr = json.loads((ck.parent / 'finetune_report.json').read_text())['adaptation']
    observed = (row['effective_max_steps'], ck.name, fr['optimizer_steps'],
                fr['microbatch_size'], fr['gradient_accumulation_steps'],
                fr['optimizer_batch_size'])
    expected = (steps, f'step_{steps}', steps, micro, accum, micro * accum)
    assert ck.is_file() and observed == expected, (label, observed, expected)
    assert row['submission_repair']['status'] == 'clean', (label, row['submission_repair'])
(report_path.parent.parent / 'STEP_BUDGET_VALIDATED').write_text(
    f'cohorts={len(r["cohorts"])}\nsteps_per_cohort={steps}\n'
    f'microbatch={micro}\ngradient_accumulation={accum}\n'
    f'effective_batch={micro * accum}\n')
print('validated exact steps and host score:', s['top_2_query_hits'], '/', s['query_count'])
PY
  touch "$run/COMPLETE"
  CURRENT_RUN=
}

# Order gives an early group-size comparison before the more costly batch-32 arm.
for arm in g3_s1750_b12_cosine g6_s3500_b12_cosine g3_s1750_b32_cosine g3_s1750_b12_constant; do
  run_arm "$arm"
done
touch "$RUN_ROOT/COMPLETE"
printf '[%s] W2048 settings screen complete\n' "$(date -Is)"
