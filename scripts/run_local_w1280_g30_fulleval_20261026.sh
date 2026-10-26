#!/usr/bin/env bash
# DRM W1280 step-1.6M, g30 / 3,500 steps / logical batch 64 (8x8) / AIRV-32 on ALL 120 ARC-2 eval tasks (172 outputs), on
# the local 3090 (10-26, Jack: "best setting for group size 30. w1280"). Adapted from the 09-25 w2048 g30 holdout30 launcher:
# same TTT recipe, the W1280 config, no sha pins, no host scoring (scored afterwards with the repo tools), no GPU-busy gate
# (the dots3_sm89 kernel tests may share the GPU). Purpose: DRM answers on every eval output for the DRM x FN ensemble estimate.
set -Eeuo pipefail
ROOT=/home/jcole75/arc2026/drm/DenoisingRecursionModels
PY=/home/jcole75/arc2026/.venv/bin/python
RUN=/media/jcole75/8T/arc2026-runs/drm_w1280_g30_s3500_logical64_airv32_fulleval172_20261026
SOURCE=/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1600000
CH=/home/jcole75/arc2026/data/arc-agi-2_evaluation_challenges.json
test "$(findmnt -n -o TARGET /media/jcole75/8T)" = /media/jcole75/8T
mkdir -p "$RUN/suite" /media/jcole75/8T/arc2026-cache/{huggingface,torch,wandb,kagglehub}
exec 9>"$RUN/launcher.lock"; flock -n 9 || { echo "already active" >&2; exit 1; }
[[ -f "$RUN/COMPLETE" ]] && { echo "already complete"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'printf "%s status=%s\n" "$(date -Is)" "$?" > "$RUN/FAILED"' ERR
test -x "$PY" && test -s "$SOURCE" && test -f "$ROOT/kaggle_drm_runner.py"
test -f "$ROOT/configs/cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval.yaml"
[[ -f "$RUN/suite/challenges.json" ]] || cp "$CH" "$RUN/suite/challenges.json"
"$PY" -c "import json;c=json.load(open('$RUN/suite/challenges.json'));assert len(c)==120 and sum(len(t['test']) for t in c.values())==172 and all('output' not in r for t in c.values() for r in t['test']);print('[preflight] 120 tasks, 172 outputs, challenge-only')"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/media/jcole75/8T/arc2026-cache/huggingface TORCH_HOME=/media/jcole75/8T/arc2026-cache/torch WANDB_DIR=/media/jcole75/8T/arc2026-cache/wandb KAGGLEHUB_CACHE=/media/jcole75/8T/arc2026-cache/kagglehub
export WANDB_MODE=disabled USE_TF=0 TRANSFORMERS_NO_TF=1 DISABLE_COMPILE=1
export DRM_CHECKPOINT_PATH="$SOURCE" DRM_CHALLENGES_PATH="$RUN/suite/challenges.json"
export DRM_OUTPUT_DIR="$RUN/output" DRM_SUBMISSION_PATH="$RUN/submission.json" DRM_SCORE_REPORT_PATH="$RUN/runner_score_status.json"
export DRM_CONFIG_NAME=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval
export DRM_NUM_GPUS=1 DRM_BALANCE_COHORT_COSTS=false DRM_PUBLIC_MAX_TASKS=0
export DRM_TASK_GROUP_SIZE=30 DRM_MAX_GROUP_SIZE=30
export DRM_TTT_TASK_EPOCHS_PER_PARENT=3500 DRM_TTT_ADAPT_EPOCHS=10000 DRM_TTT_BUDGET_MODE=per-cohort DRM_TTT_MAX_STEPS=3500
export DRM_TTT_AUGMENTATION_POOL_PER_PARENT=0 DRM_TTT_SAMPLING_MODE=materialized_epochs
export DRM_TTT_BATCH_SIZE=8 DRM_TTT_GRADIENT_ACCUMULATION_STEPS=8
export DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=32 DRM_EVAL_BATCH_SIZE=32
export DRM_TTT_SNAPSHOT_EVERY=0 DRM_SEED=20260817 DRM_EVAL_SEED=20260817
export DRM_TTT_EMA_RATE=0.999 DRM_LR_WARMUP_FRACTION=0.14285714285714285 DRM_LR_WARMUP_STEPS=500
export DRM_OOM_RETRIES=1 DRM_COMPILE=false DRM_RESUME=true
export DRM_DEADLINE_SECONDS=0 DRM_DEADLINE_BUFFER_SECONDS=0 DRM_PROGRESS_INTERVAL_SECONDS=120
export DRM_TTT_DETERMINISTIC=true DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash
export DRM_HYDRA_OVERRIDES='augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=0.1 weight_decay=0.1 +lr_schedule=cosine'
unset DRM_SOLUTIONS_PATH KAGGLE_IS_COMPETITION_RERUN
echo "[$(date -Is)] starting W1280 g30/3500 logical64 AIRV32 on 120 eval tasks"
(cd "$ROOT" && "$PY" -u kaggle_drm_runner.py)
touch "$RUN/COMPLETE"; echo "[$(date -Is)] complete"
