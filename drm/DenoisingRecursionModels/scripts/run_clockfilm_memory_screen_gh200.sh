#!/usr/bin/env bash
set -euo pipefail

# Manual GH200 takeover template for the ClockFiLM-memory screen.
#
# This script never starts a tmux session and never waits for a busy GPU. Its
# default-safe path is --dry-run. Actual work requires BOTH:
#   1. the --takeover command-line flag; and
#   2. the exact DRM_GH200_TAKEOVER acknowledgement below.
#
# The preflight exits (rather than waiting) if the width-1280/step-50k eval
# session, another tmux session, a DRM train/eval process, or a GPU compute
# process exists. This prevents silently racing the
# w1280_step50k_hard10_20260728 queue.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-${DRM_PYTHON:-$REMOTE_BASE/venv/bin/python}}"
LOCAL_LAUNCHER="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"

DENSE_SOURCE_CHECKPOINT="${DRM_MEMORY_DENSE_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c2/step_20000}"
CLOCK_SOURCE_CHECKPOINT="${DRM_MEMORY_CLOCK_SOURCE_CHECKPOINT:-$REMOTE_BASE/runs/routed_loop_clockfilm_w512c2_50k_arc2_overnight_20260728/candidate_pretrain/checkpoints/step_50000}"
DENSE_SOURCE_SHA256="${DRM_MEMORY_DENSE_SOURCE_SHA256:-ac08ee1195a2e5c2bc58a8afb8adeb2fb78d5d23e5a66e886a6a70ed14ff8155}"
CLOCK_SOURCE_SHA256="${DRM_MEMORY_CLOCK_SOURCE_SHA256:-000e5ce3186651a3719b27845e4f5fb2c43723b1b6264a05254464fe5ff21516}"
DATA_PATH="${DRM_MEMORY_DATA_PATH:-${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}}"
OUTPUT_ROOT="${DRM_MEMORY_OUTPUT_ROOT:-$REMOTE_BASE/runs/clockfilm_memory_architecture_screen_20260728}"
WIDTH1280_GATE="${DRM_WIDTH1280_500K_CHECKPOINT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints/step_500000}"

PROTECTED_SESSIONS="${DRM_GH200_PROTECTED_SESSIONS:-w1280_step50k_hard10_20260728}"
TAKEOVER_ACK="I_CONFIRM_W1280_500K_AND_STEP50K_EVAL_ARE_COMPLETE"
ACTION=""
PHASE=""

usage() {
  cat <<EOF
Usage:
  run_clockfilm_memory_screen_gh200.sh --dry-run PHASE
  DRM_GH200_TAKEOVER=$TAKEOVER_ACK \\
    run_clockfilm_memory_screen_gh200.sh --takeover PHASE

PHASE:
  speed          Batch sweep: 128, 192, 256, 320, 384, 448, 512.
  mechanics250   Matched 250-step mechanics train/eval.
  pilot1000      Resume completed step-250 arms to step 1,000 and evaluate.
  all            Run speed -> mechanics250 -> pilot1000.

Safety:
  --dry-run is non-mutating and does not require a free GPU.
  --takeover requires the exact acknowledgement shown above.
  --takeover refuses to wait for or terminate competing work.
  This template does not create a tmux session; launch it manually where logs
  and process lifetime are under operator control.

Source-matched inputs:
  DRM_MEMORY_DENSE_SOURCE_CHECKPOINT=$DENSE_SOURCE_CHECKPOINT
  DRM_MEMORY_CLOCK_SOURCE_CHECKPOINT=$CLOCK_SOURCE_CHECKPOINT
  DRM_MEMORY_DENSE_SOURCE_SHA256=$DENSE_SOURCE_SHA256
  DRM_MEMORY_CLOCK_SOURCE_SHA256=$CLOCK_SOURCE_SHA256
  DRM_MEMORY_DATA_PATH=$DATA_PATH
  DRM_MEMORY_OUTPUT_ROOT=$OUTPUT_ROOT

Readiness gate:
  DRM_WIDTH1280_500K_CHECKPOINT=$WIDTH1280_GATE

Experiment settings forwarded to the local launcher:
  DRM_MEMORY_BATCHES             Default: "128 192 256 320 384 448 512"
  DRM_MEMORY_SPEED_WARMUP_STEPS  Default: 10.
  DRM_MEMORY_SPEED_STEPS         Measured updates; default: 25.
  DRM_MEMORY_SPEED_TAG           Stable immutable speed namespace.
  DRM_MEMORY_EXPERIMENT_ID       Stable 250->1k resume namespace.
  DRM_MEMORY_MECHANICS_BATCH     Set after inspecting the speed sweep.
  DRM_MEMORY_ARMS                Optional arm subset.
EOF
}

if (( $# == 0 )); then
  usage >&2
  exit 2
fi
while (( $# > 0 )); do
  case "$1" in
    --dry-run)
      if [[ -n "$ACTION" ]]; then
        echo "choose exactly one of --dry-run or --takeover" >&2
        exit 2
      fi
      ACTION="dry-run"
      ;;
    --takeover)
      if [[ -n "$ACTION" ]]; then
        echo "choose exactly one of --dry-run or --takeover" >&2
        exit 2
      fi
      ACTION="takeover"
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    speed|mechanics250|pilot1000|all)
      if [[ -n "$PHASE" ]]; then
        echo "only one phase may be selected" >&2
        exit 2
      fi
      PHASE="$1"
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done
if [[ -z "$ACTION" || -z "$PHASE" ]]; then
  usage >&2
  exit 2
fi

print_forwarded_plan() {
  printf '[gh200-plan] env'
  printf ' %q=%q' \
    PYTHON_BIN "$PYTHON_BIN" \
    DRM_MEMORY_DENSE_SOURCE_CHECKPOINT "$DENSE_SOURCE_CHECKPOINT" \
    DRM_MEMORY_CLOCK_SOURCE_CHECKPOINT "$CLOCK_SOURCE_CHECKPOINT" \
    DRM_MEMORY_DENSE_SOURCE_SHA256 "$DENSE_SOURCE_SHA256" \
    DRM_MEMORY_CLOCK_SOURCE_SHA256 "$CLOCK_SOURCE_SHA256" \
    DRM_MEMORY_DATA_PATH "$DATA_PATH" \
    DRM_MEMORY_OUTPUT_ROOT "$OUTPUT_ROOT" \
    DRM_MEMORY_BATCHES "${DRM_MEMORY_BATCHES:-128 192 256 320 384 448 512}" \
    DRM_MEMORY_SPEED_WARMUP_STEPS "${DRM_MEMORY_SPEED_WARMUP_STEPS:-10}" \
    DRM_MEMORY_SPEED_STEPS "${DRM_MEMORY_SPEED_STEPS:-25}" \
    DRM_MEMORY_SPEED_WANDB_MODE "${DRM_MEMORY_SPEED_WANDB_MODE:-disabled}" \
    DRM_MEMORY_SPEED_TAG "${DRM_MEMORY_SPEED_TAG:-gh200_v1}" \
    DRM_MEMORY_EXPERIMENT_ID "${DRM_MEMORY_EXPERIMENT_ID:-gh200_seed${DRM_SEED:-0}}" \
    DRM_MEMORY_MECHANICS_BATCH "${DRM_MEMORY_MECHANICS_BATCH:-192}" \
    DRM_WANDB_MODE "${DRM_WANDB_MODE:-online}"
  printf ' bash %q %q %q\n' "$LOCAL_LAUNCHER" "--dry-run" "$PHASE"
}

if [[ "$ACTION" == "dry-run" ]]; then
  print_forwarded_plan
  PYTHON_BIN="$PYTHON_BIN" \
  DRM_MEMORY_DENSE_SOURCE_CHECKPOINT="$DENSE_SOURCE_CHECKPOINT" \
  DRM_MEMORY_CLOCK_SOURCE_CHECKPOINT="$CLOCK_SOURCE_CHECKPOINT" \
  DRM_MEMORY_DENSE_SOURCE_SHA256="$DENSE_SOURCE_SHA256" \
  DRM_MEMORY_CLOCK_SOURCE_SHA256="$CLOCK_SOURCE_SHA256" \
  DRM_MEMORY_DATA_PATH="$DATA_PATH" \
  DRM_MEMORY_OUTPUT_ROOT="$OUTPUT_ROOT" \
  DRM_MEMORY_BATCHES="${DRM_MEMORY_BATCHES:-128 192 256 320 384 448 512}" \
  DRM_MEMORY_SPEED_WARMUP_STEPS="${DRM_MEMORY_SPEED_WARMUP_STEPS:-10}" \
  DRM_MEMORY_SPEED_STEPS="${DRM_MEMORY_SPEED_STEPS:-25}" \
  DRM_MEMORY_SPEED_WANDB_MODE="${DRM_MEMORY_SPEED_WANDB_MODE:-disabled}" \
  DRM_MEMORY_SPEED_TAG="${DRM_MEMORY_SPEED_TAG:-gh200_v1}" \
  DRM_MEMORY_EXPERIMENT_ID="${DRM_MEMORY_EXPERIMENT_ID:-gh200_seed${DRM_SEED:-0}}" \
  DRM_MEMORY_MECHANICS_BATCH="${DRM_MEMORY_MECHANICS_BATCH:-192}" \
  DRM_WANDB_MODE="${DRM_WANDB_MODE:-online}" \
    bash "$LOCAL_LAUNCHER" --dry-run "$PHASE"
  exit 0
fi

if [[ "${DRM_GH200_TAKEOVER:-}" != "$TAKEOVER_ACK" ]]; then
  echo "refusing GH200 work without explicit takeover acknowledgement" >&2
  echo "set exactly:" >&2
  echo "  DRM_GH200_TAKEOVER=$TAKEOVER_ACK" >&2
  exit 3
fi

for command_name in nvidia-smi tmux flock sha256sum; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "required GH200 preflight command is unavailable: $command_name" >&2
    exit 1
  fi
done
for path in \
  "$PYTHON_BIN" "$DENSE_SOURCE_CHECKPOINT" "$CLOCK_SOURCE_CHECKPOINT" \
  "$WIDTH1280_GATE"; do
  if [[ ! -s "$path" ]]; then
    echo "required takeover input/readiness gate is missing: $path" >&2
    exit 1
  fi
done
if [[ ! -d "$DATA_PATH" ]]; then
  echo "matched screen dataset is missing: $DATA_PATH" >&2
  exit 1
fi
actual_dense_sha256="$(sha256sum "$DENSE_SOURCE_CHECKPOINT" | awk '{print $1}')"
actual_clock_sha256="$(sha256sum "$CLOCK_SOURCE_CHECKPOINT" | awk '{print $1}')"
if [[ "$actual_dense_sha256" != "$DENSE_SOURCE_SHA256" ]]; then
  echo "dense source SHA-256 mismatch: $actual_dense_sha256" >&2
  exit 1
fi
if [[ "$actual_clock_sha256" != "$CLOCK_SOURCE_SHA256" ]]; then
  echo "ClockFiLM source SHA-256 mismatch: $actual_clock_sha256" >&2
  exit 1
fi

preflight_idle_gh200() {
  local protected current_session session gpu_pids competing_jobs

  for protected in $PROTECTED_SESSIONS; do
    if tmux has-session -t "$protected" 2>/dev/null; then
      echo "refusing takeover: protected tmux session is active: $protected" >&2
      exit 4
    fi
  done

  current_session=""
  if [[ -n "${TMUX:-}" ]]; then
    current_session="$(tmux display-message -p '#S' 2>/dev/null || true)"
  fi
  while IFS= read -r session; do
    [[ -n "$session" ]] || continue
    if [[ "$session" != "$current_session" ]]; then
      echo "refusing takeover: competing tmux session is active: $session" >&2
      exit 4
    fi
  done < <(tmux list-sessions -F '#S' 2>/dev/null || true)

  gpu_pids="$(
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
      2>/dev/null | awk 'NF {print}' || true
  )"
  if [[ -n "$gpu_pids" ]]; then
    echo "refusing takeover: GPU compute processes are active: $gpu_pids" >&2
    nvidia-smi >&2 || true
    exit 4
  fi

  # Bracketed dots prevent the process-search command from matching itself.
  competing_jobs="$(
    ps -eo pid=,args= \
      | grep -E \
        '(pretrain[.]py|finetune_checkpoint[.]py|evaluate_checkpoint[.]py|train_drm_rl[.]py|run_local_bounded_full_eval[.]sh|run_w1280_step50k_arc15_hard10_gh200[.]sh)' \
      || true
  )"
  if [[ -n "$competing_jobs" ]]; then
    echo "refusing takeover: competing DRM train/eval process exists:" >&2
    echo "$competing_jobs" >&2
    exit 4
  fi
}

mkdir -p "$OUTPUT_ROOT"
exec 9>"$OUTPUT_ROOT/.gh200_takeover.lock"
if ! flock -n 9; then
  echo "another ClockFiLM-memory screen owns the GH200 takeover lock" >&2
  exit 4
fi
preflight_idle_gh200

cd "$ROOT_DIR"
# shellcheck source=/dev/null
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
echo "[gh200-takeover] preflight passed phase=$PHASE"
echo "[gh200-takeover] dense source=$DENSE_SOURCE_CHECKPOINT"
echo "[gh200-takeover] ClockFiLM source=$CLOCK_SOURCE_CHECKPOINT"
echo "[gh200-takeover] no tmux session was created; starting foreground work"

PYTHON_BIN="$PYTHON_BIN" \
DRM_MEMORY_DENSE_SOURCE_CHECKPOINT="$DENSE_SOURCE_CHECKPOINT" \
DRM_MEMORY_CLOCK_SOURCE_CHECKPOINT="$CLOCK_SOURCE_CHECKPOINT" \
DRM_MEMORY_DENSE_SOURCE_SHA256="$DENSE_SOURCE_SHA256" \
DRM_MEMORY_CLOCK_SOURCE_SHA256="$CLOCK_SOURCE_SHA256" \
DRM_MEMORY_DATA_PATH="$DATA_PATH" \
DRM_MEMORY_OUTPUT_ROOT="$OUTPUT_ROOT" \
DRM_MEMORY_BATCHES="${DRM_MEMORY_BATCHES:-128 192 256 320 384 448 512}" \
DRM_MEMORY_SPEED_WARMUP_STEPS="${DRM_MEMORY_SPEED_WARMUP_STEPS:-10}" \
DRM_MEMORY_SPEED_STEPS="${DRM_MEMORY_SPEED_STEPS:-25}" \
DRM_MEMORY_SPEED_WANDB_MODE="${DRM_MEMORY_SPEED_WANDB_MODE:-disabled}" \
DRM_MEMORY_SPEED_TAG="${DRM_MEMORY_SPEED_TAG:-gh200_v1}" \
DRM_MEMORY_EXPERIMENT_ID="${DRM_MEMORY_EXPERIMENT_ID:-gh200_seed${DRM_SEED:-0}}" \
DRM_MEMORY_MECHANICS_BATCH="${DRM_MEMORY_MECHANICS_BATCH:-192}" \
DRM_WANDB_MODE="${DRM_WANDB_MODE:-online}" \
  bash "$LOCAL_LAUNCHER" "$PHASE"
