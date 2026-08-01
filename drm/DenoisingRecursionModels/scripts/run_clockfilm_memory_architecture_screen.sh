#!/usr/bin/env bash
set -euo pipefail

# Matched ClockFiLM-memory architecture screen.
#
# The five default arms form two source-matched comparison blocks:
#   - dense and pure loop-attention residual load the same dense step-20k;
#   - current ClockFiLM and both ClockFiLM hybrids load the same trained
#     ClockFiLM step-50k.
#
# The arms are:
#   - dense control;
#   - pure loop attention residual;
#   - current ClockFiLM control;
#   - ClockFiLM plus loop attention residual; and
#   - ClockFiLM plus predictive-coding residual.
#
# The phases are deliberately separable:
#   speed         synchronized 10-warmup + 25-measured batch sweep;
#   mechanics250  matched 250-step train/eval;
#   pilot1000     exact-resume from step 250 to step 1,000, then eval; and
#   all           run those phases in that order.
#
# No arm is promoted automatically based on metrics. Use a stable
# DRM_MEMORY_EXPERIMENT_ID for mechanics250 and pilot1000 so recovery state is
# reused exactly. Dry-run performs no filesystem writes or accelerator work.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
DEFAULT_SOURCE_CHECKPOINT="$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c2/step_20000"
DEFAULT_CLOCK_SOURCE_CHECKPOINT="/media/jcole75/8T/arc2026-data/drm/checkpoints/routed_loop_clockfilm_w512c2_50k_20260728/step_50000"
DENSE_SOURCE_CHECKPOINT="${DRM_MEMORY_DENSE_SOURCE_CHECKPOINT:-$DEFAULT_SOURCE_CHECKPOINT}"
CLOCK_SOURCE_CHECKPOINT="${DRM_MEMORY_CLOCK_SOURCE_CHECKPOINT:-$DEFAULT_CLOCK_SOURCE_CHECKPOINT}"
DENSE_SOURCE_SHA256="${DRM_MEMORY_DENSE_SOURCE_SHA256:-ac08ee1195a2e5c2bc58a8afb8adeb2fb78d5d23e5a66e886a6a70ed14ff8155}"
CLOCK_SOURCE_SHA256="${DRM_MEMORY_CLOCK_SOURCE_SHA256:-000e5ce3186651a3719b27845e4f5fb2c43723b1b6264a05254464fe5ff21516}"
DATA_PATH="${DRM_MEMORY_DATA_PATH:-${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}}"
OUTPUT_ROOT="${DRM_MEMORY_OUTPUT_ROOT:-$ROOT_DIR/results/clockfilm_memory_architecture_screen_20260728}"

ARMS="${DRM_MEMORY_ARMS:-dense attnres clockfilm clockfilm_attnres clockfilm_predictive}"
BATCHES="${DRM_MEMORY_BATCHES:-128 192 256 320 384 448 512}"
SPEED_WARMUP_STEPS="${DRM_MEMORY_SPEED_WARMUP_STEPS:-10}"
SPEED_STEPS="${DRM_MEMORY_SPEED_STEPS:-25}"
SPEED_TOTAL_STEPS="$((SPEED_WARMUP_STEPS + SPEED_STEPS))"
SPEED_ADAPT_EPOCHS="${DRM_MEMORY_SPEED_ADAPT_EPOCHS:-2000}"
SPEED_TIMEOUT="${DRM_MEMORY_SPEED_TIMEOUT:-1800}"
SPEED_TAG="${DRM_MEMORY_SPEED_TAG:-$(date +%Y%m%d_%H%M%S)}"
SPEED_WANDB_MODE="${DRM_MEMORY_SPEED_WANDB_MODE:-disabled}"

EXPERIMENT_ID="${DRM_MEMORY_EXPERIMENT_ID:-seed${DRM_SEED:-0}}"
MECHANICS_BATCH="${DRM_MEMORY_MECHANICS_BATCH:-192}"
EVAL_BATCH="${DRM_MEMORY_EVAL_BATCH:-256}"
STAGE1_STEPS="${DRM_MEMORY_STAGE1_STEPS:-250}"
STAGE2_STEPS="${DRM_MEMORY_STAGE2_STEPS:-1000}"
# The easy24 loader yields fewer optimizer updates than nominal epochs at large
# global batches. Keep the historical 15k floor, but scale the stream budget
# for targets beyond 1k so a requested 4k continuation cannot silently exhaust
# the deterministic iterator first.
DEFAULT_ADAPT_EPOCHS="$(( ((STAGE2_STEPS + 999) / 1000) * 5000 ))"
if (( DEFAULT_ADAPT_EPOCHS < 15000 )); then
  DEFAULT_ADAPT_EPOCHS=15000
fi
ADAPT_EPOCHS="${DRM_MEMORY_ADAPT_EPOCHS:-$DEFAULT_ADAPT_EPOCHS}"
CHECKPOINT_EVERY="${DRM_MEMORY_CHECKPOINT_EVERY:-250}"
RECOVERY_KEEP="${DRM_MEMORY_RECOVERY_KEEP:-5}"
RUN_EVAL="${DRM_MEMORY_RUN_EVAL:-1}"
RUN_LIVE_EVAL="${DRM_MEMORY_RUN_LIVE_EVAL:-1}"

OPTIMIZER="${DRM_OPTIMIZER:-muon}"
BASE_LR="${DRM_BASE_LR:-0.0001}"
MUON_LR="${DRM_MUON_LR:-0.002}"
MUON_MOMENTUM="${DRM_MUON_MOMENTUM:-0.95}"
SEED="${DRM_SEED:-0}"
WANDB_MODE="${DRM_WANDB_MODE:-disabled}"
DRY_RUN="${DRM_DRY_RUN:-0}"
PHASE=""

usage() {
  cat <<'EOF'
Usage:
  run_clockfilm_memory_architecture_screen.sh [--dry-run] PHASE

PHASE is one of:
  speed          Sweep batches 128..512 with 10 warmup + 25 measured updates.
  mechanics250   Train every selected arm to 250 steps and evaluate it.
  pilot1000      Require step 250, exact-resume to step 1,000, and evaluate.
  all            Run speed, mechanics250, then pilot1000.

Examples:
  scripts/run_clockfilm_memory_architecture_screen.sh --dry-run all
  DRM_MEMORY_SPEED_TAG=local3090_v1 \
    scripts/run_clockfilm_memory_architecture_screen.sh speed
  DRM_MEMORY_EXPERIMENT_ID=gh200_seed0 \
    DRM_MEMORY_MECHANICS_BATCH=256 \
    scripts/run_clockfilm_memory_architecture_screen.sh mechanics250
  DRM_MEMORY_EXPERIMENT_ID=gh200_seed0 \
    DRM_MEMORY_MECHANICS_BATCH=256 \
    scripts/run_clockfilm_memory_architecture_screen.sh pilot1000

Source-matched inputs:
  DRM_MEMORY_DENSE_SOURCE_CHECKPOINT
                                Shared by dense and pure attnres.
  DRM_MEMORY_CLOCK_SOURCE_CHECKPOINT
                                Shared by ClockFiLM and both hybrids.
  DRM_MEMORY_DENSE_SOURCE_SHA256
  DRM_MEMORY_CLOCK_SOURCE_SHA256
                                Expected exact source hashes.
  DRM_MEMORY_DATA_PATH          One adaptation/evaluation dataset.
  DRM_MEMORY_OUTPUT_ROOT        Artifact root.

Selection and timing:
  DRM_MEMORY_ARMS               Default:
                                  "dense attnres clockfilm
                                   clockfilm_attnres clockfilm_predictive"
  DRM_MEMORY_BATCHES            Default: "128 192 256 320 384 448 512"
  DRM_MEMORY_SPEED_WARMUP_STEPS Default: 10
  DRM_MEMORY_SPEED_STEPS        Measured updates after warmup; default: 25
  DRM_MEMORY_SPEED_TAG          Immutable speed-attempt namespace.
  DRM_MEMORY_SPEED_WANDB_MODE   Default: disabled (avoid timing telemetry).
  DRM_MEMORY_MECHANICS_BATCH    Matched 250/1k batch; default: 192.
  DRM_MEMORY_EXPERIMENT_ID      Stable resume namespace; default: seed0.
  DRM_MEMORY_RUN_EVAL           Set to 0 to skip checkpoint evaluation.
  DRM_MEMORY_RUN_LIVE_EVAL      Evaluate live training weights separately from
                                EMA checkpoints; default: 1.

Optimizer defaults:
  DRM_OPTIMIZER=muon DRM_BASE_LR=0.0001 DRM_MUON_LR=0.002

Dry-run:
  --dry-run or DRM_DRY_RUN=1 prints every command and writes nothing.
EOF
}

config_for_arm() {
  case "$1" in
    dense)
      printf '%s\n' "cfg_local_arc1_easy_support_eval_w512_c2"
      ;;
    clockfilm)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_option_clock_film_eval"
      ;;
    attnres)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_loop_attn_residual_eval"
      ;;
    clockfilm_attnres)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_option_clock_film_attn_residual_eval"
      ;;
    clockfilm_predictive)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_option_clock_film_predictive_coding_eval"
      ;;
    dense_grid_rope)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_grid_rope_eval"
      ;;
    dense_edit_prior)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_edit_logit_prior_eval"
      ;;
    dense_grid_edit_prior)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_grid_edit_prior_eval"
      ;;
    dense_grid_edit_observed_only)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_grid_edit_observed_only_eval"
      ;;
    dense_edit_observed_only)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_edit_observed_only_control_eval"
      ;;
    dense_edit_identity_copy)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_edit_identity_copy_control_eval"
      ;;
    dense_fusion_control)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_source_fusion_control_eval"
      ;;
    dense_fusion)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_source_fusion_eval"
      ;;
    dense_local_contrast)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_local_contrast_eval"
      ;;
    dense_local_contrast_permuted)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_local_contrast_permuted_control_eval"
      ;;
    dense_local_contrast_flat)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_local_contrast_flat_control_eval"
      ;;
    dense_input_shape)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_input_shape_prior_eval"
      ;;
    dense_input_shape_eos)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_input_shape_eos_control_eval"
      ;;
    dense_input_shape_interior)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_dense_input_shape_interior_control_eval"
      ;;
    deep_shared)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_halt_detached_eval"
      ;;
    deep_phase)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_halt_detached_eval"
      ;;
    deep_phase_micro_last2)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_micro_last2_halt_detached_eval"
      ;;
    deep_phase_micro_all2)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_micro_all2_halt_detached_eval"
      ;;
    deep_shared_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval"
      ;;
    elastic_fixed)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval"
      ;;
    elastic_variable)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_elastic_depth_halt_detached_eval"
      ;;
    elastic_ilsd)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_ilsd_halt_detached_eval"
      ;;
    elastic_variable_ilsd)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_elastic_depth_ilsd_halt_detached_eval"
      ;;
    deep_shared_edit_train_noise005)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_noise005_edit_observed_only_halt_detached_eval"
      ;;
    deep_shared_edit_train_noise010)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_noise010_edit_observed_only_halt_detached_eval"
      ;;
    deep_shared_edit_train_noise020)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_noise020_edit_observed_only_halt_detached_eval"
      ;;
    deep_shared_edit_train_weight003)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_weight_noise003_edit_observed_only_halt_detached_eval"
      ;;
    deep_shared_edit_train_weight010)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_weight_noise010_edit_observed_only_halt_detached_eval"
      ;;
    deep_shared_edit_train_weight030)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_weight_noise030_edit_observed_only_halt_detached_eval"
      ;;
    deep_shared_edit_train_state010_weight003)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_state010_weight003_edit_observed_only_halt_detached_eval"
      ;;
    deep_shared_edit_train_state010_weight010)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_state010_weight010_edit_observed_only_halt_detached_eval"
      ;;
    deep_shared_edit_train_state010_weight030)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_train_state010_weight030_edit_observed_only_halt_detached_eval"
      ;;
    deep_phase_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_phase_pairs_edit_observed_only_halt_detached_eval"
      ;;
    cyclic_single)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_cyclic4_c9_halt_detached_eval"
      ;;
    cyclic_single_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_cyclic4_c9_edit_observed_only_halt_detached_eval"
      ;;
    reversive_pairs)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_reversive_pairs_halt_detached_eval"
      ;;
    reversive_pairs_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_reversive_pairs_edit_observed_only_halt_detached_eval"
      ;;
    staggered_single_pair)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c6_staggered_single_pair_halt_detached_eval"
      ;;
    staggered_single_pair_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c6_staggered_single_pair_edit_observed_only_halt_detached_eval"
      ;;
    permutative3_pairs)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_permutative3_pairs_halt_detached_eval"
      ;;
    permutative3_pairs_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c4_permutative3_pairs_edit_observed_only_halt_detached_eval"
      ;;
    forward_reverse_pair)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c2_forward_reverse_pair_halt_detached_eval"
      ;;
    forward_reverse_pair_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w1024_c2_forward_reverse_pair_edit_observed_only_halt_detached_eval"
      ;;
    next_deep_shared)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_halt_detached_eval"
      ;;
    next_deep_shared_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_edit_observed_only_halt_detached_eval"
      ;;
    next_elastic_fixed)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_edit_observed_only_halt_detached_eval"
      ;;
    next_elastic_variable)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_edit_observed_only_elastic_depth_halt_detached_eval"
      ;;
    next_elastic_ilsd)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_edit_observed_only_ilsd_halt_detached_eval"
      ;;
    next_elastic_variable_ilsd)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_edit_observed_only_elastic_depth_ilsd_halt_detached_eval"
      ;;
    next_reversive_pairs)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_reversive_pairs_halt_detached_eval"
      ;;
    next_reversive_pairs_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_reversive_pairs_edit_observed_only_halt_detached_eval"
      ;;
    next_staggered_single_pair)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c6_staggered_single_pair_halt_detached_eval"
      ;;
    next_staggered_single_pair_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c6_staggered_single_pair_edit_observed_only_halt_detached_eval"
      ;;
    next_permutative3_pairs)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_permutative3_pairs_halt_detached_eval"
      ;;
    next_permutative3_pairs_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c4_permutative3_pairs_edit_observed_only_halt_detached_eval"
      ;;
    next_forward_reverse_pair)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_halt_detached_eval"
      ;;
    next_forward_reverse_pair_edit)
      printf '%s\n' \
        "cfg_local_arc1_easy_next_support_w1024_c2_forward_reverse_pair_edit_observed_only_halt_detached_eval"
      ;;
    *)
      echo "unknown memory-screen arm: $1" >&2
      return 2
      ;;
  esac
}

source_for_arm() {
  case "$1" in
    dense|attnres|dense_grid_rope|dense_edit_prior|dense_grid_edit_prior|dense_grid_edit_observed_only|dense_edit_observed_only|dense_edit_identity_copy|dense_fusion_control|dense_fusion|dense_local_contrast|dense_local_contrast_permuted|dense_local_contrast_flat|dense_input_shape|dense_input_shape_eos|dense_input_shape_interior|deep_shared|deep_phase|deep_phase_micro_last2|deep_phase_micro_all2|deep_shared_edit|elastic_fixed|elastic_variable|elastic_ilsd|elastic_variable_ilsd|deep_shared_edit_train_noise005|deep_shared_edit_train_noise010|deep_shared_edit_train_noise020|deep_shared_edit_train_weight003|deep_shared_edit_train_weight010|deep_shared_edit_train_weight030|deep_shared_edit_train_state010_weight003|deep_shared_edit_train_state010_weight010|deep_shared_edit_train_state010_weight030|deep_phase_edit|cyclic_single|cyclic_single_edit|reversive_pairs|reversive_pairs_edit|staggered_single_pair|staggered_single_pair_edit|permutative3_pairs|permutative3_pairs_edit|forward_reverse_pair|forward_reverse_pair_edit|next_deep_shared|next_deep_shared_edit|next_elastic_fixed|next_elastic_variable|next_elastic_ilsd|next_elastic_variable_ilsd|next_reversive_pairs|next_reversive_pairs_edit|next_staggered_single_pair|next_staggered_single_pair_edit|next_permutative3_pairs|next_permutative3_pairs_edit|next_forward_reverse_pair|next_forward_reverse_pair_edit)
      printf '%s\n' "$DENSE_SOURCE_CHECKPOINT"
      ;;
    clockfilm|clockfilm_attnres|clockfilm_predictive)
      printf '%s\n' "$CLOCK_SOURCE_CHECKPOINT"
      ;;
    *)
      echo "unknown memory-screen arm: $1" >&2
      return 2
      ;;
  esac
}

source_family_for_arm() {
  case "$1" in
    dense|attnres|dense_grid_rope|dense_edit_prior|dense_grid_edit_prior|dense_grid_edit_observed_only|dense_edit_observed_only|dense_edit_identity_copy|dense_fusion_control|dense_fusion|dense_local_contrast|dense_local_contrast_permuted|dense_local_contrast_flat|dense_input_shape|dense_input_shape_eos|dense_input_shape_interior|deep_shared|deep_phase|deep_phase_micro_last2|deep_phase_micro_all2|deep_shared_edit|elastic_fixed|elastic_variable|elastic_ilsd|elastic_variable_ilsd|deep_shared_edit_train_noise005|deep_shared_edit_train_noise010|deep_shared_edit_train_noise020|deep_shared_edit_train_weight003|deep_shared_edit_train_weight010|deep_shared_edit_train_weight030|deep_shared_edit_train_state010_weight003|deep_shared_edit_train_state010_weight010|deep_shared_edit_train_state010_weight030|deep_phase_edit|cyclic_single|cyclic_single_edit|reversive_pairs|reversive_pairs_edit|staggered_single_pair|staggered_single_pair_edit|permutative3_pairs|permutative3_pairs_edit|forward_reverse_pair|forward_reverse_pair_edit|next_deep_shared|next_deep_shared_edit|next_elastic_fixed|next_elastic_variable|next_elastic_ilsd|next_elastic_variable_ilsd|next_reversive_pairs|next_reversive_pairs_edit|next_staggered_single_pair|next_staggered_single_pair_edit|next_permutative3_pairs|next_permutative3_pairs_edit|next_forward_reverse_pair|next_forward_reverse_pair_edit)
      printf '%s\n' "dense"
      ;;
    clockfilm|clockfilm_attnres|clockfilm_predictive)
      printf '%s\n' "clock"
      ;;
    *)
      echo "unknown memory-screen arm: $1" >&2
      return 2
      ;;
  esac
}

require_positive_integer() {
  local name="$1" value="$2"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$name must be a positive integer, found: $value" >&2
    exit 2
  fi
}

require_nonnegative_integer() {
  local name="$1" value="$2"
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "$name must be a nonnegative integer, found: $value" >&2
    exit 2
  fi
}

print_command() {
  printf '[dry-run]'
  printf ' %q' "$@"
  printf '\n'
}

run_logged() {
  local log_file="$1"
  shift
  if [[ "$DRY_RUN" == "1" ]]; then
    print_command "$@"
    printf '[dry-run] output -> %q\n' "$log_file"
    return 0
  fi
  mkdir -p "$(dirname "$log_file")"
  "$@" 2>&1 | tee "$log_file"
}

while (( $# > 0 )); do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    speed|mechanics250|pilot1000|all)
      if [[ -n "$PHASE" ]]; then
        echo "only one phase may be selected" >&2
        usage >&2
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

if [[ -z "$PHASE" ]]; then
  usage >&2
  exit 2
fi
if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
  echo "DRM_DRY_RUN must be 0 or 1, found: $DRY_RUN" >&2
  exit 2
fi
if [[ "$RUN_EVAL" != "0" && "$RUN_EVAL" != "1" ]]; then
  echo "DRM_MEMORY_RUN_EVAL must be 0 or 1, found: $RUN_EVAL" >&2
  exit 2
fi
if [[ "$RUN_LIVE_EVAL" != "0" && "$RUN_LIVE_EVAL" != "1" ]]; then
  echo "DRM_MEMORY_RUN_LIVE_EVAL must be 0 or 1, found: $RUN_LIVE_EVAL" >&2
  exit 2
fi
if [[ ! "$SPEED_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "DRM_MEMORY_SPEED_TAG contains unsupported characters: $SPEED_TAG" >&2
  exit 2
fi
if [[ ! "$EXPERIMENT_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "DRM_MEMORY_EXPERIMENT_ID contains unsupported characters: $EXPERIMENT_ID" >&2
  exit 2
fi

for setting in \
  "$SPEED_STEPS" "$SPEED_ADAPT_EPOCHS" "$SPEED_TIMEOUT" \
  "$MECHANICS_BATCH" "$EVAL_BATCH" "$STAGE1_STEPS" "$STAGE2_STEPS" \
  "$ADAPT_EPOCHS" "$CHECKPOINT_EVERY" "$RECOVERY_KEEP"; do
  require_positive_integer "numeric setting" "$setting"
done
require_nonnegative_integer \
  "DRM_MEMORY_SPEED_WARMUP_STEPS" "$SPEED_WARMUP_STEPS"
require_nonnegative_integer "DRM_SEED" "$SEED"
if (( STAGE1_STEPS >= STAGE2_STEPS )); then
  echo "stage 1 must precede stage 2" >&2
  exit 2
fi

declare -A seen_arms=()
declare -A seen_batches=()
NEEDS_DENSE_SOURCE=0
NEEDS_CLOCK_SOURCE=0
for arm in $ARMS; do
  config="$(config_for_arm "$arm")"
  source_family="$(source_family_for_arm "$arm")"
  if [[ "$source_family" == "dense" ]]; then
    NEEDS_DENSE_SOURCE=1
  else
    NEEDS_CLOCK_SOURCE=1
  fi
  if [[ -n "${seen_arms[$arm]:-}" ]]; then
    echo "duplicate arm in DRM_MEMORY_ARMS: $arm" >&2
    exit 2
  fi
  seen_arms[$arm]=1
  if [[ ! -s "$ROOT_DIR/configs/$config.yaml" ]]; then
    echo "missing config for arm=$arm: $ROOT_DIR/configs/$config.yaml" >&2
    exit 1
  fi
done
if (( ${#seen_arms[@]} == 0 )); then
  echo "DRM_MEMORY_ARMS must not be empty" >&2
  exit 2
fi
for batch in $BATCHES; do
  require_positive_integer "speed batch" "$batch"
  if [[ -n "${seen_batches[$batch]:-}" ]]; then
    echo "duplicate batch in DRM_MEMORY_BATCHES: $batch" >&2
    exit 2
  fi
  seen_batches[$batch]=1
done
if (( ${#seen_batches[@]} == 0 )); then
  echo "DRM_MEMORY_BATCHES must not be empty" >&2
  exit 2
fi

PROTOCOL_DENSE_SOURCE_CHECKPOINT=""
PROTOCOL_DENSE_SOURCE_SHA256=""
PROTOCOL_CLOCK_SOURCE_CHECKPOINT=""
PROTOCOL_CLOCK_SOURCE_SHA256=""
if [[ "$NEEDS_DENSE_SOURCE" == "1" ]]; then
  PROTOCOL_DENSE_SOURCE_CHECKPOINT="$DENSE_SOURCE_CHECKPOINT"
  PROTOCOL_DENSE_SOURCE_SHA256="$DENSE_SOURCE_SHA256"
fi
if [[ "$NEEDS_CLOCK_SOURCE" == "1" ]]; then
  PROTOCOL_CLOCK_SOURCE_CHECKPOINT="$CLOCK_SOURCE_CHECKPOINT"
  PROTOCOL_CLOCK_SOURCE_SHA256="$CLOCK_SOURCE_SHA256"
fi

if [[ "$DRY_RUN" == "0" ]]; then
  if ! command -v sha256sum >/dev/null 2>&1; then
    echo "sha256sum is required for exact source validation" >&2
    exit 1
  fi
  selected_source_checkpoints=()
  if [[ "$NEEDS_DENSE_SOURCE" == "1" ]]; then
    selected_source_checkpoints+=("$DENSE_SOURCE_CHECKPOINT")
  fi
  if [[ "$NEEDS_CLOCK_SOURCE" == "1" ]]; then
    selected_source_checkpoints+=("$CLOCK_SOURCE_CHECKPOINT")
  fi
  for source_checkpoint in "${selected_source_checkpoints[@]}"; do
    if [[ ! -s "$source_checkpoint" ]]; then
      echo "missing matched source checkpoint: $source_checkpoint" >&2
      exit 1
    fi
  done
  if [[ "$NEEDS_DENSE_SOURCE" == "1" ]]; then
    actual_dense_sha256="$(sha256sum "$DENSE_SOURCE_CHECKPOINT" | awk '{print $1}')"
    if [[ "$actual_dense_sha256" != "$DENSE_SOURCE_SHA256" ]]; then
      echo "dense source SHA-256 mismatch: $actual_dense_sha256" >&2
      exit 1
    fi
  fi
  if [[ "$NEEDS_CLOCK_SOURCE" == "1" ]]; then
    actual_clock_sha256="$(sha256sum "$CLOCK_SOURCE_CHECKPOINT" | awk '{print $1}')"
    if [[ "$actual_clock_sha256" != "$CLOCK_SOURCE_SHA256" ]]; then
      echo "ClockFiLM source SHA-256 mismatch: $actual_clock_sha256" >&2
      exit 1
    fi
  fi
  if [[ ! -d "$DATA_PATH" ]]; then
    echo "missing matched data directory: $DATA_PATH" >&2
    exit 1
  fi
  if [[ ! -x "$PYTHON_BIN" ]] && ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "python executable is unavailable: $PYTHON_BIN" >&2
    exit 1
  fi
  if ! command -v timeout >/dev/null 2>&1; then
    echo "GNU timeout is required" >&2
    exit 1
  fi
fi

common_overrides=(
  "++disable_compile=true"
  "optimizer=$OPTIMIZER"
  "lr=$BASE_LR"
  "muon_lr=$MUON_LR"
  "muon_momentum=$MUON_MOMENTUM"
  "lr_warmup_steps=0"
  "lr_min_ratio=1.0"
  "save_optimizer_state=false"
  "seed=$SEED"
)

write_or_validate_speed_protocol() {
  local run_root="$1" protocol_path config_specs="" arm
  protocol_path="$run_root/protocol.json"
  for arm in $ARMS; do
    config_specs+="$arm=$(config_for_arm "$arm");"
  done
  "$PYTHON_BIN" - \
    "$protocol_path" "$ROOT_DIR" \
    "$PROTOCOL_DENSE_SOURCE_CHECKPOINT" "$PROTOCOL_DENSE_SOURCE_SHA256" \
    "$PROTOCOL_CLOCK_SOURCE_CHECKPOINT" "$PROTOCOL_CLOCK_SOURCE_SHA256" \
    "$DATA_PATH" "$ARMS" "$config_specs" "$BATCHES" \
    "$SPEED_WARMUP_STEPS" "$SPEED_STEPS" "$SPEED_TOTAL_STEPS" \
    "$SPEED_ADAPT_EPOCHS" "$SPEED_TIMEOUT" "$SPEED_WANDB_MODE" \
    "$OPTIMIZER" "$BASE_LR" "$MUON_LR" "$MUON_MOMENTUM" "$SEED" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

(
    protocol_text,
    root_text,
    dense_source_text,
    dense_sha256,
    clock_source_text,
    clock_sha256,
    data_text,
    arms_text,
    config_specs_text,
    batches_text,
    warmup_steps,
    measured_steps,
    total_steps,
    adapt_epochs,
    timeout_seconds,
    wandb_mode,
    optimizer,
    base_lr,
    muon_lr,
    muon_momentum,
    seed,
) = sys.argv[1:]
protocol_path = Path(protocol_text)
root = Path(root_text).resolve()
data_root = Path(data_text).resolve()
sys.path.insert(0, str(root / "scripts"))
from experiment_runtime_fingerprint import build_runtime_fingerprint


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(paths: list[Path], base: Path) -> str:
    digest = hashlib.sha256()
    resolved_paths = {
        path.resolve() for path in paths if path.is_file()
    }
    for path in sorted(resolved_paths):
        try:
            relative = path.relative_to(base).as_posix()
        except ValueError:
            relative = str(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


config_names = {}
for spec in config_specs_text.split(";"):
    if not spec:
        continue
    arm, name = spec.split("=", 1)
    config_names[arm] = name
config_paths = {
    arm: root / "configs" / f"{name}.yaml"
    for arm, name in config_names.items()
}
with initialize_config_dir(
    config_dir=str((root / "configs").resolve()),
    version_base=None,
):
    composed_config_sha256 = {}
    for arm, name in config_names.items():
        rendered = OmegaConf.to_yaml(
            compose(config_name=name),
            resolve=True,
            sort_keys=True,
        )
        composed_config_sha256[arm] = hashlib.sha256(
            rendered.encode("utf-8")
        ).hexdigest()

data_files = [path for path in data_root.rglob("*") if path.is_file()]
code_files = [
    root / "finetune_checkpoint.py",
    root / "pretrain.py",
    root / "drm_optimizers.py",
    root / "puzzle_dataset.py",
    root / "scripts" / "run_clockfilm_memory_architecture_screen.sh",
    root / "scripts" / "experiment_runtime_fingerprint.py",
]
for directory_name in ("models", "dataset", "diffusion", "utils"):
    code_files.extend((root / directory_name).rglob("*.py"))
code_files.extend(config_paths.values())
arms = arms_text.split()
source_families = sorted(
    {
        "clock"
        if arm in {"clockfilm", "clockfilm_attnres", "clockfilm_predictive"}
        else "dense"
        for arm in arms
    }
)
protocol = {
    "schema_version": 2,
    "phase": "speed",
    "arms": arms,
    "source_families": source_families,
    "config_names": config_names,
    "composed_config_sha256": composed_config_sha256,
    "model_and_runner_tree_sha256": tree_sha256(code_files, root),
    "dense_source_checkpoint": (
        str(Path(dense_source_text).resolve()) if dense_source_text else None
    ),
    "dense_source_sha256": dense_sha256 or None,
    "clock_source_checkpoint": (
        str(Path(clock_source_text).resolve()) if clock_source_text else None
    ),
    "clock_source_sha256": clock_sha256 or None,
    "data_path": str(data_root),
    "data_tree_sha256": tree_sha256(data_files, data_root),
    "batches": [int(value) for value in batches_text.split()],
    "warmup_steps": int(warmup_steps),
    "measured_steps": int(measured_steps),
    "total_steps": int(total_steps),
    "adapt_epochs": int(adapt_epochs),
    "timeout_seconds": int(timeout_seconds),
    "wandb_mode": wandb_mode,
    "optimizer": optimizer,
    "base_lr": float(base_lr),
    "muon_lr": float(muon_lr),
    "muon_momentum": float(muon_momentum),
    "seed": int(seed),
    "disable_compile": True,
    "record_cuda_step_timings": True,
    "runtime_fingerprint": build_runtime_fingerprint(
        root,
        require_muon=optimizer == "muon",
    ),
}
if protocol_path.exists():
    existing = json.loads(protocol_path.read_text(encoding="utf-8"))
    if existing != protocol:
        changed = sorted(
            key
            for key in set(existing) | set(protocol)
            if existing.get(key) != protocol.get(key)
        )
        raise SystemExit(
            "speed protocol mismatch for "
            f"{protocol_path}; changed fields={changed}. "
            "Choose a new DRM_MEMORY_SPEED_TAG."
        )
else:
    existing_entries = list(protocol_path.parent.iterdir())
    if existing_entries:
        raise SystemExit(
            "refusing to attach a protocol to a nonempty speed namespace: "
            f"{protocol_path.parent}"
        )
    temporary = protocol_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(protocol_path)
print(f"[speed] protocol={protocol_path}")
PY
}

speed_report_row() {
  local report_path="$1" arm="$2" batch="$3"
  local source_checkpoint="$4" config_name="$5"
  "$PYTHON_BIN" - \
    "$report_path" "$arm" "$batch" "$source_checkpoint" "$config_name" \
    "$SPEED_TOTAL_STEPS" "$SPEED_WARMUP_STEPS" "$SPEED_STEPS" \
    "$OPTIMIZER" "$BASE_LR" "$MUON_LR" "$MUON_MOMENTUM" "$SEED" <<'PY'
import json
import math
from pathlib import Path
import sys

import numpy as np

(
    path,
    arm,
    batch_text,
    source_text,
    config_name,
    expected_total_text,
    expected_warmup_text,
    expected_measured_text,
    optimizer,
    base_lr_text,
    muon_lr_text,
    muon_momentum_text,
    seed_text,
) = sys.argv[1:]
report = json.load(open(path, encoding="utf-8"))
batch = int(batch_text)
expected_total = int(expected_total_text)
expected_warmup = int(expected_warmup_text)
expected_measured = int(expected_measured_text)
steps = int(report["adaptation"]["optimizer_steps"])
if steps != expected_total:
    raise SystemExit(
        f"{path}: expected {expected_total} total steps, found {steps}"
    )
if int(report["adaptation"]["fresh_stage_initial_step"]) != 0:
    raise SystemExit(f"{path}: speed screen must be a fresh stage")
actual_source = Path(report["source"]["checkpoint"]).resolve()
expected_source = Path(source_text).resolve()
if actual_source != expected_source:
    raise SystemExit(
        f"{path}: source mismatch {actual_source} != {expected_source}"
    )

config = report["adaptation"]["config"]
expected_config_path = f"configs/{config_name}.yaml"
checks = {
    "global_batch_size": (int(config["global_batch_size"]), batch),
    "optimizer": (config["optimizer"], optimizer),
    "lr": (float(config["lr"]), float(base_lr_text)),
    "muon_lr": (float(config["muon_lr"]), float(muon_lr_text)),
    "muon_momentum": (
        float(config["muon_momentum"]),
        float(muon_momentum_text),
    ),
    "seed": (int(config["seed"]), int(seed_text)),
    "disable_compile": (bool(config["disable_compile"]), True),
    "resume_checkpoint_state": (
        bool(config["resume_checkpoint_state"]),
        False,
    ),
}
for key, (actual, expected) in checks.items():
    if actual != expected:
        raise SystemExit(
            f"{path}: {key} mismatch {actual!r} != {expected!r} "
            f"for {expected_config_path}"
        )

timing = report["timing_window"]
warmup = int(timing["warmup_optimizer_steps"])
measured = int(timing["measured_optimizer_steps"])
if warmup != expected_warmup or measured != expected_measured:
    raise SystemExit(
        f"{path}: expected warmup/measured "
        f"{expected_warmup}/{expected_measured}, found {warmup}/{measured}"
    )
measured_seconds = float(timing["seconds"])
reported_steps_per_second = float(timing["steps_per_second"])
reported_examples_per_second = float(timing["examples_per_second"])
step_samples_ms = [
    float(value) for value in timing["cuda_step_samples_ms"]
]
if len(step_samples_ms) != measured:
    raise SystemExit(
        f"{path}: expected {measured} CUDA step samples, "
        f"found {len(step_samples_ms)}"
    )
cuda_step_median_ms = float(timing["cuda_step_median_ms"])
cuda_step_p90_ms = float(timing["cuda_step_p90_ms"])
if not all(
    math.isfinite(value) and value > 0
    for value in (
        measured_seconds,
        reported_steps_per_second,
        reported_examples_per_second,
        *step_samples_ms,
        cuda_step_median_ms,
        cuda_step_p90_ms,
    )
):
    raise SystemExit(f"{path}: timing window is not finite and positive")
if not math.isclose(
    cuda_step_median_ms,
    float(np.median(step_samples_ms)),
    rel_tol=1e-6,
):
    raise SystemExit(f"{path}: inconsistent CUDA step median")
if not math.isclose(
    cuda_step_p90_ms,
    float(np.percentile(step_samples_ms, 90)),
    rel_tol=1e-6,
):
    raise SystemExit(f"{path}: inconsistent CUDA step p90")
steps_per_second = measured / measured_seconds
examples_per_second = batch * steps_per_second
if not math.isclose(
    steps_per_second,
    reported_steps_per_second,
    rel_tol=1e-9,
):
    raise SystemExit(f"{path}: inconsistent reported steps/second")
if not math.isclose(
    examples_per_second,
    reported_examples_per_second,
    rel_tol=1e-9,
):
    raise SystemExit(f"{path}: inconsistent reported examples/second")

total_seconds = float(
    report["runtime_seconds"]["training_loop_including_interval_saves"]
)
memory = report["memory"]
total_memory = float(memory["cuda_total_memory_gib"])
peak_reserved = float(memory["cuda_peak_reserved_gib"])
headroom = total_memory - peak_reserved
print(
    "\t".join(
        (
            arm,
            str(batch),
            "ok",
            str(steps),
            str(warmup),
            str(measured),
            f"{measured_seconds:.6f}",
            f"{steps_per_second:.6f}",
            f"{examples_per_second:.6f}",
            f"{cuda_step_median_ms:.6f}",
            f"{cuda_step_p90_ms:.6f}",
            f"{total_seconds:.6f}",
            f"{float(memory['cuda_peak_allocated_gib']):.6f}",
            f"{peak_reserved:.6f}",
            f"{headroom:.6f}",
            f"{headroom / total_memory:.6f}",
            path,
        )
    )
)
PY
}

run_speed() {
  local run_root summary_file arm config source_checkpoint batch
  local output_dir log_file status failure_kind completed_row existing_row
  run_root="$OUTPUT_ROOT/speed/$SPEED_TAG"
  summary_file="$run_root/summary.tsv"

  if [[ "$DRY_RUN" == "0" ]]; then
    mkdir -p "$run_root"
    write_or_validate_speed_protocol "$run_root"
    if [[ ! -e "$summary_file" ]]; then
      printf '%s\n' \
        $'arm\tbatch\tstatus\ttotal_steps\twarmup_steps\tmeasured_steps\tmeasured_seconds\tsteps_per_second\texamples_per_second\tcuda_step_median_ms\tcuda_step_p90_ms\ttotal_training_seconds\tpeak_allocated_gib\tpeak_reserved_gib\theadroom_gib\theadroom_fraction\treport' \
        > "$summary_file"
      fi
  else
    echo "[dry-run] validate immutable speed protocol -> $run_root/protocol.json"
  fi

  for arm in $ARMS; do
    config="$(config_for_arm "$arm")"
    source_checkpoint="$(source_for_arm "$arm")"
    for batch in $BATCHES; do
      output_dir="$run_root/$arm/batch_$batch"
      log_file="$output_dir/train.log"
      if [[ "$DRY_RUN" == "0" && -s "$output_dir/finetune_report.json" ]]; then
        echo "[speed] reuse completed arm=$arm batch=$batch"
        completed_row="$(
          speed_report_row \
            "$output_dir/finetune_report.json" "$arm" "$batch" \
            "$source_checkpoint" "$config"
        )"
        if awk -F '\t' -v arm="$arm" -v batch="$batch" \
          'NR > 1 && $1 == arm && $2 == batch && $3 == "ok" { found = 1 }
           END { exit !found }' "$summary_file"; then
          existing_row="$(
            awk -F '\t' -v arm="$arm" -v batch="$batch" \
              'NR > 1 && $1 == arm && $2 == batch && $3 == "ok" {
                 print
                 exit
               }' "$summary_file"
          )"
          if [[ "$existing_row" != "$completed_row" ]]; then
            echo "speed summary row disagrees with validated report: $output_dir" >&2
            exit 1
          fi
          continue
        fi
        printf '%s\n' "$completed_row" >> "$summary_file"
        continue
      elif [[ "$DRY_RUN" == "0" && -d "$output_dir" ]] \
        && find "$output_dir" -mindepth 1 -print -quit | grep -q .; then
        echo "[speed] immutable incomplete arm=$arm batch=$batch path=$output_dir" >&2
        printf '%s\t%s\timmutable-incomplete\t\t\t\t\t\t\t\t\t\t\t\t\t\t%s\n' \
          "$arm" "$batch" "$log_file" >> "$summary_file"
        continue
      else
        echo "[speed] arm=$arm batch=$batch warmup=$SPEED_WARMUP_STEPS measured=$SPEED_STEPS total=$SPEED_TOTAL_STEPS"
        status=0
        run_logged "$log_file" \
          timeout --signal=TERM --kill-after=30 "$SPEED_TIMEOUT" \
          "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
            --config-name "$config" \
            --checkpoint "$source_checkpoint" \
            --data-path "$DATA_PATH" \
            --output-dir "$output_dir" \
            --adapt-epochs "$SPEED_ADAPT_EPOCHS" \
            --max-steps "$SPEED_TOTAL_STEPS" \
            --timing-warmup-steps "$SPEED_WARMUP_STEPS" \
            --record-step-timings \
            --checkpoint-every "$((SPEED_TOTAL_STEPS + 1))" \
            --recovery-keep 1 \
            --log-every "$((SPEED_TOTAL_STEPS + 1))" \
            --wandb-mode "$SPEED_WANDB_MODE" \
            "global_batch_size=$batch" \
            "run_name=clockfilm_memory_speed_${arm}_b${batch}_${SPEED_TAG}" \
            "${common_overrides[@]}" || status=$?
        if (( status != 0 )); then
          echo "[speed] failed arm=$arm batch=$batch status=$status" >&2
          failure_kind="failed:$status"
          if [[ "$DRY_RUN" == "0" ]] \
            && grep -Eiq \
              '(CUDA out of memory|CUDA error: out of memory|out of memory)' \
              "$log_file"; then
            failure_kind="oom:$status"
          fi
          if [[ "$DRY_RUN" == "0" ]]; then
            printf '%s\t%s\t%s\t\t\t\t\t\t\t\t\t\t\t\t\t\t%s\n' \
              "$arm" "$batch" "$failure_kind" "$log_file" >> "$summary_file"
          fi
          if [[ "$failure_kind" == oom:* ]]; then
            echo "[speed] stop larger batches after OOM arm=$arm batch=$batch" >&2
            break
          fi
          continue
        fi
      fi

      if [[ "$DRY_RUN" == "0" ]]; then
        speed_report_row \
          "$output_dir/finetune_report.json" "$arm" "$batch" \
          "$source_checkpoint" "$config" >> "$summary_file"
      fi
    done
  done
  echo "[speed] complete summary=$summary_file"
}

write_mechanics_summary() {
  local run_root="$1"
  [[ "$DRY_RUN" == "0" ]] || return 0
  "$PYTHON_BIN" - "$run_root" "$ARMS" "$STAGE1_STEPS" "$STAGE2_STEPS" <<'PY'
import json
from pathlib import Path
import sys

import torch

root = Path(sys.argv[1])
arms = sys.argv[2].split()
stages = (int(sys.argv[3]), int(sys.argv[4]))
rows = []


def metric_values(metrics_path):
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
    aggregate = metrics["all"]
    accuracy = float(aggregate["accuracy"])
    predictions_path = (
        metrics_path.parent / "predictions" / "all_preds.pt"
    )
    if predictions_path.is_file():
        predictions = torch.load(
            predictions_path,
            map_location="cpu",
            weights_only=False,
        )
        if "puzzle_identifiers" in predictions:
            labels = predictions["labels"]
            predictions_tensor = predictions["preds"]
            valid = labels != -100
            valid_views = predictions["puzzle_identifiers"] != 0
            per_view_accuracy = (
                ((predictions_tensor == labels) & valid)
                .sum(dim=1)
                .to(torch.float32)
                / valid.sum(dim=1).clamp_min(1)
            )
            if valid_views.any():
                accuracy = float(
                    per_view_accuracy[valid_views].mean().item()
                )
    return {
        "accuracy": accuracy,
        "lm_loss": float(aggregate["lm_loss"]),
        "pass_at_1": float(metrics["ARC/pass@1"]),
        "pass_at_2": float(metrics["ARC/pass@2"]),
        "pass_at_32": float(metrics["ARC/pass@32"]),
    }


def timing_values(report, *, initial_step, optimizer_steps):
    timing = report["timing_window"]
    timing_window_seconds = float(timing["seconds"])
    intermediate_recovery_save_seconds = sum(
        float(snapshot["save_seconds"])
        for snapshot in report["adaptation"]["recovery_snapshots"]
        if initial_step < int(snapshot["optimizer_step"]) < optimizer_steps
    )
    compute_seconds = (
        timing_window_seconds - intermediate_recovery_save_seconds
    )
    if compute_seconds <= 0:
        raise ValueError(
            "nonpositive mechanics compute time after recovery-save exclusion"
        )
    return {
        "compute_seconds": compute_seconds,
        "timing_window_seconds": timing_window_seconds,
        "intermediate_recovery_save_seconds": (
            intermediate_recovery_save_seconds
        ),
        "training_loop_seconds": float(
            report["runtime_seconds"][
                "training_loop_including_interval_saves"
            ]
        ),
    }


for arm in arms:
    for stage in stages:
        report_path = root / arm / "reports" / f"finetune_report_step_{stage}.json"
        metric_variants = (
            (
                "ema",
                root
                / arm
                / f"eval_step_{stage}"
                / f"step_{stage}"
                / "metrics.json",
            ),
            (
                "live",
                root
                / arm
                / f"eval_live_step_{stage}"
                / f"step_{stage}"
                / "metrics.json",
            ),
        )
        if (
            not report_path.is_file()
            and not any(path.is_file() for _, path in metric_variants)
        ):
            continue
        training = {}
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            optimizer_steps = int(report["adaptation"]["optimizer_steps"])
            initial_step = int(
                report["adaptation"].get("fresh_stage_initial_step", 0)
            )
            invocation_steps = optimizer_steps - initial_step
            timing = timing_values(
                report,
                initial_step=initial_step,
                optimizer_steps=optimizer_steps,
            )
            training.update(
                optimizer_steps=optimizer_steps,
                invocation_steps=invocation_steps,
                compute_seconds=timing["compute_seconds"],
                timing_window_seconds=timing["timing_window_seconds"],
                intermediate_recovery_save_seconds=timing[
                    "intermediate_recovery_save_seconds"
                ],
                training_loop_seconds=timing["training_loop_seconds"],
                steps_per_compute_second=(
                    invocation_steps / timing["compute_seconds"]
                ),
                peak_allocated_gib=float(
                    report["memory"]["cuda_peak_allocated_gib"]
                ),
            )
        for weight_view, metrics_path in metric_variants:
            if not metrics_path.is_file():
                continue
            row = {
                "arm": arm,
                "step": stage,
                "weight_view": weight_view,
                "primary_historical_comparison": weight_view == "ema",
                **training,
                **metric_values(metrics_path),
            }
            rows.append(row)
        if not any(path.is_file() for _, path in metric_variants):
            rows.append(
                {
                    "arm": arm,
                    "step": stage,
                    "weight_view": "ema",
                    "primary_historical_comparison": True,
                    **training,
                }
            )

json_path = root / "summary.json"
json_path.write_text(
    json.dumps(rows, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
columns = (
    "arm",
    "step",
    "weight_view",
    "primary_historical_comparison",
    "optimizer_steps",
    "invocation_steps",
    "compute_seconds",
    "timing_window_seconds",
    "intermediate_recovery_save_seconds",
    "training_loop_seconds",
    "steps_per_compute_second",
    "peak_allocated_gib",
    "accuracy",
    "lm_loss",
    "pass_at_1",
    "pass_at_2",
    "pass_at_32",
)
lines = ["\t".join(columns)]
for row in rows:
    lines.append("\t".join(str(row.get(column, "")) for column in columns))
(root / "summary.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}

write_or_validate_mechanics_protocol() {
  local run_root="$1" protocol_path config_specs="" arm
  protocol_path="$run_root/protocol.json"
  for arm in $ARMS; do
    config_specs+="$arm=$(config_for_arm "$arm");"
  done
  "$PYTHON_BIN" - \
    "$protocol_path" "$ROOT_DIR" \
    "$PROTOCOL_DENSE_SOURCE_CHECKPOINT" "$PROTOCOL_DENSE_SOURCE_SHA256" \
    "$PROTOCOL_CLOCK_SOURCE_CHECKPOINT" "$PROTOCOL_CLOCK_SOURCE_SHA256" \
    "$DATA_PATH" "$ARMS" "$config_specs" \
    "$MECHANICS_BATCH" "$EVAL_BATCH" "$STAGE1_STEPS" "$STAGE2_STEPS" \
    "$ADAPT_EPOCHS" "$CHECKPOINT_EVERY" "$RECOVERY_KEEP" "$RUN_EVAL" \
    "$RUN_LIVE_EVAL" \
    "$OPTIMIZER" "$BASE_LR" "$MUON_LR" "$MUON_MOMENTUM" "$SEED" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

(
    protocol_text,
    root_text,
    dense_source_text,
    dense_sha256,
    clock_source_text,
    clock_sha256,
    data_text,
    arms_text,
    config_specs_text,
    mechanics_batch,
    eval_batch,
    stage1,
    stage2,
    adapt_epochs,
    checkpoint_every,
    recovery_keep,
    run_eval,
    run_live_eval,
    optimizer,
    base_lr,
    muon_lr,
    muon_momentum,
    seed,
) = sys.argv[1:]
protocol_path = Path(protocol_text)
root = Path(root_text).resolve()
data_root = Path(data_text).resolve()
sys.path.insert(0, str(root / "scripts"))
from experiment_runtime_fingerprint import build_runtime_fingerprint


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(paths: list[Path], base: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(path.resolve() for path in paths if path.is_file()):
        try:
            relative = path.relative_to(base).as_posix()
        except ValueError:
            relative = str(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


config_names = {}
for spec in config_specs_text.split(";"):
    if not spec:
        continue
    arm, name = spec.split("=", 1)
    config_names[arm] = name
config_paths = {
    arm: root / "configs" / f"{name}.yaml"
    for arm, name in config_names.items()
}
for path in config_paths.values():
    if not path.is_file():
        raise SystemExit(f"protocol config is missing: {path}")
with initialize_config_dir(
    config_dir=str((root / "configs").resolve()),
    version_base=None,
):
    composed_config_sha256 = {}
    for arm, name in config_names.items():
        rendered = OmegaConf.to_yaml(
            compose(config_name=name),
            resolve=True,
            sort_keys=True,
        )
        composed_config_sha256[arm] = hashlib.sha256(
            rendered.encode("utf-8")
        ).hexdigest()

data_files = [path for path in data_root.rglob("*") if path.is_file()]
code_files = [
    root / "finetune_checkpoint.py",
    root / "evaluate_checkpoint.py",
    root / "pretrain.py",
    root / "drm_optimizers.py",
    root / "puzzle_dataset.py",
    root / "scripts" / "run_clockfilm_memory_architecture_screen.sh",
    root / "scripts" / "run_dense_prior_architecture_screen.sh",
    root / "scripts" / "experiment_runtime_fingerprint.py",
]
for directory in (
    "models",
    "dataset",
    "diffusion",
    "evaluators",
    "utils",
):
    code_files.extend((root / directory).rglob("*.py"))
code_files.extend(config_paths.values())
arms = arms_text.split()
source_families = sorted(
    {
        "clock"
        if arm in {"clockfilm", "clockfilm_attnres", "clockfilm_predictive"}
        else "dense"
        for arm in arms
    }
)
protocol = {
    "schema_version": 2,
    "arms": arms,
    "source_families": source_families,
    "config_names": config_names,
    "composed_config_sha256": composed_config_sha256,
    "model_and_runner_tree_sha256": tree_sha256(code_files, root),
    "dense_source_checkpoint": (
        str(Path(dense_source_text).resolve()) if dense_source_text else None
    ),
    "dense_source_sha256": dense_sha256 or None,
    "clock_source_checkpoint": (
        str(Path(clock_source_text).resolve()) if clock_source_text else None
    ),
    "clock_source_sha256": clock_sha256 or None,
    "data_path": str(data_root),
    "data_tree_sha256": tree_sha256(data_files, data_root),
    "mechanics_batch": int(mechanics_batch),
    "eval_batch": int(eval_batch),
    "stage_steps": [int(stage1), int(stage2)],
    "adapt_epochs": int(adapt_epochs),
    "checkpoint_every": int(checkpoint_every),
    "recovery_keep": int(recovery_keep),
    "run_eval": bool(int(run_eval)),
    "run_live_eval": bool(int(run_live_eval)),
    "optimizer": optimizer,
    "base_lr": float(base_lr),
    "muon_lr": float(muon_lr),
    "muon_momentum": float(muon_momentum),
    "seed": int(seed),
    "runtime_fingerprint": build_runtime_fingerprint(
        root,
        require_muon=optimizer == "muon",
    ),
}
if protocol_path.exists():
    existing = json.loads(protocol_path.read_text(encoding="utf-8"))
    if existing != protocol:
        changed = sorted(
            key
            for key in set(existing) | set(protocol)
            if existing.get(key) != protocol.get(key)
        )
        raise SystemExit(
            "mechanics resume protocol mismatch for "
            f"{protocol_path}; changed fields={changed}. "
            "Choose a new DRM_MEMORY_EXPERIMENT_ID."
        )
else:
    temporary = protocol_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(protocol_path)
print(f"[mechanics] protocol={protocol_path}")
PY
}

run_training_stage() {
  local target="$1" run_root arm config source_checkpoint arm_root
  local checkpoint log_file
  local eval_root metrics_file report_copy
  local live_checkpoint live_eval_root live_metrics_file milestone_live_checkpoint
  run_root="$OUTPUT_ROOT/mechanics/$EXPERIMENT_ID"
  if [[ "$DRY_RUN" == "0" ]]; then
    mkdir -p "$run_root"
    write_or_validate_mechanics_protocol "$run_root"
  else
    echo "[dry-run] validate immutable protocol -> $run_root/protocol.json"
  fi

  for arm in $ARMS; do
    config="$(config_for_arm "$arm")"
    source_checkpoint="$(source_for_arm "$arm")"
    arm_root="$run_root/$arm"
    checkpoint="$arm_root/step_$target"
    log_file="$arm_root/train_to_${target}.log"

    if (( target == STAGE2_STEPS )) \
      && [[ "$DRY_RUN" == "0" && ! -s "$arm_root/step_$STAGE1_STEPS" ]]; then
      echo "pilot1000 requires completed mechanics checkpoint: $arm_root/step_$STAGE1_STEPS" >&2
      exit 1
    fi

    if [[ "$DRY_RUN" == "0" && -s "$checkpoint" ]]; then
      echo "[mechanics] reuse arm=$arm step=$target"
    else
      echo "[mechanics] train arm=$arm target=$target batch=$MECHANICS_BATCH"
      run_logged "$log_file" \
        "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
          --config-name "$config" \
          --checkpoint "$source_checkpoint" \
          --data-path "$DATA_PATH" \
          --output-dir "$arm_root" \
          --adapt-epochs "$ADAPT_EPOCHS" \
          --max-steps "$target" \
          --checkpoint-every "$CHECKPOINT_EVERY" \
          --recovery-keep "$RECOVERY_KEEP" \
          --ema-snapshot-steps "$STAGE1_STEPS" \
          --resume \
          --wandb-mode "$WANDB_MODE" \
          --wandb-run-name "clockfilm_memory_${arm}_${EXPERIMENT_ID}" \
          "global_batch_size=$MECHANICS_BATCH" \
          "run_name=clockfilm_memory_${arm}_${EXPERIMENT_ID}" \
          "${common_overrides[@]}"
      if [[ "$DRY_RUN" == "0" && ! -s "$checkpoint" ]]; then
        echo "training ended without checkpoint: $checkpoint" >&2
        exit 1
      fi
      if [[ "$DRY_RUN" == "0" && -s "$arm_root/finetune_report.json" ]]; then
        mkdir -p "$arm_root/reports"
        report_copy="$arm_root/reports/finetune_report_step_$target.json"
        cp "$arm_root/finetune_report.json" "$report_copy"
      fi
    fi

    # Recovery rotation during a later continuation is allowed to prune the
    # direct training_state_step_N.pt file. Preserve every evaluated milestone
    # outside that glob so queued live-weight ablations remain reproducible.
    live_checkpoint="$arm_root/training_state_step_$target.pt"
    milestone_live_checkpoint="$arm_root/milestones/training_state_step_$target.pt"
    if [[ "$DRY_RUN" == "0" && -s "$live_checkpoint" \
      && ! -s "$milestone_live_checkpoint" ]]; then
      mkdir -p "$arm_root/milestones"
      cp "$live_checkpoint" "$milestone_live_checkpoint"
    fi

    if [[ "$RUN_EVAL" == "1" ]]; then
      eval_root="$arm_root/eval_step_$target"
      metrics_file="$eval_root/step_$target/metrics.json"
      if [[ "$DRY_RUN" == "0" && -s "$metrics_file" ]]; then
        echo "[mechanics] reuse eval arm=$arm step=$target"
      else
        echo "[mechanics] evaluate arm=$arm step=$target batch=$EVAL_BATCH"
        run_logged "$arm_root/eval_step_${target}.log" \
          "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
            --config-name "$config" \
            --checkpoint "$checkpoint" \
            --output-dir "$eval_root" \
            --step "$target" \
            "global_batch_size=$EVAL_BATCH" \
            "data_paths=[$DATA_PATH]" \
            "data_paths_test=[$DATA_PATH]" \
            "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
            "++disable_compile=true"
        if [[ "$DRY_RUN" == "0" && ! -s "$metrics_file" ]]; then
          echo "evaluation ended without metrics: $metrics_file" >&2
          exit 1
        fi
      fi
    fi
    if [[ "$RUN_LIVE_EVAL" == "1" ]]; then
      live_eval_root="$arm_root/eval_live_step_$target"
      live_metrics_file="$live_eval_root/step_$target/metrics.json"
      if [[ "$DRY_RUN" == "0" && ! -s "$live_checkpoint" ]]; then
        echo "live-weight evaluation requires training state: $live_checkpoint" >&2
        exit 1
      fi
      if [[ "$DRY_RUN" == "0" && -s "$live_metrics_file" ]]; then
        echo "[mechanics] reuse live eval arm=$arm step=$target"
      else
        echo "[mechanics] evaluate live weights arm=$arm step=$target batch=$EVAL_BATCH"
        run_logged "$arm_root/eval_live_step_${target}.log" \
          "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
            --config-name "$config" \
            --checkpoint "$live_checkpoint" \
            --output-dir "$live_eval_root" \
            --step "$target" \
            "global_batch_size=$EVAL_BATCH" \
            "data_paths=[$DATA_PATH]" \
            "data_paths_test=[$DATA_PATH]" \
            "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
            "++disable_compile=true"
        if [[ "$DRY_RUN" == "0" && ! -s "$live_metrics_file" ]]; then
          echo "live-weight evaluation ended without metrics: $live_metrics_file" >&2
          exit 1
        fi
      fi
    fi
    write_mechanics_summary "$run_root"
  done
  echo "[mechanics] stage complete target=$target summary=$run_root/summary.tsv"
}

cd "$ROOT_DIR"
echo "[screen] phase=$PHASE dry_run=$DRY_RUN"
echo "[screen] dense_source=$DENSE_SOURCE_CHECKPOINT"
echo "[screen] clock_source=$CLOCK_SOURCE_CHECKPOINT"
echo "[screen] dense_sha256=$DENSE_SOURCE_SHA256"
echo "[screen] clock_sha256=$CLOCK_SOURCE_SHA256"
echo "[screen] data=$DATA_PATH output=$OUTPUT_ROOT arms=$ARMS"

case "$PHASE" in
  speed)
    run_speed
    ;;
  mechanics250)
    run_training_stage "$STAGE1_STEPS"
    ;;
  pilot1000)
    run_training_stage "$STAGE2_STEPS"
    ;;
  all)
    run_speed
    run_training_stage "$STAGE1_STEPS"
    run_training_stage "$STAGE2_STEPS"
    ;;
esac
