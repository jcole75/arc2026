#!/usr/bin/env bash
set -euo pipefail

# Extend each faster parent from its exact mechanics step-1,000 training state
# until its realized GH200 training time is as close as possible to the paired
# candidate's realized 1,000-step time.  Inputs are read-only; every extension
# and evaluation gets a new immutable namespace.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
HELPER="$ROOT_DIR/scripts/clockfilm_memory_compute_match.py"
SCREEN_ROOT="${DRM_MEMORY_OUTPUT_ROOT:-$ROOT_DIR/results/clockfilm_memory_architecture_screen_20260728}"
EXPERIMENT_ID="${DRM_MEMORY_EXPERIMENT_ID:-gh200_seed0}"
MATCH_ID="${DRM_MEMORY_COMPUTE_MATCH_ID:-${EXPERIMENT_ID}_b88_v1}"
MECHANICS_ROOT="${DRM_MEMORY_MECHANICS_ROOT:-$SCREEN_ROOT/mechanics/$EXPERIMENT_ID}"
MATCH_ROOT="${DRM_MEMORY_COMPUTE_MATCH_ROOT:-$SCREEN_ROOT/compute_matched/$MATCH_ID}"
EXPECTED_DATA_PATH="${DRM_MEMORY_COMPUTE_MATCH_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
EXPECTED_BATCH="${DRM_MEMORY_COMPUTE_MATCH_BATCH:-88}"
EVAL_BATCH="${DRM_MEMORY_COMPUTE_MATCH_EVAL_BATCH:-256}"
DRY_RUN="${DRM_DRY_RUN:-0}"
PHASE=""

usage() {
  cat <<'EOF'
Usage:
  run_clockfilm_memory_compute_matched.sh [--dry-run] PHASE

PHASE is one of:
  plan       Validate completed b88 mechanics inputs and print fixed targets.
  run        Freeze the protocol, train/evaluate all three parent extensions,
             and write an immutable summary.
  summary    Validate already-completed extensions and write/reuse the summary.

Pairings:
  attnres step 1,000             vs dense extended from exact step 1,000
  clockfilm_attnres step 1,000   vs ClockFiLM extended from exact step 1,000
  clockfilm_predictive step 1,000 vs ClockFiLM extended from exact step 1,000

Target rule:
  Sum each arm's realized 0->250 and 250->1,000 training seconds.  Extend the
  parent to the nearest integer step implied by its realized seconds/step.

Important environment variables:
  DRM_MEMORY_OUTPUT_ROOT
  DRM_MEMORY_EXPERIMENT_ID              Completed mechanics namespace.
  DRM_MEMORY_COMPUTE_MATCH_ID            New immutable output namespace.
  DRM_MEMORY_COMPUTE_MATCH_DATA_PATH      Must be the small ARC-1 train data.
  DRM_MEMORY_COMPUTE_MATCH_BATCH          Must match mechanics; default 88.
  DRM_MEMORY_COMPUTE_MATCH_EVAL_BATCH     Default 256.

Dry-run validates and plans from real reports but performs no writes, training,
or evaluation.
EOF
}

positive_integer() {
  local label="$1" value="$2"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$label must be a positive integer, found: $value" >&2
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
    printf '[dry-run] new log -> %q\n' "$log_file"
    return 0
  fi
  if [[ -e "$log_file" ]]; then
    echo "refusing to overwrite log: $log_file" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$log_file")"
  "$@" 2>&1 | tee "$log_file"
}

directory_has_entries() {
  local directory="$1"
  [[ -d "$directory" ]] && find "$directory" -mindepth 1 -print -quit | grep -q .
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
    plan|run|summary)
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

if [[ -z "$PHASE" ]]; then
  usage >&2
  exit 2
fi
if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
  echo "DRM_DRY_RUN must be 0 or 1, found: $DRY_RUN" >&2
  exit 2
fi
if [[ ! "$EXPERIMENT_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "unsupported mechanics experiment ID: $EXPERIMENT_ID" >&2
  exit 2
fi
if [[ ! "$MATCH_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "unsupported compute-match ID: $MATCH_ID" >&2
  exit 2
fi
positive_integer "DRM_MEMORY_COMPUTE_MATCH_BATCH" "$EXPECTED_BATCH"
positive_integer "DRM_MEMORY_COMPUTE_MATCH_EVAL_BATCH" "$EVAL_BATCH"

if [[ ! -x "$PYTHON_BIN" ]] && ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "python executable is unavailable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -s "$HELPER" ]]; then
  echo "compute-match helper is missing: $HELPER" >&2
  exit 1
fi

plan_args=(
  "$PYTHON_BIN" "$HELPER" plan
  --repo-root "$ROOT_DIR"
  --mechanics-root "$MECHANICS_ROOT"
  --output-root "$MATCH_ROOT"
  --expected-batch "$EXPECTED_BATCH"
  --expected-data-path "$EXPECTED_DATA_PATH"
  --eval-batch "$EVAL_BATCH"
)
if [[ "$PHASE" == "run" && "$DRY_RUN" == "0" ]]; then
  plan_args+=(--write-protocol)
fi

cd "$ROOT_DIR"
echo "[compute-match] phase=$PHASE dry_run=$DRY_RUN"
echo "[compute-match] mechanics=$MECHANICS_ROOT"
echo "[compute-match] output=$MATCH_ROOT"
echo "[compute-match] small_arc1_data=$EXPECTED_DATA_PATH batch=$EXPECTED_BATCH"
plan_output="$("${plan_args[@]}")"
printf '%s\n' "$plan_output"

if [[ "$PHASE" == "plan" ]]; then
  exit 0
fi

if [[ "$PHASE" == "summary" ]]; then
  summary_command=(
    "$PYTHON_BIN" "$HELPER" summary
    --repo-root "$ROOT_DIR"
    --mechanics-root "$MECHANICS_ROOT"
    --output-root "$MATCH_ROOT"
    --expected-batch "$EXPECTED_BATCH"
    --expected-data-path "$EXPECTED_DATA_PATH"
    --eval-batch "$EVAL_BATCH"
  )
  if [[ "$DRY_RUN" == "1" ]]; then
    print_command "${summary_command[@]}"
  else
    "${summary_command[@]}"
  fi
  exit 0
fi

while IFS=$'\t' read -r \
  comparison candidate_arm parent_arm target_step ideal_target extension_steps \
  candidate_seconds parent_seconds projected_parent_seconds \
  projected_mismatch_seconds parent_state config_name source_checkpoint \
  output_dir eval_dir optimizer lr muon_lr muon_momentum lr_warmup_steps \
  lr_min_ratio seed ema_rate disable_compile data_path mechanics_batch \
  eval_batch adapt_epochs; do
  if [[ -z "$comparison" || "$comparison" == \#* || "$comparison" == "name" ]]; then
    continue
  fi
  if (( target_step <= 1000 )); then
    echo "$comparison did not require an extension (target=$target_step)" >&2
    exit 1
  fi
  if [[ "$mechanics_batch" != "$EXPECTED_BATCH" ]]; then
    echo "$comparison plan batch changed unexpectedly" >&2
    exit 1
  fi

  checkpoint="$output_dir/step_$target_step"
  training_state="$output_dir/training_state_step_$target_step.pt"
  report="$output_dir/finetune_report.json"
  complete_count=0
  [[ -s "$checkpoint" ]] && ((complete_count += 1))
  [[ -s "$training_state" ]] && ((complete_count += 1))
  [[ -s "$report" ]] && ((complete_count += 1))
  if (( complete_count == 3 )); then
    echo "[compute-match] reuse training comparison=$comparison target=$target_step"
  elif (( complete_count != 0 )) || directory_has_entries "$output_dir"; then
    echo "refusing to overwrite partial extension namespace: $output_dir" >&2
    exit 1
  else
    echo "[compute-match] train comparison=$comparison parent=$parent_arm target=$target_step"
    run_logged "$output_dir/train.log" \
      "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$source_checkpoint" \
        --data-path "$data_path" \
        --output-dir "$output_dir" \
        --adapt-epochs "$adapt_epochs" \
        --max-steps "$target_step" \
        --ema-rate "$ema_rate" \
        --checkpoint-every "$target_step" \
        --recovery-keep 1 \
        --resume-from "$parent_state" \
        --wandb-mode disabled \
        --wandb-run-name "clockfilm_compute_match_${comparison}_${MATCH_ID}" \
        "global_batch_size=$mechanics_batch" \
        "run_name=clockfilm_compute_match_${comparison}_${MATCH_ID}" \
        "optimizer=$optimizer" \
        "lr=$lr" \
        "muon_lr=$muon_lr" \
        "muon_momentum=$muon_momentum" \
        "lr_warmup_steps=$lr_warmup_steps" \
        "lr_min_ratio=$lr_min_ratio" \
        "seed=$seed" \
        "++disable_compile=${disable_compile,,}" \
        "save_optimizer_state=false"
    if [[ "$DRY_RUN" == "0" ]] \
      && [[ ! -s "$checkpoint" || ! -s "$training_state" || ! -s "$report" ]]; then
      echo "extension ended without exact final artifacts: $output_dir" >&2
      exit 1
    fi
  fi

  metrics_file="$eval_dir/step_$target_step/metrics.json"
  if [[ -s "$metrics_file" ]]; then
    echo "[compute-match] reuse eval comparison=$comparison target=$target_step"
  elif directory_has_entries "$eval_dir"; then
    echo "refusing to overwrite partial evaluation namespace: $eval_dir" >&2
    exit 1
  else
    echo "[compute-match] evaluate comparison=$comparison target=$target_step"
    run_logged "$output_dir/eval.log" \
      "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$checkpoint" \
        --output-dir "$eval_dir" \
        --step "$target_step" \
        "global_batch_size=$eval_batch" \
        "data_paths=[$data_path]" \
        "data_paths_test=[$data_path]" \
        "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
        "++disable_compile=true"
    if [[ "$DRY_RUN" == "0" && ! -s "$metrics_file" ]]; then
      echo "evaluation ended without metrics: $metrics_file" >&2
      exit 1
    fi
  fi

  echo "[compute-match] planned candidate=$candidate_arm seconds=$candidate_seconds parent_baseline_seconds=$parent_seconds ideal_target=$ideal_target extension_steps=$extension_steps projected_parent_seconds=$projected_parent_seconds projected_mismatch_seconds=$projected_mismatch_seconds"
done <<< "$plan_output"

summary_command=(
  "$PYTHON_BIN" "$HELPER" summary
  --repo-root "$ROOT_DIR"
  --mechanics-root "$MECHANICS_ROOT"
  --output-root "$MATCH_ROOT"
  --expected-batch "$EXPECTED_BATCH"
  --expected-data-path "$EXPECTED_DATA_PATH"
  --eval-batch "$EVAL_BATCH"
)
if [[ "$DRY_RUN" == "1" ]]; then
  print_command "${summary_command[@]}"
else
  "${summary_command[@]}"
  echo "[compute-match] complete summary=$MATCH_ROOT/summary.tsv"
fi
