#!/usr/bin/env bash
set -euo pipefail

# Compute-match every selected dense-prior candidate against one exact dense
# continuation from the same completed 250/1,000-step mechanics namespace.
# Distinct candidates that round to the same dense target reuse one control.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
HELPER="$ROOT_DIR/scripts/dense_prior_compute_match.py"
SCREEN_ROOT="${DRM_MEMORY_OUTPUT_ROOT:-$ROOT_DIR/results/dense_prior_architecture_screen_20260728}"
EXPERIMENT_ID="${DRM_MEMORY_EXPERIMENT_ID:-arc1easy24_b88_seed0_dense_prior_v1}"
MATCH_ID="${DRM_DENSE_PRIOR_COMPUTE_MATCH_ID:-${EXPERIMENT_ID}_compute_v1}"
MECHANICS_ROOT="${DRM_MEMORY_MECHANICS_ROOT:-$SCREEN_ROOT/mechanics/$EXPERIMENT_ID}"
MATCH_ROOT="${DRM_DENSE_PRIOR_COMPUTE_MATCH_ROOT:-$SCREEN_ROOT/compute_matched/$MATCH_ID}"
EXPECTED_DATA_PATH="${DRM_DENSE_PRIOR_COMPUTE_MATCH_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
EXPECTED_BATCH="${DRM_DENSE_PRIOR_COMPUTE_MATCH_BATCH:-88}"
EVAL_BATCH="${DRM_DENSE_PRIOR_COMPUTE_MATCH_EVAL_BATCH:-256}"
CANDIDATE_ARMS="${DRM_DENSE_PRIOR_COMPUTE_MATCH_ARMS:-}"
DRY_RUN="${DRM_DRY_RUN:-0}"
PHASE=""

usage() {
  cat <<'EOF'
Usage:
  run_dense_prior_compute_matched.sh [--dry-run] PHASE

PHASE is one of:
  plan       Validate completed mechanics inputs and print fixed targets.
  run        Freeze the protocol, extend/evaluate dense controls, and summarize.
  summary    Validate completed controls and write/reuse pass@1/2/32 summaries.

Target rule:
  Sum each arm's realized 0->250 and 250->1,000 training seconds. For every
  candidate, resume dense from the exact step-1,000 state to the nearest whole
  dense step implied by that candidate's cumulative wall time. A target at or
  below 1,000 reuses the completed dense mechanics result.

Candidate selection:
  DRM_DENSE_PRIOR_COMPUTE_MATCH_ARMS
      Whitespace-separated candidate arms. Default: every non-dense arm in the
      mechanics protocol. Dense is always the shared control.

Namespaces and protocol:
  DRM_MEMORY_OUTPUT_ROOT
  DRM_MEMORY_EXPERIMENT_ID
  DRM_MEMORY_MECHANICS_ROOT
  DRM_DENSE_PRIOR_COMPUTE_MATCH_ID
  DRM_DENSE_PRIOR_COMPUTE_MATCH_ROOT
  DRM_DENSE_PRIOR_COMPUTE_MATCH_DATA_PATH
  DRM_DENSE_PRIOR_COMPUTE_MATCH_BATCH
  DRM_DENSE_PRIOR_COMPUTE_MATCH_EVAL_BATCH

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
  [[ -d "$directory" ]] \
    && find "$directory" -mindepth 1 -print -quit | grep -q .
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
positive_integer "DRM_DENSE_PRIOR_COMPUTE_MATCH_BATCH" "$EXPECTED_BATCH"
positive_integer "DRM_DENSE_PRIOR_COMPUTE_MATCH_EVAL_BATCH" "$EVAL_BATCH"

if [[ ! -x "$PYTHON_BIN" ]] && ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "python executable is unavailable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -s "$HELPER" ]]; then
  echo "compute-match helper is missing: $HELPER" >&2
  exit 1
fi

candidate_args=()
declare -A seen_candidate_arms=()
for arm in $CANDIDATE_ARMS; do
  if [[ ! "$arm" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "unsupported candidate arm: $arm" >&2
    exit 2
  fi
  if [[ -n "${seen_candidate_arms[$arm]:-}" ]]; then
    echo "duplicate candidate arm: $arm" >&2
    exit 2
  fi
  seen_candidate_arms[$arm]=1
  candidate_args+=(--candidate-arm "$arm")
done

plan_args=(
  "$PYTHON_BIN" "$HELPER" plan
  --repo-root "$ROOT_DIR"
  --mechanics-root "$MECHANICS_ROOT"
  --output-root "$MATCH_ROOT"
  --expected-batch "$EXPECTED_BATCH"
  --expected-data-path "$EXPECTED_DATA_PATH"
  --eval-batch "$EVAL_BATCH"
  "${candidate_args[@]}"
)
if [[ "$PHASE" == "run" && "$DRY_RUN" == "0" ]]; then
  plan_args+=(--write-protocol)
fi

cd "$ROOT_DIR"
echo "[dense-compute-match] phase=$PHASE dry_run=$DRY_RUN"
echo "[dense-compute-match] mechanics=$MECHANICS_ROOT"
echo "[dense-compute-match] output=$MATCH_ROOT"
echo "[dense-compute-match] small_arc1_data=$EXPECTED_DATA_PATH batch=$EXPECTED_BATCH"
plan_output="$("${plan_args[@]}")"
printf '%s\n' "$plan_output"

if [[ "$PHASE" == "plan" ]]; then
  exit 0
fi

summary_command=(
  "$PYTHON_BIN" "$HELPER" summary
  --repo-root "$ROOT_DIR"
  --mechanics-root "$MECHANICS_ROOT"
  --output-root "$MATCH_ROOT"
  --expected-batch "$EXPECTED_BATCH"
  --expected-data-path "$EXPECTED_DATA_PATH"
  --eval-batch "$EVAL_BATCH"
  "${candidate_args[@]}"
)
if [[ "$PHASE" == "summary" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    print_command "${summary_command[@]}"
  else
    "${summary_command[@]}"
  fi
  exit 0
fi

declare -A materialized_targets=()
while IFS=$'\t' read -r \
  comparison candidate_arm dense_arm target_step ideal_target extension_steps \
  candidate_compute_seconds dense_compute_seconds projected_dense_compute_seconds \
  projected_compute_mismatch_seconds dense_state config_name source_checkpoint \
  output_dir eval_dir optimizer lr muon_lr muon_momentum lr_warmup_steps \
  lr_min_ratio seed ema_rate disable_compile data_path mechanics_batch \
  eval_batch eval_seed adapt_epochs; do
  if [[ -z "$comparison" || "$comparison" == \#* || "$comparison" == "name" ]]; then
    continue
  fi
  if [[ "$mechanics_batch" != "$EXPECTED_BATCH" ]]; then
    echo "$comparison plan batch changed unexpectedly" >&2
    exit 1
  fi
  if [[ "$dense_arm" != "dense" ]]; then
    echo "$comparison plan changed the dense control unexpectedly" >&2
    exit 1
  fi
  if [[ "$eval_seed" != "1000" ]]; then
    echo "$comparison plan changed the fixed comparison eval seed" >&2
    exit 1
  fi
  if (( target_step == 1000 )); then
    echo "[dense-compute-match] reuse mechanics dense step=1000 candidate=$candidate_arm"
    continue
  fi
  if (( target_step < 1000 || extension_steps <= 0 )); then
    echo "$comparison has invalid dense target=$target_step" >&2
    exit 1
  fi
  if [[ -n "${materialized_targets[$target_step]:-}" ]]; then
    echo "[dense-compute-match] reuse shared target=$target_step candidate=$candidate_arm"
    continue
  fi
  materialized_targets[$target_step]=1

  checkpoint="$output_dir/step_$target_step"
  training_state="$output_dir/training_state_step_$target_step.pt"
  report="$output_dir/finetune_report.json"
  complete_count=0
  [[ -s "$checkpoint" ]] && ((complete_count += 1))
  [[ -s "$training_state" ]] && ((complete_count += 1))
  [[ -s "$report" ]] && ((complete_count += 1))
  if (( complete_count == 3 )); then
    echo "[dense-compute-match] reuse training target=$target_step"
  elif (( complete_count != 0 )) || directory_has_entries "$output_dir"; then
    echo "refusing to overwrite partial extension namespace: $output_dir" >&2
    exit 1
  else
    echo "[dense-compute-match] train dense target=$target_step"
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
        --resume-from "$dense_state" \
        --wandb-mode disabled \
        --wandb-run-name "dense_prior_compute_match_${target_step}_${MATCH_ID}" \
        "global_batch_size=$mechanics_batch" \
        "run_name=dense_prior_compute_match_${target_step}_${MATCH_ID}" \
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
    echo "[dense-compute-match] reuse eval target=$target_step"
  elif directory_has_entries "$eval_dir"; then
    echo "refusing to overwrite partial evaluation namespace: $eval_dir" >&2
    exit 1
  else
    echo "[dense-compute-match] evaluate dense target=$target_step"
    run_logged "$output_dir/eval.log" \
      "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$checkpoint" \
        --output-dir "$eval_dir" \
        --step "$target_step" \
        "global_batch_size=$eval_batch" \
        "data_paths=[$data_path]" \
        "data_paths_test=[$data_path]" \
        "eval_seed=$eval_seed" \
        "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
        "++disable_compile=true"
    if [[ "$DRY_RUN" == "0" && ! -s "$metrics_file" ]]; then
      echo "evaluation ended without metrics: $metrics_file" >&2
      exit 1
    fi
  fi

  echo "[dense-compute-match] planned candidate=$candidate_arm compute_seconds=$candidate_compute_seconds dense_baseline_compute_seconds=$dense_compute_seconds ideal_target=$ideal_target extension_steps=$extension_steps projected_dense_compute_seconds=$projected_dense_compute_seconds projected_compute_mismatch_seconds=$projected_compute_mismatch_seconds"
done <<< "$plan_output"

if [[ "$DRY_RUN" == "1" ]]; then
  print_command "${summary_command[@]}"
else
  "${summary_command[@]}"
  echo "[dense-compute-match] complete summary=$MATCH_ROOT/summary.tsv"
fi
