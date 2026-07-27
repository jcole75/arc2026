#!/usr/bin/env bash
set -euo pipefail

# Probe the two independent memory envelopes used by the bounded full DRM
# evaluation.  TTT runs real full-weight optimizer updates; inference runs real
# 16-step DRM trajectories over a bounded prefix of the 1,000-view dataset.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:?Set SOURCE_CHECKPOINT}"
DATA_PATH="${DATA_PATH:?Set DATA_PATH}"
PROBE_ROOT="${PROBE_ROOT:?Set PROBE_ROOT}"
TTT_BATCHES="${TTT_BATCHES:-64 96 128 144 160}"
INFER_BATCHES="${INFER_BATCHES:-256 512 1024 1536 1792}"
TTT_PROBE_STEPS="${TTT_PROBE_STEPS:-20}"
TTT_PROBE_EPOCHS="${TTT_PROBE_EPOCHS:-100000}"
TTT_COMPILE="${TTT_COMPILE:-0}"
INFER_PROBE_BATCHES="${INFER_PROBE_BATCHES:-16}"
INFER_SKIP_EVALUATORS="${INFER_SKIP_EVALUATORS:-1}"
PROBE_TIMEOUT="${PROBE_TIMEOUT:-1200}"
RUN_TTT="${RUN_TTT:-1}"
RUN_INFERENCE="${RUN_INFERENCE:-1}"
COMPILE_CACHE="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_drm_batch_probe}"
EVAL_CONFIG_NAME="${DRM_EVAL_CONFIG_NAME:-cfg_full_ttt_airv_eval}"
TTT_HYDRA_OVERRIDES="${TTT_HYDRA_OVERRIDES:-}"
INFER_HYDRA_OVERRIDES="${INFER_HYDRA_OVERRIDES:-}"

read -r -a TTT_OVERRIDE_ARGS <<< "$TTT_HYDRA_OVERRIDES"
read -r -a INFER_OVERRIDE_ARGS <<< "$INFER_HYDRA_OVERRIDES"

mkdir -p "$PROBE_ROOT/ttt" "$PROBE_ROOT/inference"
cd "$ROOT_DIR"

active_eval_pid=""
active_monitor_pid=""
cleanup() {
  if [[ -n "$active_eval_pid" ]] && kill -0 "$active_eval_pid" 2>/dev/null; then
    kill -TERM "$active_eval_pid" 2>/dev/null || true
    wait "$active_eval_pid" 2>/dev/null || true
  fi
  if [[ -n "$active_monitor_pid" ]] && kill -0 "$active_monitor_pid" 2>/dev/null; then
    kill -TERM "$active_monitor_pid" 2>/dev/null || true
    wait "$active_monitor_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

gpu_monitor() {
  local watched_pid="$1" output="$2"
  : > "$output"
  while kill -0 "$watched_pid" 2>/dev/null; do
    nvidia-smi \
      --query-gpu=timestamp,memory.used,utilization.gpu,power.draw \
      --format=csv,noheader,nounits >> "$output" 2>/dev/null || true
    sleep 0.2
  done
}

if [[ "$RUN_TTT" == "1" ]]; then
TTT_ENV_ARGS=()
if [[ "$TTT_COMPILE" == "1" ]]; then
  TTT_ENV_ARGS+=(-u DISABLE_COMPILE)
else
  TTT_ENV_ARGS+=(DISABLE_COMPILE=1)
fi
for batch_size in $TTT_BATCHES; do
  output_dir="$PROBE_ROOT/ttt/batch_$batch_size"
  mkdir -p "$output_dir"
  log_file="$output_dir/probe.log"
  echo "[probe][ttt] batch=$batch_size"
  set +e
  timeout --signal=TERM --kill-after=30 "$PROBE_TIMEOUT" \
    env "${TTT_ENV_ARGS[@]}" PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$EVAL_CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" \
      --output-dir "$output_dir" \
      --adapt-epochs "$TTT_PROBE_EPOCHS" \
      --max-steps "$TTT_PROBE_STEPS" \
      --log-every 1 \
      "global_batch_size=$batch_size" \
      "${TTT_OVERRIDE_ARGS[@]}" \
      > "$log_file" 2>&1
  status=$?
  set -e
  if [[ "$status" -eq 0 && -s "$output_dir/finetune_report.json" ]]; then
    "$PYTHON_BIN" - "$output_dir/finetune_report.json" "$TTT_PROBE_STEPS" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
memory = report["memory"]
runtime = report["runtime_seconds"]
adaptation = report["adaptation"]
expected_steps = int(sys.argv[2])
assert int(adaptation["optimizer_steps"]) == expected_steps, (
    adaptation["optimizer_steps"], expected_steps
)
print(
    "[probe][ttt][ok] "
    f"batch={adaptation['global_batch_size']} "
    f"steps={adaptation['optimizer_steps']} "
    f"peak_allocated_gib={memory['cuda_peak_allocated_gib']:.3f} "
    f"peak_reserved_gib={memory['cuda_peak_reserved_gib']:.3f} "
    f"training_seconds={runtime['training_loop_including_interval_saves']:.3f}"
)
PY
  else
    echo "[probe][ttt][failed] batch=$batch_size status=$status"
    tail -n 30 "$log_file" || true
    rm -f "$output_dir"/step_* "$output_dir"/step_*.tmp-* "$output_dir/latest_checkpoint.json"
    if grep -Eqi 'CUDA.*out of memory|out of memory|CUDA OOM' "$log_file"; then
      echo "[probe][ttt] stopping ascending ladder after CUDA OOM"
      break
    fi
  fi
done
fi

if [[ "$RUN_INFERENCE" == "1" ]]; then
EVALUATOR_ARGS=()
if [[ "$INFER_SKIP_EVALUATORS" == "1" ]]; then
  EVALUATOR_ARGS+=(--skip-evaluators)
fi
for batch_size in $INFER_BATCHES; do
  output_dir="$PROBE_ROOT/inference/batch_$batch_size"
  mkdir -p "$output_dir"
  log_file="$output_dir/probe.log"
  monitor_file="$output_dir/gpu.csv"
  echo "[probe][inference] batch=$batch_size"
  start_ns="$(date +%s%N)"
  set +e
  timeout --signal=TERM --kill-after=30 "$PROBE_TIMEOUT" \
    env -u DISABLE_COMPILE PYTHONPATH="$ROOT_DIR" \
      TORCHINDUCTOR_CACHE_DIR="$COMPILE_CACHE" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$EVAL_CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --output-dir "$output_dir/results" \
      "${EVALUATOR_ARGS[@]}" \
      "global_batch_size=$batch_size" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "max_eval_batches=$INFER_PROBE_BATCHES" \
      "${INFER_OVERRIDE_ARGS[@]}" \
      > "$log_file" 2>&1 &
  eval_pid=$!
  active_eval_pid="$eval_pid"
  gpu_monitor "$eval_pid" "$monitor_file" &
  monitor_pid=$!
  active_monitor_pid="$monitor_pid"
  wait "$eval_pid"
  status=$?
  wait "$monitor_pid" 2>/dev/null || true
  active_eval_pid=""
  active_monitor_pid=""
  set -e
  end_ns="$(date +%s%N)"
  elapsed_seconds="$(awk -v start="$start_ns" -v end="$end_ns" 'BEGIN {printf "%.3f", (end-start)/1000000000}')"
  peak_mib="$(awk -F',' 'BEGIN{m=0} {gsub(/ /,"",$2); if ($2+0>m) m=$2+0} END{print m}' "$monitor_file")"
  if [[ "$status" -eq 0 ]]; then
    report_file="$(find "$output_dir/results" -type f -name metrics.json -print -quit)"
    "$PYTHON_BIN" - "$report_file" "$batch_size" "$INFER_PROBE_BATCHES" "$elapsed_seconds" "$peak_mib" <<'PY'
import json
import sys

path, batch_size, batches, wall_seconds, peak_used_mib = sys.argv[1:]
report = json.load(open(path, encoding="utf-8"))
benchmark = report["benchmark"]
examples = int(batch_size) * int(batches)
seconds = float(benchmark["evaluation_seconds"])
print(
    "[probe][inference][ok] "
    f"batch={batch_size} batches={batches} "
    f"evaluation_seconds={seconds:.3f} "
    f"trajectories_per_second={examples / seconds:.3f} "
    f"peak_allocated_gib={benchmark['cuda_peak_allocated_gib']:.3f} "
    f"peak_reserved_gib={benchmark['cuda_peak_reserved_gib']:.3f} "
    f"wall_seconds={float(wall_seconds):.3f} peak_used_mib={peak_used_mib}"
)
PY
  else
    echo "[probe][inference][failed] batch=$batch_size status=$status elapsed_seconds=$elapsed_seconds peak_used_mib=$peak_mib"
    tail -n 30 "$log_file" || true
  fi
done
fi
