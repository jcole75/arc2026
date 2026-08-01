#!/usr/bin/env bash
set -euo pipefail

# Eager AIRV inference throughput/memory screen for the matched dense DRM and
# routed-loop controllers.  Custom ARC evaluators are intentionally disabled:
# this measures model inference, not voting/submission aggregation.  Predictions
# and trajectories are not saved.
#
# Every tag is immutable.  Reusing a tag with the same manifest reuses completed
# (or failed) per-arm/per-batch result records.  A nonempty interrupted attempt
# is marked immutable-incomplete and is never overwritten; select a new tag to
# retry it.  OOMs, timeouts, and ordinary command failures are recorded and the
# screen continues with the remaining settings.
#
# Typical use:
#   scripts/run_routed_loop_airv_speed_screen.sh
#   DRM_AIRV_TAG=gh200_eager_v1 \
#     DRM_AIRV_BATCHES="64 88 128 192 256" \
#     DRM_AIRV_MAX_EVAL_BATCHES=4 \
#     scripts/run_routed_loop_airv_speed_screen.sh

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
DEFAULT_SOURCE_CHECKPOINT="$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720/w512_c2/step_20000"
SOURCE_CHECKPOINT="${DRM_AIRV_SOURCE_CHECKPOINT:-${DRM_SOURCE_CHECKPOINT:-$DEFAULT_SOURCE_CHECKPOINT}}"
DATA_PATH="${DRM_AIRV_DATA_PATH:-${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}}"
OUTPUT_ROOT="${DRM_AIRV_OUTPUT_ROOT:-$ROOT_DIR/results/routed_loop_airv_speed_screen_20260727}"

ARMS="${DRM_AIRV_ARMS:-dense option_critic option_clock_film adaptive_depth branching}"
BATCHES="${DRM_AIRV_BATCHES:-64 88 128 192 256}"
MAX_EVAL_BATCHES="${DRM_AIRV_MAX_EVAL_BATCHES:-4}"
TIMEOUT_SECONDS="${DRM_AIRV_TIMEOUT:-900}"
TAG="${DRM_AIRV_TAG:-$(date +%Y%m%d_%H%M%S)}"
SEED="${DRM_AIRV_SEED:-0}"
EVAL_SEED="${DRM_AIRV_EVAL_SEED:-0}"

usage() {
  cat <<'EOF'
Usage: run_routed_loop_airv_speed_screen.sh

Runs eager inference benchmarks for:
  dense option_critic option_clock_film adaptive_depth branching

Key environment variables:
  PYTHON_BIN                     Python executable
  DRM_AIRV_SOURCE_CHECKPOINT     Width-512/c2 source checkpoint
  DRM_AIRV_DATA_PATH             Dataset (default: data/arc1_easy24_aug32)
  DRM_AIRV_OUTPUT_ROOT           Artifact root
  DRM_AIRV_TAG                   Immutable attempt-group tag
  DRM_AIRV_ARMS                  Arms to run
  DRM_AIRV_BATCHES               Default: "64 88 128 192 256"
  DRM_AIRV_MAX_EVAL_BATCHES      Default: 4
  DRM_AIRV_TIMEOUT               Seconds per attempt; default: 900
  DRM_AIRV_SEED                  Model/config seed; default: 0
  DRM_AIRV_EVAL_SEED             Denoising evaluation seed; default: 0

The summary is written to:
  <output-root>/<tag>/summary.tsv
EOF
}

config_for_arm() {
  case "$1" in
    dense)
      printf '%s\n' "cfg_local_arc1_easy_support_eval_w512_c2"
      ;;
    option_critic)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_option_critic_eval"
      ;;
    option_clock_film)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_option_clock_film_eval"
      ;;
    adaptive_depth)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_adaptive_depth_eval"
      ;;
    branching)
      printf '%s\n' \
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_branching_eval"
      ;;
    *)
      echo "unknown arm: $1" >&2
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

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
if (( $# != 0 )); then
  usage >&2
  exit 2
fi
if [[ ! "$TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "DRM_AIRV_TAG must contain only letters, digits, dot, underscore, or dash" >&2
  exit 2
fi
if [[ ! -s "$SOURCE_CHECKPOINT" ]]; then
  echo "missing source checkpoint: $SOURCE_CHECKPOINT" >&2
  exit 1
fi
if [[ ! -d "$DATA_PATH" ]]; then
  echo "missing data directory: $DATA_PATH" >&2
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

require_positive_integer "DRM_AIRV_MAX_EVAL_BATCHES" "$MAX_EVAL_BATCHES"
require_positive_integer "DRM_AIRV_TIMEOUT" "$TIMEOUT_SECONDS"
require_nonnegative_integer "DRM_AIRV_SEED" "$SEED"
require_nonnegative_integer "DRM_AIRV_EVAL_SEED" "$EVAL_SEED"

declare -A seen_arms=()
declare -A seen_batches=()
for arm in $ARMS; do
  config_for_arm "$arm" >/dev/null
  if [[ -n "${seen_arms[$arm]:-}" ]]; then
    echo "duplicate arm in DRM_AIRV_ARMS: $arm" >&2
    exit 2
  fi
  seen_arms[$arm]=1
done
if (( ${#seen_arms[@]} == 0 )); then
  echo "DRM_AIRV_ARMS must not be empty" >&2
  exit 2
fi
for batch in $BATCHES; do
  require_positive_integer "AIRV batch" "$batch"
  if [[ -n "${seen_batches[$batch]:-}" ]]; then
    echo "duplicate batch in DRM_AIRV_BATCHES: $batch" >&2
    exit 2
  fi
  seen_batches[$batch]=1
done
if (( ${#seen_batches[@]} == 0 )); then
  echo "DRM_AIRV_BATCHES must not be empty" >&2
  exit 2
fi

checkpoint_name="$(basename "${SOURCE_CHECKPOINT%/}")"
if [[ "$checkpoint_name" =~ ^step_([0-9]+)$ ]]; then
  REPORT_STEP="${DRM_AIRV_REPORT_STEP:-${BASH_REMATCH[1]}}"
else
  REPORT_STEP="${DRM_AIRV_REPORT_STEP:-0}"
fi
require_nonnegative_integer "DRM_AIRV_REPORT_STEP" "$REPORT_STEP"

cd "$ROOT_DIR"
RUN_ROOT="$OUTPUT_ROOT/$TAG"
MANIFEST_PATH="$RUN_ROOT/manifest.json"
SUMMARY_PATH="$RUN_ROOT/summary.tsv"
mkdir -p "$RUN_ROOT"

# The manifest prevents a reused tag from silently mixing checkpoints,
# datasets, seeds, batches, or controller sets.  It is written atomically.
"$PYTHON_BIN" - \
  "$MANIFEST_PATH" \
  "$SOURCE_CHECKPOINT" \
  "$DATA_PATH" \
  "$ARMS" \
  "$BATCHES" \
  "$MAX_EVAL_BATCHES" \
  "$TIMEOUT_SECONDS" \
  "$SEED" \
  "$EVAL_SEED" \
  "$REPORT_STEP" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

(
    manifest_text,
    checkpoint_text,
    data_text,
    arms_text,
    batches_text,
    max_batches_text,
    timeout_text,
    seed_text,
    eval_seed_text,
    report_step_text,
) = sys.argv[1:]
manifest_path = Path(manifest_text)
checkpoint = Path(checkpoint_text).resolve()
data_path = Path(data_text).resolve()
source_root = Path.cwd().resolve()
configs = {
    "dense": "cfg_local_arc1_easy_support_eval_w512_c2",
    "option_critic": (
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_option_critic_eval"
    ),
    "option_clock_film": (
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_option_clock_film_eval"
    ),
    "adaptive_depth": (
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_adaptive_depth_eval"
    ),
    "branching": (
        "cfg_local_arc1_easy_support_w512_c2_routed_loop_branching_eval"
    ),
}

def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def source_tree_sha256(root):
    digest = hashlib.sha256()
    paths = list(root.glob("*.py"))
    for directory, suffix in (
        ("models", ".py"),
        ("dataset", ".py"),
        ("evaluators", ".py"),
        ("configs", ".yaml"),
    ):
        paths.extend((root / directory).rglob(f"*{suffix}"))
    paths.extend((root / "scripts").glob("run_routed_loop*.sh"))
    files = sorted(path for path in paths if path.is_file())
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest(), len(files)

checkpoint_stat = checkpoint.stat()
source_tree_hash, source_file_count = source_tree_sha256(source_root)
manifest = {
    "schema_version": 1,
    "benchmark": "routed_loop_airv_eager_speed",
    "source_checkpoint": str(checkpoint),
    "source_checkpoint_size": checkpoint_stat.st_size,
    "source_checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
    "data_path": str(data_path),
    "source_tree_sha256": source_tree_hash,
    "source_tree_file_count": source_file_count,
    "arms": arms_text.split(),
    "batches": [int(item) for item in batches_text.split()],
    "configs": {arm: configs[arm] for arm in arms_text.split()},
    "max_eval_batches": int(max_batches_text),
    "timeout_seconds": int(timeout_text),
    "seed": int(seed_text),
    "eval_seed": int(eval_seed_text),
    "report_step": int(report_step_text),
    "eager": True,
    "skip_evaluators": True,
    "eval_save_outputs": [],
    "eval_trajectory_mode": "off",
    "split": "test",
}
if manifest_path.exists():
    prior = json.loads(manifest_path.read_text(encoding="utf-8"))
    if prior != manifest:
        print(
            f"immutable tag manifest mismatch: {manifest_path}\n"
            "select a new DRM_AIRV_TAG for changed settings",
            file=sys.stderr,
        )
        raise SystemExit(2)
else:
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, manifest_path)
PY

printf '%s\n' \
  $'arm\tbatch\tstatus\tseconds\tplanned_views\tprocessed_views\texamples_per_second\tpeak_allocated_gib\tpeak_reserved_gib\treport\tlog' \
  > "$SUMMARY_PATH"

write_result() {
  local result_path="$1" report_path="$2" log_path="$3"
  local arm="$4" batch="$5" status="$6" wall_seconds="$7"
  "$PYTHON_BIN" - \
    "$result_path" \
    "$report_path" \
    "$log_path" \
    "$arm" \
    "$batch" \
    "$status" \
    "$wall_seconds" <<'PY'
import json
import os
from pathlib import Path
import re
import sys

(
    result_text,
    report_text,
    log_text,
    arm,
    batch,
    status,
    wall_seconds_text,
) = sys.argv[1:]
result_path = Path(result_text)
report_path = Path(report_text)
log_path = Path(log_text)
seconds = float(wall_seconds_text)
planned_views = None
processed_views = None

if log_path.is_file():
    contents = log_path.read_text(encoding="utf-8", errors="replace")
    plans = re.findall(
        r"\[eval\] plan batches=\d+ views=(\d+) batch_size=\d+",
        contents,
    )
    progress = re.findall(
        r"\[eval\] completed test batch \d+/\d+ \| views=(\d+)/(\d+)",
        contents,
    )
    if plans:
        planned_views = int(plans[-1])
    if progress:
        processed_views = int(progress[-1][0])
        if planned_views is None:
            planned_views = int(progress[-1][1])

peak_allocated = None
peak_reserved = None
if report_path.is_file():
    report = json.loads(report_path.read_text(encoding="utf-8"))
    benchmark = report.get("benchmark", {})
    if "evaluation_seconds" in benchmark:
        seconds = float(benchmark["evaluation_seconds"])
    if "cuda_peak_allocated_gib" in benchmark:
        peak_allocated = float(benchmark["cuda_peak_allocated_gib"])
    if "cuda_peak_reserved_gib" in benchmark:
        peak_reserved = float(benchmark["cuda_peak_reserved_gib"])

examples_per_second = None
if processed_views is not None and seconds > 0:
    examples_per_second = processed_views / seconds

def render(value, digits=6):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)

fields = (
    arm,
    batch,
    status,
    render(seconds),
    render(planned_views),
    render(processed_views),
    render(examples_per_second),
    render(peak_allocated),
    render(peak_reserved),
    str(report_path),
    str(log_path),
)
temporary = result_path.with_suffix(".tsv.tmp")
temporary.write_text("\t".join(fields) + "\n", encoding="utf-8")
os.replace(temporary, result_path)
PY
}

for arm in $ARMS; do
  config="$(config_for_arm "$arm")"
  for batch in $BATCHES; do
    output_dir="$RUN_ROOT/$arm/batch_$batch"
    log_path="$output_dir/evaluate.log"
    report_path="$output_dir/step_$REPORT_STEP/metrics.json"
    result_path="$output_dir/result.tsv"

    if [[ -s "$result_path" ]]; then
      echo "[airv-speed] reuse arm=$arm batch=$batch"
      cat "$result_path" >> "$SUMMARY_PATH"
      continue
    fi
    if [[ -s "$report_path" ]]; then
      echo "[airv-speed] recover completed arm=$arm batch=$batch"
      write_result \
        "$result_path" "$report_path" "$log_path" \
        "$arm" "$batch" "ok" "0"
      cat "$result_path" >> "$SUMMARY_PATH"
      continue
    fi
    if [[ -d "$output_dir" ]] && \
      find "$output_dir" -mindepth 1 -print -quit | grep -q .; then
      echo "[airv-speed] preserve incomplete arm=$arm batch=$batch"
      write_result \
        "$result_path" "$report_path" "$log_path" \
        "$arm" "$batch" "immutable-incomplete" "0"
      cat "$result_path" >> "$SUMMARY_PATH"
      continue
    fi

    mkdir -p "$output_dir"
    echo "[airv-speed] arm=$arm batch=$batch max_batches=$MAX_EVAL_BATCHES"
    start_ns="$(date +%s%N)"
    set +e
    DISABLE_COMPILE=1 timeout --signal=TERM --kill-after=30 \
      "$TIMEOUT_SECONDS" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$config" \
        --split test \
        --checkpoint "$SOURCE_CHECKPOINT" \
        --output-dir "$output_dir" \
        --step "$REPORT_STEP" \
        --skip-evaluators \
        "data_paths=['$DATA_PATH']" \
        "data_paths_test=['$DATA_PATH']" \
        "global_batch_size=$batch" \
        "max_eval_batches=$MAX_EVAL_BATCHES" \
        "eval_save_outputs=[]" \
        "eval_trajectory_mode=off" \
        "seed=$SEED" \
        "eval_seed=$EVAL_SEED" \
        > "$log_path" 2>&1
    command_status=$?
    set -e
    end_ns="$(date +%s%N)"
    wall_seconds="$(
      "$PYTHON_BIN" - "$start_ns" "$end_ns" <<'PY'
import sys
print(f"{(int(sys.argv[2]) - int(sys.argv[1])) / 1e9:.6f}")
PY
    )"

    if (( command_status == 0 )) && [[ -s "$report_path" ]]; then
      status="ok"
    elif grep -Eqi \
      'out of memory|OutOfMemoryError|CUDA error: out of memory' \
      "$log_path"; then
      status="oom"
    elif (( command_status == 124 || command_status == 137 )); then
      status="timeout"
    elif (( command_status == 0 )); then
      status="failed:missing-report"
    else
      status="failed:$command_status"
    fi

    if find "$output_dir" -type f \
      \( -name 'all_preds.pt' -o -name '*trajectory*.pt' \) \
      -print -quit | grep -q .; then
      status="failed:unexpected-saved-predictions"
    fi

    write_result \
      "$result_path" "$report_path" "$log_path" \
      "$arm" "$batch" "$status" "$wall_seconds"
    cat "$result_path" >> "$SUMMARY_PATH"

    if [[ "$status" != "ok" ]]; then
      echo "[airv-speed][$status] arm=$arm batch=$batch"
      tail -n 20 "$log_path" || true
    fi
  done
done

echo "[airv-speed] summary: $SUMMARY_PATH"
