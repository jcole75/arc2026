#!/usr/bin/env bash
set -euo pipefail

# Evaluate learned controller routing and globally forced routes on the same
# AIRV candidate budget. Each tag is immutable: completed, failed, and
# interrupted policy evaluations are recorded and reused on restart. Select a
# new tag when checkpoints, data, source, or protocol settings change.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
ANALYZER_PATH="$ROOT_DIR/scripts/analyze_routed_loop_forced_route_oracle.py"
PILOT_ROOT="${DRM_ORACLE_PILOT_ROOT:-$ROOT_DIR/results/routed_loop_architecture_screen_20260727/pilot/seed0}"
CHECKPOINT_STEP="${DRM_ORACLE_STEP:-1000}"
DATA_PATH="${DRM_ORACLE_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_ORACLE_OUTPUT_ROOT:-$ROOT_DIR/results/routed_loop_forced_route_oracle_20260727}"
TAG="${DRM_ORACLE_TAG:-primary_seed0_step1000}"

ARMS_TEXT="${DRM_ORACLE_ARMS:-option_critic adaptive_depth branching}"
ROUTES_TEXT="${DRM_ORACLE_ROUTES:-0 1 2 3}"
EVAL_BATCH_SIZE="${DRM_ORACLE_BATCH_SIZE:-264}"
SEED="${DRM_ORACLE_SEED:-0}"
EVAL_SEED="${DRM_ORACLE_EVAL_SEED:-0}"
EXPECTED_TASKS="${DRM_ORACLE_EXPECTED_TASKS:-24}"
EXPECTED_VIEWS="${DRM_ORACLE_EXPECTED_VIEWS:-792}"
TIMEOUT_SECONDS="${DRM_ORACLE_TIMEOUT:-3600}"

usage() {
  cat <<'EOF'
Usage: run_routed_loop_forced_route_oracle.sh

Runs matched AIRV evaluations for learned routing and forced global routes
0..3. Raw predictions, ARC candidate diagnostics, metrics, and a summary TSV
are retained under an immutable run tag.

Default protocol:
  pilot root: results/routed_loop_architecture_screen_20260727/pilot/seed0
  checkpoint: <pilot-root>/<arm>/step_1000
  data:       data/arc1_easy24_aug32
  arms:       option_critic adaptive_depth branching
  routes:     0 1 2 3
  batch:      264 (eight complete ARC tasks per batch)

Supported arms:
  option_critic option_clock_film adaptive_depth branching

Environment variables:
  ROOT_DIR                       Repository root
  PYTHON_BIN                     Python executable
  DRM_ORACLE_PILOT_ROOT          Root containing <arm>/step_<step>
  DRM_ORACLE_STEP                Checkpoint/report step (default: 1000)
  DRM_ORACLE_DATA_PATH           Evaluation dataset
  DRM_ORACLE_OUTPUT_ROOT         Artifact root
  DRM_ORACLE_TAG                 Immutable run tag
  DRM_ORACLE_ARMS                Space-separated selected arms
  DRM_ORACLE_ROUTES              Space-separated forced routes (default: 0..3)
  DRM_ORACLE_BATCH_SIZE          Evaluation batch (default: 264)
  DRM_ORACLE_SEED                Model/config seed
  DRM_ORACLE_EVAL_SEED           Denoising seed
  DRM_ORACLE_EXPECTED_TASKS      Expected ARC task count (default: 24)
  DRM_ORACLE_EXPECTED_VIEWS      Expected raw prediction rows (default: 792)
  DRM_ORACLE_TIMEOUT             Seconds per policy evaluation

Outputs:
  <output-root>/<tag>/manifest.json
  <output-root>/<tag>/<arm>/{learned,forced_route_N}/step_<step>/...
  <output-root>/<tag>/summary.tsv
  <output-root>/<tag>/oracle_analysis.json
  <output-root>/<tag>/oracle_analysis.tsv

The oracle analysis checks raw label/input/puzzle-ID alignment and reports a
hidden-label per-view route oracle. Its candidate-union pass@K diagnostic uses
up to one top-K list per forced route (4K candidates for routes 0..3), so it is
explicitly not budget matched to pass@K.

Completed or failed policy rows are not overwritten. An interrupted nonempty
policy directory is marked immutable-incomplete. Use a new tag to retry failed
or interrupted rows under a changed protocol.
EOF
}

config_for_arm() {
  case "$1" in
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
      echo "unknown routed-loop arm: $1" >&2
      return 2
      ;;
  esac
}

require_positive_integer() {
  local name="$1"
  local value="$2"
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$name must be a positive integer, found: $value" >&2
    exit 2
  fi
}

require_nonnegative_integer() {
  local name="$1"
  local value="$2"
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
  echo "DRM_ORACLE_TAG contains unsupported characters: $TAG" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]] && ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "python executable is unavailable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$ANALYZER_PATH" ]]; then
  echo "forced-route analyzer is unavailable: $ANALYZER_PATH" >&2
  exit 1
fi
if [[ ! -d "$DATA_PATH" ]]; then
  echo "missing evaluation dataset: $DATA_PATH" >&2
  exit 1
fi
for command_name in flock timeout; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "required command is unavailable: $command_name" >&2
    exit 1
  fi
done

require_nonnegative_integer "DRM_ORACLE_STEP" "$CHECKPOINT_STEP"
require_positive_integer "DRM_ORACLE_BATCH_SIZE" "$EVAL_BATCH_SIZE"
require_nonnegative_integer "DRM_ORACLE_SEED" "$SEED"
require_nonnegative_integer "DRM_ORACLE_EVAL_SEED" "$EVAL_SEED"
require_positive_integer "DRM_ORACLE_EXPECTED_TASKS" "$EXPECTED_TASKS"
require_positive_integer "DRM_ORACLE_EXPECTED_VIEWS" "$EXPECTED_VIEWS"
require_positive_integer "DRM_ORACLE_TIMEOUT" "$TIMEOUT_SECONDS"

read -r -a SELECTED_ARMS <<< "$ARMS_TEXT"
read -r -a ROUTES <<< "$ROUTES_TEXT"
if (( ${#SELECTED_ARMS[@]} == 0 )); then
  echo "DRM_ORACLE_ARMS must select at least one arm" >&2
  exit 2
fi
if (( ${#ROUTES[@]} == 0 )); then
  echo "DRM_ORACLE_ROUTES must select at least one route" >&2
  exit 2
fi

declare -A SEEN_ARMS=()
for arm in "${SELECTED_ARMS[@]}"; do
  config_for_arm "$arm" >/dev/null
  if [[ -n "${SEEN_ARMS[$arm]:-}" ]]; then
    echo "duplicate arm in DRM_ORACLE_ARMS: $arm" >&2
    exit 2
  fi
  SEEN_ARMS[$arm]=1
done

declare -A SEEN_ROUTES=()
for route in "${ROUTES[@]}"; do
  require_nonnegative_integer "forced route" "$route"
  if (( route > 3 )); then
    echo "forced routes must be in 0..3, found: $route" >&2
    exit 2
  fi
  if [[ -n "${SEEN_ROUTES[$route]:-}" ]]; then
    echo "duplicate route in DRM_ORACLE_ROUTES: $route" >&2
    exit 2
  fi
  SEEN_ROUTES[$route]=1
done

RUN_ROOT="$OUTPUT_ROOT/$TAG"
MANIFEST_PATH="$RUN_ROOT/manifest.json"
SUMMARY_PATH="$RUN_ROOT/summary.tsv"
mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/.worker.lock"
if ! flock -n 9; then
  echo "another forced-route oracle worker owns tag: $TAG" >&2
  exit 1
fi

cd "$ROOT_DIR"

write_or_validate_manifest() {
  "$PYTHON_BIN" - \
    "$MANIFEST_PATH" \
    "$ROOT_DIR" \
    "$PILOT_ROOT" \
    "$DATA_PATH" \
    "$CHECKPOINT_STEP" \
    "$EVAL_BATCH_SIZE" \
    "$SEED" \
    "$EVAL_SEED" \
    "$EXPECTED_TASKS" \
    "$EXPECTED_VIEWS" \
    "$ARMS_TEXT" \
    "$ROUTES_TEXT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

(
    manifest_text,
    root_text,
    pilot_text,
    data_text,
    step_text,
    batch_text,
    seed_text,
    eval_seed_text,
    expected_tasks_text,
    expected_views_text,
    arms_text,
    routes_text,
) = sys.argv[1:]

manifest_path = Path(manifest_text)
root = Path(root_text).resolve()
pilot_root = Path(pilot_text).resolve()
data_root = Path(data_text).resolve()
step = int(step_text)
arms = arms_text.split()
routes = [int(item) for item in routes_text.split()]
config_names = {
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(tree_root: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    files = sorted(item for item in tree_root.rglob("*") if item.is_file())
    for path in files:
        relative = path.relative_to(tree_root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(path.stat().st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(file_sha256(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest(), len(files)


def source_tree_sha256(source_root: Path) -> tuple[str, int]:
    paths = list(source_root.glob("*.py"))
    for directory, suffix in (
        ("models", ".py"),
        ("dataset", ".py"),
        ("evaluators", ".py"),
        ("configs", ".yaml"),
    ):
        paths.extend((source_root / directory).rglob(f"*{suffix}"))
    paths.extend((source_root / "scripts").glob("run_routed_loop*.sh"))
    paths.append(
        source_root
        / "scripts"
        / "analyze_routed_loop_forced_route_oracle.py"
    )
    files = sorted(path for path in paths if path.is_file())
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(source_root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest(), len(files)


data_hash, data_file_count = tree_sha256(data_root)
source_hash, source_file_count = source_tree_sha256(root)
configs = {}
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    for arm in arms:
        config_name = config_names[arm]
        rendered = OmegaConf.to_yaml(
            compose(config_name=config_name),
            resolve=True,
            sort_keys=True,
        )
        configs[arm] = {
            "name": config_name,
            "sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        }

checkpoints = {}
for arm in arms:
    path = (pilot_root / arm / f"step_{step}").resolve()
    record = {
        "path": str(path),
        "exists": path.is_file(),
        "bytes": None,
        "sha256": None,
    }
    if path.is_file():
        record["bytes"] = path.stat().st_size
        record["sha256"] = file_sha256(path)
    checkpoints[arm] = record

manifest = {
    "schema_version": 1,
    "experiment": "routed_loop_forced_route_oracle",
    "pilot_root": str(pilot_root),
    "checkpoint_step": step,
    "checkpoints": checkpoints,
    "configs": configs,
    "source_tree_sha256": source_hash,
    "source_tree_file_count": source_file_count,
    "data_path": str(data_root),
    "data_tree_sha256": data_hash,
    "data_tree_file_count": data_file_count,
    "arms": arms,
    "policies": ["learned"] + [f"forced_route_{route}" for route in routes],
    "forced_routes": routes,
    "batch_size": int(batch_text),
    "seed": int(seed_text),
    "eval_seed": int(eval_seed_text),
    "expected_tasks": int(expected_tasks_text),
    "expected_views": int(expected_views_text),
    "eval_save_outputs": [
        "preds",
        "labels",
        "inputs",
        "puzzle_identifiers",
    ],
}

if manifest_path.exists():
    prior = json.loads(manifest_path.read_text(encoding="utf-8"))
    if prior != manifest:
        raise SystemExit(
            f"immutable manifest mismatch: {manifest_path}\n"
            "select a new DRM_ORACLE_TAG for changed checkpoints or protocol"
        )
else:
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)
print(f"[route-oracle] manifest={manifest_path}")
PY
}

validate_success() {
  local output_dir="$1"
  local checkpoint="$2"
  local metrics_path="$output_dir/step_$CHECKPOINT_STEP/metrics.json"
  local predictions_path="$output_dir/step_$CHECKPOINT_STEP/predictions/all_preds.pt"
  local diagnostics_path="$output_dir/step_$CHECKPOINT_STEP/evaluators/ARC/candidate_diagnostics.json"
  [[ -s "$metrics_path" && -s "$predictions_path" && -s "$diagnostics_path" ]] ||
    return 1
  "$PYTHON_BIN" - \
    "$metrics_path" \
    "$predictions_path" \
    "$diagnostics_path" \
    "$checkpoint" \
    "$CHECKPOINT_STEP" \
    "$EXPECTED_TASKS" \
    "$EXPECTED_VIEWS" <<'PY'
import json
import math
from pathlib import Path
import sys

import torch

(
    metrics_text,
    predictions_text,
    diagnostics_text,
    checkpoint_text,
    step_text,
    expected_tasks_text,
    expected_views_text,
) = sys.argv[1:]
metrics_path = Path(metrics_text)
predictions_path = Path(predictions_text)
diagnostics_path = Path(diagnostics_text)
payload = json.loads(metrics_path.read_text(encoding="utf-8"))
diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
if Path(payload["checkpoint"]).resolve() != Path(checkpoint_text).resolve():
    raise ValueError("metrics checkpoint does not match the oracle manifest")
if int(payload["step"]) != int(step_text):
    raise ValueError("metrics step does not match the oracle protocol")
metrics = payload["metrics"]
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@32"):
    value = float(metrics[key])
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"invalid {key}: {value}")
for key in ("accuracy", "lm_loss"):
    value = float(metrics["all"][key])
    if not math.isfinite(value):
        raise ValueError(f"invalid all/{key}: {value}")

queries = diagnostics["queries"]
task_names = {str(query["task_name"]) for query in queries}
if len(task_names) != int(expected_tasks_text):
    raise ValueError(
        f"expected {expected_tasks_text} ARC tasks, found {len(task_names)}"
    )
if not {1, 2, 32}.issubset({int(item) for item in diagnostics["pass_Ks"]}):
    raise ValueError("candidate diagnostics do not contain pass@1/2/32")

raw = torch.load(predictions_path, map_location="cpu", weights_only=True)
required = {"preds", "labels", "inputs", "puzzle_identifiers"}
missing = required.difference(raw)
if missing:
    raise ValueError(f"raw predictions are missing keys: {sorted(missing)}")
row_counts = {key: int(raw[key].shape[0]) for key in required}
if len(set(row_counts.values())) != 1:
    raise ValueError(f"raw prediction row counts disagree: {row_counts}")
view_count = next(iter(row_counts.values()))
if view_count != int(expected_views_text):
    raise ValueError(
        f"expected {expected_views_text} raw prediction rows, found {view_count}"
    )
PY
}

record_result() {
  local output_dir="$1"
  local arm="$2"
  local policy="$3"
  local forced_route="$4"
  local checkpoint="$5"
  local status="$6"
  local exit_code="$7"
  local message="$8"
  local result_path="$output_dir/result.json"
  "$PYTHON_BIN" - \
    "$result_path" \
    "$output_dir" \
    "$arm" \
    "$policy" \
    "$forced_route" \
    "$checkpoint" \
    "$CHECKPOINT_STEP" \
    "$status" \
    "$exit_code" \
    "$message" <<'PY'
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

(
    result_text,
    output_text,
    arm,
    policy,
    forced_route_text,
    checkpoint_text,
    step_text,
    status,
    exit_code_text,
    message,
) = sys.argv[1:]
result_path = Path(result_text)
output_dir = Path(output_text).resolve()
step = int(step_text)
metrics_path = output_dir / f"step_{step}" / "metrics.json"
predictions_path = (
    output_dir / f"step_{step}" / "predictions" / "all_preds.pt"
)
diagnostics_path = (
    output_dir
    / f"step_{step}"
    / "evaluators"
    / "ARC"
    / "candidate_diagnostics.json"
)
record = {
    "schema_version": 1,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "arm": arm,
    "policy": policy,
    "forced_route": int(forced_route_text),
    "status": status,
    "exit_code": int(exit_code_text),
    "message": message,
    "checkpoint": str(Path(checkpoint_text).resolve()),
    "step": step,
    "output_dir": str(output_dir),
    "metrics_path": str(metrics_path),
    "raw_predictions_path": str(predictions_path),
    "candidate_diagnostics_path": str(diagnostics_path),
    "accuracy": None,
    "lm_loss": None,
    "pass_at_1": None,
    "pass_at_2": None,
    "pass_at_32": None,
    "pass_at_1_count": None,
    "pass_at_2_count": None,
    "pass_at_32_count": None,
    "task_count": None,
    "evaluation_seconds": None,
}
if status == "ok":
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    task_count = len(
        {str(query["task_name"]) for query in diagnostics["queries"]}
    )
    record.update(
        {
            "accuracy": float(metrics["all"]["accuracy"]),
            "lm_loss": float(metrics["all"]["lm_loss"]),
            "pass_at_1": float(metrics["ARC/pass@1"]),
            "pass_at_2": float(metrics["ARC/pass@2"]),
            "pass_at_32": float(metrics["ARC/pass@32"]),
            "pass_at_1_count": round(
                float(metrics["ARC/pass@1"]) * task_count
            ),
            "pass_at_2_count": round(
                float(metrics["ARC/pass@2"]) * task_count
            ),
            "pass_at_32_count": round(
                float(metrics["ARC/pass@32"]) * task_count
            ),
            "task_count": task_count,
            "evaluation_seconds": float(
                payload.get("benchmark", {}).get(
                    "evaluation_seconds",
                    float("nan"),
                )
            ),
        }
    )
temporary = result_path.with_suffix(".json.tmp")
temporary.write_text(
    json.dumps(record, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
temporary.replace(result_path)
PY
}

result_is_ok() {
  local result_path="$1"
  "$PYTHON_BIN" - "$result_path" <<'PY'
import json
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
raise SystemExit(0 if payload.get("status") == "ok" else 1)
PY
}

directory_nonempty() {
  local directory="$1"
  [[ -d "$directory" ]] &&
    [[ -n "$(find "$directory" -mindepth 1 -print -quit)" ]]
}

run_policy() {
  local arm="$1"
  local config="$2"
  local checkpoint="$3"
  local policy="$4"
  local forced_route="$5"
  local output_dir="$RUN_ROOT/$arm/$policy"
  local result_path="$output_dir/result.json"
  local log_path="$output_dir/evaluate.log"
  local command_status

  if [[ -s "$result_path" ]]; then
    echo "[route-oracle] reuse arm=$arm policy=$policy"
    if result_is_ok "$result_path"; then
      if ! validate_success "$output_dir" "$checkpoint"; then
        echo \
          "[route-oracle] recorded success has invalid artifacts arm=$arm policy=$policy" \
          >&2
        OVERALL_FAILED=1
      fi
    else
      OVERALL_FAILED=1
    fi
    return
  fi

  if validate_success "$output_dir" "$checkpoint"; then
    echo "[route-oracle] recover completed arm=$arm policy=$policy"
    record_result \
      "$output_dir" "$arm" "$policy" "$forced_route" "$checkpoint" \
      "ok" 0 "recovered validated evaluation artifacts"
    return
  fi

  if directory_nonempty "$output_dir"; then
    echo "[route-oracle] preserve interrupted arm=$arm policy=$policy"
    record_result \
      "$output_dir" "$arm" "$policy" "$forced_route" "$checkpoint" \
      "immutable-incomplete" 1 \
      "nonempty policy directory lacked a complete validated artifact set"
    OVERALL_FAILED=1
    return
  fi

  if [[ ! -s "$checkpoint" ]]; then
    mkdir -p "$output_dir"
    echo "[route-oracle] missing checkpoint arm=$arm: $checkpoint"
    record_result \
      "$output_dir" "$arm" "$policy" "$forced_route" "$checkpoint" \
      "missing-checkpoint" 1 "checkpoint is missing or empty"
    OVERALL_FAILED=1
    return
  fi

  mkdir -p "$output_dir"
  echo "[route-oracle] start arm=$arm policy=$policy batch=$EVAL_BATCH_SIZE"
  set +e
  env \
    DISABLE_COMPILE=1 \
    PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    timeout --signal=TERM --kill-after=30 "$TIMEOUT_SECONDS" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$config" \
      --split test \
      --checkpoint "$checkpoint" \
      --output-dir "$output_dir" \
      --step "$CHECKPOINT_STEP" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "seed=$SEED" \
      "eval_seed=$EVAL_SEED" \
      "eval_save_outputs=[preds,labels,inputs,puzzle_identifiers]" \
      "eval_trajectory_mode=off" \
      "++disable_compile=true" \
      "++arch.routed_loop_controller_forced_route=$forced_route" \
      >"$log_path" 2>&1
  command_status=$?
  set -e

  if (( command_status == 0 )) &&
    validate_success "$output_dir" "$checkpoint"; then
    record_result \
      "$output_dir" "$arm" "$policy" "$forced_route" "$checkpoint" \
      "ok" 0 "evaluation completed and artifacts validated"
    echo "[route-oracle] finish arm=$arm policy=$policy"
  else
    if (( command_status == 0 )); then
      record_result \
        "$output_dir" "$arm" "$policy" "$forced_route" "$checkpoint" \
        "invalid-artifacts" 1 \
        "evaluation exited successfully but required artifacts failed validation"
    else
      record_result \
        "$output_dir" "$arm" "$policy" "$forced_route" "$checkpoint" \
        "failed" "$command_status" \
        "evaluate_checkpoint.py exited with status $command_status"
    fi
    echo "[route-oracle] failed arm=$arm policy=$policy status=$command_status"
    tail -n 30 "$log_path" || true
    OVERALL_FAILED=1
  fi
}

write_summary() {
  "$PYTHON_BIN" - "$RUN_ROOT" "$MANIFEST_PATH" "$SUMMARY_PATH" <<'PY'
import json
from pathlib import Path
import sys

run_root = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
summary_path = Path(sys.argv[3])
columns = (
    "arm",
    "policy",
    "forced_route",
    "status",
    "accuracy",
    "lm_loss",
    "pass@1",
    "pass@2",
    "pass@32",
    "pass@1_count",
    "pass@2_count",
    "pass@32_count",
    "task_count",
    "evaluation_seconds",
    "checkpoint",
    "metrics",
    "raw_predictions",
    "candidate_diagnostics",
    "log",
    "message",
)
lines = ["\t".join(columns)]


def render(value, digits=9):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


for arm in manifest["arms"]:
    for policy in manifest["policies"]:
        result_path = run_root / arm / policy / "result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            forced_route = (
                -1
                if policy == "learned"
                else int(policy.removeprefix("forced_route_"))
            )
            output_dir = run_root / arm / policy
            step = int(manifest["checkpoint_step"])
            result = {
                "arm": arm,
                "policy": policy,
                "forced_route": forced_route,
                "status": "missing-result",
                "accuracy": None,
                "lm_loss": None,
                "pass_at_1": None,
                "pass_at_2": None,
                "pass_at_32": None,
                "pass_at_1_count": None,
                "pass_at_2_count": None,
                "pass_at_32_count": None,
                "task_count": None,
                "evaluation_seconds": None,
                "checkpoint": manifest["checkpoints"][arm]["path"],
                "metrics_path": str(output_dir / f"step_{step}" / "metrics.json"),
                "raw_predictions_path": str(
                    output_dir
                    / f"step_{step}"
                    / "predictions"
                    / "all_preds.pt"
                ),
                "candidate_diagnostics_path": str(
                    output_dir
                    / f"step_{step}"
                    / "evaluators"
                    / "ARC"
                    / "candidate_diagnostics.json"
                ),
                "message": "policy evaluation did not produce a result record",
            }
        message = str(result.get("message", "")).replace("\t", " ").replace(
            "\n", " "
        )
        log_path = run_root / arm / policy / "evaluate.log"
        lines.append(
            "\t".join(
                (
                    str(result["arm"]),
                    str(result["policy"]),
                    str(result["forced_route"]),
                    str(result["status"]),
                    render(result.get("accuracy")),
                    render(result.get("lm_loss")),
                    render(result.get("pass_at_1")),
                    render(result.get("pass_at_2")),
                    render(result.get("pass_at_32")),
                    render(result.get("pass_at_1_count"), digits=0),
                    render(result.get("pass_at_2_count"), digits=0),
                    render(result.get("pass_at_32_count"), digits=0),
                    render(result.get("task_count"), digits=0),
                    render(result.get("evaluation_seconds"), digits=6),
                    str(result["checkpoint"]),
                    str(result["metrics_path"]),
                    str(result["raw_predictions_path"]),
                    str(result["candidate_diagnostics_path"]),
                    str(log_path),
                    message,
                )
            )
        )

temporary = summary_path.with_suffix(".tsv.tmp")
temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
temporary.replace(summary_path)
print(f"[route-oracle] summary={summary_path}")
PY
}

write_or_validate_manifest

OVERALL_FAILED=0
for arm in "${SELECTED_ARMS[@]}"; do
  config="$(config_for_arm "$arm")"
  checkpoint="$PILOT_ROOT/$arm/step_$CHECKPOINT_STEP"
  run_policy "$arm" "$config" "$checkpoint" "learned" -1
  for route in "${ROUTES[@]}"; do
    run_policy \
      "$arm" "$config" "$checkpoint" "forced_route_$route" "$route"
  done
done

write_summary
"$PYTHON_BIN" "$ANALYZER_PATH" \
  --run-root "$RUN_ROOT" \
  --manifest "$MANIFEST_PATH"
if (( OVERALL_FAILED != 0 )); then
  echo "[route-oracle] completed with one or more failed/immutable rows" >&2
  exit 1
fi
echo "[route-oracle] complete root=$RUN_ROOT"
