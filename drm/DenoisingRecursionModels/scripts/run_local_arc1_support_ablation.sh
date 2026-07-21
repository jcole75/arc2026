#!/usr/bin/env bash
set -euo pipefail

# Matched zero-pretraining support-encoder screen on the leakage-safe easy
# ARC-AGI-1 suite. Each arm receives the same number of full-weight TTT
# optimizer steps and the same 32 AIRV views.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_support_ttt2k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
TTT_COMPILE="${DRM_TTT_COMPILE:-1}"
EVAL_COMPILE="${DRM_EVAL_COMPILE:-1}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
cd "$ROOT_DIR"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[local-support] Python is not executable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -s "$SOURCE_ROOT/initialization_manifest.json" ]]; then
  echo "[local-support] initialization manifest is missing: $SOURCE_ROOT" >&2
  exit 1
fi
if [[ ! -s "$DATA_PATH/train/dataset.json" || ! -s "$DATA_PATH/test/dataset.json" ]]; then
  echo "[local-support] dataset is incomplete: $DATA_PATH" >&2
  exit 1
fi

validate_source() {
  local branch="$1" checkpoint="$2" expected_diffmap="$3" expected_pooling="$4"
  "$PYTHON_BIN" - "$branch" "$checkpoint" "$expected_diffmap" "$expected_pooling" <<'PY'
import sys
from pathlib import Path
import torch

branch, path, expected_diffmap, expected_pooling = sys.argv[1:]
checkpoint = Path(path)
assert checkpoint.is_file(), checkpoint
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert int(payload["total_steps"]) == 0
assert payload["optimizer_state_dicts"] == []
initialization = payload["initialization"]
assert initialization["architecture"] == branch
assert int(initialization["optimizer_steps"]) == 0
assert int(initialization["pretraining_examples"]) == 0
arch = payload["config"]["arch"]
assert int(arch["puzzle_emb_ndim"]) == 0
assert bool(arch["support_diffmap"]) is (expected_diffmap == "true")
assert arch["support_pooling"] == expected_pooling
PY
}

validate_adaptation() {
  local report="$1" source_checkpoint="$2" expected_diffmap="$3" expected_pooling="$4"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$report" "$source_checkpoint" "$TTT_STEPS" "$TTT_BATCH_SIZE" \
    "$expected_diffmap" "$expected_pooling" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

(
    report_path,
    source_checkpoint,
    expected_steps,
    expected_batch,
    expected_diffmap,
    expected_pooling,
) = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source_checkpoint
assert int(report["source"]["step"]) == 0
assert int(adaptation["optimizer_steps"]) == int(expected_steps)
assert int(adaptation["global_batch_size"]) == int(expected_batch)
assert bool(config["arch"]["support_diffmap"]) is (expected_diffmap == "true")
assert config["arch"]["support_pooling"] == expected_pooling
assert config["support_context"] is True
assert Path(adaptation["checkpoint"]).is_file()
PY
}

validate_metrics() {
  local metrics="$1" adapted_checkpoint="$2"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$adapted_checkpoint" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

metrics_path, adapted_checkpoint = sys.argv[1:]
payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
assert payload["checkpoint"] == adapted_checkpoint
metrics = payload["metrics"]
for key in (
    "ARC/pass@1",
    "ARC/pass@2",
    "ARC/pass@5",
    "ARC/pass@10",
    "ARC/pass@32",
    "ARC/arc1_easy/pass@1",
    "ARC/arc1_easy/pass@2",
    "ARC/arc1_easy/pass@5",
    "ARC/arc1_easy/pass@10",
    "ARC/arc1_easy/pass@32",
):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
PY
}

run_branch() {
  local branch="$1" config_name="$2" expected_diffmap="$3" expected_pooling="$4"
  local source_checkpoint="$SOURCE_ROOT/$branch/step_0"
  local adapt_dir="$ADAPT_ROOT/$branch"
  local adapted_checkpoint="$adapt_dir/step_${TTT_STEPS}"
  local report="$adapt_dir/finetune_report.json"
  local eval_dir="$GROUP_ROOT/$branch"
  local metrics="$eval_dir/step_${TTT_STEPS}/metrics.json"

  validate_source "$branch" "$source_checkpoint" "$expected_diffmap" "$expected_pooling"

  if validate_metrics "$metrics" "$adapted_checkpoint"; then
    echo "[local-support] branch=$branch already complete metrics=$metrics"
    printf '%s\n' "$metrics" > "$GROUP_ROOT/${branch}_metrics_path.txt"
    return
  fi

  if validate_adaptation \
    "$report" "$source_checkpoint" "$expected_diffmap" "$expected_pooling"; then
    echo "[local-support] branch=$branch reusing adaptation=$adapted_checkpoint"
  else
    if [[ -e "$report" || -e "$adapted_checkpoint" ]]; then
      echo "[local-support] invalid existing adaptation in $adapt_dir" >&2
      exit 1
    fi
    mkdir -p "$adapt_dir"
    ttt_env=(PYTHONPATH="$ROOT_DIR")
    if [[ "$TTT_COMPILE" == "1" ]]; then
      ttt_env+=(
        TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt"
      )
    else
      ttt_env+=(DISABLE_COMPILE=1)
    fi
    echo "[local-support] branch=$branch TTT steps=$TTT_STEPS batch=$TTT_BATCH_SIZE compile=$TTT_COMPILE"
    env -u DISABLE_COMPILE "${ttt_env[@]}" \
      "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$source_checkpoint" \
        --data-path "$DATA_PATH" \
        --output-dir "$adapt_dir" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation \
      "$report" "$source_checkpoint" "$expected_diffmap" "$expected_pooling"
  fi

  eval_env=(PYTHONPATH="$ROOT_DIR")
  if [[ "$EVAL_COMPILE" == "1" ]]; then
    eval_env+=(
      TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/eval"
    )
  else
    eval_env+=(DISABLE_COMPILE=1)
  fi
  echo "[local-support] branch=$branch AIRV-32 batch=$EVAL_BATCH_SIZE compile=$EVAL_COMPILE"
  mkdir -p "$eval_dir"
  env -u DISABLE_COMPILE "${eval_env[@]}" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$config_name" \
      --checkpoint "$adapted_checkpoint" \
      --output-dir "$eval_dir" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
  validate_metrics "$metrics" "$adapted_checkpoint"
  printf '%s\n' "$metrics" > "$GROUP_ROOT/${branch}_metrics_path.txt"
}

echo "[local-support] order=control,diffmap,meanmax,queryattn,diffmap_queryattn"
echo "[local-support] steps=$TTT_STEPS TTT_batch=$TTT_BATCH_SIZE AIRV_views=32 eval_batch=$EVAL_BATCH_SIZE"
run_branch control cfg_local_arc1_easy_support_eval false mean
run_branch diffmap cfg_local_arc1_easy_support_eval_diffmap true mean
run_branch meanmax cfg_local_arc1_easy_support_eval_meanmax false mean_max
run_branch queryattn cfg_local_arc1_easy_support_eval_queryattn false query_attention
run_branch diffmap_queryattn cfg_local_arc1_easy_support_eval_diffmap_queryattn true query_attention

"$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_ROOT" "$SOURCE_ROOT" "$TTT_STEPS" <<'PY'
import json
import os
from pathlib import Path
import sys

group_root = Path(sys.argv[1])
adapt_root = Path(sys.argv[2])
source_root = Path(sys.argv[3])
steps = int(sys.argv[4])
manifest = json.loads(
    (source_root / "initialization_manifest.json").read_text(encoding="utf-8")
)
branches = (
    "control",
    "diffmap",
    "meanmax",
    "queryattn",
    "diffmap_queryattn",
)
rows = []
for branch in branches:
    report = json.loads(
        (adapt_root / branch / "finetune_report.json").read_text(encoding="utf-8")
    )
    metrics_path = Path(
        (group_root / f"{branch}_metrics_path.txt")
        .read_text(encoding="utf-8")
        .strip()
    )
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = evaluation["metrics"]
    rows.append(
        {
            "branch": branch,
            "dense_parameters": manifest["variants"][branch]["dense_parameters"],
            "ttt_steps": report["adaptation"]["optimizer_steps"],
            "ttt_batch_size": report["adaptation"]["global_batch_size"],
            "ttt_seconds": report["runtime_seconds"][
                "training_loop_including_interval_saves"
            ],
            "ttt_steps_per_second": (
                report["adaptation"]["optimizer_steps"]
                / report["runtime_seconds"]["training_loop_including_interval_saves"]
            ),
            "ttt_peak_allocated_gib": report["memory"]["cuda_peak_allocated_gib"],
            "eval_seconds": evaluation["benchmark"]["evaluation_seconds"],
            "eval_peak_allocated_gib": evaluation["benchmark"][
                "cuda_peak_allocated_gib"
            ],
            "pass_at_1": metrics["ARC/arc1_easy/pass@1"],
            "pass_at_2": metrics["ARC/arc1_easy/pass@2"],
            "pass_at_5": metrics["ARC/arc1_easy/pass@5"],
            "pass_at_10": metrics["ARC/arc1_easy/pass@10"],
            "pass_at_32": metrics["ARC/arc1_easy/pass@32"],
            "cell_accuracy": metrics["all"]["accuracy"],
            "metrics_path": str(metrics_path),
        }
    )

ranking = sorted(
    rows,
    key=lambda row: (
        row["pass_at_32"],
        row["pass_at_10"],
        row["pass_at_1"],
        row["cell_accuracy"],
    ),
    reverse=True,
)
summary = {
    "format_version": 1,
    "experiment": "matched_zero_pretraining_support_encoder_screen",
    "selection_suite": (
        "query-blind easy ARC-AGI-1 training subset; engineering signal only"
    ),
    "airv_views": 32,
    "rows": rows,
    "ranking": [row["branch"] for row in ranking],
}
path = group_root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[local-support] complete summary=$GROUP_ROOT/summary.json"
