#!/usr/bin/env bash
set -euo pipefail

# Correct inference-recurrence experiment:
# raw GH200 20k-pretrained weights -> matched local easy24 TTT -> fixed-weight
# AIRV-32 inference recurrence sweep.  This intentionally does not reuse the
# GH200 checkpoints that were already TTT-adapted to ARC-1.5/ARC-2.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$ROOT_DIR/checkpoints/gh200_matrix_w512_pretrain20k_20260720}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
GROUP_ID="${DRM_GROUP_ID:-local_gh200_w512_pretrain20k_ttt12k_recurrence_airv32_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID/adapted}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-12000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-12600}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
# Empty preserves the source model's native recurrence during TTT.  Set to 1
# for the recurrence-free/minimal-loop TTT ablation while retaining the
# checkpoint's trained recurrence as an independently recorded source trait.
TTT_RECURRENCES="${DRM_TTT_RECURRENCES:-}"
INFERENCE_RECURRENCES="${DRM_INFERENCE_RECURRENCES:-1 2 3 4 6 8 12}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
TOKEN_WEIGHT_SHARING="${DRM_TOKEN_WEIGHT_SHARING:-none}"
EVAL_NATIVE_FIRST="${DRM_EVAL_NATIVE_FIRST:-1}"

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT"
exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

model_settings() {
  local trained_cycles="$1"
  case "$trained_cycles" in
    2) CONFIG_NAME=cfg_local_arc1_easy_support_eval_w512_c2 ;;
    4) CONFIG_NAME=cfg_local_arc1_easy_support_eval ;;
    *)
      echo "[corrected-recurrence] unsupported trained recurrence: $trained_cycles" >&2
      return 1
      ;;
  esac
  SOURCE_DIR="$SOURCE_ROOT/w512_c${trained_cycles}"
  SOURCE_CHECKPOINT="$SOURCE_DIR/step_20000"
  SOURCE_CONFIG="$SOURCE_DIR/all_config.yaml"
  ADAPT_DIR="$ADAPT_ROOT/w512_c${trained_cycles}"
  ADAPTED_CHECKPOINT="$ADAPT_DIR/step_${TTT_STEPS}"
  MODEL_ROOT="$GROUP_ROOT/trained_c${trained_cycles}"
}

validate_source() {
  local trained_cycles="$1"
  [[ -s "$SOURCE_CHECKPOINT" && -s "$SOURCE_CONFIG" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$SOURCE_CONFIG" "$trained_cycles" <<'PY'
from pathlib import Path
import sys
import torch
import yaml

checkpoint_path, config_path, trained_cycles = sys.argv[1:]
payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
assert int(payload["step"]) == 20000
assert int(payload["total_steps"]) == 20000
assert len(payload["optimizer_state_dicts"]) == 1
assert int(config["arch"]["hidden_size"]) == 512
assert int(config["arch"]["L_cycles"]) == int(trained_cycles)
assert int(config["arch"]["puzzle_emb_ndim"]) == 0
assert bool(config["support_context"]) is True
PY
}

validate_adaptation() {
  local trained_cycles="$1"
  local expected_ttt_cycles="${TTT_RECURRENCES:-$trained_cycles}"
  local report="$ADAPT_DIR/finetune_report.json"
  [[ -s "$report" && -s "$ADAPTED_CHECKPOINT" ]] || return 1
  "$PYTHON_BIN" - "$report" "$SOURCE_CHECKPOINT" "$trained_cycles" \
    "$expected_ttt_cycles" "$TTT_STEPS" "$TTT_BATCH_SIZE" \
    "$TOKEN_WEIGHT_SHARING" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source, trained_cycles, ttt_cycles, steps, batch, sharing = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 20000
assert int(adaptation["optimizer_steps"]) == int(steps)
assert int(adaptation["global_batch_size"]) == int(batch)
assert int(config["arch"]["hidden_size"]) == 512
assert int(config["arch"]["L_cycles"]) == int(ttt_cycles)
assert config["arch"].get("token_weight_sharing", "none") == sharing
assert Path(adaptation["checkpoint"]).is_file()
PY
}

validate_metrics() {
  local metrics="$1"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$ADAPTED_CHECKPOINT" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
metrics = payload["metrics"]
for key in (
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

write_summary() {
  "$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_ROOT" "$INFERENCE_RECURRENCES" \
    "$TTT_STEPS" "$TTT_BATCH_SIZE" "$EVAL_BATCH_SIZE" \
    "${TTT_RECURRENCES:-native}" "$TOKEN_WEIGHT_SHARING" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
adapt_root = Path(sys.argv[2])
recurrences = [int(value) for value in sys.argv[3].split()]
ttt_steps, ttt_batch, eval_batch = map(int, sys.argv[4:7])
ttt_recurrences = sys.argv[7]
token_weight_sharing = sys.argv[8]
rows = []
adaptation = {}
for trained_cycles in (2, 4):
    report_path = adapt_root / f"w512_c{trained_cycles}" / "finetune_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        adaptation[str(trained_cycles)] = {
            "report_path": str(report_path),
            "training_seconds": report["runtime_seconds"][
                "training_loop_including_interval_saves"
            ],
            "peak_allocated_gib": report["memory"]["cuda_peak_allocated_gib"],
        }
    checkpoint = adapt_root / f"w512_c{trained_cycles}" / f"step_{ttt_steps}"
    for inference_cycles in recurrences:
        path = (
            root
            / f"trained_c{trained_cycles}"
            / f"inference_c{inference_cycles}"
            / f"step_{ttt_steps}"
            / "metrics.json"
        )
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        rows.append(
            {
                "trained_recurrences": trained_cycles,
                "inference_recurrences": inference_cycles,
                "checkpoint": str(checkpoint),
                "metrics_path": str(path),
                "pass@1": metrics["ARC/arc1_easy/pass@1"],
                "pass@2": metrics["ARC/arc1_easy/pass@2"],
                "pass@5": metrics["ARC/arc1_easy/pass@5"],
                "pass@10": metrics["ARC/arc1_easy/pass@10"],
                "pass@32": metrics["ARC/arc1_easy/pass@32"],
                "dense_accuracy": metrics["all"]["accuracy"],
                "lm_loss": metrics["all"]["lm_loss"],
                "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
                "peak_allocated_gib": payload["benchmark"][
                    "cuda_peak_allocated_gib"
                ],
            }
        )
summary = {
    "group_id": root.name,
    "protocol": {
        "source": "raw_GH200_pretraining_checkpoint",
        "source_pretraining_steps": 20000,
        "local_ttt_steps": ttt_steps,
        "local_ttt_batch": ttt_batch,
        "local_ttt_recurrences": (
            ttt_recurrences if ttt_recurrences == "native" else int(ttt_recurrences)
        ),
        "token_weight_sharing": token_weight_sharing,
        "airv_views": 32,
        "denoising_steps": 16,
        "inference_batch": eval_batch,
        "dataset": "arc1_easy24_aug32",
        "inference_recurrence_grid": recurrences,
    },
    "adaptation": adaptation,
    "rows": rows,
}
temporary = root / f".summary.json.tmp-{os.getpid()}"
temporary.write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
os.replace(temporary, root / "summary.json")
PY
}

adapt_model() {
  local trained_cycles="$1"
  if validate_adaptation "$trained_cycles"; then
    echo "[corrected-recurrence] trained_c=$trained_cycles reusing local TTT=$ADAPTED_CHECKPOINT"
    return
  fi
  if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$ADAPTED_CHECKPOINT" ]]; then
    echo "[corrected-recurrence] invalid adaptation artifacts: $ADAPT_DIR" >&2
    exit 1
  fi
  mkdir -p "$ADAPT_DIR"
  local ttt_cycles="${TTT_RECURRENCES:-$trained_cycles}"
  local sharing_overrides=()
  if [[ "$TOKEN_WEIGHT_SHARING" != "none" ]]; then
    sharing_overrides=("+arch.token_weight_sharing=$TOKEN_WEIGHT_SHARING")
  fi
  echo "[corrected-recurrence] trained_c=$trained_cycles starting local TTT=$TTT_STEPS batch=$TTT_BATCH_SIZE recurrence=$ttt_cycles sharing=$TOKEN_WEIGHT_SHARING"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt_c${trained_cycles}" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" \
      --output-dir "$ADAPT_DIR" \
      --adapt-epochs "$TTT_EPOCHS" \
      --max-steps "$TTT_STEPS" \
      --log-every 100 \
      "${sharing_overrides[@]}" \
      "arch.L_cycles=$ttt_cycles" \
      "global_batch_size=$TTT_BATCH_SIZE"
  validate_adaptation "$trained_cycles"
  write_summary
}

run_evaluation() {
  local trained_cycles="$1" inference_cycles="$2"
  local output_dir metrics
  local sharing_overrides=()
  if [[ "$TOKEN_WEIGHT_SHARING" != "none" ]]; then
    sharing_overrides=("+arch.token_weight_sharing=$TOKEN_WEIGHT_SHARING")
  fi
  output_dir="$MODEL_ROOT/inference_c${inference_cycles}"
  metrics="$output_dir/step_${TTT_STEPS}/metrics.json"
  if validate_metrics "$metrics"; then
    echo "[corrected-recurrence] trained_c=$trained_cycles inference_c=$inference_cycles already complete"
    return
  fi
  mkdir -p "$output_dir"
  echo "[corrected-recurrence] trained_c=$trained_cycles inference_c=$inference_cycles AIRV-32 batch=$EVAL_BATCH_SIZE"
  env -u DISABLE_COMPILE \
    PYTHONPATH="$ROOT_DIR" \
    TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/trained_c${trained_cycles}_inference_c${inference_cycles}" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$ADAPTED_CHECKPOINT" \
      --output-dir "$output_dir" \
      "${sharing_overrides[@]}" \
      "arch.L_cycles=$inference_cycles" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
  validate_metrics "$metrics"
  write_summary
}

for trained_cycles in 2 4; do
  model_settings "$trained_cycles"
  validate_source "$trained_cycles"
done

echo "[corrected-recurrence] raw_pretrain=20k local_TTT=${TTT_STEPS}x${TTT_BATCH_SIZE} recurrence=${TTT_RECURRENCES:-native} sharing=$TOKEN_WEIGHT_SHARING"
echo "[corrected-recurrence] trained_models=c2,c4 inference_grid=$INFERENCE_RECURRENCES"
write_summary
for trained_cycles in 2 4; do
  model_settings "$trained_cycles"
  adapt_model "$trained_cycles"

  # Optionally evaluate the source model's native recurrence first as a
  # validity sentinel. Focused ablations can disable this to run only the
  # explicitly requested inference grid.
  if [[ "$EVAL_NATIVE_FIRST" == "1" ]]; then
    run_evaluation "$trained_cycles" "$trained_cycles"
  fi
  for inference_cycles in $INFERENCE_RECURRENCES; do
    if [[ "$inference_cycles" -eq "$trained_cycles" ]]; then
      continue
    fi
    run_evaluation "$trained_cycles" "$inference_cycles"
  done
done
touch "$GROUP_ROOT/done"
echo "[corrected-recurrence] complete summary=$GROUP_ROOT/summary.json"
