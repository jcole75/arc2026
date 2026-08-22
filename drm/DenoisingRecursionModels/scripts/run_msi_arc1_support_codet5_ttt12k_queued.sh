#!/usr/bin/env bash
set -euo pipefail

# Continue the matched Control64, SE128, and frozen-CodeT5 W512 arms from
# their validated step-2000 optimizer states to step 12000, then run AIRV-32.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-/home/jcole75/arc2026/drm/DenoisingRecursionModels/data/arc1_easy24_aug32}"
EXTERNAL_ROOT="${DRM_EXTERNAL_ROOT:-/mnt/d}"
MODEL_PATH="${DRM_CODET5_MODEL_PATH:-/mnt/d/arc2026-models/codet5_small}"
PREDECESSOR_SESSION="${DRM_PREDECESSOR_SESSION:-drm_codet5_queued}"
PREDECESSOR_ROOT="${DRM_PREDECESSOR_ROOT:-$EXTERNAL_ROOT/arc2026-runs/local_arc1_easy_codet5_support_ttt2k_airv32_seed42}"
SUPPORT_ROOT="${DRM_SUPPORT_ROOT:-$EXTERNAL_ROOT/arc2026-runs/local_arc1_easy_support_channels_ttt2k_airv32_seed42}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_support_codet5_ttt12k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$EXTERNAL_ROOT/arc2026-runs/$GROUP_ID}"
ADAPT_ROOT="$GROUP_ROOT/checkpoints"
RESULT_ROOT="$GROUP_ROOT/results"
QUEUE_ROOT="$GROUP_ROOT/queue"
TARGET_STEPS="${DRM_TTT_MAX_STEPS:-12000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-13000}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-128}"
LOG_EVERY="${DRM_LOG_EVERY:-200}"

declare -A CONFIGS=(
  [codet5_frozen]=cfg_local_arc1_easy_support_eval_codet5
  [control64]=cfg_local_arc1_easy_support_eval
  [se128]=cfg_local_arc1_easy_support_eval_se128
)
declare -A MICROBATCHES=(
  [codet5_frozen]=4
  [control64]=16
  [se128]=16
)
declare -A ACCUMULATIONS=(
  [codet5_frozen]=16
  [control64]=4
  [se128]=4
)
declare -A SOURCES=(
  [codet5_frozen]="$PREDECESSOR_ROOT/sources_seed42/codet5_frozen/step_0"
  [control64]="$SUPPORT_ROOT/sources_seed42/control64/step_0"
  [se128]="$SUPPORT_ROOT/sources_seed42/se128/step_0"
)
declare -A RESUME_STATES=(
  [codet5_frozen]="$PREDECESSOR_ROOT/checkpoints/codet5_frozen/training_state_step_2000.pt"
  [control64]="$SUPPORT_ROOT/checkpoints/control64/training_state_step_2000.pt"
  [se128]="$SUPPORT_ROOT/checkpoints/se128/training_state_step_2000.pt"
)

mkdir -p "$QUEUE_ROOT"
printf '%s\n' "$(date --iso-8601=seconds)" >"$QUEUE_ROOT/QUEUED"
exec >>"$QUEUE_ROOT/worker.log" 2>&1

echo "[12k-queue] waiting for tmux session=$PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do
  sleep 30
done

if [[ ! -s "$PREDECESSOR_ROOT/queue/COMPLETE" || ! -s "$PREDECESSOR_ROOT/results/codet5_frozen/step_2000/metrics.json" ]]; then
  printf '%s\n' "$(date --iso-8601=seconds) predecessor incomplete: $PREDECESSOR_ROOT" >"$QUEUE_ROOT/BLOCKED"
  exit 1
fi

if ! printf '%s  %s\n' \
  "b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62" \
  "$MODEL_PATH/model.safetensors" \
  "e2baea4c9bfcba335e7a684519d9501918a4df4afdd594c2d3e2eecfa7aee84b" \
  "$MODEL_PATH/tokenizer.json" | sha256sum --check --status
then
  printf '%s\n' "$(date --iso-8601=seconds) CodeT5 asset checksum mismatch: $MODEL_PATH" >"$QUEUE_ROOT/BLOCKED"
  exit 1
fi

if ! "$PYTHON_BIN" - \
  "${SOURCES[codet5_frozen]}" "${RESUME_STATES[codet5_frozen]}" 16 \
  "${SOURCES[control64]}" "${RESUME_STATES[control64]}" 4 \
  "${SOURCES[se128]}" "${RESUME_STATES[se128]}" 4 <<'PY'
from pathlib import Path
import sys
import torch

arguments = sys.argv[1:]
for source_text, state_text, accumulation_text in zip(
    arguments[0::3], arguments[1::3], arguments[2::3], strict=True
):
    source = Path(source_text)
    state = Path(state_text)
    assert source.is_file(), source
    assert state.is_file(), state
    payload = torch.load(state, map_location="cpu", weights_only=False)
    assert payload["stage"] == "full_weight_ttt_training_state"
    assert int(payload["step"]) == 2000
    assert int(payload["gradient_accumulation_steps"]) == int(accumulation_text)
    assert Path(payload["source_checkpoint"]) == source
    assert payload["optimizer_state_dicts"]
PY
then
  printf '%s\n' "$(date --iso-8601=seconds) invalid step-2000 resume state" >"$QUEUE_ROOT/BLOCKED"
  exit 1
fi

busy_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
if [[ -n "$busy_processes" ]]; then
  printf '%s\n' "$(date --iso-8601=seconds) GPU remained busy: $busy_processes" >"$QUEUE_ROOT/BLOCKED"
  exit 1
fi

mkdir -p "$ADAPT_ROOT" "$RESULT_ROOT"
printf '%s\n' "$(date --iso-8601=seconds)" >"$QUEUE_ROOT/STARTED"
cd "$ROOT_DIR"

run_arm() {
  local arm="$1"
  local config_name="${CONFIGS[$arm]}"
  local microbatch="${MICROBATCHES[$arm]}"
  local accumulation="${ACCUMULATIONS[$arm]}"
  local source_checkpoint="${SOURCES[$arm]}"
  local resume_state="${RESUME_STATES[$arm]}"
  local adapt_dir="$ADAPT_ROOT/$arm"
  local result_dir="$RESULT_ROOT/$arm"
  local adapted_checkpoint="$adapt_dir/step_${TARGET_STEPS}"
  local metrics="$result_dir/step_${TARGET_STEPS}/metrics.json"

  mkdir -p "$adapt_dir" "$result_dir"
  if [[ ! -s "$adapt_dir/finetune_report.json" || ! -s "$adapted_checkpoint" ]]; then
    echo "[12k] train arm=$arm from=2000 to=$TARGET_STEPS microbatch=$microbatch accumulation=$accumulation"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
      DRM_CODET5_MODEL_PATH="$MODEL_PATH" \
      "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$source_checkpoint" \
        --resume-from "$resume_state" \
        --data-path "$DATA_PATH" \
        --output-dir "$adapt_dir" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TARGET_STEPS" \
        --gradient-accumulation-steps "$accumulation" \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$microbatch" || return $?
  fi

  if [[ ! -s "$metrics" ]]; then
    echo "[12k] evaluate arm=$arm AIRV-32 batch=$EVAL_BATCH_SIZE"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
      DRM_CODET5_MODEL_PATH="$MODEL_PATH" \
      "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$adapted_checkpoint" \
        --output-dir "$result_dir" \
        "global_batch_size=$EVAL_BATCH_SIZE" \
        "data_paths=[$DATA_PATH]" \
        "data_paths_test=[$DATA_PATH]" || return $?
  fi
}

if run_arm codet5_frozen && run_arm control64 && run_arm se128; then
  if ! "$PYTHON_BIN" - "$GROUP_ROOT" "$TARGET_STEPS" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps = int(sys.argv[2])
rows = []
for arm in ("codet5_frozen", "control64", "se128"):
    metrics_path = root / "results" / arm / f"step_{steps}" / "metrics.json"
    report_path = root / "checkpoints" / arm / "finetune_report.json"
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = evaluation["metrics"]
    rows.append(
        {
            "arm": arm,
            "ttt_steps": int(report["adaptation"]["optimizer_steps"]),
            "invocation_optimizer_steps": int(
                report["adaptation"]["invocation_optimizer_steps"]
            ),
            "pass_at_1": metrics["ARC/arc1_easy/pass@1"],
            "pass_at_2": metrics["ARC/arc1_easy/pass@2"],
            "pass_at_5": metrics["ARC/arc1_easy/pass@5"],
            "pass_at_10": metrics["ARC/arc1_easy/pass@10"],
            "pass_at_32": metrics["ARC/arc1_easy/pass@32"],
            "cell_accuracy": metrics["all"]["accuracy"],
            "lm_loss": metrics["all"]["lm_loss"],
            "metrics_path": str(metrics_path),
        }
    )
summary = {
    "format_version": 1,
    "experiment": "w512_support_codet5_ttt12k_airv32",
    "protocol": {
        "dataset": "arc1_easy24_aug32",
        "resumed_from_step": 2000,
        "target_steps": steps,
        "effective_optimizer_batch": 64,
        "airv_views": 32,
    },
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY
  then
    printf '%s\n' "$(date --iso-8601=seconds) summary generation failed" >"$QUEUE_ROOT/FAILED"
    exit 1
  fi
  printf '%s\n' "$(date --iso-8601=seconds) summary=$GROUP_ROOT/summary.json" >"$QUEUE_ROOT/COMPLETE"
else
  status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$QUEUE_ROOT/FAILED"
  exit "$status"
fi
