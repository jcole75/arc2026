#!/usr/bin/env bash
set -euo pipefail

# Comparable local R²LM architecture test:
# zero-step initialization -> 24k full-weight training on the same 24-task
# ARC-1 easy slice used by prior local screens -> AIRV-32 at EMA steps 12k/24k.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_r2lm_full_ttt24k_airv32_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$CHECKPOINT_ROOT/sources}"
SOURCE_CHECKPOINT="$SOURCE_ROOT/r2lm_full/step_0"
ADAPT_DIR="${DRM_ADAPT_DIR:-$CHECKPOINT_ROOT/adapted/r2lm_full}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
CONFIG_NAME="cfg_local_arc1_easy_support_r2lm_full_eval"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-24000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-80}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-256}"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-r2lm-full-w512-c4-tiedtokens-arc1easy-ttt24k-airv32}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-r2lmfullarc1easy24k20260720}"
FINAL_CHECKPOINT="$ADAPT_DIR/step_$TTT_STEPS"

mkdir -p "$GROUP_ROOT" "$CHECKPOINT_ROOT" "$GROUP_ROOT/.locks"
exec 9>"$GROUP_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[r2lm-easy] another worker already owns $GROUP_ROOT" >&2
  exit 1
fi
exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[r2lm-easy] Python is not executable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -s "$DATA_PATH/train/dataset.json" || ! -s "$DATA_PATH/test/dataset.json" ]]; then
  echo "[r2lm-easy] dataset is incomplete: $DATA_PATH" >&2
  exit 1
fi

validate_source() {
  [[ -s "$SOURCE_CHECKPOINT" && -s "$SOURCE_ROOT/initialization_manifest.json" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$SOURCE_ROOT/initialization_manifest.json" "$DATA_PATH" <<'PY'
import json
from pathlib import Path
import sys
import torch

checkpoint, manifest_path, data_path = map(Path, sys.argv[1:])
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
config, arch = payload["config"], payload["config"]["arch"]
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0 and int(payload["total_steps"]) == 0
assert payload["optimizer_state_dicts"] == []
assert Path(manifest["data_path"]) == data_path
assert manifest["variants"]["r2lm_full"]["checkpoint"] == str(checkpoint)
assert int(arch["hidden_size"]) == 512 and int(arch["L_cycles"]) == 4
assert int(arch["routed_num_experts"]) == 7
assert arch["routed_expert_weight_sharing"] is False
assert arch["token_weight_sharing"] == "input_label_output"
assert config["support_context"] is True
assert int(config["routed_tournament_interval"]) == 32
assert int(config["routed_tournament_warmup_steps"]) == 2000
PY
}

validate_adaptation() {
  [[ -s "$FINAL_CHECKPOINT" && -s "$ADAPT_DIR/step_12000" && -s "$ADAPT_DIR/finetune_report.json" ]] || return 1
  "$PYTHON_BIN" - "$ADAPT_DIR/finetune_report.json" "$SOURCE_CHECKPOINT" "$TTT_STEPS" "$TTT_BATCH_SIZE" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
source = sys.argv[2]
steps, batch = map(int, sys.argv[3:5])
adaptation = report["adaptation"]
config, arch = adaptation["config"], adaptation["config"]["arch"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 0
assert int(adaptation["optimizer_steps"]) == steps
assert int(adaptation["global_batch_size"]) == batch
assert int(arch["routed_num_experts"]) == 7
assert arch["token_weight_sharing"] == "input_label_output"
assert int(config["routed_tournament_interval"]) == 32
assert any(int(item["optimizer_step"]) == 12000 for item in adaptation["snapshots"])
assert report["wandb"]["mode"] == "online"
PY
}

metrics_path() {
  local step="$1"
  printf '%s/ema_step_%s/step_%s/metrics.json\n' "$GROUP_ROOT" "$step" "$step"
}

validate_metrics() {
  local step="$1" checkpoint="$ADAPT_DIR/step_$1" metrics
  metrics="$(metrics_path "$step")"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$checkpoint" <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
for key in (
    "ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32",
    "ARC/arc1_easy/pass@1", "ARC/arc1_easy/pass@32",
):
    assert math.isfinite(float(payload["metrics"][key])), key
assert math.isfinite(float(payload["metrics"]["all"]["accuracy"]))
PY
}

write_protocol() {
  "$PYTHON_BIN" - "$GROUP_ROOT/protocol.json" "$SOURCE_CHECKPOINT" "$DATA_PATH" \
    "$TTT_BATCH_SIZE" "$EVAL_BATCH_SIZE" "$WANDB_PROJECT" "$WANDB_RUN_NAME" "$WANDB_RUN_ID" <<'PY'
import json, os
from pathlib import Path
import sys

output, source, data = map(Path, sys.argv[1:4])
train_batch, eval_batch = map(int, sys.argv[4:6])
project, run_name, run_id = sys.argv[6:9]
payload = {
    "group_id": output.parent.name,
    "comparison": {
        "suite": "arc1_easy24_aug32",
        "prior_random_init_control_step12000": {"pass@1": 6 / 24, "pass@32": 8 / 24},
        "note": "R2LM also ties token matrices, so this is a bundled architecture comparison rather than a one-variable ablation",
    },
    "model": {
        "architecture": "R2LM full eight-block", "width": 512,
        "trained_recurrences": 4, "stored_blocks": 8, "active_blocks": 2,
        "optional_experts": 7, "token_weight_sharing": "input_label_output",
    },
    "source": {"checkpoint": str(source), "seed": 42, "optimizer_steps": 0},
    "training": {
        "optimizer_steps": 24000, "batch_size": train_batch, "ema": 0.999,
        "router_bootstrap_steps": 2000, "tournament_interval": 32,
        "recovery_checkpoint_interval": 1000, "ema_evaluation_steps": [12000, 24000],
    },
    "evaluation": {
        "dataset": str(data), "parent_tasks": 24, "views_per_parent": 32,
        "denoising_steps": 16, "batch_size": eval_batch,
    },
    "wandb": {"mode": "online", "project": project, "run_name": run_name, "run_id": run_id},
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY
}

write_summary() {
  "$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_DIR/finetune_report.json" "$(metrics_path 12000)" "$(metrics_path 24000)" <<'PY'
import json, os
from pathlib import Path
import sys

root, report_path, metrics12_path, metrics24_path = map(Path, sys.argv[1:])
report = json.loads(report_path.read_text(encoding="utf-8"))
rows = []
for step, path in ((12000, metrics12_path), (24000, metrics24_path)):
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    rows.append({
        "step": step, "metrics_path": str(path),
        "pass@1": metrics["ARC/arc1_easy/pass@1"],
        "pass@2": metrics["ARC/arc1_easy/pass@2"],
        "pass@5": metrics["ARC/arc1_easy/pass@5"],
        "pass@10": metrics["ARC/arc1_easy/pass@10"],
        "pass@32": metrics["ARC/arc1_easy/pass@32"],
        "dense_accuracy": metrics["all"]["accuracy"],
        "evaluation_seconds": payload["benchmark"]["evaluation_seconds"],
    })
summary = {
    "group_id": root.name, "protocol_path": str(root / "protocol.json"),
    "training_report": str(report_path), "training_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
    "wandb": report["wandb"], "rows": rows,
}
temporary = root / f".summary.json.tmp-{os.getpid()}"
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, root / "summary.json")
PY
}

echo "[r2lm-easy] $(date -Is) group=$GROUP_ID"
echo "[r2lm-easy] train=${TTT_STEPS}x${TTT_BATCH_SIZE} EMA_eval=12000,24000 AIRV=32x24 batch=$EVAL_BATCH_SIZE"
echo "[r2lm-easy] wandb=online project=$WANDB_PROJECT name=$WANDB_RUN_NAME id=$WANDB_RUN_ID"

if ! validate_source; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "[r2lm-easy] invalid existing source tree: $SOURCE_ROOT" >&2
    exit 1
  fi
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" initialize_untrained_support_variants.py \
      --data-path "$DATA_PATH" --output-root "$SOURCE_ROOT" \
      --variant "r2lm_full=$CONFIG_NAME" --seed 42 --global-batch-size 32
  validate_source
fi
write_protocol

if validate_adaptation; then
  echo "[r2lm-easy] reusing validated training artifacts"
else
  if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$FINAL_CHECKPOINT" ]]; then
    echo "[r2lm-easy] invalid completed adaptation artifacts in $ADAPT_DIR" >&2
    exit 1
  fi
  mkdir -p "$ADAPT_DIR"
  echo "[r2lm-easy] $(date -Is) starting/resuming training"
  env DISABLE_COMPILE=1 WANDB_MODE=online PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" --output-dir "$ADAPT_DIR" \
      --adapt-epochs 24000 --max-steps "$TTT_STEPS" --log-every 100 \
      --checkpoint-every 1000 --recovery-keep 2 --ema-snapshot-every 12000 \
      --resume --wandb-mode online --wandb-project "$WANDB_PROJECT" \
      --wandb-run-name "$WANDB_RUN_NAME" --wandb-run-id "$WANDB_RUN_ID" \
      "global_batch_size=$TTT_BATCH_SIZE"
  validate_adaptation
fi

for step in 12000 24000; do
  checkpoint="$ADAPT_DIR/step_$step"
  eval_dir="$GROUP_ROOT/ema_step_$step"
  metrics="$(metrics_path "$step")"
  if ! validate_metrics "$step"; then
    echo "[r2lm-easy] $(date -Is) starting AIRV-32 EMA_step=$step"
    mkdir -p "$eval_dir"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$CONFIG_NAME" --checkpoint "$checkpoint" \
        --output-dir "$eval_dir" "global_batch_size=$EVAL_BATCH_SIZE" \
        "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]"
    validate_metrics "$step"
  fi
  wandb_args=()
  if [[ "$step" == "24000" ]]; then wandb_args+=(--mark-complete); fi
  "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
    --metrics "$metrics" --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" \
    --run-name "$WANDB_RUN_NAME" --checkpoint-step "$step" \
    --log-step "$((24000 + step / 12000))" --metric-prefix "eval_step${step}" \
    "${wandb_args[@]}"
done

write_summary
touch "$GROUP_ROOT/done"
echo "[r2lm-easy] $(date -Is) complete summary=$GROUP_ROOT/summary.json"
