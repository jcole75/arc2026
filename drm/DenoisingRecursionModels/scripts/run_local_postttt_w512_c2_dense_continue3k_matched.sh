#!/usr/bin/env bash
set -euo pipefail

# Decisive control for the pretrained full-expert R²LM result.  Continue the
# exact 12k-TTT dense source for the same 3k optimizer steps, batch, LR,
# warmup, EMA, data, and AIRV-32 protocol used by the routed specialization.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_postttt_w512_c2_dense_continue3k_matched_20260722}"
GROUP_ROOT="$ROOT_DIR/results/$GROUP_ID"
CHECKPOINT_ROOT="$ROOT_DIR/checkpoints/$GROUP_ID"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_gh200_w512_pretrain20k_ttt12k_recurrence_airv32_20260720/adapted/w512_c2/step_12000}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
ADAPT_DIR="$CHECKPOINT_ROOT/adapted/dense"
SOURCE_EVAL_ROOT="$GROUP_ROOT/source_step12000_airv32_b396"
EVAL_ROOT="$GROUP_ROOT/airv32_b396"
MIDPOINT_EVAL_ROOT="$GROUP_ROOT/airv32_b396_step1500"
CONFIG_NAME="cfg_local_arc1_easy_support_eval_w512_c2"
TRAIN_STEPS="${DRM_TRAIN_STEPS:-3000}"
MIDPOINT_STEPS="${DRM_MIDPOINT_STEPS:-1500}"
TRAIN_BATCH="${DRM_TRAIN_BATCH_SIZE:-112}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-396}"
TRAIN_LR="${DRM_TRAIN_LR:-0.0001}"
LR_WARMUP_STEPS="${DRM_LR_WARMUP_STEPS:-500}"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-postttt-w512-c2-dense-continue-3k-matched}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-postw512c2densecontinue3k20260722}"

mkdir -p "$GROUP_ROOT/.locks" "$CHECKPOINT_ROOT"
exec 9>"$GROUP_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[dense-control] another worker owns $GROUP_ROOT" >&2
  exit 1
fi
exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

validate_checkpoint() {
  local checkpoint="$ADAPT_DIR/step_$TRAIN_STEPS"
  local report="$ADAPT_DIR/finetune_report.json"
  [[ -s "$checkpoint" && -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$checkpoint" "$report" "$SOURCE_CHECKPOINT" \
    "$TRAIN_STEPS" "$TRAIN_BATCH" "$TRAIN_LR" "$LR_WARMUP_STEPS" <<'PY'
import json
import math
from pathlib import Path
import sys
import torch

checkpoint, report_path, source = map(Path, sys.argv[1:4])
steps, batch = map(int, sys.argv[4:6])
lr = float(sys.argv[6])
warmup = int(sys.argv[7])
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
report = json.loads(report_path.read_text(encoding="utf-8"))
config = report["adaptation"]["config"]
assert payload["stage"] == "full_weight_ttt"
assert int(payload["step"]) == steps
assert payload["source_checkpoint"] == str(source)
assert report["source"]["checkpoint"] == str(source)
assert int(report["adaptation"]["optimizer_steps"]) == steps
assert int(report["adaptation"]["global_batch_size"]) == batch
assert math.isclose(float(config["lr"]), lr)
assert int(config["lr_warmup_steps"]) == warmup
assert int(config["arch"]["hidden_size"]) == 512
assert int(config["arch"]["L_cycles"]) == 2
assert int(config["arch"].get("routed_num_experts", 0)) == 0
assert bool(config["ema"]) and math.isclose(float(config["ema_rate"]), 0.999)
PY
}

validate_metrics() {
  local metrics="${1:-$EVAL_ROOT/step_$TRAIN_STEPS/metrics.json}"
  local checkpoint="${2:-$ADAPT_DIR/step_$TRAIN_STEPS}"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$checkpoint" <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(payload["metrics"][key]))
assert len(json.loads((Path(sys.argv[1]).parent / "evaluators/ARC/candidate_diagnostics.json").read_text(encoding="utf-8"))["queries"]) == 24
PY
}

"$PYTHON_BIN" - "$GROUP_ROOT/protocol.json" "$SOURCE_CHECKPOINT" \
  "$DATA_PATH" "$TRAIN_STEPS" "$TRAIN_BATCH" "$EVAL_BATCH" "$TRAIN_LR" \
  "$LR_WARMUP_STEPS" "$WANDB_RUN_ID" <<'PY'
import json
import os
from pathlib import Path
import sys
import torch

output, source, data = map(Path, sys.argv[1:4])
source_payload = torch.load(source, map_location="cpu", weights_only=False)
assert source_payload["stage"] == "full_weight_ttt"
assert int(source_payload["step"]) == 12000
protocol = {
    "format_version": 1,
    "hypothesis": "test whether the full3 R2LM gain is explained by 3k ordinary dense continuation",
    "source": {"checkpoint": str(source), "stage": source_payload["stage"], "step": 12000, "width": 512, "recurrences": 2},
    "training": {"method": "ordinary dense full-weight continuation", "optimizer_steps": int(sys.argv[4]), "batch_size": int(sys.argv[5]), "lr": float(sys.argv[7]), "lr_warmup_steps": int(sys.argv[8]), "ema": 0.999, "data": str(data)},
    "evaluation": {"method": "seed-stable AIRV-32", "batch_size": int(sys.argv[6]), "denoising_steps": 16, "data": str(data)},
    "comparison": "post-TTT full3 R2LM compact L1 step3000 and coherent fixed-route ensemble",
    "wandb_run_id": sys.argv[9],
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY

if ! validate_checkpoint; then
  echo "[dense-control] $(date -Is) train steps=$TRAIN_STEPS batch=$TRAIN_BATCH lr=$TRAIN_LR"
  mkdir -p "$ADAPT_DIR"
  env DISABLE_COMPILE=1 WANDB_MODE=online PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" --output-dir "$ADAPT_DIR" \
      --adapt-epochs 24000 --max-steps "$TRAIN_STEPS" --log-every 25 \
      --checkpoint-every 500 --recovery-keep 2 --ema-snapshot-every 1500 \
      --resume --wandb-mode online --wandb-project "$WANDB_PROJECT" \
      --wandb-run-name "$WANDB_RUN_NAME" --wandb-run-id "$WANDB_RUN_ID" \
      "global_batch_size=$TRAIN_BATCH" "lr=$TRAIN_LR" \
      "lr_warmup_steps=$LR_WARMUP_STEPS"
fi
validate_checkpoint

if ! validate_metrics "$SOURCE_EVAL_ROOT/step_12000/metrics.json" "$SOURCE_CHECKPOINT"; then
  echo "[dense-control] $(date -Is) source AIRV-32 batch=$EVAL_BATCH"
  mkdir -p "$SOURCE_EVAL_ROOT"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$SOURCE_CHECKPOINT" \
      --output-dir "$SOURCE_EVAL_ROOT" --step 12000 \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]"
fi
validate_metrics "$SOURCE_EVAL_ROOT/step_12000/metrics.json" "$SOURCE_CHECKPOINT"

if ! validate_metrics "$MIDPOINT_EVAL_ROOT/step_$MIDPOINT_STEPS/metrics.json" "$ADAPT_DIR/step_$MIDPOINT_STEPS"; then
  echo "[dense-control] $(date -Is) midpoint AIRV-32 step=$MIDPOINT_STEPS batch=$EVAL_BATCH"
  mkdir -p "$MIDPOINT_EVAL_ROOT"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$ADAPT_DIR/step_$MIDPOINT_STEPS" \
      --output-dir "$MIDPOINT_EVAL_ROOT" --step "$MIDPOINT_STEPS" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]"
fi
validate_metrics "$MIDPOINT_EVAL_ROOT/step_$MIDPOINT_STEPS/metrics.json" "$ADAPT_DIR/step_$MIDPOINT_STEPS"

if ! validate_metrics "$EVAL_ROOT/step_$TRAIN_STEPS/metrics.json" "$ADAPT_DIR/step_$TRAIN_STEPS"; then
  echo "[dense-control] $(date -Is) AIRV-32 batch=$EVAL_BATCH"
  mkdir -p "$EVAL_ROOT"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$ADAPT_DIR/step_$TRAIN_STEPS" \
      --output-dir "$EVAL_ROOT" --step "$TRAIN_STEPS" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]"
fi
validate_metrics "$EVAL_ROOT/step_$TRAIN_STEPS/metrics.json" "$ADAPT_DIR/step_$TRAIN_STEPS"

"$PYTHON_BIN" - "$GROUP_ROOT/summary.json" "$ROOT_DIR" "$GROUP_ID" \
  "$TRAIN_STEPS" "$TRAIN_BATCH" "$EVAL_BATCH" <<'PY'
import json
import os
from pathlib import Path
import sys

output, root = map(Path, sys.argv[1:3])
group, steps, train_batch, eval_batch = sys.argv[3:]
steps, train_batch, eval_batch = map(int, (steps, train_batch, eval_batch))
rows = [
    ("dense_source_12k", root / f"results/{group}/source_step12000_airv32_b396/step_12000/metrics.json"),
    ("dense_continue_1500", root / f"results/{group}/airv32_b396_step1500/step_1500/metrics.json"),
    ("dense_continue_3k", root / f"results/{group}/airv32_b396/step_{steps}/metrics.json"),
    ("full3_fixed_ensemble", root / "results/local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722/ema_step_3000_airv32/fixed_ensemble/step_3000/metrics.json"),
    ("full3_compact_l1", root / "results/local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722/deployment_compacted_step3000_l1_airv32_b396/step_3000/metrics.json"),
]
summary_rows = []
for label, path in rows:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    summary_rows.append({
        "label": label,
        "metrics_path": str(path),
        **{f"pass@{k}": float(metrics[f"ARC/pass@{k}"]) for k in (1, 2, 5, 10, 32)},
        "dense_accuracy": float(metrics["all"]["accuracy"]),
        "evaluation_seconds": float(payload["benchmark"]["evaluation_seconds"]),
        "cuda_peak_allocated_gib": float(payload["benchmark"]["cuda_peak_allocated_gib"]),
    })
summary = {"format_version": 1, "protocol": {"additional_steps": steps, "train_batch": train_batch, "eval_batch": eval_batch}, "rows": summary_rows}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY

if [[ ! -e "$EVAL_ROOT/.wandb_logged" ]]; then
  "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
    --metrics "$EVAL_ROOT/step_$TRAIN_STEPS/metrics.json" \
    --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" \
    --run-name "$WANDB_RUN_NAME" --checkpoint-step "$TRAIN_STEPS" \
    --log-step "$((TRAIN_STEPS + 1000))" --metric-prefix airv32_b396
  touch "$EVAL_ROOT/.wandb_logged"
fi

touch "$GROUP_ROOT/done"
echo "[dense-control] $(date -Is) complete"
