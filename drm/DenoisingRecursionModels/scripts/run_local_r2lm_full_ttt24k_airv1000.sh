#!/usr/bin/env bash
set -euo pipefail

# Local RTX 3090 end-to-end R²LM experiment:
# deterministic zero-step initialization -> 24k full-weight training with
# periodic expert tournaments -> complete 1,000-view AIRV evaluation.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_r2lm_full_ttt24k_airv1000_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$ROOT_DIR/checkpoints/$GROUP_ID}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$CHECKPOINT_ROOT/sources}"
SOURCE_CHECKPOINT="$SOURCE_ROOT/r2lm_full/step_0"
ADAPT_DIR="${DRM_ADAPT_DIR:-$CHECKPOINT_ROOT/adapted/r2lm_full}"
ADAPTED_CHECKPOINT="$ADAPT_DIR/step_24000"
EVAL_DIR="${DRM_EVAL_DIR:-$GROUP_ROOT/r2lm_full}"
METRICS="$EVAL_DIR/step_24000/metrics.json"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc_checkpoint_eval_suite_aug1000}"
CONFIG_NAME="cfg_full_ttt_airv_support_w512_c4_r2lm_full_eval"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-24000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-24000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-80}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-256}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"

if [[ "$TTT_STEPS" != "24000" ]]; then
  ADAPTED_CHECKPOINT="$ADAPT_DIR/step_$TTT_STEPS"
  METRICS="$EVAL_DIR/step_$TTT_STEPS/metrics.json"
fi

mkdir -p "$GROUP_ROOT" "$CHECKPOINT_ROOT" "$GROUP_ROOT/.locks"
exec 9>"$GROUP_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[r2lm-local] another worker already owns $GROUP_ROOT" >&2
  exit 1
fi

exec > >(tee -a "$GROUP_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[r2lm-local] Python is not executable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -s "$DATA_PATH/train/dataset.json" || ! -s "$DATA_PATH/test/dataset.json" ]]; then
  echo "[r2lm-local] AIRV dataset is incomplete: $DATA_PATH" >&2
  exit 1
fi

validate_source() {
  [[ -s "$SOURCE_CHECKPOINT" && -s "$SOURCE_ROOT/initialization_manifest.json" ]] || return 1
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$SOURCE_ROOT/initialization_manifest.json" <<'PY'
import json
from pathlib import Path
import sys
import torch

checkpoint_path, manifest_path = map(Path, sys.argv[1:])
payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
config = payload["config"]
arch = config["arch"]
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0 and int(payload["total_steps"]) == 0
assert payload["optimizer_state_dicts"] == []
assert payload["initialization"]["architecture"] == "r2lm_full"
assert int(payload["initialization"]["pretraining_examples"]) == 0
assert manifest["variants"]["r2lm_full"]["checkpoint"] == str(checkpoint_path)
assert int(arch["hidden_size"]) == 512 and int(arch["L_cycles"]) == 4
assert int(arch["routed_num_experts"]) == 7
assert arch["routed_training_strategy"] == "learned"
assert arch["routed_route_granularity"] == "example"
assert arch["routed_expert_weight_sharing"] is False
assert arch["token_weight_sharing"] == "input_label_output"
assert config["support_context"] is True
assert int(config["routed_tournament_interval"]) == 32
assert int(config["routed_tournament_warmup_steps"]) == 2000
PY
}

validate_adaptation() {
  [[ -s "$ADAPTED_CHECKPOINT" && -s "$ADAPT_DIR/finetune_report.json" ]] || return 1
  "$PYTHON_BIN" - "$ADAPT_DIR/finetune_report.json" "$SOURCE_CHECKPOINT" \
    "$ADAPTED_CHECKPOINT" "$TTT_STEPS" "$TTT_BATCH_SIZE" <<'PY'
import json
from pathlib import Path
import sys

report_path = Path(sys.argv[1])
source, checkpoint = sys.argv[2:4]
steps, batch = map(int, sys.argv[4:6])
report = json.loads(report_path.read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
arch = config["arch"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source
assert int(report["source"]["step"]) == 0
assert adaptation["checkpoint"] == checkpoint and Path(checkpoint).is_file()
assert int(adaptation["optimizer_steps"]) == steps
assert int(adaptation["global_batch_size"]) == batch
assert adaptation["all_model_parameters_trainable"] is True
assert int(arch["routed_num_experts"]) == 7
assert arch["token_weight_sharing"] == "input_label_output"
assert int(config["routed_tournament_interval"]) == 32
assert int(config["routed_tournament_warmup_steps"]) == 2000
assert int(config["routed_tournament_batch_size"]) == 8
PY
}

validate_metrics() {
  [[ -s "$METRICS" ]] || return 1
  "$PYTHON_BIN" - "$METRICS" "$ADAPTED_CHECKPOINT" <<'PY'
import json
import math
from pathlib import Path
import sys

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["checkpoint"] == sys.argv[2]
metrics = payload["metrics"]
for key in (
    "ARC/pass@1",
    "ARC/pass@2",
    "ARC/pass@5",
    "ARC/pass@10",
    "ARC/pass@100",
    "ARC/pass@1000",
    "ARC/arc2_holdout30/pass@1",
    "ARC/arc15_hard100/pass@1",
    "all/accuracy",
):
    assert math.isfinite(float(metrics[key])), key
PY
}

write_protocol() {
  "$PYTHON_BIN" - "$GROUP_ROOT/protocol.json" "$SOURCE_CHECKPOINT" "$DATA_PATH" \
    "$TTT_STEPS" "$TTT_BATCH_SIZE" "$EVAL_BATCH_SIZE" <<'PY'
import json
import os
from pathlib import Path
import sys

output, source, data_path = map(Path, sys.argv[1:4])
steps, train_batch, inference_batch = map(int, sys.argv[4:7])
payload = {
    "group_id": output.parent.name,
    "model": {
        "name": "R2LM full eight-block",
        "width": 512,
        "trained_recurrences": 4,
        "stored_recurrent_blocks": 8,
        "active_recurrent_blocks": 2,
        "optional_experts": 7,
        "token_weight_sharing": "input_label_output",
        "routing": "learned per-example top-1",
    },
    "source": {
        "checkpoint": str(source),
        "optimizer_steps": 0,
        "pretraining_examples": 0,
        "seed": 42,
    },
    "training": {
        "optimizer_steps": steps,
        "batch_size": train_batch,
        "router_random_bootstrap_steps": 2000,
        "router_tournament_interval": 32,
        "router_tournament_probe_batch": 8,
        "ema": 0.999,
    },
    "evaluation": {
        "dataset": str(data_path),
        "parent_tasks": 130,
        "views_per_parent": 1000,
        "denoising_steps": 16,
        "batch_size": inference_batch,
    },
    "batch_selection": {
        "training": {
            "selected": 80,
            "reason": "57.0 examples/s with 20.51 GiB reserved; batch 88 had no throughput gain and only 1.37 GiB device headroom; 92 and 96 OOM",
        },
        "inference": {
            "selected": 256,
            "reason": "best measured trajectory throughput (7.325/s); 128, 384, 512, and 640 were slower, while 1024 OOM",
        },
    },
}
temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY
}

write_summary() {
  "$PYTHON_BIN" - "$GROUP_ROOT" "$ADAPT_DIR/finetune_report.json" "$METRICS" <<'PY'
import json
import os
from pathlib import Path
import sys

root, report_path, metrics_path = map(Path, sys.argv[1:])
report = json.loads(report_path.read_text(encoding="utf-8"))
evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
metrics = evaluation["metrics"]
summary = {
    "group_id": root.name,
    "protocol_path": str(root / "protocol.json"),
    "training_report": str(report_path),
    "metrics_path": str(metrics_path),
    "training_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
    "training_peak_allocated_gib": report["memory"]["cuda_peak_allocated_gib"],
    "evaluation_seconds": evaluation["benchmark"]["evaluation_seconds"],
    "evaluation_peak_allocated_gib": evaluation["benchmark"]["cuda_peak_allocated_gib"],
    "results": {
        "pass@1": metrics["ARC/pass@1"],
        "pass@2": metrics["ARC/pass@2"],
        "pass@5": metrics["ARC/pass@5"],
        "pass@10": metrics["ARC/pass@10"],
        "pass@100": metrics["ARC/pass@100"],
        "pass@1000": metrics["ARC/pass@1000"],
        "arc2_holdout30_pass@1": metrics["ARC/arc2_holdout30/pass@1"],
        "arc15_hard100_pass@1": metrics["ARC/arc15_hard100/pass@1"],
        "dense_accuracy": metrics["all/accuracy"],
    },
    "last_train_metrics": report["adaptation"]["last_train_metrics"],
}
temporary = root / f".summary.json.tmp-{os.getpid()}"
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, root / "summary.json")
PY
}

echo "[r2lm-local] $(date -Is) group=$GROUP_ID"
echo "[r2lm-local] architecture=full_eight_block width=512 recurrence=4 token_weights=input_label_output"
echo "[r2lm-local] train=${TTT_STEPS}x${TTT_BATCH_SIZE} tournaments=every32_after2000 AIRV=1000x130 batch=$EVAL_BATCH_SIZE"

if ! validate_source; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "[r2lm-local] invalid existing source tree: $SOURCE_ROOT" >&2
    exit 1
  fi
  echo "[r2lm-local] creating deterministic zero-step source"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" initialize_untrained_support_variants.py \
      --data-path "$DATA_PATH" \
      --output-root "$SOURCE_ROOT" \
      --variant "r2lm_full=$CONFIG_NAME" \
      --seed 42 \
      --global-batch-size 32
  validate_source
fi

write_protocol

if validate_metrics; then
  echo "[r2lm-local] already complete metrics=$METRICS"
  write_summary
  touch "$GROUP_ROOT/done"
  exit 0
fi

if validate_adaptation; then
  echo "[r2lm-local] reusing validated 24k checkpoint=$ADAPTED_CHECKPOINT"
else
  if [[ -e "$ADAPT_DIR/finetune_report.json" || -e "$ADAPTED_CHECKPOINT" ]]; then
    echo "[r2lm-local] invalid existing adaptation in $ADAPT_DIR" >&2
    exit 1
  fi
  mkdir -p "$ADAPT_DIR"
  echo "[r2lm-local] $(date -Is) starting 24k full-weight training"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" \
      --output-dir "$ADAPT_DIR" \
      --adapt-epochs "$TTT_EPOCHS" \
      --max-steps "$TTT_STEPS" \
      --log-every "$LOG_EVERY" \
      "global_batch_size=$TTT_BATCH_SIZE"
  validate_adaptation
  echo "[r2lm-local] $(date -Is) completed training checkpoint=$ADAPTED_CHECKPOINT"
fi

echo "[r2lm-local] $(date -Is) starting complete AIRV-1000"
mkdir -p "$EVAL_DIR"
env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
  "$PYTHON_BIN" evaluate_checkpoint.py \
    --config-name "$CONFIG_NAME" \
    --checkpoint "$ADAPTED_CHECKPOINT" \
    --output-dir "$EVAL_DIR" \
    "global_batch_size=$EVAL_BATCH_SIZE" \
    "data_paths=[$DATA_PATH]" \
    "data_paths_test=[$DATA_PATH]"
validate_metrics
write_summary
touch "$GROUP_ROOT/done"
echo "[r2lm-local] $(date -Is) complete summary=$GROUP_ROOT/summary.json"
