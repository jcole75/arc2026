#!/usr/bin/env bash
set -Eeuo pipefail

# Exact GH200 replication of the local W1280 + CodeT5-small 50/50
# Concept-Forge/NVARC data arm. The transfer stage contains the immutable local
# source snapshot, checkpoint, and datasets together with a SHA-256 contract.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
STAGE="${DRM_STAGE:-$BASE/staging/w1280_codet5_small_forge50_20260816}"
ROOT="$STAGE/recovery_source_snapshot"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="$STAGE/source_variant/step_1600000"
DATA="$STAGE/data/forge_nvarc_50_50"
PROBE="$STAGE/data/forge_nvarc_50_50_probe"
EVAL_DATA="$STAGE/data/arc2_holdout30_aug32"
CODET5="${DRM_CODET5_MODEL_PATH:-$BASE/models/codet5_small_nvarc_augmented_20260815}"
SWEEP="${DRM_SWEEP_RUN:-$BASE/runs/drm_w1280_hybrid_forge_pretrain_sweep_20260816}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_codet5_small_forge_nvarc_50_50_gh200_20260816}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval
STEPS=3500
BATCH=16
GRAD_ACCUM=2
EVAL_BATCH=16
SEED=20260815
SOURCE_SHA256=515cc6ef6fce150fc1e08f6892b82b2641bf967fcb778f62e00ca75eaf590c97
FORGE50_TREE_SHA256=a39aa4019eb69f619a1d463e3dc969fe67548e1751e7d1e44ce07c7611da0aa6
PROBE_TREE_SHA256=fbca696fde631ad33bfcbf0b808998e72b67d022425cf2946e82cb3115f8bc75
ARC2_TREE_SHA256=4008b434e94de9286973e8394d8a4174d18ead2e6394e53dfc9bf5ec813211d8

mkdir -p "$RUN/checkpoints" "$RUN/probe" "$RUN/arc2_holdout30"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

while [[ ! -s "$SWEEP/COMPLETE" ]]; do
  [[ ! -s "$SWEEP/FAILED" ]] || { echo "hybrid sweep failed" >&2; exit 1; }
  sleep 30
done

for path in \
  "$STAGE/input_contract.sha256" "$STAGE/source_contract.sha256" \
  "$ROOT/finetune_checkpoint.py" \
  "$ROOT/evaluate_checkpoint.py" "$SOURCE" "$DATA/train/dataset.json" \
  "$PROBE/test/dataset.json" "$EVAL_DATA/test/dataset.json" \
  "$CODET5/model.safetensors"; do
  [[ -s "$path" ]] || { echo "missing staged input: $path" >&2; exit 1; }
done

actual_source_sha="$(sha256sum "$SOURCE" | cut -d' ' -f1)"
[[ "$actual_source_sha" == "$SOURCE_SHA256" ]] || {
  echo "source checkpoint hash mismatch: $actual_source_sha" >&2
  exit 1
}
(cd "$STAGE" && sha256sum --check --quiet input_contract.sha256)
tree_digest() {
  (cd "$1" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
}
[[ "$(tree_digest "$DATA")" == "$FORGE50_TREE_SHA256" ]]
[[ "$(tree_digest "$PROBE")" == "$PROBE_TREE_SHA256" ]]
[[ "$(tree_digest "$EVAL_DATA")" == "$ARC2_TREE_SHA256" ]]
"$PY" - "$STAGE/source_contract.sha256" "$ROOT" <<'PY'
import hashlib
from pathlib import Path
import sys

contract, root = map(Path, sys.argv[1:])
required = {
    "finetune_checkpoint.py",
    "evaluate_checkpoint.py",
    "pretrain.py",
    "puzzle_dataset.py",
    "drm_optimizers.py",
    "models/recursive_reasoning/rm.py",
    "models/codet5_support.py",
    "models/losses.py",
    "configs/arch/drm_support_w1280_c4.yaml",
    "configs/arch/drm_support_w1280_c4_codet5_residual.yaml",
    "configs/cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval.yaml",
}
expected = {}
for line in contract.read_text(encoding="utf-8").splitlines():
    digest, name = line.split(maxsplit=1)
    expected[name] = digest
if not required.issubset(expected):
    raise SystemExit(f"source contract lacks files: {sorted(required - set(expected))}")
for name in sorted(required):
    digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if digest != expected[name]:
        raise SystemExit(f"staged source mismatch: {name}")
print(f"validated {len(required)} immutable training source files")
PY

if [[ ! -s "$RUN/protocol.json" ]]; then
  input_contract_sha="$(sha256sum "$STAGE/input_contract.sha256" | cut -d' ' -f1)"
  source_contract_sha="$(sha256sum "$STAGE/source_contract.sha256" | cut -d' ' -f1)"
  STEPS="$STEPS" BATCH="$BATCH" GRAD_ACCUM="$GRAD_ACCUM" \
    SEED="$SEED" EVAL_BATCH="$EVAL_BATCH" \
    "$PY" - "$RUN/protocol.json" "$input_contract_sha" "$source_contract_sha" <<'PY'
import json
import os
from pathlib import Path
import sys
import time

output = Path(sys.argv[1])
payload = {
    "format_version": 1,
    "status": "running",
    "scope": "GH200 replication of the local 50/50 data arm",
    "source_checkpoint": "$SOURCE",
    "source_sha256": "$SOURCE_SHA256",
    "input_contract_sha256": sys.argv[2],
    "source_contract_sha256": sys.argv[3],
    "data_tree_sha256": "$FORGE50_TREE_SHA256",
    "probe_tree_sha256": "$PROBE_TREE_SHA256",
    "arc2_holdout30_tree_sha256": "$ARC2_TREE_SHA256",
    "config": "$CONFIG",
    "training_steps": int(os.environ["STEPS"]),
    "physical_batch": int(os.environ["BATCH"]),
    "gradient_accumulation": int(os.environ["GRAD_ACCUM"]),
    "optimizer_batch": int(os.environ["BATCH"]) * int(os.environ["GRAD_ACCUM"]),
    "optimizer": "adam_atan2",
    "learning_rate": 6e-5,
    "warmup_steps": 500,
    "minimum_lr_ratio": 0.1,
    "weight_decay": 0.1,
    "ema": 0.999,
    "training_seed": 0,
    "evaluation_seed": int(os.environ["SEED"]),
    "evaluation_batch": int(os.environ["EVAL_BATCH"]),
    "query_labels_used_for_training_or_selection": False,
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY
fi

idle_polls=0
while (( idle_polls < 2 )); do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -z "$busy" ]]; then idle_polls=$((idle_polls + 1)); else idle_polls=0; fi
  sleep 5
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export DISABLE_COMPILE=1
export USE_TF=0 TRANSFORMERS_NO_TF=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DRM_CODET5_MODEL_PATH="$CODET5"
export HF_HOME="$BASE/cache/huggingface"

checkpoint="$RUN/checkpoints/step_$STEPS"
if [[ ! -s "$checkpoint" ]]; then
  resume_args=()
  [[ -s "$RUN/checkpoints/latest_training_state.json" ]] && resume_args+=(--resume)
  "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" \
    --data-path "$DATA" --output-dir "$RUN/checkpoints" \
    --adapt-epochs "$STEPS" --max-steps "$STEPS" \
    --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
    --ema-snapshot-steps 2500 "$STEPS" --ema-rate 0.999 \
    --wandb-mode disabled --gradient-accumulation-steps "$GRAD_ACCUM" \
    "${resume_args[@]}" global_batch_size="$BATCH" seed=0 \
    optimizer=adam_atan2 lr=6e-5 lr_warmup_steps=500 lr_min_ratio=0.1 \
    weight_decay=0.1 support_aux_loss=none support_aux_weight=0.0 \
    augment_train=true augment_dihedral=true augment_color=true \
    augment_translate=true
fi

evaluate() {
  local data="$1" output="$2"
  if [[ ! -s "$output/step_$STEPS/metrics.json" ]]; then
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$output" --step "$STEPS" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$data]" "data_paths_test=[$data]" eval_seed="$SEED"
  fi
}
evaluate "$PROBE" "$RUN/probe"
evaluate "$EVAL_DATA" "$RUN/arc2_holdout30"

"$PY" - "$RUN/summary.json" "$RUN" "$SOURCE_SHA256" <<'PY'
import json
import os
from pathlib import Path
import sys
import time

output, root = map(Path, sys.argv[1:3])
source_sha = sys.argv[3]
probe = json.loads((root / "probe/step_3500/metrics.json").read_text())["metrics"]
arc2 = json.loads((root / "arc2_holdout30/step_3500/metrics.json").read_text())["metrics"]
payload = {
    "format_version": 1,
    "status": "complete",
    "scope": "GH200 exact-protocol replication of local 50/50 data arm",
    "source_sha256": source_sha,
    "training_steps": 3500,
    "physical_batch": 16,
    "gradient_accumulation": 2,
    "optimizer_batch": 32,
    "seed": 0,
    "query_labels_used_for_training_or_selection": False,
    "probe": {
        "pass_at_1": probe["ARC/pass@1"],
        "cell_accuracy": probe["all"]["accuracy"],
        "lm_loss": probe["all"]["lm_loss"],
    },
    "arc2_holdout30": {
        **{f"pass_at_{k}": arc2[f"ARC/arc2_holdout30/pass@{k}"] for k in (1, 2, 5, 10, 32)},
        "cell_accuracy": arc2["all"]["accuracy"],
        "lm_loss": arc2["all"]["lm_loss"],
    },
    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY
printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[forge50-gh200] complete summary=$RUN/summary.json"
