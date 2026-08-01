#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="/media/jcole75/8T/arc2026-models/drm/drm_w1280_eos1_switchback_from400000/step_500000"
DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
RUN="/media/jcole75/8T/arc2026-runs/drm_w1280_step500k_adamw2k_muon1k_airv300_20260728"
CONFIG="cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_lr1e4_flat_nowarmup_eval"
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-32}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-384}"

cd "$ROOT"
[[ -x "$PY" && -s "$SOURCE" && -s "$DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints" "$RUN/evals"
exec > >(tee -a "$RUN/run.log") 2>&1

printf 'source=%s\nsource_sha256=%s\n' \
  "$SOURCE" "$(sha256sum "$SOURCE" | awk '{print $1}')"
printf 'data=%s\nttt_batch=%s\neval_batch=%s\nairv_views=300\n' \
  "$DATA" "$TTT_BATCH" "$EVAL_BATCH"
printf 'muon=steps1000,hidden_lr0.0025,aux_lr3e-4,momentum0.95,wd0.05,ema0.99\n'
printf 'adamw=steps2000,lr3e-4,wd0.01,ema0.99\nstarted_at=%s\n' "$(date -Is)"

train_arm() {
  local arm="$1" steps="$2"
  shift 2
  local out="$RUN/checkpoints/$arm"
  if [[ ! -s "$out/step_$steps" || ! -s "$out/finetune_report.json" ]]; then
    mkdir -p "$out"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$out" \
        --adapt-epochs "$steps" --max-steps "$steps" --log-every 25 \
        --checkpoint-every 500 --recovery-keep 2 --wandb-mode online \
        --wandb-project arc2026-drm --wandb-run-name "w1280-step500k-$arm" \
        --ema-rate 0.99 \
        "global_batch_size=$TTT_BATCH" seed=42 lr_min_ratio=1.0 \
        lr_warmup_steps=25 ema=true "$@"
  fi
}

evaluate_arm() {
  local arm="$1" steps="$2"
  local metrics="$RUN/evals/$arm/step_$steps/metrics.json"
  [[ -s "$metrics" ]] && return
  mkdir -p "$RUN/evals/$arm"
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w1280_step500k_eval \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$RUN/checkpoints/$arm/step_$steps" \
      --output-dir "$RUN/evals/$arm" --step "$steps" \
      "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=4242
  [[ -s "$metrics" ]]
}

# Muon is the shorter-horizon candidate and yields the first result.
train_arm muon 1000 optimizer=muon lr=3e-4 muon_lr=0.0025 \
  muon_momentum=0.95 weight_decay=0.05
evaluate_arm muon 1000

train_arm adamw 2000 optimizer=adamw lr=3e-4 weight_decay=0.01
evaluate_arm adamw 2000

"$PY" - "$RUN" "$TTT_BATCH" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
ttt_batch = int(sys.argv[2])
rows = []
for arm, steps in (("muon", 1000), ("adamw", 2000)):
    payload = json.loads(
        (root / "evals" / arm / f"step_{steps}" / "metrics.json").read_text()
    )
    metrics = payload["metrics"]
    row = {
        "optimizer": arm,
        "ttt_steps": steps,
        "ttt_examples": steps * ttt_batch,
        "dense_accuracy": metrics["all"]["accuracy"],
        "exact_accuracy": metrics["all"]["exact_accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
    }
    for k in (1, 2, 5, 10, 100, 300):
        row[f"pass@{k}"] = metrics.get(
            f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
        )
    rows.append(row)
(root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows, indent=2))
PY

touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
