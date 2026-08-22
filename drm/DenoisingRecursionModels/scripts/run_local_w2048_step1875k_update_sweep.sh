#!/usr/bin/env bash
set -Eeuo pipefail

# Update-count sweep for the W2048 step-1.875M checkpoint.  Unlike the
# exposure-matched batch-12 replay (9,334 updates), these arms test whether the
# smaller local batch needs fewer Adam-Atan2 parameter updates.  Each arm is an
# independent run with its own complete cosine schedule.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w2048_standard_continuation_step1875k_20260814/step_1875000}"
DATA="${DRM_TRAIN_DATA:-$EXT/arc2026-data/drm/arc2_holdout30_aug300}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w2048_step1875k_update_sweep_local_20260814}"
PREDECESSOR="${DRM_PREDECESSOR_ROOT:-$EXT/arc2026-runs/drm_w2048_step1875k_best112k_local_20260814}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
SOURCE_SHA256=c7babd9dcaf78926dc1857943374ee113b374dda6881e0bb8d290aadc7358a32
TTT_BATCH=12
WARMUP_STEPS=500
EVAL_BATCH=128
ARMS=(2500 3500 5000)

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE"
printf '%s  %s\n' "$SOURCE_SHA256" "$SOURCE" | sha256sum -c -
test -s "$DATA/train/all__inputs.npy"
for airv in 8 32 64 128; do
  test -s "$SUITES/aug$airv/test/all__inputs.npy"
done

mkdir -p "$RUN/arms" "$RUN/evals"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "[%s] failed status=%s\n" "$(date -Is)" "$status" >"$RUN/FAILED"; exit "$status"' ERR INT TERM

while ! test -f "$PREDECESSOR/COMPLETE"; do
  if test -f "$PREDECESSOR/FAILED"; then
    echo "Predecessor failed; refusing to overlap or hide the failure" >&2
    exit 1
  fi
  echo "[$(date -Is)] waiting for exposure-matched evaluation"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="$EXT/arc2026-cache/wandb"

for steps in "${ARMS[@]}"; do
  arm="$RUN/arms/step_$steps"
  checkpoint="$arm/checkpoints/step_$steps"
  report="$arm/checkpoints/finetune_report.json"
  mkdir -p "$arm/checkpoints"

  if ! test -s "$checkpoint"; then
    env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$DATA" \
      --output-dir "$arm/checkpoints" --adapt-epochs "$steps" \
      --max-steps "$steps" --log-every 25 --checkpoint-every 1000 \
      --recovery-keep 2 --ema-snapshot-steps "$steps" --ema-rate 0.999 \
      --wandb-mode disabled global_batch_size="$TTT_BATCH" seed=0 \
      optimizer=adam_atan2 lr=6e-5 lr_warmup_steps="$WARMUP_STEPS" \
      lr_min_ratio=0.1 weight_decay=0.1 augment_train=true \
      augment_dihedral=true augment_color=true augment_translate=true
  fi

  "$PY" - "$report" "$SOURCE" "$TTT_BATCH" "$steps" "$WARMUP_STEPS" <<'PY_GUARD'
import json, sys
r = json.load(open(sys.argv[1]))
source, batch, steps, warmup = sys.argv[2], *map(int, sys.argv[3:])
a, c = r["adaptation"], r["adaptation"]["config"]
assert r["source"]["checkpoint"] == source and r["source"]["step"] == 1_875_000
assert a["optimizer_steps"] == steps and a["global_batch_size"] == batch
assert a["invocation_effective_examples"] == batch * steps
assert a["ema"]["enabled"] and a["ema"]["rate"] == 0.999
assert c["optimizer"] == "adam_atan2" and c["lr"] == 6e-5
assert c["lr_warmup_steps"] == warmup and c["lr_min_ratio"] == 0.1
assert c["weight_decay"] == 0.1
assert all(c[k] is True for k in (
    "augment_train", "augment_dihedral", "augment_color", "augment_translate"
))
assert c["support_aux_loss"] == "none" and c["support_aux_weight"] == 0.0
assert c["arch"]["halt_loss_backprop_to_backbone"] is False
PY_GUARD

  metrics="$RUN/evals/step_${steps}/airv8/step_${steps}/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$RUN/evals/step_${steps}/airv8" --step "$steps" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug8]" "data_paths_test=[$SUITES/aug8]" \
      eval_seed=20260803 "evaluators.0.pass_Ks=[1,2,5,8]"
  fi
done

"$PY" - "$RUN" <<'PY_SELECT'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for steps in (2500, 3500, 5000):
    path = root / "evals" / f"step_{steps}" / "airv8" / f"step_{steps}" / "metrics.json"
    result = json.loads(path.read_text())
    m = result["metrics"]
    row = {
        "steps": steps,
        "examples": steps * 12,
        "pass@1": float(m["ARC/arc2_holdout30/pass@1"]),
        "pass@2": float(m["ARC/arc2_holdout30/pass@2"]),
        "pass@5": float(m["ARC/arc2_holdout30/pass@5"]),
        "pass@8": float(m["ARC/arc2_holdout30/pass@8"]),
        "dense_accuracy": float(m["all"]["accuracy"]),
        "lm_loss": float(m["all"]["lm_loss"]),
        "metrics_path": str(path),
    }
    assert all(math.isfinite(v) for k, v in row.items() if isinstance(v, float)), row
    rows.append(row)
winner = max(rows, key=lambda r: (
    r["pass@2"], r["pass@1"], r["pass@8"], r["pass@5"],
    r["dense_accuracy"], -r["lm_loss"], -r["steps"],
))
payload = {
    "status": "airv8_complete",
    "selection_is_label_informed": True,
    "selection_protocol": "pass@2, pass@1, pass@8, pass@5, dense, lower loss, fewer steps",
    "rows": rows,
    "winner": winner,
}
(root / "selection.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_SELECT

winner="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["steps"])' "$RUN/selection.json")"
checkpoint="$RUN/arms/step_$winner/checkpoints/step_$winner"
for airv in 32 64 128; do
  metrics="$RUN/evals/step_${winner}/airv${airv}/step_${winner}/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$RUN/evals/step_${winner}/airv${airv}" --step "$winner" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug$airv]" "data_paths_test=[$SUITES/aug$airv]" \
      eval_seed=20260803 "evaluators.0.pass_Ks=[1,2,5,10,$airv]"
  fi
done

"$PY" - "$RUN" "$SOURCE" "$winner" <<'PY_SUMMARY'
import json, math, sys
from pathlib import Path
root, source, winner = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
selection = json.loads((root / "selection.json").read_text())
ladder = []
for airv in (8, 32, 64, 128):
    path = root / "evals" / f"step_{winner}" / f"airv{airv}" / f"step_{winner}" / "metrics.json"
    result = json.loads(path.read_text())
    m, benchmark = result["metrics"], result.get("benchmark", {})
    row = {
        "airv": airv,
        "pass@1": float(m["ARC/arc2_holdout30/pass@1"]),
        "pass@2": float(m["ARC/arc2_holdout30/pass@2"]),
        "pass@5": float(m["ARC/arc2_holdout30/pass@5"]),
        "pass@10": float(m.get("ARC/arc2_holdout30/pass@10", m[f"ARC/arc2_holdout30/pass@{airv}"])),
        "pass@max": float(m[f"ARC/arc2_holdout30/pass@{airv}"]),
        "dense_accuracy": float(m["all"]["accuracy"]),
        "lm_loss": float(m["all"]["lm_loss"]),
        "evaluation_seconds": benchmark.get("evaluation_seconds"),
        "metrics_path": str(path),
    }
    assert all(math.isfinite(v) for k, v in row.items() if isinstance(v, float)), row
    ladder.append(row)
payload = {
    "status": "complete",
    "source_checkpoint": source,
    "source_step": 1_875_000,
    "protocol": {
        "optimizer": "adam_atan2", "batch": 12, "candidate_steps": [2500, 3500, 5000],
        "warmup_steps": 500, "lr_peak": 6e-5, "lr_min": 6e-6,
        "weight_decay": 0.1, "ema": 0.999,
        "online_augmentation": ["D4", "color", "translation"],
        "halt_backbone_gradient": False,
    },
    "selection": selection,
    "winner_airv_ladder": ladder,
}
(root / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_SUMMARY

rm -f "$RUN/FAILED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] W2048 step-1.875M update-count sweep complete"
