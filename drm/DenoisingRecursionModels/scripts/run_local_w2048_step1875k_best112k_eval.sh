#!/usr/bin/env bash
set -Eeuo pipefail

# Local RTX-3090 replay of the proven W2048 holdout30 recipe. The GH200
# reference used batch 32 x 3,500 updates with a 500-update warmup. This local
# form preserves those budgets in example space at batch 12:
#   TTT:    ceil(112,000 / 12) = 9,334 updates = 112,008 presentations
#   warmup: ceil( 16,000 / 12) = 1,334 updates =  16,008 presentations

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w2048_standard_continuation_step1875k_20260814/step_1875000}"
DATA="${DRM_TRAIN_DATA:-$EXT/arc2026-data/drm/arc2_holdout30_aug300}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w2048_step1875k_best112k_local_20260814}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
SOURCE_SHA256=c7babd9dcaf78926dc1857943374ee113b374dda6881e0bb8d290aadc7358a32
TTT_BATCH=12
TTT_STEPS=9334
WARMUP_STEPS=1334
TTT_EXAMPLES=112008
EVAL_BATCH=128

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE"
printf '%s  %s\n' "$SOURCE_SHA256" "$SOURCE" | sha256sum -c -
test -s "$DATA/train/all__inputs.npy"
for airv in 8 32 64 128; do
  test -s "$SUITES/aug$airv/test/all__inputs.npy"
done

mkdir -p "$RUN/checkpoints" "$RUN/airv_ladder"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "[%s] failed status=%s\n" "$(date -Is)" "$status" >"$RUN/FAILED"; exit "$status"' ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="$EXT/arc2026-cache/wandb"

if ! test -s "$RUN/checkpoints/step_$TTT_STEPS"; then
  env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$DATA" \
    --output-dir "$RUN/checkpoints" --adapt-epochs "$TTT_STEPS" \
    --max-steps "$TTT_STEPS" --log-every 25 --checkpoint-every 1000 \
    --recovery-keep 3 --ema-snapshot-steps "$TTT_STEPS" --ema-rate 0.999 \
    --wandb-mode disabled global_batch_size="$TTT_BATCH" seed=0 \
    optimizer=adam_atan2 lr=6e-5 lr_warmup_steps="$WARMUP_STEPS" \
    lr_min_ratio=0.1 weight_decay=0.1 augment_train=true \
    augment_dihedral=true augment_color=true augment_translate=true
fi

"$PY" - "$RUN/checkpoints/finetune_report.json" "$SOURCE" \
  "$TTT_BATCH" "$TTT_STEPS" "$WARMUP_STEPS" "$TTT_EXAMPLES" <<'PY_GUARD'
import json, sys
r = json.load(open(sys.argv[1]))
source, batch, steps, warmup, examples = sys.argv[2], *map(int, sys.argv[3:])
a, c = r["adaptation"], r["adaptation"]["config"]
assert r["source"]["checkpoint"] == source
assert r["source"]["step"] == 1_875_000
assert a["optimizer_steps"] == steps and a["global_batch_size"] == batch
assert a["invocation_effective_examples"] == examples == batch * steps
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

for airv in 8 32 64 128; do
  out="$RUN/airv_ladder/airv$airv"
  metrics="$out/step_$TTT_STEPS/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$RUN/checkpoints/step_$TTT_STEPS" \
      --output-dir "$out" --step "$TTT_STEPS" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug$airv]" "data_paths_test=[$SUITES/aug$airv]" \
      eval_seed=20260803 "evaluators.0.pass_Ks=[1,2,5,10,$airv]"
  fi
done

"$PY" - "$RUN" "$SOURCE" "$TTT_BATCH" "$TTT_STEPS" \
  "$WARMUP_STEPS" "$TTT_EXAMPLES" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
run, source = Path(sys.argv[1]), sys.argv[2]
batch, steps, warmup, examples = map(int, sys.argv[3:])
rows = []
for airv in (8, 32, 64, 128):
    path = run / "airv_ladder" / f"airv{airv}" / f"step_{steps}" / "metrics.json"
    result = json.loads(path.read_text())
    metrics, benchmark = result["metrics"], result.get("benchmark", {})
    rows.append({
        "airv": airv,
        "pass@1": metrics["ARC/arc2_holdout30/pass@1"],
        "pass@2": metrics["ARC/arc2_holdout30/pass@2"],
        "pass@5": metrics["ARC/arc2_holdout30/pass@5"],
        "pass@10": metrics["ARC/arc2_holdout30/pass@10"],
        "pass@max": metrics[f"ARC/arc2_holdout30/pass@{airv}"],
        "dense_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "evaluation_seconds": benchmark.get("evaluation_seconds"),
        "peak_reserved_gib": benchmark.get("cuda_peak_reserved_gib"),
        "metrics_path": str(path),
    })
payload = {
    "status": "complete",
    "source_checkpoint": source,
    "source_step": 1_875_000,
    "protocol": {
        "optimizer": "adam_atan2", "batch": batch, "steps": steps,
        "examples": examples, "lr_peak": 6e-5, "warmup_steps": warmup,
        "warmup_examples": batch * warmup, "lr_min": 6e-6,
        "weight_decay": 0.1, "ema": 0.999,
        "online_augmentation": ["D4", "color", "translation"],
        "halt_backbone_gradient": False,
    },
    "rows": rows,
}
(run / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_SUMMARY

rm -f "$RUN/FAILED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] W2048 step-1.875M best-112k evaluation complete"
