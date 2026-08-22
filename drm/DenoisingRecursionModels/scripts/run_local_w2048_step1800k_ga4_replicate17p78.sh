#!/usr/bin/env bash
set -Eeuo pipefail

# Logical-batch replay of the GH200 W2048 17.78% run. The ARC loader first
# materializes the exact batch-32 task packing, augmentations, and support
# context; only then is it sliced into four RTX-3090-safe microbatches of 8.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w2048_standard_continuation_step1800k_20260814/step_1800000}"
DATA="${DRM_TRAIN_DATA:-$EXT/arc2026-data/drm/arc2_holdout30_aug300}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w2048_step1800k_logical32_ga4_b8_replicate17p78_local_20260815}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
SOURCE_SHA256=753e0d70c7f58b687fd7b92da6abdc1802cb952875c90b465ef622a9072b3825
MICROBATCH=8
GRADIENT_ACCUMULATION=4
OPTIMIZER_BATCH=32
TTT_STEPS=3500
WARMUP_STEPS=500
TTT_EXAMPLES=112000
AIRV=32
EVAL_BATCH=128
SOLUTIONS="$SUITES/aug128/source/arc_eval_suite_evaluation_solutions.json"

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE" && test -s "$SOLUTIONS"
printf '%s  %s\n' "$SOURCE_SHA256" "$SOURCE" | sha256sum -c -
test -s "$DATA/train/all__inputs.npy"
test -s "$SUITES/aug$AIRV/test/all__inputs.npy"

mkdir -p "$RUN/checkpoints" "$RUN/airv$AIRV"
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
    --max-steps "$TTT_STEPS" \
    --gradient-accumulation-steps "$GRADIENT_ACCUMULATION" \
    --log-every 25 --checkpoint-every 500 --recovery-keep 3 --resume \
    --ema-snapshot-steps "$TTT_STEPS" --ema-rate 0.999 \
    --wandb-mode disabled global_batch_size="$MICROBATCH" seed=0 \
    optimizer=adam_atan2 lr=6e-5 lr_warmup_steps="$WARMUP_STEPS" \
    lr_min_ratio=0.1 weight_decay=0.1 augment_train=true \
    augment_dihedral=true augment_color=true augment_translate=true
fi

"$PY" - "$RUN/checkpoints/finetune_report.json" "$SOURCE" \
  "$MICROBATCH" "$GRADIENT_ACCUMULATION" "$OPTIMIZER_BATCH" \
  "$TTT_STEPS" "$WARMUP_STEPS" "$TTT_EXAMPLES" <<'PY_GUARD'
import json, sys
r = json.load(open(sys.argv[1]))
source = sys.argv[2]
micro, accumulation, optimizer_batch, steps, warmup, examples = map(int, sys.argv[3:])
a, c = r["adaptation"], r["adaptation"]["config"]
assert r["source"]["checkpoint"] == source and r["source"]["step"] == 1_800_000
assert a["optimizer_steps"] == steps
assert a["microbatch_size"] == micro
assert a["gradient_accumulation_steps"] == accumulation
assert a["optimizer_batch_size"] == optimizer_batch == micro * accumulation
assert a["logical_dataloader_batch_size"] == optimizer_batch
assert a["dataloader_batches_consumed"] == steps * accumulation
assert a["logical_dataloader_batches_consumed"] == steps
assert a["invocation_effective_examples"] == examples == steps * optimizer_batch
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

METRICS="$RUN/airv$AIRV/step_$TTT_STEPS/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$RUN/checkpoints/step_$TTT_STEPS" \
    --output-dir "$RUN/airv$AIRV" --step "$TTT_STEPS" \
    global_batch_size="$EVAL_BATCH" \
    "data_paths=[$SUITES/aug$AIRV]" "data_paths_test=[$SUITES/aug$AIRV]" \
    eval_seed=20260803 "evaluators.0.pass_Ks=[1,2,5,10,$AIRV]"
fi

"$PY" - "$RUN" "$METRICS" "$SOLUTIONS" "$TTT_STEPS" "$AIRV" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
run, metrics_path, solutions_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
steps, airv = map(int, sys.argv[4:])
result = json.loads(metrics_path.read_text())
metrics = result["metrics"]
submission = json.loads((metrics_path.parent / "evaluators/ARC/submission.json").read_text())
solutions = json.loads(solutions_path.read_text())
assert set(submission) == set(solutions)
first = top2 = total = 0
for task_id, predicted_rows in submission.items():
    expected_rows = solutions[task_id]
    assert len(predicted_rows) == len(expected_rows)
    for predicted, expected in zip(predicted_rows, expected_rows):
        hit1 = predicted["attempt_1"] == expected
        first += int(hit1)
        top2 += int(hit1 or predicted["attempt_2"] == expected)
        total += 1
payload = {
    "status": "complete",
    "source_step": 1_800_000,
    "protocol": {
        "optimizer": "adam_atan2", "microbatch": 8,
        "gradient_accumulation_steps": 4, "optimizer_batch": 32,
        "steps": steps, "examples": 112_000, "warmup_steps": 500,
        "lr_peak": 6e-5, "lr_min": 6e-6, "weight_decay": 0.1,
        "ema": 0.999, "airv": airv,
    },
    "task_macro": {
        "pass@1": metrics["ARC/arc2_holdout30/pass@1"],
        "pass@2": metrics["ARC/arc2_holdout30/pass@2"],
        "pass@5": metrics["ARC/arc2_holdout30/pass@5"],
        "pass@10": metrics["ARC/arc2_holdout30/pass@10"],
        f"pass@{airv}": metrics[f"ARC/arc2_holdout30/pass@{airv}"],
    },
    "query_micro": {
        "hits@1": first, "hits@2": top2, "total": total,
        "pass@1": first / total, "pass@2": top2 / total,
    },
    "dense_accuracy": metrics["all"]["accuracy"],
    "lm_loss": metrics["all"]["lm_loss"],
    "metrics_path": str(metrics_path),
}
(run / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_SUMMARY

rm -f "$RUN/FAILED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] W2048 effective-batch-32 local replication complete"
