#!/usr/bin/env bash
set -Eeuo pipefail

# Direct width comparison against the W1280 step-1.6M record protocol:
# batch 32 x 3,500 updates = 112,000 nominal TTT examples, identical
# Adam-Atan2/LR/EMA/augmentation settings, followed by AIRV 8..128.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/checkpoints/drm_w2048_standard_continuation_1650k_to2m_20260812/step_1800000}"
DATA="${DRM_TRAIN_DATA:-$BASE/data/drm_w1280_record_protocol_20260813/arc2_holdout30_aug300}"
SUITES="${DRM_SUITES_BASE:-$BASE/data/drm_w1280_record_protocol_20260813/suites_complete}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1800k_matched_w1280_112k_20260813}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
SOLUTIONS="$SUITES/aug128/source/arc_eval_suite_evaluation_solutions.json"

test -x "$PY" && test -s "$SOURCE" && test -s "$SOLUTIONS"
test -s "$DATA/train/all__inputs.npy"
for a in 8 16 32 64 128; do
  test -s "$SUITES/aug$a/test/all__inputs.npy"
done

mkdir -p "$RUN/checkpoints" "$RUN/airv_ladder"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "[%s] blocked status=%s\n" "$(date -Is)" "$status" > "$RUN/BLOCKED"; exit "$status"' ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if ! test -s "$RUN/checkpoints/step_3500"; then
  env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$DATA" \
    --output-dir "$RUN/checkpoints" --adapt-epochs 3500 --max-steps 3500 \
    --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
    --ema-snapshot-steps 3500 --ema-rate 0.999 --wandb-mode disabled \
    global_batch_size=32 seed=0 optimizer=adam_atan2 lr=6e-5 \
    lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi

"$PY" - "$RUN/checkpoints/finetune_report.json" "$SOURCE" <<'PY_GUARD'
import json,sys
r=json.load(open(sys.argv[1])); a=r["adaptation"]; c=a["config"]
assert r["source"]["checkpoint"]==sys.argv[2] and r["source"]["step"]==1_800_000
assert a["optimizer_steps"]==3500 and a["global_batch_size"]==32
assert a["invocation_effective_examples"]==112_000
assert a["ema"]["enabled"] and a["ema"]["rate"]==0.999
assert c["optimizer"]=="adam_atan2" and c["lr"]==6e-5
assert c["lr_warmup_steps"]==500 and c["lr_min_ratio"]==0.1
assert c["weight_decay"]==0.1
assert all(c[k] is True for k in ("augment_train","augment_dihedral","augment_color","augment_translate"))
assert c["support_aux_loss"]=="none" and c["support_aux_weight"]==0.0
assert c["arch"]["halt_loss_backprop_to_backbone"] is False
PY_GUARD

for a in 8 16 32 64 128; do
  out="$RUN/airv_ladder/airv$a"
  metrics="$out/step_3500/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$RUN/checkpoints/step_3500" \
      --output-dir "$out" --step 3500 global_batch_size=128 \
      "data_paths=[$SUITES/aug$a]" "data_paths_test=[$SUITES/aug$a]" \
      eval_seed=20260803 "evaluators.0.pass_Ks=[1,2,5,10,$a]"
  fi
done

"$PY" - "$RUN" "$SOLUTIONS" <<'PY_SCORE'
import json,sys
from pathlib import Path
run=Path(sys.argv[1]); solutions=json.load(open(sys.argv[2])); rows=[]
def score_submission(submission, solutions):
    assert set(submission)==set(solutions)
    first=top2=total=0
    for task_id,predicted_rows in submission.items():
        expected_rows=solutions[task_id]
        assert len(predicted_rows)==len(expected_rows)
        for predicted,expected in zip(predicted_rows,expected_rows):
            hit1=predicted["attempt_1"]==expected
            first+=int(hit1)
            top2+=int(hit1 or predicted["attempt_2"]==expected)
            total+=1
    return {"attempt_1_query_accuracy":first/total,
            "top_2_query_accuracy":top2/total,
            "attempt_1_query_hits":first,"top_2_query_hits":top2}
for a in (8,16,32,64,128):
    root=run/f"airv_ladder/airv{a}/step_3500"
    metrics=json.load(open(root/"metrics.json"))["metrics"]
    submission=json.load(open(root/"evaluators/ARC/submission.json"))
    direct=score_submission(submission,solutions)
    rows.append({
      "airv":a,
      "submission_task_macro_pass@1":float(metrics["ARC/arc2_holdout30/pass@1"]),
      "submission_task_macro_pass@2":float(metrics["ARC/arc2_holdout30/pass@2"]),
      "submission_task_macro_pass@max":float(metrics[f"ARC/arc2_holdout30/pass@{a}"]),
      "query_micro_pass@1":direct["attempt_1_query_accuracy"],
      "query_micro_pass@2":direct["top_2_query_accuracy"],
      "query_hits@1":direct["attempt_1_query_hits"],
      "query_hits@2":direct["top_2_query_hits"],
    })
payload={
  "status":"complete",
  "comparison":"W2048 step-1.8M under exact W1280 record TTT/AIRV protocol",
  "source_checkpoint":str(run/"checkpoints/step_3500"),
  "ttt":{"optimizer":"adam_atan2","batch":32,"steps":3500,"examples":112000,
         "lr_peak":6e-5,"warmup_steps":500,"lr_min":6e-6,"weight_decay":0.1,"ema":0.999},
  "rows":rows,
}
(run/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SCORE

rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] matched W2048 112k TTT/AIRV ladder complete"
