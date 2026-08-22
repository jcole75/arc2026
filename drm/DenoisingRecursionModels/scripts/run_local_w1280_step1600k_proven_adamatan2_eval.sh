#!/usr/bin/env bash
set -Eeuo pipefail

# Clean width-1280 step-1.6M comparability anchor.
# This intentionally reproduces the established width-1280 Adam-Atan2 recipe:
# batch 32, 3,500 fresh optimizer updates, 500-step warmup, cosine 6e-5 -> 6e-6,
# EMA 0.999, online D4/color/translation augmentation, then AIRV 8..128.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$EXT/arc2026-data/drm/arc2_holdout30_aug300}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_step1600k_proven_adamatan2_20260813}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval
SOLUTIONS=/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE" && test -s "$TRAIN_DATA/train/all__inputs.npy"
test -s "$SOLUTIONS"
mkdir -p "$RUN/checkpoints" "$RUN/airv_ladder"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if ! test -s "$RUN/checkpoints/step_3500"; then
  env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
    --output-dir "$RUN/checkpoints" --adapt-epochs 3500 --max-steps 3500 \
    --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
    --ema-snapshot-steps 2500 3500 --ema-rate 0.999 --wandb-mode disabled \
    global_batch_size=32 seed=0 optimizer=adam_atan2 lr=6e-5 \
    lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 \
    support_aux_loss=none support_aux_weight=0.0 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi

"$PY" - "$RUN/checkpoints/finetune_report.json" "$SOURCE" <<'PY_GUARD'
import json, sys
r=json.load(open(sys.argv[1])); a=r["adaptation"]; c=a["config"]
assert r["source"]["checkpoint"] == sys.argv[2]
assert a["optimizer_steps"] == 3500 and a["global_batch_size"] == 32
assert a["ema"] == {"enabled": True, "rate": 0.999, "materialized_for_snapshots": True, "live_model_mutated_for_snapshots": False}
assert c["optimizer"] == "adam_atan2" and c["lr"] == 6e-5
assert c["lr_warmup_steps"] == 500 and c["lr_min_ratio"] == 0.1
assert all(c[k] is True for k in ("augment_train", "augment_dihedral", "augment_color", "augment_translate"))
assert c["support_aux_loss"] == "none" and c["support_aux_weight"] == 0.0
print("validated proven W1280 Adam-Atan2 TTT protocol")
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
import json, sys
from pathlib import Path
from kaggle_drm_runner import score_submission
run=Path(sys.argv[1]); solutions=json.load(open(sys.argv[2])); rows=[]
for a in (8,16,32,64,128):
    mp=run/f"airv_ladder/airv{a}/step_3500/metrics.json"
    sp=run/f"airv_ladder/airv{a}/step_3500/evaluators/ARC/submission.json"
    metrics=json.load(open(mp))["metrics"]
    submission={k.split("::")[-1]:v for k,v in json.load(open(sp)).items()}
    direct=score_submission(submission, solutions)
    rows.append({
        "airv":a,
        "direct_50_query_pass@1":direct["attempt_1_query_accuracy"],
        "direct_50_query_pass@2":direct["top_2_query_accuracy"],
        "direct_50_query_hits@1":direct["attempt_1_query_hits"],
        "direct_50_query_hits@2":direct["top_2_query_hits"],
        "direct_30_task_hits@1":direct["attempt_1_task_hits"],
        "direct_30_task_hits@2":direct["top_2_task_hits"],
        "materialized_view_metrics":metrics,
        "metrics_path":str(mp), "submission_path":str(sp),
    })
payload={"status":"complete","source":str(run/"checkpoints/step_3500"),
         "ttt":{"optimizer":"adam_atan2","batch":32,"steps":3500,"examples":112000,
                "lr_peak":6e-5,"warmup_steps":500,"lr_min":6e-6,"ema":0.999},
         "rows":rows}
(run/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SCORE

touch "$RUN/COMPLETE"
echo "[$(date -Is)] W1280 step-1.6M proven Adam-Atan2 evaluation complete"
