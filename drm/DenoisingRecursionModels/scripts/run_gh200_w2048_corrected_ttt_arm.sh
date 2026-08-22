#!/usr/bin/env bash
set -Eeuo pipefail

# Equal-exposure W2048 TTT screen using the current dynamic online complete-task
# leave-one-out protocol. Run one arm per process so separate GH200s can share
# the screen without sharing mutable launcher state.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_ROOT="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5"
SOURCE="$SOURCE_ROOT/step_1600000"
SOURCE_SHA=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
DATA0="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
DATA8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
ARM="${DRM_ARM:?set DRM_ARM}"
RUN_BASE="${DRM_RUN_BASE:-$BASE/runs/drm_w2048_corrected_ttt_screen_20260812}"
RUN="$RUN_BASE/$ARM"
STEPS="${DRM_TTT_STEPS:-414}"
BATCH="${DRM_TTT_BATCH:-32}"
EVAL_BATCH="${DRM_EVAL_BATCH:-192}"
EMA_RATE="${DRM_EMA_RATE:-0.9961200154774519}"
TRAIN_SEED="${DRM_TRAIN_SEED:-0}"

case "$ARM" in
  adamatan_3e5) OPT=adam_atan2; LR=3e-5; MUON_LR=0; WARMUP=50 ;;
  adamatan_6e5) OPT=adam_atan2; LR=6e-5; MUON_LR=0; WARMUP=50 ;;
  adamatan_1e4_const) OPT=adam_atan2; LR=1e-4; MUON_LR=0; WARMUP=0 ;;
  adamw_1e4) OPT=adamw; LR=1e-4; MUON_LR=0; WARMUP=50 ;;
  muon_0015) OPT=muon; LR=1e-4; MUON_LR=0.0015; WARMUP=50 ;;
  muon_0020) OPT=muon; LR=1e-4; MUON_LR=0.0020; WARMUP=50 ;;
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac

for path in "$PY" "$SOURCE" "$SOURCE_ROOT/all_config.yaml" \
  "$DATA0/eval_suite_manifest.json" "$DATA8/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN/checkpoints" "$RUN/eval_airv8" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "arm already owned: $ARM"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { status=$?; trap - ERR INT TERM; printf '[%s] status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"; exit "$status"; }
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -s "$RUN/checkpoints/step_$STEPS"; then
  args=(
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG"
    --checkpoint "$SOURCE" --data-path "$DATA0" --output-dir "$RUN/checkpoints"
    --online-steps "$STEPS" --log-every 25 --checkpoint-every 500
    --recovery-keep 2 --ema-snapshot-steps "$STEPS" --ema-rate "$EMA_RATE"
    --wandb-mode online --wandb-project arc2026-drm
    --wandb-run-name "drm_w2048_corrected_ttt_${ARM}_b${BATCH}_s${STEPS}_20260812"
    global_batch_size="$BATCH" optimizer="$OPT" lr="$LR"
    seed="$TRAIN_SEED"
    lr_warmup_steps="$WARMUP" lr_min_ratio=1.0 weight_decay=0.1
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  )
  if test "$OPT" = muon; then args+=(muon_lr="$MUON_LR" muon_momentum=0.95); fi
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" "${args[@]}"
fi

REPORT="$RUN/checkpoints/finetune_report.json"
CHECKPOINT="$RUN/checkpoints/step_$STEPS"
"$PY" - "$REPORT" "$STEPS" "$BATCH" "$OPT" "$LR" "$WARMUP" "$EMA_RATE" <<'PY_AUDIT'
import json, math, sys
from pathlib import Path
p=Path(sys.argv[1]); steps=int(sys.argv[2]); batch=int(sys.argv[3])
opt=sys.argv[4]; lr=float(sys.argv[5]); warm=int(sys.argv[6]); ema=float(sys.argv[7])
x=json.loads(p.read_text()); a=x["adaptation"]; c=a["config"]
assert a["optimizer_steps"] == steps and a["support_complete_puzzles"] is True
assert c["online_train_steps"] == steps and c["epochs"] == 1
assert c["global_batch_size"] == batch and c["optimizer"] == opt
assert math.isclose(float(c["lr"]), lr) and int(c["lr_warmup_steps"]) == warm
assert c["augment_train"] and c["augment_dihedral"] and c["augment_color"] and c["augment_translate"]
assert a["ema"]["enabled"] and math.isclose(float(a["ema"]["rate"]), ema)
assert steps * 27 <= int(a["invocation_effective_examples"]) <= steps * 33
PY_AUDIT

METRICS="$RUN/eval_airv8/step_$STEPS/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$CHECKPOINT" \
    --output-dir "$RUN/eval_airv8" --step "$STEPS" \
    global_batch_size="$EVAL_BATCH" "data_paths=[$DATA8]" "data_paths_test=[$DATA8]" \
    eval_seed=20260810 "evaluators.0.pass_Ks=[1,2,5,8]" \
    +evaluators.0.save_view_diagnostics=true
fi

"$PY" - "$RUN" "$ARM" "$SOURCE" "$SOURCE_SHA" "$CHECKPOINT" "$REPORT" "$METRICS" "$TRAIN_SEED" <<'PY_SUMMARY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1]); arm=sys.argv[2]; source=Path(sys.argv[3]); source_sha=sys.argv[4]
checkpoint=Path(sys.argv[5]); report=json.loads(Path(sys.argv[6]).read_text())
payload=json.loads(Path(sys.argv[7]).read_text()); m=payload["metrics"]; a=report["adaptation"]; c=a["config"]
train_seed=int(sys.argv[8])
assert hashlib.sha256(source.read_bytes()).hexdigest() == source_sha
row={"status":"complete","arm":arm,"source_checkpoint":str(source),
 "source_sha256":source_sha,"checkpoint":str(checkpoint),
 "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
 "optimizer":c["optimizer"],"learning_rate":float(c["lr"]),
 "muon_lr":float(c.get("muon_lr",0)) if c["optimizer"] == "muon" else 0.0,
 "warmup_steps":int(c["lr_warmup_steps"]),
 "batch":int(c["global_batch_size"]),"optimizer_steps":int(a["optimizer_steps"]),
 "train_seed":train_seed,
 "effective_examples":int(a["invocation_effective_examples"]),
 "ema_rate":float(a["ema"]["rate"]),
 "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
 "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
 "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
 "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
 "protocol":"dynamic online complete-task leave-one-out; fresh augmentation; no replay",
 "query_labels_loaded_by_ttt":False}
(root/"summary.json").write_text(json.dumps(row,indent=2,sort_keys=True)+"\n")
print(json.dumps(row,indent=2,sort_keys=True))
PY_SUMMARY

find "$RUN/checkpoints" -name 'training_state_step_*.pt' -delete
rm -rf "$RUN/torchinductor_cache"
rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
