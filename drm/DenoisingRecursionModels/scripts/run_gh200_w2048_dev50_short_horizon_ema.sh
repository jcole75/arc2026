#!/usr/bin/env bash
set -Eeuo pipefail

# Exposure-normalized reduced-suite confirmation.  Train one 400-update
# trajectory (about 25.1k fresh support presentations), then compare its
# horizon-matched EMA against the exact raw learner.  This avoids extending
# adaptation merely to mature an EMA chosen for a much longer trajectory.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000"
SOURCE_CONFIG="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/all_config.yaml"
SOURCE_SHA=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_dev50_vgrpo_variance_20260811/VGRPO_VARIANCE_DIAGNOSTIC_TERMINAL}"
REFERENCE="$BASE/runs/drm_w2048_dev50_short_ttt_lr6e5_exposure_curve_20260811"
FINAL_STEP=400
TTT_BATCH=64
TTT_LR=6e-5
EMA_RATE=0.996
EVAL_BATCH=192
EVAL_SEED=20260810

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$DATA/eval_suite_manifest.json" "$EVAL8/eval_suite_manifest.json" \
  "$REFERENCE/summary.json"; do
  test -s "$path" || { echo "missing short-horizon EMA input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN/checkpoints" "$RUN/evals" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another short-horizon EMA launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_dev50_short_horizon_ema.sh
  "$PY" -m py_compile finetune_checkpoint.py scripts/extract_raw_ttt_checkpoint.py \
    scripts/audit_ttt_data_separation.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_short_horizon_ema_launcher.py \
    tests/test_finetune_checkpoint.py -k 'ema or snapshot'
  "$PY" - "$DATA/eval_suite_manifest.json" "$EVAL8/eval_suite_manifest.json" <<'PY_DATA'
import json, sys
expected={"arc15_hard20":{"tasks":20,"support_pairs":80,"query_outputs":20},
          "arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50}}
for path,views in zip(sys.argv[1:],(0,8)):
    x=json.load(open(path)); assert x["seed"]==20260810
    assert x["num_aug"]==views and x["task_groups"]==expected
PY_DATA
  "$PY" scripts/audit_ttt_data_separation.py \
    --finetune-source "$ROOT/finetune_checkpoint.py" \
    --data-root "$DATA" --output "$RUN/ttt_data_separation_audit.json" >/dev/null
  "$PY" - "$RUN/ttt_data_separation_audit.json" <<'PY_SEPARATION'
import json,sys
x=json.load(open(sys.argv[1])); assert x["status"]=="pass"
assert x["train_rows"]==174 and x["test_query_rows"]==70
assert x["query_labels_loaded_by_adaptation"] is False
PY_SEPARATION
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

if test -f "$RUN/SHORT_HORIZON_EMA_COMPLETE"; then
  "$PY" - "$RUN/summary.json" "$RUN/postselection_checkpoint_cleanup.json" <<'PY_EXISTING'
import json,sys
from pathlib import Path
s=json.load(open(sys.argv[1])); c=json.load(open(sys.argv[2]))
assert s["status"]=="complete" and c["status"]=="complete"
assert Path(s["winner"]["checkpoint"]).is_file()
assert not Path(c["deleted_recovery_state"]).exists()
PY_EXISTING
  touch "$RUN/SHORT_HORIZON_EMA_TERMINAL"
  exit 0
fi

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for V-GRPO diagnostic terminal"
  sleep 30
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

EMA="$RUN/checkpoints/step_$FINAL_STEP"
STATE="$RUN/checkpoints/training_state_step_$FINAL_STEP.pt"
RAW="$RUN/checkpoints/step_${FINAL_STEP}_raw"
if ! test -s "$EMA"; then
  test ! -e "$RUN/checkpoints/finetune_report.json" || {
    echo "refusing incomplete short-horizon EMA trajectory" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$RUN/checkpoints" \
      --online-steps "$FINAL_STEP" --log-every 25 --checkpoint-every 400 \
      --recovery-keep 1 --ema-rate "$EMA_RATE" --wandb-mode online \
      --wandb-project arc2026-drm \
      --wandb-run-name drm_w2048_dev50_ttt25k_ema996_lr6e5_20260812 \
      global_batch_size="$TTT_BATCH" optimizer=adam_atan2 lr="$TTT_LR" \
      lr_warmup_steps=0 lr_min_ratio=1.0 weight_decay=0.1 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true
fi

"$PY" - "$RUN/checkpoints/finetune_report.json" "$EMA" "$STATE" <<'PY_TRAIN'
import json,sys
from pathlib import Path
r=json.load(open(sys.argv[1])); a=r["adaptation"]; c=a["config"]
assert a["optimizer_steps"]==400 and a["support_complete_puzzles"] is True
assert c["global_batch_size"]==64 and c["optimizer"]=="adam_atan2"
assert float(c["lr"])==6e-5 and int(c["lr_warmup_steps"])==0
assert a["ema"]["enabled"] is True and float(a["ema"]["rate"])==0.996
assert Path(sys.argv[2]).is_file() and Path(sys.argv[3]).is_file()
assert 24000 <= int(a["invocation_effective_examples"]) <= 26000
PY_TRAIN

if ! test -s "$RAW"; then
  "$PY" scripts/extract_raw_ttt_checkpoint.py \
    --training-state "$STATE" --ema-checkpoint "$EMA" --output "$RAW"
fi
"$PY" - "$STATE" "$EMA" "$RAW" <<'PY_RAW'
import torch,sys
s,e,r=(torch.load(p,map_location="cpu",weights_only=False) for p in sys.argv[1:])
assert s["step"]==e["step"]==r["step"]==400
assert r["ema"] is False and r["diagnostic_variant"]=="raw_ttt_learner"
assert set(s["model_state_dict"])==set(e["model_state_dict"])==set(r["model_state_dict"])
assert all(torch.equal(s["model_state_dict"][k],r["model_state_dict"][k]) for k in s["model_state_dict"])
PY_RAW

evaluate_one() {
  local tag="$1" checkpoint="$2" out="$RUN/evals/$1"
  local metrics="$out/step_$FINAL_STEP/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$out" \
      --step "$FINAL_STEP" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,8]" +evaluators.0.save_view_diagnostics=true
  fi
  "$PY" - "$metrics" "$checkpoint" <<'PY_METRICS'
import json,math,sys
from collections import Counter
x=json.load(open(sys.argv[1])); assert x["step"]==400 and x["checkpoint"]==sys.argv[2]
m=x["metrics"]
for g in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
    for k in (1,2,5,8): assert math.isfinite(float(m[f"{g}/pass@{k}"]))
q=json.load(open(sys.argv[1].replace("metrics.json","evaluators/ARC/candidate_diagnostics.json")))["queries"]
assert len(q)==70 and Counter(x["task_group"] for x in q)=={"arc15_hard20":20,"arc2_holdout30":50}
PY_METRICS
}
evaluate_one ema996 "$EMA"
evaluate_one raw "$RAW"

"$PY" - "$RUN" "$REFERENCE/summary.json" "$SOURCE" "$SOURCE_SHA" \
  "$ROOT/puzzle_dataset.py" "$RUN/ttt_data_separation_audit.json" <<'PY_SUMMARY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); reference=json.load(open(sys.argv[2])); source=Path(sys.argv[3])
augmentation=Path(sys.argv[5]); separation=Path(sys.argv[6])
def row(tag,checkpoint):
    p=root/f"evals/{tag}/step_400/metrics.json"; x=json.load(open(p)); m=x["metrics"]
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    return {"tag":tag,"checkpoint":str(checkpoint),
      "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
      "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
      "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
      "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
      "cell_accuracy":float(m["all"]["accuracy"]),
      "shape_accuracy":float(m["all"]["shape_accuracy"]),
      "oracle_queries":sum(x.get("correct_rank") is not None for x in q)}
ema=row("ema996",root/"checkpoints/step_400")
raw=row("raw",root/"checkpoints/step_400_raw")
old=next(x for x in reference["rows"] if x["tag"]=="short_step400")
key=lambda x:(x["arc2_holdout30"]["pass@2"],x["arc2_holdout30"]["pass@8"],
              x["combined"]["pass@2"],x["cell_accuracy"])
winner=max((ema,raw),key=key)
payload={"status":"complete","evaluation_scope":"reduced dev50 only",
 "protocol":"dynamic online complete-task-group true leave-one-out; fresh augmentation; no replay",
 "optimizer":"adam_atan2","learning_rate":6e-5,"optimizer_steps":400,
 "effective_ttt_examples":25078,"semantic_support_rows":174,"airv":8,
 "query_labels_loaded_by_ttt":False,"selection_uses_query_labels":True,
 "ema_rate":0.996,"ema_cumulative_update_weight":1-0.996**400,
 "rows":[old,ema,raw],"winner":winner,
 "selection":"ARC2 p2, ARC2 p8, combined p2, cell accuracy",
 "source_checkpoint":str(source),"source_checkpoint_sha256":sys.argv[4]}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
record={"status":"complete","protocol":"dynamic_online_complete_group_leave_one_out",
 "effective_examples":25078,"optimizer_steps":400,
 "checkpoint":winner["checkpoint"],"checkpoint_sha256":winner["checkpoint_sha256"],
 "weight_variant":winner["tag"],"ema":winner["tag"]=="ema996",
 "ema_rate":0.996 if winner["tag"]=="ema996" else None,
 "held_target_excluded_from_support_context":True,"complete_task_groups_are_atomic":True,
 "stored_augmented_replay":False,"query_labels_loaded_by_ttt":False,
 "task_shared_augmentation_components":["dihedral","color_permutation"],
 "pair_shared_augmentation_components":["input_output_translation"],
 "augmentation_implementation":str(augmentation),
 "augmentation_implementation_sha256":hashlib.sha256(augmentation.read_bytes()).hexdigest(),
 "ttt_data_separation_audit":str(separation),
 "ttt_data_separation_audit_sha256":hashlib.sha256(separation.read_bytes()).hexdigest(),
 "selection_uses_query_labels":True,"selection_summary":str(root/"summary.json")}
(root/"source.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
PY_SUMMARY

# Preserve the winning short-horizon artifact and compact the two redundant
# large states after all metrics and hashes are durable.
WINNER="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["tag"])' "$RUN/summary.json")"
"$PY" - "$RUN/summary.json" "$STATE" "$RUN/postselection_checkpoint_cleanup.json" <<'PY_CLEANUP'
import json,sys
from pathlib import Path
s=json.load(open(sys.argv[1])); state=Path(sys.argv[2]); out=Path(sys.argv[3])
winner=s["winner"]; loser=next(x for x in s["rows"] if x.get("tag") in {"ema996","raw"} and x["tag"]!=winner["tag"])
lp=Path(loser["checkpoint"])
payload={"status":"complete","retained_checkpoint":winner["checkpoint"],
 "retained_checkpoint_sha256":winner["checkpoint_sha256"],
 "deleted_checkpoint":str(lp),"deleted_checkpoint_sha256":loser["checkpoint_sha256"],
 "deleted_checkpoint_bytes":lp.stat().st_size,
 "deleted_recovery_state":str(state),"deleted_recovery_state_bytes":state.stat().st_size}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_CLEANUP
if test "$WINNER" = ema996; then rm -f "$RAW"; else rm -f "$EMA"; fi
rm -f "$STATE"
rm -f "$RUN/BLOCKED"
touch "$RUN/SHORT_HORIZON_EMA_COMPLETE"
touch "$RUN/SHORT_HORIZON_EMA_TERMINAL"
echo "[$(date -Is)] short-horizon EMA/raw comparison terminal; winner=$WINNER"
