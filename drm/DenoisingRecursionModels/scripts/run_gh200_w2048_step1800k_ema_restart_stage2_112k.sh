#!/usr/bin/env bash
set -Eeuo pipefail

# Stage 2 of the holdout30 TTT experiment. Start a fresh optimizer, warmup,
# scheduler, and EMA from the stage-1 EMA checkpoint; do not restore the
# stage-1 optimizer/recovery state.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
STAGE1="$BASE/runs/drm_w2048_step1800k_matched_w1280_112k_20260813"
SOURCE="$STAGE1/checkpoints/step_3500"
DATA="$BASE/data/drm_w1280_record_protocol_20260813/arc2_holdout30_aug300"
SUITES="$BASE/data/drm_w1280_record_protocol_20260813/suites_complete"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1800k_ema_restart_stage2_112k_20260813}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
SOLUTIONS="$SUITES/aug128/source/arc_eval_suite_evaluation_solutions.json"

test -f "$STAGE1/COMPLETE" && test -s "$STAGE1/summary.json"
test -x "$PY" && test -s "$SOURCE" && test -s "$SOLUTIONS"
test -s "$DATA/train/all__inputs.npy"
for a in 8 16 32 64 128; do test -s "$SUITES/aug$a/test/all__inputs.npy"; done

mkdir -p "$RUN"/{checkpoints,airv_ladder,airv8_mid,analysis,wandb}
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "[%s] blocked status=%s\n" "$(date -Is)" "$status" > "$RUN/BLOCKED"; exit "$status"' ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_step1800k_ema_restart_stage2_112k.sh
  sha256sum "$SOURCE" > "$RUN/analysis/stage1_ema_source.sha256"
  "$PY" - "$SOURCE" <<'PY_SOURCE'
import sys,torch
x=torch.load(sys.argv[1],map_location="cpu",weights_only=False)
assert int(x["step"])==3500 and "model_state_dict" in x
assert "optimizer_state_dicts" not in x
PY_SOURCE
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

if ! test -s "$RUN/checkpoints/step_3500"; then
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u finetune_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$DATA" \
      --output-dir "$RUN/checkpoints" --adapt-epochs 3500 --max-steps 3500 \
      --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
      --ema-snapshot-steps 1750 3500 --ema-rate 0.999 --wandb-mode online \
      --wandb-project arc2026-drm-ema-restart-ttt \
      --wandb-run-name drm_w2048_step1800k_ema_restart_stage2_112k_20260813 \
      --wandb-run-id drm-w2048-step1800k-ema-restart-stage2-112k-20260813 \
      global_batch_size=32 seed=0 optimizer=adam_atan2 lr=6e-5 \
      lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true
fi

"$PY" - "$RUN/checkpoints/finetune_report.json" "$SOURCE" <<'PY_GUARD'
import json,sys
r=json.load(open(sys.argv[1])); a=r["adaptation"]; c=a["config"]
assert r["source"]["checkpoint"]==sys.argv[2] and r["source"]["step"]==3500
resume=r["resume"]
assert resume["enabled"] is False
assert resume["checkpoint"] is None and resume["resumed_from_step"]==0
assert a["optimizer_steps"]==3500 and a["global_batch_size"]==32
assert a["invocation_effective_examples"]==112000
assert a["ema"]["enabled"] and a["ema"]["rate"]==0.999
assert c["optimizer"]=="adam_atan2" and c["lr"]==6e-5
assert c["lr_warmup_steps"]==500 and c["lr_min_ratio"]==0.1
assert c["weight_decay"]==0.1 and not c.get("augment_color_include_black",False)
assert not c.get("augment_color_balanced",False)
PY_GUARD

evaluate() {
  local step="$1" a="$2" out metrics
  out="$RUN/airv_ladder/airv$a"
  [[ "$step" == 1750 ]] && out="$RUN/airv8_mid"
  metrics="$out/step_$step/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$RUN/checkpoints/step_$step" \
      --output-dir "$out" --step "$step" global_batch_size=128 \
      "data_paths=[$SUITES/aug$a]" "data_paths_test=[$SUITES/aug$a]" \
      eval_seed=20260803 "evaluators.0.pass_Ks=[1,2,5,10,$a]"
  fi
}

evaluate 1750 8
for a in 8 16 32 64 128; do evaluate 3500 "$a"; done

"$PY" - "$RUN" "$STAGE1/summary.json" "$SOLUTIONS" <<'PY_SCORE'
import json,sys
from pathlib import Path
run=Path(sys.argv[1]); stage1=json.load(open(sys.argv[2])); solutions=json.load(open(sys.argv[3]))
def score_submission(submission):
    assert set(submission)==set(solutions)
    first=top2=total=0
    for task_id,predicted_rows in submission.items():
        for predicted,expected in zip(predicted_rows,solutions[task_id]):
            hit1=predicted["attempt_1"]==expected
            first+=int(hit1); top2+=int(hit1 or predicted["attempt_2"]==expected); total+=1
    return first,top2,total
def row(step,a,root):
    m=json.load(open(root/f"step_{step}/metrics.json"))["metrics"]
    submission=json.load(open(root/f"step_{step}/evaluators/ARC/submission.json"))
    first,top2,total=score_submission(submission)
    return {"stage2_step":step,"cumulative_nominal_examples":112000+step*32,"airv":a,
      "submission_task_macro_pass@1":float(m["ARC/arc2_holdout30/pass@1"]),
      "submission_task_macro_pass@2":float(m["ARC/arc2_holdout30/pass@2"]),
      "submission_task_macro_pass@max":float(m[f"ARC/arc2_holdout30/pass@{a}"]),
      "query_micro_pass@1":first/total,"query_micro_pass@2":top2/total,
      "query_hits@1":first,"query_hits@2":top2}
rows=[row(1750,8,run/"airv8_mid")]
for a in (8,16,32,64,128): rows.append(row(3500,a,run/f"airv_ladder/airv{a}"))
payload={"status":"complete","comparison":"fresh TTT restart from W2048 stage-1 EMA",
 "stage1_summary":sys.argv[2],"stage1_rows":stage1["rows"],
 "stage2":{"source":str(run.parent/"drm_w2048_step1800k_matched_w1280_112k_20260813/checkpoints/step_3500"),
  "optimizer_state_restored":False,"fresh_optimizer":True,"fresh_ema":True,
  "batch":32,"steps":3500,"examples":112000,"lr_peak":6e-5,
  "warmup_steps":500,"lr_min":6e-6,"weight_decay":0.1,"ema":0.999},"rows":rows}
(run/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SCORE

find "$RUN" -type f \( -name metrics.json -o -name submission.json -o -name candidate_diagnostics.json \) -print0 | sort -z | xargs -0 sha256sum > "$RUN/analysis/terminal_artifact_checksums.sha256"
sha256sum "$RUN/summary.json" >> "$RUN/analysis/terminal_artifact_checksums.sha256"
rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] W2048 EMA-restart stage-2 TTT/AIRV ladder complete"
