#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_ATTACK_EXT_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_ATTACK_EXT_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
AAR_ROOT="${DRM_ATTACK_EXT_AAR_ROOT:-$REMOTE_BASE/runs/adversarial_assistant_recurrence_w1024_20260730_repair2}"
EASY_DATA="${DRM_ATTACK_EXT_EASY_DATA:-$ROOT_DIR/data/arc1_easy24_aug32}"
HARD_DATA="${DRM_ATTACK_EXT_HARD_DATA:-$REMOTE_BASE/data/arc15_hard10_aug300}"
OUTPUT_ROOT="${DRM_ATTACK_EXT_OUTPUT_ROOT:-$REMOTE_BASE/runs/aar_attack_extension_w1024_easy24_arc15hard10_20260731}"
TRAIN_BATCH="${DRM_ATTACK_EXT_BATCH:-128}"
EVAL_BATCH="${DRM_ATTACK_EXT_EVAL_BATCH:-256}"
ARMS="shared_edit attack_only"

declare -A EASY_CONFIG=(
  [shared_edit]=cfg_local_arc1_easy_support_w1024_c4_aar_shared_edit_halt_detached_eval
  [attack_only]=cfg_local_arc1_easy_support_w1024_c4_aar_attack_only_edit_halt_detached_eval
)
declare -A HARD_CONFIG=(
  [shared_edit]=cfg_arc15_hard10_support_w1024_c4_aar_shared_edit_eval
  [attack_only]=cfg_arc15_hard10_support_w1024_c4_aar_attack_only_edit_eval
)

[[ ! -e "$OUTPUT_ROOT" ]] || { echo "refusing non-fresh attack-extension root $OUTPUT_ROOT" >&2; exit 1; }
for required in "$PYTHON_BIN" "$SOURCE_CHECKPOINT" "$EASY_DATA/train/dataset.json" \
  "$HARD_DATA/train/dataset.json" "$ROOT_DIR/finetune_checkpoint.py" \
  "$ROOT_DIR/evaluate_checkpoint.py"; do
  [[ -e "$required" ]] || { echo "missing attack-extension dependency: $required" >&2; exit 1; }
done
[[ "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
  echo "attack-extension source SHA mismatch" >&2
  exit 1
}
[[ -f "$AAR_ROOT/COMPLETE" ]] || { echo "AAR prerequisite lacks COMPLETE" >&2; exit 1; }

mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cp "$AAR_ROOT/architecture_manifest.json" "$OUTPUT_ROOT/architecture_manifest.json"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export WANDB_DIR="$OUTPUT_ROOT/wandb"
mkdir -p "$WANDB_DIR"

train_common=(
  --adapt-epochs 10000
  --checkpoint-every 1000
  --recovery-keep 6
  --log-every 100
  --wandb-mode disabled
)
overrides=(
  "global_batch_size=$TRAIN_BATCH"
  optimizer=muon lr=0.0001 muon_lr=0.002 muon_momentum=0.95
  weight_decay=0.1 ema=true ema_rate=0.999
  lr_warmup_steps=0 lr_min_ratio=1.0 seed=0
  save_optimizer_state=false "++disable_compile=true"
)

evaluate_one() {
  local config="$1" data="$2" checkpoint="$3" output="$4" step="$5"
  local metrics="$output/step_${step}/metrics.json"
  [[ -s "$metrics" ]] && return
  "$PYTHON_BIN" evaluate_checkpoint.py \
    --config-name "$config" --checkpoint "$checkpoint" \
    --output-dir "$output" --step "$step" \
    "global_batch_size=$EVAL_BATCH" \
    "data_paths=[$data]" "data_paths_test=[$data]" \
    eval_save_outputs='[preds,labels,inputs,puzzle_identifiers]' \
    "++disable_compile=true"
}

# Exact-resume the two easy24 1k trajectories to 4k and retain 2k/4k states.
for arm in $ARMS; do
  source_state="$AAR_ROOT/easy24/arms/$arm/training_state_step_1000.pt"
  [[ -s "$source_state" ]] || { echo "missing AAR 1k state for $arm" >&2; exit 1; }
  out="$OUTPUT_ROOT/easy24/$arm"
  "$PYTHON_BIN" finetune_checkpoint.py \
    --config-name "${EASY_CONFIG[$arm]}" \
    --checkpoint "$SOURCE_CHECKPOINT" --resume-from "$source_state" \
    --data-path "$EASY_DATA" --output-dir "$out" \
    --max-steps 4000 --ema-snapshot-steps 2000 4000 \
    "${train_common[@]}" "${overrides[@]}"
  mkdir -p "$out/reports"
  cp "$out/finetune_report.json" "$out/reports/finetune_report_step_4000.json"
  for step in 2000 4000; do
    evaluate_one "${EASY_CONFIG[$arm]}" "$EASY_DATA" \
      "$out/step_$step" "$out/eval_ema_step_$step" "$step"
    evaluate_one "${EASY_CONFIG[$arm]}" "$EASY_DATA" \
      "$out/training_state_step_${step}.pt" "$out/eval_live_step_$step" "$step"
  done
done

# Extend the faster control to the attack arm's measured cumulative wall time.
"$PYTHON_BIN" - "$AAR_ROOT" "$OUTPUT_ROOT" <<'PY'
import json, math, sys
from pathlib import Path
aar, out = map(Path, sys.argv[1:])
def seconds(arm):
    prefix=sum(json.loads((aar/"easy24"/"arms"/arm/"reports"/f"finetune_report_step_{s}.json").read_text())["runtime_seconds"]["training_loop_including_interval_saves"] for s in (250,1000))
    extension=json.loads((out/"easy24"/arm/"reports"/"finetune_report_step_4000.json").read_text())["runtime_seconds"]["training_loop_including_interval_saves"]
    return prefix+extension
control, attack=seconds("shared_edit"),seconds("attack_only")
target=4000 if attack <= 1.03*control else int(math.ceil((4000*attack/control)/250)*250)
payload={"schema_version":1,"control_seconds_to_4000":control,"attack_seconds_to_4000":attack,
         "attack_to_control_ratio":attack/control,"control_wall_target":target}
(out/"easy24_wall_plan.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY
wall_target="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["control_wall_target"])' "$OUTPUT_ROOT/easy24_wall_plan.json")"
if (( wall_target > 4000 )); then
  out="$OUTPUT_ROOT/easy24/shared_edit"
  "$PYTHON_BIN" finetune_checkpoint.py \
    --config-name "${EASY_CONFIG[shared_edit]}" \
    --checkpoint "$SOURCE_CHECKPOINT" --resume \
    --data-path "$EASY_DATA" --output-dir "$out" \
    --max-steps "$wall_target" --ema-snapshot-steps "$wall_target" \
    "${train_common[@]}" "${overrides[@]}"
  cp "$out/finetune_report.json" "$out/reports/finetune_report_step_${wall_target}.json"
  evaluate_one "${EASY_CONFIG[shared_edit]}" "$EASY_DATA" \
    "$out/step_$wall_target" "$out/eval_ema_step_$wall_target" "$wall_target"
  evaluate_one "${EASY_CONFIG[shared_edit]}" "$EASY_DATA" \
    "$out/training_state_step_${wall_target}.pt" "$out/eval_live_step_$wall_target" "$wall_target"
fi

# Independent ARC 1.5 hard10 replication from the common source checkpoint.
for arm in $ARMS; do
  out="$OUTPUT_ROOT/arc15_hard10/$arm"
  "$PYTHON_BIN" finetune_checkpoint.py \
    --config-name "${HARD_CONFIG[$arm]}" \
    --checkpoint "$SOURCE_CHECKPOINT" --data-path "$HARD_DATA" \
    --output-dir "$out" --max-steps 4000 \
    --ema-snapshot-steps 1000 4000 \
    "${train_common[@]}" "${overrides[@]}"
  mkdir -p "$out/reports"
  cp "$out/finetune_report.json" "$out/reports/finetune_report_step_4000.json"
  for step in 1000 4000; do
    evaluate_one "${HARD_CONFIG[$arm]}" "$HARD_DATA" \
      "$out/step_$step" "$out/eval_ema_step_$step" "$step"
    evaluate_one "${HARD_CONFIG[$arm]}" "$HARD_DATA" \
      "$out/training_state_step_${step}.pt" "$out/eval_live_step_$step" "$step"
  done
done

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$wall_target" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); wall_target=int(sys.argv[2])
summary={"schema_version":1,"easy24":{},"arc15_hard10":{},"control_wall_target":wall_target}
for suite,steps,total in (("easy24",(2000,4000),24),("arc15_hard10",(1000,4000),10)):
    for arm in ("shared_edit","attack_only"):
        summary[suite][arm]={}
        for step in steps:
            summary[suite][arm][str(step)]={}
            for view in ("live","ema"):
                p=root/suite/arm/f"eval_{view}_step_{step}"/f"step_{step}"/"metrics.json"
                m=json.loads(p.read_text())["metrics"]; a=m["all"]
                summary[suite][arm][str(step)][view]={
                    "pass@1":round(total*m["ARC/pass@1"]),
                    "pass@2":round(total*m["ARC/pass@2"]),
                    "pass@32":round(total*m["ARC/pass@32"]),
                    "accuracy":a["accuracy"],"lm_loss":a["lm_loss"],
                }
(root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print(json.dumps(summary,indent=2,sort_keys=True))
PY

touch "$OUTPUT_ROOT/COMPLETE"
echo "[attack-extension] COMPLETE"
