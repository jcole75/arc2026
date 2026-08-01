#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_ITEMWISE_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_ITEMWISE_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
SOURCE_DATA="${DRM_ITEMWISE_SOURCE_DATA:-$ROOT_DIR/data/arc1_easy24_aug32}"
OUTPUT_ROOT="${DRM_ITEMWISE_OUTPUT_ROOT:-$REMOTE_BASE/runs/itemwise_ttt_w1024_shared_edit_arc1easy24_20260731}"
CONFIG_NAME="${DRM_ITEMWISE_CONFIG_NAME:-cfg_local_arc1_easy_support_w1024_c4_aar_shared_edit_halt_detached_eval}"
TRAIN_BATCH="${DRM_ITEMWISE_TRAIN_BATCH:-128}"
EVAL_BATCH="${DRM_ITEMWISE_EVAL_BATCH:-128}"
STEPS_PER_TASK="${DRM_ITEMWISE_STEPS_PER_TASK:-42}"
POOLED_STEPS="${DRM_ITEMWISE_POOLED_STEPS:-1000}"
POOLED_BATCH="${DRM_ITEMWISE_POOLED_BATCH:-128}"
POOLED_REFERENCE="${DRM_ITEMWISE_POOLED_REFERENCE:-$REMOTE_BASE/runs/adversarial_assistant_recurrence_w1024_20260730_repair2/easy24/arms/shared_edit}"
ADAPT_EPOCHS="${DRM_ITEMWISE_ADAPT_EPOCHS:-4000}"
ALLOW_REPAIR="${DRM_ITEMWISE_ALLOW_REPAIR:-0}"

if [[ -e "$OUTPUT_ROOT" ]]; then
  [[ "$ALLOW_REPAIR" == 1 ]] || {
    echo "refusing non-fresh itemwise root without DRM_ITEMWISE_ALLOW_REPAIR=1: $OUTPUT_ROOT" >&2
    exit 1
  }
  for repair_dependency in "$OUTPUT_ROOT/protocol.json" \
    "$OUTPUT_ROOT/data/itemwise_manifest.json" "$OUTPUT_ROOT/BLOCKED"; do
    [[ -e "$repair_dependency" ]] || {
      echo "refusing repair without preserved artifact: $repair_dependency" >&2
      exit 1
    }
  done
fi
for required in "$PYTHON_BIN" "$SOURCE_CHECKPOINT" "$SOURCE_DATA/train/dataset.json" \
  "$ROOT_DIR/finetune_checkpoint.py" "$ROOT_DIR/evaluate_checkpoint.py" \
  "$ROOT_DIR/scripts/build_itemwise_arc_dataset.py"; do
  [[ -e "$required" ]] || { echo "missing itemwise dependency: $required" >&2; exit 1; }
done
[[ "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
  echo "itemwise source checkpoint SHA mismatch" >&2
  exit 1
}

mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export WANDB_DIR="$OUTPUT_ROOT/wandb"
mkdir -p "$WANDB_DIR"

if [[ ! -s "$OUTPUT_ROOT/data/itemwise_manifest.json" ]]; then
  "$PYTHON_BIN" scripts/build_itemwise_arc_dataset.py \
    --source "$SOURCE_DATA" --output "$OUTPUT_ROOT/data"
fi

"$PYTHON_BIN" - "$OUTPUT_ROOT/protocol.json" "$OUTPUT_ROOT/data/itemwise_manifest.json" \
  "$STEPS_PER_TASK" "$TRAIN_BATCH" "$POOLED_STEPS" "$POOLED_BATCH" <<'PY'
import json, sys
from pathlib import Path
out, manifest_path = map(Path, sys.argv[1:3])
steps, batch, pooled_steps, pooled_batch = map(int, sys.argv[3:])
manifest = json.loads(manifest_path.read_text())
assert manifest["task_count"] == 24
payload = {
    "schema_version": 1,
    "design": "fresh full-weight checkpoint reset per parent ARC task",
    "task_count": manifest["task_count"],
    "steps_per_task": steps,
    "train_batch": batch,
    "itemwise_total_optimizer_steps": steps * manifest["task_count"],
    "itemwise_total_examples": steps * batch * manifest["task_count"],
    "pooled_reference_steps": pooled_steps,
    "pooled_reference_batch": pooled_batch,
    "pooled_reference_examples": pooled_steps * pooled_batch,
    "example_ratio_itemwise_to_pooled": (
        steps * batch * manifest["task_count"] / (pooled_steps * pooled_batch)
    ),
    "selection": "preregistered 42 steps because 1000*128/24/128 = 41.6667",
}
encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if out.exists():
    assert out.read_text() == encoded, "existing protocol does not match requested repair"
else:
    out.write_text(encoded)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

while IFS=$'\t' read -r task_id task_path; do
  task_data="$OUTPUT_ROOT/data/$task_path"
  task_root="$OUTPUT_ROOT/tasks/$task_id"
  adapt_root="$task_root/adapt"
  live_metrics="$task_root/eval_live/step_${STEPS_PER_TASK}/metrics.json"
  ema_metrics="$task_root/eval_ema/step_${STEPS_PER_TASK}/metrics.json"
  mkdir -p "$task_root"

  if [[ ! -s "$adapt_root/training_state_step_${STEPS_PER_TASK}.pt" ]]; then
    resume_args=()
    [[ -s "$adapt_root/latest_training_state.json" ]] && resume_args+=(--resume)
    "$PYTHON_BIN" finetune_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$task_data" \
      --output-dir "$adapt_root" \
      --adapt-epochs "$ADAPT_EPOCHS" \
      --max-steps "$STEPS_PER_TASK" \
      --checkpoint-every 14 \
      --recovery-keep 2 \
      --log-every 14 \
      --wandb-mode disabled \
      "${resume_args[@]}" \
      "global_batch_size=$TRAIN_BATCH" \
      optimizer=muon lr=0.0001 muon_lr=0.002 muon_momentum=0.95 \
      weight_decay=0.1 ema=true ema_rate=0.999 \
      lr_warmup_steps=0 lr_min_ratio=1.0 seed=0 \
      save_optimizer_state=false "++disable_compile=true"
  fi

  [[ -s "$adapt_root/training_state_step_${STEPS_PER_TASK}.pt" ]] || {
    echo "missing exact live checkpoint after adaptation: $adapt_root/training_state_step_${STEPS_PER_TASK}.pt" >&2
    exit 1
  }
  [[ -s "$adapt_root/step_${STEPS_PER_TASK}" ]] || {
    echo "missing exact EMA checkpoint after adaptation: $adapt_root/step_${STEPS_PER_TASK}" >&2
    exit 1
  }

  if [[ ! -s "$ema_metrics" ]]; then
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$adapt_root/step_${STEPS_PER_TASK}" \
      --output-dir "$task_root/eval_ema" \
      --step "$STEPS_PER_TASK" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$task_data]" "data_paths_test=[$task_data]" \
      eval_save_outputs='[preds,labels,inputs,puzzle_identifiers]' \
      "++disable_compile=true"
  fi
  if [[ ! -s "$live_metrics" ]]; then
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$adapt_root/training_state_step_${STEPS_PER_TASK}.pt" \
      --output-dir "$task_root/eval_live" \
      --step "$STEPS_PER_TASK" \
      "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$task_data]" "data_paths_test=[$task_data]" \
      eval_save_outputs='[preds,labels,inputs,puzzle_identifiers]' \
      "++disable_compile=true"
  fi
done < <("$PYTHON_BIN" - "$OUTPUT_ROOT/data/itemwise_manifest.json" <<'PY'
import json, sys
for item in json.load(open(sys.argv[1]))["tasks"]:
    print(f"{item['task_id']}\t{item['relative_path']}")
PY
)

"$PYTHON_BIN" - "$OUTPUT_ROOT" "$POOLED_REFERENCE" "$STEPS_PER_TASK" <<'PY'
import json, statistics, sys
from pathlib import Path
root, pooled = map(Path, sys.argv[1:3]); step = int(sys.argv[3])
manifest = json.loads((root/"data/itemwise_manifest.json").read_text())
summary = {"schema_version": 1, "task_count": len(manifest["tasks"]), "step": step}
for view in ("live", "ema"):
    rows=[]; solved={1:[], 2:[], 32:[]}
    for item in manifest["tasks"]:
        task=item["task_id"]
        path=root/"tasks"/task/f"eval_{view}"/f"step_{step}"/"metrics.json"
        payload=json.loads(path.read_text()); metrics=payload["metrics"]; smooth=metrics["all"]
        row={"task_id":task, "pass@1":metrics["ARC/pass@1"],
             "pass@2":metrics["ARC/pass@2"], "pass@32":metrics["ARC/pass@32"],
             "accuracy":smooth["accuracy"], "lm_loss":smooth["lm_loss"]}
        rows.append(row)
        for k in solved:
            if row[f"pass@{k}"] > 0: solved[k].append(task)
    reference_path=pooled/f"eval_{view}_step_1000"/"step_1000"/"metrics.json"
    reference=json.loads(reference_path.read_text())["metrics"]
    summary[view]={
        "pass_counts":{f"pass@{k}":len(solved[k]) for k in solved},
        "solved_task_ids":{f"pass@{k}":solved[k] for k in solved},
        "macro_accuracy":statistics.fmean(row["accuracy"] for row in rows),
        "macro_lm_loss":statistics.fmean(row["lm_loss"] for row in rows),
        "per_task":rows,
        "pooled_reference":{
            "pass@1":reference["ARC/pass@1"],
            "pass@2":reference["ARC/pass@2"],
            "pass@32":reference["ARC/pass@32"],
            "accuracy":reference["all"]["accuracy"],
            "lm_loss":reference["all"]["lm_loss"],
        },
    }
(root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print(json.dumps(summary,indent=2,sort_keys=True))
PY

if [[ -e "$OUTPUT_ROOT/BLOCKED" ]]; then
  mv "$OUTPUT_ROOT/BLOCKED" "$OUTPUT_ROOT/RESOLVED_BLOCKED_STEP_BUDGET_REPAIR1"
fi
touch "$OUTPUT_ROOT/COMPLETE"
echo "[itemwise] COMPLETE"
