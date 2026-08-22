#!/usr/bin/env bash
set -Eeuo pipefail

# Build the common post-TTT source for bounded W2048 RL experiments.  This is
# intentionally separate from historical full-suite TTT artifacts: every
# support pair is held out against the remaining supports in its task, task
# groups stay atomic, and each revisit draws a fresh online augmentation.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_pmpo_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_holderpo_geometric_p0_replication_20260811/HOLDER_GEOMETRIC_REPLICATION_TERMINAL}"
SOURCE_ROOT="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5"
SOURCE="$SOURCE_ROOT/step_1600000"
SOURCE_SHA=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_dev50_online_loo_ttt_source_20260811}"
BATCHES="${DRM_TTT_BATCHES:-32 48 64 80 96}"
read -r -a BATCH_VALUES <<<"$BATCHES"
TARGET_EXAMPLES="${DRM_TTT_TARGET_EXAMPLES:-100000}"
HEADROOM_GIB="${DRM_HEADROOM_GIB:-86.0}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for historical Holder comparison terminal"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

for path in "$PY" "$SOURCE" "$SOURCE_ROOT/all_config.yaml" \
  "$DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing online-LOO TTT input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN/capacity" "$RUN/checkpoints" "$RUN/wandb" \
  "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another online-LOO TTT source launcher owns the lock"; exit 0; }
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
  bash -n scripts/run_gh200_w2048_dev50_online_loo_ttt_source.sh
  "$PY" -m py_compile finetune_checkpoint.py pretrain.py puzzle_dataset.py \
    scripts/audit_ttt_data_separation.py scripts/validate_online_ttt_source.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_puzzle_augmentation.py \
    tests/test_online_ttt_protocol.py \
    tests/test_audit_ttt_data_separation.py \
    tests/test_validate_online_ttt_source.py \
    tests/test_w2048_dev50_online_loo_ttt_source_launcher.py
  "$PY" - "$DATA/eval_suite_manifest.json" <<'PY_DATA'
import json, sys
x=json.load(open(sys.argv[1]))
assert x["num_aug"]==0 and x["seed"]==20260810
assert x["task_groups"]=={
 "arc15_hard20":{"tasks":20,"support_pairs":80,"query_outputs":20},
 "arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50}}
PY_DATA
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

SEPARATION_AUDIT="$RUN/ttt_data_separation_audit.json"
if ! test -s "$SEPARATION_AUDIT"; then
  "$PY" scripts/audit_ttt_data_separation.py \
    --finetune-source "$ROOT/finetune_checkpoint.py" \
    --data-root "$DATA" --output "$SEPARATION_AUDIT" >/dev/null
fi
"$PY" - "$SEPARATION_AUDIT" <<'PY_SEPARATION'
import json, sys
x=json.load(open(sys.argv[1]))
assert x["status"]=="pass"
assert x["adaptation_split"]=="train" and x["adaptation_test_set_mode"] is False
assert x["train_rows"]==174 and x["test_query_rows"]==70
assert x["query_labels_loaded_by_adaptation"] is False
PY_SEPARATION

if test -f "$RUN/ONLINE_LOO_TTT_SOURCE_TERMINAL"; then
  "$PY" scripts/validate_online_ttt_source.py "$RUN/source.json" \
    --minimum-examples "$TARGET_EXAMPLES"
  echo "[$(date -Is)] recovered validated online-LOO TTT source"
  exit 0
fi

for batch in "${BATCH_VALUES[@]}"; do
  out="$RUN/capacity/batch${batch}"
  test -s "$out/finetune_report.json" && continue
  # Activation memory is monotonic in this ordered batch sweep. Once one
  # batch OOMs, every larger candidate is unsafe and need not be launched.
  test -s "$out/OOM" && break
  if test -s "$out.log" && grep -Eqi 'out of memory|OutOfMemoryError|CUDA error.*memory' "$out.log"; then
    printf 'batch=%s status=recovered_from_log\n' "$batch" > "$out/OOM"
    break
  fi
  mkdir -p "$out"
  # The expected nonzero exit from an OOM probe must not trigger the global
  # ERR trap before it can be classified and recorded.
  trap - ERR
  set +e
  env WANDB_MODE=disabled DISABLE_COMPILE=1 \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$out" \
      --online-steps 35 --timing-warmup-steps 10 --record-step-timings \
      --log-every 35 --checkpoint-every 1000 --recovery-keep 1 \
      --wandb-mode disabled --ema-rate 0.999 global_batch_size="$batch" \
      optimizer=adam_atan2 lr=1e-4 lr_warmup_steps=0 lr_min_ratio=1.0 \
      augment_train=true augment_dihedral=true \
      augment_color=true augment_translate=true > "$out.log" 2>&1
  status=$?
  set -e
  trap blocked ERR
  if test "$status" -ne 0; then
    if grep -Eqi 'out of memory|OutOfMemoryError|CUDA error.*memory' "$out.log"; then
      printf 'batch=%s status=%s\n' "$batch" "$status" > "$out/OOM"
      break
    else
      cat "$out.log" >&2
      exit "$status"
    fi
  fi
done

"$PY" - "$RUN" "$HEADROOM_GIB" "$TARGET_EXAMPLES" "${BATCH_VALUES[@]}" <<'PY_SELECT'
import json, math, sys
from pathlib import Path
root=Path(sys.argv[1]); limit=float(sys.argv[2]); target=int(sys.argv[3])
rows=[]
for batch in map(int,sys.argv[4:]):
    p=root/"capacity"/f"batch{batch}"/"finetune_report.json"
    if not p.is_file():
        rows.append({"batch":batch,"status":"oom"}); continue
    x=json.load(open(p)); a=x["adaptation"]
    steps=int(a["invocation_optimizer_steps"])
    examples=int(a["invocation_effective_examples"])
    row={"batch":batch,"status":"complete",
         "peak_reserved_gib":float(x["memory"]["cuda_peak_reserved_gib"]),
         "examples_per_second":float(x["timing_window"]["examples_per_second"]),
         "mean_effective_batch":examples/steps}
    rows.append(row)
safe=[r for r in rows if r["status"]=="complete" and r["peak_reserved_gib"]<=limit]
if not safe: raise SystemExit(f"no safe online-LOO TTT batch: {rows}")
winner=max(safe,key=lambda r:(r["examples_per_second"],r["batch"]))
# Two percent exposure cushion protects the >=100k invariant if the final
# group-packing sequence has slightly lower occupancy than the timing probe.
steps=math.ceil(target/winner["mean_effective_batch"]*1.02)
result={"selection":"maximum examples/s with configured memory headroom",
        "selection_uses_labels":False,"rows":rows,
        "selected_batch":winner["batch"],"online_steps":steps,
        "target_effective_examples":target,"exposure_cushion":1.02}
(root/"batch_selection.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
print(json.dumps(result,indent=2,sort_keys=True))
PY_SELECT

BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$RUN/batch_selection.json")"
STEPS="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["online_steps"])' "$RUN/batch_selection.json")"
# Capacity weights are not candidates and cannot be resumed into the formal
# source. Preserve their reports/selection telemetry, but remove model and
# optimizer payloads before the longer formal TTT stage starts.
if ! test -f "$RUN/CAPACITY_MODEL_CLEANUP_COMPLETE"; then
  for batch in "${BATCH_VALUES[@]}"; do
    rm -f "$RUN/capacity/batch${batch}"/step_* \
      "$RUN/capacity/batch${batch}"/training_state_step_*.pt
  done
  touch "$RUN/CAPACITY_MODEL_CLEANUP_COMPLETE"
fi
CHECKPOINT="$RUN/checkpoints/step_$STEPS"
if ! test -s "$CHECKPOINT"; then
  test ! -e "$RUN/checkpoints/finetune_report.json" || {
    echo "refusing incomplete online-LOO TTT source" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" \
      --output-dir "$RUN/checkpoints" --online-steps "$STEPS" \
      --log-every 25 --checkpoint-every 500 --recovery-keep 4 \
      --ema-snapshot-steps "$STEPS" --ema-rate 0.999 --wandb-mode online \
      --wandb-project arc2026-drm --wandb-run-name \
      drm_w2048_dev50_online_loo_ttt_100k_20260811 \
      global_batch_size="$BATCH" optimizer=adam_atan2 lr=1e-4 \
      lr_warmup_steps=0 lr_min_ratio=1.0 weight_decay=0.1 \
      augment_train=true augment_dihedral=true \
      augment_color=true augment_translate=true
fi

"$PY" - "$RUN" "$CHECKPOINT" "$SOURCE" "$SOURCE_SHA" "$TARGET_EXAMPLES" \
  "$SEPARATION_AUDIT" "$ROOT/puzzle_dataset.py" <<'PY_AUDIT'
import hashlib, json, sys
from pathlib import Path
root, checkpoint, source = map(Path,sys.argv[1:4]); source_sha=sys.argv[4]
target=int(sys.argv[5]); separation_path=Path(sys.argv[6]); dataset_source=Path(sys.argv[7])
report=json.load(open(root/"checkpoints"/"finetune_report.json"))
separation=json.load(open(separation_path))
a=report["adaptation"]; cfg=a["config"]
assert cfg["online_train_steps"]==a["optimizer_steps"]
assert cfg["epochs"]==1 and cfg["augment_train"] is True
assert cfg["support_context"] is True
assert cfg["ema"] is True and abs(float(cfg["ema_rate"])-0.999)<1e-12
assert a["ema"]["enabled"] is True
assert abs(float(a["ema"]["rate"])-0.999)<1e-12
assert a["support_complete_puzzles"] is True
assert a["invocation_effective_examples"] >= target
assert Path(a["checkpoint"])==checkpoint and checkpoint.is_file()
assert hashlib.sha256(source.read_bytes()).hexdigest()==source_sha
assert separation["query_labels_loaded_by_adaptation"] is False
assert separation["adaptation_split"]=="train" and separation["train_rows"]==174
payload={"status":"complete","protocol":"dynamic_online_complete_group_leave_one_out",
 "source_pretraining_checkpoint":str(source),"source_pretraining_sha256":source_sha,
 "checkpoint":str(checkpoint),"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
 "optimizer_steps":int(a["optimizer_steps"]),
 "effective_examples":int(a["invocation_effective_examples"]),
 "selected_batch":int(cfg["global_batch_size"]),"optimizer":cfg["optimizer"],
 "learning_rate":float(cfg["lr"]),"warmup_steps":int(cfg["lr_warmup_steps"]),
 "ema":True,"ema_rate":float(cfg["ema_rate"]),
 "evaluation_scope":"arc15_hard20_plus_arc2_holdout30_support_only",
 "held_target_excluded_from_support_context":True,
 "complete_task_groups_are_atomic":True,
 "task_shared_augmentation_components":["dihedral","color_permutation"],
 "pair_shared_augmentation_components":["input_output_translation"],
 "augmentation_implementation":str(dataset_source),
 "augmentation_implementation_sha256":hashlib.sha256(dataset_source.read_bytes()).hexdigest(),
 "augmentation_regression_tests":[
   "test_augmentation_shares_d4_and_color_frame_within_each_task",
   "test_augmentation_uses_one_translation_for_each_input_output_pair",
   "test_online_ttt_keeps_complete_tasks_and_builds_true_leave_one_out"],
 "ttt_data_separation_audit":str(separation_path),
 "ttt_data_separation_audit_sha256":hashlib.sha256(separation_path.read_bytes()).hexdigest(),
 "stored_augmented_replay":False,"query_labels_loaded_by_ttt":False}
(root/"source.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(payload,indent=2,sort_keys=True))
PY_AUDIT

"$PY" scripts/validate_online_ttt_source.py "$RUN/source.json" \
  --minimum-examples "$TARGET_EXAMPLES"

find "$RUN/checkpoints" -type f -name 'training_state_step_*.pt' -delete
rm -rf "$RUN/torchinductor_cache"
rm -f "$RUN/BLOCKED"
touch "$RUN/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE" "$RUN/ONLINE_LOO_TTT_SOURCE_TERMINAL"
echo "[$(date -Is)] validated online-LOO TTT source terminal"
