#!/usr/bin/env bash
set -Eeuo pipefail

# Select CodeT5-large vs CodeT5-large+edit from the completed ARC1 comparison,
# then tune physical batch and continuation-local peak LR on withheld Forge
# query pairs. All arms start from one optimizer-preserving step-1.6M source.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_support_edit_20260816}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints}"
SOURCE="$SOURCE_ROOT/step_1600000"
MODEL="${DRM_CODET5_LARGE_MODEL_PATH:-$BASE/models/codet5_large_20260815}"
LARGE_RUN="${DRM_LARGE_RUN:-$BASE/runs/drm_w1280_large_support_encoders_arc1easy24_20260815}"
EDIT_RUN="${DRM_EDIT_RUN:-$BASE/runs/drm_w1280_codet5_large_edit_arc1easy24_20260816}"
RUN="${DRM_SWEEP_RUN:-$BASE/runs/drm_w1280_hybrid_forge_pretrain_sweep_20260816}"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
FORGE="$BASE/data/drm_pool_concept_forge_train_safe_seed20260815"
FORGE_PROBE="$BASE/data/concept_forge_data_experiment_20260815/forge_probe"
START_STEP=1600000
BENCH_STEPS="${DRM_BENCH_STEPS:-10}"
LR_SWEEP_STEPS="${DRM_LR_SWEEP_STEPS:-100}"
BATCH_CONFIRM_EXAMPLES="${DRM_BATCH_CONFIRM_EXAMPLES:-9600}"
EVAL_BATCH="${DRM_SWEEP_EVAL_BATCH:-128}"
ENCODER_MICROBATCH="${DRM_SUPPORT_ENCODER_MICROBATCH:-16}"
PROMPT_AUDIT="$RUN/pretrain_prompt_length_audit_4096.json"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

for dependency in "$LARGE_RUN" "$EDIT_RUN"; do
  while [[ ! -s "$dependency/COMPLETE" ]]; do
    [[ ! -s "$dependency/FAILED" ]] || {
      echo "dependency failed: $dependency" >&2
      exit 1
    }
    sleep 30
  done
done

idle_polls=0
while (( idle_polls < 2 )); do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -z "$busy" ]]; then idle_polls=$((idle_polls + 1)); else idle_polls=0; fi
  sleep 5
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export DISABLE_COMPILE=1
export USE_TF=0 TRANSFORMERS_NO_TF=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$BASE/cache/huggingface"

for path in \
  "$SOURCE" "$SOURCE_ROOT/all_config.yaml" "$MODEL/config.json" \
  "$MODEL/tokenizer.json" "$MODEL/pytorch_model.bin" \
  "$NVARC/train/dataset.json" "$MEGA/train/dataset.json" \
  "$ARCGEN/train/dataset.json" "$FORGE/train/dataset.json" \
  "$FORGE/mixture_manifest.json" "$FORGE_PROBE/test/dataset.json"; do
  [[ -s "$path" ]] || { echo "missing required artifact: $path" >&2; exit 1; }
done

"$PY" - "$PROMPT_AUDIT" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("status") != "complete" or payload.get("query_labels_used") is not False:
    raise SystemExit("pretraining prompt audit is incomplete or label-informed")
if payload.get("max_length") != 4096 or len(payload.get("rows", [])) != 4:
    raise SystemExit("pretraining prompt audit has the wrong cap or pool coverage")
if float(payload.get("total_over_limit_fraction", 1.0)) > 0.005:
    raise SystemExit("4,096-token pretraining cap still truncates too many sampled prompts")
print(
    "validated 4,096-token prompt audit: "
    f"truncated={payload['total_over_limit_count']}/{payload['total_sample_count']}"
)
PY

"$PY" - "$FORGE" "$FORGE_PROBE/test_puzzles.json" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

pool, probe_path = map(Path, sys.argv[1:])
manifest = json.loads((pool / "mixture_manifest.json").read_text(encoding="utf-8"))
probe = json.loads(probe_path.read_text(encoding="utf-8"))
task_ids = {str(value).removeprefix("forge::") for value in probe}
digest = hashlib.sha256()
for task_id in sorted(task_ids):
    digest.update(task_id.encode("utf-8"))
    digest.update(b"\n")
if len(task_ids) != 64:
    raise SystemExit(f"expected 64 task-disjoint Forge probes, found {len(task_ids)}")
if manifest.get("validation_holdout_task_count") != 64:
    raise SystemExit("Forge pretraining pool does not declare the 64-task holdout")
if manifest.get("validation_holdout_task_ids_sha256") != digest.hexdigest():
    raise SystemExit("Forge pretraining holdout hash does not match the probe")
identifiers = set(json.loads((pool / "identifiers.json").read_text(encoding="utf-8")))
leaked = sorted(f"forge::{task_id}" for task_id in task_ids if f"forge::{task_id}" in identifiers)
if leaked:
    raise SystemExit(f"Forge validation tasks leaked into pretraining: {leaked[:3]}")
print(f"validated task-disjoint Forge probe: {len(task_ids)} tasks")
PY

ARCH_SELECTION="$RUN/architecture.json"
"$PY" - "$LARGE_RUN/summary.json" "$EDIT_RUN/summary.json" "$ARCH_SELECTION" <<'PY'
import json
import os
from pathlib import Path
import sys

large_path, edit_path, output_path = map(Path, sys.argv[1:])
large = json.loads(large_path.read_text(encoding="utf-8"))
edit = json.loads(edit_path.read_text(encoding="utf-8"))
rows = large.get("rows", [])
if len(rows) != 4:
    raise SystemExit("large-encoder comparison is incomplete")
def rank(row):
    return (
        float(row["pass_at_2"]),
        float(row["pass_at_10"]),
        float(row["pass_at_1"]),
        float(row["cell_accuracy"]),
        -float(row["lm_loss"]),
    )
leader = max(rows, key=rank)
if leader["arm"] != "codet5_large":
    marker = output_path.with_name("NEEDS_NON_CODET5_LARGE_REPLAN")
    marker.write_text(json.dumps({"leader": leader}, indent=2) + "\n")
    raise SystemExit(f"large-encoder leader is {leader['arm']}; do not sweep CodeT5-large")
codet5 = next(row for row in rows if row["arm"] == "codet5_large")
edit_row = {
    key: edit[key]
    for key in ("pass_at_1", "pass_at_2", "pass_at_5", "pass_at_10", "pass_at_32", "cell_accuracy", "lm_loss")
}
if rank(edit_row) > rank(codet5):
    tag = "codet5_large_edit"
    conversion_config = "cfg_local_arc1_easy_support_w1280_edit_codet5_large_residual_eval"
    train_config = "cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_forge_sweep"
    eval_config = "cfg_eval_support_w1280_edit_codet5_large_forge_probe"
else:
    tag = "codet5_large"
    conversion_config = "cfg_local_arc1_easy_support_w1280_codet5_large_residual_eval"
    train_config = "cfg_pretrain_support_idfree_w1280_c4_codet5_large_forge_sweep"
    eval_config = "cfg_eval_support_w1280_codet5_large_forge_probe"
payload = {
    "model_tag": tag,
    "conversion_config": conversion_config,
    "train_config": train_config,
    "eval_config": eval_config,
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
temporary = output_path.with_name(f"{output_path.name}.tmp-{os.getpid()}")
temporary.write_text(text, encoding="utf-8")
os.replace(temporary, output_path)
print(text, end="")
PY
read -r MODEL_TAG CONVERSION_CONFIG TRAIN_CONFIG EVAL_CONFIG < <(
  "$PY" - "$ARCH_SELECTION" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
print(
    payload["model_tag"],
    payload["conversion_config"],
    payload["train_config"],
    payload["eval_config"],
)
PY
)

printf '%s\n' "$(date --iso-8601=seconds) model=$MODEL_TAG" >"$RUN/STARTED"
HYBRID_SOURCE_ROOT="$RUN/source_$MODEL_TAG"
if [[ ! -s "$HYBRID_SOURCE_ROOT/conversion_manifest.json" ]]; then
  [[ ! -e "$HYBRID_SOURCE_ROOT" ]] || {
    echo "incomplete hybrid source root: $HYBRID_SOURCE_ROOT" >&2
    exit 1
  }
  "$PY" -u initialize_codet5_residual_from_checkpoint.py \
    --source "$SOURCE" \
    --source-config "$SOURCE_ROOT/all_config.yaml" \
    --preserve-optimizer-state \
    --output-root "$HYBRID_SOURCE_ROOT" \
    --data-path "$NVARC" \
    --config-name "$CONVERSION_CONFIG" \
    --codet5-model-path "$MODEL" \
    --seed 42
fi
HYBRID_SOURCE="$HYBRID_SOURCE_ROOT/step_$START_STEP"

common_overrides=(
  "data_paths=[$NVARC,$MEGA,$ARCGEN,$FORGE]"
  "data_sampling_weights=[0.72,0.135,0.045,0.10]"
  data_sampling_weight_unit=example data_seed_offset=0 epochs=10
  load_checkpoint="$HYBRID_SOURCE" resume_checkpoint_state=true
  resume_optimizer_allow_appended_params=false save_optimizer_state=true
  "arch.support_codet5_model_path=$MODEL"
  "arch.support_codet5_encoder_microbatch_size=$ENCODER_MICROBATCH"
  lr_schedule_offset_step="$START_STEP" weight_decay=0.1 seed=42
  support_aux_loss=none support_aux_weight=0.0
)

ratio_for_peak() {
  "$PY" - "$1" <<'PY'
import sys
peak = float(sys.argv[1])
print(6.0e-6 / peak)
PY
}

run_pretrain_arm() {
  local name="$1" batch="$2" peak="$3" local_steps="$4" save_checkpoint="$5"
  local endpoint=$((START_STEP + local_steps))
  local warmup=$((local_steps / 4))
  (( warmup >= 1 )) || warmup=1
  local ratio
  ratio="$(ratio_for_peak "$peak")"
  local arm_root="$RUN/arms/$name"
  local checkpoint_root="$arm_root/checkpoints"
  local log="$arm_root/train.log"
  mkdir -p "$arm_root"
  if [[ "$save_checkpoint" == true && -s "$checkpoint_root/step_$endpoint" ]]; then
    return 0
  fi
  if [[ "$save_checkpoint" != true && -s "$arm_root/TRAIN_COMPLETE" ]]; then
    return 0
  fi
  local checkpoint_args=(checkpoint_path="$arm_root/scratch_checkpoints" checkpoint_interval_steps=null checkpoint_keep=1)
  if [[ "$save_checkpoint" == true ]]; then
    mkdir -p "$checkpoint_root"
    checkpoint_args=(checkpoint_path="$checkpoint_root" checkpoint_interval_steps="$local_steps" checkpoint_keep=2)
  fi
  echo "[sweep] train name=$name batch=$batch peak=$peak local_steps=$local_steps warmup=$warmup"
  set +e
  /usr/bin/time -f '[wall] seconds=%e max_rss_kb=%M' \
    "$PY" -m torch.distributed.run --nproc-per-node 1 \
      --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
      pretrain.py --config-name "$TRAIN_CONFIG" \
      "${common_overrides[@]}" \
      global_batch_size="$batch" max_steps="$endpoint" stop_after_steps="$endpoint" \
      lr="$peak" lr_min_ratio="$ratio" lr_warmup_steps="$warmup" \
      lr_warmup_start_ratio="$ratio" \
      "${checkpoint_args[@]}" \
      run_name="hybrid-sweep-$name" project_name=arc2026-drm-hybrid-sweep \
      2>&1 | tee "$log"
  local status=${PIPESTATUS[0]}
  set -e
  printf '%s\n' "$status" >"$arm_root/train_exit_status"
  if (( status == 0 )); then
    printf '%s\n' "$(date --iso-8601=seconds)" >"$arm_root/TRAIN_COMPLETE"
  fi
  return "$status"
}

evaluate_arm() {
  local name="$1" endpoint="$2"
  local arm_root="$RUN/arms/$name"
  local checkpoint="$arm_root/checkpoints/step_$endpoint"
  local results="$arm_root/results"
  local metrics="$results/step_$endpoint/metrics.json"
  [[ -s "$checkpoint" ]] || { echo "missing checkpoint for $name" >&2; return 1; }
  if [[ ! -s "$metrics" ]]; then
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$EVAL_CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$results" --step "$endpoint" \
      "arch.support_codet5_model_path=$MODEL" global_batch_size="$EVAL_BATCH" \
      "arch.support_codet5_encoder_microbatch_size=$ENCODER_MICROBATCH" \
      "data_paths=[$FORGE_PROBE]" "data_paths_test=[$FORGE_PROBE]" \
      eval_seed=20260816
  fi
}

# Establish the zero-coupling base score on the same withheld Forge queries.
if [[ ! -s "$RUN/baseline/step_$START_STEP/metrics.json" ]]; then
  mkdir -p "$RUN/baseline"
  "$PY" -u evaluate_checkpoint.py \
    --config-name "$EVAL_CONFIG" \
    --checkpoint "$HYBRID_SOURCE" --output-dir "$RUN/baseline" --step "$START_STEP" \
    "arch.support_codet5_model_path=$MODEL" global_batch_size="$EVAL_BATCH" \
    "arch.support_codet5_encoder_microbatch_size=$ENCODER_MICROBATCH" \
    "data_paths=[$FORGE_PROBE]" "data_paths_test=[$FORGE_PROBE]" \
    eval_seed=20260816
fi

benchmark_batches=(64 80 96 112 128)
for batch in "${benchmark_batches[@]}"; do
  run_pretrain_arm "bench_b$batch" "$batch" 1.0e-5 "$BENCH_STEPS" false || true
done

"$PY" - "$RUN/benchmark.json" "$RUN/arms" "$BENCH_STEPS" "${benchmark_batches[@]}" <<'PY'
import json
import os
from pathlib import Path
import re
import sys

output = Path(sys.argv[1])
arms = Path(sys.argv[2])
steps = int(sys.argv[3])
batches = [int(value) for value in sys.argv[4:]]
rows = []
for batch in batches:
    root = arms / f"bench_b{batch}"
    status_path = root / "train_exit_status"
    status = int(status_path.read_text()) if status_path.is_file() else -1
    text = (root / "train.log").read_text(encoding="utf-8", errors="replace") if (root / "train.log").is_file() else ""
    peak = re.search(r"reserved=([0-9.]+) GiB", text)
    wall = re.search(r"\[wall\] seconds=([0-9.]+)", text)
    wall_seconds = float(wall.group(1)) if wall else None
    rows.append({
        "batch": batch,
        "status": status,
        "peak_reserved_gib": float(peak.group(1)) if peak else None,
        "wall_seconds": wall_seconds,
        "examples_per_second": batch * steps / wall_seconds if wall_seconds else None,
    })
eligible = [
    row for row in rows
    if row["status"] == 0
    and row["peak_reserved_gib"] is not None
    and row["peak_reserved_gib"] <= 80.0
    and row["examples_per_second"] is not None
]
if not eligible:
    raise SystemExit("no benchmark batch completed with at least 16 GiB headroom")
ranked = sorted(eligible, key=lambda row: (row["examples_per_second"], row["batch"]), reverse=True)
selected = ranked[0]
payload = {
    "rows": rows,
    "selected_batch": selected["batch"],
    "confirmation_batches": [row["batch"] for row in ranked[:3]],
    "selection": "maximum measured examples per second with at least 16 GiB headroom",
    "headroom_floor_gib": 16.0,
}
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY
SELECTED_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$RUN/benchmark.json")"

peaks=(6.0e-6 1.0e-5 1.5e-5 2.0e-5)
for index in "${!peaks[@]}"; do
  peak="${peaks[$index]}"
  name="lr_${index}_b${SELECTED_BATCH}"
  run_pretrain_arm "$name" "$SELECTED_BATCH" "$peak" "$LR_SWEEP_STEPS" true
  evaluate_arm "$name" $((START_STEP + LR_SWEEP_STEPS))
done

"$PY" - "$RUN/lr_selection.json" "$RUN/arms" "$START_STEP" "$LR_SWEEP_STEPS" "$SELECTED_BATCH" "${peaks[@]}" <<'PY'
import json
import os
from pathlib import Path
import sys

output, arms = map(Path, sys.argv[1:3])
start, steps, batch = map(int, sys.argv[3:6])
peaks = [float(value) for value in sys.argv[6:]]
rows = []
for index, peak in enumerate(peaks):
    name = f"lr_{index}_b{batch}"
    metrics_path = arms / name / "results" / f"step_{start + steps}" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
    rows.append({
        "name": name,
        "peak_lr": peak,
        "pass_at_1": metrics["ARC/forge_probe/pass@1"],
        "pass_at_2": metrics["ARC/forge_probe/pass@2"],
        "pass_at_10": metrics["ARC/forge_probe/pass@10"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
    })
def rank(row):
    return (row["pass_at_2"], row["pass_at_10"], row["pass_at_1"], row["cell_accuracy"], -row["lm_loss"])
best = max(rows, key=rank)
payload = {"rows": rows, "selected_peak_lr": best["peak_lr"], "selection_rank": ["pass@2", "pass@10", "pass@1", "cell_accuracy", "negative_lm_loss"]}
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY
SELECTED_PEAK="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_peak_lr"])' "$RUN/lr_selection.json")"

successful_batches="$($PY - "$RUN/benchmark.json" <<'PY'
import json,sys
payload=json.load(open(sys.argv[1]))
print(" ".join(str(batch) for batch in payload["confirmation_batches"]))
PY
)"
read -r -a confirm_batches <<<"$successful_batches"
for batch in "${confirm_batches[@]}"; do
  steps=$(( (BATCH_CONFIRM_EXAMPLES + batch - 1) / batch ))
  name="batch_b${batch}"
  run_pretrain_arm "$name" "$batch" "$SELECTED_PEAK" "$steps" true
  evaluate_arm "$name" $((START_STEP + steps))
done

"$PY" - "$RUN/selection.json" "$RUN" "$MODEL_TAG" "$TRAIN_CONFIG" "$EVAL_CONFIG" "$SELECTED_PEAK" "$BATCH_CONFIRM_EXAMPLES" "$ENCODER_MICROBATCH" "${confirm_batches[@]}" <<'PY'
import json
import os
from pathlib import Path
import sys

output = Path(sys.argv[1])
root = Path(sys.argv[2])
model_tag, train_config, eval_config = sys.argv[3:6]
peak = float(sys.argv[6])
example_budget = int(sys.argv[7])
encoder_microbatch = int(sys.argv[8])
batches = [int(value) for value in sys.argv[9:]]
rows = []
for batch in batches:
    steps = (example_budget + batch - 1) // batch
    name = f"batch_b{batch}"
    metrics_path = root / "arms" / name / "results" / f"step_{1600000 + steps}" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
    rows.append({
        "name": name,
        "batch": batch,
        "local_steps": steps,
        "examples": batch * steps,
        "pass_at_1": metrics["ARC/forge_probe/pass@1"],
        "pass_at_2": metrics["ARC/forge_probe/pass@2"],
        "pass_at_10": metrics["ARC/forge_probe/pass@10"],
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "metrics_path": str(metrics_path),
    })
def rank(row):
    return (row["pass_at_2"], row["pass_at_10"], row["pass_at_1"], row["cell_accuracy"], -row["lm_loss"])
best = max(rows, key=rank)
second_pass_example_budget = 1600000 * 128
long_updates = (second_pass_example_budget + best["batch"] - 1) // best["batch"]
long_warmup_steps = (1000 * 128 + best["batch"] - 1) // best["batch"]
payload = {
    "format_version": 1,
    "status": "complete",
    "model_tag": model_tag,
    "train_config": train_config.replace("_sweep", "_continuation"),
    "eval_config": eval_config,
    "selected_peak_lr": peak,
    "selected_batch": best["batch"],
    "rows": rows,
    "mixture": {
        "paths": ["nvarc_v2", "arc_mega_8m", "arc_gen_v2", "concept_forge_train_safe"],
        "example_weights": [0.72, 0.135, 0.045, 0.10],
    },
    "prompt_length_audit": str(root / "pretrain_prompt_length_audit_4096.json"),
    "support_text_runtime": {
        "max_length": 4096,
        "truncation_side": "left",
        "encoder_microbatch_size": encoder_microbatch,
    },
    "long_schedule": {
        "source_step": 1600000,
        "second_pass_example_budget": second_pass_example_budget,
        "second_pass_updates": long_updates,
        "target_step": 1600000 + long_updates,
        "lr_start": 6.0e-6,
        "lr_peak": peak,
        "warmup_example_budget": 1000 * 128,
        "warmup_steps": long_warmup_steps,
        "lr_final": 6.0e-6,
    },
    "selection_rank": ["pass@2", "pass@10", "pass@1", "cell_accuracy", "negative_lm_loss"],
}
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

printf '%s\n' "$(date --iso-8601=seconds) selection=$RUN/selection.json" >"$RUN/COMPLETE"
trap - ERR
echo "[sweep] complete selection=$RUN/selection.json"
