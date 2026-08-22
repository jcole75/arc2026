#!/usr/bin/env bash
set -Eeuo pipefail

# Measure the real long-prompt pretraining throughput frontier for every
# eligible CodeT5/W1280 hybrid.  These are mechanics pilots only: all terminal
# checkpoints are removed after the timing/memory record is safely written.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_compute_match_20260816}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
QUALITY="${DRM_QUALITY_RUN:-$BASE/runs/drm_w1280_codet5_large_shallow_speed_quality_gh200_20260816}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_codet5_compute_match_batch_pilots_20260816}"
SOURCE_ROOT="$BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints"
SOURCE="$SOURCE_ROOT/step_1600000"
FULL_LARGE_SOURCE="$BASE/runs/drm_w1280_hybrid_forge_pretrain_sweep_20260816/source_codet5_large_edit/step_1600000"
LARGE_MODEL="$BASE/models/codet5_large_20260815"
SMALL_MODEL="$BASE/models/codet5_small_exact_kaggle_input_20260816"
XFORMERS="$BASE/deps/xformers_0_0_30_torch270_cu128_20260816"
XFORMERS_EXIT="$BASE/build_logs/xformers_0_0_30_20260816.exit"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
FORGE="$BASE/data/drm_pool_concept_forge_train_safe_seed20260815"
START_STEP=1600000
PILOT_STEPS="${DRM_PILOT_STEPS:-12}"
# Extend well beyond the historical batch-64 setting so shallow/small
# encoders can demonstrate whether their freed memory buys useful throughput.
read -r -a BATCHES <<<"${DRM_BATCHES:-64 80 96 112 128 140 160 192 256 320 384}"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date --iso-8601=seconds)" "$status" >"$RUN/FAILED"; exit "$status"' ERR

while [[ ! -s "$QUALITY/COMPLETE" ]]; do
  [[ ! -s "$QUALITY/FAILED" ]] || { echo "quality screen failed: $QUALITY" >&2; exit 1; }
  sleep 30
done
while [[ ! -s "$XFORMERS_EXIT" ]]; do sleep 15; done
[[ "$(<"$XFORMERS_EXIT")" == 0 ]] || { echo "isolated xFormers build failed" >&2; exit 1; }

cd "$ROOT"
export PYTHONPATH="$XFORMERS:$ROOT"
export PYTHONUNBUFFERED=1 DISABLE_COMPILE=1 USE_TF=0 TRANSFORMERS_NO_TF=1
export WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$BASE/cache/huggingface"
export DRM_CODET5_LARGE_MODEL_PATH="$LARGE_MODEL"
export DRM_CODET5_MODEL_PATH="$SMALL_MODEL"

for path in \
  "$SOURCE" "$SOURCE_ROOT/all_config.yaml" "$FULL_LARGE_SOURCE" \
  "$LARGE_MODEL/pytorch_model.bin" "$SMALL_MODEL/pytorch_model.bin" \
  "$NVARC/train/dataset.json" "$MEGA/train/dataset.json" \
  "$ARCGEN/train/dataset.json" "$FORGE/train/dataset.json"; do
  [[ -s "$path" ]] || { echo "missing required artifact: $path" >&2; exit 1; }
done
printf '%s  %s\n' c2b6a121f45589a9fd20d618c192cd7253be1ab686139540fb8ed90e2bc7f6ce "$LARGE_MODEL/pytorch_model.bin" | sha256sum --check --status
printf '%s  %s\n' 65141266cb80ce67ee94853e264ab646e8a1e5341390a7ed16346110b595974f "$SMALL_MODEL/pytorch_model.bin" | sha256sum --check --status
"$PY" - <<'PY'
import torch, xformers
import xformers.ops as xops
assert torch.__version__.startswith("2.7.0")
q = torch.randn(1, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
bias = torch.zeros(1, 4, 16, 16, device="cuda", dtype=torch.bfloat16)
out = xops.memory_efficient_attention(q, q, q, attn_bias=bias, p=0.0, scale=1.0)
torch.cuda.synchronize()
assert out.shape == q.shape and torch.isfinite(out).all()
print(
    f"validated isolated xformers={xformers.__version__} "
    f"torch={torch.__version__} arbitrary_bias_smoke=pass"
)
PY

candidates=(
  large_full_edit large_fast2_edit large_fast3_edit large_fast4_edit
  small_edit_4096 small_edit_2100 small_edit_1536 small_edit_1024 small_noedit_2100
)

model_for() {
  case "$1" in
    large_*) printf '%s\n' "$LARGE_MODEL" ;;
    small_*) printf '%s\n' "$SMALL_MODEL" ;;
  esac
}

config_for() {
  case "$1" in
    large_full_edit) printf '%s\n' cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_forge_continuation ;;
    large_fast2_edit) printf '%s\n' cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_fast2_compute_match ;;
    large_fast3_edit) printf '%s\n' cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_fast3_compute_match ;;
    large_fast4_edit) printf '%s\n' cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_fast4_compute_match ;;
    small_edit_*) printf '%s\n' cfg_pretrain_support_idfree_w1280_c4_edit_codet5_small_compute_match ;;
    small_noedit_*) printf '%s\n' cfg_pretrain_support_idfree_w1280_c4_codet5_small_compute_match ;;
  esac
}

layers_for() {
  case "$1" in
    large_fast2_edit) echo 2 ;;
    large_fast3_edit) echo 3 ;;
    large_fast4_edit) echo 4 ;;
    *) echo 0 ;;
  esac
}

microbatch_for() {
  case "$1" in
    large_full_edit) echo 16 ;;
    large_fast*) echo 32 ;;
    small_*) echo 64 ;;
  esac
}

max_length_for() {
  case "$1" in
    large_fast*) echo 2100 ;;
    small_*_1024) echo 1024 ;;
    small_*_1536) echo 1536 ;;
    small_*_2100) echo 2100 ;;
    *) echo 4096 ;;
  esac
}

source_key_for() {
  case "$1" in
    small_edit_*) echo small_edit ;;
    small_noedit_*) echo small_noedit ;;
    *) echo "$1" ;;
  esac
}

source_for() {
  local name="$1"
  if [[ "$name" == large_full_edit ]]; then
    printf '%s\n' "$FULL_LARGE_SOURCE"
    return
  fi
  local source_key root
  source_key="$(source_key_for "$name")"
  root="$RUN/sources/$source_key"
  local checkpoint="$root/step_$START_STEP"
  if [[ ! -s "$checkpoint" ]]; then
    [[ ! -e "$root" ]] || { echo "incomplete source conversion: $root" >&2; exit 1; }
    local model config layers
    model="$(model_for "$name")"
    config="$(config_for "$name")"
    layers="$(layers_for "$name")"
    "$PY" -u initialize_codet5_residual_from_checkpoint.py \
      --source "$SOURCE" --source-config "$SOURCE_ROOT/all_config.yaml" \
      --preserve-optimizer-state --output-root "$root" --data-path "$NVARC" \
      --config-name "$config" --codet5-model-path "$model" --seed 42
  fi
  printf '%s\n' "$checkpoint"
}

cleanup_scratch_checkpoint() {
  "$PY" - "$RUN" "$1" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve()
path = Path(sys.argv[2]).resolve()
if root not in path.parents or path.parent.name != "scratch_checkpoints":
    raise SystemExit(f"refusing unexpected scratch cleanup: {path}")
if path.is_file():
    path.unlink()
latest = path.parent / "latest_checkpoint.json"
if latest.is_file():
    latest.unlink()
PY
}

run_pilot() {
  local name="$1" batch="$2"
  local config model source layers microbatch max_length endpoint arm scratch log status
  config="$(config_for "$name")"
  model="$(model_for "$name")"
  source="$(source_for "$name")"
  layers="$(layers_for "$name")"
  microbatch="$(microbatch_for "$name")"
  max_length="$(max_length_for "$name")"
  endpoint=$((START_STEP + PILOT_STEPS))
  arm="$RUN/arms/$name/batch_$batch"
  scratch="$arm/scratch_checkpoints"
  log="$arm/train.log"
  mkdir -p "$arm" "$scratch"
  if [[ -s "$arm/pilot.json" ]]; then return; fi
  # Oversized pilot batches are expected to fail and must not trip the run-level
  # ERR trap.  A command used as an `if` condition is exempt from `errexit` and
  # ERR handling, while PIPESTATUS still gives us torchrun's status.
  if /usr/bin/time -f '[wall] seconds=%e max_rss_kb=%M' \
    "$PY" -m torch.distributed.run --nproc-per-node 1 \
      --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
      pretrain.py --config-name "$config" \
      "data_paths=[$NVARC,$MEGA,$ARCGEN,$FORGE]" \
      'data_sampling_weights=[0.72,0.135,0.045,0.10]' \
      data_sampling_weight_unit=example data_seed_offset=0 epochs=10 \
      global_batch_size="$batch" max_steps="$endpoint" stop_after_steps="$endpoint" \
      load_checkpoint="$source" resume_checkpoint_state=true \
      resume_optimizer_allow_appended_params=false save_optimizer_state=true \
      checkpoint_path="$scratch" checkpoint_interval_steps=null checkpoint_keep=1 \
      "arch.support_codet5_model_path=$model" \
      arch.support_codet5_max_length="$max_length" arch.support_codet5_truncation_side=left \
      arch.support_codet5_sort_by_length=true \
      arch.support_codet5_attention_backend=xformers \
      arch.support_codet5_encoder_layer_limit="$layers" \
      arch.support_codet5_encoder_microbatch_size="$microbatch" \
      lr=2.0e-5 lr_min_ratio=0.3 lr_warmup_steps=3 \
      lr_schedule_offset_step="$START_STEP" lr_warmup_start_ratio=0.3 \
      weight_decay=0.1 support_aux_loss=none support_aux_weight=0.0 \
      run_name="compute-match-pilot-$name-b$batch" \
      project_name=arc2026-drm-codet5-compute-match seed=42 \
      2>&1 | tee "$log"; then
    status=0
  else
    pipeline_status=("${PIPESTATUS[@]}")
    status="${pipeline_status[0]}"
  fi
  "$PY" - "$log" "$arm/pilot.json" "$name" "$batch" "$PILOT_STEPS" "$status" "$microbatch" "$max_length" <<'PY'
import json, os, re, sys
from pathlib import Path
log_path, output = map(Path, sys.argv[1:3])
name, batch, steps, status, microbatch, max_length = sys.argv[3:]
text = log_path.read_text(encoding="utf-8", errors="replace")
clean = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text).replace("\r", "\n")
wall = re.findall(r"\[wall\] seconds=([0-9.]+)", clean)
peak = re.findall(r"reserved=([0-9.]+) GiB", clean)
elapsed = re.findall(r"\[(?:(\d+):)?(\d+):(\d+)<00:00", clean)
training_seconds = None
if elapsed:
    hours, minutes, seconds = elapsed[-1]
    training_seconds = int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)
payload = {
    "candidate": name,
    "batch": int(batch),
    "encoder_microbatch": int(microbatch),
    "max_prompt_tokens": int(max_length),
    "steps": int(steps),
    "examples": int(batch) * int(steps),
    "exit_status": int(status),
    "wall_seconds": float(wall[-1]) if wall else None,
    "training_seconds": training_seconds,
    "peak_reserved_gib": float(peak[-1]) if peak else None,
}
if training_seconds:
    payload["training_examples_per_second"] = payload["examples"] / training_seconds
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, sort_keys=True))
PY
  cleanup_scratch_checkpoint "$scratch/step_$endpoint"
}

printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
for name in "${candidates[@]}"; do
  source_for "$name" >/dev/null
  for batch in "${BATCHES[@]}"; do
    run_pilot "$name" "$batch"
    # Batch memory use is monotone for a fixed candidate. Once capacity is
    # exceeded, larger batches add no selection information.
    if ! "$PY" - "$RUN/arms/$name/batch_$batch/pilot.json" <<'PY'
import json, sys
row = json.load(open(sys.argv[1]))
within_capacity = (
    row["exit_status"] == 0
    and row.get("peak_reserved_gib") is not None
    and row["peak_reserved_gib"] <= 80.0
)
raise SystemExit(0 if within_capacity else 1)
PY
    then
      break
    fi
  done
done

"$PY" - "$RUN" "${candidates[@]}" <<'PY'
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
candidates = sys.argv[2:]
rows, selected = [], {}
for name in candidates:
    candidate_rows = []
    for path in sorted((root / "arms" / name).glob("batch_*/pilot.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["artifact"] = str(path)
        rows.append(row)
        if (
            row["exit_status"] == 0
            and row.get("peak_reserved_gib") is not None
            and row["peak_reserved_gib"] <= 80.0
            and row.get("training_examples_per_second") is not None
        ):
            candidate_rows.append(row)
    if not candidate_rows:
        raise SystemExit(f"no safe successful batch for {name}")
    best = max(candidate_rows, key=lambda row: (row["training_examples_per_second"], row["batch"]))
    selected[name] = {
        "batch": best["batch"],
        "encoder_microbatch": best["encoder_microbatch"],
        "pilot_training_seconds": best["training_seconds"],
        "pilot_wall_seconds": best["wall_seconds"],
        "training_examples_per_second": best["training_examples_per_second"],
        "peak_reserved_gib": best["peak_reserved_gib"],
    }
payload = {
    "format_version": 1,
    "status": "complete",
    "attention_backend": "xformers",
    "max_prompt_tokens": "candidate-specific (4096, 2100, or 1536)",
    "pilot_steps": rows[0]["steps"],
    "headroom_rule": "peak reserved memory <= 80 GiB on a 96 GiB GH200",
    "scratch_checkpoints_removed": True,
    "rows": rows,
    "selected": selected,
}
output = root / "summary.json"
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

printf '%s summary=%s\n' "$(date --iso-8601=seconds)" "$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[compute-match-batch-pilots] complete summary=$RUN/summary.json"
