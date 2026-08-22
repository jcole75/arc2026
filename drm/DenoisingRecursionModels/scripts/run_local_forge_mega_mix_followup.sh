#!/usr/bin/env bash
set -Eeuo pipefail

# Matched lower-Forge / ARC-Mega follow-up on the local RTX 3090. Training and
# evaluation use the immutable source snapshot from the completed first study.

BASE="${DRM_EXTERNAL_BASE:-/media/jcole75/8T}"
PRIOR_RUN="${DRM_PRIOR_RUN:-$BASE/arc2026-runs/drm_w1280_codet5_concept_forge_data_20260815_attempt3_b16x2}"
ROOT="${DRM_SOURCE_ROOT:-$PRIOR_RUN/recovery_source_snapshot}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
VARIANT="${DRM_SOURCE_VARIANT:-$PRIOR_RUN/source_variant/step_1600000}"
VARIANT_SHA256="515cc6ef6fce150fc1e08f6892b82b2641bf967fcb778f62e00ca75eaf590c97"
CODET5="${DRM_CODET5_MODEL_PATH:-$BASE/root-model-archive/2026-08-08/home-jcole75/arc2026/model_pretrained/codet5_small_nvarc_augmented}"
CODET5_SHA256="b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62"
DATA="${DRM_EXPERIMENT_DATA:-$BASE/arc2026-data/drm/concept_forge_mega_mix_followup_20260816}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/arc2026-data/drm/arc2_holdout30_aug32}"
RUN="${DRM_RUN_ROOT:-$BASE/arc2026-runs/drm_w1280_codet5_forge_mega_mix_followup_20260816}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval
STEPS="${DRM_TRAIN_STEPS:-3500}"
BATCH="${DRM_TRAIN_BATCH_SIZE:-16}"
GRAD_ACCUM="${DRM_GRADIENT_ACCUMULATION_STEPS:-2}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-16}"
PROBE_BATCH="${DRM_PROBE_BATCH_SIZE:-16}"
SEED="${DRM_EXPERIMENT_SEED:-20260816}"
ARMS=(
  forge25_nvarc75
  forge10_nvarc90
  arc_mega
  forge25_mega75
  forge10_nvarc45_mega45
)

test -x "$PY"
test -d "$ROOT"
test -s "$VARIANT"
test -s "$CODET5/model.safetensors"
test -s "$DATA/experiment_dataset_manifest.json"
test -s "$DATA/holdout30_overlap_audit.json"
test -s "$EVAL_DATA/test/dataset.json"
test -s "$PRIOR_RUN/summary.json"
findmnt -T "$BASE" >/dev/null
printf '%s  %s\n' "$VARIANT_SHA256" "$VARIANT" | sha256sum --check --status
printf '%s  %s\n' "$CODET5_SHA256" "$CODET5/model.safetensors" | sha256sum --check --status

"$PY" - "$DATA/experiment_dataset_manifest.json" "$DATA/holdout30_overlap_audit.json" <<'PY'
import json
from pathlib import Path
import sys
manifest = json.loads(Path(sys.argv[1]).read_text())
audit = json.loads(Path(sys.argv[2]).read_text())
expected = {
    "forge25_nvarc75", "forge10_nvarc90", "arc_mega",
    "forge25_mega75", "forge10_nvarc45_mega45",
}
assert manifest["status"] == "complete"
assert set(manifest["arms"]) == expected
assert set(audit["arms"]) == expected
for arm in expected:
    assert manifest["arms"][arm]["support_pairs"] == 32768
    assert audit["arms"][arm]["canonical_overlap_count"] == 0
PY

busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
[[ -z "$busy" ]] || { echo "local GPU is busy: $busy" >&2; exit 1; }

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export USE_TF=0 TRANSFORMERS_NO_TF=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DRM_CODET5_MODEL_PATH="$CODET5"
export HF_HOME="$BASE/arc2026-cache/huggingface"
export HF_HUB_CACHE="$BASE/arc2026-cache/huggingface/hub"
export HF_DATASETS_CACHE="$BASE/arc2026-cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$BASE/arc2026-cache/huggingface/transformers"
export TORCH_HOME="$BASE/arc2026-cache/torch"
export WANDB_DIR="$BASE/arc2026-cache/wandb"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$WANDB_DIR"

required=(
  finetune_checkpoint.py evaluate_checkpoint.py pretrain.py puzzle_dataset.py drm_optimizers.py
  models/recursive_reasoning/rm.py models/codet5_support.py models/losses.py
  configs/arch/drm_support_w1280_c4.yaml
  configs/arch/drm_support_w1280_c4_codet5_residual.yaml
  configs/cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval.yaml
)
sha256sum "${required[@]}" >"$RUN/runtime_source_contract.sha256"

"$PY" - "$RUN/program_manifest.json" "$VARIANT" "$CODET5" "$DATA" "$EVAL_DATA" "$PRIOR_RUN" "$STEPS" "$BATCH" "$GRAD_ACCUM" "$EVAL_BATCH" "$PROBE_BATCH" "$SEED" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

path, source, codet5, data, evaluation, prior, steps, batch, grad_accum, eval_batch, probe_batch, seed = sys.argv[1:]
dataset_manifest = json.loads((Path(data) / "experiment_dataset_manifest.json").read_text())
payload = {
    "format_version": 1,
    "experiment": "w1280_codet5_residual_lower_forge_arc_mega_followup",
    "host": subprocess.check_output(["hostname"], text=True).strip(),
    "gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"], text=True
    ).strip(),
    "source_checkpoint": str(Path(source).resolve()),
    "source_code_root": str(Path.cwd()),
    "codet5_model": str(Path(codet5).resolve()),
    "dataset_root": str(Path(data).resolve()),
    "dataset_manifest": dataset_manifest,
    "evaluation_dataset": str(Path(evaluation).resolve()),
    "prior_comparison_summary": str((Path(prior) / "summary.json").resolve()),
    "evaluation_scope": "fixed ARC-2 holdout30; labels used only for post-run scoring",
    "architecture": "W1280 fixed-C4 DRM plus frozen CodeT5-small zero-start support residual",
    "arms": list(dataset_manifest["arms"]),
    "training": {
        "steps": int(steps), "microbatch_size": int(batch),
        "gradient_accumulation_steps": int(grad_accum),
        "optimizer_batch_size": int(batch) * int(grad_accum), "optimizer": "adam_atan2",
        "learning_rate": 6e-5, "warmup_steps": 500, "weight_decay": 0.1,
    },
    "evaluation": {
        "airv_views": 32, "holdout_batch_size": int(eval_batch),
        "in_domain_probe_batch_size": int(probe_batch), "seed": int(seed),
    },
    "query_labels_used_for_training_or_selection": False,
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
target = Path(path)
if target.exists() and target.read_text(encoding="utf-8") != text:
    raise SystemExit("immutable program manifest changed")
if not target.exists():
    temporary = target.with_name(f"{target.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, target)
print(text, end="")
PY

evaluate_arm() {
  local arm="$1" checkpoint="$2"
  local result_root="$RUN/results/$arm"
  if [[ ! -s "$result_root/step_${STEPS}/metrics.json" ]]; then
    echo "[forge-mega] holdout evaluation arm=$arm AIRV-32"
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" \
      --checkpoint "$checkpoint" \
      --output-dir "$result_root" \
      --step "$STEPS" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" \
      eval_seed="$SEED"
  fi
}

evaluate_probe() {
  local arm="$1" checkpoint="$2"
  local result_root="$RUN/probes/$arm"
  if [[ ! -s "$result_root/step_${STEPS}/metrics.json" ]]; then
    echo "[forge-mega] stratified 64-task probe arm=$arm"
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" \
      --checkpoint "$checkpoint" \
      --output-dir "$result_root" \
      --step "$STEPS" \
      global_batch_size="$PROBE_BATCH" \
      "data_paths=[$DATA/${arm}_probe]" \
      "data_paths_test=[$DATA/${arm}_probe]" \
      eval_seed="$SEED"
  fi
}

for arm in "${ARMS[@]}"; do
  checkpoint_root="$RUN/checkpoints/$arm"
  checkpoint="$checkpoint_root/step_${STEPS}"
  if [[ ! -s "$checkpoint" ]]; then
    resume_args=()
    [[ -s "$checkpoint_root/latest_training_state.json" ]] && resume_args+=(--resume)
    echo "[forge-mega] train arm=$arm steps=$STEPS microbatch=$BATCH accumulation=$GRAD_ACCUM resume=${#resume_args[@]}"
    "$PY" -u finetune_checkpoint.py \
      --config-name "$CONFIG" \
      --checkpoint "$VARIANT" \
      --data-path "$DATA/$arm" \
      --output-dir "$checkpoint_root" \
      --adapt-epochs "$STEPS" \
      --max-steps "$STEPS" \
      --log-every 25 \
      --checkpoint-every 500 \
      --recovery-keep 3 \
      --ema-snapshot-steps 2500 "$STEPS" \
      --ema-rate 0.999 \
      --wandb-mode disabled \
      --gradient-accumulation-steps "$GRAD_ACCUM" \
      "${resume_args[@]}" \
      global_batch_size="$BATCH" \
      seed=0 \
      optimizer=adam_atan2 \
      lr=6e-5 \
      lr_warmup_steps=500 \
      lr_min_ratio=0.1 \
      weight_decay=0.1 \
      support_aux_loss=none \
      support_aux_weight=0.0 \
      augment_train=true \
      augment_dihedral=true \
      augment_color=true \
      augment_translate=true
  fi
  evaluate_probe "$arm" "$checkpoint"
  evaluate_arm "$arm" "$checkpoint"
done

"$PY" - "$RUN" "$PRIOR_RUN/summary.json" "$STEPS" <<'PY'
import json
import os
from pathlib import Path
import sys

root, prior_path, steps = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
arms = ["forge25_nvarc75", "forge10_nvarc90", "arc_mega", "forge25_mega75", "forge10_nvarc45_mega45"]
rows = []
for arm in arms:
    result_path = root / "results" / arm / f"step_{steps}" / "metrics.json"
    metrics = json.loads(result_path.read_text())["metrics"]
    report = json.loads((root / "checkpoints" / arm / "finetune_report.json").read_text())
    probe = json.loads((root / "probes" / arm / f"step_{steps}" / "metrics.json").read_text())["metrics"]
    group = "ARC/arc2_holdout30"
    rows.append({
        "arm": arm,
        **{f"pass_at_{k}": metrics[f"{group}/pass@{k}"] for k in (1, 2, 5, 10, 32)},
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "probe_pass_at_1": probe["ARC/pass@1"],
        "probe_cell_accuracy": probe["all"]["accuracy"],
        "probe_lm_loss": probe["all"]["lm_loss"],
        "training_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
        "metrics_path": str(result_path),
    })
summary = {
    "format_version": 1,
    "status": "complete",
    "scope": "fixed ARC-2 holdout30 post-run scoring",
    "query_labels_used_for_training_or_selection": False,
    "prior_summary": str(prior_path),
    "prior_rows": json.loads(prior_path.read_text())["rows"],
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[forge-mega] complete summary=$RUN/summary.json"
