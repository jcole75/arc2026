#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_EXTERNAL_BASE:-/media/jcole75/8T}"
PRIOR_RUN="${DRM_PRIOR_RUN:-$BASE/arc2026-runs/drm_w1280_codet5_concept_forge_data_20260815_attempt3_b16x2}"
ROOT="${DRM_SOURCE_ROOT:-$PRIOR_RUN/recovery_source_snapshot}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
VARIANT="${DRM_SOURCE_VARIANT:-$PRIOR_RUN/source_variant/step_1600000}"
VARIANT_SHA256="515cc6ef6fce150fc1e08f6892b82b2641bf967fcb778f62e00ca75eaf590c97"
CODET5="${DRM_CODET5_MODEL_PATH:-$BASE/root-model-archive/2026-08-08/home-jcole75/arc2026/model_pretrained/codet5_small_nvarc_augmented}"
CODET5_SHA256="b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62"
DATA="${DRM_EXPERIMENT_DATA:?set DRM_EXPERIMENT_DATA}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/arc2026-data/drm/arc2_holdout30_aug32}"
RUN="${DRM_RUN_ROOT:?set DRM_RUN_ROOT}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval
STEPS="${DRM_TRAIN_STEPS:-3500}"
BATCH="${DRM_TRAIN_BATCH_SIZE:-16}"
GRAD_ACCUM="${DRM_GRADIENT_ACCUMULATION_STEPS:-2}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-16}"
PROBE_BATCH="${DRM_PROBE_BATCH_SIZE:-16}"
SEED="${DRM_EXPERIMENT_SEED:-20260817}"
TRAINING_SEED="${DRM_TRAINING_SEED:-0}"
IFS=',' read -r -a ARMS <<<"${DRM_REPLICATION_ARMS:-nvarc_original}"

test -x "$PY"; test -d "$ROOT"; test -s "$VARIANT"; test -s "$CODET5/model.safetensors"
test -s "$DATA/experiment_dataset_manifest.json"; test -s "$EVAL_DATA/test/dataset.json"
findmnt -T "$BASE" >/dev/null
printf '%s  %s\n' "$VARIANT_SHA256" "$VARIANT" | sha256sum --check --status
printf '%s  %s\n' "$CODET5_SHA256" "$CODET5/model.safetensors" | sha256sum --check --status

"$PY" - "$DATA/experiment_dataset_manifest.json" "${ARMS[@]}" <<'PY'
import json
from pathlib import Path
import sys
manifest = json.loads(Path(sys.argv[1]).read_text())
for arm in sys.argv[2:]:
    assert arm in manifest["arms"], arm
    assert manifest["arms"][arm]["support_pairs"] == 32768
assert manifest["status"] == "complete"
PY

busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
[[ -z "$busy" ]] || { echo "local GPU is busy: $busy" >&2; exit 1; }
mkdir -p "$RUN"; exec 9>"$RUN/launcher.lock"; flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
exec > >(tee -a "$RUN/run.log") 2>&1
mark_failed() { local status=$?; printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"; exit "$status"; }
trap mark_failed ERR

cd "$ROOT"
export PYTHONPATH="$ROOT" DISABLE_COMPILE=1 USE_TF=0 TRANSFORMERS_NO_TF=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DRM_CODET5_MODEL_PATH="$CODET5"
export HF_HOME="$BASE/arc2026-cache/huggingface" HF_HUB_CACHE="$BASE/arc2026-cache/huggingface/hub" HF_DATASETS_CACHE="$BASE/arc2026-cache/huggingface/datasets" TRANSFORMERS_CACHE="$BASE/arc2026-cache/huggingface/transformers" TORCH_HOME="$BASE/arc2026-cache/torch" WANDB_DIR="$BASE/arc2026-cache/wandb"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$WANDB_DIR"
required=(finetune_checkpoint.py evaluate_checkpoint.py pretrain.py puzzle_dataset.py drm_optimizers.py models/recursive_reasoning/rm.py models/codet5_support.py models/losses.py configs/arch/drm_support_w1280_c4.yaml configs/arch/drm_support_w1280_c4_codet5_residual.yaml configs/cfg_full_ttt_airv_support_w1280_c4_codet5_residual_arc2_eval.yaml)
sha256sum "${required[@]}" >"$RUN/runtime_source_contract.sha256"

evaluate_probe() {
  local arm="$1" checkpoint="$2" result_root="$RUN/probes/$1"
  if [[ ! -s "$result_root/step_${STEPS}/metrics.json" ]]; then
    echo "[nvarc-repl] probe arm=$arm"
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$result_root" --step "$STEPS" global_batch_size="$PROBE_BATCH" "data_paths=[$DATA/${arm}_probe]" "data_paths_test=[$DATA/${arm}_probe]" eval_seed="$SEED"
  fi
}
evaluate_arm() {
  local arm="$1" checkpoint="$2" result_root="$RUN/results/$1"
  if [[ ! -s "$result_root/step_${STEPS}/metrics.json" ]]; then
    echo "[nvarc-repl] holdout evaluation arm=$arm AIRV-32"
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$result_root" --step "$STEPS" global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" eval_seed="$SEED"
  fi
}

for arm in "${ARMS[@]}"; do
  checkpoint_root="$RUN/checkpoints/$arm"; checkpoint="$checkpoint_root/step_${STEPS}"
  if [[ ! -s "$checkpoint" ]]; then
    resume_args=(); [[ -s "$checkpoint_root/latest_training_state.json" ]] && resume_args+=(--resume)
    echo "[nvarc-repl] train arm=$arm steps=$STEPS microbatch=$BATCH accumulation=$GRAD_ACCUM"
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" --checkpoint "$VARIANT" --data-path "$DATA/$arm" --output-dir "$checkpoint_root" --adapt-epochs "$STEPS" --max-steps "$STEPS" --log-every 25 --checkpoint-every 500 --recovery-keep 3 --ema-snapshot-steps 2500 "$STEPS" --ema-rate 0.999 --wandb-mode disabled --gradient-accumulation-steps "$GRAD_ACCUM" "${resume_args[@]}" global_batch_size="$BATCH" seed="$TRAINING_SEED" optimizer=adam_atan2 lr=6e-5 lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 support_aux_loss=none support_aux_weight=0.0 augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  fi
  evaluate_probe "$arm" "$checkpoint"
  evaluate_arm "$arm" "$checkpoint"
done

"$PY" - "$RUN" "$DATA/experiment_dataset_manifest.json" "$EVAL_DATA" "$STEPS" "$TRAINING_SEED" "${ARMS[@]}" <<'PY'
import json, os
from pathlib import Path
import sys
root, manifest_path, evaluation_root, steps, training_seed = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
arms = sys.argv[6:]
manifest = json.loads(Path(manifest_path).read_text())
evaluation_manifest_path = evaluation_root / "eval_suite_manifest.json"
evaluation_manifest = json.loads(evaluation_manifest_path.read_text()) if evaluation_manifest_path.is_file() else {}
evaluation_tasks = sum(int(row["tasks"]) for row in evaluation_manifest.get("task_groups", {}).values())
rows = []
for arm in arms:
    hp = root / "results" / arm / f"step_{steps}" / "metrics.json"
    pp = root / "probes" / arm / f"step_{steps}" / "metrics.json"
    h = json.loads(hp.read_text()); p = json.loads(pp.read_text())
    hm = h["metrics"]; pm = p["metrics"]
    rows.append({"arm": arm, **{f"pass_at_{k}": hm[f"ARC/arc2_holdout30/pass@{k}"] for k in (1,2,5,10,32,100,300)}, "cell_accuracy": hm["all"]["accuracy"], "lm_loss": hm["all"]["lm_loss"], "probe_pass_at_1": pm["ARC/pass@1"], "probe_cell_accuracy": pm["all"]["accuracy"], "probe_lm_loss": pm["all"]["lm_loss"], "metrics_path": str(hp)})
summary = {
    "format_version": 1,
    "status": "complete",
    "scope": "fixed ARC-2 post-run scoring",
    "seed": manifest["seed"],
    "dataset_seed": manifest["seed"],
    "training_seed": training_seed,
    "evaluation_seed": int(os.environ.get("DRM_EXPERIMENT_SEED", manifest["seed"])),
    "evaluation_dataset": str(evaluation_root.resolve()),
    "evaluation_task_count": evaluation_tasks,
    "source": manifest.get("source", {}),
    "holdout_audit": manifest.get("holdout_audit", {}),
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[nvarc-repl] complete summary=$RUN/summary.json"
