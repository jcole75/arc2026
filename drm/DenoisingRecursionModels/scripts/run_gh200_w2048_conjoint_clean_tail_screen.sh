#!/usr/bin/env bash
set -euo pipefail

# Isolate the amount of exact clean-input consolidation at the end of
# conjoint TTT.  Every arm shares the same source, optimizer, examples,
# augmentation stream, anneal start, and clean AIRV decoder.  Only the point
# at which input corruption and its reconstruction auxiliary reach zero
# changes. This is a fixed dev50 causal comparison, not a label-selected
# checkpoint sweep; the full 758-pair support set remains the TTT source.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/input_denoising_lite/step_1650000}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/input_denoising_lite/all_config.yaml}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810}"
REFERENCE_RUN="${DRM_REFERENCE_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
TOPD_RUN="${DRM_TOPD_RUN:-$BASE/runs/drm_w2048_conjoint_noaux_topd_source_teacher_20260810}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint_clean_tail_screen_20260810}"
WAIT_MARKER="${DRM_WAIT_MARKER:-}"
TRAIN_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15hard20_arc2holdout30_eval
TTT_STEPS=6250
TTT_BATCH=16
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

if test -n "$WAIT_MARKER"; then
  while ! test -f "$WAIT_MARKER"; do
    echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
    sleep 60
  done
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    2>/dev/null | grep -q .; do
    echo "[$(date -Is)] predecessor complete; waiting for its CUDA context to exit"
    sleep 10
  done
fi

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$TRAIN_DATA/train/all__inputs.npy" \
  "$TRAIN_DATA/train/all__labels.npy" "$EVAL_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/test_puzzles.json" \
  "$TOPD_RUN/evals/annealed_practical_reference/airv32/step_6250/metrics.json"; do
  test -s "$path" || { echo "missing clean-tail input: $path" >&2; exit 1; }
done

if test -z "$EVAL_BATCH"; then
  test -s "$BATCH_RUN/summary.json" || {
    echo "missing label-free inference-batch result: $BATCH_RUN/summary.json" >&2
    exit 1
  }
  EVAL_BATCH="$($PY - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json, sys
batch = int(json.load(open(sys.argv[1]))["recommended_inference_batch"])
assert batch in {128, 192, 256, 384, 512, 768}, batch
print(batch)
PY_BATCH
)"
fi

mkdir -p "$RUN_ROOT/ttt" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another clean-tail launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

"$PY" - "$SOURCE" "$SOURCE_CONFIG" "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/eval_suite_manifest.json" "$RUN_ROOT/preflight.json" <<'PY_PREFLIGHT'
import hashlib, json, sys
from pathlib import Path
import yaml
from pretrain import _input_denoising_anneal_scale

source, config_path, train_manifest, eval_manifest, output = map(Path, sys.argv[1:])
config = yaml.safe_load(config_path.read_text())
arch = config["arch"]
assert arch["input_denoising"] is True
assert arch["input_denoising_aux_weight"] == 0.03
assert arch["input_denoising_clean_probability"] == 0.5
train = json.loads(train_manifest.read_text())
assert train["num_aug"] == 0
assert train["task_groups"] == {
    "arc15_hard100": {"tasks": 100, "support_pairs": 400, "query_outputs": 100},
    "arc2_full120": {"tasks": 120, "support_pairs": 358, "query_outputs": 172},
}
evaluation = json.loads(eval_manifest.read_text())
assert evaluation["num_aug"] == 32
assert evaluation["task_groups"] == {
    "arc15_hard20": {"tasks": 20, "support_pairs": 80, "query_outputs": 20},
    "arc2_holdout30": {"tasks": 30, "support_pairs": 94, "query_outputs": 50},
}
ends = {"tail20": 0.80, "tail10": 0.90, "tail05": 0.95, "tail00": 1.00}
checks = {}
for arm, end in ends.items():
    checks[arm] = {
        "end_fraction": end,
        "clean_tail_fraction": 1.0 - end,
        "scale_at_end": _input_denoising_anneal_scale(
            step=6250, total_steps=6250, start_fraction=0.5, end_fraction=end
        ),
    }
    assert checks[arm]["scale_at_end"] == 0.0
hasher = hashlib.sha256()
with source.open("rb") as handle:
    for block in iter(lambda: handle.read(8 << 20), b""):
        hasher.update(block)
digest = hasher.hexdigest()
payload = {
    "status": "pass",
    "source_checkpoint": str(source),
    "source_checkpoint_sha256": digest,
    "schedule": checks,
    "shared_anneal_start_fraction": 0.5,
    "ttt_steps": 6250,
    "ttt_batch": 16,
    "ttt_examples": 100000,
    "dynamic_online_complete_augmentation": True,
    "evaluation_tasks": {"arc15_hard20": 20, "arc2_holdout30": 30},
    "query_labels_used_for_training_or_arm_selection": False,
    "inference_input_denoising": False,
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_PREFLIGHT

declare -A ENDS=(
  [tail20]=0.80
  [tail10]=0.90
  [tail05]=0.95
  [tail00]=1.00
)
declare -A CHECKPOINTS
declare -A REPORTS

train_arm() {
  local arm="$1" end_fraction="${ENDS[$1]}"
  local out="$RUN_ROOT/ttt/$arm"
  local checkpoint="$out/step_$TTT_STEPS"
  local report="$out/finetune_report.json"

  # Reuse the already completed 10% clean-tail arm byte-for-byte.  Repeating
  # it would change the online augmentation stream and turn a schedule screen
  # into a stochastic-replication experiment.
  if test "$arm" = tail10; then
    checkpoint="$REFERENCE_RUN/ttt/input_denoising_lite_annealed_aux/step_$TTT_STEPS"
    report="$REFERENCE_RUN/ttt/input_denoising_lite_annealed_aux/finetune_report.json"
  elif ! test -s "$checkpoint"; then
    mkdir -p "$out"
    echo "[$(date -Is)] training clean-tail arm=$arm end=$end_fraction"
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
      "$PY" -u finetune_checkpoint.py --config-name "$TRAIN_CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" --output-dir "$out" \
        --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" --resume \
        --log-every 25 --checkpoint-every 500 --recovery-keep 2 \
        --ema-snapshot-steps "$TTT_STEPS" --ema-rate 0.99 \
        --wandb-mode online --wandb-project arc2026-drm-conjoint-denoising-ttt \
        --wandb-run-name "drm_w2048_conjoint_clean_${arm}_20260810" \
        --wandb-run-id "drm-w2048-conjoint-clean-${arm}-20260810" \
        global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
        lr=3e-5 lr_min_ratio=1.0 lr_warmup_steps=400 \
        augment_train=true augment_dihedral=true augment_color=true \
        augment_translate=true \
        arch.input_denoising_anneal_start_fraction=0.5 \
        arch.input_denoising_anneal_end_fraction="$end_fraction"
  fi

  test -s "$checkpoint" && test -s "$report"
  "$PY" - "$report" "$SOURCE" "$end_fraction" <<'PY_REPORT'
import json, sys
report = json.load(open(sys.argv[1]))
cfg = report["adaptation"]["config"]
assert str(report["source"]["checkpoint"]) == sys.argv[2]
assert report["adaptation"]["optimizer_steps"] == 6250
assert report["adaptation"]["estimated_target_steps"] == 6250
assert cfg["global_batch_size"] == 16
assert cfg["optimizer"] == "adam_atan2"
assert cfg["lr"] == 3e-5 and cfg["lr_warmup_steps"] == 400
assert cfg["arch"]["input_denoising"] is True
assert cfg["arch"]["input_denoising_aux_weight"] == 0.03
assert cfg["arch"]["input_denoising_clean_probability"] == 0.5
assert cfg["arch"]["input_denoising_anneal_start_fraction"] == 0.5
assert cfg["arch"]["input_denoising_anneal_end_fraction"] == float(sys.argv[3])
for key in ("augment_train", "augment_dihedral", "augment_color", "augment_translate"):
    assert cfg[key] is True
PY_REPORT
  local audit="$RUN_ROOT/ttt/$arm/input_denoising_endpoint_audit.json"
  mkdir -p "$(dirname "$audit")"
  "$PY" scripts/audit_finetune_input_denoising_endpoint.py \
    --report "$report" --output "$audit" --expected-step "$TTT_STEPS"
  CHECKPOINTS[$arm]="$checkpoint"
  REPORTS[$arm]="$report"
}

metrics_valid() {
  local path="$1" checkpoint="$2"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" <<'PY_METRICS'
import json, sys
from collections import Counter
from pathlib import Path
from scripts.summarize_conjoint_full_eval import _row

path = Path(sys.argv[1])
row = _row(path)
assert row["checkpoint"] == sys.argv[2]
assert row["step"] == 6250 and row["airv_views"] == 32
diagnostics = json.loads((path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text())
submission = json.loads((path.parent / "evaluators/ARC/submission.json").read_text())
assert len(submission) == 50 and len(diagnostics["queries"]) == 70
assert diagnostics["pass_Ks"] == [1, 2, 5, 10, 32]
counts = Counter(row["task_group"] for row in diagnostics["queries"])
assert counts == {"arc15_hard20": 20, "arc2_holdout30": 50}
assert {row["task_name"] for row in diagnostics["queries"]} == set(submission)
PY_METRICS
}

evaluate_arm() {
  local arm="$1" checkpoint="${CHECKPOINTS[$1]}"
  local out="$RUN_ROOT/evals/$arm/airv32"
  local metrics="$out/step_$TTT_STEPS/metrics.json"
  if test "$arm" = tail10; then
    out="$TOPD_RUN/evals/annealed_practical_reference/airv32"
    metrics="$out/step_$TTT_STEPS/metrics.json"
  fi
  if ! metrics_valid "$metrics" "$checkpoint" 2>/dev/null; then
    mkdir -p "$out"
    echo "[$(date -Is)] evaluating clean-tail arm=$arm dev50 AIRV-32"
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$EVAL_CONFIG" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$TTT_STEPS" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
        "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
        arch.diffusion_inference_confidence_masking=false \
        evaluators.0.pass_Ks=[1,2,5,10,32]
  fi
  metrics_valid "$metrics" "$checkpoint"
  printf '%s\t%s\t%s\t%s\n' "$arm" "${ENDS[$arm]}" \
    "${REPORTS[$arm]}" "$metrics" >>"$RUN_ROOT/rows.tsv"
}

rm -f "$RUN_ROOT/rows.tsv"
for arm in tail20 tail10 tail05 tail00; do train_arm "$arm"; done
for arm in tail20 tail10 tail05 tail00; do evaluate_arm "$arm"; done

"$PY" - "$RUN_ROOT/rows.tsv" "$RUN_ROOT/summary.json" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
from scripts.summarize_conjoint_full_eval import _row

rows = []
for line in Path(sys.argv[1]).read_text().splitlines():
    arm, end, report, metrics = line.split("\t")
    row = _row(Path(metrics))
    row.update({
        "clean_tail_arm": arm,
        "anneal_start_fraction": 0.5,
        "anneal_end_fraction": float(end),
        "clean_tail_fraction": 1.0 - float(end),
        "finetune_report": report,
        "query_label_selected": False,
    })
    rows.append(row)
payload = {
    "schema_version": 1,
    "status": "complete",
    "design": "clean-tail length causal ablation; all arms evaluated",
    "selection": None,
    "query_labels_used_for_training_or_arm_selection": False,
    "rows": rows,
}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/CONJOINT_CLEAN_TAIL_SCREEN_COMPLETE"
echo "[$(date -Is)] conjoint clean-tail dev50 AIRV-32 screen complete"
