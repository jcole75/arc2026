#!/usr/bin/env bash
set -euo pipefail

# Compute-matched screen of confidence/time cell selection during DRM TTT.
# This is LIFT-inspired rather than exact LIFT: it holds the sampled DRM state
# fixed and changes only the primary supervised-cell subset. random_matched is
# therefore the causal equal-sparsity control for lift3.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_lift_inspired_ttt_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="${DRM_SOURCE:-$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc2_holdout30_aug0_seed626262}"
ARC2_CHALLENGES="${DRM_ARC2_CHALLENGES:-$BASE/data/arc2_holdout30_sources/challenges.json}"
ARC2_SOLUTIONS="${DRM_ARC2_SOLUTIONS:-$BASE/data/arc2_holdout30_sources/solutions.json}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_lift_inspired_ttt_20260809}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_step1600k_ttt5k_udm_dipod_quadrature_rl_20260809/UDM_DIPOD_QUADRATURE_RL_COMPLETE}"
SUITE="$RUN_ROOT/suite_airv32"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TTT_STEPS=2000
TTT_BATCH=12
EVAL_BATCH=192
EVAL_SEED=20260809
LR=1e-4
WARMUP_STEPS=400
VIEWS=32

mkdir -p "$RUN_ROOT"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for quadrature DiPOD completion: $WAIT_MARKER"
  sleep 60
done

cd "$ROOT"
test -x "$PY"
test -s "$SOURCE"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$ARC2_CHALLENGES"
test -s "$ARC2_SOLUTIONS"

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$SUITE"
if ! test -s "$SUITE/eval_suite_manifest.json"; then
  env PYTHONPATH="$ROOT" "$PY" dataset/build_arc_eval_suite.py \
    --arc2-challenges "$ARC2_CHALLENGES" \
    --arc2-solutions "$ARC2_SOLUTIONS" \
    --arc2-only --output-dir "$SUITE" \
    --seed "$EVAL_SEED" --num-aug "$VIEWS"
fi

{
  printf 'started_at=%s\n' "$(date -Is)"
  printf 'source=%s\nsource_sha256=%s\n' "$SOURCE" "$(sha256sum "$SOURCE" | awk '{print $1}')"
  printf 'pretrain_sha256=%s\nlosses_sha256=%s\nrm_sha256=%s\n' \
    "$(sha256sum pretrain.py | awk '{print $1}')" \
    "$(sha256sum models/losses.py | awk '{print $1}')" \
    "$(sha256sum models/recursive_reasoning/rm.py | awk '{print $1}')"
  printf 'config=%s\ntrain_data=%s\nsuite=%s\n' "$CONFIG" "$TRAIN_DATA" "$SUITE"
  printf 'ttt_steps=%s\nttt_batch=%s\neval_batch=%s\nairv=%s\n' "$TTT_STEPS" "$TTT_BATCH" "$EVAL_BATCH" "$VIEWS"
  printf 'optimizer=adam_atan2\nlr=%s\nwarmup_steps=%s\nlr_min_ratio=1.0\n' "$LR" "$WARMUP_STEPS"
  printf 'dynamic_online_augmentations=dihedral,color,translation\nseed=%s\n' "$EVAL_SEED"
  printf 'paper_relation=LIFT-inspired one-pass approximation; not exact two-pass LIFT\n'
} > "$RUN_ROOT/manifest.txt"

for arm in dense random_matched lift3; do
  mode="$arm"
  if test "$arm" = dense; then
    mode=none
  fi
  out="$RUN_ROOT/arms/$arm"
  mkdir -p "$out/checkpoints"
  if ! test -s "$out/checkpoints/step_$TTT_STEPS"; then
    echo "[$(date -Is)] TTT arm=$arm mode=$mode steps=$TTT_STEPS"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
        --output-dir "$out/checkpoints" --adapt-epochs "$TTT_STEPS" \
        --max-steps "$TTT_STEPS" --resume \
        --log-every 25 --checkpoint-every 500 --recovery-keep 5 \
        --ema-snapshot-steps 500 1000 --ema-rate 0.99 \
        --wandb-mode online --wandb-project arc2026-drm-learnability-ttt \
        --wandb-run-name "drm_w2048_${arm}_ttt2k_airv32_20260809" \
        --wandb-run-id "drm-w2048-${arm}-ttt2k-airv32-20260809" \
        global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
        lr="$LR" lr_min_ratio=1.0 lr_warmup_steps="$WARMUP_STEPS" \
        augment_train=true augment_dihedral=true augment_color=true \
        augment_translate=true \
        +arch.learnability_loss_mode="$mode" \
        +arch.learnability_vanilla_coefficient=3.0
  fi

  "$PY" - "$out/checkpoints/finetune_report.json" "$SOURCE" "$mode" <<'PY_GUARD'
import json, sys
report=json.load(open(sys.argv[1])); cfg=report["adaptation"]["config"]
assert str(report["source"]["checkpoint"]) == sys.argv[2]
assert cfg["global_batch_size"] == 12
assert cfg["optimizer"] == "adam_atan2"
assert cfg["lr"] == 1e-4 and cfg["lr_warmup_steps"] == 400
assert cfg["lr_min_ratio"] == 1.0
for key in ("augment_train", "augment_dihedral", "augment_color", "augment_translate"):
    assert cfg[key] is True, (key, cfg[key])
assert cfg["arch"]["learnability_loss_mode"] == sys.argv[3]
assert cfg["arch"]["learnability_vanilla_coefficient"] == 3.0
PY_GUARD

  for step in 500 1000 2000; do
    checkpoint="$out/checkpoints/step_$step"
    metrics="$RUN_ROOT/evals/$arm/airv$VIEWS/step_$step/metrics.json"
    test -s "$checkpoint"
    if ! test -s "$metrics"; then
      mkdir -p "$(dirname "$metrics")"
      echo "[$(date -Is)] AIRV-$VIEWS arm=$arm step=$step"
      env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
          --checkpoint "$checkpoint" \
          --output-dir "$RUN_ROOT/evals/$arm/airv$VIEWS" --step "$step" \
          global_batch_size="$EVAL_BATCH" \
          "data_paths=[$SUITE]" "data_paths_test=[$SUITE]" \
          eval_seed="$EVAL_SEED" evaluators.0.pass_Ks='[1,2,5,10,32]'
    fi
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for path in sorted((root/"evals").glob("*/airv32/step_*/metrics.json")):
    metrics=json.loads(path.read_text())["metrics"]
    rows.append({
        "arm": path.parts[-4],
        "ttt_steps": int(path.parent.name.removeprefix("step_")),
        "airv": 32,
        "pass@1": metrics.get("ARC/arc2_holdout30/pass@1", 0.0),
        "pass@2": metrics.get("ARC/arc2_holdout30/pass@2", 0.0),
        "pass@5": metrics.get("ARC/arc2_holdout30/pass@5", 0.0),
        "pass@10": metrics.get("ARC/arc2_holdout30/pass@10", 0.0),
        "pass@32": metrics.get("ARC/arc2_holdout30/pass@32", 0.0),
        "cell_accuracy": metrics.get("all", {}).get("accuracy", 0.0),
        "shape_accuracy": metrics.get("all", {}).get("shape_accuracy", 0.0),
        "lm_loss": metrics.get("all", {}).get("lm_loss", 0.0),
    })
expected={(arm,step) for arm in ("dense","random_matched","lift3") for step in (500,1000,2000)}
actual={(row["arm"],row["ttt_steps"]) for row in rows}
if actual != expected:
    raise SystemExit(f"incomplete result matrix missing={sorted(expected-actual)} extra={sorted(actual-expected)}")
by_step={}
for step in (500,1000,2000):
    step_rows=[row for row in rows if row["ttt_steps"] == step]
    by_step[str(step)]=sorted(
        step_rows,
        key=lambda row:(row["pass@2"],row["pass@1"],row["pass@5"],row["cell_accuracy"]),
        reverse=True,
    )
summary={
    "experiment":"LIFT-inspired one-pass cell selection with matched random sparsity control",
    "not_exact_lift":True,
    "rows":rows,
    "ranked_by_step":by_step,
}
(root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/LIFT_INSPIRED_TTT_COMPLETE"
echo "[$(date -Is)] LIFT-inspired matched TTT screen complete"
