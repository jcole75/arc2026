#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-drm/repo_w2048_edit_elastic_headtohead_20260801
PY=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
SOURCE=/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000
TRAIN_DATA=/lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_aug0_seed626262
ARC2_CHALLENGES=/lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/challenges.json
ARC2_SOLUTIONS=/lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_sources/solutions.json
RUN_ROOT=/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808
SUITES_BASE=$RUN_ROOT/suites
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TTT_BATCH=12
EVAL_BATCH=192
WARMUP_STEPS=400
EVAL_SEED=20260808

cd "$ROOT"
test -x "$PY"
test -s "$SOURCE"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$ARC2_CHALLENGES"
test -s "$ARC2_SOLUTIONS"
mkdir -p "$RUN_ROOT" "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/suites"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

printf 'started_at=%s\nsource=%s\nsource_sha256=%s\ntrain_data=%s\nconfig=%s\nttt_batch=%s\nwarmup_steps=%s\neval_batch=%s\neval_seed=%s\nmuon_points=%s\n' \
  "$(date -Is)" "$SOURCE" "$(sha256sum "$SOURCE" | awk '{print $1}')" "$TRAIN_DATA" "$CONFIG" "$TTT_BATCH" "$WARMUP_STEPS" "$EVAL_BATCH" "$EVAL_SEED" 'muon_lr=0.0015,0.0025,0.0035 aux_lr=1e-4'

for views in 8 16 32 64 128; do
  suite=$SUITES_BASE/aug$views
  if test ! -s "$suite/eval_suite_manifest.json"; then
    mkdir -p "$suite"
    env PYTHONPATH="$ROOT" "$PY" dataset/build_arc_eval_suite.py \
      --arc2-challenges "$ARC2_CHALLENGES" \
      --arc2-solutions "$ARC2_SOLUTIONS" \
      --arc2-only --output-dir "$suite" \
      --seed "$EVAL_SEED" --num-aug "$views"
  fi
done

for lr in 3e-5 6e-5 1e-4; do
  tag=$(echo "$lr" | tr . p)
  arm=lr_screen_lr$tag"_s2000"
  out=$RUN_ROOT/arms/$arm
  mkdir -p "$out/checkpoints"
  if test ! -s "$out/checkpoints/step_2000"; then
    echo "[$(date -Is)] TTT arm=$arm lr=$lr steps=2000 batch=$TTT_BATCH dynamic_online=true"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
        --output-dir "$out/checkpoints" --adapt-epochs 2000 --max-steps 2000 \
        --log-every 25 --checkpoint-every 500 --recovery-keep 2 \
        --ema-snapshot-steps 500 1000 1500 2000 --ema-rate 0.99 --wandb-mode disabled \
        global_batch_size="$TTT_BATCH" \
        lr="$lr" lr_min_ratio=1.0 lr_warmup_steps="$WARMUP_STEPS" \
        augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  fi
  "$PY" - "$out/checkpoints/finetune_report.json" <<'PY_GUARD'
import json, sys
cfg = json.load(open(sys.argv[1]))["adaptation"]["config"]
for key in ("augment_train", "augment_dihedral", "augment_color", "augment_translate"):
    assert cfg.get(key) is True, (key, cfg.get(key))
print("verified dynamic online augmentation flags")
PY_GUARD

  eval_out=$RUN_ROOT/evals/$arm/airv16
  if test ! -s "$eval_out/step_2000/metrics.json"; then
    mkdir -p "$eval_out"
    echo "[$(date -Is)] AIRV-16 arm=$arm"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$out/checkpoints/step_2000" --output-dir "$eval_out" --step 2000 \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug16]" "data_paths_test=[$SUITES_BASE/aug16]" \
        eval_seed="$EVAL_SEED" evaluators.0.pass_Ks='[1,2,5,10,16]'
  fi
done

for muon_lr in 0.0015 0.0025 0.0035; do
  tag=$(echo "$muon_lr" | tr . p)
  arm=muon_screen_lr$tag"_s2000"
  out=$RUN_ROOT/arms/$arm
  mkdir -p "$out/checkpoints"
  if test ! -s "$out/checkpoints/step_2000"; then
    echo "[$(date -Is)] TTT arm=$arm optimizer=muon muon_lr=$muon_lr aux_lr=1e-4 steps=2000 batch=$TTT_BATCH dynamic_online=true"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
        --output-dir "$out/checkpoints" --adapt-epochs 2000 --max-steps 2000 \
        --log-every 25 --checkpoint-every 500 --recovery-keep 2 \
        --ema-snapshot-steps 500 1000 1500 2000 --ema-rate 0.99 --wandb-mode disabled \
        global_batch_size="$TTT_BATCH" \
        optimizer=muon lr=1e-4 muon_lr="$muon_lr" muon_momentum=0.95 weight_decay=0.05 \
        lr_min_ratio=1.0 lr_warmup_steps="$WARMUP_STEPS" \
        augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  fi
  "$PY" - "$out/checkpoints/finetune_report.json" <<'PY_GUARD_MUON'
import json, sys
cfg = json.load(open(sys.argv[1]))["adaptation"]["config"]
assert cfg.get("optimizer") == "muon", cfg.get("optimizer")
for key in ("augment_train", "augment_dihedral", "augment_color", "augment_translate"):
    assert cfg.get(key) is True, (key, cfg.get(key))
print("verified Muon and dynamic online augmentation flags")
PY_GUARD_MUON

  eval_out=$RUN_ROOT/evals/$arm/airv16
  if test ! -s "$eval_out/step_2000/metrics.json"; then
    mkdir -p "$eval_out"
    echo "[$(date -Is)] AIRV-16 arm=$arm"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$out/checkpoints/step_2000" --output-dir "$eval_out" --step 2000 \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug16]" "data_paths_test=[$SUITES_BASE/aug16]" \
        eval_seed="$EVAL_SEED" evaluators.0.pass_Ks='[1,2,5,10,16]'
  fi
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
paths = list((root / "evals").glob("lr_screen_*/airv16/step_2000/metrics.json"))
paths += list((root / "evals").glob("muon_screen_*/airv16/step_2000/metrics.json"))
for p in sorted(paths):
    d = json.loads(p.read_text())["metrics"]
    arm = p.parts[-4]
    rows.append({
        "arm": arm,
        "optimizer": "muon" if arm.startswith("muon_") else "adam_atan2",
        "pass@1": d.get("ARC/arc2_holdout30/pass@1", 0.0),
        "pass@2": d.get("ARC/arc2_holdout30/pass@2", 0.0),
        "pass@5": d.get("ARC/arc2_holdout30/pass@5", 0.0),
        "pass@10": d.get("ARC/arc2_holdout30/pass@10", 0.0),
        "pass@16": d.get("ARC/arc2_holdout30/pass@16", 0.0),
        "dense_accuracy": d.get("all", {}).get("accuracy", 0.0),
        "lm_loss": d.get("all", {}).get("lm_loss", 0.0),
    })
if not rows:
    raise SystemExit("no LR metrics found")
winner = max(rows, key=lambda r: (r["pass@2"], r["pass@1"], r["pass@5"], r["dense_accuracy"]))
(root / "lr_screen_summary.json").write_text(json.dumps({"rows": rows, "winner": winner}, indent=2) + "\n")
print(json.dumps({"rows": rows, "winner": winner}, indent=2))
PY_SUMMARY

touch "$RUN_ROOT/LR_SCREEN_COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
