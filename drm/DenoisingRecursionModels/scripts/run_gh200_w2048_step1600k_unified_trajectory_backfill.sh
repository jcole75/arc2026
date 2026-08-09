#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-drm/repo_w2048_edit_elastic_headtohead_20260801
PY=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
RUN_ROOT=/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808
SUITES_BASE=$RUN_ROOT/suites
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TRAJECTORY_CHECKPOINTS=$RUN_ROOT/selected/selected_ttt10000/checkpoints
EVAL_ROOT=$RUN_ROOT/selected/evals/selected_ttt10000
EVAL_BATCH=192
EVAL_SEED=20260808

cd "$ROOT"
test -x "$PY"
test -s "$TRAJECTORY_CHECKPOINTS/step_5000"
test -s "$TRAJECTORY_CHECKPOINTS/step_10000"
exec > >(tee -a "$RUN_ROOT/unified_trajectory_backfill.log") 2>&1

echo "[$(date -Is)] waiting for Muon horizon evaluation"
while test ! -e "$RUN_ROOT/MUON_HORIZON_COMPLETE"; do
  sleep 60
done

for step in 5000 10000; do
  checkpoint=$TRAJECTORY_CHECKPOINTS/step_$step
  for views in 8 16 32 64 128; do
    eval_out=$EVAL_ROOT/airv$views
    metrics=$eval_out/step_$step/metrics.json
    if test ! -s "$metrics"; then
      mkdir -p "$eval_out"
      echo "[$(date -Is)] unified trajectory step=$step AIRV-$views"
      env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
          --checkpoint "$checkpoint" --output-dir "$eval_out" --step "$step" \
          global_batch_size="$EVAL_BATCH" \
          "data_paths=[$SUITES_BASE/aug${views}]" "data_paths_test=[$SUITES_BASE/aug${views}]" \
          eval_seed="$EVAL_SEED" evaluators.0.pass_Ks="[1,2,5,10,${views}]"
    fi
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json, sys
from pathlib import Path

root=Path(sys.argv[1]); rows=[]
patterns=(
    "selected/evals/selected_ttt10000/airv*/step_5000/metrics.json",
    "selected/evals/selected_ttt10000/airv*/step_10000/metrics.json",
    "selected/evals/selected_ttt25000/airv*/step_25000/metrics.json",
)
for pattern in patterns:
    for p in sorted(root.glob(pattern)):
        d=json.loads(p.read_text())["metrics"]
        views=int(p.parts[-3].removeprefix("airv"))
        step=int(p.parts[-2].removeprefix("step_"))
        rows.append({
            "ttt_steps":step,
            "airv_views":views,
            "pass@1":d.get("ARC/arc2_holdout30/pass@1",0.0),
            "pass@2":d.get("ARC/arc2_holdout30/pass@2",0.0),
            "pass@5":d.get("ARC/arc2_holdout30/pass@5",0.0),
            "pass@10":d.get("ARC/arc2_holdout30/pass@10",0.0),
            f"pass@{views}":d.get(f"ARC/arc2_holdout30/pass@{views}",0.0),
            "cell_accuracy":d.get("all",{}).get("accuracy",0.0),
            "shape_accuracy":d.get("all",{}).get("shape_accuracy",0.0),
        })
if len(rows) != 15:
    raise SystemExit(f"expected 15 unified trajectory rows, got {len(rows)}")
(root/"unified_trajectory_summary.json").write_text(json.dumps(rows,indent=2)+"\n")
print(json.dumps(rows,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/UNIFIED_TRAJECTORY_EVAL_COMPLETE"
echo "[$(date -Is)] unified trajectory evaluation complete"
