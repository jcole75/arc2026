#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-drm/repo_w2048_edit_elastic_headtohead_20260801
PY=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
RUN_ROOT=/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808
SUITE=$RUN_ROOT/suites/aug16
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
EVAL_BATCH=192
EVAL_SEED=20260808

cd "$ROOT"
test -x "$PY"
test -s "$SUITE/eval_suite_manifest.json"
exec > >(tee -a "$RUN_ROOT/muon_horizon.log") 2>&1

echo "[$(date -Is)] waiting for active 25k trajectory and AIRV ladder"
while test ! -e "$RUN_ROOT/DYNAMIC_SELECTED_SWEEP_COMPLETE"; do
  sleep 60
done

for tag in 0p0015 0p0025 0p0035; do
  arm=muon_screen_lr${tag}_s2000
  checkpoint_root=$RUN_ROOT/arms/$arm/checkpoints
  eval_root=$RUN_ROOT/evals/$arm/airv16
  for step in 500 1000 1500; do
    checkpoint=$checkpoint_root/step_$step
    metrics=$eval_root/step_$step/metrics.json
    test -s "$checkpoint"
    if test ! -s "$metrics"; then
      mkdir -p "$eval_root"
      echo "[$(date -Is)] AIRV-16 arm=$arm step=$step"
      env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
          --checkpoint "$checkpoint" --output-dir "$eval_root" --step "$step" \
          global_batch_size="$EVAL_BATCH" \
          "data_paths=[$SUITE]" "data_paths_test=[$SUITE]" \
          eval_seed="$EVAL_SEED" evaluators.0.pass_Ks='[1,2,5,10,16]'
    fi
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json, sys
from pathlib import Path

root=Path(sys.argv[1]); rows=[]
for p in sorted(root.glob("evals/muon_screen_lr*_s2000/airv16/step_*/metrics.json")):
    d=json.loads(p.read_text())["metrics"]
    arm=p.parts[-4]; step=int(p.parts[-2].removeprefix("step_"))
    rows.append({
        "arm":arm,
        "ttt_steps":step,
        "pass@1":d.get("ARC/arc2_holdout30/pass@1",0.0),
        "pass@2":d.get("ARC/arc2_holdout30/pass@2",0.0),
        "pass@5":d.get("ARC/arc2_holdout30/pass@5",0.0),
        "pass@10":d.get("ARC/arc2_holdout30/pass@10",0.0),
        "pass@16":d.get("ARC/arc2_holdout30/pass@16",0.0),
        "cell_accuracy":d.get("all",{}).get("accuracy",0.0),
        "lm_loss":d.get("all",{}).get("lm_loss",0.0),
    })
if len(rows) != 12:
    raise SystemExit(f"expected 12 Muon horizon rows, got {len(rows)}")
winner=max(rows,key=lambda r:(r["pass@2"],r["pass@1"],r["pass@5"],r["pass@16"],r["cell_accuracy"]))
(root/"muon_horizon_summary.json").write_text(json.dumps({"rows":rows,"winner":winner},indent=2)+"\n")
print(json.dumps({"rows":rows,"winner":winner},indent=2))
PY_SUMMARY

touch "$RUN_ROOT/MUON_HORIZON_COMPLETE"
echo "[$(date -Is)] Muon horizon evaluation complete"
