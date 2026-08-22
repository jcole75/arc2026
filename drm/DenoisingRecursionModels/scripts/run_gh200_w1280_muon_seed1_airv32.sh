#!/usr/bin/env bash
set -Eeuo pipefail

# Bounded reduced-dev50 AIRV-32 follow-up for the independently replicated
# W1280 Muon trajectory, followed by a label-blind two-seed top-2 ensemble.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_step1600k_fullsuite_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PARENT="$BASE/runs/drm_w1280_step1600k_dev50_online_loo_sweep_20260811"
REPL="$BASE/runs/drm_w1280_muon25k_seed1_replication_20260812"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_muon25k_seed1_airv32_20260812}"
CHECKPOINT="$REPL/checkpoints/step_830"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc15hard20_arc2holdout30_eval

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another W1280 seed1 AIRV-32 run owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local s=$?; trap - ERR INT TERM; echo "$(date -Is) status=$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

bash -n scripts/run_gh200_w1280_muon_seed1_airv32.sh
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q tests/test_w1280_muon_seed1_airv32_launcher.py
test -f "$REPL/W1280_MUON25K_SEED_REPLICATION_COMPLETE"
test -s "$CHECKPOINT" && test -s "$DATA/eval_suite_manifest.json"
"$PY" - "$REPL/summary.json" "$DATA/eval_suite_manifest.json" <<'PY_GUARD'
import json,sys
r=json.load(open(sys.argv[1])); d=json.load(open(sys.argv[2]))
assert r["status"]=="complete" and r["scope"]=="reduced dev50 AIRV-8 only"
assert d["num_aug"]==32 and d["seed"]==20260810
assert d["task_groups"]["arc15_hard20"]["tasks"]==20
assert d["task_groups"]["arc2_holdout30"]["tasks"]==30
PY_GUARD

OUT="$RUN/eval_airv32"
if ! test -s "$OUT/step_830/metrics.json"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$CHECKPOINT" --output-dir "$OUT" \
    --step 830 global_batch_size=128 "data_paths=[$DATA]" \
    "data_paths_test=[$DATA]" eval_seed=20260810 \
    'evaluators.0.pass_Ks=[1,2,5,10,32]' +evaluators.0.save_view_diagnostics=true
fi

mkdir -p "$RUN/ensemble"
"$PY" scripts/materialize_arc_topk_ensemble.py \
  --input seed0="$PARENT/formal/selected/airv32/step_830/evaluators/ARC/candidate_diagnostics.json" \
  --input seed1="$OUT/step_830/evaluators/ARC/candidate_diagnostics.json" \
  --source-top-k 2 --output-k 2 --output "$RUN/ensemble/submission.json" \
  --report "$RUN/ensemble/report.json"

"$PY" - "$PARENT" "$REPL" "$RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
parent,repl,root=map(Path,sys.argv[1:]); rows=[]
for tag,path in (
 ("seed0_airv8",parent/"formal/selected/airv8/step_830/metrics.json"),
 ("seed1_airv8",repl/"eval_airv8/step_830/metrics.json"),
 ("seed0_airv32",parent/"formal/selected/airv32/step_830/metrics.json"),
 ("seed1_airv32",root/"eval_airv32/step_830/metrics.json")):
    m=json.load(open(path))["metrics"]
    rows.append({"tag":tag,"pass@1":float(m["ARC/pass@1"]),
      "pass@2":float(m["ARC/pass@2"]),"pass@5":float(m["ARC/pass@5"]),
      "pass@max":float(m["ARC/pass@8"] if "airv8" in tag else m["ARC/pass@32"]),
      "arc15_pass@2":float(m["ARC/arc15_hard20/pass@2"]),
      "arc2_pass@2":float(m["ARC/arc2_holdout30/pass@2"]),
      "cell_accuracy":float(m["all"]["accuracy"])})
ensemble=json.load(open(root/"ensemble/report.json"))["posthoc_metrics"]
payload={"status":"complete","scope":"reduced dev50 only","rows":rows,
 "ensemble_method":"label-blind equal-source vote over each seed's top two",
 "ensemble_pass@1":ensemble["combined"]["pass"]["pass@1"]["evaluator_task_macro"],
 "ensemble_pass@2":ensemble["combined"]["pass"]["pass@2"]["evaluator_task_macro"],
 "ensemble_report":str(root/"ensemble/report.json")}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_SUMMARY

rm -f "$RUN/BLOCKED"
touch "$RUN/W1280_MUON_SEED1_AIRV32_COMPLETE"
echo "[$(date -Is)] W1280 Muon seed1 AIRV-32 and two-seed ensemble complete"
