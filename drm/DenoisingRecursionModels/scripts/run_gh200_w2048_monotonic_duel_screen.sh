#!/usr/bin/env bash
set -Eeuo pipefail

# Zero-update prerequisite for DUEL scoring. Current DRM random/confidence
# remasking is revocable, so compare it with two genuinely monotonic,
# deterministic fixed-cardinality policies before computing DUEL likelihoods.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_monotonic_duel_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_exact_augmented_action_rl_20260811/EXACT_ACTION_RL_TERMINAL}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_monotonic_duel_screen_20260811}"
DATA="$BASE/data/adaptive_support_leave_one_out_dev50_aug0_seed20260811"
MANIFEST="$DATA/support_leave_one_out_probe_manifest.json"
ONLINE_TTT_RUN="${DRM_ONLINE_TTT_RUN:-$BASE/runs/drm_w2048_dev50_online_loo_ttt_source_20260811}"
ONLINE_TTT_RECORD="$ONLINE_TTT_RUN/source.json"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
EVAL_SEED=20260811
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for exact-action terminal: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

"$PY" "$ROOT/scripts/validate_online_ttt_source.py" "$ONLINE_TTT_RECORD" \
  --minimum-examples 100000
SOURCE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$ONLINE_TTT_RECORD")"
SOURCE_SHA="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$ONLINE_TTT_RECORD")"
SOURCE_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["optimizer_steps"])' "$ONLINE_TTT_RECORD")"

for path in "$PY" "$SOURCE" "$MANIFEST" "$DATA/test/all__inputs.npy"; do
  test -s "$path" || { echo "missing monotonic-screen input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN/evals" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another monotonic DUEL screen owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_monotonic_duel_screen.sh
  "$PY" -m py_compile models/drm_rl.py models/recursive_reasoning/rm.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_drm_rl.py tests/test_monotonic_duel_decoder.py \
    tests/test_w2048_monotonic_duel_launcher.py -k monotonic
  "$PY" - "$MANIFEST" <<'PY_MANIFEST'
import json, sys
x=json.load(open(sys.argv[1]))
assert x["status"]=="pass" and x["source_task_count"]==50
assert x["pseudo_task_count"]==174 and x["support_output_count"]==174
assert x["contains_query_labels"] is False
assert x["contains_support_labels"] is True
assert x["held_pair_excluded_from_context"] is True
assert x["additional_ttt_permitted"] is False
assert x["task_groups"]=={
 "arc15_hard20":{"source_tasks":20,"pseudo_tasks":80,"support_outputs":80},
 "arc2_holdout30":{"source_tasks":30,"pseudo_tasks":94,"support_outputs":94}}
PY_MANIFEST
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

cat >"$RUN/manifest.txt" <<EOF
protocol=zero-update monotonic DUEL prerequisite
source_checkpoint=$SOURCE
source_sha256=$SOURCE_SHA
dataset=$DATA
contains_query_labels=false
held_support_pair_excluded_from_context=true
optimizer_updates=0
policies=random,revocable_confidence,monotonic_confidence,monotonic_margin
evaluation_batch=$EVAL_BATCH
evaluation_scope=arc15_hard20_plus_arc2_holdout30_support_pseudoqueries
duel_likelihood_computed=false
EOF

metrics_valid() {
  local path="$1"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_STEP" <<'PY_METRICS'
import json, math, sys
from collections import Counter
from pathlib import Path
p=Path(sys.argv[1]); x=json.load(open(p)); assert x["step"]==int(sys.argv[2])
m=x["metrics"]
assert math.isfinite(float(m["ARC/pass@1"]))
assert math.isfinite(float(m["all"]["accuracy"]))
assert math.isfinite(float(m["all"]["shape_accuracy"]))
q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==174
assert Counter(r["task_group"] for r in q)=={"arc15_hard20":80,"arc2_holdout30":94}
PY_METRICS
}

evaluate() {
  local arm="$1" confidence=false monotonic=none
  case "$arm" in
    random) ;;
    revocable_confidence) confidence=true ;;
    monotonic_confidence) monotonic=confidence ;;
    monotonic_margin) monotonic=margin ;;
    *) echo "unknown monotonic screen arm: $arm" >&2; exit 1 ;;
  esac
  local out="$RUN/evals/$arm"
  local metrics="$out/step_$SOURCE_STEP/metrics.json"
  metrics_valid "$metrics" 2>/dev/null && return
  test ! -e "$metrics" || { echo "refusing invalid metrics: $metrics" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --output-dir "$out" \
    --step "$SOURCE_STEP" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$DATA]" "data_paths_test=[$DATA]" eval_seed="$EVAL_SEED" \
    arch.diffusion_inference_confidence_masking="$confidence" \
    arch.diffusion_inference_monotonic_rule="$monotonic" \
    "evaluators.0.pass_Ks=[1]"
  metrics_valid "$metrics"
}

for arm in random revocable_confidence monotonic_confidence monotonic_margin; do
  evaluate "$arm"
done

"$PY" - "$RUN" "$SOURCE_STEP" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); step=int(sys.argv[2]); rows={}
for arm in ("random","revocable_confidence","monotonic_confidence","monotonic_margin"):
    x=json.load(open(root/f"evals/{arm}/step_{step}/metrics.json")); m=x["metrics"]
    rows[arm]={"pass@1":float(m["ARC/pass@1"]),
               "cell_accuracy":float(m["all"]["accuracy"]),
               "shape_accuracy":float(m["all"]["shape_accuracy"]),
               "evaluation_seconds":float(x["benchmark"]["evaluation_seconds"])}
baseline=max((rows[a] for a in ("random","revocable_confidence")),
             key=lambda r:(r["pass@1"],r["shape_accuracy"],r["cell_accuracy"]))
winner=max(("monotonic_confidence","monotonic_margin"),
           key=lambda a:(rows[a]["pass@1"],rows[a]["shape_accuracy"],rows[a]["cell_accuracy"]))
w=rows[winner]
preserved=(w["pass@1"] >= baseline["pass@1"]-1/174
           and w["shape_accuracy"] >= baseline["shape_accuracy"]-0.02
           and w["cell_accuracy"] >= baseline["cell_accuracy"]-0.02)
summary={"status":"complete","optimizer_updates":0,"duel_likelihood_computed":False,
 "evaluation_scope":"dev50_support_leave_one_out_174","rows":rows,
 "monotonic_winner":winner,"inference_quality_preserved":preserved,
 "preservation_gate":"at most one exact loss and <=2pp shape/cell loss versus best revocable baseline",
 "next_step":"implement teacher-forced DUEL score only if inference_quality_preserved"}
(root/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SUMMARY

rm -rf "$RUN/torchinductor_cache"
rm -f "$RUN/BLOCKED"
touch "$RUN/MONOTONIC_DUEL_SCREEN_TERMINAL"
echo "[$(date -Is)] monotonic DUEL prerequisite terminal"
