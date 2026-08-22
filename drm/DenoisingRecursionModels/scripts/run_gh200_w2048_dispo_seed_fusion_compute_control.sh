#!/usr/bin/env bash
set -Eeuo pipefail

# Exact forward-view compute control for the two AIRV-8 DiSPO seed pools.
# Each AIRV-8 evaluation has identity + 8 augmentations, so the two-policy
# fusion consumed 18 forward views/query. Compare it with one policy evaluated
# on identity + 17 augmentations, after the active dose program releases CUDA.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
DOSE="${DRM_DOSE_RUN:-$BASE/runs/drm_w2048_short_horizon_dispo_c0125_dose_replication_20260812}"
REPLICATION="${DRM_REPLICATION_RUN:-$BASE/runs/drm_w2048_short_horizon_dispo_c0125_seed_replication_20260812}"
COEFFICIENT="${DRM_COEFFICIENT_RUN:-$BASE/runs/drm_w2048_short_horizon_dispo_coef_sweep_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_dispo_seed_fusion_compute_control_20260812}"
WAIT_MARKER="$DOSE/DISPO_C0125_DOSE_REPLICATION_TERMINAL"
ORIGINAL="$COEFFICIENT/arms/c0125/step_100"
ORIGINAL_SHA=e8400740cd803b150a9776337587a31fc0227dff3a27f1e47d46ebe0c84edf37
PROTECTED="$RUN/protected_seed820231_step100"
EVAL17="$BASE/data/arc15_hard20_arc2_holdout30_aug17_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another seed-fusion control launcher owns the lock"; exit 0; }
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
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

# Protect the selected seed before the dose selector can unlink its original
# path. A hard link on the same NFS filesystem occupies no duplicate blocks.
if ! test -e "$PROTECTED"; then
  echo "$ORIGINAL_SHA  $ORIGINAL" | sha256sum -c -
  ln "$ORIGINAL" "$PROTECTED"
fi
echo "$ORIGINAL_SHA  $PROTECTED" | sha256sum -c -
test "$(stat -c %d "$ORIGINAL")" = "$(stat -c %d "$PROTECTED")"

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_dispo_seed_fusion_compute_control.sh
  "$PY" -m py_compile evaluate_checkpoint.py \
    scripts/fuse_candidate_diagnostics.py scripts/compare_arc_candidate_ranks.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_dispo_seed_fusion_compute_control_launcher.py \
    tests/test_compare_arc_candidate_ranks.py
  "$PY" - "$EVAL17/eval_suite_manifest.json" <<'PY_DATA'
import json,sys
x=json.load(open(sys.argv[1]))
assert x["num_aug"]==17 and x["seed"]==20260810
assert x["task_groups"]=={
 "arc15_hard20":{"tasks":20,"support_pairs":80,"query_outputs":20},
 "arc2_holdout30":{"tasks":30,"support_pairs":94,"query_outputs":50},
}
PY_DATA
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for DiSPO dose terminal"
  sleep 60
done
echo "$ORIGINAL_SHA  $PROTECTED" | sha256sum -c -
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

OUT="$RUN/single_seed820231_airv17"
METRICS="$OUT/step_100/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$PROTECTED" --output-dir "$OUT" \
    --step 100 global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL17]" "data_paths_test=[$EVAL17]" eval_seed=20260810 \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8,17]' \
    +evaluators.0.save_view_diagnostics=true
fi

A="$COEFFICIENT/evals/c0125/airv8/step_100/evaluators/ARC/candidate_diagnostics.json"
B="$REPLICATION/eval_airv8/step_100/evaluators/ARC/candidate_diagnostics.json"
FUSION="$RUN/two_seed_airv8_equal_vote_fusion.json"
"$PY" scripts/fuse_candidate_diagnostics.py \
  --input seed820231="$A" --input seed820232="$B" \
  --pass-k 1 --pass-k 2 --pass-k 5 --pass-k 8 --pass-k 17 \
  --output "$FUSION" >/dev/null
ENRICHED="$RUN/two_seed_airv8_equal_vote_fusion_enriched.json"
"$PY" - "$A" "$FUSION" "$ENRICHED" <<'PY_ENRICH'
import json,sys
ref=json.load(open(sys.argv[1])); x=json.load(open(sys.argv[2]))
groups={(q["task_name"],q["query_index"]):q["task_group"] for q in ref["queries"]}
x["pass_Ks"]=[1,2,5,8,17]
for q in x["queries"]: q["task_group"]=groups[(q["task_name"],q["query_index"])]
open(sys.argv[3],"w").write(json.dumps(x,indent=2,sort_keys=True)+"\n")
PY_ENRICH
"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$OUT/step_100/evaluators/ARC/candidate_diagnostics.json" \
  --treatment "$ENRICHED" --output "$RUN/single_airv17_vs_two_seed_fusion_paired_rank.json" \
  --paired-samples 100000 --seed 820250 >/dev/null

"$PY" - "$METRICS" "$FUSION" "$RUN/summary.json" <<'PY_SUMMARY'
import json,math,sys
from collections import Counter
from pathlib import Path
m=json.load(open(sys.argv[1])); f=json.load(open(sys.argv[2])); out=Path(sys.argv[3])
metrics=m["metrics"]
for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
 for k in (1,2,5,8,17): assert math.isfinite(float(metrics[f"{group}/pass@{k}"]))
q=json.load(open(Path(sys.argv[1]).parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
vote_totals=[sum(int(c["vote_count"]) for c in row["ranked_candidates"]) for row in q]
assert set(vote_totals)=={18} and sum(vote_totals)==1260
payload={"status":"complete","ranking_uses_labels":False,"evaluation_uses_labels":True,
 "compute_contract":{"queries":70,"views_per_query":18,"total_forward_views":1260,
  "single_policy":"identity plus 17 augmentations",
  "fusion":"two policies, each identity plus 8 augmentations"},
 "single_seed820231_airv17":{f"pass@{k}":float(metrics[f"ARC/pass@{k}"]) for k in (1,2,5,8,17)},
 "two_seed_airv8_fusion":{k:float(v) for k,v in f["pass_scores"].items()},
 "single_metrics":sys.argv[1],"fusion_diagnostics":sys.argv[2],
 "paired_rank":str(out.parent/"single_airv17_vs_two_seed_fusion_paired_rank.json")}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_SUMMARY

echo "$ORIGINAL_SHA  $PROTECTED" | sha256sum -c -
rm -f "$PROTECTED"
rm -f "$RUN/BLOCKED"
touch "$RUN/DISPO_SEED_FUSION_COMPUTE_CONTROL_COMPLETE" \
  "$RUN/DISPO_SEED_FUSION_COMPUTE_CONTROL_TERMINAL"
echo "[$(date -Is)] DiSPO seed-fusion exact-compute control complete"
