#!/usr/bin/env bash
set -Eeuo pipefail

# Reduced-dev50 factorial for the user's color-augmented row-group proposal.
# Both arms use the same row-preserving color/left-right views and seed; the
# only treatment change is adding exact-row policy credit at coefficient 0.5.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="${DRM_UPSTREAM_RUN:-$BASE/runs/drm_w2048_dispo_coverage_source_control_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_reduced_row_exact_factorial_20260812}"
WAIT_MARKER="$UPSTREAM/DISPO_COVERAGE_SOURCE_CONTROL_TERMINAL"
WAIT_SUCCESS="$UPSTREAM/DISPO_COVERAGE_SOURCE_CONTROL_COMPLETE"
SHORT="$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812"
SOURCE="$SHORT/checkpoints/step_400_raw"
SOURCE_SHA=2864968f9807dbaaea28e550ba31fc2953abe3c37a0c4541715af21cd39da30e
SOURCE_CONFIG="$SHORT/checkpoints/all_config.yaml"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_SEED=820234
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another reduced row-exact factorial owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  touch "$RUN/REDUCED_ROW_EXACT_FACTORIAL_TERMINAL"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_reduced_row_exact_factorial.sh
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py evaluate_checkpoint.py \
    scripts/audit_rl_training_activity.py scripts/audit_ttt_eval_lineage.py \
    scripts/compare_arc_candidate_ranks.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_reduced_row_exact_factorial_launcher.py \
    tests/test_train_drm_rl.py tests/test_train_drm_rl_views.py tests/test_drm_rl.py \
    -k 'row_exact or row_aligned'
  "$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_HASHES'
import hashlib,json,sys
from pathlib import Path
root,out=map(Path,sys.argv[1:])
names=("train_drm_rl.py","models/drm_rl.py","evaluate_checkpoint.py",
 "puzzle_dataset.py","models/losses.py","models/recursive_reasoning/rm.py",
 "configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval.yaml",
 "scripts/run_gh200_w2048_reduced_row_exact_factorial.sh",
 "scripts/audit_rl_training_activity.py","scripts/audit_ttt_eval_lineage.py",
 "scripts/compare_arc_candidate_ranks.py")
out.write_text(json.dumps({"status":"pass","sha256":{
 n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names
}},indent=2,sort_keys=True)+"\n")
PY_HASHES
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for coverage-source control terminal"
  sleep 60
done
test -f "$WAIT_SUCCESS" || { echo "coverage-source control did not complete" >&2; exit 1; }
"$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_RECHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.load(open(sys.argv[2]))
for name,expected in manifest["sha256"].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, name
PY_RECHECK
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

train_arm() {
  local arm="$1" row_coef="$2" out="$RUN/arms/$1"
  if test -s "$out/step_100"; then return; fi
  test ! -e "$out/rl_run.json" || { echo "refusing incomplete arm=$arm" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$DATA" --steps 100 --policy-epochs 1 \
      --prompt-batch-size 8 --group-size 4 --augmentation-views 2 \
      --augmentation-view-mode row_aligned --view-credit-mode generalized \
      --local-advantage-coef 1 --generalization-advantage-coef 0 \
      --row-exact-coef "$row_coef" --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval 100 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$RL_SEED" --disable-compile --output-dir "$out" \
      --run-name "w2048_reduced_${arm}_seed${RL_SEED}" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$out/step_100" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective reinforce --expected-checkpoint-step 100 \
    --expected-total-steps 100 --expected-optimizer-updates 100 \
    --output "$out/activity_audit.json" >/dev/null
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$out/rl_run.json" --eval-data-root "$EVAL8" \
    --output "$out/cohort_lineage_audit.json" >/dev/null
}

train_arm row_aligned_scalar 0.0
train_arm row_aligned_exact05 0.5

for arm in row_aligned_scalar row_aligned_exact05; do
  OUT="$RUN/evals/$arm/airv8"
  METRICS="$OUT/step_100/metrics.json"
  if ! test -s "$METRICS"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$RUN/arms/$arm/step_100" \
      --output-dir "$OUT" --step 100 global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed=20260810 \
      arch.diffusion_inference_confidence_masking=false \
      'evaluators.0.pass_Ks=[1,2,5,8]' \
      +evaluators.0.save_view_diagnostics=true
  fi
done

SCALAR_DIAG="$RUN/evals/row_aligned_scalar/airv8/step_100/evaluators/ARC/candidate_diagnostics.json"
EXACT_DIAG="$RUN/evals/row_aligned_exact05/airv8/step_100/evaluators/ARC/candidate_diagnostics.json"
"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$SCALAR_DIAG" --treatment "$EXACT_DIAG" \
  --output "$RUN/row_scalar_vs_exact_paired_rank.json" \
  --paired-samples 100000 --seed 820252 >/dev/null

"$PY" - "$RUN" <<'PY_SUMMARY'
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for arm,row_coef in (("row_aligned_scalar",0.0),("row_aligned_exact05",0.5)):
 p=root/f"evals/{arm}/airv8/step_100/metrics.json"; x=json.load(open(p)); m=x["metrics"]
 q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
 assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
 for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
  for k in (1,2,5,8): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
 ck=root/f"arms/{arm}/step_100"
 rows.append({"arm":arm,"row_exact_coef":row_coef,"checkpoint":str(ck),
  "checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),
  "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
  "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
  "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
  "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
  "oracle_queries":sum(r.get("correct_rank") is not None for r in q)})
def key(r): return (r["combined"]["pass@2"],r["combined"]["pass@8"],r["cell_accuracy"],r["combined"]["pass@1"])
winner=max(rows,key=key)
payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "protocol":"same-seed row-aligned color and horizontal-reflection factorial",
 "controlled_change":"row_exact_coef 0.0 to 0.5","selection_uses_query_labels":True,
 "selection":"combined p2, p8, cell, p1","rows":rows,"winner":winner,
 "paired_rank":str(root/"row_scalar_vs_exact_paired_rank.json")}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
loser=next(r for r in rows if r["arm"]!=winner["arm"]); lp=Path(loser["checkpoint"])
cleanup={"status":"complete","retained":winner,"deleted":{"path":str(lp),
 "sha256":loser["checkpoint_sha256"],"bytes":lp.stat().st_size}}
(root/"checkpoint_cleanup.json").write_text(json.dumps(cleanup,indent=2,sort_keys=True)+"\n")
lp.unlink()
PY_SUMMARY

find "$RUN" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/REDUCED_ROW_EXACT_FACTORIAL_COMPLETE" \
  "$RUN/REDUCED_ROW_EXACT_FACTORIAL_TERMINAL"
echo "[$(date -Is)] reduced row-exact factorial complete"
