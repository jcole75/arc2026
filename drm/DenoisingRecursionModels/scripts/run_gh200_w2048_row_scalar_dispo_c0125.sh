#!/usr/bin/env bash
set -Eeuo pipefail

# One-arm interaction test: add calibrated DiSPO fixed-state credit to the
# selected row-aligned scalar policy, with the same source, seed, views, and
# terminal objective as its durable control. Reduced dev50 and AIRV-8 only.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
WAIT_RUN="${DRM_WAIT_RUN:-$BASE/runs/drm_w2048_reduced_row_exact_c0125_followup_20260812}"
CONTROL_RUN="${DRM_CONTROL_RUN:-$BASE/runs/drm_w2048_reduced_row_exact_factorial_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_row_scalar_dispo_c0125_20260812}"
SHORT="$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812"
SOURCE="$SHORT/checkpoints/step_400_raw"
SOURCE_CONFIG="$SHORT/checkpoints/all_config.yaml"
SOURCE_SHA=2864968f9807dbaaea28e550ba31fc2953abe3c37a0c4541715af21cd39da30e
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
ARM=row_aligned_scalar_dispo0125
RL_SEED=820234

mkdir -p "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another row-scalar DiSPO interaction owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  touch "$RUN/ROW_SCALAR_DISPO_C0125_TERMINAL"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_row_scalar_dispo_c0125.sh
  "$PY" -m py_compile train_drm_rl.py evaluate_checkpoint.py \
    scripts/audit_rl_training_activity.py scripts/audit_ttt_eval_lineage.py \
    scripts/compare_arc_candidate_ranks.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_row_scalar_dispo_c0125_launcher.py \
    tests/test_train_drm_rl.py tests/test_train_drm_rl_views.py tests/test_drm_rl.py \
    -k 'fixed_state or row_aligned'
  "$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_HASHES'
import hashlib,json,sys
from pathlib import Path
root,out=map(Path,sys.argv[1:])
names=("train_drm_rl.py","models/drm_rl.py","evaluate_checkpoint.py",
 "puzzle_dataset.py","models/losses.py","models/recursive_reasoning/rm.py",
 "configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval.yaml",
 "scripts/run_gh200_w2048_row_scalar_dispo_c0125.sh",
 "scripts/audit_rl_training_activity.py","scripts/audit_ttt_eval_lineage.py",
 "scripts/compare_arc_candidate_ranks.py")
out.write_text(json.dumps({"status":"pass","sha256":{
 n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names
}},indent=2,sort_keys=True)+"\n")
PY_HASHES
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

test -f "$WAIT_RUN/ROW_EXACT_C0125_FOLLOWUP_COMPLETE"
test -f "$CONTROL_RUN/REDUCED_ROW_EXACT_FACTORIAL_COMPLETE"
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
"$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_RECHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.load(open(sys.argv[2]))
for name,expected in manifest["sha256"].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, name
PY_RECHECK
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

common_args=(
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE"
  --data-path "$DATA" --policy-epochs 1
  --prompt-batch-size 8 --group-size 4 --augmentation-views 2
  --augmentation-view-mode row_aligned --view-credit-mode generalized
  --local-advantage-coef 1 --generalization-advantage-coef 0
  --row-exact-coef 0 --fixed-state-step-coef 0.125
  --fixed-state-branches 2 --fixed-state-late-power 4
  --exact-reward-mode decoded --optimizer adamw --learning-rate 1e-6
  --sft-coef 0.25 --position-coef 1 --entropy-coef 0
  --token-temperature 0.9 --position-temperature 0.5
  --gradient-boundaries 4 --checkpoint-keep 1 --max-grad-norm 1
  --seed "$RL_SEED" --disable-compile
)

SMOKE="$RUN/cuda_smoke"
if ! test -f "$RUN/CUDA_SMOKE_COMPLETE"; then
  rm -rf "$SMOKE"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py "${common_args[@]}" \
      --steps 4 --checkpoint-interval 4 \
      --output-dir "$SMOKE" --run-name row_scalar_dispo_cuda_smoke \
      --wandb-mode disabled
  "$PY" - "$SMOKE/training_metrics.jsonl" <<'PY_SMOKE'
import json,math,sys
rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
assert len(rows)==4 and [r["step"] for r in rows]==[1,2,3,4]
assert max(float(r["rl/fixed_state_active_fraction"]) for r in rows)>0
assert all(math.isfinite(float(r["rl/fixed_state_policy_loss"])) for r in rows)
assert max(float(r["rl/fixed_state_log_ratio_abs_max"]) for r in rows)<=1e-3
PY_SMOKE
  rm -f "$SMOKE/step_4" "$SMOKE"/training_state_step_*.pt
  touch "$RUN/CUDA_SMOKE_COMPLETE"
fi

OUT="$RUN/arm/$ARM"
if ! test -s "$OUT/step_100"; then
  test ! -e "$OUT/rl_run.json" || { echo "refusing incomplete interaction arm" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py "${common_args[@]}" \
      --steps 100 --checkpoint-interval 100 --output-dir "$OUT" \
      --run-name "w2048_${ARM}_seed${RL_SEED}" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
fi
"$PY" scripts/audit_rl_training_activity.py \
  --source "$SOURCE" --checkpoint "$OUT/step_100" \
  --metadata "$OUT/rl_run.json" --metrics "$OUT/training_metrics.jsonl" \
  --objective reinforce --expected-checkpoint-step 100 \
  --expected-total-steps 100 --expected-optimizer-updates 100 \
  --output "$OUT/activity_audit.json" >/dev/null
"$PY" scripts/audit_ttt_eval_lineage.py \
  --training-artifact "$OUT/rl_run.json" --eval-data-root "$EVAL8" \
  --output "$OUT/cohort_lineage_audit.json" >/dev/null
"$PY" - "$OUT/training_metrics.jsonl" "$OUT/fixed_state_activity.json" <<'PY_ACTIVITY'
import json,math,statistics,sys
from pathlib import Path
rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
assert len(rows)==100 and [r["step"] for r in rows]==list(range(1,101))
active=[float(r["rl/fixed_state_active_fraction"]) for r in rows]
ratio=[float(r["rl/fixed_state_log_ratio_abs_max"]) for r in rows]
grad=[float(r["train/grad_norm"]) for r in rows]
assert statistics.mean(active)>=0.10 and max(ratio)<=1e-3
assert all(math.isfinite(x) for x in active+ratio+grad)
payload={"status":"pass","updates":100,"mean_active_fraction":statistics.mean(active),
 "max_log_ratio_abs_error":max(ratio),"mean_preclip_grad_norm":statistics.mean(grad)}
Path(sys.argv[2]).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_ACTIVITY

EVAL_OUT="$RUN/eval/$ARM/airv8"
METRICS="$EVAL_OUT/step_100/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$OUT/step_100" \
    --output-dir "$EVAL_OUT" --step 100 global_batch_size=192 \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed=20260810 \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' \
    +evaluators.0.save_view_diagnostics=true
fi

CONTROL_DIAG="$CONTROL_RUN/evals/row_aligned_scalar/airv8/step_100/evaluators/ARC/candidate_diagnostics.json"
TREAT_DIAG="$EVAL_OUT/step_100/evaluators/ARC/candidate_diagnostics.json"
"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$CONTROL_DIAG" --treatment "$TREAT_DIAG" \
  --output "$RUN/scalar_vs_scalar_dispo0125_paired_rank.json" \
  --paired-samples 100000 --seed 820254 >/dev/null

"$PY" - "$RUN" "$CONTROL_RUN" <<'PY_SUMMARY'
import hashlib,json,math,sys
from pathlib import Path
run,control=map(Path,sys.argv[1:])
c=json.load(open(control/"summary.json"))["winner"]
assert c["arm"]=="row_aligned_scalar" and float(c["row_exact_coef"])==0.0
p=run/"eval/row_aligned_scalar_dispo0125/airv8/step_100/metrics.json"
m=json.load(open(p))["metrics"]
q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==70
t={"arm":"row_aligned_scalar_dispo0125","row_exact_coef":0.0,
 "fixed_state_step_coef":0.125,
 "checkpoint":str(run/"arm/row_aligned_scalar_dispo0125/step_100"),
 "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
 "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
 "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
 "cell_accuracy":float(m["all"]["accuracy"]),
 "shape_accuracy":float(m["all"]["shape_accuracy"]),
 "oracle_queries":sum(x.get("correct_rank") is not None for x in q)}
for value in (*t["combined"].values(),t["cell_accuracy"],t["shape_accuracy"]):
    assert math.isfinite(value)
ck=Path(t["checkpoint"]); t["checkpoint_sha256"]=hashlib.sha256(ck.read_bytes()).hexdigest()
key=lambda x:(x["combined"]["pass@2"],x["combined"]["pass@8"],x["cell_accuracy"],x["combined"]["pass@1"])
winner=max((c,t),key=key)
payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "controlled_change":"fixed_state_step_coef 0.0 to 0.125 on row scalar",
 "selection":"combined p2, p8, cell, p1","selection_uses_query_labels":True,
 "control":c,"treatment":t,"winner":winner,
 "paired_rank":str(run/"scalar_vs_scalar_dispo0125_paired_rank.json")}
(run/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
if winner["arm"]!=t["arm"]:
    cleanup={"status":"complete","retained_external_control":c,
      "deleted":{"path":str(ck),"sha256":t["checkpoint_sha256"],"bytes":ck.stat().st_size}}
    (run/"checkpoint_cleanup.json").write_text(json.dumps(cleanup,indent=2,sort_keys=True)+"\n")
    ck.unlink()
PY_SUMMARY

find "$RUN" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/ROW_SCALAR_DISPO_C0125_COMPLETE" "$RUN/ROW_SCALAR_DISPO_C0125_TERMINAL"
echo "[$(date -Is)] row-scalar plus DiSPO c0.125 interaction complete"
