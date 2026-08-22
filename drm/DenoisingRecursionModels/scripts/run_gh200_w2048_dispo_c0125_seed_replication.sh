#!/usr/bin/env bash
set -Eeuo pipefail

# Independent training/rollout-seed replication of the exposure-normalized
# DiSPO coefficient selected on reduced dev50. The AIRV seed is held fixed so
# the causal variable is RL stochasticity, not inference sampling.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
GLOBAL="${DRM_GLOBAL_RUN:-$BASE/runs/drm_w2048_short_horizon_global_action_normalization_20260812}"
SHORT="${DRM_SHORT_RUN:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_short_horizon_dispo_c0125_seed_replication_20260812}"
WAIT_MARKER="$GLOBAL/GLOBAL_ACTION_NORMALIZATION_TERMINAL"
SOURCE_JSON="$SHORT/source.json"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_STEPS=100
RL_SEED=820232
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another c0125 replication launcher owns the lock"; exit 0; }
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
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE" || ! test -s "$RUN/implementation_sha256.json"; then
  bash -n scripts/run_gh200_w2048_dispo_c0125_seed_replication.sh
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py \
    scripts/validate_short_horizon_ttt_source.py \
    scripts/audit_rl_training_activity.py scripts/audit_ttt_eval_lineage.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_dispo_c0125_seed_replication_launcher.py \
    tests/test_train_drm_rl.py -k 'fixed_state or exact_augmented'
  "$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_HASHES'
import hashlib,json,sys
from pathlib import Path
root,out=map(Path,sys.argv[1:])
names=("train_drm_rl.py","models/drm_rl.py","pretrain.py","puzzle_dataset.py",
       "models/losses.py","models/recursive_reasoning/rm.py","diffusion/schedulers.py",
       "evaluate_checkpoint.py",
       "configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval.yaml",
       "scripts/run_gh200_w2048_dispo_c0125_seed_replication.sh",
       "scripts/validate_short_horizon_ttt_source.py",
       "scripts/audit_rl_training_activity.py","scripts/audit_ttt_eval_lineage.py")
out.write_text(json.dumps({"status":"pass","sha256":{
 name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names
}},indent=2,sort_keys=True)+"\n")
PY_HASHES
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for global-action normalization terminal"
  sleep 60
done

"$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_RECHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.load(open(sys.argv[2]))
for name,expected in manifest["sha256"].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, f"post-wait implementation drift: {name}"
PY_RECHECK
"$PY" scripts/validate_short_horizon_ttt_source.py "$SOURCE_JSON" \
  --minimum-examples 24000 --maximum-examples 27000
SOURCE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$SOURCE_JSON")"
SOURCE_SHA="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$SOURCE_JSON")"
SOURCE_CONFIG="$(dirname "$SOURCE")/all_config.yaml"
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
test -s "$GLOBAL/summary.json"

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

common_args=(
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE"
  --data-path "$DATA" --steps "$RL_STEPS" --policy-epochs 1
  --reinforce-token-normalization boundary_mean
  --reinforce-action-score exact_augmented
  --exact-augmented-action-scale 0.0011111111111111111
  --fixed-state-branches 2 --fixed-state-late-power 4
  --fixed-state-step-coef 0.125
  --gradient-boundary-selection uniform --gradient-boundaries 4
  --prompt-batch-size 8 --group-size 4 --augmentation-views 2
  --augmentation-view-mode full --local-advantage-coef 1
  --generalization-advantage-coef 1 --generalization-minimum-weight 0.5
  --generalization-consistency-weight 0.25 --exact-reward-mode decoded
  --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25
  --position-coef 1 --entropy-coef 0 --token-temperature 0.9
  --position-temperature 0.5 --checkpoint-interval "$RL_STEPS"
  --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" --disable-compile
)

SMOKE="$RUN/cuda_smoke"
if ! test -f "$RUN/CUDA_SMOKE_COMPLETE"; then
  test ! -e "$SMOKE/rl_run.json" || { echo "refusing incomplete CUDA smoke" >&2; exit 1; }
  smoke_args=("${common_args[@]}")
  for i in "${!smoke_args[@]}"; do
    test "${smoke_args[$i]}" != "$RL_STEPS" || smoke_args[i]=1
  done
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
    "${smoke_args[@]}" --output-dir "$SMOKE" \
    --run-name dispo_c0125_seed_replication_smoke --wandb-mode disabled
  "$PY" - "$SMOKE/rl_run.json" "$SMOKE/training_metrics.jsonl" <<'PY_SMOKE'
import json,math,sys
m=json.load(open(sys.argv[1])); rows=[json.loads(x) for x in open(sys.argv[2]) if x.strip()]
assert m["fixed_state_step_coef"]==0.125 and m["seed"]==820232
assert m["reinforce_action_score"]=="exact_augmented" and len(rows)==1
assert float(rows[0]["rl/exact_augmented_behavior_delta_abs"])<=1e-3
assert math.isfinite(float(rows[0]["train/grad_norm"]))
PY_SMOKE
  rm -f "$SMOKE/step_1" "$SMOKE"/training_state_step_*.pt
  touch "$RUN/CUDA_SMOKE_COMPLETE"
fi

ARM="$RUN/arms/c0125_seed820232"
CHECKPOINT="$ARM/step_100"
if ! test -s "$CHECKPOINT"; then
  test ! -e "$ARM/rl_run.json" || { echo "refusing incomplete replication arm" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py "${common_args[@]}" --output-dir "$ARM" \
    --run-name w2048_dispo_c0125_seed820232 \
    --wandb-project ARC-2026-DRM-RL --wandb-mode online
fi

"$PY" scripts/audit_rl_training_activity.py \
  --source "$SOURCE" --checkpoint "$CHECKPOINT" --metadata "$ARM/rl_run.json" \
  --metrics "$ARM/training_metrics.jsonl" --objective reinforce \
  --expected-checkpoint-step 100 --expected-total-steps 100 \
  --expected-optimizer-updates 100 --output "$ARM/activity_audit.json" >/dev/null
"$PY" scripts/audit_ttt_eval_lineage.py \
  --training-artifact "$ARM/rl_run.json" --eval-data-root "$EVAL8" \
  --output "$ARM/cohort_lineage_audit.json" >/dev/null
"$PY" - "$ARM/training_metrics.jsonl" "$ARM/training_health.json" <<'PY_AUDIT'
import json,math,sys
from pathlib import Path
rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
assert len(rows)==100 and [r["step"] for r in rows]==list(range(1,101))
d=[float(r["rl/exact_augmented_behavior_delta_abs"]) for r in rows]
assert all(math.isfinite(v) for v in d) and max(d)<=1e-3
g=sorted(float(r["train/grad_norm"]) for r in rows)
payload={"status":"pass","steps":100,"rl_seed":820232,
 "fixed_state_step_coef":0.125,"maximum_behavior_replay_delta_abs":max(d),
 "mean_grad_norm":sum(g)/100,"median_grad_norm":(g[49]+g[50])/2,
 "p90_grad_norm":g[89],"fraction_above_max_grad_norm":sum(v>1 for v in g)/100,
 "max_grad_norm":1.0,
 "mean_fixed_state_active":sum(float(r["rl/fixed_state_active"]) for r in rows)/100}
Path(sys.argv[2]).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_AUDIT

OUT="$RUN/eval_airv8"
METRICS="$OUT/step_100/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$CHECKPOINT" --output-dir "$OUT" \
    --step 100 global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed="$EVAL_SEED" \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
fi

"$PY" - "$GLOBAL/summary.json" "$RUN" <<'PY_RESULT'
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
parent=json.load(open(sys.argv[1])); root=Path(sys.argv[2]); rows=list(parent["rows"])
p=root/"eval_airv8/step_100/metrics.json"; x=json.load(open(p)); m=x["metrics"]
ck=root/"arms/c0125_seed820232/step_100"
assert x["checkpoint"]==str(ck) and x["step"]==100
for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
    for k in (1,2,5,8): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
sha=hashlib.sha256(ck.read_bytes()).hexdigest()
rows.append({"tag":"exact_augmented_dispo_c0125_seed820232","rl_seed":820232,
 "fixed_state_step_coef":0.125,"checkpoint":str(ck),"checkpoint_sha256":sha,
 "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
 "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
 "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
 "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
 "oracle_queries":sum(r.get("correct_rank") is not None for r in q),
 "training_health":json.load(open(root/"arms/c0125_seed820232/training_health.json"))})
def key(r):
    base=(r["combined"]["pass@2"],r["combined"]["pass@8"],r["cell_accuracy"],r["combined"]["pass@1"])
    if r["tag"]=="ttt_source": stability=(1.0,0.0,0.0)
    elif "training_health" in r:
        h=r["training_health"]; stability=(0.0,-h["fraction_above_max_grad_norm"],-h["mean_grad_norm"])
    else: stability=(0.0,float("-inf"),float("-inf"))
    return (*base,*stability)
winner=max(rows,key=key)
payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "selection_uses_query_labels":True,
 "selection":"combined p2, p8, cell, p1; exact tie: source, then lower clipping and mean gradient",
 "rows":rows,"winner":winner}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
deleted=[]
for row in rows:
    if row["tag"] in {"ttt_source",winner["tag"]}: continue
    stale=Path(row["checkpoint"])
    if not stale.is_file(): continue
    observed=hashlib.sha256(stale.read_bytes()).hexdigest()
    assert observed==row["checkpoint_sha256"], f"refusing cleanup after hash drift: {stale}"
    deleted.append({"tag":row["tag"],"path":str(stale),"sha256":observed,"bytes":stale.stat().st_size})
for row in deleted: Path(row["path"]).unlink()
(root/"checkpoint_cleanup.json").write_text(json.dumps({"status":"complete","winner":winner,
 "protected_source":next(r for r in rows if r["tag"]=="ttt_source"),"deleted":deleted,
 "reclaimed_bytes":sum(r["bytes"] for r in deleted)},indent=2,sort_keys=True)+"\n")
PY_RESULT

find "$RUN" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/DISPO_C0125_SEED_REPLICATION_COMPLETE" "$RUN/DISPO_C0125_SEED_REPLICATION_TERMINAL"
echo "[$(date -Is)] DiSPO c0125 independent-seed replication complete"
