#!/usr/bin/env bash
set -Eeuo pipefail

# One-variable DiPO-inspired normalization ablation. Wait for the complete
# exact/DiSPO program, then compare global committed-token normalization with
# its already-evaluated boundary-mean control from the identical source.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PARENT="${DRM_PARENT_RUN:-$BASE/runs/drm_w2048_short_horizon_exact_dispo_replication_20260812}"
COEF_RUN="${DRM_COEF_RUN:-$BASE/runs/drm_w2048_short_horizon_dispo_coef_sweep_20260812}"
SHORT="${DRM_SHORT_RUN:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_short_horizon_global_action_normalization_20260812}"
WAIT_MARKER="$COEF_RUN/DISPO_COEF_SWEEP_TERMINAL"
SOURCE_JSON="$SHORT/source.json"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_STEPS=100
RL_SEED=820231
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another global-action launcher owns the lock"; exit 0; }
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

if ! test -f "$RUN/PREFLIGHT_COMPLETE" || \
  ! test -s "$RUN/implementation_sha256.json"; then
  bash -n scripts/run_gh200_w2048_global_action_normalization.sh
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py \
    scripts/validate_short_horizon_ttt_source.py \
    scripts/audit_rl_training_activity.py scripts/audit_ttt_eval_lineage.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_global_action_normalization_launcher.py \
    tests/test_train_drm_rl.py \
    -k 'global_token_action or global_action_normalization'
  "$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_HASHES'
import hashlib,json,sys
from pathlib import Path
root,out=map(Path,sys.argv[1:])
names=("train_drm_rl.py","models/drm_rl.py","pretrain.py","puzzle_dataset.py",
       "models/losses.py","models/recursive_reasoning/rm.py","diffusion/schedulers.py",
       "evaluate_checkpoint.py",
       "configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval.yaml",
       "scripts/run_gh200_w2048_global_action_normalization.sh",
       "scripts/validate_short_horizon_ttt_source.py",
       "scripts/audit_rl_training_activity.py","scripts/audit_ttt_eval_lineage.py")
rows={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
out.write_text(json.dumps({"status":"pass","sha256":rows},indent=2,sort_keys=True)+"\n")
PY_HASHES
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for exact/DiSPO program terminal"
  sleep 60
done

# The waiter can remain idle for hours. Refuse to run if any implementation
# file changed after the tested preflight.
"$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_RECHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.load(open(sys.argv[2]))
assert manifest["status"]=="pass"
for name,expected in manifest["sha256"].items():
    observed=hashlib.sha256((root/name).read_bytes()).hexdigest()
    assert observed==expected, f"post-wait implementation drift: {name}"
PY_RECHECK

"$PY" scripts/validate_short_horizon_ttt_source.py "$SOURCE_JSON" \
  --minimum-examples 24000 --maximum-examples 27000
SOURCE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$SOURCE_JSON")"
SOURCE_SHA="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$SOURCE_JSON")"
SOURCE_CONFIG="$(dirname "$SOURCE")/all_config.yaml"
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
test -s "$PARENT/replication_summary.json"

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

common_args=(
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE"
  --data-path "$DATA" --steps "$RL_STEPS" --policy-epochs 1
  --reinforce-token-normalization global_action_mean
  --reinforce-action-score normalized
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
    --run-name global_action_cuda_smoke --wandb-mode disabled
  "$PY" - "$SMOKE/rl_run.json" "$SMOKE/training_metrics.jsonl" <<'PY_SMOKE'
import json,math,sys
m=json.load(open(sys.argv[1])); rows=[json.loads(x) for x in open(sys.argv[2]) if x.strip()]
assert m["reinforce_token_normalization"]=="global_action_mean"
assert m["reinforce_action_score"]=="normalized" and m["policy_epochs"]==1
assert len(rows)==1 and rows[0]["rl/global_action_token_normalization"]==1
assert float(rows[0]["rl/selected_token_action_count"])>0
assert math.isfinite(float(rows[0]["train/grad_norm"]))
PY_SMOKE
  rm -f "$SMOKE/step_1" "$SMOKE"/training_state_step_*.pt
  touch "$RUN/CUDA_SMOKE_COMPLETE"
fi

ARM="$RUN/arms/global_action_mean"
CHECKPOINT="$ARM/step_$RL_STEPS"
if ! test -s "$CHECKPOINT"; then
  test ! -e "$ARM/rl_run.json" || { echo "refusing incomplete global-action arm" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py "${common_args[@]}" --output-dir "$ARM" \
    --run-name "w2048_global_action_mean_seed${RL_SEED}" \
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
"$PY" - "$ARM/rl_run.json" "$ARM/training_metrics.jsonl" "$ARM/normalization_audit.json" <<'PY_AUDIT'
import json,math,sys
from pathlib import Path
m=json.load(open(sys.argv[1])); rows=[json.loads(x) for x in open(sys.argv[2]) if x.strip()]
assert m["reinforce_token_normalization"]=="global_action_mean"
assert m["reinforce_action_score"]=="normalized" and m["policy_epochs"]==1
assert len(rows)==100 and [r["step"] for r in rows]==list(range(1,101))
assert all(float(r["rl/global_action_token_normalization"])==1 for r in rows)
counts=[float(r["rl/selected_token_action_count"]) for r in rows]
assert all(math.isfinite(x) and x>0 for x in counts)
g=sorted(float(r["train/grad_norm"]) for r in rows)
payload={"status":"pass","steps":100,"normalization":"global_action_mean",
 "mean_selected_token_action_count":sum(counts)/100,
 "mean_grad_norm":sum(g)/100,"median_grad_norm":(g[49]+g[50])/2,
 "p90_grad_norm":g[89],
 "fraction_above_max_grad_norm":sum(v>1.0 for v in g)/100,
 "max_grad_norm":1.0}
Path(sys.argv[3]).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_AUDIT

OUT="$RUN/evals/global_action_mean/airv8"
METRICS="$OUT/step_$RL_STEPS/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$CHECKPOINT" --output-dir "$OUT" \
    --step "$RL_STEPS" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed="$EVAL_SEED" \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
fi

"$PY" - "$PARENT/replication_summary.json" "$COEF_RUN" "$RUN" <<'PY_RESULT'
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
parent=json.load(open(sys.argv[1])); coef_root=Path(sys.argv[2]); root=Path(sys.argv[3])
if (coef_root/"summary.json").is_file():
    rows=list(json.load(open(coef_root/"summary.json"))["rows"])
else:
    rows=list(parent["rows"])
p=root/"evals/global_action_mean/airv8/step_100/metrics.json"; x=json.load(open(p)); m=x["metrics"]
ck=root/"arms/global_action_mean/step_100"
assert x["checkpoint"]==str(ck) and x["step"]==100
for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
    for k in (1,2,5,8): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
sha=hashlib.sha256(ck.read_bytes()).hexdigest()
rows.append({"tag":"global_action_mean","checkpoint":str(ck),"checkpoint_sha256":sha,
 "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
 "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
 "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
 "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
 "oracle_queries":sum(r.get("correct_rank") is not None for r in q),
 "training_health":json.load(open(root/"arms/global_action_mean/normalization_audit.json"))})
def key(r):
    base=(r["combined"]["pass@2"],r["combined"]["pass@8"],r["cell_accuracy"],r["combined"]["pass@1"])
    if r["tag"]=="ttt_source": stability=(1.0,0.0,0.0)
    elif "training_health" in r:
        h=r["training_health"]
        stability=(0.0,-h["fraction_above_max_grad_norm"],-h["mean_grad_norm"])
    else: stability=(0.0,float("-inf"),float("-inf"))
    return (*base,*stability)
winner=max(rows,key=key); global_row=rows[-1]
payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "selection_uses_query_labels":True,
 "selection":"combined p2, p8, cell, p1; exact tie: source, then lower clipping and mean gradient",
 "rows":rows,"winner":winner,"global_action_beats_boundary_mean":key(global_row)>key(next(r for r in rows if r["tag"]=="normalized"))}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
deleted=[]
for row in rows:
    if row["tag"] in {"ttt_source",winner["tag"]}:
        continue
    stale=Path(row["checkpoint"])
    if not stale.is_file():
        continue
    observed=hashlib.sha256(stale.read_bytes()).hexdigest()
    assert observed==row["checkpoint_sha256"], f"refusing cleanup after hash drift: {stale}"
    deleted.append({"tag":row["tag"],"path":str(stale),"sha256":observed,
                    "bytes":stale.stat().st_size})
for row in deleted:
    Path(row["path"]).unlink()
(root/"checkpoint_cleanup.json").write_text(json.dumps({"status":"complete","winner":winner,
 "protected_source":next(r for r in rows if r["tag"]=="ttt_source"),
 "deleted":deleted,"reclaimed_bytes":sum(r["bytes"] for r in deleted)},indent=2,sort_keys=True)+"\n")
PY_RESULT

find "$RUN/arms" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/GLOBAL_ACTION_NORMALIZATION_COMPLETE" "$RUN/GLOBAL_ACTION_NORMALIZATION_TERMINAL"
echo "[$(date -Is)] global-action normalization ablation complete"
