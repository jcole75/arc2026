#!/usr/bin/env bash
set -Eeuo pipefail

# Independent-seed DiSPO dose curve from the protected 25,078-example TTT
# source. One continuous trajectory emits 25/50/100/200-update checkpoints;
# each is evaluated on the fixed reduced dev50 AIRV-8 cohort.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PRIOR="${DRM_PRIOR_RUN:-$BASE/runs/drm_w2048_short_horizon_dispo_c0125_seed_replication_20260812}"
SHORT="${DRM_SHORT_RUN:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_short_horizon_dispo_c0125_dose_replication_20260812}"
WAIT_MARKER="$PRIOR/DISPO_C0125_SEED_REPLICATION_TERMINAL"
SOURCE_JSON="$SHORT/source.json"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_SEED=820233
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
EVAL_STEPS=(25 50 100 200)

mkdir -p "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another DiSPO dose launcher owns the lock"; exit 0; }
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

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_dispo_c0125_dose_replication.sh
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py evaluate_checkpoint.py \
    scripts/validate_short_horizon_ttt_source.py \
    scripts/audit_rl_training_activity.py scripts/audit_ttt_eval_lineage.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_dispo_c0125_dose_replication_launcher.py \
    tests/test_train_drm_rl.py -k 'fixed_state or exact_augmented'
  "$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_HASHES'
import hashlib,json,sys
from pathlib import Path
root,out=map(Path,sys.argv[1:])
names=("train_drm_rl.py","models/drm_rl.py","evaluate_checkpoint.py",
 "puzzle_dataset.py","models/losses.py","models/recursive_reasoning/rm.py",
 "diffusion/schedulers.py",
 "configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval.yaml",
 "scripts/run_gh200_w2048_dispo_c0125_dose_replication.sh",
 "scripts/validate_short_horizon_ttt_source.py",
 "scripts/audit_rl_training_activity.py","scripts/audit_ttt_eval_lineage.py")
out.write_text(json.dumps({"status":"pass","sha256":{
 n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names
}},indent=2,sort_keys=True)+"\n")
PY_HASHES
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for independent-seed replication terminal"
  sleep 60
done

"$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_RECHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.load(open(sys.argv[2]))
for name,expected in manifest["sha256"].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, name
PY_RECHECK
test -s "$PRIOR/summary.json"
test -f "$PRIOR/CUDA_SMOKE_COMPLETE"
"$PY" scripts/validate_short_horizon_ttt_source.py "$SOURCE_JSON" \
  --minimum-examples 24000 --maximum-examples 27000
SOURCE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$SOURCE_JSON")"
SOURCE_SHA="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$SOURCE_JSON")"
SOURCE_CONFIG="$(dirname "$SOURCE")/all_config.yaml"
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

ARM="$RUN/arms/c0125_seed820233_dose"
if ! test -s "$ARM/step_200"; then
  test ! -e "$ARM/rl_run.json" || { echo "refusing incomplete dose arm" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$DATA" --steps 200 --policy-epochs 1 \
      --reinforce-token-normalization boundary_mean \
      --reinforce-action-score exact_augmented \
      --exact-augmented-action-scale 0.0011111111111111111 \
      --fixed-state-branches 2 --fixed-state-late-power 4 \
      --fixed-state-step-coef 0.125 \
      --gradient-boundary-selection uniform --gradient-boundaries 4 \
      --prompt-batch-size 8 --group-size 4 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0 --token-temperature 0.9 \
      --position-temperature 0.5 --checkpoint-interval 25 \
      --checkpoint-keep 8 --max-grad-norm 1 --seed "$RL_SEED" \
      --disable-compile --output-dir "$ARM" \
      --run-name w2048_dispo_c0125_seed820233_dose \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
fi

"$PY" scripts/audit_rl_training_activity.py \
  --source "$SOURCE" --checkpoint "$ARM/step_200" \
  --metadata "$ARM/rl_run.json" --metrics "$ARM/training_metrics.jsonl" \
  --objective reinforce --expected-checkpoint-step 200 \
  --expected-total-steps 200 --expected-optimizer-updates 200 \
  --output "$ARM/activity_audit.json" >/dev/null
"$PY" scripts/audit_ttt_eval_lineage.py \
  --training-artifact "$ARM/rl_run.json" --eval-data-root "$EVAL8" \
  --output "$ARM/cohort_lineage_audit.json" >/dev/null
"$PY" - "$ARM/training_metrics.jsonl" "$ARM/training_health.json" <<'PY_HEALTH'
import json,math,sys
from pathlib import Path
rows=[json.loads(s) for s in open(sys.argv[1]) if s.strip()]
assert len(rows)==200 and [r["step"] for r in rows]==list(range(1,201))
assert max(float(r["rl/exact_augmented_behavior_delta_abs"]) for r in rows)<=1e-3
payload={"status":"pass","steps":200,"rl_seed":820233,"prefixes":{}}
for end in (25,50,100,200):
 g=sorted(float(r["train/grad_norm"]) for r in rows[:end])
 payload["prefixes"][str(end)]={"mean_grad_norm":sum(g)/end,
  "fraction_above_max_grad_norm":sum(v>1 for v in g)/end,
  "mean_fixed_state_active":sum(float(r["rl/fixed_state_active"]) for r in rows[:end])/end,
  "maximum_behavior_replay_delta_abs":max(float(r["rl/exact_augmented_behavior_delta_abs"]) for r in rows[:end])}
Path(sys.argv[2]).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_HEALTH

for step in "${EVAL_STEPS[@]}"; do
  CHECKPOINT="$ARM/step_$step"
  METRICS="$RUN/eval_airv8_step${step}/step_${step}/metrics.json"
  test -s "$CHECKPOINT"
  if ! test -s "$METRICS"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$CHECKPOINT" \
      --output-dir "$RUN/eval_airv8_step${step}" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL8]" \
      "data_paths_test=[$EVAL8]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      'evaluators.0.pass_Ks=[1,2,5,8]' \
      +evaluators.0.save_view_diagnostics=true
  fi
done

"$PY" - "$PRIOR/summary.json" "$RUN" "$SOURCE" <<'PY_SUMMARY'
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
prior=json.load(open(sys.argv[1])); root=Path(sys.argv[2]); source=Path(sys.argv[3])
rows=list(prior["rows"]); health=json.load(open(root/"arms/c0125_seed820233_dose/training_health.json"))
for step in (25,50,100,200):
 p=root/f"eval_airv8_step{step}/step_{step}/metrics.json"; x=json.load(open(p)); m=x["metrics"]
 ck=root/f"arms/c0125_seed820233_dose/step_{step}"
 assert x["checkpoint"]==str(ck) and x["step"]==step
 for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
  for k in (1,2,5,8): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
 q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
 assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
 h=health["prefixes"][str(step)]
 rows.append({"tag":f"exact_augmented_dispo_c0125_seed820233_step{step}",
  "rl_seed":820233,"rl_steps":step,"fixed_state_step_coef":0.125,
  "checkpoint":str(ck),"checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),
  "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
  "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
  "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
  "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
  "oracle_queries":sum(r.get("correct_rank") is not None for r in q),"training_health":h})
def key(r):
 base=(r["combined"]["pass@2"],r["combined"]["pass@8"],r["cell_accuracy"],r["combined"]["pass@1"])
 if r["tag"]=="ttt_source": stability=(1.0,0.0,0.0)
 elif "training_health" in r:
  h=r["training_health"]; stability=(0.0,-h.get("fraction_above_max_grad_norm",1),-h.get("mean_grad_norm",1e9))
 else: stability=(0.0,float("-inf"),float("-inf"))
 return (*base,*stability)
winner=max(rows,key=key)
payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "protocol":"one independent seed trajectory; checkpoints 25/50/100/200",
 "selection_uses_query_labels":True,
 "selection":"combined p2, p8, cell, p1; exact tie: source, then lower clipping and mean gradient",
 "rows":rows,"winner":winner}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")

deleted=[]
for ck in sorted((root/"arms/c0125_seed820233_dose").glob("step_*")):
 if not ck.is_file() or str(ck)==winner.get("checkpoint"): continue
 deleted.append({"path":str(ck),"sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"bytes":ck.stat().st_size})
for row in rows:
 p=Path(row["checkpoint"])
 if row["tag"]=="ttt_source" or row["tag"]==winner["tag"] or not p.is_file() or p==source: continue
 observed=hashlib.sha256(p.read_bytes()).hexdigest(); assert observed==row["checkpoint_sha256"]
 if not any(d["path"]==str(p) for d in deleted): deleted.append({"path":str(p),"sha256":observed,"bytes":p.stat().st_size})
for d in deleted: Path(d["path"]).unlink()
(root/"checkpoint_cleanup.json").write_text(json.dumps({"status":"complete","winner":winner,
 "protected_source":next(r for r in rows if r["tag"]=="ttt_source"),"deleted":deleted,
 "reclaimed_bytes":sum(d["bytes"] for d in deleted)},indent=2,sort_keys=True)+"\n")
PY_SUMMARY

find "$RUN" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/DISPO_C0125_DOSE_REPLICATION_COMPLETE" "$RUN/DISPO_C0125_DOSE_REPLICATION_TERMINAL"
echo "[$(date -Is)] DiSPO c0125 independent-seed dose curve complete"
