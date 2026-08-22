#!/usr/bin/env bash
set -Eeuo pipefail

# Conditional DiSPO coefficient refinement. It reuses the completed matched
# source/exact/0.5 results and spends GPU time only when 0.5 won the reduced
# dev50 replication. New arms change only fixed_state_step_coef.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_LINEAGE_ROOT="${DRM_SOURCE_LINEAGE_ROOT:-$BASE/repo_w2048_pmpo_20260811}"
PARENT="${DRM_PARENT_RUN:-$BASE/runs/drm_w2048_short_horizon_exact_dispo_replication_20260812}"
SHORT="${DRM_SHORT_RUN:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_short_horizon_dispo_coef_sweep_20260812}"
WAIT_MARKER="$PARENT/SHORT_HORIZON_EXACT_DISPO_REPLICATION_COMPLETE"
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
flock -n 9 || { echo "another DiSPO coefficient sweep owns the lock"; exit 0; }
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
  bash -n scripts/run_gh200_w2048_short_horizon_dispo_coef_sweep.sh
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py \
    scripts/validate_short_horizon_ttt_source.py scripts/audit_rl_training_activity.py \
    scripts/audit_ttt_eval_lineage.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_short_horizon_dispo_coef_sweep_launcher.py \
    tests/test_train_drm_rl.py tests/test_train_drm_rl_views.py \
    tests/test_audit_ttt_eval_lineage.py \
    -k 'fixed_state or exact_augmented or exact_action'
  "$PY" - "$ROOT" "$SOURCE_LINEAGE_ROOT" "$RUN/implementation_parity.json" <<'PY_PARITY'
import hashlib,json,sys
from pathlib import Path
root,reference,out=map(Path,sys.argv[1:])
names=("pretrain.py","puzzle_dataset.py","models/losses.py",
       "models/recursive_reasoning/rm.py","diffusion/schedulers.py")
rows={}
for name in names:
    current=root/name; expected=reference/name
    assert current.read_bytes()==expected.read_bytes(), f"model lineage drift: {name}"
    rows[name]=hashlib.sha256(current.read_bytes()).hexdigest()
out.write_text(json.dumps({"status":"pass","reference":str(reference),
                           "identical_sha256":rows},indent=2,sort_keys=True)+"\n")
PY_PARITY
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for exposure-normalized DiSPO replication"
  sleep 60
done

# A waiter can remain idle for hours. Recheck the exact recorded files at the
# handoff so a later checkout sync cannot silently change the experiment.
"$PY" - "$ROOT" "$RUN/implementation_parity.json" <<'PY_RECHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.load(open(sys.argv[2]))
assert manifest["status"]=="pass"
for name,expected in manifest["identical_sha256"].items():
    observed=hashlib.sha256((root/name).read_bytes()).hexdigest()
    assert observed==expected, f"post-wait model lineage drift: {name}"
PY_RECHECK

"$PY" "$ROOT/scripts/validate_short_horizon_ttt_source.py" "$SOURCE_JSON" \
  --minimum-examples 24000 --maximum-examples 27000
SOURCE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$SOURCE_JSON")"
SOURCE_CONFIG="$(dirname "$SOURCE")/all_config.yaml"
echo "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$SOURCE_JSON")  $SOURCE" | sha256sum -c -

# The refinement is preregistered as conditional: if the 0.5 treatment did not
# win the matched source/control comparison, record the negative gate and stop.
if ! "$PY" - "$PARENT/replication_summary.json" "$PARENT" "$RUN/gate.json" <<'PY_GATE'
import json,math,sys
from pathlib import Path
x=json.load(open(sys.argv[1])); parent=Path(sys.argv[2]); winner=x["winner"]["tag"]
load=lambda arm:[json.loads(line) for line in
    (parent/f"arms/{arm}/training_metrics.jsonl").read_text().splitlines() if line.strip()]
exact=load("exact_augmented"); dispo=load("exact_augmented_dispo")
assert len(exact)==len(dispo)==100
mean=lambda rows,key:sum(float(r[key]) for r in rows)/len(rows)
exact_grad=mean(exact,"train/grad_norm"); dispo_grad=mean(dispo,"train/grad_norm")
active=mean(dispo,"rl/fixed_state_active_fraction")
actions=mean(dispo,"rl/fixed_state_action_count")
replay=max(float(r["rl/exact_augmented_behavior_delta_abs"]) for r in dispo)
ratio=dispo_grad/max(exact_grad,1e-12)
rescue=(active>=0.10 and actions>0 and ratio>=2.0 and math.isfinite(ratio)
        and replay<=1e-3)
winner_gate=winner=="exact_augmented_dispo"
advance=winner_gate or rescue
out={"status":"complete","advance":advance,"parent_winner":winner,
     "advance_reason":("parent_winner" if winner_gate else
                       "gradient_inflation_rescue" if rescue else "negative_gate"),
     "winner_gate":winner_gate,"gradient_inflation_rescue_gate":rescue,
     "mean_exact_grad_norm":exact_grad,"mean_dispo_grad_norm":dispo_grad,
     "dispo_to_exact_grad_norm_ratio":ratio,
     "mean_fixed_state_active_fraction":active,
     "mean_fixed_state_action_count":actions,
     "maximum_exact_replay_error":replay,
     "criterion":("advance if DiSPO 0.5 wins combined p2/p8/cell/p1, or if valid "
                  "fixed-state credit is active and raises preclip gradient norm at least 2x")}
Path(sys.argv[3]).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
raise SystemExit(0 if advance else 1)
PY_GATE
then
  rm -f "$RUN/BLOCKED"
  touch "$RUN/DISPO_COEF_SWEEP_SKIPPED" "$RUN/DISPO_COEF_SWEEP_TERMINAL"
  echo "[$(date -Is)] DiSPO coefficient sweep skipped by negative parent gate"
  exit 0
fi

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for parent CUDA context"
  sleep 10
done

common_args=(
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE"
  --data-path "$DATA" --steps "$RL_STEPS" --policy-epochs 1
  --reinforce-token-normalization boundary_mean
  --gradient-boundary-selection uniform --gradient-boundaries 4
  --prompt-batch-size 8 --group-size 4 --augmentation-views 2
  --augmentation-view-mode full --local-advantage-coef 1
  --generalization-advantage-coef 1 --generalization-minimum-weight 0.5
  --generalization-consistency-weight 0.25 --exact-reward-mode decoded
  --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25
  --position-coef 1 --entropy-coef 0 --token-temperature 0.9
  --position-temperature 0.5 --checkpoint-interval "$RL_STEPS"
  --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" --disable-compile
  --reinforce-action-score exact_augmented
  --exact-augmented-action-scale 0.0011111111111111111
  --fixed-state-branches 2 --fixed-state-late-power 4
)

for spec in c00625:0.0625 c0125:0.125 c025:0.25; do
  tag="${spec%%:*}" coef="${spec##*:}" out="$RUN/arms/$tag"
  checkpoint="$out/step_$RL_STEPS"
  if ! test -s "$checkpoint"; then
    test ! -e "$out/rl_run.json" || { echo "refusing incomplete arm: $tag" >&2; exit 1; }
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
      "$PY" -u train_drm_rl.py "${common_args[@]}" \
      --fixed-state-step-coef "$coef" --output-dir "$out" \
      --run-name "w2048_dispo_${tag}_seed${RL_SEED}" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
  fi
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" --metadata "$out/rl_run.json" \
    --metrics "$out/training_metrics.jsonl" --objective reinforce \
    --expected-checkpoint-step 100 --expected-total-steps 100 \
    --expected-optimizer-updates 100 --output "$out/activity_audit.json" >/dev/null
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$out/rl_run.json" --eval-data-root "$EVAL8" \
    --output "$out/cohort_lineage_audit.json" >/dev/null
  "$PY" - "$out/rl_run.json" "$out/training_metrics.jsonl" "$coef" "$out/exact_replay_audit.json" <<'PY_AUDIT'
import json,math,sys
from pathlib import Path
meta=json.load(open(sys.argv[1])); rows=[json.loads(x) for x in open(sys.argv[2]) if x.strip()]
coef=float(sys.argv[3]); assert len(rows)==100 and [r["step"] for r in rows]==list(range(1,101))
assert meta["reinforce_action_score"]=="exact_augmented" and meta["policy_epochs"]==1
assert meta["fixed_state_step_coef"]==coef and meta["fixed_state_branches"]==2
assert meta["fixed_state_late_power"]==4
d=[float(r["rl/exact_augmented_behavior_delta_abs"]) for r in rows]
assert all(math.isfinite(v) for v in d) and max(d)<=1e-3
g=sorted(float(r["train/grad_norm"]) for r in rows)
payload={"status":"pass","steps":100,"maximum_behavior_replay_delta_abs":max(d),
 "mean_grad_norm":sum(g)/100,"median_grad_norm":(g[49]+g[50])/2,
 "p90_grad_norm":g[89],
 "fraction_above_max_grad_norm":sum(v>1.0 for v in g)/100,
 "max_grad_norm":1.0,
 "mean_fixed_state_active":sum(float(r["rl/fixed_state_active"]) for r in rows)/100,
 "fixed_state_step_coef":coef}
Path(sys.argv[4]).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_AUDIT
done

for tag in c00625 c0125 c025; do
  out="$RUN/evals/$tag/airv8"; metrics="$out/step_100/metrics.json"
  if ! test -s "$metrics"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$RUN/arms/$tag/step_100" \
      --output-dir "$out" --step 100 global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
  fi
  "$PY" - "$metrics" "$RUN/arms/$tag/step_100" <<'PY_METRICS'
import json,math,sys
from collections import Counter
x=json.load(open(sys.argv[1])); assert x["checkpoint"]==sys.argv[2] and x["step"]==100
m=x["metrics"]
for g in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
  for k in (1,2,5,8): assert math.isfinite(float(m[f"{g}/pass@{k}"]))
q=json.load(open(sys.argv[1].replace("metrics.json","evaluators/ARC/candidate_diagnostics.json")))["queries"]
assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
PY_METRICS
done

"$PY" - "$PARENT/replication_summary.json" "$RUN" <<'PY_SUMMARY'
import hashlib,json,math,sys
from pathlib import Path
parent_path=Path(sys.argv[1]); parent=json.load(open(parent_path)); root=Path(sys.argv[2]); rows=list(parent["rows"])
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def grad_health(path):
 data=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
 g=sorted(float(r["train/grad_norm"]) for r in data)
 n=len(g); assert n
 return {"mean_grad_norm":sum(g)/n,
  "median_grad_norm":(g[(n-1)//2]+g[n//2])/2,
  "p90_grad_norm":g[max(0,math.ceil(0.9*n)-1)],
  "fraction_above_max_grad_norm":sum(v>1.0 for v in g)/n,
  "max_grad_norm":1.0}
for row in rows:
 if row["tag"] in ("normalized","exact_augmented","exact_augmented_dispo"):
  row["training_health"]=grad_health(parent_path.parent/f"arms/{row['tag']}/training_metrics.jsonl")
for tag,coef in (("c00625",0.0625),("c0125",0.125),("c025",0.25)):
 p=root/f"evals/{tag}/airv8/step_100/metrics.json"; x=json.load(open(p)); m=x["metrics"]
 q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
 ck=root/f"arms/{tag}/step_100"
 rows.append({"tag":f"exact_augmented_dispo_{tag}","fixed_state_step_coef":coef,
  "checkpoint":str(ck),"checkpoint_sha256":sha(ck),
  "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
  "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
  "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
  "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
  "oracle_queries":sum(r.get("correct_rank") is not None for r in q),
  "training_health":json.load(open(root/f"arms/{tag}/exact_replay_audit.json"))})
def key(r):
 base=(r["combined"]["pass@2"],r["combined"]["pass@8"],r["cell_accuracy"],r["combined"]["pass@1"])
 if r["tag"]=="ttt_source": stability=(1.0,0.0,0.0)
 elif "training_health" in r:
  h=r["training_health"]
  stability=(0.0,-h["fraction_above_max_grad_norm"],-h["mean_grad_norm"])
 else: stability=(0.0,float("-inf"),float("-inf"))
 return (*base,*stability)
winner=max(rows,key=key); payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "selection_uses_query_labels":True,
 "selection":"combined p2, p8, cell, p1; exact tie: source, then lower clipping and mean gradient",
 "rows":rows,"winner":winner}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
deleted=[]
for tag in ("c00625","c0125","c025"):
 p=root/f"arms/{tag}/step_100"; row=next(r for r in rows if r["checkpoint"]==str(p))
 if row["tag"]!=winner["tag"]:
  deleted.append({"tag":row["tag"],"path":str(p),"sha256":row["checkpoint_sha256"],"bytes":p.stat().st_size})
for row in deleted: Path(row["path"]).unlink()
(root/"checkpoint_cleanup.json").write_text(json.dumps({"status":"complete","winner":winner,
 "deleted":deleted,"reclaimed_bytes":sum(r["bytes"] for r in deleted)},indent=2,sort_keys=True)+"\n")
PY_SUMMARY

find "$RUN/arms" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/DISPO_COEF_SWEEP_COMPLETE" "$RUN/DISPO_COEF_SWEEP_TERMINAL"
echo "[$(date -Is)] exposure-normalized DiSPO coefficient sweep complete"
