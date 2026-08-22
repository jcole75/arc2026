#!/usr/bin/env bash
set -Eeuo pipefail

# Reduced-dev50, AIRV-8-only comparison of WD1 and GeMPO.  This deliberately
# reuses the retained ~25k-example online-LOO TTT source: it performs no TTT
# and never evaluates outside ARC-1.5 hard20 plus ARC-2 holdout30.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SHORT="${DRM_SHORT_RUN:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_gempo_reduced_dev50_20260812}"
SOURCE_JSON="$SHORT/source.json"
DATA="$BASE/data/adaptive_support_leave_one_out_dev50_aug0_seed20260811"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_STEPS="${DRM_RL_STEPS:-50}"
RL_SEED="${DRM_RL_SEED:-820237}"
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN" "$RUN/arms" "$RUN/smoke" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another reduced-dev50 GeMPO launcher owns the lock"; exit 0; }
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
  bash -n scripts/run_gh200_w2048_gempo_reduced_dev50.sh
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_w2048_gempo_reduced_dev50_launcher.py \
    -k 'gempo or w2048_gempo_reduced_dev50'
  "$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_HASH'
import hashlib,json,sys
from pathlib import Path
root,out=map(Path,sys.argv[1:])
names=("models/drm_rl.py","train_drm_rl.py",
       "scripts/run_gh200_w2048_gempo_reduced_dev50.sh",
       "tests/test_w2048_gempo_reduced_dev50_launcher.py",
       "configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval.yaml")
out.write_text(json.dumps({"status":"pass","sha256":{
    n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names
}},indent=2,sort_keys=True)+"\n")
PY_HASH
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

"$PY" scripts/validate_short_horizon_ttt_source.py "$SOURCE_JSON" \
  --minimum-examples 24000 --maximum-examples 27000
SOURCE="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$SOURCE_JSON")"
SOURCE_SHA="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$SOURCE_JSON")"
SOURCE_CONFIG="$(dirname "$SOURCE")/all_config.yaml"
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
test -s "$DATA/train/dataset.json"
test -s "$EVAL8/test/dataset.json"

"$PY" - "$DATA/train/dataset.json" "$EVAL8/eval_suite_manifest.json" <<'PY_SCOPE'
import json,sys
train=json.load(open(sys.argv[1])); manifest=json.load(open(sys.argv[2]))
assert train["total_groups"]==174 and train["total_puzzles"]==174
text=json.dumps(manifest)
assert "arc15_hard20" in text and "arc2_holdout30" in text
PY_SCOPE

cat > "$RUN/manifest.txt" <<EOF
run_id=$(basename "$RUN")
started_at=$(date -Is)
host=$(hostname)
scope=reduced dev50 only: ARC-1.5 hard20 plus ARC-2 holdout30
queries=70
ttt=none; reuse immutable 25078-example online-LOO source
training_rows=174 complete-task leave-one-out support rows
evaluation=AIRV-8 random remasking only
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
rl_steps=$RL_STEPS
rl_seed=$RL_SEED
prompt_batch=16
group_size=4
views=1
optimizer=adamw
learning_rate=1e-6
formal_arms=WD1-group, GeMPO-Linear, GeMPO-Neg
negative_floor_gate=(-0.1,-0.3,-0.5) at lambda 0.5 plus -0.1 at lambda 1 and 2, each for 5 updates
selection=combined pass@2 then pass@8, pass@1, cell accuracy
EOF

common_args=(
  --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE"
  --data-path "$DATA" --steps "$RL_STEPS" --policy-epochs 1
  --prompt-batch-size 16 --group-size 4 --augmentation-views 1
  --gradient-boundaries 1 --gradient-boundary-selection random_uniform_all
  --wd1-mask-samples 1 --optimizer adamw --learning-rate 1e-6
  --sft-coef 0 --position-coef 0 --entropy-coef 0 --on-policy-elbo-coef 0
  --token-temperature 0.9 --position-temperature 0.5
  --checkpoint-interval "$RL_STEPS" --checkpoint-keep 1
  --max-grad-norm 1 --seed "$RL_SEED" --disable-compile
)

if ! test -s "$RUN/gempo_floor_gate.json"; then
  for spec in t05_m01:0.5:-0.1 t05_m03:0.5:-0.3 t05_m05:0.5:-0.5 \
              t1_m01:1.0:-0.1 t2_m01:2.0:-0.1; do
    IFS=: read -r tag temperature value <<<"$spec"
    # Preserve the already completed original lambda-0.5 smoke directories.
    legacy="${tag#t05_}"
    if [[ "$tag" == t05_* ]]; then out="$RUN/smoke/gempo_neg_$legacy";
    else out="$RUN/smoke/gempo_neg_$tag"; fi
    if test -s "$out/step_5" && test "$(wc -l < "$out/training_metrics.jsonl")" -eq 5; then
      echo "[$(date -Is)] reusing completed geometry smoke $tag"
      continue
    fi
    test ! -e "$out/rl_run.json" || { echo "refusing incomplete GeMPO smoke $out" >&2; exit 1; }
    args=("${common_args[@]}")
    for i in "${!args[@]}"; do
      test "${args[$i]}" != "$RL_STEPS" || args[$i]=5
    done
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      "${args[@]}" --token-objective gempo --gempo-temperature "$temperature" \
      --gempo-negative-floor "$value" --output-dir "$out" \
      --run-name "gempo_floor_gate_$tag" --wandb-mode disabled
  done
  "$PY" - "$RUN" <<'PY_GATE'
import json,math,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
specs=(("t05_m01",0.5,-0.1,"m01"),("t05_m03",0.5,-0.3,"m03"),
       ("t05_m05",0.5,-0.5,"m05"),("t1_m01",1.0,-0.1,"t1_m01"),
       ("t2_m01",2.0,-0.1,"t2_m01"))
for tag,temp,value,directory in specs:
    p=root/f"smoke/gempo_neg_{directory}/training_metrics.jsonl"
    data=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    assert len(data)==5 and [x["step"] for x in data]==list(range(1,6))
    neg=[float(x["rl/gempo_negative_fraction"]) for x in data]
    mass=[float(x["rl/gempo_negative_mass"]) for x in data]
    grad=[float(x["train/grad_norm"]) for x in data]
    assert all(math.isfinite(x) for x in neg+mass+grad)
    rows.append({"tag":tag,"temperature":temp,"floor":value,
                 "mean_negative_fraction":sum(neg)/5,
                 "mean_negative_mass":sum(mass)/5,"mean_grad_norm":sum(grad)/5,
                 "max_grad_norm":max(grad)})
eligible=[r for r in rows if 0.02 <= r["mean_negative_fraction"] <= 0.55
          and r["mean_negative_mass"] <= 3.0 and r["mean_grad_norm"] <= 20.0
          and r["max_grad_norm"] <= 50.0]
assert eligible, f"no safe signed geometry: {rows}"
# This screen is label-free: prefer the lowest pre-clip gradient norm, then the
# lower negative mass and weaker floor. Exact evaluation labels play no role.
selected=min(eligible,key=lambda r:(r["mean_grad_norm"],r["max_grad_norm"],
                                    r["mean_negative_mass"],-r["floor"]))
(root/"gempo_floor_gate.json").write_text(json.dumps({"status":"pass","rows":rows,
    "selection_rule":"lowest mean then maximum preclip gradient among fixed safe geometries",
    "selected":selected},indent=2,sort_keys=True)+"\n")
PY_GATE
  find "$RUN/smoke" -type f \( -name 'step_*' -o -name 'training_state_step_*.pt' \) -delete
fi

GEMPO_FLOOR="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["floor"])' "$RUN/gempo_floor_gate.json")"
GEMPO_TEMP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["temperature"])' "$RUN/gempo_floor_gate.json")"

train_arm() {
  local arm="$1" objective="$2"
  shift 2
  local out="$RUN/arms/$arm" checkpoint="$RUN/arms/$arm/step_$RL_STEPS"
  if test -s "$checkpoint"; then echo "[$(date -Is)] reusing arm=$arm"; return; fi
  test ! -e "$out/rl_run.json" || { echo "refusing incomplete arm $out" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py "${common_args[@]}" \
      --token-objective "$objective" "$@" --output-dir "$out" \
      --run-name "$(basename "$RUN")_$arm" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
}

train_arm wd1_group wd1 --wd1-temperature 1 --wd1-weight-normalization group
train_arm gempo_linear gempo --gempo-temperature "$GEMPO_TEMP" --gempo-negative-floor 0
train_arm gempo_neg gempo --gempo-temperature "$GEMPO_TEMP" --gempo-negative-floor "$GEMPO_FLOOR"

evaluate_arm() {
  local arm="$1"
  local checkpoint="$RUN/arms/$arm/step_$RL_STEPS"
  local out="$RUN/evals/$arm/airv8"
  local metrics="$out/step_$RL_STEPS/metrics.json"
  test -s "$metrics" && return
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$checkpoint" --output-dir "$out" \
    --step "$RL_STEPS" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed="$EVAL_SEED" \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
}
for arm in wd1_group gempo_linear gempo_neg; do evaluate_arm "$arm"; done

"$PY" - "$SHORT/summary.json" "$RUN" "$RL_STEPS" <<'PY_SUMMARY'
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
source=json.load(open(sys.argv[1])); root=Path(sys.argv[2]); step=int(sys.argv[3])
rows=[]; winner=source["winner"]
rows.append({"tag":"ttt_source","checkpoint":winner["checkpoint"],
 "checkpoint_sha256":winner["checkpoint_sha256"],"combined":winner["combined"],
 "arc15_hard20":winner["arc15_hard20"],"arc2_holdout30":winner["arc2_holdout30"],
 "cell_accuracy":winner["cell_accuracy"],"shape_accuracy":winner["shape_accuracy"],
 "oracle_queries":winner["oracle_queries"]})
for arm in ("wd1_group","gempo_linear","gempo_neg"):
    p=root/f"evals/{arm}/airv8/step_{step}/metrics.json"; x=json.load(open(p)); m=x["metrics"]
    ck=root/f"arms/{arm}/step_{step}"
    assert x["checkpoint"]==str(ck) and x["step"]==step
    q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
    metrics=[json.loads(s) for s in (root/f"arms/{arm}/training_metrics.jsonl").read_text().splitlines() if s.strip()]
    assert len(metrics)==step and all(math.isfinite(float(r["train/grad_norm"])) for r in metrics)
    rows.append({"tag":arm,"checkpoint":str(ck),
      "checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),
      "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
      "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
      "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
      "cell_accuracy":float(m["all"]["accuracy"]),
      "shape_accuracy":float(m["all"]["shape_accuracy"]),
      "oracle_queries":sum(r.get("correct_rank") is not None for r in q),
      "mean_grad_norm":sum(float(r["train/grad_norm"]) for r in metrics)/step})
def key(r):
    return (r["combined"]["pass@2"],r["combined"]["pass@8"],
            r["combined"]["pass@1"],r["cell_accuracy"],r["tag"]=="ttt_source")
selected=max(rows,key=key)
payload={"status":"complete","scope":"reduced dev50 AIRV-8 only",
 "ttt_effective_examples":25078,"rl_steps":step,
 "selection_uses_query_labels":True,
 "selection":"combined pass@2, pass@8, pass@1, cell; exact tie favors source",
 "gempo_floor_gate":json.load(open(root/"gempo_floor_gate.json")),
 "rows":rows,"winner":selected}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
deleted=[]
for row in rows:
    if row["tag"] in {"ttt_source",selected["tag"]}: continue
    p=Path(row["checkpoint"])
    if p.is_file():
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row["checkpoint_sha256"]
        deleted.append({"tag":row["tag"],"path":str(p),"sha256":row["checkpoint_sha256"],"bytes":p.stat().st_size})
        p.unlink()
(root/"checkpoint_cleanup.json").write_text(json.dumps({"status":"complete",
 "protected_source":rows[0],"retained":selected,"deleted":deleted,
 "reclaimed_bytes":sum(r["bytes"] for r in deleted)},indent=2,sort_keys=True)+"\n")
PY_SUMMARY

find "$RUN/arms" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/GEMPO_REDUCED_DEV50_COMPLETE" "$RUN/GEMPO_REDUCED_DEV50_TERMINAL"
echo "[$(date -Is)] reduced-dev50 GeMPO comparison complete"
