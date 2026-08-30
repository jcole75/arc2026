#!/usr/bin/env bash
set -Eeuo pipefail

# Evaluate the latest durable p25-pretrained W2048 checkpoint with a matched
# test-time-training comparison: the historically clean objective (p0) versus
# the pretraining-aligned 25% whole-answer-mask objective (p25).  Both arms use
# the exact disjoint confirm170 suite and adaptation schedule that selected p25.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_full_mask_top2_overnight_20260822}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_full_mask_step1700k_p25_p0_confirm170_20260823}"
CHECKPOINT="${DRM_CHECKPOINT:-$BASE/checkpoints/drm_w2048_full_mask_top2_selected_1600k_to3200k_lr4p5e6_to2e6_20260822/step_1700000}"
CHECKPOINT_SHA256="${DRM_CHECKPOINT_SHA256:-4cffa39b1f9e2ec8898ff9ed53e0a84a7f9b071178c98dfb040f918065049aed}"
PRIOR_SUMMARY="$BASE/runs/drm_w2048_full_mask_top2_disjoint_confirm_20260822/summary.json"
TRAIN_DATA="$BASE/data/arc15_confirm80_arc2_confirm90_aug0_seed20260823"
EVAL_DATA="$BASE/data/arc15_confirm80_arc2_confirm90_aug8_seed20260823"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_disjoint_confirm_eval
TTT_STEPS=400
TTT_BATCH=64
TTT_LR=6e-5
EMA_RATE=0.996
EVAL_BATCH=192
SEED=20260823

declare -A PROBABILITY=([p25]=0.25 [p0]=0.0)
ARMS=(p25 p0)

mkdir -p "$RUN"/{ttt,evals,wandb,torchinductor_cache}
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another step-1.7M p25/p0 evaluation owns the lock"; exit 0; }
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
export WANDB_DIR="$RUN/wandb"

test -x "$PY"
test -s "$CHECKPOINT"
echo "$CHECKPOINT_SHA256  $CHECKPOINT" | sha256sum -c -
for path in "$PRIOR_SUMMARY" "$TRAIN_DATA/eval_suite_manifest.json" \
  "$TRAIN_DATA/train/all__inputs.npy" "$TRAIN_DATA/train/all__labels.npy" \
  "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing evaluation artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_step1700k_p25_p0_confirm170.sh
  "$PY" -m py_compile finetune_checkpoint.py evaluate_checkpoint.py \
    scripts/audit_ttt_data_separation.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_full_mask_mixture.py \
    tests/test_audit_ttt_data_separation.py
  "$PY" scripts/audit_ttt_data_separation.py \
    --finetune-source finetune_checkpoint.py --data-root "$TRAIN_DATA" \
    --output "$RUN/ttt_data_separation_audit.json" >/dev/null
  "$PY" - "$RUN/ttt_data_separation_audit.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); assert x["status"]=="pass"
assert x["train_rows"]==584 and x["test_query_rows"]==202
assert x["query_labels_loaded_by_adaptation"] is False
PY
  "$PY" - "$RUN/protocol.json" "$CHECKPOINT" "$CHECKPOINT_SHA256" <<'PY'
import json,sys
from pathlib import Path
payload={
  "format_version":1,
  "status":"precommitted",
  "checkpoint":sys.argv[2],
  "checkpoint_sha256":sys.argv[3],
  "suite":"disjoint confirm170: ARC-1.5 hard80 plus ARC-2 confirm90",
  "primary_metric":"task-macro exact pass@2",
  "arms":{"p25":0.25,"p0":0.0},
  "adaptation":{
    "optimizer":"adam_atan2","updates":400,"global_batch_size":64,
    "lr":6e-5,"lr_schedule":"flat","warmup_steps":0,
    "ema_rate":0.996,"weight_decay":0.1,
    "query_labels_loaded":False,
  },
  "evaluation":{"views":8,"pass_ks":[1,2,5,8],"seed":20260823},
  "interpretation":"compare pretraining-aligned p25 TTT with clean-target p0 TTT",
}
Path(sys.argv[1]).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

run_arm() {
  local tag="$1" probability="${PROBABILITY[$1]}"
  local out="$RUN/ttt/$tag" adapted="$RUN/ttt/$tag/step_$TTT_STEPS"
  local eval_out="$RUN/evals/$tag/airv8"
  local metrics="$eval_out/step_$TTT_STEPS/metrics.json"
  mkdir -p "$out"
  if ! test -s "$adapted"; then
    echo "[$(date -Is)] TTT arm=$tag whole_answer_mask_probability=$probability"
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$CHECKPOINT" --data-path "$TRAIN_DATA" \
        --output-dir "$out" --online-steps "$TTT_STEPS" \
        --log-every 25 --checkpoint-every "$TTT_STEPS" --recovery-keep 1 \
        --ema-rate "$EMA_RATE" --wandb-mode disabled \
        global_batch_size="$TTT_BATCH" optimizer=adam_atan2 lr="$TTT_LR" \
        lr_warmup_steps=0 lr_min_ratio=1.0 weight_decay=0.1 seed="$SEED" \
        augment_train=true augment_dihedral=true augment_color=true \
        augment_translate=true \
        +arch.diffusion_training_full_mask_probability="$probability"
  fi
  "$PY" - "$out/finetune_report.json" "$probability" "$CHECKPOINT" <<'PY'
import json,math,sys
x=json.load(open(sys.argv[1])); a=x["adaptation"]; c=a["config"]; p=float(sys.argv[2])
assert str(x["source"]["checkpoint"])==sys.argv[3]
assert a["optimizer_steps"]==400 and a["support_complete_puzzles"] is True
assert 24000 <= int(a["invocation_effective_examples"]) <= 25600
assert c["global_batch_size"]==64 and c["optimizer"]=="adam_atan2"
assert float(c["lr"])==6e-5 and int(c["lr_warmup_steps"])==0
assert a["ema"]["enabled"] is True and float(a["ema"]["rate"])==0.996
assert float(c["arch"]["diffusion_training_full_mask_probability"])==p
last=a["last_train_metrics"]
if p==0:
    assert "train/diffusion_training_forced_full_mask" not in last
else:
    observed=float(last["train/diffusion_training_forced_full_mask"])
    assert math.isfinite(observed) and abs(observed-p)<0.20
PY
  if ! test -s "$metrics"; then
    echo "[$(date -Is)] evaluation arm=$tag AIRV-8"
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$adapted" --output-dir "$eval_out" --step "$TTT_STEPS" \
        global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
        "data_paths_test=[$EVAL_DATA]" eval_seed="$SEED" \
        arch.diffusion_inference_confidence_masking=false \
        "evaluators.0.pass_Ks=[1,2,5,8]" \
        +evaluators.0.save_view_diagnostics=true
  fi
  "$PY" - "$metrics" "$adapted" <<'PY'
import json,math,sys
from collections import Counter
x=json.load(open(sys.argv[1])); assert x["checkpoint"]==sys.argv[2]
m=x["metrics"]
for group in ("ARC","ARC/arc15_confirm80","ARC/arc2_confirm90"):
    for k in (1,2,5,8): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
path=sys.argv[1].replace("metrics.json","evaluators/ARC/candidate_diagnostics.json")
q=json.load(open(path))["queries"]
assert Counter(r["task_group"] for r in q)=={"arc15_confirm80":80,"arc2_confirm90":122}
PY
  find "$out" -maxdepth 1 -type f -name 'training_state_step_*.pt' -delete
}

for arm in "${ARMS[@]}"; do run_arm "$arm"; done

"$PY" - "$RUN" "$PRIOR_SUMMARY" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); prior=json.load(open(sys.argv[2]))
prior_rows={row["arm"]:row for row in prior["confirmation_rows"]}
rows=[]
for arm,p in (("p25",0.25),("p0",0.0)):
    path=root/f"evals/{arm}/airv8/step_400/metrics.json"
    x=json.load(open(path)); m=x["metrics"]
    row={
      "arm":arm,"probability":p,
      "pass@1":float(m["ARC/pass@1"]),
      "pass@2":float(m["ARC/pass@2"]),
      "pass@5":float(m["ARC/pass@5"]),
      "pass@8":float(m["ARC/pass@8"]),
      "cell_accuracy":float(m["all"]["accuracy"]),
      "shape_accuracy":float(m["all"]["shape_accuracy"]),
      "source_1600k_pass@2":float(prior_rows[arm]["combined"]["pass@2"]),
    }
    row["delta_pass@2_vs_1600k"]=row["pass@2"]-row["source_1600k_pass@2"]
    rows.append(row)
winner=max(rows,key=lambda r:(r["pass@2"],r["pass@1"],r["pass@8"],r["cell_accuracy"]))
payload={
  "status":"complete","checkpoint_step":1700000,
  "selection_order":["pass@2","pass@1","pass@8","cell_accuracy"],
  "rows":rows,"winner":winner,
}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
lines=[
  "# W2048 step-1.7M p25-vs-p0 TTT evaluation","",
  "| arm | mask p | pass@1 | pass@2 | pass@8 | cell acc. | delta p2 vs 1.6M |",
  "|---|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(f"| {r['arm']} | {r['probability']:.2f} | {r['pass@1']:.4f} | {r['pass@2']:.4f} | {r['pass@8']:.4f} | {r['cell_accuracy']:.4f} | {r['delta_pass@2_vs_1600k']:+.4f} |")
lines.extend(["",f"Winner by top-2-first ordering: `{winner['arm']}`."])
(root/"summary.md").write_text("\n".join(lines)+"\n")
PY

test -s "$RUN/summary.json"
rm -rf "$RUN/torchinductor_cache"
rm -f "$RUN/BLOCKED"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] step-1.7M p25/p0 confirmation evaluation complete"
