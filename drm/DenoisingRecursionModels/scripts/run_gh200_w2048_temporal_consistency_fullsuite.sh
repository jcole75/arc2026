#!/usr/bin/env bash
set -Eeuo pipefail

# Full-suite categorical analogue of temporal-difference diffusion training.
# This is consistency-regularized post-TTT, not terminal-reward RL and not a
# paper-faithful Gaussian posterior-mean objective.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_mosc_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_trafl_fullsuite_20260811/TRAFL_FULLSUITE_TERMINAL}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_temporal_consistency_fullsuite_20260811}"
SOURCE="$CONJOINT/ttt/source/step_6250"
SOURCE_SHA="6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL16="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug16_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_nestedv1_aug128_seed20260808"
NESTED_AUDIT="$BASE/data/arc15_hard100_arc2_full120_nestedv1_prefix_audit.json"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
TTT_STEPS=500
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
EVAL_SEED=20260808
ARMS=(control td001 td005)

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for completed TraFL full-suite protocol"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for CUDA context to exit"
  sleep 10
done

for path in "$PY" "$SOURCE" "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL16/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json" "$NESTED_AUDIT"; do
  test -s "$path" || { echo "missing temporal-consistency input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -
"$PY" - "$NESTED_AUDIT" <<'PY_PREFIX'
import json, sys
x=json.load(open(sys.argv[1]))
assert set(x) == {"8", "16", "32", "64"}
for budget, row in x.items():
    assert row["is_nested_prefix"] is True, budget
    assert row["nested_prefix_groups"] == 220, budget
    assert row["canonical_view_match_groups"] == 220, budget
    assert row["task_groups"] == 220, budget
    assert row["first_non_nested_groups"] == [], budget
PY_PREFIX

mkdir -p "$RUN" "$RUN/arms" "$RUN/evals" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another temporal-consistency launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_temporal_consistency_fullsuite.sh
  "$PY" -m py_compile pretrain.py models/drm_rl.py models/losses.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_temporal_consistency_pretrain.py tests/test_drm_rl.py \
    -k 'temporal_consistency or internal_training_logits'
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

cat >"$RUN/manifest.txt" <<EOF
run_id=$(basename "$RUN")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2606.15048
protocol=categorical temporal-consistency post-TTT full-suite screen
paper_fidelity=TD-inspired categorical analogue; not Gaussian posterior-mean TD
source_checkpoint=$SOURCE
source_sha256=$SOURCE_SHA
source_stage=width-2048 ordinary TTT-6250 checkpoint matched to HolderPO
training_data=$TRAIN_DATA
training_scope=official support reconstructions only
query_labels_used_for_training=false
dynamic_online_complete_augmentations=true
ttt_steps=$TTT_STEPS
optimizer=adam_atan2
lr=1e-4 constant
warmup_steps=0
batch_screen_candidates=8 12 16
arms=${ARMS[*]}
temporal_consistency_weights=0 0.01 0.05
temporal_stride_steps=1
temporal_temperature=1
airv_ladder=16 32 128 corrected nestedv1
EOF

weight_for_arm() {
  case "$1" in control) echo 0;; td001) echo 0.01;; td005) echo 0.05;; *) return 1;; esac
}

# Probe the expensive treatment path on the actual checkpoint. Select examples
# per second, not nominal batch size, and retain failed/OOM candidates.
if ! test -s "$RUN/batch_screen/selection.json"; then
  mkdir -p "$RUN/batch_screen"
  for batch in 8 12 16; do
    probe="$RUN/batch_screen/batch_$batch"
    mkdir -p "$probe"
    if test -s "$probe/finetune_report.json"; then continue; fi
    if env WANDB_MODE=disabled "$PY" -u finetune_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$probe" --adapt-epochs 5 --max-steps 5 --log-every 1 \
      --checkpoint-every 5 --recovery-keep 1 --ema-snapshot-steps 5 \
      --ema-rate 0.99 --wandb-mode disabled global_batch_size="$batch" \
      optimizer=adam_atan2 lr=1e-4 lr_min_ratio=1 lr_warmup_steps=0 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true temporal_consistency_weight=0.05 \
      temporal_consistency_stride_steps=1 temporal_consistency_temperature=1; then
      :
    else
      echo "batch $batch failed" >"$probe/FAILED"
    fi
  done
  "$PY" - "$RUN/batch_screen" "$SOURCE" "$SOURCE_SHA" <<'PY_BATCH'
import json, math, sys
from pathlib import Path
root, source, sha = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
rows=[]
for batch in (8,12,16):
 p=root/f"batch_{batch}/finetune_report.json"
 row={"batch":batch,"status":"failed"}
 if p.is_file():
  x=json.load(open(p)); cfg=x["adaptation"]["config"]
  last=x["adaptation"]["last_train_metrics"]
  rate=float(last["train/steps_per_second"])
  assert str(x["source"]["checkpoint"])==source
  assert cfg["global_batch_size"]==batch and cfg["temporal_consistency_weight"]==0.05
  assert math.isfinite(rate) and rate>0
  row={"batch":batch,"status":"complete","steps_per_second":rate,
       "examples_per_second":batch*rate}
 rows.append(row)
eligible=[r for r in rows if r["status"]=="complete"]
assert eligible, "all temporal-consistency batch probes failed"
winner=max(eligible,key=lambda r:(r["examples_per_second"],r["batch"]))
payload={"status":"complete","source_checkpoint":source,"source_sha256":sha,
         "candidates":[8,12,16],"rows":rows,"winner":winner}
(root/"selection.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_BATCH
fi
"$PY" - "$RUN/batch_screen/selection.json" "$SOURCE" "$SOURCE_SHA" <<'PY_BATCH_GUARD'
import json,sys
x=json.load(open(sys.argv[1])); assert x["status"]=="complete"
assert x["source_checkpoint"]==sys.argv[2] and x["source_sha256"]==sys.argv[3]
assert x["candidates"]==[8,12,16] and x["winner"]["batch"] in x["candidates"]
PY_BATCH_GUARD
TTT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["batch"])' "$RUN/batch_screen/selection.json")"
if ! test -f "$RUN/batch_screen/TEMPORARY_CHECKPOINTS_CLEANED"; then
  for batch in 8 12 16; do
    probe="$RUN/batch_screen/batch_$batch"
    find "$probe" -maxdepth 1 -type f \
      \( -name 'step_*' -o -name 'training_state_step_*.pt' \) -delete
  done
  touch "$RUN/batch_screen/TEMPORARY_CHECKPOINTS_CLEANED"
fi

train_arm() {
  local arm="$1" weight out checkpoint report
  weight="$(weight_for_arm "$arm")"; out="$RUN/arms/$arm/checkpoints"
  checkpoint="$out/step_$TTT_STEPS"; report="$out/finetune_report.json"
  if ! test -s "$checkpoint"; then
    test ! -e "$report" || { echo "refusing incomplete temporal arm $arm" >&2; exit 1; }
    mkdir -p "$out"
    env WANDB_DIR="$RUN/wandb" "$PY" -u finetune_checkpoint.py \
      --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$out" --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" \
      --log-every 10 --checkpoint-every 250 --recovery-keep 2 \
      --ema-snapshot-steps 250 500 --ema-rate 0.99 --wandb-mode online \
      --wandb-project arc2026-drm-temporal-consistency \
      --wandb-run-name "drm_w2048_${arm}_fullsuite_ttt500_20260811" \
      --wandb-run-id "drm-w2048-${arm}-fullsuite-ttt500-20260811" \
      global_batch_size="$TTT_BATCH" optimizer=adam_atan2 lr=1e-4 \
      lr_min_ratio=1 lr_warmup_steps=0 augment_train=true \
      augment_dihedral=true augment_color=true augment_translate=true \
      temporal_consistency_weight="$weight" temporal_consistency_stride_steps=1 \
      temporal_consistency_temperature=1
  fi
  "$PY" - "$report" "$SOURCE" "$weight" "$TTT_BATCH" <<'PY_ARM'
import json,sys
x=json.load(open(sys.argv[1])); cfg=x["adaptation"]["config"]
assert str(x["source"]["checkpoint"])==sys.argv[2]
assert cfg["temporal_consistency_weight"]==float(sys.argv[3])
assert cfg["global_batch_size"]==int(sys.argv[4]) and cfg["optimizer"]=="adam_atan2"
assert cfg["lr"]==1e-4 and cfg["lr_min_ratio"]==1 and cfg["lr_warmup_steps"]==0
assert all(cfg[k] is True for k in ("augment_train","augment_dihedral","augment_color","augment_translate"))
PY_ARM
}
for arm in "${ARMS[@]}"; do train_arm "$arm"; done
touch "$RUN/TEMPORAL_CONSISTENCY_TRAINING_COMPLETE"
if ! test -f "$RUN/FORMAL_RECOVERY_ARTIFACTS_CLEANED"; then
  for arm in "${ARMS[@]}"; do
    out="$RUN/arms/$arm/checkpoints"
    find "$out" -maxdepth 1 -type f \
      \( -name 'step_250' -o -name 'training_state_step_*.pt' \) -delete
  done
  touch "$RUN/FORMAL_RECOVERY_ARTIFACTS_CLEANED"
fi

metrics_valid() {
  local path="$1" checkpoint="$2" views="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$views" <<'PY_METRICS'
import json, math, sys
from collections import Counter
from pathlib import Path
p, checkpoint, views=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
x=json.load(open(p)); assert x["step"]==500 and Path(x["checkpoint"])==checkpoint
for group in ("ARC","ARC/arc15_hard100","ARC/arc2_full120"):
 for k in (1,2,5,10,views): assert math.isfinite(float(x["metrics"][f"{group}/pass@{k}"]))
q=json.load(open(p.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(q)==272 and len({r["task_name"] for r in q})==220
assert Counter(r["task_group"] for r in q)=={"arc15_hard100":100,"arc2_full120":172}
PY_METRICS
}

evaluate_arm() {
  local arm="$1" views="$2" data="$EVAL16" checkpoint out metrics
  test "$views" = 32 && data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  checkpoint="$RUN/arms/$arm/checkpoints/step_$TTT_STEPS"
  out="$RUN/evals/$arm/airv$views"; metrics="$out/step_$TTT_STEPS/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$views" 2>/dev/null; then return; fi
  test ! -e "$metrics" || { echo "refusing invalid existing metrics: $metrics" >&2; exit 1; }
  mkdir -p "$out"
  env WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
    --checkpoint "$checkpoint" --output-dir "$out" --step "$TTT_STEPS" \
    global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
    "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
    arch.diffusion_inference_confidence_masking=false \
    "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
    +evaluators.0.save_view_diagnostics=true
  metrics_valid "$metrics" "$checkpoint" "$views"
}

for arm in "${ARMS[@]}"; do evaluate_arm "$arm" 16; done
"$PY" - "$RUN" <<'PY_GATE16'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
def row(a):
 m=json.load(open(root/f"evals/{a}/airv16/step_500/metrics.json"))["metrics"]
 return {"arm":a,**{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,10,16)}}
rows=[row(a) for a in ("control","td001","td005")]; c=rows[0]
advance=[]
for r in rows[1:]:
 clearly_dominated=all(r[f"pass@{k}"] < c[f"pass@{k}"]-0.01 for k in (1,2,5,16))
 if not clearly_dominated: advance.append(r["arm"])
(root/"airv16_gate.json").write_text(json.dumps({"selection_uses_query_labels":True,
 "policy":"futility-only; retain unless control leads every primary metric by >1pp",
 "rows":rows,"advance_to_airv32":advance},indent=2,sort_keys=True)+"\n")
PY_GATE16
ADVANCE32="$($PY -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["advance_to_airv32"]))' "$RUN/airv16_gate.json")"
evaluate_arm control 32
for arm in $ADVANCE32; do evaluate_arm "$arm" 32; done

"$PY" - "$RUN" <<'PY_GATE32'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); advanced=json.load(open(root/"airv16_gate.json"))["advance_to_airv32"]
def row(a):
 m=json.load(open(root/f"evals/{a}/airv32/step_500/metrics.json"))["metrics"]
 return {"arm":a,**{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,10,32)}}
rows=[row("control")]+[row(a) for a in advanced]; c=rows[0]
best=max(rows[1:],key=lambda r:(r["pass@2"],r["pass@1"],r["pass@5"],r["pass@32"])) if len(rows)>1 else None
promote=bool(best and (best["pass@2"]>c["pass@2"] or best["pass@32"]>c["pass@32"])
 and best["pass@2"]>=c["pass@2"]-0.01 and best["pass@32"]>=c["pass@32"]-0.01)
(root/"airv32_gate.json").write_text(json.dumps({"selection_uses_query_labels":True,
 "rows":rows,"best_td":best,"advance_to_airv128":promote},indent=2,sort_keys=True)+"\n")
PY_GATE32
if test "$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["advance_to_airv128"]))' "$RUN/airv32_gate.json")" = 1; then
  BEST_TD="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_td"]["arm"])' "$RUN/airv32_gate.json")"
  evaluate_arm control 128; evaluate_arm "$BEST_TD" 128
fi

"$PY" - "$RUN" "$TTT_BATCH" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); gate32=json.load(open(root/"airv32_gate.json"))
x={"schema_version":1,"status":"complete","paper":"https://arxiv.org/abs/2606.15048",
 "protocol":"categorical temporal-consistency post-TTT full-suite screen",
 "paper_fidelity":"TD-inspired categorical analogue; not Gaussian posterior-mean TD",
 "ttt_batch":int(sys.argv[2]),"batch_screen":json.load(open(root/"batch_screen/selection.json")),
 "airv16_gate":json.load(open(root/"airv16_gate.json")),"airv32_gate":gate32,
 "airv128_completed":bool(list((root/"evals").glob("td*/airv128/step_500/metrics.json")))}
(root/"summary.json").write_text(json.dumps(x,indent=2,sort_keys=True)+"\n")
PY_SUMMARY
touch "$RUN/TEMPORAL_CONSISTENCY_FULLSUITE_TERMINAL"
echo "[$(date -Is)] temporal-consistency full-suite protocol complete"
