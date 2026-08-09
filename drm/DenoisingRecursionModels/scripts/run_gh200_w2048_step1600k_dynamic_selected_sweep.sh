#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-drm/repo_w2048_edit_elastic_headtohead_20260801
PY=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
SOURCE=/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000
TRAIN_DATA=/lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_aug0_seed626262
RUN_ROOT=/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808
SUITES_BASE=$RUN_ROOT/suites
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TTT_BATCH=12
EVAL_BATCH=192
WARMUP_STEPS=400
EVAL_SEED=20260808
BATCH_SCREEN_STEPS=1000

cd "$ROOT"
test -x "$PY"
test -s "$SOURCE"
test -s "$TRAIN_DATA/train/dataset.json"
mkdir -p "$RUN_ROOT/selected" "$RUN_ROOT/selected/evals"
exec > >(tee -a "$RUN_ROOT/selected_sweep.log") 2>&1

echo "[$(date -Is)] waiting for LR/Muon screen"
deadline=$((SECONDS + 172800))
while test ! -e "$RUN_ROOT/LR_SCREEN_COMPLETE"; do
  test "$SECONDS" -lt "$deadline" || { echo "timed out waiting for LR_SCREEN_COMPLETE"; exit 1; }
  sleep 60
done

test -s "$RUN_ROOT/lr_screen_summary.json"
eval "$("$PY" - "$RUN_ROOT/lr_screen_summary.json" <<'PY_SELECT'
import json, shlex, sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
w=d["winner"]
arm=w["arm"]
print("WINNER_ARM=" + shlex.quote(arm))
if w.get("optimizer") == "muon":
    tag=arm.rsplit("lr", 1)[1].split("_s", 1)[0]
    print("OPTIMIZER=muon")
    print("ADAM_LR=1e-4")
    print("MUON_LR=" + shlex.quote(tag.replace("p", ".")))
else:
    tag=arm.rsplit("lr", 1)[1].split("_s", 1)[0]
    print("OPTIMIZER=adam_atan2")
    print("ADAM_LR=" + shlex.quote(tag))
    print("MUON_LR=")
print("WINNER_PASS2=" + shlex.quote(str(w.get("pass@2", 0.0))))
print("WINNER_PASS1=" + shlex.quote(str(w.get("pass@1", 0.0))))
PY_SELECT
)"

printf 'selected_at=%s\nwinner_arm=%s\noptimizer=%s\nadam_lr=%s\nmuon_lr=%s\nttt_batch=%s\nwarmup_steps=%s\n' \
  "$(date -Is)" "$WINNER_ARM" "$OPTIMIZER" "$ADAM_LR" "$MUON_LR" "$TTT_BATCH" "$WARMUP_STEPS" \
  | tee "$RUN_ROOT/selected/selection.txt"

batch_args() {
  if test "$OPTIMIZER" = muon; then
    printf '%s\n' optimizer=muon lr=1e-4 "muon_lr=$MUON_LR" muon_momentum=0.95 weight_decay=0.05
  else
    printf '%s\n' "lr=$ADAM_LR"
  fi
}

echo "[$(date -Is)] starting batch-size screen at ${BATCH_SCREEN_STEPS} steps"
for batch in 24 20 16 12; do
  label=batch_screen_b${batch}_s${BATCH_SCREEN_STEPS}
  out="$RUN_ROOT/selected/$label"
  mkdir -p "$out/checkpoints"
  if test ! -s "$out/checkpoints/step_${BATCH_SCREEN_STEPS}"; then
    echo "[$(date -Is)] batch arm=${label} optimizer=${OPTIMIZER} dynamic_online=true"
    mapfile -t OPT_ARGS < <(batch_args)
    if env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
        --output-dir "$out/checkpoints" --adapt-epochs "$BATCH_SCREEN_STEPS" --max-steps "$BATCH_SCREEN_STEPS" \
        --log-every 25 --checkpoint-every 500 --recovery-keep 2 \
        --ema-snapshot-steps 500 1000 --ema-rate 0.99 --wandb-mode disabled \
        global_batch_size="$batch" "${OPT_ARGS[@]}" \
        lr_min_ratio=1.0 lr_warmup_steps="$WARMUP_STEPS" \
        augment_train=true augment_dihedral=true augment_color=true augment_translate=true \
        >"$out/train.log" 2>&1; then
      echo "[$(date -Is)] batch arm=${label} training complete"
    else
      echo "[$(date -Is)] batch arm=${label} FAILED (likely capacity); continuing"
      touch "$out/FAILED"
      continue
    fi
  fi
  "$PY" - "$out/checkpoints/finetune_report.json" <<'PY_BATCH_GUARD'
import json, sys
cfg = json.load(open(sys.argv[1]))["adaptation"]["config"]
for key in ("augment_train", "augment_dihedral", "augment_color", "augment_translate"):
    assert cfg.get(key) is True, (key, cfg.get(key))
print("verified dynamic online augmentation flags")
PY_BATCH_GUARD
  eval_out="$RUN_ROOT/selected/evals/$label/airv16"
  if test ! -s "$eval_out/step_${BATCH_SCREEN_STEPS}/metrics.json"; then
    mkdir -p "$eval_out"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$out/checkpoints/step_${BATCH_SCREEN_STEPS}" \
        --output-dir "$eval_out" --step "$BATCH_SCREEN_STEPS" \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug16]" "data_paths_test=[$SUITES_BASE/aug16]" \
        eval_seed="$EVAL_SEED" evaluators.0.pass_Ks='[1,2,5,10,16]'
  fi
done

eval "$("$PY" - "$RUN_ROOT" <<'PY_BATCH_SELECT'
import json, shlex, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for p in sorted((root/"selected"/"evals").glob("batch_screen_b*_s*/airv16/step_*/metrics.json")):
    arm=p.parts[-4]; batch=int(arm.split("_b",1)[1].split("_s",1)[0])
    d=json.loads(p.read_text())["metrics"]
    rows.append({"arm":arm,"batch":batch,
                 "pass@1":d.get("ARC/arc2_holdout30/pass@1",0.0),
                 "pass@2":d.get("ARC/arc2_holdout30/pass@2",0.0),
                 "pass@5":d.get("ARC/arc2_holdout30/pass@5",0.0),
                 "cell_accuracy":d.get("all",{}).get("accuracy",0.0)})
if not rows:
    raise SystemExit("no successful batch arms")
winner=max(rows,key=lambda r:(r["pass@2"],r["pass@1"],r["pass@5"],r["cell_accuracy"]))
(root/"selected"/"batch_screen_summary.json").write_text(json.dumps({"rows":rows,"winner":winner},indent=2)+"\n")
print("SELECTED_BATCH="+shlex.quote(str(winner["batch"])))
print("BATCH_WINNER_ARM="+shlex.quote(winner["arm"]))
print("BATCH_WINNER_PASS2="+shlex.quote(str(winner["pass@2"])))
PY_BATCH_SELECT
)"
TTT_BATCH="$SELECTED_BATCH"
printf 'selected_ttt_batch=%s\nselected_batch_arm=%s\nselected_batch_pass2=%s\n' \
  "$SELECTED_BATCH" "$BATCH_WINNER_ARM" "$BATCH_WINNER_PASS2" | tee -a "$RUN_ROOT/selected/selection.txt"

eval_one() {
  local checkpoint="$1" label="$2" step="$3" views="$4"
  local out="$RUN_ROOT/selected/evals/$label/airv$views"
  local metrics="$out/step_${step}/metrics.json"
  test -s "$SUITES_BASE/aug${views}/eval_suite_manifest.json"
  if test ! -s "$metrics"; then
    mkdir -p "$out"
    echo "[$(date -Is)] AIRV-${views} label=${label}"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug${views}]" "data_paths_test=[$SUITES_BASE/aug${views}]" \
        eval_seed="$EVAL_SEED" evaluators.0.pass_Ks="[1,2,5,10,${views}]"
  fi
}

for views in 8 16 32 64 128; do
  eval_one "$SOURCE" zero_shot 0 "$views"
done

for steps in 5000 10000 25000; do
  label=selected_ttt${steps}
  out="$RUN_ROOT/selected/$label"
  mkdir -p "$out/checkpoints"
  if test ! -s "$out/checkpoints/step_${steps}"; then
    echo "[$(date -Is)] TTT label=${label} optimizer=${OPTIMIZER} steps=${steps} batch=${TTT_BATCH} dynamic_online=true"
    mapfile -t OPT_ARGS < <(batch_args)
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
        --output-dir "$out/checkpoints" --adapt-epochs "$steps" --max-steps "$steps" \
        --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
        --ema-snapshot-steps 5000 10000 25000 --ema-rate 0.99 --wandb-mode disabled \
        global_batch_size="$TTT_BATCH" "${OPT_ARGS[@]}" \
        lr_min_ratio=1.0 lr_warmup_steps="$WARMUP_STEPS" \
        augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  fi
  "$PY" - "$out/checkpoints/finetune_report.json" <<'PY_GUARD'
import json, sys
cfg = json.load(open(sys.argv[1]))["adaptation"]["config"]
for key in ("augment_train", "augment_dihedral", "augment_color", "augment_translate"):
    assert cfg.get(key) is True, (key, cfg.get(key))
print("verified dynamic online augmentation flags")
PY_GUARD
  for views in 8 16 32 64 128; do
    eval_one "$out/checkpoints/step_${steps}" "$label" "$steps" "$views"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for p in sorted((root/"selected"/"evals").glob("*/airv*/step_*/metrics.json")):
    d=json.loads(p.read_text())["metrics"]
    label=p.parts[-3]; views=int(p.parts[-2].removeprefix("airv")); step=int(p.parts[-1].removeprefix("step_"))
    row={"label":label,"ttt_steps":step,"airv_views":views,
         "pass@1":d.get("ARC/arc2_holdout30/pass@1",0.0),
         "pass@2":d.get("ARC/arc2_holdout30/pass@2",0.0),
         "pass@5":d.get("ARC/arc2_holdout30/pass@5",0.0),
         "pass@10":d.get("ARC/arc2_holdout30/pass@10",0.0),
         f"pass@{views}":d.get(f"ARC/arc2_holdout30/pass@{views}",0.0),
         "cell_accuracy":d.get("all",{}).get("accuracy",0.0),
         "lm_loss":d.get("all",{}).get("lm_loss",0.0)}
    rows.append(row)
(root/"selected"/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")
print(json.dumps({"rows":len(rows),"summary":str(root/"selected"/"summary.json")},indent=2))
PY_SUMMARY

touch "$RUN_ROOT/DYNAMIC_SELECTED_SWEEP_COMPLETE"
echo "[$(date -Is)] selected horizon and AIRV sweep complete"
