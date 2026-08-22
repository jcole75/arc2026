#!/usr/bin/env bash
set -Eeuo pipefail

# Independent online-augmentation seed replication of the selected W1280
# Muon-0.0015, ~25.4k-example TTT trajectory. No search and no full suite.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_step1600k_fullsuite_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PARENT="${DRM_PARENT_RUN:-$BASE/runs/drm_w1280_step1600k_dev50_online_loo_sweep_20260811}"
SOURCE_ROOT="$BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints"
SOURCE="$SOURCE_ROOT/step_1600000"
DATA0="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
DATA8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_muon25k_seed1_replication_20260812}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc15hard20_arc2holdout30_eval
STEPS=830
TTT_SEED="${DRM_TTT_SEED:-1}"
EVAL_SEED=20260810
EVAL_BATCH=128

mkdir -p "$RUN" "$RUN/checkpoints" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another W1280 Muon seed replication owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local s=$?; trap - ERR INT TERM; echo "$(date -Is) status=$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export WANDB_DIR="$RUN/wandb"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w1280_muon25k_seed_replication.sh
  "$PY" -m py_compile finetune_checkpoint.py evaluate_checkpoint.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w1280_muon25k_seed_replication_launcher.py \
    tests/test_online_ttt_protocol.py tests/test_audit_ttt_eval_lineage.py
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

test -s "$SOURCE" && test -s "$SOURCE_ROOT/all_config.yaml"
test -s "$PARENT/summary.json" && test -s "$PARENT/optimizer_lr_selection.json"
cmp "$ROOT/models/recursive_reasoning/rm.py" "$SOURCE_ROOT/rm.py"
cmp "$ROOT/models/losses.py" "$SOURCE_ROOT/losses.py"

"$PY" - "$PARENT" "$DATA0" "$DATA8" "$SOURCE" "$TTT_SEED" <<'PY_GUARD'
import hashlib,json,sys
from pathlib import Path
parent,d0,d8,source=map(Path,sys.argv[1:5]); seed=int(sys.argv[5])
s=json.load(open(parent/"summary.json")); o=json.load(open(parent/"optimizer_lr_selection.json"))
assert s["selected_arm"]=="muon_0015" and s["selected_ttt_step"]==830
assert s["train_batch"]==32 and s["eval_batch"]==128
assert s["optimizer"]=="muon" and s["learning_rate"]==1e-4
assert s["muon_learning_rate"]==0.0015 and s["lr_warmup_steps"]==50
assert o["winner"]["ema_rate"]==0.9961200154774519
assert seed != 0
for root,budget in ((d0,0),(d8,8)):
    m=json.load(open(root/"eval_suite_manifest.json"))
    assert m["num_aug"]==budget and m["task_groups"]["arc15_hard20"]["tasks"]==20
    assert m["task_groups"]["arc2_holdout30"]["tasks"]==30
payload={"status":"pass","source":str(source),
 "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
 "ttt_seed":seed,"scope":"reduced dev50 only","queries":70,
 "frozen_recipe":{"optimizer":"muon","lr":1e-4,"muon_lr":0.0015,
  "warmup":50,"batch":32,"steps":830,"ema_rate":0.9961200154774519}}
print(json.dumps(payload,sort_keys=True))
PY_GUARD

# Write the source/protocol record separately so the guard above is read-only
# with respect to the completed parent run.
"$PY" - "$SOURCE" "$RUN/protocol.json" "$TTT_SEED" <<'PY_PROTOCOL'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); out=Path(sys.argv[2]); seed=int(sys.argv[3])
out.write_text(json.dumps({"status":"pass","scope":"reduced dev50 only",
 "source":str(p),"source_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
 "ttt_seed":seed,"query_labels_loaded_by_ttt":False,
 "stored_augmented_replay":False,"complete_task_leave_one_out":True,
 "fresh_online_augmentations":True,"effective_example_target":25400,
 "optimizer":"muon","lr":1e-4,"muon_lr":0.0015,"warmup":50,
 "batch":32,"steps":830,"ema_rate":0.9961200154774519},
 indent=2,sort_keys=True)+"\n")
PY_PROTOCOL

CHECKPOINT="$RUN/checkpoints/step_$STEPS"
if ! test -s "$CHECKPOINT"; then
  test ! -s "$RUN/checkpoints/finetune_report.json" || {
    echo "refusing incomplete seed-replication checkpoint tree" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$DATA0" \
    --output-dir "$RUN/checkpoints" --online-steps "$STEPS" --log-every 50 \
    --checkpoint-every 1000 --recovery-keep 2 --ema-rate 0.9961200154774519 \
    --wandb-mode online --wandb-project arc2026-drm \
    --wandb-run-name "w1280_muon25k_seed${TTT_SEED}_replication" \
    global_batch_size=32 optimizer=muon lr=1e-4 muon_lr=0.0015 \
    muon_momentum=0.95 lr_warmup_steps=50 lr_min_ratio=1.0 weight_decay=0.1 \
    seed="$TTT_SEED" +data_seed_offset="$TTT_SEED" \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi

"$PY" scripts/audit_ttt_eval_lineage.py \
  --training-artifact "$RUN/checkpoints/finetune_report.json" \
  --eval-data-root "$DATA8" --output "$RUN/cohort_lineage_audit.json" >/dev/null

OUT="$RUN/eval_airv8"
METRICS="$OUT/step_$STEPS/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$CHECKPOINT" --output-dir "$OUT" \
    --step "$STEPS" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$DATA8]" "data_paths_test=[$DATA8]" eval_seed="$EVAL_SEED" \
    'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
fi

"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$PARENT/formal/selected/airv8/step_830/evaluators/ARC/candidate_diagnostics.json" \
  --treatment "$OUT/step_830/evaluators/ARC/candidate_diagnostics.json" \
  --output "$RUN/original_vs_seed1_paired_rank.json"

"$PY" - "$PARENT" "$RUN" <<'PY_SUMMARY'
import hashlib,json,sys
from collections import Counter
from pathlib import Path
parent,root=map(Path,sys.argv[1:]); rows=[]
def row(tag,path,checkpoint):
    x=json.load(open(path)); m=x["metrics"]
    q=json.load(open(path.parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
    assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
    return {"tag":tag,"checkpoint":str(checkpoint),
      "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
      "combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
      "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
      "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
      "cell_accuracy":float(m["all"]["accuracy"]),
      "shape_accuracy":float(m["all"]["shape_accuracy"]),
      "covered":sum(r.get("correct_rank") is not None for r in q)}
orig_ck=parent/"final/muon_0015/checkpoints/step_830"
rep_ck=root/"checkpoints/step_830"
rows.append(row("seed0",parent/"formal/selected/airv8/step_830/metrics.json",orig_ck))
rows.append(row("seed1",root/"eval_airv8/step_830/metrics.json",rep_ck))
payload={"status":"complete","scope":"reduced dev50 AIRV-8 only",
 "controlled_change":"TTT seed and online augmentation stream: 0 to 1",
 "recipe":"Muon 0.0015, batch32, 830 updates, EMA 0.9961200154774519",
 "rows":rows,"paired_rank":str(root/"original_vs_seed1_paired_rank.json")}
(root/"summary.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY_SUMMARY

find "$RUN/checkpoints" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/W1280_MUON25K_SEED_REPLICATION_COMPLETE"
echo "[$(date -Is)] W1280 Muon-25k seed replication complete"
