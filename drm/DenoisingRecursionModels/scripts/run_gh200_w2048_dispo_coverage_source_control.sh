#!/usr/bin/env bash
set -Eeuo pipefail

# Test the user's coverage-rich-source hypothesis without changing the proven
# DiSPO recipe. The EMA TTT checkpoint has 16 AIRV-8 oracle queries versus 14
# for the raw checkpoint used by the original DiSPO sweep. Train the same
# seed-820231, 100-update c=0.125 policy and evaluate only on reduced dev50.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
TTT_ROOT="${DRM_TTT_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONTROL="${DRM_CONTROL_RUN:-$BASE/runs/drm_w2048_dispo_seed_fusion_compute_control_20260812}"
SHORT="${DRM_SHORT_RUN:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812}"
RAW_RL="${DRM_RAW_RL_RUN:-$BASE/runs/drm_w2048_short_horizon_dispo_coef_sweep_20260812}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_dispo_coverage_source_control_20260812}"
WAIT_MARKER="$CONTROL/DISPO_SEED_FUSION_COMPUTE_CONTROL_TERMINAL"
PRETRAIN_SOURCE="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000"
PRETRAIN_SOURCE_SHA=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
EMA_SOURCE="$RUN/recreated_ema/step_400"
EMA_SOURCE_SHA=b1bdd1259e58090a6d61a27929c5b99b1cae604cd8e52ec04bc33faba3e72838
SOURCE_CONFIG="$SHORT/checkpoints/all_config.yaml"
RAW_REPRO_SHA=2864968f9807dbaaea28e550ba31fc2953abe3c37a0c4541715af21cd39da30e
TTT_FINETUNE_SHA=d1f431df6a4022cac337925e86a0640c28f5a8eb256f424f44a27b3e604a8202
TTT_PUZZLE_SHA=82769be36993da78193de12ccc7bf7364768a2878d98e1796aa316468e5791ba
TTT_EXTRACT_SHA=f4cfd3ea10902d060baee9d4b8e8175135d1f91c09d5bea61202691b7098b25b
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug0_seed20260810"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
RL_SEED=820231
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another coverage-source control owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  touch "$RUN/DISPO_COVERAGE_SOURCE_CONTROL_TERMINAL"
  exit "$status"
}
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_dispo_coverage_source_control.sh
  "$PY" -m py_compile train_drm_rl.py evaluate_checkpoint.py \
    scripts/compare_arc_candidate_ranks.py scripts/audit_rl_training_activity.py \
    scripts/audit_ttt_eval_lineage.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_w2048_dispo_coverage_source_control_launcher.py \
    tests/test_train_drm_rl.py -k 'fixed_state or exact_augmented'
  echo "$TTT_FINETUNE_SHA  $TTT_ROOT/finetune_checkpoint.py" | sha256sum -c -
  echo "$TTT_PUZZLE_SHA  $TTT_ROOT/puzzle_dataset.py" | sha256sum -c -
  echo "$TTT_EXTRACT_SHA  $TTT_ROOT/scripts/extract_raw_ttt_checkpoint.py" | sha256sum -c -
  "$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_HASHES'
import hashlib,json,sys
from pathlib import Path
root,out=map(Path,sys.argv[1:])
names=("train_drm_rl.py","models/drm_rl.py","evaluate_checkpoint.py",
 "puzzle_dataset.py","models/losses.py","models/recursive_reasoning/rm.py",
 "diffusion/schedulers.py",
 "configs/cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval.yaml",
 "scripts/run_gh200_w2048_dispo_coverage_source_control.sh",
 "scripts/compare_arc_candidate_ranks.py","scripts/audit_rl_training_activity.py",
 "scripts/audit_ttt_eval_lineage.py")
out.write_text(json.dumps({"status":"pass","sha256":{
 n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names
}},indent=2,sort_keys=True)+"\n")
PY_HASHES
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for exact-view seed-fusion control"
  sleep 60
done
"$PY" - "$ROOT" "$RUN/implementation_sha256.json" <<'PY_RECHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.load(open(sys.argv[2]))
for name,expected in manifest["sha256"].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, name
PY_RECHECK
echo "$PRETRAIN_SOURCE_SHA  $PRETRAIN_SOURCE" | sha256sum -c -
test -s "$SOURCE_CONFIG"
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q .; do
  echo "[$(date -Is)] waiting for predecessor CUDA context"
  sleep 10
done

# The original selector correctly retained the ARC2-favored raw checkpoint and
# removed the EMA payload after hashing it. Recreate that exact 25,078-example
# trajectory from the immutable pretraining source. A raw-weight checksum match
# proves the dynamic online LOO stream and updates were reproduced exactly.
if ! test -s "$EMA_SOURCE"; then
  test ! -e "$RUN/recreated_ema/finetune_report.json" || {
    echo "refusing incomplete EMA reconstruction" >&2; exit 1;
  }
  cd "$TTT_ROOT"
  export PYTHONPATH="$TTT_ROOT"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$PRETRAIN_SOURCE" --data-path "$DATA" \
      --output-dir "$RUN/recreated_ema" --online-steps 400 \
      --log-every 25 --checkpoint-every 400 --recovery-keep 1 \
      --ema-rate 0.996 --wandb-mode disabled \
      global_batch_size=64 optimizer=adam_atan2 lr=6e-5 \
      lr_warmup_steps=0 lr_min_ratio=1.0 weight_decay=0.1 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true
  "$PY" scripts/extract_raw_ttt_checkpoint.py \
    --training-state "$RUN/recreated_ema/training_state_step_400.pt" \
    --ema-checkpoint "$EMA_SOURCE" \
    --output "$RUN/recreated_ema/step_400_raw_reproduction"
fi
echo "$EMA_SOURCE_SHA  $EMA_SOURCE" | sha256sum -c -
echo "$RAW_REPRO_SHA  $RUN/recreated_ema/step_400_raw_reproduction" | sha256sum -c -
rm -f "$RUN/recreated_ema/step_400_raw_reproduction" \
  "$RUN/recreated_ema/training_state_step_400.pt"
cd "$ROOT"
export PYTHONPATH="$ROOT"

ARM="$RUN/arm/ema_source_c0125_seed820231"
if ! test -s "$ARM/step_100"; then
  test ! -e "$ARM/rl_run.json" || { echo "refusing incomplete coverage-source arm" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$EMA_SOURCE" \
      --data-path "$DATA" --steps 100 --policy-epochs 1 \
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
      --position-temperature 0.5 --checkpoint-interval 100 \
      --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" \
      --disable-compile --output-dir "$ARM" \
      --run-name w2048_dispo_coverage_source_c0125_seed820231 \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
fi

"$PY" scripts/audit_rl_training_activity.py \
  --source "$EMA_SOURCE" --checkpoint "$ARM/step_100" \
  --metadata "$ARM/rl_run.json" --metrics "$ARM/training_metrics.jsonl" \
  --objective reinforce --expected-checkpoint-step 100 \
  --expected-total-steps 100 --expected-optimizer-updates 100 \
  --output "$ARM/activity_audit.json" >/dev/null
"$PY" scripts/audit_ttt_eval_lineage.py \
  --training-artifact "$ARM/rl_run.json" --eval-data-root "$EVAL8" \
  --output "$ARM/cohort_lineage_audit.json" >/dev/null

OUT="$RUN/eval_airv8"
METRICS="$OUT/step_100/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$ARM/step_100" \
    --output-dir "$OUT" --step 100 global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed=20260810 \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' \
    +evaluators.0.save_view_diagnostics=true
fi

EMA_DIAG="$SHORT/evals/ema996/step_400/evaluators/ARC/candidate_diagnostics.json"
RAW_SOURCE_DIAG="$SHORT/evals/raw/step_400/evaluators/ARC/candidate_diagnostics.json"
RAW_RL_DIAG="$RAW_RL/evals/c0125/airv8/step_100/evaluators/ARC/candidate_diagnostics.json"
NEW_DIAG="$OUT/step_100/evaluators/ARC/candidate_diagnostics.json"
for spec in \
  "ema_source_vs_ema_dispo:$EMA_DIAG:$NEW_DIAG" \
  "raw_source_vs_ema_dispo:$RAW_SOURCE_DIAG:$NEW_DIAG" \
  "raw_dispo_vs_ema_dispo:$RAW_RL_DIAG:$NEW_DIAG"; do
  IFS=: read -r name control treatment <<<"$spec"
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$control" --treatment "$treatment" \
    --output "$RUN/${name}_paired_rank.json" \
    --paired-samples 100000 --seed 820251 >/dev/null
done

"$PY" - "$SHORT/summary.json" "$RAW_RL/evals/c0125/airv8/step_100/metrics.json" \
  "$METRICS" "$NEW_DIAG" "$ARM/step_100" "$RUN/summary.json" <<'PY_SUMMARY'
import hashlib,json,math,sys
from collections import Counter
from pathlib import Path
short=json.load(open(sys.argv[1])); raw_rl=json.load(open(sys.argv[2]))
new=json.load(open(sys.argv[3])); q=json.load(open(sys.argv[4]))["queries"]
checkpoint=Path(sys.argv[5]); out=Path(sys.argv[6])
assert len(q)==70 and Counter(r["task_group"] for r in q)=={"arc15_hard20":20,"arc2_holdout30":50}
raw_rl_q=json.load(open(Path(sys.argv[2]).parent/"evaluators/ARC/candidate_diagnostics.json"))["queries"]
assert len(raw_rl_q)==70
def row(tag, payload, *, coverage=None, checkpoint_path=None):
 m=payload["metrics"]
 for group in ("ARC","ARC/arc15_hard20","ARC/arc2_holdout30"):
  for k in (1,2,5,8): assert math.isfinite(float(m[f"{group}/pass@{k}"]))
 return {"tag":tag,"combined":{f"pass@{k}":float(m[f"ARC/pass@{k}"]) for k in (1,2,5,8)},
  "arc15_hard20":{f"pass@{k}":float(m[f"ARC/arc15_hard20/pass@{k}"]) for k in (1,2,5,8)},
  "arc2_holdout30":{f"pass@{k}":float(m[f"ARC/arc2_holdout30/pass@{k}"]) for k in (1,2,5,8)},
  "cell_accuracy":float(m["all"]["accuracy"]),"shape_accuracy":float(m["all"]["shape_accuracy"]),
  "oracle_queries":coverage,"checkpoint":checkpoint_path}
base={x["tag"]:x for x in short["rows"]}
rows=[base["raw"],base["ema996"],row("raw_source_dispo_c0125_seed820231",raw_rl,
 coverage=sum(x.get("correct_rank") is not None for x in raw_rl_q)),
 row("ema_source_dispo_c0125_seed820231",new,coverage=sum(x.get("correct_rank") is not None for x in q),checkpoint_path=str(checkpoint))]
assert all(r.get("oracle_queries") is not None for r in rows)
def key(r): return (r["combined"]["pass@2"],r["combined"]["pass@8"],r["cell_accuracy"],r["combined"]["pass@1"])
winner=max(rows[2:],key=key)
payload={"status":"complete","evaluation_scope":"reduced dev50 AIRV-8",
 "hypothesis":"higher source AIRV-8 oracle coverage can be promoted by DiSPO",
 "controlled_change":"TTT source raw to EMA; DiSPO recipe and seed unchanged",
 "selection_uses_query_labels":True,"rows":rows,"post_rl_winner":winner,
 "paired_rank_files":[str(out.parent/f"{x}_paired_rank.json") for x in
  ("ema_source_vs_ema_dispo","raw_source_vs_ema_dispo","raw_dispo_vs_ema_dispo")]}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest(); cleanup={"status":"retained","checkpoint":str(checkpoint),"sha256":sha,"bytes":checkpoint.stat().st_size}
if winner["tag"]!="ema_source_dispo_c0125_seed820231":
 cleanup["status"]="deleted_nonwinner"; checkpoint.unlink()
(out.parent/"checkpoint_cleanup.json").write_text(json.dumps(cleanup,indent=2,sort_keys=True)+"\n")
PY_SUMMARY

find "$RUN" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"
touch "$RUN/DISPO_COVERAGE_SOURCE_CONTROL_COMPLETE" \
  "$RUN/DISPO_COVERAGE_SOURCE_CONTROL_TERMINAL"
echo "[$(date -Is)] DiSPO coverage-rich source control complete"
