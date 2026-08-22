#!/usr/bin/env bash
set -euo pipefail

# Frozen-DRM learned revocable scheduler versus random and confidence ordering.
# The scheduler sees support-derived labels only during post-TTT training; ARC
# holdout query labels are reserved for evaluate_checkpoint.py.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_revocable_scheduler_rl_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
DGA_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_dga_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_revocable_scheduler_rl_20260809}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
STEPS="${DRM_SCHEDULER_STEPS:-500}"
PROMPT_BATCH="${DRM_SCHEDULER_PROMPT_BATCH:-4}"
GROUP_SIZE="${DRM_SCHEDULER_GROUP_SIZE:-8}"
LR="${DRM_SCHEDULER_LR:-3e-5}"
BOUNDARY_REWARD_COEF="${DRM_SCHEDULER_BOUNDARY_REWARD_COEF:-0.5}"
SEED="${DRM_SCHEDULER_SEED:-820091}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(100 250 500)
NFES=(8 16 24 32)

test "$STEPS" -eq 500 || {
  echo "prespecified scheduler pilot requires 500 steps" >&2
  exit 1
}
mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

while ! test -f "$DGA_RUN/DGA_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for current outcome-RL table through DGA"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_revocable_scheduler_training.py \
    tests/test_drm_rl.py tests/test_route_loop.py -k scheduler
  "$PY" -m py_compile train_revocable_scheduler.py evaluate_checkpoint.py \
    models/drm_rl.py models/recursive_reasoning/rm.py pretrain.py
  bash -n scripts/run_gh200_w2048_revocable_scheduler_rl.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as f:
    for chunk in iter(lambda:f.read(16<<20),b''): h.update(chunk)
print(h.hexdigest())
PY_SHA
)"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
evaluation_split=held-out ARC2 holdout30 queries only
solver_update=none; exact source DRM frozen
token_policy=greedy
scheduler_action=revocable eligible-cell ordered prefix
reward=terminal ARC verifier plus $BOUNDARY_REWARD_COEF x boundary retained-cell correctness
boundary_labels=support-derived train labels only; absent at evaluation
advantage_normalization=center only; no within-group standard-deviation division
zero_advantage_behavior=skip optimizer update; log effective-update fraction
scheduler_steps=$STEPS
scheduler_prompt_batch=$PROMPT_BATCH
scheduler_group_size=$GROUP_SIZE
scheduler_hidden_size=128
scheduler_heads=2
scheduler_layers=1
scheduler_feedforward_size=512
scheduler_learning_rate=$LR cosine
scheduler_warmup_steps=100
scheduler_adam_betas=0.9 0.99
scheduler_weight_decay=0.1
scheduler_max_grad_norm=0.2
scheduler_entropy_coefficient=0
scheduler_policy_epochs=2
scheduler_ppo_clip=0.5
milestones=100 250 500
nfe_frontier=8 16 24 32
primary_selection=AIRV32 native NFE16 pass@2 then pass@1 pass@5 pass@10 cell
controls=random confidence
eval_seed=$EVAL_SEED
EOF

checkpoint_valid() {
  local path="$1" step="$2" expected_group="${3:-8}"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_SHA" "$step" "$expected_group" \
    "$BOUNDARY_REWARD_COEF" <<'PY_CHECKPOINT'
import math,sys,torch
x=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
assert x['schema_version']==1
assert x['policy_semantics']=='revocable_eligible_ordered_prefix_v1'
assert x['source_checkpoint_sha256']==sys.argv[2]
assert int(x['training_step'])==int(sys.argv[3])
assert x['training_config']['token_policy']=='greedy'
assert x['training_config']['zero_advantage_behavior']=='skip_optimizer_update'
assert x['training_config']['group_size']==int(sys.argv[4])
assert x['training_config']['advantage_normalization']=='center'
assert math.isclose(float(x['training_config']['adam_beta2']),0.99)
assert math.isclose(float(x['training_config']['weight_decay']),0.1)
assert math.isclose(float(x['training_config']['max_grad_norm']),0.2)
assert math.isclose(float(x['training_config']['entropy_coef']),0.0)
assert math.isclose(
    float(x['training_config']['boundary_reward_coef']),
    float(sys.argv[5]),
    rel_tol=0,
    abs_tol=1e-12,
)
PY_CHECKPOINT
}

metrics_valid() {
  local path="$1" checkpoint="$2" views="$3" nfe="$4" mode="$5"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$views" "$nfe" "$mode" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
views=int(sys.argv[3]); nfe=int(sys.argv[4]); mode=sys.argv[5]
m=x['metrics']; group='ARC/arc2_holdout30'
for k in (1,2,5,10,views): assert math.isfinite(float(m[f'{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
assert math.isfinite(float(x['benchmark']['evaluation_seconds']))
assert math.isfinite(float(x['benchmark']['cuda_peak_allocated_gib']))
report=x['benchmark']['revocable_scheduler']
assert bool(report['enabled'])==(mode=='learned')
assert int(x['benchmark']['diffusion_num_inference_steps'])==nfe
PY_METRICS
}

evaluate_one() {
  local mode="$1" checkpoint="$2" step="$3" views="$4" nfe="$5"
  local scheduler_path="${6:-}"
  local tag="${7:-$mode}"
  local out="$RUN_ROOT/evals/$tag/nfe$nfe/airv$views/step_$step"
  local metrics="$out/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$views" "$nfe" "$mode"; then return; fi
  mkdir -p "$(dirname "$out")"
  local scheduler_args=()
  if test "$mode" = learned; then
    scheduler_args=(--revocable-scheduler-checkpoint "$scheduler_path")
  fi
  local confidence=false
  test "$mode" = confidence && confidence=true
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$(dirname "$out")" --step "$step" \
      "${scheduler_args[@]}" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug$views]" "data_paths_test=[$SUITES/aug$views]" \
      eval_seed="$EVAL_SEED" arch.diffusion_num_inference_steps="$nfe" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$views" "$nfe" "$mode"
}

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  rm -rf "$RUN_ROOT/smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_revocable_scheduler.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/smoke" \
      --run-name drm_w2048_revocable_scheduler_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --hidden-size 128 --num-heads 2 \
      --num-layers 1 --feedforward-size 512 --learning-rate "$LR" \
      --warmup-steps 1 --policy-epochs 2 --ppo-clip 0.5 \
      --advantage-normalization center \
      --adam-beta2 0.99 --weight-decay 0.1 --max-grad-norm 0.2 \
      --entropy-coef 0 \
      --boundary-reward-coef "$BOUNDARY_REWARD_COEF" \
      --checkpoint-interval 1 --checkpoint-keep 1 --seed "$SEED" \
      --disable-compile --wandb-mode disabled
  checkpoint_valid "$RUN_ROOT/smoke/revocable_scheduler_step_1.pt" 1 2
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

if ! test -f "$RUN_ROOT/SCHEDULER_SIGNAL_CHECK_COMPLETE"; then
  if test -e "$RUN_ROOT/signal_check/scheduler_run.json"; then
    echo "incomplete scheduler signal check exists; refusing overwrite" >&2
    exit 1
  fi
  mkdir -p "$RUN_ROOT/signal_check"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_revocable_scheduler.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/signal_check" \
      --run-name drm_w2048_revocable_scheduler_signal_check --steps 10 \
      --prompt-batch-size 2 --group-size 8 --hidden-size 128 --num-heads 2 \
      --num-layers 1 --feedforward-size 512 --learning-rate "$LR" \
      --warmup-steps 10 --policy-epochs 2 --ppo-clip 0.5 \
      --advantage-normalization center \
      --adam-beta2 0.99 --weight-decay 0.1 --max-grad-norm 0.2 \
      --entropy-coef 0 \
      --boundary-reward-coef "$BOUNDARY_REWARD_COEF" \
      --checkpoint-interval 10 --checkpoint-keep 1 --seed "$((SEED + 2))" \
      --disable-compile --wandb-mode disabled
  checkpoint_valid \
    "$RUN_ROOT/signal_check/revocable_scheduler_step_10.pt" 10 8
  "$PY" - "$RUN_ROOT/signal_check/training_metrics.jsonl" \
    "$RUN_ROOT/signal_check/signal_check_summary.json" <<'PY_SIGNAL'
import json, math, sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert [row["step"] for row in rows] == list(range(1, 11))
active = [float(row["rl/active_boundary_reward_group_fraction"]) for row in rows]
gradients = [float(row["train/grad_norm"]) for row in rows]
terminal = [float(row["rl/active_group_fraction"]) for row in rows]
effective = [float(row["train/effective_update"]) for row in rows]
assert all(math.isfinite(value) for value in active + gradients + terminal + effective)
payload = {
    "steps": len(rows),
    "mean_active_boundary_reward_group_fraction": sum(active) / len(active),
    "nontrivial_gradient_step_fraction": sum(value > 1e-4 for value in gradients) / len(gradients),
    "effective_update_fraction": sum(effective) / len(effective),
    "mean_terminal_active_group_fraction": sum(terminal) / len(terminal),
    "gate": {
        "minimum_mean_active_boundary_reward_group_fraction": 0.5,
        "minimum_nontrivial_gradient_step_fraction": 0.8,
        "minimum_effective_update_fraction": 0.8,
    },
}
payload["passed"] = (
    payload["mean_active_boundary_reward_group_fraction"] >= 0.5
    and payload["nontrivial_gradient_step_fraction"] >= 0.8
    and payload["effective_update_fraction"] >= 0.8
)
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
if not payload["passed"]:
    raise SystemExit("scheduler boundary-credit signal gate failed")
PY_SIGNAL
  touch "$RUN_ROOT/SCHEDULER_SIGNAL_CHECK_COMPLETE"
fi

if ! checkpoint_valid "$RUN_ROOT/arm/revocable_scheduler_step_500.pt" 500 \
  2>/dev/null; then
  if test -e "$RUN_ROOT/arm/scheduler_run.json"; then
    echo "incomplete scheduler arm exists; refusing overwrite" >&2
    exit 1
  fi
  mkdir -p "$RUN_ROOT/arm"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_revocable_scheduler.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_revocable_scheduler_500 --steps "$STEPS" \
      --prompt-batch-size "$PROMPT_BATCH" --group-size "$GROUP_SIZE" \
      --hidden-size 128 --num-heads 2 --num-layers 1 --feedforward-size 512 \
      --learning-rate "$LR" --warmup-steps 100 --min-lr-ratio 0.1 \
      --policy-epochs 2 --ppo-clip 0.5 --entropy-coef 0 \
      --advantage-normalization center \
      --adam-beta2 0.99 --weight-decay 0.1 \
      --boundary-reward-coef "$BOUNDARY_REWARD_COEF" \
      --checkpoint-interval 50 --checkpoint-keep 12 --max-grad-norm 0.2 \
      --seed "$SEED" --disable-compile --wandb-mode online
fi
for step in "${MILESTONES[@]}"; do
  checkpoint_valid "$RUN_ROOT/arm/revocable_scheduler_step_$step.pt" "$step"
done

evaluate_one random "$SOURCE_CHECKPOINT" 5000 32 16
evaluate_one confidence "$SOURCE_CHECKPOINT" 5000 32 16
for step in "${MILESTONES[@]}"; do
  scheduler="$RUN_ROOT/arm/revocable_scheduler_step_$step.pt"
  evaluate_one learned "$SOURCE_CHECKPOINT" 5000 32 16 "$scheduler" \
    "learned_step$step"
done

"$PY" - "$RUN_ROOT" "${MILESTONES[*]}" <<'PY_SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); steps=[int(x) for x in sys.argv[2].split()]
group='ARC/arc2_holdout30'
def row(path,step):
    x=json.load(open(path)); m=x['metrics']; b=x['benchmark']
    return {
        'step':step,
        **{f'pass@{k}':m[f'{group}/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],
        'evaluation_seconds':b['evaluation_seconds'],
        'cuda_peak_allocated_gib':b['cuda_peak_allocated_gib'],
    }
controls=[]
for mode in ('random','confidence'):
    controls.append({'mode':mode,**row(root/f'evals/{mode}/nfe16/airv32/step_5000/metrics.json',5000)})
learned=[row(root/f'evals/learned_step{step}/nfe16/airv32/step_5000/metrics.json',5000) | {'scheduler_step':step} for step in steps]
key=lambda x:(x['pass@2'],x['pass@1'],x['pass@5'],x['pass@10'],x['cell_accuracy'],-x['scheduler_step'])
winner=max(learned,key=key)
payload={'selection_protocol':'AIRV32 native NFE16 pass@2 then pass@1 pass@5 pass@10 cell; earliest scheduler step breaks complete ties','controls':controls,'learned_milestones':learned,'winner':winner}
(root/'winner.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SELECT

WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["scheduler_step"])' "$RUN_ROOT/winner.json")"
WINNER_SCHEDULER="$RUN_ROOT/arm/revocable_scheduler_step_$WINNER_STEP.pt"
for nfe in "${NFES[@]}"; do
  evaluate_one random "$SOURCE_CHECKPOINT" 5000 32 "$nfe"
  evaluate_one confidence "$SOURCE_CHECKPOINT" 5000 32 "$nfe"
  evaluate_one learned "$SOURCE_CHECKPOINT" 5000 32 "$nfe" \
    "$WINNER_SCHEDULER" learned_winner
done

BEST_CONTROL="$($PY -c 'import json,sys; x=json.load(open(sys.argv[1])); print(max(x["controls"],key=lambda r:(r["pass@2"],r["pass@1"],r["pass@5"],r["pass@10"],r["cell_accuracy"]))["mode"])' "$RUN_ROOT/winner.json")"
PROMOTE="$($PY -c 'import json,sys; x=json.load(open(sys.argv[1])); print(int(x["winner"]["pass@2"]>=max(r["pass@2"] for r in x["controls"])))' "$RUN_ROOT/winner.json")"
if test "$PROMOTE" -eq 1; then
  evaluate_one learned "$SOURCE_CHECKPOINT" 5000 128 16 \
    "$WINNER_SCHEDULER" learned_winner
  evaluate_one "$BEST_CONTROL" "$SOURCE_CHECKPOINT" 5000 128 16
fi

"$PY" - "$RUN_ROOT" "$WINNER_STEP" "$BEST_CONTROL" "$PROMOTE" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); winner_step=int(sys.argv[2]); best=sys.argv[3]; promote=bool(int(sys.argv[4]))
group='ARC/arc2_holdout30'
def load(tag,nfe,views=32):
    x=json.load(open(root/f'evals/{tag}/nfe{nfe}/airv{views}/step_5000/metrics.json'))
    m=x['metrics']; b=x['benchmark']
    return {f'pass@{k}':m[f'{group}/pass@{k}'] for k in (1,2,5,10,views)} | {
        'cell_accuracy':m['all']['accuracy'],
        'evaluation_seconds':b['evaluation_seconds'],
        'cuda_peak_allocated_gib':b['cuda_peak_allocated_gib'],
    }
frontier=[]
for nfe in (8,16,24,32):
    for tag in ('random','confidence','learned_winner'):
        frontier.append({'scheduler':tag,'nfe':nfe,'airv':32,**load(tag,nfe)})
confirmation=[]
if promote:
    for tag in ('learned_winner',best):
        confirmation.append({'scheduler':tag,'nfe':16,'airv':128,**load(tag,16,128)})
selection=json.load(open(root/'winner.json'))
summary={'protocol':'frozen DRM learned revocable scheduler','source_checkpoint_update':False,'query_labels_used_for_scheduler_training':False,'winner_scheduler_step':winner_step,'best_control':best,'airv128_promotion_triggered':promote,'selection':selection,'nfe_frontier':frontier,'airv128_confirmation':confirmation}
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
lines=['# Frozen-DRM revocable scheduler RL','',f'Winner scheduler step: {winner_step}',f'Best control: {best}',f'AIRV-128 promotion: {promote}','','## AIRV-32 NFE frontier','','| Scheduler | NFE | Pass@1 | Pass@2 | Pass@5 | Pass@10 | Pass@32 | Cell | Seconds | Peak GiB |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in frontier:
    lines.append(f"| {r['scheduler']} | {r['nfe']} | {r['pass@1']:.4f} | {r['pass@2']:.4f} | {r['pass@5']:.4f} | {r['pass@10']:.4f} | {r['pass@32']:.4f} | {r['cell_accuracy']:.4f} | {r['evaluation_seconds']:.1f} | {r['cuda_peak_allocated_gib']:.2f} |")
if confirmation:
    lines += ['','## AIRV-128 confirmation','','| Scheduler | Pass@1 | Pass@2 | Pass@5 | Pass@10 | Pass@128 | Cell | Seconds | Peak GiB |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in confirmation:
        lines.append(f"| {r['scheduler']} | {r['pass@1']:.4f} | {r['pass@2']:.4f} | {r['pass@5']:.4f} | {r['pass@10']:.4f} | {r['pass@128']:.4f} | {r['cell_accuracy']:.4f} | {r['evaluation_seconds']:.1f} | {r['cuda_peak_allocated_gib']:.2f} |")
(root/'summary.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/REVOCABLE_SCHEDULER_RL_COMPLETE"
echo "[$(date -Is)] revocable scheduler RL and NFE frontier complete"
