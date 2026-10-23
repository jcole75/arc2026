#!/bin/bash
# One router-KD training run on the GH200 (train only: the teacher top-64 cache of the 10-22 pilot is reused), as one chained job modelled on
# pilot.sh (research/router_kd_pilot_runbook.md "KD run"): claim -> CUDA check of the bulk expert path (picks the path) -> train -> release.
# Run as ubuntu inside tmux, in the ARC-3 window (08:00-16:00 CT):
#   tmux new -s arc3-routerkd 'MSE_WEIGHT=1 bash /home/ubuntu/arc3-staged/router-kd/scripts/router_kd/gh200/kd_run.sh kd-YYYYMMDD-mse1'
# Knobs (environment): MSE_WEIGHT (0: logit KD only; > 0 adds the per-layer MSE vs the unpruned blocks and loads the teacher-sized masked model,
# +21.8 GiB for the base mask), SAVE_EVERY (5 optimizer steps), MASK (container path; default the served base mask), LR ($A/pilot_lr, else 2e-5),
# KERN (torch_segmented: fla failed gate 0 on 10-22), WIN (max window; 8192, or 4096 when MSE_WEIGHT > 0 for memory), END_CT (15:40),
# EXTRA (more train.py arguments), ROUTER_KD_EXPERT_PATH / ROUTER_KD_GEMM / ROUTER_KD_EXPERT_BLOCK (default bulk / auto / 64).
source "$(dirname "$0")/common.sh"
TAG=${1:?run tag}
END_CT=${END_CT:-15:40}                   # everything stops here so the release line lands before 16:00 CT
OUT=$A/runs/$TAG; mkdir -p $OUT
LR=${LR:-$(cat $A/pilot_lr 2>/dev/null || echo 2e-5)}
MSE_WEIGHT=${MSE_WEIGHT:-0}
SAVE_EVERY=${SAVE_EVERY:-5}
KERN=${KERN:-torch_segmented}
MASK=${MASK:-/src/configs/flashnext/prune375nu_arc3_capture_20261018.json}
if python3 -c "import sys; sys.exit(0 if float('$MSE_WEIGHT') > 0 else 1)"; then WIN=${WIN:-4096}; else WIN=${WIN:-8192}; fi
# preconditions: the pre-flight passed (image tests + dense source = Intel) and the pilot's teacher cache exists; no claim otherwise
grep -q "PREFLIGHT OK" $A/preflight/preflight.out 2>/dev/null || { echo "pre-flight not OK: $A/preflight"; exit 7; }
[ -s $TEACHER/index.jsonl ] || { echo "no teacher cache at $TEACHER"; exit 7; }
sched "CLAIMS GPU (router KD run $TAG: train, mse_weight $MSE_WEIGHT, lr $LR; container $NAME; until $END_CT CT)"
release() { sudo -n docker rm -f $NAME >/dev/null 2>&1; sched "RELEASE $(TZ=America/Chicago date +%F): GPU free for ARC-2 (router KD run $TAG: $1)"; }
trap 'release "stopped rc=$? at $(tail -1 $OUT/steps.txt 2>/dev/null)"' EXIT
exec 9>$LOCK
timeout 900 flock 9 || { echo "lock not free 15 min after the claim"; exit 8; }
for i in $(seq 60); do gpu_idle && break; sleep 10; done          # ARC-2's watcher stops within 5 min of a claim
gpu_idle || { echo "GPU still busy after 10 min"; exit 10; }
[ "$(mins_until $END_CT)" -gt 45 ] || { echo "less than 45 min left before $END_CT CT"; exit 9; }
# 1. bulk expert path vs the reference loop on CUDA at the real shapes (~1 min): bulk + torch._grouped_mm, else bulk + per-expert segment
#    matmuls, else the loop (each must match the loop to bf16 tolerance; the bench exits 3 otherwise)
export ROUTER_KD_EXPERT_PATH=${ROUTER_KD_EXPERT_PATH:-bulk} ROUTER_KD_GEMM=${ROUTER_KD_GEMM:-auto}
if [ "$ROUTER_KD_EXPERT_PATH" = bulk ]; then
  if ! dock bench_experts $OUT --gpu scripts.router_kd.bench_experts --device cuda --experts 320 --tokens 8192 --gemm $ROUTER_KD_GEMM --check \
      --out $OUT/bench_experts.json; then
    if dock bench_experts_segments $OUT --gpu scripts.router_kd.bench_experts --device cuda --experts 320 --tokens 8192 --gemm segments --check \
        --out $OUT/bench_experts_segments.json; then
      ROUTER_KD_GEMM=segments
    else
      ROUTER_KD_EXPERT_PATH=loop
    fi
  fi
fi
# 1b. optional mask KL ladder (LADDER_MASKS="tag=/src/path ...", plain W4 only; reuses the teacher cache; ~30-60 min incl. the model load)
if [ -n "${LADDER_MASKS:-}" ]; then
  dock ladder $OUT --gpu scripts.router_kd.teacher_session $M --kernels $KERN --examples $DATA --teacher $TEACHER --out-dir $OUT \
    --skip-teacher --masks $LADDER_MASKS --modes w4 || echo "$(ct) ladder failed rc=$? (training continues)" >> $OUT/steps.txt
fi
echo "$(ct) experts $ROUTER_KD_EXPERT_PATH/$ROUTER_KD_GEMM kernels $KERN max_window $WIN mse_weight $MSE_WEIGHT save_every $SAVE_EVERY lr $LR mask $MASK" >> $OUT/steps.txt
# 2. KD training with the remaining time as its budget (the budget stop exports; --save-every leaves an override if the job is killed)
dock train $OUT --gpu scripts.router_kd.train $M --kernels $KERN --examples $DATA --teacher $TEACHER --mask $MASK --out $OUT/train --lr $LR \
  --max-window $WIN --mse-weight $MSE_WEIGHT --save-every $SAVE_EVERY --budget-min $(( $(mins_until $END_CT) - 12 )) ${EXTRA:-} || exit 13
trap - EXIT
[ -n "${NO_RELEASE:-}" ] && { sched "router KD run $TAG done (claim continues: next ARC-3 job chained)"; exit 0; }
release "done; $(python3 -c "import json; s=json.load(open('$OUT/train/summary.json')); print('held KL %.5f -> %.5f at step %d of %d, stop %s, %d grad tokens' % (s['held_kl_before'], s['held_kl_best'], s['best_step'], s['steps'], s['stop'], s['grad_tokens']))")"
