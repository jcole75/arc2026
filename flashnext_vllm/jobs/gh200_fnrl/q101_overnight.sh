#!/bin/bash
# 10-31 overnight (Jack: GH200 RL on whichever model the x3 evals favour, then hand to ARC-3): after the screen's stage 2 ends
# (q100 logs "stage 2 done"), remove the screen server and start RL with today's cap-penalty recipe + PASSK=2 (the pass@k fix) on the
# extended pool if the merge wrote it (pool_nvarc.json etc. in $R), else the old pool.  usage: bash q101_overnight.sh [k192|k256]
# Without an argument the model is read from $S/rl_choice (one word, k192 or k256) when stage 2 ends; if it is not there 30 min later,
# k256 (the entry's model; the x3 holdout favoured keep256 26 vs 19 of 47 on 10-30).
#   k192: keep192 from the from-33 run's step 40, in a new dir (the from-33 dir stays the GB300 seed), no skip-4, gate skipped (same stack)
#   k256: Son's keep256_reap from a fresh adapter with the entry's skip-4, tolerant gate first
# No schedule line (the 10-30 07:32 ARC-2 claim stands); the morning stop + RELEASE are separate.
set -u
M=${1:-}; R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm; S=/home/ubuntu/rl_screen_20261030
LOG=/home/ubuntu/runs/q101_overnight.txt; ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
echo "$(ct) armed (${M:-rl_choice}): waiting for the screen's stage 2 to end" >> $LOG
until grep -q "stage 2 done" $S/q100.txt; do sleep 30; done
if [ -z "$M" ]; then for i in $(seq 60); do [ -s $S/rl_choice ] && break; sleep 30; done; M=$(tr -dc 'k0-9' < $S/rl_choice 2>/dev/null); fi
case "$M" in k192|k256) ;; *) echo "$(ct) no valid rl_choice ('$M'): k256" >> $LOG; M=k256;; esac
tmux kill-session -t arc2-screen 2>/dev/null; sudo -n docker rm -f arc2-screen-serve >/dev/null 2>&1
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 5; done
POOLENV=""; [ -f $R/pool_nvarc.json ] && [ -f $R/base_rates_nvarc.json ] && \
  POOLENV="POOLF=$R/pool_nvarc.json XCH=$R/synth_pool_nvarc_challenges.json XSOL=$R/synth_pool_nvarc_solutions.json BASERATES=$R/base_rates_nvarc.json"
echo "$(ct) screen server removed; pool: ${POOLENV:-old pool}" >> $LOG
mkdir -p $R/pending_q101; cp $R/q71_fnrl_check.sh $R/pending_q101/   # q93 stages P (q71 with PASSK/POOLF) before launching
COMMON="FRESH=1 P=$R/pending_q101 LOG=/home/ubuntu/runs/q101_rl.txt WAITSESS=arc2-fnrl-q101 ENDSPEC='2026-11-03 08:00' STOP_CT='2026-11-03 08:00' \
  RETRY_UNTIL='2026-11-03 08:00' STEPMIN=84 STEPS=200 ATTEMPTS=1000 LR=5e-6 LENSOFT=32768 CAPPEN=0.5 PASSK=2 $POOLENV"
if [ $M = k192 ]; then
  SRC=$A/runs/fnrl_k192_from33_20261030/rl; RL=$A/runs/fnrl_k192_passk_20261031/rl; mkdir -p $RL
  [ -f $RL/rl_log.jsonl ] || { for d in $SRC/adapter_step*; do k=${d##*step}; mkdir -p $RL/adapter_step$k; cp $d/groups.jsonl $RL/adapter_step$k/ 2>/dev/null; done
    cp $SRC/adapter_step40/{adapter.safetensors,adapter.json,optimizer.pt} $RL/adapter_step40/; cp $SRC/rl_log.jsonl $SRC/autotune_state.json $RL/; }
  CMD="RL=$RL NAME0=fnrl_k192_passk_20261031 $COMMON RUNENV='AUTOTUNE=$R/autotune_candidates_20261028b.json ATSAMPLES=2' bash $R/q93_inplace_restart.sh"
else
  RL=$A/runs/fnrl_k256p_20261031/rl; mkdir -p $RL
  CMD="RL=$RL NAME0=fnrl_k256p_20261031 MASKN=keep256_reap SKIPCHECK=0 SERVE_ENV='ARC2_FNX_SKIP_EXPERTS=4 ARC2_FNX_SKIP_MIN_ROWS=8' SEGTOK=8192 CHUNK=8192 $COMMON RUNENV= bash $R/q93_inplace_restart.sh"
fi
tmux new-session -d -s arc2-fnrl-q101 "$CMD"
echo "$(ct) launched $M RL in $RL (tmux arc2-fnrl-q101): $CMD" >> $LOG
