#!/bin/bash
# 10-31 05:15 (Jack: a fresh keep256 adapter cannot gain in the time left): containers of the stopped keep256 PASSK run removed,
# keep192 resumed in fnrl_k192_from33_20261030 from adapter_step40 (recipe of steps 34-40, no skip-4, PASSK off) on the extended pool
# with the k192-measured base_rates_nvarc.json and COOLDOWN=1000.
R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 5; done
tmux new-session -d -s arc2-fnrl-q103 "RL=$A/runs/fnrl_k192_from33_20261030/rl NAME0=fnrl_k192_from33_20261030 FRESH=1 SKIPCHECK=1 P=$R/pending_q101 \
  LOG=/home/ubuntu/runs/q103_rl.txt WAITSESS=arc2-fnrl-q103 ENDSPEC='2026-11-03 08:00' STOP_CT='2026-11-03 08:00' RETRY_UNTIL='2026-11-03 08:00' \
  STEPMIN=84 STEPS=200 ATTEMPTS=1000 LR=5e-6 LENSOFT=32768 CAPPEN=0.5 PASSK=0 COOLDOWN=1000 POOLF=$R/pool_nvarc.json \
  XCH=$R/synth_pool_nvarc_challenges.json XSOL=$R/synth_pool_nvarc_solutions.json BASERATES=$R/base_rates_nvarc.json \
  RUNENV='AUTOTUNE=$R/autotune_candidates_20261028b.json ATSAMPLES=2' bash $R/q93k_inplace_restart.sh"
