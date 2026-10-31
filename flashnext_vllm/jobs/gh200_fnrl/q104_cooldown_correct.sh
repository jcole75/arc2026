#!/bin/bash
# 10-31: restart the keep192 continuation (fnrl_k192_from33_20261030) at its next step boundary with --cooldown-on correct, so an
# output whose group came out all right or all wrong is not drawn again (COOLDOWN=1000). With correct_len the shaped rewards of an
# all-correct group still differ by length, so the shaped zero-variance rule almost never fired (3 outputs in 40 steps; 29 by correctness).
R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm
tmux new-session -d -s arc2-fnrl-q104 "RL=$A/runs/fnrl_k192_from33_20261030/rl NAME0=fnrl_k192_from33_20261030 SKIPCHECK=1 P=$R/pending_q101 \
  LOG=/home/ubuntu/runs/q104_rl.txt WAITSESS=arc2-fnrl-q104 ENDSPEC='2026-11-03 08:00' STOP_CT='2026-11-03 08:00' RETRY_UNTIL='2026-11-03 08:00' \
  STEPMIN=84 STEPS=200 ATTEMPTS=1000 LR=5e-6 LENSOFT=32768 CAPPEN=0.5 PASSK=0 COOLDOWN=1000 COOLDOWN_ON=correct POOLF=$R/pool_nvarc.json \
  XCH=$R/synth_pool_nvarc_challenges.json XSOL=$R/synth_pool_nvarc_solutions.json BASERATES=$R/base_rates_nvarc.json \
  RUNENV='AUTOTUNE=$R/autotune_candidates_20261028b.json ATSAMPLES=2' bash $R/q93k_inplace_restart.sh"
