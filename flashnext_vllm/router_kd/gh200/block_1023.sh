#!/bin/bash
# ARC-3 GH200 block 10-22 ~21:15 CT -> 10-23 22:00 CT (ARC-2 ceded the night): one claim, one long router-KD run on the base mask.
# Mask KL ladder first (base375 vs REAP ranking with base375's counts, plain W4), then logit-only KD until 21:40 CT (moeprune 10-22: logit-only
# kept improving to 150 steps, 0.00530, while logit+MSE bottomed at 0.00592 @75; accuracy within noise), best-held-KL override saved every 5 steps.
# Run as ubuntu: tmux new -d -s arc3-block 'bash /home/ubuntu/arc3-staged/router-kd/scripts/router_kd/gh200/block_1023.sh'
D=$(dirname "$0")
L="base375=/src/configs/flashnext/prune375nu_arc3_capture_20261018.json reapnu375=/src/configs/flashnext/prune375reapnu_arc3_capture_20261022.json"
LADDER_MASKS="$L" MSE_WEIGHT=0 END_CT="${END_CT:-tomorrow 21:40}" bash $D/kd_run.sh kd-20261023-logit
