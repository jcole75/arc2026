#!/bin/bash
# 10-31 (Jack): stop keep192 RL now; x3 holdout judge (kit eval) on the GH200: step 47, then step 40, keep192, no skip-4, eos bias -3
R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm; LOG=/home/ubuntu/runs/q105_eval.txt
for pid in $(pgrep -f "^bash .*(q93k?_inplace_restart|q90_stop1810|q71_fnrl_check)\.sh"); do kill -KILL $pid 2>/dev/null; done
tmux kill-session -t arc2-fnrl-q104 2>/dev/null; tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 5; done
echo "$(TZ=America/Chicago date '+%F %H:%M:%S') RL stopped (last step $(tail -1 $A/runs/fnrl_k192_from33_20261030/rl/rl_log.jsonl | cut -c1-12))" >> $LOG
KSTEP=40 bash /home/ubuntu/gb300_kit_src/assemble.sh >> $LOG 2>&1
E=/home/ubuntu/gh_eval; rm -rf $E; mkdir -p $E; tar -C $E -xf /home/ubuntu/gb300_kit_out/gb300_kit_step40.tar
cd $E/gb300_kit
for S in 47 40; do
  DOCKER="sudo -n docker" WORK=$A bash kit.sh eval fnrl_k192_from33_20261030 $S 0 EOS=-3 >> $LOG 2>&1
  echo "$(TZ=America/Chicago date '+%F %H:%M:%S') eval step $S done: $(cat $A/evals/fnrl_k192_from33_20261030_s${S}_eos3/summary.json 2>/dev/null | tr -d '\n ')" >> $LOG
done
