#!/bin/bash
# keep192 RL resume from step 9 on the GH200 when ARC-3 releases it (coordinator 10-27 ~21:30 CT: ARC-3's milestone run ends
# ~05:45 CT 10-28).  Waits for ARC-3's RELEASE (claimed() false), no arc3-pennyroyal container and an idle GPU, then runs q71 on
# the 10-27 rl/ dir (resumes at adapter_step9) with the 10-27 recipe; STOP_CT 19:40.  Gives up if not started by GIVEUP_CT.
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/fnrl_20261025
RL=/lambda/nfs/east-3/arc2026-drm/runs/fnrl_check_20261027_0750/rl; LOG=/home/ubuntu/runs/q89_k192_resume.txt
ct() { TZ=America/Chicago date '+%F %H:%M'; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
GIVEUP=$(TZ=America/Chicago date -d "${GIVEUP_CT:-tomorrow 12:00}" +%s)
echo "$(ct) waiting for ARC-3 release (give up at $(TZ=America/Chicago date -d @$GIVEUP '+%F %H:%M'))" >> $LOG
while :; do
  [ $(date +%s) -ge $GIVEUP ] && { echo "$(ct) gave up: GPU never freed" >> $LOG; exit 1; }
  if ! claimed && ! sudo -n docker ps --format '{{.Names}}' | grep -q '^arc3-' && \
     [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ]; then break; fi
  sleep 60
done
[ -f $RL/adapter_step9/optimizer.pt ] || { echo "$(ct) no adapter_step9: not starting" >> $LOG; exit 1; }
echo "$(ct) GPU free; starting q71 resume from step $(ls -d $RL/adapter_step* | sed 's/.*step//' | sort -n | tail -1)" >> $LOG
cd $R && exec env RLOUT=$RL SKIPCHECK=1 MASKN=keep192_reapsum_tau STOP_CT=19:40 STEPS=40 SAVE=1 LANES=64 TPS=8 PGTOK=headtail PGMAX=16384 \
  REWARD=correct_len TRAINGROUPS=mixed SAMPLER=weighted COOLDOWN=3 PAIREDSTOP=0 ESTOP=0 BASERATES=$R/base_rates.json FULLCHECK=0 \
  bash q71_fnrl_check.sh >> $LOG 2>&1
