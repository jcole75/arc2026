#!/bin/bash
# One-shot copy of b300_pull.sh for a last-chance pull at 02:57 CT (steps that land between 02:45 and 03:04), then a q98 pass.
# 10-31 B300 lease (ends 03:04 CT, disk wiped at return): every EVERY min and at FINAL (CT), run pack.sh on the B300 and pull
# out/return_*.tar + work/evals/ (summaries, records; no merged overlays) to the GH200; the q98 backup then carries them off Lambda.
set -u
H=ubuntu@204.52.23.16; K=/mnt/nvme/arc/gb300_kit; D=/lambda/nfs/east-3/arc2026-drm/runs/b300_20261031; LOG=$D/pull.txt
SSH="ssh -i $HOME/.ssh/id_ed25519_b300 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=30"
EVERY=100000; FINAL=$(TZ=America/Chicago date -d "${FINAL:-02:57}" +%s); [ $FINAL -lt $(date +%s) ] && FINAL=$((FINAL + 86400))
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
mkdir -p $D/out $D/evals
pull() {
  $SSH $H "cd $K && bash pack.sh 2>&1 | tail -12" </dev/null >> $LOG 2>&1
  rsync -a -e "$SSH" --include 'return_*.tar' --exclude '*' $H:$K/out/ $D/out/ >> $LOG 2>&1
  rsync -a -e "$SSH" --exclude 'merged.safetensors*' --exclude traces $H:$K/work/evals/ $D/evals/ >> $LOG 2>&1
  rsync -a -e "$SSH" --include '*/' --include 'kit.txt' --include 'LINE_ENV' --include 'GPU' --include 'run_all.txt' --exclude '*' \
    $H:$K/work/runs/ $D/runs/ >> $LOG 2>&1
  echo "$(ct) pulled: $(ls $D/out | wc -l) tars ($(du -sh $D/out | cut -f1)), evals $(ls $D/evals | tr '\n' ' ')" >> $LOG
}
echo "$(ct) armed: every $EVERY min, final at $(TZ=America/Chicago date -d @$FINAL '+%H:%M') CT" >> $LOG
next=$(( $(date +%s) + EVERY * 60 ))
while [ $(date +%s) -lt $FINAL ]; do
  [ $(date +%s) -ge $next ] && { pull; next=$(( $(date +%s) + EVERY * 60 )); }
  sleep 60; done
pull; echo "$(ct) final pull done" >> $LOG
bash /home/ubuntu/arc2026-staged/fnrl_20261025/q98_backup.sh b300_last_$(date +%H%M) >> $LOG 2>&1   # last-chance pull at 02:57 (lease ends 03:04)
