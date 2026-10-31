#!/bin/bash
# 10-31 async test 3 (Lattice): test 2's run dir again, the 4 claimed v47 groups moved back to ready/, trainer resumed from the step-47
# copy with --max-window 8192 (4096 once if 8192 still runs out of memory), 3 updates; the generator's live arc_load per version is logged.
O=/lambda/nfs/east-3/arc2026-drm/runs/async_test2_20261031; LOG=$O/test3.txt
for W in 8192 4096; do
  sudo -n docker rm -f arc2-async-serve arc2-async-train arc2-async-gen >/dev/null 2>&1
  sudo -n rm -f $O/q/STOP; for d in $O/q/claimed/rank*/step*; do [ -d $d ] && sudo -n mv $d/*.json $O/q/ready/ && sudo -n rmdir $d; done   # the queue is root-owned (containers)
  mv $O/fn_rl.log $O/fn_rl_prev_$(date +%H%M%S).log 2>/dev/null; mv $O/gen.log $O/gen_prev_$(date +%H%M%S).log 2>/dev/null
  echo "$(TZ=America/Chicago date '+%F %H:%M:%S') max-window $W: $(ls $O/q/ready | wc -l) groups in ready/" >> $LOG
  TESTNAME=async_test2_20261031 LANES=8 MAXTOK=16384 ASTALE=4 AGROUPS=4 STEPS=50 MAXWIN=$W bash /home/ubuntu/arc2026-staged/fnrl_20261025/q106_async_test.sh
  grep -q "OutOfMemoryError" $O/fn_rl.log || { echo "$(TZ=America/Chicago date '+%F %H:%M:%S') max-window $W: trainer ended without OOM" >> $LOG; break; }
  echo "$(TZ=America/Chicago date '+%F %H:%M:%S') max-window $W: OOM" >> $LOG
done
sudo -n docker rm -f arc2-async-serve arc2-async-gen >/dev/null 2>&1
