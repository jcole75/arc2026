#!/bin/bash
# Final pool merge for the overnight RL (10-31): runs the moment q100 logs "stage 2 done" (before q101's RL server is up and fn_rl
# reads the pool): stage-2 rates (n=4) first, stage-1 rates (n=2) as the fallback for solved-once outputs stage 2 did not finish,
# then the NVARC band; exclusions + family caps as in build_pool.py.  Overwrites $R/pool_nvarc.json etc.
S=/home/ubuntu/rl_screen_20261030; R=/home/ubuntu/arc2026-staged/fnrl_20261025
until grep -q "stage 2 done" $S/q100.txt; do sleep 2; done
mkdir -p $S/pool_final
python3 $S/build_pool.py --staged $R --tag nvarc --new-challenges $S/screen2_challenges.json $S/nvarc/challenges.json \
  --new-solutions $S/forge_screen_solutions.json $S/arc2train_hard_solutions.json $S/nvarc/solutions.json \
  --new-base $S/base_rates_screen2.json $S/base_rates_stage1.json $S/nvarc/base_rates.json --out $S/pool_final >> $S/q100.txt 2>&1 \
  && cp $S/pool_final/*.json $R/ && echo "$(TZ=America/Chicago date '+%F %H:%M:%S') final merge (stage 2 + stage-1 fallback + NVARC) staged" >> $S/q100.txt
