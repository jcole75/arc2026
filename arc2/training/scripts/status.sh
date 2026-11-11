#!/usr/bin/env bash
# One-page status of all running training/bench work.
# Usage: ./scripts/status.sh
set +e

echo "================================================================="
echo "  ARC-AGI-2 status @ $(date '+%H:%M:%S %Z')"
echo "================================================================="

echo ""
echo "── Local 4090 ──"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1
echo "GPU procs:"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1 | tail +2

echo ""
echo "── DGX Spark gx10-a108 ──"
ssh -o ConnectTimeout=3 gx10-a108.tail57a229.ts.net "
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1
echo 'training procs:'
ps aux | grep -E 'train_sft' | grep -v grep | awk '{print \$2, \$10, \$11, \$12, \$13}' | head -3
" 2>&1 | head -10

echo ""
echo "── Bench candidates (latest 5) ──"
for f in $(ls -t /home/son/GitHub/autoresearch-arena/arc2/bench/results/*/T*.json 2>/dev/null | head -5); do
    name=$(basename $(dirname $f))
    tier=$(basename $f .json)
    echo "  $name [$tier]"
    grep -E '"cand_pct"|"paired_delta_pp"' $f 2>/dev/null | sed 's/^/    /'
done

echo ""
echo "── Latest training log tail (Spark) ──"
ssh -o ConnectTimeout=3 gx10-a108.tail57a229.ts.net "ls -t /tmp/sft_*_spark.log 2>/dev/null | head -1 | xargs tail -c 400 2>/dev/null | tail -3" 2>&1 | head -3

echo ""
echo "── SFT checkpoints on Spark ──"
ssh -o ConnectTimeout=3 gx10-a108.tail57a229.ts.net "ls /home/son/arc2/training/checkpoints/ 2>/dev/null" 2>&1 | head -5

echo "================================================================="
