#!/bin/bash
# 10-31 (Jack/Lattice): x3 holdout28 judge on the UNPRUNED hybrid (all 512 experts, bf16 dense, PLE + engram CPU offload, fp8 KV, no
# skip-4, no adapter, eos -3) on the GH200, beside keep256 23 / keep192 19 from the same judge
A=/lambda/nfs/east-3/arc2026-drm; LOG=/home/ubuntu/runs/q108_unpruned.txt
sudo -n docker ps -q | grep -q . && { echo "containers running; not starting" >> $LOG; exit 1; }
cd /home/ubuntu/gh_eval/gb300_kit
DOCKER="sudo -n docker" WORK=$A UTIL=${UTIL:-0.92} bash kit.sh eval unpruned 0 0 MODEL=full EOS=-3 >> $LOG 2>&1
echo "$(TZ=America/Chicago date '+%F %H:%M:%S') done: $(cat $A/evals/unpruned_s0_eos3/summary.json 2>/dev/null | tr -d '\n ')" >> $LOG
