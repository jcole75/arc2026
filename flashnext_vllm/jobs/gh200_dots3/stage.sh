#!/bin/bash
# Stage the dots3 REAP capture on the GH200 (run locally after flashnext_vllm/jobs/fnx_acc/make_job.py has built the plugin wheel)
set -eu
H=ubuntu@192.222.56.189; R=/home/ubuntu/arc2026-staged/dots3_reap
ROOT=$(cd "$(dirname "$0")/../.." && pwd); REPO=$(dirname "$ROOT"); J=$ROOT/jobs/fnx_acc/_job
unzip -l $J/arc2_fnx_plugins-*.whl | grep -q dots3 || true
ssh $H "mkdir -p $R"
rsync -a $J/arc2_fnx_plugins-*.whl $ROOT/arc2vllm/reap_score.py $ROOT/arc2vllm/make_reap_masks.py $ROOT/arc2vllm/make_uneven_masks.py \
  $ROOT/arc2vllm/prune_experts.py $ROOT/arc2vllm/safetensors_raw.py $ROOT/arc2vllm/depth_load.py $ROOT/arc2vllm/convert_fp8_moe_to_wna16.py \
  $ROOT/jobs/fnx_reap/reap_targets.json $REPO/scripts/direct_arm.py $REPO/scripts/arcprize_system_prompt.txt \
  $REPO/data/arc-agi-2_training_challenges.json $(dirname "$0")/*.sh $(dirname "$0")/*.py $H:$R/
echo staged to $H:$R
