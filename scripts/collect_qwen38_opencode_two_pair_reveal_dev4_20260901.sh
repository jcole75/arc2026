#!/usr/bin/env bash
set -euo pipefail

export HOST=ubuntu@192.222.56.189
export UNIT=arc-gh200b-qwen38-opencode-two-pair-reveal-dev4-20260901.service
export REMOTE=/home/ubuntu/arc2026/eval_out/qwen38_opencode_two_pair_reveal_dev4_gh200b_20260901
export DEST=/media/jcole75/8T/arc2026-runs/qwen38_opencode_two_pair_reveal_dev4_gh200b_20260901
export PLAN_FILE=/home/jcole75/arc2026/docs/experiments/qwen38_opencode_two_pair_reveal_dev4_plan_20260901.json
export LAUNCH_FILE=/home/jcole75/arc2026/scripts/launch_gh200b_qwen38_opencode_two_pair_reveal_dev4_20260901.sh

exec /home/jcole75/arc2026/scripts/collect_qwen38_opencode_stateful_reveal_balanced4_gh200b_20260901.sh
