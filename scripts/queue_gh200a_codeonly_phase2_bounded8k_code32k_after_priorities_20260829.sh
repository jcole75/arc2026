#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
inference_predecessor=arc-gh200a-bounded8k-code28k-easy4-after-code30k-20260829.service
opsd=arc-gh200a-after-coverage-pre28k-qwen38-opsd-dev8-20260829.service
submission_marker=$repo/eval_out/kaggle_fp8_production_submission_20260829.json
root=$repo/eval_out/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_holdout15_c8_gh200a_20260829
launcher=$repo/scripts/launch_gh200a_codeonly_phase2_bounded8k_code32k_holdout15_c8_20260829.sh

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "waiting for $inference_predecessor to finish naturally"
while systemctl is-active --quiet "$inference_predecessor"; do sleep 10; done

while :; do
  if [[ -e "$root" ]]; then
    say "Phase-2-only output root already exists; refusing a duplicate launch"
    exit 1
  fi
  if [[ -s "$submission_marker" ]] && systemctl is-active --quiet "$opsd"; then
    say "Kaggle receipt exists; waiting for the higher-priority OPSD screen"
    while systemctl is-active --quiet "$opsd"; do sleep 15; done
    continue
  fi
  if pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py|train_qwen35_arc_opsd_lora.py' \
    | grep -v 'pgrep -af' | grep -q .; then
    say "another evaluator or trainer is active; waiting"
    sleep 10
    continue
  fi
  if ! curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    say "production vLLM is not ready; waiting"
    sleep 10
    continue
  fi
  say "launching matched Phase-2-only bounded8k/code32k holdout15"
  if runuser -u ubuntu -- "$launcher"; then
    exit 0
  fi
  if [[ -e "$root" ]]; then
    say "Phase-2-only launcher created its immutable root but exited nonzero"
    exit 1
  fi
  say "launch raced with another priority transition; retrying"
  sleep 10
done
