#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
predecessor=arc-gh200b-medium-toolfirst12k-production-proxy-after-bounded30k-20260829.service
launcher=$repo/scripts/launch_gh200b_codeonly_phase2_bounded8k_code30k_holdout15_c8_20260829.sh
root=$repo/eval_out/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code30k_holdout15_c8_gh200b_20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "waiting for $predecessor to finish naturally"
while systemctl is-active --quiet "$predecessor"; do sleep 10; done

while :; do
  if [[ -e "$root" ]]; then
    say "code-only 30K output root already exists; refusing a duplicate launch"
    exit 1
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
  say "launching matched Phase-2-only bounded8k/code30k holdout15"
  exec runuser -u ubuntu -- "$launcher"
done
