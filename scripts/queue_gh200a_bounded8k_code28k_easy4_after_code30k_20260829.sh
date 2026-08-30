#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
predecessor=arc-gh200a-bounded8k-code30k-easy4-after-bounded4k-20260829.service
submission_marker=$repo/eval_out/kaggle_fp8_production_submission_20260829.json
launcher=$repo/scripts/launch_gh200a_bounded8k_code28k_easy4_c4_20260829.sh

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "waiting for $predecessor to finish naturally"
while systemctl is-active --quiet "$predecessor"; do sleep 5; done
say "waiting for any evaluator descendant to drain"
while pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py' \
  | grep -v 'pgrep -af' | grep -q .; do sleep 2; done
if [[ -s "$submission_marker" ]]; then
  say "verified Kaggle receipt exists; yielding GPU to the queued OPSD screen"
  exit 0
fi
say "Kaggle receipt is still pending; launching matched bounded8k/code28k no-idle arm"
exec runuser -u ubuntu -- "$launcher"
