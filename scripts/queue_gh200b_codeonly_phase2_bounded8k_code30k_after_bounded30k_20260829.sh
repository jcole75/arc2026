#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
predecessor=arc-gh200b-bounded8k-code30k-holdout15-after-code32k-20260829.service
launcher=$repo/scripts/launch_gh200b_codeonly_phase2_bounded8k_code30k_holdout15_c8_20260829.sh

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "waiting for $predecessor to finish naturally"
while systemctl is-active --quiet "$predecessor"; do sleep 10; done
say "waiting for any evaluator descendant to drain"
while pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py' \
  | grep -v 'pgrep -af' | grep -q .; do sleep 5; done
say "launching matched Phase-2-only bounded8k/code30k holdout15"
exec runuser -u ubuntu -- "$launcher"
