#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
predecessor=arc-gh200a-bounded4k-code32k-easy4-c4-20260829.service
launcher=$repo/scripts/launch_gh200a_bounded8k_code30k_easy4_c4_20260829.sh

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "waiting for $predecessor to finish naturally"
while systemctl is-active --quiet "$predecessor"; do sleep 10; done
say "waiting for any evaluator descendant to drain"
while pgrep -af 'run_nvarc_opencode_fallback.py|orchestrate_opencode_experiment_queue.py' \
  | grep -v 'pgrep -af' | grep -q .; do sleep 5; done
say "launching bounded8k/code30k easy4 follow-on"
exec runuser -u ubuntu -- "$launcher"
