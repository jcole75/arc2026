#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "usage: $0 PREDECESSOR_SERVICE LAUNCHER ROOT_SLUG HOST_LABEL OUTPUT_LIMIT STAGE_TIMEOUT" >&2
  exit 2
}

[[ $# -eq 6 ]] || usage
predecessor=$1
launcher=$2
root_slug=$3
host_label=$4
output_limit=$5
stage_timeout=$6
repo=/home/ubuntu/arc2026
root=$repo/eval_out/$root_slug

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "waiting for $predecessor to finish naturally"
while systemctl is-active --quiet "$predecessor"; do sleep 10; done

while :; do
  if [[ -e "$root" ]]; then
    say "timeout-frontier output root already exists; refusing a duplicate launch"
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
  say "launching matched Phase-2-only timeout-frontier holdout15"
  if runuser -u ubuntu -- "$launcher" "$host_label" "$output_limit" "$stage_timeout" "$root_slug"; then
    exit 0
  fi
  if [[ -e "$root" ]]; then
    say "timeout-frontier launcher created its immutable root but exited nonzero"
    exit 1
  fi
  say "launch raced with another transition; retrying"
  sleep 10
done
