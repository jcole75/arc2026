#!/usr/bin/env bash
# Candidate policy; supply challenge, output, runtime binary and endpoint flags.
# Does not start a server or alter any frozen run. 1200s includes both stages.
set -Eeuo pipefail
script_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 "$script_root/run_nvarc_opencode_fallback.py" \
  --single-code-only --airv-mode single --prompt-only-test-inputs \
  --disable-runtime-recovery --disable-direct-candidates \
  --code-delivery-reserve-seconds 360 --stage-timeout 1200 \
  --context-size 65536 --output-limit 32768 --opencode-variant xhigh \
  --stop-on-training-pass --detailed-training-feedback \
  --concurrency 4 "$@"
