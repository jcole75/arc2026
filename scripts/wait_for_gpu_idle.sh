#!/usr/bin/env bash
set -euo pipefail

required_checks="${1:-3}"
interval_seconds="${2:-30}"

if ! [[ "$required_checks" =~ ^[1-9][0-9]*$ ]]; then
  echo "required_checks must be a positive integer" >&2
  exit 2
fi
if ! [[ "$interval_seconds" =~ ^[1-9][0-9]*$ ]]; then
  echo "interval_seconds must be a positive integer" >&2
  exit 2
fi

idle_checks=0
while (( idle_checks < required_checks )); do
  if process_ids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null)"; then
    if [[ "$process_ids" =~ [0-9] ]]; then
      idle_checks=0
    else
      (( idle_checks += 1 ))
      echo "[gpu-idle] clear check $idle_checks/$required_checks" >&2
    fi
  else
    idle_checks=0
    echo "[gpu-idle] nvidia-smi unavailable; treating GPU as busy" >&2
  fi
  if (( idle_checks < required_checks )); then
    sleep "$interval_seconds"
  fi
done
