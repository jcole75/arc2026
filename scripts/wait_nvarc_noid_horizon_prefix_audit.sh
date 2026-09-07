#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 SHORT_RUN_DIR LONG_RUN_DIR OUTPUT" >&2
  exit 2
fi

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SHORT_RUN_DIR=$(realpath "$1")
LONG_RUN_DIR=$(realpath -m "$2")
OUTPUT=$(realpath -m "$3")
PYTHON=${REPO}/.venv/bin/python3
AUDITOR=${REPO}/scripts/audit_nvarc_noid_horizon_prefix.py

while true; do
  for run_dir in "${SHORT_RUN_DIR}" "${LONG_RUN_DIR}"; do
    if [[ -f "${run_dir}/FAILED" ]]; then
      echo "run failed before horizon audit: ${run_dir}" >&2
      exit 1
    fi
  done
  if [[ -f "${SHORT_RUN_DIR}/COMPLETE" &&
        -f "${SHORT_RUN_DIR}/prediction_audit.json" &&
        -f "${LONG_RUN_DIR}/COMPLETE" &&
        -f "${LONG_RUN_DIR}/prediction_audit.json" ]]; then
    break
  fi
  sleep 20
done

env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
  "${PYTHON}" "${AUDITOR}" --short-dir "${SHORT_RUN_DIR}" \
  --long-dir "${LONG_RUN_DIR}" --output "${OUTPUT}"

[[ -s "${OUTPUT}" ]]
echo "exact no-ID horizon-prefix audit complete: ${OUTPUT}"
