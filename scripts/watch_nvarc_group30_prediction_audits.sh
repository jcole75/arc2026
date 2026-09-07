#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 RUN_ROOT CHALLENGES" >&2
  exit 2
fi

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUN_ROOT=$(realpath "$1")
CHALLENGES=$(realpath "$2")
PYTHON=${REPO}/.venv/bin/python3
AUDITOR=${REPO}/scripts/audit_nvarc_qwen_prediction_only.py
SUMMARIZER=${REPO}/scripts/summarize_nvarc_prediction_only_frontier.py
CONFIG=${RUN_ROOT}/frontier_config.json

[[ -f "${CONFIG}" ]] || { echo "missing frontier config: ${CONFIG}" >&2; exit 1; }
[[ -f "${CHALLENGES}" ]] || { echo "missing challenges: ${CHALLENGES}" >&2; exit 1; }

mapfile -t ARMS < <("${PYTHON}" -c \
  'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["recipes"]))' "${CONFIG}")
[[ ${#ARMS[@]} -gt 0 ]] || { echo "frontier has no arms" >&2; exit 1; }

while true; do
  pending=0
  changed=0
  for arm in "${ARMS[@]}"; do
    run_dir=${RUN_ROOT}/${arm}
    audit=${run_dir}/prediction_audit.json
    if [[ -f "${run_dir}/FAILED" ]]; then
      echo "arm failed before audit: ${arm}" >&2
      exit 1
    fi
    if [[ -f "${run_dir}/COMPLETE" ]]; then
      if [[ ! -f "${audit}" ]]; then
        env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
          "${PYTHON}" "${AUDITOR}" --run-dir "${run_dir}" \
          --challenges "${CHALLENGES}" --output "${audit}"
        changed=1
      fi
    else
      pending=$((pending + 1))
    fi
  done

  if (( changed )); then
    env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH \
      "${PYTHON}" "${SUMMARIZER}" --root "${RUN_ROOT}" \
      --output "${RUN_ROOT}/prediction_progress.json"
  fi
  if (( pending == 0 )); then
    echo "all ${#ARMS[@]} arms have prediction-only audits"
    exit 0
  fi
  sleep 20
done
