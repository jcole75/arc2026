#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
  echo "usage: $0 LONG_FINAL_VERIFICATION CHALLENGES RUN_DIR" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${NVARC_PRIVATE_PYTHON:-${REPO_ROOT}/.venv/bin/python3}"
VERIFICATION="$(realpath "$1")"
CHALLENGES="$(realpath "$2")"
RUN_DIR="$(realpath -m "$3")"
GENERIC_RUNNER="${SCRIPT_DIR}/run_nvarc_qwen2b_private_prediction.sh"

export VERIFICATION
mapfile -t recipe < <("${PYTHON}" - <<'PY'
import json, os
from pathlib import Path

verification=json.loads(Path(os.environ["VERIFICATION"]).read_text())
if verification.get("status") not in {"verified", "verified_complete"}:
    raise SystemExit("long verification is not complete")
selection=verification.get("private_selection") or {}
if selection.get("selection_uses_private_labels") is not False:
    raise SystemExit("private recipe lacks the development-only selection receipt")
recipe=selection.get("recipe") or {}
implementation=selection.get("implementation") or {}
keys=(
    "model", "model_manifest_sha256", "conditioning_mode",
    "conditioning_projection", "conditioning_projection_sha256",
    "train_batch_size", "decode_batch_size", "lora_learning_rate",
    "prompt_learning_rate", "prompt_steps",
)
values=[recipe.get(key) for key in keys]
values.extend((implementation.get("runner_sha256"),))
if any(value is None for index,value in enumerate(values) if index not in {3,4}):
    raise SystemExit("private recipe is incomplete")
for value in values:
    text="" if value is None else str(value)
    if "\n" in text or "\r" in text:
        raise SystemExit("private recipe contains an unsafe newline")
    print(text)
PY
)

if (( ${#recipe[@]} != 11 )); then
  echo "private recipe field count drift" >&2
  exit 2
fi

MODEL=${recipe[0]}
EXPECTED_MODEL_MANIFEST_SHA=${recipe[1]}
MODE=${recipe[2]}
PROJECTION=${recipe[3]}
EXPECTED_PROJECTION_SHA=${recipe[4]}
export NVARC_PRIVATE_TRAIN_BATCH_SIZE=${recipe[5]}
export NVARC_PRIVATE_DECODE_BATCH_SIZE=${recipe[6]}
export NVARC_PRIVATE_LORA_LR=${recipe[7]}
export NVARC_PRIVATE_PROMPT_LR=${recipe[8]}
export NVARC_PRIVATE_PROMPT_STEPS=${recipe[9]}
EXPECTED_RUNNER_SHA=${recipe[10]}

actual_manifest_sha="$(sha256sum "${MODEL}/SHA256_MANIFEST.json" | awk '{print $1}')"
actual_runner_sha="$(sha256sum "${GENERIC_RUNNER}" | awk '{print $1}')"
if [[ "${actual_manifest_sha}" != "${EXPECTED_MODEL_MANIFEST_SHA}" ]]; then
  echo "selected model manifest hash mismatch" >&2
  exit 3
fi
if [[ "${actual_runner_sha}" != "${EXPECTED_RUNNER_SHA}" ]]; then
  echo "selected private runner hash mismatch" >&2
  exit 3
fi

args=("${CHALLENGES}" "${MODEL}" "${RUN_DIR}" "${MODE}")
if [[ "${MODE}" == fresh-projected ]]; then
  if [[ -z "${PROJECTION}" || -z "${EXPECTED_PROJECTION_SHA}" ]]; then
    echo "selected projected recipe lacks a projection receipt" >&2
    exit 3
  fi
  actual_projection_sha="$(sha256sum "${PROJECTION}" | awk '{print $1}')"
  if [[ "${actual_projection_sha}" != "${EXPECTED_PROJECTION_SHA}" ]]; then
    echo "selected conditioning projection hash mismatch" >&2
    exit 3
  fi
  args+=("${PROJECTION}")
elif [[ -n "${PROJECTION}" || -n "${EXPECTED_PROJECTION_SHA}" ]]; then
  echo "selected non-projected recipe unexpectedly carries a projection" >&2
  exit 3
fi

export NVARC_PRIVATE_SELECTION_VERIFICATION="${VERIFICATION}"
export NVARC_PRIVATE_SELECTION_RUNNER="$(realpath "${BASH_SOURCE[0]}")"
exec "${GENERIC_RUNNER}" "${args[@]}"
