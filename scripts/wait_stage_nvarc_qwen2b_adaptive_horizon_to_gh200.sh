#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/jcole75/arc2026
PYTHON=${REPO}/.venv/bin/python3
BASE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
BASELINE=${BASE}/groupwise_shared_airv128_group30_scaled_horizons_v128_db64_r16/verification.json
ID_ROOT=${BASE}/factorized_group30_refined_horizon_s80_s96_s128_v128_db64_r16
ID_ADAPTIVE_ROOT=${BASE}/factorized_group30_adaptive_horizon_s160_s192_s256_ps8_v128_db64_r16
NOID_LOCAL=${BASE}/noid_horizon_group30_upper_s256_s512_s1024_airv128_gh200b_mirror
NOID_REMOTE_HOST=ubuntu@192.222.51.78
NOID_REMOTE=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903/runs/noid_horizon_group30_upper_s256_s512_s1024_airv128_gh200b
NOID_ADAPTIVE_LOCAL=${BASE}/noid_horizon_group30_adaptive_s2048_s4096_airv128_gh200b_mirror
NOID_ADAPTIVE_REMOTE=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903/runs/noid_horizon_group30_adaptive_s2048_s4096_airv128_gh200b
OUTPUT=${BASE}/independent_groupwise_horizon_selection_v1.json
SELECTOR=${REPO}/scripts/select_nvarc_qwen2b_independent_groupwise_horizons.py
DESTINATION=ubuntu@192.222.56.189
DESTINATION_DIR=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903/receipts/groupwise_horizon

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "${NOID_REMOTE_HOST}" \
  "test -f '${NOID_REMOTE}/VERIFY_COMPLETE'"; do
  sleep 30
done
while [[ ! -f "${ID_ROOT}/VERIFY_COMPLETE" ]]; do
  [[ ! -f "${ID_ROOT}/FAILED" ]]
  sleep 30
done
selector_id_adaptive_args=()
id_selected=$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_arm"])' "${ID_ROOT}/verification.json")
if [[ ${id_selected} == factorized_lora2e3_plr3e2_ps8_s128 ]]; then
  while [[ ! -f "${ID_ADAPTIVE_ROOT}/VERIFY_COMPLETE" ]]; do
    [[ ! -f "${ID_ADAPTIVE_ROOT}/FAILED" ]]
    sleep 30
  done
  selector_id_adaptive_args=(--id-adaptive-root "${ID_ADAPTIVE_ROOT}")
fi

mkdir -p "${NOID_LOCAL}"
rsync -a --delete "${NOID_REMOTE_HOST}:${NOID_REMOTE}/" "${NOID_LOCAL}/"
selector_adaptive_args=()
extension=$("${PYTHON}" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["endpoint_extension_required"]).lower())' "${NOID_LOCAL}/verification.json")
if [[ ${extension} == true ]]; then
  while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "${NOID_REMOTE_HOST}" \
    "test -f '${NOID_ADAPTIVE_REMOTE}/VERIFY_COMPLETE'"; do
    sleep 30
  done
  mkdir -p "${NOID_ADAPTIVE_LOCAL}"
  rsync -a --delete "${NOID_REMOTE_HOST}:${NOID_ADAPTIVE_REMOTE}/" "${NOID_ADAPTIVE_LOCAL}/"
  selector_adaptive_args=(--noid-adaptive-root "${NOID_ADAPTIVE_LOCAL}")
fi

set +e
"${PYTHON}" "${SELECTOR}" \
  --baseline-verification "${BASELINE}" \
  --noid-upper-root "${NOID_LOCAL}" \
  "${selector_adaptive_args[@]}" \
  --id-refined-root "${ID_ROOT}" \
  "${selector_id_adaptive_args[@]}" \
  --output "${OUTPUT}"
selection_status=$?
set -e
if [[ ${selection_status} -eq 3 ]]; then
  touch "${BASE}/INDEPENDENT_GROUPWISE_HORIZON_EXTENSION_REQUIRED"
  echo "At least one independent horizon remains unbracketed; refusing transfer."
  exit 0
fi
[[ ${selection_status} -eq 0 ]]
"${PYTHON}" -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="verified" and x["no_id"]["endpoint_bracketed"] and x["fresh_id"]["endpoint_bracketed"]' "${OUTPUT}"

selection_sha=$(sha256sum "${OUTPUT}" | awk '{print $1}')
ssh -o BatchMode=yes "${DESTINATION}" "mkdir -p '${DESTINATION_DIR}'"
rsync -a "${OUTPUT}" "${DESTINATION}:${DESTINATION_DIR}/selection.json.tmp"
ssh -o BatchMode=yes "${DESTINATION}" \
  "test \"\$(sha256sum '${DESTINATION_DIR}/selection.json.tmp' | awk '{print \$1}')\" = '${selection_sha}' && mv '${DESTINATION_DIR}/selection.json.tmp' '${DESTINATION_DIR}/selection.json' && touch '${DESTINATION_DIR}/TRANSFER_COMPLETE'"
touch "${BASE}/INDEPENDENT_GROUPWISE_HORIZON_TRANSFER_COMPLETE"
echo "Transferred independently bracketed no-ID/fresh-ID horizon receipt ${selection_sha}."
