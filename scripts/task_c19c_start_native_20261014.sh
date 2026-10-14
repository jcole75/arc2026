#!/bin/bash
# C19c: the queued command cannot run a GPU engine before exact verification.
set -eu
cd /root/task_c10
for ((i=0; i<540; i++)); do
  if [ -f STOP ]; then exit 1; fi
  if [ -f verified_download_receipt.json ]; then break; fi
  if [ -f parallel_transfer_receipt.json ] && grep -q 'failure_unix' parallel_transfer_receipt.json; then
    echo 'C19C_PARALLEL_TRANSFER_FAILED: no engine was started'
    exit 1
  fi
  sleep 15
done
python3 task_c19c_remote_20261014.py verify
exec python3 task_c19c_remote_20261014.py sweep --name C19c_native_bf16_mtp0_off0 --cpu-offload 0 --mtp 0
