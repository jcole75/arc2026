#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jcole75/arc2026
prior=eval_out/qwen27_greenblatt_public_dev15_k4_repair_20260919_v1
for ((i=0;i<360;i++)); do
  [[ ! -f $prior/REPAIR_FAILED && ! -f $prior/FAILED ]] || exit 70
  if [[ -f $prior/COMPLETE ]]; then
    ssh -o BatchMode=yes -o ConnectTimeout=10 ubuntu@192.222.56.189 'test -f /lambda/nfs/east-3/arc2026-drm/runs/qwen27_greenblatt_public_dev15_k4_repair_20260919_v1_server/TERMINAL'
    exec bash scripts/run_greenblatt_public_direct_repair_20260919.sh
  fi
  state=$(systemctl --user show arc-greenblatt-public-dev15-repair-20260919.service -p ActiveState --value)
  [[ $state == active || $state == activating || $state == deactivating ]] || exit 71
  sleep 10
done
exit 72
