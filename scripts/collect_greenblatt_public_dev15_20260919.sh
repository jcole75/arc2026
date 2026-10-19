#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jcole75/arc2026
run_root=eval_out/qwen27_greenblatt_public_dev15_k4_repair_20260919_v1
for ((i=0;i<720;i++)); do
 state=$(systemctl --user show arc-greenblatt-public-dev15-repair-20260919.service -p ActiveState --value)
 if [[ -f $run_root/selection.json ]]; then
  python3 scripts/analyze_arc2_greenblatt_policy_v1.py "$run_root" >/dev/null
 fi
 [[ $state == active || $state == activating || $state == deactivating ]] || break
 sleep 10
done
[[ -f $run_root/COMPLETE && ! -f $run_root/REPAIR_FAILED ]]
python3 scripts/analyze_arc2_greenblatt_policy_v1.py "$run_root"
