#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jcole75/arc2026
run_root=eval_out/qwen27_greenblatt_fulltrain_multiseq16_contract_dev16_20260919_v3
for ((i=0;i<360;i++)); do
 state=$(systemctl --user show arc-greenblatt-k16-search-v3-20260919.service -p ActiveState --value)
 if [[ -f $run_root/search/scored_progress.jsonl ]]; then
  python3 scripts/analyze_arc2_sample_budget_v1.py "$run_root" >/dev/null
 fi
 [[ $state == active || $state == activating || $state == deactivating ]] || break
 sleep 20
done
