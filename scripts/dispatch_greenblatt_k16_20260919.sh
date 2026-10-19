#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jcole75/arc2026
prior=eval_out/qwen27_greenblatt_fulltrain_multiseq4_contract_dev16_20260919_v2
remote=ubuntu@192.222.56.189
opts=(-o BatchMode=yes -o ConnectTimeout=10)
for ((i=0;i<720;i++)); do
 state=$(systemctl --user show arc-greenblatt-contract-repair-v2-20260919.service -p ActiveState --value)
 [[ $state == active || $state == activating || $state == deactivating ]] || break
 sleep 5
done
[[ -f $prior/COMPLETE && ! -f $prior/REPAIR_FAILED ]]
ssh "${opts[@]}" "$remote" 'test -f /lambda/nfs/east-3/arc2026-drm/runs/qwen27_greenblatt_fulltrain_multiseq4_contract_dev16_20260919_v2_server/TERMINAL'
python3 scripts/analyze_arc2_greenblatt_policy_v1.py "$prior"
scp "${opts[@]}" scripts/serve_gh200_qwen27_greenblatt_fulltrain_multiseq_dev16_20260919_contract_k16_v3.sh "$remote:/tmp/serve_greenblatt_k16_v3.sh"
ssh "${opts[@]}" "$remote" 'tmux new-session -d -s greenblatt_k16_v3_20260919 "bash /tmp/serve_greenblatt_k16_v3.sh"'
systemd-run --user --unit=arc-greenblatt-k16-search-v3-20260919 --collect bash /home/jcole75/arc2026/scripts/run_qwen27_greenblatt_fulltrain_multiseq_dev16_20260919_contract_k16_v3.sh
systemd-run --user --unit=arc-greenblatt-k16-finish-v3-20260919 --collect bash /home/jcole75/arc2026/scripts/finish_greenblatt_k16_search_20260919.sh
