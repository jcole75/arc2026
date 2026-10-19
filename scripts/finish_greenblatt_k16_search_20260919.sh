#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jcole75/arc2026
run_root=eval_out/qwen27_greenblatt_fulltrain_multiseq16_contract_dev16_20260919_v3
server_root=/lambda/nfs/east-3/arc2026-drm/runs/qwen27_greenblatt_fulltrain_multiseq16_contract_dev16_20260919_v3_server
remote=ubuntu@192.222.56.189
opts=(-o BatchMode=yes -o ConnectTimeout=10)
trap 'ssh "${opts[@]}" "$remote" "touch $server_root/STOP" >/dev/null 2>&1 || true' EXIT
for ((i=0;i<720;i++)); do
  [[ -f $run_root/SEARCH_COMPLETE ]] && break
  [[ ! -f $run_root/FAILED ]] || exit 70
  sleep 5
done
[[ -f $run_root/SEARCH_COMPLETE ]]
python3 scripts/analyze_arc2_sample_budget_v1.py "$run_root"
ssh "${opts[@]}" "$remote" "touch $server_root/STOP"
for ((i=0;i<120;i++)); do
  ssh "${opts[@]}" "$remote" "test -f $server_root/TERMINAL" && break
  sleep 2
done
ssh "${opts[@]}" "$remote" "test -f $server_root/TERMINAL"
date +%s > "$run_root/CLEANUP_CONFIRMED_UNIX"
cp "$run_root/CLEANUP_CONFIRMED_UNIX" "$run_root/FINISHED_UNIX"
touch "$run_root/COMPLETE"

python3 scripts/analyze_arc2_sample_budget_v1.py "$run_root"
