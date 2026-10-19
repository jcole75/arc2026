#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/jcole75/arc2026
prior=eval_out/qwen27_greenblatt_fulltrain_multiseq16_contract_dev16_20260919_v3
remote=ubuntu@192.222.56.189
opts=(-o BatchMode=yes -o ConnectTimeout=10)
[[ -f $prior/search/GENERATION_COMPLETE && ! -f $prior/FAILED ]]
for ((i=0;i<120;i++)); do
 ssh "${opts[@]}" "$remote" 'test -f /lambda/nfs/east-3/arc2026-drm/runs/qwen27_greenblatt_fulltrain_multiseq16_contract_dev16_20260919_v3_server/TERMINAL' && break
 sleep 2
done
ssh "${opts[@]}" "$remote" 'test -f /lambda/nfs/east-3/arc2026-drm/runs/qwen27_greenblatt_fulltrain_multiseq16_contract_dev16_20260919_v3_server/TERMINAL'
date +%s > "$prior/GPU_RELEASE_CONFIRMED_UNIX"
scp "${opts[@]}" scripts/serve_gh200_qwen27_greenblatt_public_dev15_20260919_v1.sh "$remote:/tmp/serve_greenblatt_public_dev15.sh"
ssh "${opts[@]}" "$remote" 'tmux new-session -d -s greenblatt_public_dev15_20260919 "bash /tmp/serve_greenblatt_public_dev15.sh"'
systemd-run --user --unit=arc-greenblatt-public-dev15-search-20260919 --collect bash /home/jcole75/arc2026/scripts/run_qwen27_greenblatt_public_dev15_20260919_v1.sh
systemd-run --user --unit=arc-greenblatt-public-dev15-repair-20260919 --collect bash /home/jcole75/arc2026/scripts/continue_qwen27_greenblatt_public_dev15_repair_20260919_v1.sh

systemd-run --user --unit=arc-greenblatt-public-dev15-collector-20260919 --collect bash /home/jcole75/arc2026/scripts/collect_greenblatt_public_dev15_20260919.sh
