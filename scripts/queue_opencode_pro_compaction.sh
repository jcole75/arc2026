#!/usr/bin/env bash
set -Eeuo pipefail
unit=arc-opencode-pro-collection16-retry1-20260904.service
runs=/lambda/nfs/east-3/arc2026-drm/runs
source_run=$runs/opencode_pro_collection16_20260904
bundle=/home/ubuntu/arc2026-staged/opencode-pro-collection16-retry1-20260904
staged=/home/ubuntu/arc2026-staged
requests=$runs/opencode_pro_collection16_compaction_requests_20260904
recheck=$runs/opencode_pro_collection16_compaction_recheck_20260904
server=qwen38-nvfp4-opencode-taskgroup-c30
started=false
cleanup() { rc=$?; trap - EXIT INT TERM; if [[ "$started" == true ]]; then sudo docker stop --time 30 "$server" >/dev/null || true; fi; exit "$rc"; }
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for _ in $(seq 1 480); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 15 ;; *) break ;; esac
done
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ -f "$source_run/PHASE0_COMPLETE" && ! -e "$source_run/FAILED" ]]
python3 "$staged/prepare_opencode_compaction_requests_20260904.py" --run-root "$source_run" --bundle "$bundle" --output "$requests"
python3 "$staged/recheck_opencode_compaction_targets_20260904.py" --requests "$requests" --runtime-bundle "$bundle" --output "$recheck"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$server")" == false ]]
started=true
sudo docker start "$server"
ready=false
for _ in $(seq 1 120); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=true; break; fi
  sleep 5
done
[[ "$ready" == true ]]
timeout --signal=TERM --kill-after=30 2400 python3 "$staged/generate_opencode_compact_explanations_20260904.py" --requests "$runs/opencode_pro_phase0_compaction_requests_20260904" --recheck "$runs/opencode_pro_phase0_compaction_recheck_20260904/report.json" --output "$runs/opencode_pro_phase0_compact_explanations_20260904"
timeout --signal=TERM --kill-after=30 3600 python3 "$staged/generate_opencode_compact_explanations_20260904.py" --requests "$requests" --recheck "$recheck/report.json" --output "$runs/opencode_pro_collection16_compact_explanations_20260904"
