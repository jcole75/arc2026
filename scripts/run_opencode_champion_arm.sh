#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?development bundle}
runtime=${2:?runtime bundle}
root=${3:?unique arm root}
unit=${4:?own systemd unit for publication observation}
encoding=${5:-digits}
[[ "$encoding" == digits || "$encoding" == lowercase || "$encoding" == uppercase || "$encoding" == border_case || "$encoding" == punctuation ]]
server=qwen38-nvfp4-opencode-taskgroup-c30
python=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
started_server=false
proxy_pid=
observer_pid=
cleanup() {
  rc=$?; trap - EXIT
  if [[ "$started_server" == true ]]; then sudo docker stop --time 30 "$server" > "$root/server_stop.txt" || true; fi
  if [[ -n "$proxy_pid" ]]; then kill -TERM "$proxy_pid" 2>/dev/null || true; wait "$proxy_pid" 2>/dev/null || true; fi
  if [[ -n "$observer_pid" ]]; then kill -TERM "$observer_pid" 2>/dev/null || true; wait "$observer_pid" 2>/dev/null || true; fi
  if [[ "$rc" != 0 ]]; then printf 'exit_code=%s\n' "$rc" > "$root/FAILED"; fi
  exit "$rc"
}
[[ ! -e "$root" ]]
mountpoint -q /lambda/nfs/east-3
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
(cd "$runtime" && sha256sum -c --quiet SHA256SUMS)
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$server")" == false ]]
mkdir "$root"
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export PYTHONPATH=$runtime
panel=development
if [[ -f "$bundle/EVALUATION_PANEL" ]]; then panel=$(cat "$bundle/EVALUATION_PANEL"); fi
[[ "$panel" == development || "$panel" == confirmation ]]
harness_panel=dev
if [[ "$panel" == confirmation ]]; then harness_panel=confirm; fi
python3 - "$bundle" "$root" "$panel" <<'PY'
import hashlib,json,sys
from pathlib import Path
bundle,root=map(Path,sys.argv[1:3]);role=sys.argv[3]
tasks=json.loads((bundle/'challenges.json').read_text());split=json.loads((bundle/'split_manifest.json').read_text())
assert set(tasks)==set(split[role+'_ids']) and len(tasks) in (15,16)
assert all(set(q)=={'input'} for t in tasks.values() for q in t['test'])
(root/'empty_baseline.json').write_text(json.dumps({t:[{'attempt_1':[[0]],'attempt_2':[[0]]} for q in tasks[t]['test']] for t in tasks}))
(root/'panel.json').write_text(json.dumps({'protocol':'arc-label-free-fixed-panels-v1','source':{'sha256':hashlib.sha256((bundle/'challenges.json').read_bytes()).hexdigest(),'task_count':len(tasks)},'dev_task_ids':split[role+'_ids'] if role=='development' else [],'confirm_task_ids':split[role+'_ids'] if role=='confirmation' else [],'panel_role':role}))
PY
started=$(python3 -c 'import time; print(time.time())')
printf '%s\n' "$started" > "$root/GLOBAL_STARTED_UNIX"
"$python" "$runtime/scripts/observe_opencode_publications.py" --run-root "$root" --unit "$unit" --output "$root/publication_observations" --max-seconds 3700 > "$root/observer.log" 2>&1 &
observer_pid=$!
sudo docker inspect "$server" > "$root/container_before.json"
started_server=true
sudo docker start "$server" > "$root/server_start.txt"
ready=false
for _ in $(seq 1 120); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=true; break; fi
  sleep 5
done
[[ "$ready" == true ]]
"$python" -u "$runtime/scripts/capture_openai_http_traffic.py" --listen-host 127.0.0.1 --listen-port 8001 --upstream-host 127.0.0.1 --upstream-port 8000 --capture-root "$root/pilot/http_capture" > "$root/proxy.log" 2>&1 &
proxy_pid=$!
for _ in $(seq 1 60); do
  if grep -q capture_proxy_ready "$root/proxy.log"; then break; fi
  kill -0 "$proxy_pid"
  sleep 1
done
grep -q capture_proxy_ready "$root/proxy.log"
remaining=$(python3 - "$started" <<'PY'
import sys,time
print(max(0,int(3600-(time.time()-float(sys.argv[1])))))
PY
)
[[ "$remaining" -gt 60 ]]
set +e
timeout --signal=TERM --kill-after=30 "$remaining" "$python" -u "$runtime/scripts/run_nvarc_opencode_fallback.py" \
  --challenges "$bundle/challenges.json" --nvarc-submission "$root/empty_baseline.json" \
  --output "$root/pilot/submission.json" --records-output "$root/pilot/records.json" --scratch-root "$root/pilot/scratch" \
  --base-url http://127.0.0.1:8001 --model-id qwen38-nvfp4 --opencode-variant xhigh \
  --board-encoding "$encoding" \
  --progressive-repair-opencode-variant xhigh --context-size 65536 --output-limit 32768 \
  --stage-timeout 1200 --max-unmodified-solver-steps 6 --detailed-training-feedback \
  --no-write-rescue-timeout 600 --no-write-rescue-variant xhigh --no-write-rescue-max-steps 8 \
  --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 --reconcile-timeout 900 --precommit-reasoning-budget 8192 \
  --precommit-output-limit 1 --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 --airv-mode single --structured-synthesis-prompt \
  --single-code-only --code-only-phase2-prompt --job-order visible-sjf --concurrency 4 \
  --deadline-seconds "$remaining" --final-buffer-seconds 60 --task-panel-manifest "$root/panel.json" --task-panel "$harness_panel" \
  --prompt-only-test-inputs --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap --opencode-sandbox --sandbox-network-mode isolated > "$root/pilot.log" 2>&1
generation_rc=$?
set -e
printf '%s\n' "$generation_rc" > "$root/GENERATION_EXIT_CODE"
[[ "$generation_rc" == 0 || "$generation_rc" == 124 ]]
date -Is > "$root/GENERATION_FROZEN"
# Allow the independent observer to capture the coherent final checkpoint before
# cleanup. Its receipt uses actual observation time, never a backdated timestamp.
for _ in $(seq 1 15); do
  [[ -f "$root/publication_observations/OBSERVER_COMPLETE" ]] && break
  kill -0 "$observer_pid"
  sleep 1
done
[[ -f "$root/publication_observations/OBSERVER_COMPLETE" ]]
