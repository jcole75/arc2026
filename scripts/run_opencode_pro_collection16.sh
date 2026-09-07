#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?bundle required}
root=${2:?unique output root required}
python=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
server=qwen38-nvfp4-opencode-taskgroup-c30
proxy_pid=
started_server=false
cleanup() {
  rc=$?
  trap - EXIT
  if [[ -n "$proxy_pid" ]]; then kill -TERM "$proxy_pid" 2>/dev/null || true; wait "$proxy_pid" 2>/dev/null || true; fi
  if [[ "$started_server" == true ]]; then sudo docker stop --time 30 "$server" >/dev/null || true; fi
  if [[ "$rc" != 0 ]]; then printf 'exit_code=%s\n' "$rc" > "$root/FAILED"; fi
  exit "$rc"
}
[[ ! -e "$root" ]]
mountpoint -q /lambda/nfs/east-3
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$server")" == false ]]
mkdir -p "$root"
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
export PYTHONPATH="$bundle"
nvidia-smi > "$root/gpu_before.txt"
cp "$bundle/SHA256SUMS" "$root/BUNDLE_SHA256SUMS"
date -Is > "$root/STARTED"
# Restore only the stopped, existing server on the user-authorized idle host.
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
started_server=true
sudo docker start "$server" > "$root/server_start.txt"
ready=false
for _ in $(seq 1 120); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=true; break; fi
  sleep 5
done
[[ "$ready" == true ]]
curl -fsS http://127.0.0.1:8000/v1/models > "$root/server_models.json"
"$python" - "$root/server_models.json" <<'PY'
import json,sys
assert [m['id'] for m in json.load(open(sys.argv[1]))['data']] == ['qwen38-nvfp4']
PY
"$python" -u "$bundle/scripts/capture_openai_http_traffic.py" --listen-host 127.0.0.1 --listen-port 8001 --upstream-host 127.0.0.1 --upstream-port 8000 --capture-root "$root/pilot/http_capture" > "$root/proxy.log" 2>&1 &
proxy_pid=$!
for _ in $(seq 1 60); do
  if grep -q capture_proxy_ready "$root/proxy.log"; then break; fi
  kill -0 "$proxy_pid"
  sleep 1
done
grep -q capture_proxy_ready "$root/proxy.log"
timeout --signal=TERM --kill-after=60 4800 "$python" -u "$bundle/scripts/run_nvarc_opencode_fallback.py" \
  --challenges "$bundle/data/challenges.json" --nvarc-submission "$bundle/data/empty_baseline.json" \
  --output "$root/pilot/submission.json" --records-output "$root/pilot/records.json" --scratch-root "$root/pilot/scratch" \
  --base-url http://127.0.0.1:8001 --model-id qwen38-nvfp4 --opencode-variant xhigh \
  --progressive-repair-opencode-variant xhigh --context-size 65536 --output-limit 32768 \
  --stage-timeout 1200 --max-unmodified-solver-steps 6 --detailed-training-feedback \
  --no-write-rescue-timeout 600 --no-write-rescue-variant xhigh --no-write-rescue-max-steps 8 \
  --precommit-timeout 1 --recovery-timeout 1 --final-candidate-timeout 1 \
  --reconcile-output-limit 12288 --reconcile-timeout 900 --precommit-reasoning-budget 8192 \
  --precommit-output-limit 1 --direct-output-limit 8192 --direct-candidate-output-limit 12288 \
  --final-candidate-reasoning-budget 2048 --airv-mode single --structured-synthesis-prompt \
  --single-code-only --code-only-phase2-prompt --job-order visible-sjf --concurrency 8 \
  --deadline-seconds 4200 --final-buffer-seconds 60 --task-panel-manifest "$bundle/data/panel.json" --task-panel dev \
  --prompt-only-test-inputs --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap --opencode-sandbox --sandbox-network-mode isolated > "$root/pilot.log" 2>&1
# Closing our server first lets interrupted upstream requests record failure.
sudo docker stop --time 30 "$server" > "$root/server_stop.txt"
started_server=false
sleep 3
kill -TERM "$proxy_pid"
wait "$proxy_pid" 2>/dev/null || true
proxy_pid=
date -Is > "$root/GENERATION_FROZEN"
"$python" "$bundle/scripts/build_opencode_state_action_journal.py" --events-root "$root/pilot/scratch" --challenges "$bundle/data/challenges.json" --output-root "$root/pilot/state_journal" > "$root/pilot_journal.log" 2>&1
"$python" "$bundle/scripts/prepare_opencode_capture_view.py" --source "$root/pilot/http_capture" --output "$root/pilot/capture_view" > "$root/capture_view.log" 2>&1
"$python" "$bundle/scripts/build_opencode_full_context_verifier_awbc_corpus.py" --capture-root "$root/pilot/capture_view" --state-journal-root "$root/pilot/state_journal" --challenges "$bundle/data/challenges.json" --panel "$bundle/data/panel.json" --task-id-field dev_task_ids --expected-model qwen38-nvfp4 --split train --allow-broken-pipe-captures --allow-invalid-nonmutating-tool-captures --output-root "$root/pilot/corpus" > "$root/corpus.log" 2>&1
date -Is > "$root/PHASE0_COMPLETE"
