#!/bin/bash
# Author: Claude Opus 5.5 (autoresearch-arena session), 12-October-2026.
# PURPOSE: The drift screen on Jethro, one server setting after another: start serve_acc.sh with the
#   setting, wait until it answers, score the trace corpus teacher-forced (drift_probe.py score), stop it.
#   A setting is "label:WEIGHTS:KV_DTYPE:ATTN:LANES"; the first two settings should be the same server
#   scored twice with different batching (the noise floor). Skips labels already scored, so it resumes. A setting
#   whose weights are still downloading moves to the back of the queue once, then waits for them.
#   Usage (on Jethro, from ~/arc2/opus-acc):
#     setsid nohup bash code/run_screen.sh runs/corpus24/traces runs/screen1 \
#       ctl-a:fp8:fp8:TRITON_ATTN:2 ctl-b:fp8:fp8:TRITON_ATTN:1 int4w:int4:fp8:TRITON_ATTN:2 ... &
# SRP/DRY check: Pass - orchestration only; serving is serve_acc.sh, scoring is drift_probe.py.
set -u
TRACES=$1; OUT=$2; shift 2
cd "$(dirname "$0")/.."
mkdir -p "$OUT" logs
log() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$OUT/screen.log"; }
stop_server() { docker stop opus-arc2-acc >/dev/null 2>&1; docker rm opus-arc2-acc >/dev/null 2>&1; }
ready() {   # are this setting's weights on disk yet (download_models.sh logs "done <repo>")?
  case "$1" in
    nvfp4) return 0 ;;
    fp8) grep -q "done Qwen/Qwen3.8-27B-FP8" logs/download.log ;;
    int4) grep -q "done RedHatAI/Qwen3.8-27B-INT4" logs/download.log ;;
    w8a8) grep -q "done RukaRat/Qwen3.8-27B-INT8-W8A8-imatrix-MTP" logs/download.log ;;
    w4gptq) grep -q "done josephayanda/qwen3-8-27b-gptq-w4a16" logs/download.log ;;
  esac
}
prev=""
pending=("$@")
declare -A deferred
while [ ${#pending[@]} -gt 0 ]; do
  spec=${pending[0]}; pending=("${pending[@]:1}")
  IFS=: read -r label weights kv attn lanes <<<"$spec"
  if [ -f "$OUT/$label/done" ]; then log "skip $label (done)"; continue; fi
  if ! ready "$weights"; then
    if [ -z "${deferred[$label]:-}" ] && [ ${#pending[@]} -gt 0 ]; then
      deferred[$label]=1; pending+=("$spec"); log "defer $label: $weights weights still downloading"; continue
    fi
    log "waiting for the $weights weights for $label"
    for i in $(seq 1 480); do ready "$weights" && break; sleep 30; done
    if ! ready "$weights"; then log "gave up on $label: $weights weights never finished"; continue; fi
  fi
  key="$weights:$kv:$attn"
  if [ "$key" != "$prev" ]; then
    stop_server
    log "start server for $label: weights $weights, kv $kv, attn $attn"
    if ! WEIGHTS=$weights KV_DTYPE=$kv ATTN=$attn MTPK=0 SEQS=2 GPU_UTIL=${GPU_UTIL:-0.50} BATCHED=4096 EAGER=1 \
         bash code/serve_acc.sh >>"$OUT/screen.log" 2>&1; then
      log "FAILED to launch $label"; prev=""; continue
    fi
    ok=0
    for i in $(seq 1 120); do
      if curl -sf http://127.0.0.1:8013/v1/models >/dev/null 2>&1; then ok=1; break; fi
      if ! docker ps --format '{{.Names}}' | grep -q '^opus-arc2-acc$'; then break; fi
      sleep 15
    done
    docker logs opus-arc2-acc >"$OUT/server_$label.log" 2>&1
    if [ $ok = 0 ]; then log "server for $label never answered (see server_$label.log)"; stop_server; prev=""; continue; fi
    grep -E "KV cache size|Using .* backend|LinearKernel|kv cache" "$OUT/server_$label.log" | head -6 | cut -c1-200 >>"$OUT/screen.log"
    prev=$key
  fi
  log "score $label (lanes $lanes)"
  if python3 -I code/drift_probe.py score "$OUT" --traces "$TRACES" --label "$label" --lanes "$lanes" \
       --shuffle-seed "$lanes" --note "$spec" >>"$OUT/screen.log" 2>&1; then
    touch "$OUT/$label/done"; log "scored $label"
  else
    log "scoring FAILED for $label"; docker logs --tail 40 opus-arc2-acc >>"$OUT/screen.log" 2>&1
  fi
done
stop_server
log "screen finished"
