#!/bin/bash
# Author: Claude Opus 5.5 (autoresearch-arena session), 12-October-2026.
# PURPOSE: Unattended hand-off on Jethro: wait for the trace generation (gen_traces.py, its pid file) to
#   end, then run the drift screen over the settings below (each setting waits for its own weights)
#   and compare each with the control, writing runs/<screen>/summary.txt. Settings are ordered by how
#   much the Kaggle speed loop needs the answer: the noise floor, 4-bit weights (works on Kaggle's
#   vLLM 0.19 today), 4-bit KV (vLLM >= 0.26; its int4 code is byte-identical in Jethro's build), both
#   together (the shipping candidate), then the other KV formats and the reference points.
#   Usage (from ~/arc2/opus-acc): setsid nohup bash code/after_gen.sh runs/corpus24 runs/screen1 \
#     < /dev/null > logs/after_gen.out 2>&1 &
# SRP/DRY check: Pass - sequencing only; run_screen.sh and drift_probe.py do the work.
set -u
cd "$(dirname "$0")/.."
RUN=$1; OUT=$2
log() { echo "$(date -u +%H:%M:%SZ) $*"; }
log "waiting for generation pid $(cat gen_corpus24.pid)"
while kill -0 "$(cat gen_corpus24.pid)" 2>/dev/null; do sleep 60; done
log "generation ended"
log "downloads so far: $(grep -c done logs/download.log) done (run_screen.sh waits per setting for its weights)"
# 12-Oct 05:40 UTC: scoring runs about 600 tok/s (prompt-logprob objects and JSON, not the GPU), so the screen
# uses a 12-trace subset (16k-99k, about 0.8M tokens, about 23 min a setting), and the reference R (kv-bf16) moves
# up so the gate can be applied early.
SETTINGS=(ctl-a:fp8:fp8:TRITON_ATTN:2 ctl-b:fp8:fp8:TRITON_ATTN:1
          int4w:int4:fp8:TRITON_ATTN:2 kv-bf16:fp8:auto:TRITON_ATTN:2 kv-int4:fp8:int4_per_token_head:TRITON_ATTN:2
          int4w-int4kv:int4:int4_per_token_head:TRITON_ATTN:2 kv-int8:fp8:int8_per_token_head:TRITON_ATTN:2
          kv-tqk8v4:fp8:turboquant_k8v4:TURBOQUANT:2 nvfp4w:nvfp4:fp8:TRITON_ATTN:2)
bash code/run_screen.sh "$RUN/traces" "$OUT" "${SETTINGS[@]}"
{
  echo "Drift screen $(date -u +%FT%TZ), traces $RUN/traces, every setting against ctl-a"
  for s in "${SETTINGS[@]}"; do
    l=${s%%:*}; [ "$l" = ctl-a ] && continue
    [ -f "$OUT/$l/done" ] || { echo "$l: not scored"; continue; }
    python3 -I code/drift_probe.py compare "$OUT/ctl-a" "$OUT/$l" --json "$OUT/compare_$l.json"
  done
} > "$OUT/summary.txt" 2>&1
log "summary written to $OUT/summary.txt"
