#!/usr/bin/env bash
set -Eeuo pipefail

host=ubuntu@192.222.50.245
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-q4-mixedkv-c8-stage2400-confirm15-20260830.json
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_q4_mixedkv_c8_stage2400_confirm15_gh200a_20260830
eval_unit=arc-gh200a-qwen38-q4-mixedkv-c8-stage2400-confirm15-20260830.service

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
    "test -e '$remote_root/GENERATION_COMPLETE' || test -e '$remote_root/FAILED'"; then
    say 'candidate reached a terminal marker before the stop gate; leaving it untouched'
    exit 0
  fi
  if [[ -s "$dashboard" ]]; then
    gate=$(jq -r '(.expectation.matched_tasks // 0) >= 8
      and (.expectation.reference_top1_points // 0) >= 2
      and (.expectation.historical_ease_ratio // 0) >= 0.8
      and (.expectation.top1_ratio // 1) < 0.5
      and (.expectation.top2_ratio // 1) < 0.5' "$dashboard")
    enough=$(jq -r '(.expectation.enough_evidence // false)' "$dashboard")
    say "$(jq -c '{matched:.expectation.matched_tasks,reference_top1:.expectation.reference_top1_points,ease:.expectation.historical_ease_ratio,top1_ratio:.expectation.top1_ratio,top2_ratio:.expectation.top2_ratio,stop:.expectation.clearly_below_expectations}' "$dashboard")"
    if [[ "$gate" == true ]]; then
      receipt=$(jq -c '{format_version:1,reason:"registered_matched_reference_stop_gate",created_at:(now|todate),expectation:.expectation}' "$dashboard")
      printf '%s\n' "$receipt" | ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
        "tee '$remote_root/STOP_GATE_PENDING.json' >/dev/null"
      ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "sudo systemctl stop '$eval_unit'"
      for _ in $(seq 1 45); do
        if ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
          "pgrep -af '[r]un_nvarc_opencode_fallback.py' | grep -F '$remote_root' >/dev/null"; then break; fi
        sleep 2
      done
      ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
        "! pgrep -af '[r]un_nvarc_opencode_fallback.py' | grep -F '$remote_root' >/dev/null; test -s '$remote_root/records.json'; test -s '$remote_root/submission.json'; cp '$remote_root/records.json' '$remote_root/final.records.json'; mv '$remote_root/STOP_GATE_PENDING.json' '$remote_root/STOPPED_EARLY.json'; touch '$remote_root/GENERATION_COMPLETE'"
      say 'registered stop gate crossed; stopped only the exact evaluator and preserved the server/artifacts'
      exit 0
    fi
    if [[ "$enough" == true ]]; then
      say 'eight-task gate passed; candidate may finish all 15 tasks'
      exit 0
    fi
  fi
  sleep 20
done
