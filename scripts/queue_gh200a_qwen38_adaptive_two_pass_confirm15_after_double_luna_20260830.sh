#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-adaptive-two-pass-confirm15-20260830
predecessor=arc-gh200a-qwen38-double-luna-confirm15-20260830.service
pre_archive=$repo/eval_out/qwen38_double_luna_confirm15_archive_gh200a_20260830
root=$repo/eval_out/qwen38_27b_nvfp4_adaptive_two_pass_confirm15_c8_gh200a_20260830
state=$repo/eval_out/qwen38_adaptive_two_pass_confirm15_20260830.queue_state
launcher=$bundle/scripts/launch_gh200a_qwen38_adaptive_two_pass_confirm15_20260830.sh

write_state() {
  printf 'status=%s\nupdated_at=%s\nwaiter_pid=%s\npredecessor=%s\npredecessor_state=%s\n' \
    "$1" "$(date -Is)" "$BASHPID" "$predecessor" \
    "$(systemctl --user show "$predecessor" -p ActiveState --value 2>/dev/null || true)" >"$state"
}

predecessor_running() {
  local active_state
  active_state=$(systemctl --user show "$predecessor" -p ActiveState --value 2>/dev/null || true)
  [[ "$active_state" == active || "$active_state" == activating || "$active_state" == deactivating ]]
}

[[ "$(id -un)" == ubuntu ]]
[[ -s "$bundle/SHA256SUMS" && -x "$launcher" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ ! -e "$root" ]]

while predecessor_running; do
  write_state waiting_for_double_luna
  sleep 15
done

if [[ ! -e "$pre_archive/AUDIT_COMPLETE" || ! -s "$pre_archive/SHA256SUMS" ]]; then
  write_state predecessor_not_clean
  exit 14
fi
(cd "$pre_archive" && sha256sum -c --quiet SHA256SUMS)

for _ in $(seq 1 240); do
  busy=$(pgrep -af '[r]un_nvarc_opencode_fallback\.py|[o]rchestrate_opencode_experiment_queue\.py|[t]rain_qwen35_arc_opsd_lora\.py|[r]un_qwen38_light_ttt_airv\.py' || true)
  model_ok=0
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1 \
      && curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
        | python3 -c 'import json,sys; assert any(x.get("id")=="qwen38-nvfp4" for x in json.load(sys.stdin).get("data",[]))' 2>/dev/null; then
    model_ok=1
  fi
  if [[ -z "$busy" && "$model_ok" == 1 ]]; then
    write_state launching
    exec "$launcher"
  fi
  write_state waiting_for_clean_handoff
  sleep 15
done

write_state handoff_timeout
exit 19
