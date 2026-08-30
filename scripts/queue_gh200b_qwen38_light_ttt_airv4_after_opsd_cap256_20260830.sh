#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-light-ttt-airv4-20260830
predecessor=arc-gh200b-qwen38-opsd-rollout-cap256-20260830.service
pre_root=$repo/eval_out/qwen38_bf16_opsd_rollout_cap256_seed20260830_dev8_1_3_5_gh200b_20260830
root=$repo/eval_out/qwen38_light_ttt_airv4_bf16_first4_gh200b_20260830
archive=$repo/eval_out/qwen38_light_ttt_airv4_bf16_first4_archive_gh200b_20260830
launcher=$bundle/scripts/launch_gh200b_qwen38_light_ttt_airv4_bf16_20260830.sh
state=$repo/eval_out/qwen38_light_ttt_airv4_bf16_first4_gh200b_20260830.queue_state

write_state() {
  printf 'status=%s\nupdated_at=%s\nwaiter_pid=%s\npredecessor=%s\npredecessor_state=%s\n' \
    "$1" "$(date -Is)" "$BASHPID" "$predecessor" \
    "$(systemctl --user is-active "$predecessor" 2>/dev/null || true)" >"$state"
}

[[ "$(id -un)" == ubuntu ]]
[[ -s "$bundle/SHA256SUMS" && -x "$launcher" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ ! -e "$root" && ! -e "$archive" ]]

while systemctl --user is-active --quiet "$predecessor" \
   || systemctl --user is-activating --quiet "$predecessor"; do
  write_state waiting_for_opsd_cap256
  sleep 15
done
if [[ -e "$pre_root/FAILED" || ! -e "$pre_root/AUDIT_COMPLETE" || ! -e "$pre_root/QUEUE_COMPLETE" ]]; then
  write_state predecessor_not_clean
  exit 14
fi
(cd "$pre_root" && sha256sum -c --quiet SHA256SUMS)

for _ in $(seq 1 240); do
  busy=$(pgrep -af '[t]rain_qwen35_arc_opsd_lora\.py|[r]un_nvarc_opencode_fallback\.py|[o]rchestrate_opencode_experiment_queue\.py' || true)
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
