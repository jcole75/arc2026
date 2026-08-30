#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/ubuntu/arc2026
bundle=/home/ubuntu/arc2026-staged/qwen38-double-luna-confirm15-20260830
predecessor=arc-gh200a-qwen38-opsd-step5-independent8-after-untouched13-20260830.service
launch=$bundle/scripts/launch_gh200a_qwen38_double_luna_confirm15_20260830.sh
state=$repo/eval_out/qwen38_double_luna_confirm15_20260830.queue_state
root=$repo/eval_out/qwen38_double_luna_confirm15_skill_c8_gh200a_20260830
archive=$repo/eval_out/qwen38_double_luna_confirm15_archive_gh200a_20260830

write_state() {
  local status_value=$1
  local predecessor_state predecessor_pid
  predecessor_state=$(systemctl --user is-active "$predecessor" 2>/dev/null || true)
  predecessor_pid=$(systemctl --user show "$predecessor" -p MainPID --value 2>/dev/null || true)
  printf 'status=%s\nupdated_at=%s\nwaiter_pid=%s\npredecessor=%s\npredecessor_state=%s\npredecessor_pid=%s\n' \
    "$status_value" "$(date -Is)" "$BASHPID" "$predecessor" \
    "${predecessor_state:-unknown}" "${predecessor_pid:-0}" >"$state"
}

[[ "$(id -un)" == ubuntu ]]
[[ -x "$launch" && -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ ! -e "$root" && ! -e "$archive" ]]

while systemctl --user is-active --quiet "$predecessor" \
   || systemctl --user is-activating --quiet "$predecessor"; do
  write_state waiting_for_predecessor
  sleep 15
done

# The predecessor restores the preserved production Qwen3.8 endpoint in its
# EXIT trap. Wait fail-closed for that exact endpoint and for evaluator/GPU
# handoff rather than racing the restore or interpreting a dead tmux as idle.
for _ in $(seq 1 240); do
  other=$(pgrep -af '[r]un_nvarc_opencode_fallback\.py|[o]rchestrate_opencode_experiment_queue\.py|[t]rain_qwen35_arc_opsd_lora\.py|[e]val_qwen38_opsd_merged_adapter_dev8\.py' || true)
  model_ok=0
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1 \
      && curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models \
        | python3 -c 'import json,sys; ids={str(x.get("id")) for x in json.load(sys.stdin).get("data",[])}; raise SystemExit(0 if "qwen38-nvfp4" in ids else 1)' 2>/dev/null; then
    model_ok=1
  fi
  if [[ -z "$other" && $model_ok -eq 1 ]]; then
    write_state launching
    exec "$launch"
  fi
  write_state waiting_for_clean_handoff
  sleep 15
done

write_state handoff_timeout
printf 'production qwen38-nvfp4 handoff was not clean within one hour\n' >&2
exit 19
