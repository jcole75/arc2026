#!/usr/bin/env bash
set -euo pipefail

instance_id=48990186
expected_label=arc-qwen38-gguf-q8-c7-ctx16k-matched7-20260828
remote_host=root@ssh5.vast.ai
remote_port=30186
remote_root=/workspace/eval_out/qwen38_27b_gguf_q8_ctx16k_c7_codeonly_medium_matched7_vast_20260828
arm=gguf_q8_ctx16k_c7_codeonly_medium_matched7
archive=/media/jcole75/8T/arc2026-runs/qwen38-27b-gguf-vast-48990186-20260828
deadline_epoch=1787909520
repo=/home/jcole75/arc2026
guard_unit=arc-vast-qwen38-gguf-q8-c7-48990186-budgetcap-final.timer

mkdir -p "$archive/output"
ssh_args=(-o BatchMode=yes -o ConnectTimeout=10 -p "$remote_port")
scp_args=(-o BatchMode=yes -o ConnectTimeout=10 -P "$remote_port")
rsync_shell="ssh -o BatchMode=yes -o ConnectTimeout=10 -p $remote_port"
terminal=0

sync_evidence() {
  timeout 90s rsync -a --partial -e "$rsync_shell" \
    "$remote_host:$remote_root/" "$archive/output/" || true
  timeout 30s scp -q "${scp_args[@]}" \
    "$remote_host:/workspace/eval_out/qwen38_gguf_q8_ctx16k_c7_server_20260828.log" \
    "$archive/server.log" || true
  timeout 30s scp -q "${scp_args[@]}" \
    "$remote_host:/workspace/eval_out/dashboard_settings.json" \
    "$archive/dashboard_settings.remote.json" || true
}

while (( $(date +%s) < deadline_epoch )); do
  sync_evidence
  if ssh "${ssh_args[@]}" \
    "pid=\$(cat '$remote_root/orchestrator.pid' 2>/dev/null || true); test -s '$remote_root/$arm/aggregate.final.json' && { test -z \"\$pid\" || ! kill -0 \"\$pid\" 2>/dev/null; }"; then
    terminal=1
    break
  fi
  sleep 20
done

sync_evidence
ssh "${ssh_args[@]}" \
  'date -Is; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader; ps -eo pid,lstart,args --sort=start_time | tail -n 80; sha256sum /workspace/model/Qwen3.8-27B-UD-Q4_K_XL.gguf 2>/dev/null || true' \
  >"$archive/remote_terminal_state.txt" 2>&1 || true

cp \
  "$repo/eval_out/vast_qwen38_gguf_q8_ctx16k_c7_codeonly_medium_matched7_plan_20260828.json" \
  "$repo/eval_out/vast_qwen38_gguf_q8_ctx16k_c7_codeonly_medium_matched7_dashboard_settings_20260828.json" \
  "$repo/eval_out/vast_qwen38_gguf_q8_ctx16k_c7_codeonly_medium_matched7_instance_20260828.json" \
  "$repo/scripts/launch_vast_qwen38_gguf_q8_ctx16k_c7_server_20260828.sh" \
  "$repo/scripts/run_vast_qwen38_gguf_q8_ctx16k_c7_codeonly_medium_matched7_20260828.sh" \
  "$repo/scripts/monitor_archive_vast_gguf_q8_48990186_20260828.sh" \
  "$archive/"

(
  cd "$archive"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c SHA256SUMS
)

if (( terminal )); then
  systemctl --user stop "$guard_unit" || true
  /usr/bin/python3 "$repo/scripts/vast_instance_guard.py" \
    --instance-id "$instance_id" \
    --expected-label "$expected_label" \
    --env-file "$repo/.env"
  echo "[$(date -Is)] terminal evidence archived and exact Vast instance destroyed"
else
  echo "[$(date -Is)] deadline evidence archived; hard budget guard remains authoritative"
fi
