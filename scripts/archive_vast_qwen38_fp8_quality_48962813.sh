#!/usr/bin/env bash
set -euo pipefail

base=/media/jcole75/8T/arc2026-runs/qwen38-27b-fp8-vast-tp2-stage1-20260828
archive="$base/quality_archive_48962813"
solutions=/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
reporter=/home/jcole75/arc2026/scripts/qwen38_arc_session_report.py
live_reporter=/home/jcole75/arc2026/scripts/watch_vast_qwen38_quality_dashboard.py
quality_task_ids=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14
vast_host=ssh2.vast.ai
vast_port=12812
vast_key=/home/jcole75/.ssh/vast_ai_ed25519
vast_control=/tmp/arc-vast-48962813.sock

for unit in \
  arc-vast-qwen38-fp8-mtp1-opencode-codeonly-medium-c2-matched2-20260828.service \
  arc-vast-qwen38-fp8-mtp1-opencode-codeonly-medium-c2-matched2-landlock-20260828.service; do
  if systemctl --user is-active --quiet "$unit"; then
    echo "[$(date -Is)] refusing to archive while $unit is active" >&2
    exit 1
  fi
done

for root_name in \
  quality_medium_identity_holdout15_32k_c4 \
  quality_medium_identity_holdout15_65k_c2 \
  opencode_codeonly_medium_65k_c2_matched2 \
  opencode_codeonly_medium_65k_c2_matched2_landlock; do
  if pgrep -af eval_qwen38_27b_arc2_holdout30_nested_airv.py | grep -F "$root_name" >/dev/null; then
    echo "[$(date -Is)] refusing to archive while $root_name is active" >&2
    exit 1
  fi
done

mkdir -p "$archive"

for root_name in \
  quality_medium_identity_holdout15_32k_c4 \
  quality_medium_identity_holdout15_65k_c2 \
  opencode_codeonly_medium_65k_c2_matched2 \
  opencode_codeonly_medium_65k_c2_matched2_landlock; do
  root="$base/$root_name"
  [[ -d "$root" ]] || continue
  if [[ -s "$root/result.json" ]]; then
    report_input="$root/result.json"
    /home/jcole75/arc2026/.venv/bin/python "$reporter" \
      "$report_input" --solutions "$solutions"
  elif [[ -s "$root/result.checkpoint.json" ]]; then
    /home/jcole75/arc2026/.venv/bin/python "$live_reporter" \
      --checkpoint "$root/result.checkpoint.json" \
      --final "$root/result.json" \
      --task-ids "$quality_task_ids" \
      --unit arc-vast-qwen38-fp8-mtp1-65k-c2-transition-now-20260828.service \
      --output "$archive/grouped-$root_name.html" \
      --once
  fi
  tar -C "$base" -czf "$archive/$root_name.tar.gz" "$root_name"
done

ssh_args=(
  -o BatchMode=yes
  -o ControlPath="$vast_control"
  -i "$vast_key"
  -p "$vast_port"
  "root@$vast_host"
)

ssh "${ssh_args[@]}" \
  'date -Is; ps -eo pid,lstart,args --sort=start_time | grep -E "vllm serve Qwen/Qwen3.8-27B-FP8" | grep -v grep || true; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader' \
  >"$archive/remote_terminal_state.txt"
for log_name in server_mtp1_arc_32k_c4.log server_mtp1_arc_65k_c2.log; do
  if ! scp -q -o BatchMode=yes -o ControlPath="$vast_control" -i "$vast_key" -P "$vast_port" \
    "root@$vast_host:/workspace/arc-stage1/$log_name" "$archive/$log_name"; then
    printf 'remote log unavailable at archive time: %s\n' "$log_name" \
      >"$archive/$log_name.unavailable.txt"
  fi
done

cp \
  /home/jcole75/arc2026/scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py \
  /home/jcole75/arc2026/scripts/run_vast_qwen38_fp8_mtp1_medium_holdout15_32k_c4.sh \
  /home/jcole75/arc2026/scripts/run_vast_qwen38_fp8_mtp1_medium_holdout15_65k_c2.sh \
  /home/jcole75/arc2026/scripts/launch_vast_qwen38_fp8_tp2_mtp1_arc_32k_c4.sh \
  /home/jcole75/arc2026/scripts/launch_vast_qwen38_fp8_tp2_mtp1_arc_65k_c2.sh \
  /home/jcole75/arc2026/scripts/watch_vast_qwen38_quality_dashboard.py \
  /home/jcole75/arc2026/eval_out/vast_qwen38_fp8_mtp1_codeonly_medium_65k_c2_matched2_plan_20260828.json \
  /home/jcole75/arc2026/eval_out/vast_qwen38_fp8_mtp1_codeonly_medium_65k_c2_matched2_dashboard_settings_20260828.json \
  /home/jcole75/arc2026/eval_out/vast_qwen38_fp8_mtp1_codeonly_medium_65k_c2_matched2_landlock_plan_20260828.json \
  /home/jcole75/arc2026/eval_out/vast_qwen38_fp8_mtp1_codeonly_medium_65k_c2_matched2_landlock_dashboard_settings_20260828.json \
  "$archive/"

(
  cd "$archive"
  find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c SHA256SUMS
)

echo "[$(date -Is)] archived Vast quality evidence at $archive"
