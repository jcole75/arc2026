#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_q4_q8kv_65k_c6_confirm15_gh200b_20260830
bundle_name=qwen38-nvfp4-medium-toolfirst12k-c6-dev15-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_nvfp4_medium_toolfirst12k_c6_dev15_gh200b_20260830
eval_unit=arc-gh200b-qwen38-nvfp4-medium-toolfirst12k-c6-dev15-20260830.service
dashboard_unit=arc-dashboard-gh200b-qwen38-nvfp4-medium-toolfirst12k-c6-dev15-20260830.service
finalizer_unit=arc-local-finalize-gh200b-qwen38-nvfp4-medium-toolfirst12k-c6-dev15-20260830.service
launcher=$remote_bundle/scripts/launch_gh200b_qwen38_nvfp4_medium_toolfirst12k_c6_dev15_20260830.sh
tasks=16b78196,16de56c4,247ef758,36a08778,3dc255db,409aa875,4a21e3da,4c416de3,62593bfd,7b3084d4,9385bd28,abc82100,c7f57c3e,d35bdbdc,f560132c

tmp=$(mktemp -d /tmp/qwen38-medium-c6-dev15-bundle.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/scripts" "$tmp/docs/experiments"
cp "$repo/scripts/run_nvarc_opencode_fallback.py" "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
  "$repo/scripts/launch_gh200b_qwen38_nvfp4_medium_toolfirst12k_c6_dev15_20260830.sh" "$tmp/scripts/"
cp "$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json" \
  "$repo/docs/experiments/qwen38_nvfp4_medium_toolfirst12k_c6_dev15_gh200b_plan_20260830.json" "$tmp/docs/experiments/"
cp "$repo/eval_out/qwen38_nvfp4_medium_toolfirst12k_c6_dev15_dashboard_settings_20260830.json" "$tmp/dashboard_settings.json"
manifest=$(mktemp)
(cd "$tmp" && find . -type f -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$tmp/SHA256SUMS"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test ! -e '$remote_bundle' && test ! -e '$remote_root' && mkdir -p '$remote_bundle'"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_bundle' && sha256sum -c SHA256SUMS >/dev/null"

while [[ ! -e "$predecessor/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=90 /bin/bash '$launcher'
"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/evaluator.pid'"; do sleep 2; done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$eval_unit'; test ! -e '$remote_root/FAILED'"

systemd-run --user --unit="$dashboard_unit" --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$remote_root/records.json" --final "$remote_root/submission.json" \
  --pid "$remote_root/evaluator.pid" --scratch-root "$remote_root/scratch" \
  --challenges "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  --solutions "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
  --task-ids "$tasks" \
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-qwen38-nvfp4-medium-toolfirst12k-c6-dev15-20260830.html \
  --settings-json "$remote_root/dashboard_settings.json" --refresh 15
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200b_qwen38_nvfp4_medium_toolfirst12k_c6_dev15_20260830.sh"
printf 'launched %s on %s\n' "$eval_unit" "$host"
