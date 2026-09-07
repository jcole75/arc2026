#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_prefix_compaction_dev4_paired_gh200a_20260830
bundle_name=qwen38-nested-loo-ttt-airv4-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_nested_loo_ttt_airv4_bf16_first4_gh200a_20260830
eval_unit=arc-gh200a-qwen38-nested-loo-ttt-airv4-first4-20260830.service
dashboard_unit=arc-dashboard-gh200a-qwen38-nested-loo-ttt-airv4-20260830.service
finalizer_unit=arc-finalize-gh200a-qwen38-nested-loo-ttt-airv4-20260830.service
launcher=$remote_bundle/scripts/launch_gh200a_qwen38_nested_loo_ttt_airv4_20260830.sh
archive=/media/jcole75/8T/arc2026-runs/qwen38_nested_loo_ttt_airv4_bf16_first4_gh200a_20260830
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-nested-loo-ttt-airv4-first4-20260830.html

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
tmp=$(mktemp -d /tmp/qwen38-nested-loo-bundle.XXXXXX)
cleanup() { [[ ! -d "$tmp" ]] || rm -rf -- "$tmp"; }
trap cleanup EXIT

[[ ! -e "$archive" ]]
mkdir -p "$tmp/scripts" "$tmp/src/modules" "$tmp/docs/experiments"
cp "$repo/scripts/run_qwen38_nested_loo_ttt_airv.py" \
  "$repo/scripts/score_qwen38_nested_loo_ttt_airv.py" \
  "$repo/scripts/run_qwen38_light_ttt_airv.py" \
  "$repo/scripts/score_qwen38_light_ttt_airv.py" \
  "$repo/scripts/launch_gh200a_qwen38_nested_loo_ttt_airv4_20260830.sh" \
  "$tmp/scripts/"
cp "$repo/src/modules/qwen38_nested_loo_ttt.py" \
  "$repo/src/modules/qwen38_light_ttt_airv.py" \
  "$repo/src/modules/arc_tools.py" "$tmp/src/modules/"
cp "$repo/docs/experiments/qwen38_nested_loo_ttt_airv4_bf16_gh200a_plan_20260830.json" \
  "$repo/docs/experiments/qwen38_light_ttt_airv4_panel_20260830.json" \
  "$tmp/docs/experiments/"

python3 - "$tmp" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan = json.loads((root / "docs/experiments/qwen38_nested_loo_ttt_airv4_bf16_gh200a_plan_20260830.json").read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
source = plan["source_sha256"]
checks = {
    "runner": root / "scripts/run_qwen38_nested_loo_ttt_airv.py",
    "scorer": root / "scripts/score_qwen38_nested_loo_ttt_airv.py",
    "nested_module": root / "src/modules/qwen38_nested_loo_ttt.py",
    "light_module": root / "src/modules/qwen38_light_ttt_airv.py",
    "shared_runner": root / "scripts/run_qwen38_light_ttt_airv.py",
    "shared_scorer": root / "scripts/score_qwen38_light_ttt_airv.py",
    "arc_tools": root / "src/modules/arc_tools.py",
    "panel": root / "docs/experiments/qwen38_light_ttt_airv4_panel_20260830.json",
}
for key, path in checks.items():
    if sha(path) != source[key]:
        raise SystemExit(f"source hash mismatch: {key}")
PY
(cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)

if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -d '$remote_bundle'"; then
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test ! -e '$remote_root' && cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
  local_manifest=$(sha256sum "$tmp/SHA256SUMS" | awk '{print $1}')
  remote_manifest=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sha256sum '$remote_bundle/SHA256SUMS' | awk '{print \$1}'")
  [[ "$local_manifest" == "$remote_manifest" ]]
else
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test ! -e '$remote_root' && mkdir '$remote_bundle'"
  rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
fi
say 'nested-LOO bundle staged and hash-verified; waiting for audited prefix-compaction predecessor'

while [[ ! -e "$predecessor/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  ! sudo systemctl is-active --quiet arc-gh200a-qwen38-prefix-compaction-dev4-paired-20260830.service
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[r]un_qwen38_light_ttt_airv.py|[r]un_qwen38_nested_loo_ttt_airv.py' | grep -q .
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  test \"\$(sudo -n docker inspect qwen38-opencode-precommit-fixed-c30 --format '{{.State.Running}}')\" = true
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=RuntimeMaxSec=15000 --property=TimeoutStopSec=90 /bin/bash '$launcher'
"
for _ in $(seq 1 180); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl is-active --quiet '$eval_unit' && test -e '$remote_root/STARTED'"; then
    break
  fi
  sleep 2
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemctl is-active --quiet '$eval_unit'; test -e '$remote_root/STARTED'; test ! -e '$remote_root/FAILED'"

mkdir -p "$(dirname "$dashboard")"
systemd-run --user --unit="$dashboard_unit" --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_qwen38_nested_loo_ttt_dashboard.py" \
  --host "$host" --remote-root "$remote_root" --output "$dashboard" --refresh 15
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200a_qwen38_nested_loo_ttt_airv4_20260830.sh"
say "launched $eval_unit after audited prefix-compaction handoff"
