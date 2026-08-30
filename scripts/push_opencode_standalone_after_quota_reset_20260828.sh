#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
probe_unit=arc-kaggle-fp8-topology-probe-after-reset-retry1-20260828.service
probe_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-tp4-kaggle-probe-20260829
kernel_id=jcole75/opencode-qwen3-8-l4x4-standalone
output_root=/media/jcole75/8T/arc2026-runs/opencode-qwen38-l4x4-standalone-kaggle-reset-20260829
deadline_epoch=$(date -u -d '2026-08-29 12:00:00Z' +%s)

cd "$repo"

verify_frozen_sources() {
  sha256sum --check --strict <<'EOF'
158403e6073783063f08ee139b21c5e5cb04ad510cdb004087ab483d22b9c6bc  scripts/create_opencode_qwen38_standalone_notebook.py
9d51774e87cb294daf0136516bedf7be03b5262a864763ad28909d21ab74bbc5  scripts/create_nvarc_opencode_ensemble_notebook.py
a75db0ba50042cece46c4820716a756965a84e055d4869ab0ac24d120fdacc78  scripts/run_nvarc_opencode_fallback.py
0f0917b27edb6f3d89dadc99ca7752f01d4f78f62fca37d8e8376cbfd1a9443c  scripts/eval_opencode_precommit_reconcile_arc2.py
7e5503ad2f9cf88c274182d02ddffe5685b966c0bd2ab3cd9cfb1901e58ab59e  src/modules/opencode_arc_runner.py
dfc006d5885ba4370e021153e9bddcae668f95686ef0713aae40b2743c30d6c3  scripts/push_opencode_qwen38_standalone_kernel.py
1411f0128f572fd7116b21178aa117008bcfd1576f05d0fb80c0a55b6a677f5b  notebooks/arc2026-opencode-qwen38-l4x4-standalone-kaggle.ipynb
EOF
}

verify_frozen_sources
[[ ! -e "$output_root" ]]
echo "[$(date -Is)] frozen standalone source hashes verified; waiting for the topology probe audit"

while systemctl --user is-active --quiet "$probe_unit"; do
  if (( $(date -u +%s) >= deadline_epoch )); then
    echo "[$(date -Is)] topology probe did not terminal before the deployment deadline" >&2
    exit 1
  fi
  sleep 30
done

[[ -s "$probe_root/fp8_gpu_probe.json" ]]
[[ -s "$probe_root/SHA256SUMS" ]]
(cd "$probe_root" && sha256sum -c SHA256SUMS >/dev/null)
verify_frozen_sources
echo "[$(date -Is)] topology probe is terminal and its archive verifies; waiting for Kaggle capacity"

while (( $(date -u +%s) < deadline_epoch )); do
  quota_json=$(
    PYTHONPATH=scripts .venv/bin/python - <<'PY'
import json
from push_kaggle_kernel import _fetch_gpu_quota_snapshot
print(json.dumps(_fetch_gpu_quota_snapshot(), sort_keys=True))
PY
  ) || {
    echo "[$(date -Is)] quota query failed; retrying in 30 seconds" >&2
    sleep 30
    continue
  }
  remaining=$(
    QUOTA_JSON="$quota_json" .venv/bin/python - <<'PY'
import json, os
print(float(json.loads(os.environ["QUOTA_JSON"])["remaining_unreserved_gpu_hours"]))
PY
  )
  echo "[$(date -Is)] Kaggle quota snapshot: $quota_json"
  if REMAINING_GPU_HOURS="$remaining" .venv/bin/python - <<'PY'
import os
raise SystemExit(0 if float(os.environ["REMAINING_GPU_HOURS"]) >= 45.0 else 1)
PY
  then
    verify_frozen_sources
    echo "[$(date -Is)] quota reset confirmed; pushing and remotely verifying standalone kernel"
    .venv/bin/python scripts/push_opencode_qwen38_standalone_kernel.py \
      --min-remaining-gpu-hours 45
    break
  fi
  sleep 30
done

if (( $(date -u +%s) >= deadline_epoch )); then
  echo "[$(date -Is)] Kaggle capacity did not become available before the deployment deadline" >&2
  exit 1
fi

while true; do
  status=$(.venv/bin/kaggle kernels status "$kernel_id")
  echo "[$(date -Is)] $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL*) break ;;
  esac
  sleep 60
done

mkdir "$output_root"
.venv/bin/kaggle kernels output "$kernel_id" -p "$output_root" --force
find "$output_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output_root/SHA256SUMS"
(cd "$output_root" && sha256sum -c SHA256SUMS >/dev/null)

if [[ -s "$output_root/opencode_visible_throughput.json" ]]; then
  .venv/bin/python - "$output_root/opencode_visible_throughput.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print(json.dumps({
    "completed_tasks": p.get("completed_tasks"),
    "official_top1_points": p.get("fractional_top1_task_points"),
    "official_top2_points": p.get("fractional_top2_task_points"),
    "fully_solved_top1_tasks": p.get("fully_solved_top1_tasks"),
    "fully_solved_top2_tasks": p.get("fully_solved_top2_tasks"),
    "elapsed_seconds": p.get("elapsed_seconds_including_server_startup"),
    "official_top1_points_per_hour": p.get("fractional_top1_task_points_per_hour"),
    "official_top2_points_per_hour": p.get("fractional_top2_task_points_per_hour"),
}, indent=2, sort_keys=True))
PY
else
  echo "[$(date -Is)] terminal standalone kernel produced no visible throughput report" >&2
  exit 1
fi

echo "[$(date -Is)] immutable standalone output archived at $output_root"
