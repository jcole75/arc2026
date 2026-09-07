#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=${NESTED_LOO_HOST:-ubuntu@192.222.50.245}
host_tag=${NESTED_LOO_HOST_TAG:-gh200a}
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_nested_loo_ttt_airv4_bf16_first4_${host_tag}_20260830
remote_bundle=${NESTED_LOO_BUNDLE:-/home/ubuntu/arc2026-staged/qwen38-nested-loo-ttt-airv4-20260830}
archive=/media/jcole75/8T/arc2026-runs/qwen38_nested_loo_ttt_airv4_bf16_first4_${host_tag}_20260830
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-${host_tag}-qwen38-nested-loo-ttt-airv4-first4-20260830
dashboard_unit=arc-dashboard-${host_tag}-qwen38-nested-loo-ttt-airv4-20260830.service
plan=$repo/docs/experiments/qwen38_nested_loo_ttt_airv4_bf16_gh200a_plan_20260830.json
panel=$repo/docs/experiments/qwen38_light_ttt_airv4_panel_20260830.json

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" ]]

say 'waiting for terminal nested-LOO TTT/AIRV4 generation'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'nested-LOO run failed; preserving remote root and restored vLLM' >&2
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-nested-loo-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)
cp --reflink=auto \
  scripts/watch_qwen38_nested_loo_ttt_dashboard.py \
  scripts/launch_gh200a_qwen38_nested_loo_ttt_airv4_20260830.sh \
  scripts/wait_launch_gh200a_qwen38_nested_loo_ttt_airv4_after_prefix_20260830.sh \
  scripts/finalize_gh200a_qwen38_nested_loo_ttt_airv4_20260830.sh \
  "$work/"

python3 - "$work/run/generation/protocol.json" "$work/run/generation/run.json" \
  "$work/run/independent_score.json" "$work/frozen_bundle" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

protocol, run, score = (json.loads(Path(path).read_text()) for path in sys.argv[1:4])
bundle = Path(sys.argv[4])
plan = json.loads((bundle / "docs/experiments/qwen38_nested_loo_ttt_airv4_bf16_gh200a_plan_20260830.json").read_text())
required = {
    "query_labels_used_for_training": False,
    "solution_file_argument_supported": False,
    "outer_heldout_demo_used_for_adaptation": False,
    "final_refit_occurs_after_budget_selection": True,
}
for key, expected in required.items():
    if protocol.get(key) is not expected:
        raise SystemExit(f"label-safety contract failed: {key}")
if run.get("status") != "complete" or run.get("query_labels_used_for_training") is not False:
    raise SystemExit("generator did not complete label-safely")
if score.get("status") != "passed" or score.get("query_labels_used_for_training") is not False:
    raise SystemExit("offline score incomplete")
if set(run.get("arms") or {}) != {"base_airv4", "nested_loo_airv4"}:
    raise SystemExit("arm mismatch")
if len(run.get("tasks") or {}) != 4:
    raise SystemExit("task count mismatch")
for task_id, row in run["tasks"].items():
    if int(row.get("selected_budget", -1)) not in {0, 1, 3}:
        raise SystemExit(f"invalid selected budget for {task_id}")
    if len(row.get("outer_observations") or {}) != 3:
        raise SystemExit(f"missing outer observations for {task_id}")
if plan["source_sha256"]["runner"] != protocol.get("runner_sha256"):
    raise SystemExit("runner provenance mismatch")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

source = plan["source_sha256"]
checks = {
    "runner": bundle / "scripts/run_qwen38_nested_loo_ttt_airv.py",
    "scorer": bundle / "scripts/score_qwen38_nested_loo_ttt_airv.py",
    "nested_module": bundle / "src/modules/qwen38_nested_loo_ttt.py",
    "light_module": bundle / "src/modules/qwen38_light_ttt_airv.py",
    "shared_runner": bundle / "scripts/run_qwen38_light_ttt_airv.py",
    "shared_scorer": bundle / "scripts/score_qwen38_light_ttt_airv.py",
    "arc_tools": bundle / "src/modules/arc_tools.py",
    "panel": bundle / "docs/experiments/qwen38_light_ttt_airv4_panel_20260830.json",
}
for key, path in checks.items():
    if sha(path) != source[key]:
        raise SystemExit(f"frozen source hash mismatch: {key}")
PY

.venv/bin/python scripts/watch_qwen38_nested_loo_ttt_dashboard.py \
  --host "$host" --remote-root "$remote_root" --output "$dashboard.html" --once
cp --reflink=auto "$dashboard.html" "$dashboard.json" "$work/"
systemctl --user stop "$dashboard_unit" 2>/dev/null || true
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"

touch "$work/AUDIT_COMPLETE"
manifest=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)
stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$stage/"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
stage=
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable nested-LOO archive complete: $archive"
