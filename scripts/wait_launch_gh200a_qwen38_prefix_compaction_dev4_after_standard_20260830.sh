#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_standard_noprecommit_stage1800_confirm15_c8_gh200a_20260830
bundle_name=qwen38-prefix-compaction-dev4-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_control=/home/ubuntu/arc2026/eval_out/qwen38_prefix_compaction_dev4_control_c4_gh200a_20260830
remote_candidate=/home/ubuntu/arc2026/eval_out/qwen38_prefix_compaction_dev4_candidate_c4_gh200a_20260830
eval_unit=arc-gh200a-qwen38-prefix-compaction-dev4-paired-20260830.service
control_dashboard_unit=arc-dashboard-gh200a-qwen38-prefix-compaction-dev4-control-20260830.service
candidate_dashboard_unit=arc-dashboard-gh200a-qwen38-prefix-compaction-dev4-candidate-20260830.service
finalizer_unit=arc-finalize-gh200a-qwen38-prefix-compaction-dev4-20260830.service
launcher=$remote_bundle/scripts/launch_gh200a_qwen38_prefix_compaction_dev4_20260830.sh
archive=/media/jcole75/8T/arc2026-runs/qwen38_prefix_compaction_dev4_paired_gh200a_20260830
tasks=332f06d7,446ef5d2,581f7754,dd6b8c4b
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
tmp=
cleanup() { [[ -z "$tmp" || ! -d "$tmp" ]] || rm -rf -- "$tmp"; }
trap cleanup EXIT

[[ ! -e "$archive" ]]
if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -d '$remote_bundle'"; then
  # This successor was staged before later runner edits.  Reuse only that
  # immutable, self-verifying bundle instead of rebuilding from a dirty tree.
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test ! -e '$remote_control' && test ! -e '$remote_candidate' && cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
else
  tmp=$(mktemp -d /tmp/qwen38-prefix-compaction-dev4-bundle.XXXXXX)
  mkdir -p "$tmp/scripts" "$tmp/src/modules" "$tmp/docs/experiments" "$tmp/eval_out"
  cp "$repo/scripts/run_nvarc_opencode_fallback.py" \
    "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
    "$repo/scripts/arc_eval_parse.py" \
    "$repo/scripts/launch_gh200a_qwen38_prefix_compaction_dev4_20260830.sh" \
    "$tmp/scripts/"
  cp "$repo/src/modules/arc_tools.py" "$repo/src/modules/nvarc_opencode_ensemble.py" \
    "$repo/src/modules/opencode_arc_runner.py" "$tmp/src/modules/"
  cp "$repo/docs/experiments/qwen38_prefix_compaction_dev4_panel_20260830.json" \
    "$repo/docs/experiments/qwen38_prefix_compaction_dev4_plan_20260830.json" \
    "$tmp/docs/experiments/"
  cp "$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json" "$tmp/eval_out/"
  cp "$repo/eval_out/qwen38_prefix_compaction_dev4_control_dashboard_settings_20260830.json" \
    "$repo/eval_out/qwen38_prefix_compaction_dev4_candidate_dashboard_settings_20260830.json" \
    "$tmp/eval_out/"

  python3 - "$tmp" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan = json.loads((root / "docs/experiments/qwen38_prefix_compaction_dev4_plan_20260830.json").read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
expected = plan["source_contract"]
checks = {
    "challenge_sha256": Path("/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"),
    "runner_sha256": root / "scripts/run_nvarc_opencode_fallback.py",
    "protocol_sha256": root / "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "ensemble_sha256": root / "src/modules/nvarc_opencode_ensemble.py",
    "opencode_runner_sha256": root / "src/modules/opencode_arc_runner.py",
    "empty_nvarc_sha256": root / "eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json",
}
for key, path in checks.items():
    if sha(path) != expected[key]:
        raise SystemExit(f"{key} mismatch")
PY
  (cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
  (cd "$tmp" && sha256sum -c --quiet SHA256SUMS)
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test ! -e '$remote_control' && test ! -e '$remote_candidate' && mkdir '$remote_bundle'"
  rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
fi
say 'paired prefix-compaction dev4 bundle staged; waiting for audited standard no-precommit predecessor'

while [[ ! -e "$predecessor/AUDIT_COMPLETE" && ! -e "$predecessor/AUDIT_COMPLETE_WITH_EXCEPTIONS" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_control' && test ! -e '$remote_candidate'
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[r]un_qwen38_light_ttt_airv.py|[e]valuate_candidate_input_verifier.py' | grep -q .
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=RuntimeMaxSec=5400 --property=TimeoutStopSec=90 /bin/bash '$launcher'
"
for _ in $(seq 1 120); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl is-active --quiet '$eval_unit' && test -s '$remote_control/evaluator.pid'"; then
    break
  fi
  sleep 2
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemctl is-active --quiet '$eval_unit'; test -s '$remote_control/evaluator.pid'; test ! -e '$remote_control/FAILED'; curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"

mkdir -p "$dashboard_dir"
systemd-run --user --unit="$control_dashboard_unit" --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$remote_control/records.json" --final "$remote_control/submission.json" \
  --pid "$remote_control/evaluator.pid" --scratch-root "$remote_control/scratch" \
  --challenges "$challenges" --solutions "$solutions" --task-ids "$tasks" \
  --output "$dashboard_dir/grouped-gh200a-qwen38-prefix-compaction-dev4-control-20260830.html" \
  --settings-json "$repo/eval_out/qwen38_prefix_compaction_dev4_control_dashboard_settings_20260830.json" --refresh 15
systemd-run --user --unit="$candidate_dashboard_unit" --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$remote_candidate/records.json" --final "$remote_candidate/submission.json" \
  --pid "$remote_candidate/evaluator.pid" --scratch-root "$remote_candidate/scratch" \
  --challenges "$challenges" --solutions "$solutions" --task-ids "$tasks" \
  --output "$dashboard_dir/grouped-gh200a-qwen38-prefix-compaction-dev4-candidate-20260830.html" \
  --settings-json "$repo/eval_out/qwen38_prefix_compaction_dev4_candidate_dashboard_settings_20260830.json" --refresh 15
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200a_qwen38_prefix_compaction_dev4_20260830.sh"
say "launched $eval_unit after audited standard no-precommit handoff"
