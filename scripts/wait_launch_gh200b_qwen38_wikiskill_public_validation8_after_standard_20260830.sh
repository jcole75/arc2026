#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_standard_noprecommit_stage1200_dev15_c8_gh200b_20260830
bundle_name=qwen38-wikiskill-public-validation8-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_control=/home/ubuntu/arc2026/eval_out/qwen38_wikiskill_public_validation8_control_c4_gh200b_20260830
remote_treatment=/home/ubuntu/arc2026/eval_out/qwen38_wikiskill_public_validation8_treatment_c4_gh200b_20260830
eval_unit=arc-gh200b-qwen38-wikiskill-public-validation8-ab-20260830.service
control_dashboard_unit=arc-dashboard-gh200b-qwen38-wikiskill-public-validation8-control-20260830.service
treatment_dashboard_unit=arc-dashboard-gh200b-qwen38-wikiskill-public-validation8-treatment-20260830.service
finalizer_unit=arc-finalize-gh200b-qwen38-wikiskill-public-validation8-ab-20260830.service
launcher=$remote_bundle/scripts/launch_gh200b_qwen38_wikiskill_public_validation8_ab_20260830.sh
archive=/media/jcole75/8T/arc2026-runs/qwen38_wikiskill_public_validation8_ab_gh200b_20260830
tasks=00576224,007bbfb7,009d5c81,00d62c1b,00dbd492,017c7c7b,025d127b,03560426
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
challenges=$repo/data/arc-agi-2_training_challenges.json
solutions=$repo/data/arc-agi-2_training_solutions.json

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
tmp=$(mktemp -d /tmp/qwen38-wikiskill-public-validation8-bundle.XXXXXX)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT

[[ ! -e "$archive" ]]
mkdir -p "$tmp/scripts" "$tmp/src/modules" "$tmp/docs/experiments" \
  "$tmp/eval_out/arc2_wikiskill_public_process_v1_20260830" "$tmp/data"
cp "$repo/scripts/run_nvarc_opencode_fallback.py" \
  "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
  "$repo/scripts/arc_eval_parse.py" \
  "$repo/scripts/launch_gh200b_qwen38_wikiskill_public_validation8_ab_20260830.sh" \
  "$tmp/scripts/"
cp "$repo/src/modules/arc_tools.py" "$repo/src/modules/nvarc_opencode_ensemble.py" \
  "$repo/src/modules/opencode_arc_runner.py" "$tmp/src/modules/"
cp "$repo/docs/experiments/qwen38_wikiskill_public_validation8_panel_20260830.json" \
  "$repo/docs/experiments/qwen38_wikiskill_public_validation8_ab_plan_20260830.json" \
  "$tmp/docs/experiments/"
cp "$repo/eval_out/arc2_training1000_empty_submission_20260830.json" "$tmp/eval_out/"
cp "$repo/eval_out/arc2_wikiskill_public_process_v1_20260830/"* \
  "$tmp/eval_out/arc2_wikiskill_public_process_v1_20260830/"
cp "$repo/data/arc-agi-2_training_challenges.json" "$tmp/data/"

python3 - "$tmp" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan_path = root / "docs/experiments/qwen38_wikiskill_public_validation8_ab_plan_20260830.json"
panel_path = root / "docs/experiments/qwen38_wikiskill_public_validation8_panel_20260830.json"
plan = json.loads(plan_path.read_text())
panel = json.loads(panel_path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
expected = plan["source_contract"]
checks = {
    "public_challenges_sha256": root / "data/arc-agi-2_training_challenges.json",
    "empty_submission_sha256": root / "eval_out/arc2_training1000_empty_submission_20260830.json",
    "runner_sha256": root / "scripts/run_nvarc_opencode_fallback.py",
    "protocol_sha256": root / "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "ensemble_sha256": root / "src/modules/nvarc_opencode_ensemble.py",
    "opencode_runner_sha256": root / "src/modules/opencode_arc_runner.py",
}
for key, path in checks.items():
    if sha(path) != expected[key]:
        raise SystemExit(f"{key} mismatch")
if sha(panel_path) != plan["panel"]["manifest_sha256"]:
    raise SystemExit("panel manifest mismatch")
skill = root / plan["wikiskill_layers"]["skill"]["path"]
if sha(skill) != plan["wikiskill_layers"]["skill"]["sha256"]:
    raise SystemExit("skill addendum mismatch")
if panel.get("selection_used_solution_labels") is not False:
    raise SystemExit("panel is not label-free")
if len(list(root.rglob("*solutions*"))):
    raise SystemExit("solution-labelled file present in generation bundle")
process_root = root / "eval_out/arc2_wikiskill_public_process_v1_20260830"
for line in (process_root / "SHA256SUMS").read_text().splitlines():
    expected_sha, name = line.split(maxsplit=1)
    if sha(process_root / name) != expected_sha:
        raise SystemExit(f"process-layer manifest mismatch: {name}")
PY
(cd "$tmp" && find . -type f ! -name .BUNDLE_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >.BUNDLE_SHA256SUMS)
(cd "$tmp" && sha256sum -c --quiet .BUNDLE_SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_bundle' && test ! -e '$remote_control' && test ! -e '$remote_treatment' && mkdir -p '$remote_bundle'"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$remote_bundle' && sha256sum -c --quiet .BUNDLE_SHA256SUMS && ! find . -type f -iname '*solutions*' | grep -q ."
say 'public WikiSkill validation8 A/B bundle staged without solution labels; waiting for audited standard no-precommit predecessor'

while [[ ! -e "$predecessor/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_control' && test ! -e '$remote_treatment'
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[r]un_qwen38_light_ttt_airv.py|[e]valuate_candidate_input_verifier.py' | grep -q .
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=RuntimeMaxSec=6000 --property=TimeoutStopSec=90 /bin/bash '$launcher'
"
for _ in $(seq 1 120); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl is-active --quiet '$eval_unit' && test -s '$remote_control/evaluator.pid' && test -s '$remote_treatment/evaluator.pid'"; then
    break
  fi
  sleep 2
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemctl is-active --quiet '$eval_unit'; test -s '$remote_control/evaluator.pid'; test -s '$remote_treatment/evaluator.pid'; test ! -e '$remote_control/FAILED'; test ! -e '$remote_treatment/FAILED'; curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"

mkdir -p "$dashboard_dir"
systemd-run --user --unit="$control_dashboard_unit" --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$remote_control/records.json" --final "$remote_control/submission.json" \
  --pid "$remote_control/evaluator.pid" --scratch-root "$remote_control/scratch" \
  --challenges "$challenges" --solutions "$solutions" --task-ids "$tasks" \
  --output "$dashboard_dir/grouped-gh200b-qwen38-wikiskill-public-validation8-control-20260830.html" \
  --settings-json "$repo/eval_out/qwen38_wikiskill_public_validation8_control_dashboard_settings_20260830.json" --refresh 15
systemd-run --user --unit="$treatment_dashboard_unit" --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$remote_treatment/records.json" --final "$remote_treatment/submission.json" \
  --pid "$remote_treatment/evaluator.pid" --scratch-root "$remote_treatment/scratch" \
  --challenges "$challenges" --solutions "$solutions" --task-ids "$tasks" \
  --output "$dashboard_dir/grouped-gh200b-qwen38-wikiskill-public-validation8-treatment-20260830.html" \
  --settings-json "$repo/eval_out/qwen38_wikiskill_public_validation8_treatment_dashboard_settings_20260830.json" --refresh 15
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200b_qwen38_wikiskill_public_validation8_ab_20260830.sh"
say "launched $eval_unit after audited standard no-precommit handoff"
