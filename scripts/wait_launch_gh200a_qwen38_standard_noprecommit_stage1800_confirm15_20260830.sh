#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_pre24k_cap1800_confirm15_c8_gh200a_20260830
bundle_name=qwen38-standard-noprecommit-stage1800-confirm15-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_standard_noprecommit_stage1800_confirm15_c8_gh200a_20260830
eval_unit=arc-gh200a-qwen38-standard-noprecommit-stage1800-confirm15-20260830.service
dashboard_unit=arc-dashboard-gh200a-qwen38-standard-noprecommit-stage1800-confirm15-20260830.service
finalizer_unit=arc-finalize-gh200a-qwen38-standard-noprecommit-stage1800-confirm15-20260830.service
launcher=$remote_bundle/scripts/launch_gh200a_qwen38_standard_noprecommit_stage1800_confirm15_20260830.sh
archive=/media/jcole75/8T/arc2026-runs/qwen38_standard_noprecommit_stage1800_confirm15_c8_gh200a_20260830
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
tmp=$(mktemp -d /tmp/qwen38-standard-noprecommit-confirm15-bundle.XXXXXX)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT

[[ ! -e "$archive" ]]
mkdir -p "$tmp/scripts" "$tmp/src/modules" "$tmp/docs/experiments" "$tmp/eval_out"
cp "$repo/scripts/run_nvarc_opencode_fallback.py" \
  "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
  "$repo/scripts/arc_eval_parse.py" \
  "$repo/scripts/launch_gh200a_qwen38_standard_noprecommit_stage1800_confirm15_20260830.sh" \
  "$tmp/scripts/"
cp "$repo/src/modules/arc_tools.py" "$repo/src/modules/nvarc_opencode_ensemble.py" \
  "$repo/src/modules/opencode_arc_runner.py" "$tmp/src/modules/"
cp "$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json" \
  "$repo/docs/experiments/qwen38_standard_noprecommit_stage1800_confirm15_gh200a_plan_20260830.json" \
  "$tmp/docs/experiments/"
cp "$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json" "$tmp/eval_out/"
cp "$repo/eval_out/qwen38_standard_noprecommit_stage1800_confirm15_dashboard_settings_20260830.json" \
  "$tmp/dashboard_settings.json"

python3 - "$tmp" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan = json.loads((root / "docs/experiments/qwen38_standard_noprecommit_stage1800_confirm15_gh200a_plan_20260830.json").read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
expected = plan["source_contract"]
checks = {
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
  "test ! -e '$remote_bundle' && test ! -e '$remote_root' && mkdir -p '$remote_bundle'"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
say 'standard no-precommit confirm15 bundle staged; waiting for audited capped-pre24K predecessor'

while [[ ! -e "$predecessor/AUDIT_COMPLETE" ]]; do sleep 20; done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[r]un_qwen38_light_ttt_airv.py|[e]valuate_candidate_input_verifier.py' | grep -q .
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=90 /bin/bash '$launcher'
"
for _ in $(seq 1 120); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl is-active --quiet '$eval_unit' && test -s '$remote_root/evaluator.pid'"; then
    break
  fi
  sleep 2
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemctl is-active --quiet '$eval_unit'; test -s '$remote_root/evaluator.pid'; test ! -e '$remote_root/FAILED'"

systemd-run --user --unit="$dashboard_unit" --collect \
  "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
  --host "$host" --records "$remote_root/records.json" --final "$remote_root/submission.json" \
  --pid "$remote_root/evaluator.pid" --scratch-root "$remote_root/scratch" \
  --challenges "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  --solutions "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
  --task-ids "$tasks" \
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-standard-noprecommit-stage1800-confirm15-20260830.html \
  --settings-json "$repo/eval_out/qwen38_standard_noprecommit_stage1800_confirm15_dashboard_settings_20260830.json" --refresh 15
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200a_qwen38_standard_noprecommit_stage1800_confirm15_20260830.sh"
say "launched $eval_unit after audited predecessor handoff"
