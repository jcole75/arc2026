#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
k7=/media/jcole75/8T/arc2026-runs/qwen38_native_dflash2_l4_gate_gh200b_20260830
mtp1=/media/jcole75/8T/arc2026-runs/qwen38_native_mtp1_l4_gate_gh200b_20260830
k4=/media/jcole75/8T/arc2026-runs/qwen38_native_dflash2_k4_l4_gate_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_native_specdecode_easy4_quality_gate_gh200b_20260830
bundle_name=qwen38-native-specdecode-easy4-quality-gate-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_native_specdecode_easy4_quality_gate_gh200b_20260830
remote_unit=arc-gh200b-qwen38-native-specdecode-easy4-quality-gate-20260830.service
control_dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-qwen38-native-specdecode-easy4-control-20260830
challenger_dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-qwen38-native-specdecode-easy4-challenger-20260830
control_dashboard_unit=arc-dashboard-gh200b-native-specdecode-easy4-control-20260830.service
challenger_dashboard_unit=arc-dashboard-gh200b-native-specdecode-easy4-challenger-20260830.service
tasks=332f06d7,53fb4810,7666fa5d,8f215267
plan=$repo/docs/experiments/qwen38_native_specdecode_easy4_quality_gate_gh200b_plan_20260830.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cleanup() { [[ -n "${tmp:-}" && -d "$tmp" ]] && rm -rf -- "$tmp"; }
trap cleanup EXIT

for predecessor in "$k7" "$mtp1" "$k4"; do
  # The synthetic speed-gate collectors seal their immutable archives with a
  # verified SHA256SUMS plus RESULT_COMPLETE.  AUDIT_COMPLETE is reserved for
  # the downstream label-bearing ARC quality gate, so waiting for it here
  # would deadlock after all three speed gates had actually finished.
  while [[ ! -e "$predecessor/RESULT_COMPLETE" ]]; do sleep 20; done
  (cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
done
[[ ! -e "$archive" ]]

tmp=$(mktemp -d /tmp/qwen38-native-specdecode-quality-bundle.XXXXXX)
mkdir -p "$tmp/scripts" "$tmp/src/modules" "$tmp/docs/experiments" "$tmp/inputs" "$tmp/dashboard_settings"
python3 "$repo/scripts/select_native_specdecode_candidate.py" \
  --dflash-k7 "$k7/result.json" --mtp1 "$mtp1/result.json" --dflash-k4 "$k4/result.json" \
  --output "$tmp/selection.json" >"$tmp/selection.stdout.log"
cp "$plan" "$tmp/docs/experiments/"

if [[ "$(jq -r '.selected == null' "$tmp/selection.json")" == true ]]; then
  mkdir -p "$archive"
  cp "$tmp/selection.json" "$tmp/selection.stdout.log" "$plan" "$archive/"
  printf 'No synthetic arm passed both 1.10x gates; MTP2 retained.\n' >"$archive/SKIPPED_NO_PROMOTED_CANDIDATE"
  (cd "$archive" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  touch "$archive/AUDIT_COMPLETE"
  say 'no native speculative decoder passed; quality gate skipped fail-closed'
  exit 0
fi

cp "$repo/scripts/run_gh200b_qwen38_native_specdecode_easy4_quality_gate_20260830.sh" \
  "$repo/scripts/run_nvarc_opencode_fallback.py" "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" \
  "$repo/scripts/arc_eval_parse.py" "$tmp/scripts/"
cp "$repo/src/modules/arc_tools.py" "$repo/src/modules/nvarc_opencode_ensemble.py" \
  "$repo/src/modules/opencode_arc_runner.py" "$tmp/src/modules/"
cp "$repo/eval_out/gh200a_kaggle_bounded8k_code32k_easy4_challenges_20260829.json" "$tmp/inputs/easy4_challenges.json"
cp "$repo/eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json" "$tmp/inputs/empty_nvarc.json"
cp "$repo/eval_out/qwen38_native_specdecode_easy4_control_dashboard_settings_20260830.json" "$tmp/dashboard_settings/control.json"
cp "$repo/eval_out/qwen38_native_specdecode_easy4_challenger_dashboard_settings_20260830.json" "$tmp/dashboard_settings/challenger.json"
(cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test ! -e '$remote_bundle' -a ! -e '$remote_root' && mkdir -p '$remote_bundle'"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemd-run --unit='$remote_unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=120 /bin/bash '$remote_bundle/scripts/run_gh200b_qwen38_native_specdecode_easy4_quality_gate_20260830.sh'"

start_dashboard() {
  local arm=$1 unit=$2 output=$3
  local arm_root=$remote_root/$arm
  while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$arm_root/evaluator.pid'"; do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then return 1; fi
    sleep 5
  done
  systemd-run --user --unit="$unit" --collect \
    "$repo/.venv/bin/python" "$repo/scripts/watch_arc_taskgroup_dashboard.py" \
    --host "$host" --records "$arm_root/records.json" --final "$arm_root/submission.json" \
    --pid "$arm_root/evaluator.pid" --scratch-root "$arm_root/scratch" \
    --challenges "$challenges" --solutions "$solutions" --task-ids "$tasks" \
    --output "$output.html" --settings-json "$arm_root/dashboard_settings.json" --refresh 15
}

start_dashboard control "$control_dashboard_unit" "$control_dashboard"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/control/COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then exit 1; fi
  sleep 10
done
start_dashboard challenger "$challenger_dashboard_unit" "$challenger_dashboard"

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/RESULT_COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then exit 1; fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_root' && sha256sum -c --quiet SHA256SUMS"

for dashboard in "$control_dashboard" "$challenger_dashboard"; do
  for _ in $(seq 1 30); do
    if [[ -s "$dashboard.json" ]] && python3 - "$dashboard.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); s=d.get('state') or {}; q=d.get('summary') or {}
raise SystemExit(0 if s.get('final') or q.get('run_final') else 1)
PY
    then break; fi
    sleep 5
  done
done
systemctl --user stop "$control_dashboard_unit" "$challenger_dashboard_unit" 2>/dev/null || true

collection=$(mktemp -d /media/jcole75/8T/arc2026-runs/.qwen38-native-specdecode-quality.XXXXXX)
rsync -a --checksum "$host:$remote_root/" "$collection/"
(cd "$collection" && sha256sum -c --quiet SHA256SUMS)
mv "$collection/SHA256SUMS" "$collection/REMOTE_SHA256SUMS"
for arm in control challenger; do
  "$repo/.venv/bin/python" "$repo/scripts/independent_rescore_opencode_records.py" \
    --records "$collection/$arm/final.records.json" --solutions "$solutions" \
    --output "$collection/$arm/independent_score.json"
  "$repo/.venv/bin/python" "$repo/scripts/audit_opencode_sandbox_run.py" \
    --records "$collection/$arm/final.records.json" --challenges "$challenges" \
    --scratch-root "$collection/$arm/scratch" --runtime-tool "$runtime_tool" \
    --output "$collection/$arm/sandbox_audit.json"
done
set +e
"$repo/.venv/bin/python" "$repo/scripts/compare_specdecode_easy4_quality.py" \
  --control-score "$collection/control/independent_score.json" \
  --challenger-score "$collection/challenger/independent_score.json" \
  --control-audit "$collection/control/sandbox_audit.json" \
  --challenger-audit "$collection/challenger/sandbox_audit.json" \
  --selection "$collection/selection.json" --output "$collection/comparison.json" \
  >"$collection/comparison.stdout.log"
compare_rc=$?
set -e
printf '%s\n' "$compare_rc" >"$collection/comparison.exit_code.txt"
cp "$control_dashboard.html" "$control_dashboard.json" "$collection/"
cp "$challenger_dashboard.html" "$challenger_dashboard.json" "$collection/"
touch "$collection/AUDIT_COMPLETE"
(cd "$collection" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$collection" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$collection"
mv "$collection" "$archive"
say "immutable native speculative-decoding quality archive complete: $archive"
