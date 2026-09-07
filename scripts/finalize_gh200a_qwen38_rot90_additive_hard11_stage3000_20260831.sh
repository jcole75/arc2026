#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_rot90_additive_hard11_stage3000_c8_gh200a_20260831
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-rot90-additive-hard11-stage3000-20260831
archive=/media/jcole75/8T/arc2026-runs/qwen38_rot90_additive_hard11_stage3000_c8_gh200a_20260831
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200a-qwen38-rot90-additive-hard11-stage3000-20260831.html
dashboard_settings=$repo/eval_out/qwen38_rot90_additive_hard11_stage3000_dashboard_settings_20260831.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
candidate_bank=$repo/docs/experiments/w512_candidate_verifier_expanded_nvfp4_full30_bank_v1_20260830.json
runtime_tool=$repo/src/modules/arc_tools.py
tasks=3dc255db,4c416de3,581f7754,78332cb0,9bbf930d,abc82100,b6f77b65,c7f57c3e,d35bdbdc,e12f9a14,f560132c

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]

while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'remote rot90 hard11 generation failed' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'; cd '$remote_bundle'; sha256sum -c --quiet SHA256SUMS"

work=$(mktemp -d /tmp/qwen38-rot90-hard11-finalize.XXXXXX)
archive_stage=
cleanup() {
  [[ ! -d "${work:-}" ]] || rm -rf -- "$work"
  [[ -z "${archive_stage:-}" || ! -d "$archive_stage" ]] || rm -rf -- "$archive_stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/bundle"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/bundle/"
cp --reflink=auto \
  scripts/finalize_gh200a_qwen38_rot90_additive_hard11_stage3000_20260831.sh \
  scripts/analyze_qwen38_rot90_additive_hard11_20260831.py \
  scripts/independent_rescore_opencode_records.py \
  scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py \
  "$dashboard_settings" "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" --solutions "$solutions" \
  --output "$work/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/raw_final.records.json" \
  --challenges "$work/bundle/prepared/rot90_challenges.json" \
  --scratch-root "$work/run/scratch" \
  --runtime-tool "$runtime_tool" --output "$work/sandbox_audit.json"
set +e
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/raw_final.records.json" \
  --challenges "$work/bundle/prepared/rot90_challenges.json" \
  --panel-manifest "$work/bundle/prepared/hard11_panel.json" \
  --panel dev --output "$work/static_protocol_audit.json" >/dev/null
static_rc=$?
set -e
if [[ "$static_rc" -ne 0 && "$static_rc" -ne 1 ]]; then
  say "unexpected static audit rc=$static_rc" >&2
  exit 14
fi
.venv/bin/python scripts/analyze_qwen38_rot90_additive_hard11_20260831.py \
  --candidate-bank "$candidate_bank" --solutions "$solutions" \
  --submission "$work/run/submission.json" --records "$work/run/final.records.json" \
  --panel "$work/bundle/prepared/hard11_panel.json" \
  --independent-score "$work/independent_score.json" \
  --sandbox-audit "$work/sandbox_audit.json" \
  --static-audit "$work/static_protocol_audit.json" \
  --output "$work/comparison.json"

mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host local --records "$work/run/final.records.json" \
  --final "$work/run/submission.json" --scratch-root "$work/run/scratch" \
  --challenges "$challenges" --solutions "$solutions" --task-ids "$tasks" \
  --output "$dashboard" --settings-json "$dashboard_settings" --once
cp --reflink=auto "$dashboard" "${dashboard%.html}.json" "$work/"

touch "$work/AUDIT_COMPLETE"
manifest_tmp=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$manifest_tmp")
mv "$manifest_tmp" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)
archive_stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$archive_stage/"
(cd "$archive_stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$archive_stage"
mv "$archive_stage" "$archive"
archive_stage=
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "printf '%s\n' \"\$(date -Is)\" >'$remote_root/AUDIT_COMPLETE'"
say "immutable rot90 additive hard11 archive complete: $archive"
