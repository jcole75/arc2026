#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_primary_preserving_hard15_stage1200_c8_gh200b_20260830
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-primary-preserving-hard15-stage1200-20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_primary_preserving_hard15_stage1200_c8_gh200b_20260830
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200b-primary-preserving-hard15-stage1200-20260830.html
dashboard_unit=arc-dashboard-gh200b-qwen38-primary-preserving-hard15-stage1200-20260830.service
plan=$repo/docs/experiments/qwen38_primary_preserving_hard15_stage1200_gh200b_plan_20260830.json
panel=$repo/staging/qwen38-primary-preserving-hard15-stage1200-20260830/hard15_panel.json
baseline=$repo/staging/qwen38-primary-preserving-hard15-stage1200-20260830/baseline_primary_submission.json
baseline_manifest=$repo/staging/qwen38-primary-preserving-hard15-stage1200-20260830/baseline_primary_manifest.json
dashboard_settings=$repo/eval_out/qwen38_primary_preserving_hard15_stage1200_dashboard_settings_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
reference=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/dashboard.json
tasks=221dfab4,247ef758,3dc255db,409aa875,446ef5d2,4c416de3,581f7754,62593bfd,78332cb0,88bcf3b4,9bbf930d,abc82100,b6f77b65,c7f57c3e,d35bdbdc

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ -s "$plan" && -s "$panel" && -s "$baseline" && -s "$baseline_manifest" ]]

say 'waiting for the hard15 stage-1200 evaluator to finish'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'hard15 stage-1200 generation failed' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'; cd '$remote_bundle'; sha256sum -c --quiet SHA256SUMS"

work=$(mktemp -d /tmp/qwen38-hard15-stage1200-finalize.XXXXXX)
archive_stage=
cleanup() {
  if [[ -n "${work:-}" && -d "$work" ]]; then
    rm -rf -- "$work"
  fi
  if [[ -n "${archive_stage:-}" && -d "$archive_stage" ]]; then
    rm -rf -- "$archive_stage"
  fi
}
trap cleanup EXIT

mkdir -p "$work/run" "$work/bundle"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/bundle/"
cp --reflink=auto "$plan" "$panel" "$baseline" "$baseline_manifest" \
  "$dashboard_settings" \
  scripts/prepare_qwen38_primary_preserving_hard15_stage1200_20260830.py \
  scripts/launch_gh200b_qwen38_primary_preserving_hard15_stage1200_20260830.sh \
  scripts/finalize_gh200b_qwen38_primary_preserving_hard15_stage1200_20260830.sh \
  scripts/analyze_primary_preserving_hard15.py \
  scripts/independent_rescore_opencode_records.py \
  scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py \
  "$work/"

.venv/bin/python scripts/independent_rescore_opencode_records.py \
  --records "$work/run/final.records.json" \
  --solutions "$solutions" \
  --output "$work/independent_score.json"
.venv/bin/python scripts/audit_opencode_sandbox_run.py \
  --records "$work/run/final.records.json" \
  --challenges "$challenges" \
  --scratch-root "$work/run/scratch" \
  --runtime-tool "$runtime_tool" \
  --output "$work/sandbox_audit.json"
set +e
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" \
  --challenges "$challenges" \
  --panel-manifest "$panel" \
  --panel dev \
  --output "$work/static_protocol_audit.json" >/dev/null
static_rc=$?
set -e
if [[ "$static_rc" -ne 0 && "$static_rc" -ne 1 ]]; then
  say "unexpected static audit return code: $static_rc" >&2
  exit 14
fi
.venv/bin/python scripts/analyze_primary_preserving_hard15.py \
  --baseline "$baseline" \
  --final "$work/run/submission.json" \
  --records "$work/run/final.records.json" \
  --panel "$panel" \
  --manifest "$baseline_manifest" \
  --solutions "$solutions" \
  --independent-score "$work/independent_score.json" \
  --sandbox-audit "$work/sandbox_audit.json" \
  --static-audit "$work/static_protocol_audit.json" \
  --output "$work/comparison.json"

systemctl --user stop "$dashboard_unit" 2>/dev/null || true
mkdir -p "$dashboard_dir"
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host local \
  --records "$work/run/final.records.json" \
  --final "$work/run/submission.json" \
  --scratch-root "$work/run/scratch" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --task-ids "$tasks" \
  --output "$dashboard" \
  --settings-json "$dashboard_settings" \
  --reference-dashboard "$reference" \
  --once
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
say "immutable difficulty-selected hard15 archive complete: $archive"
