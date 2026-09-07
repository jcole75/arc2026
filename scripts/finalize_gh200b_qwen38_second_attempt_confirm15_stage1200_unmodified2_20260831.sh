#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_primary_preserving_second_attempt_confirm15_stage1200_unmodified2_c8_gh200b_20260831
archive=/media/jcole75/8T/arc2026-runs/qwen38_primary_preserving_second_attempt_confirm15_stage1200_unmodified2_c8_gh200b_20260831
dashboard_dir=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard=$dashboard_dir/grouped-gh200b-primary-preserving-second-attempt-confirm15-stage1200-unmodified2-20260831.html
plan=$repo/docs/experiments/qwen38_second_attempt_confirm15_stage1200_unmodified2_gh200b_plan_20260831.json
panel=$repo/docs/experiments/qwen38_double_luna_confirm15_panel_20260830.json
reference=$repo/docs/experiments/qwen38_confirm15_frozen_primary_reference_dashboard_20260830.json
control_archive=/media/jcole75/8T/arc2026-runs/qwen38_double_luna_confirm15_archive_gh200a_20260830
production_root=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k
baseline=$control_archive/bundle/prepared/baseline_primary_submission.json
baseline_manifest=$control_archive/bundle/prepared/baseline_primary_manifest.json
dashboard_settings=$repo/eval_out/qwen38_second_attempt_confirm15_stage1200_unmodified2_dashboard_settings_20260831.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py
tasks=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]]
[[ -s "$plan" && -s "$panel" && -s "$reference" ]]
[[ -s "$baseline" && -s "$baseline_manifest" && -s "$dashboard_settings" ]]
[[ -d "$production_root" ]]

say 'waiting for the confirm15 stage-1200 early-handoff evaluator to finish'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/GENERATION_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say 'confirm15 stage-1200 early-handoff generation failed' >&2
    exit 13
  fi
  sleep 20
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/final.records.json' && test -s '$remote_root/submission.json' && test ! -e '$remote_root/FAILED'"

work=$(mktemp -d /tmp/qwen38-second-attempt-confirm15-stage1200-unmodified2-finalize.XXXXXX)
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

mkdir -p "$work/run"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
cp --reflink=auto "$plan" "$panel" "$reference" "$baseline" \
  "$baseline_manifest" "$dashboard_settings" \
  scripts/launch_gh200b_qwen38_second_attempt_confirm15_stage1200_unmodified2_20260831.sh \
  scripts/finalize_gh200b_qwen38_second_attempt_confirm15_stage1200_unmodified2_20260831.sh \
  scripts/compare_primary_preserving_second_attempt.py \
  scripts/compare_primary_preserving_second_attempt_to_production.py \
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
.venv/bin/python scripts/audit_arc2_skill_v2_code.py \
  --records "$work/run/final.records.json" \
  --challenges "$challenges" \
  --panel-manifest "$panel" \
  --panel dev \
  --output "$work/static_protocol_audit.json" >/dev/null
.venv/bin/python scripts/compare_primary_preserving_second_attempt.py \
  --baseline "$baseline" \
  --final "$work/run/submission.json" \
  --baseline-manifest "$baseline_manifest" \
  --records "$work/run/final.records.json" \
  --independent-score "$work/independent_score.json" \
  --sandbox-audit "$work/sandbox_audit.json" \
  --static-audit "$work/static_protocol_audit.json" \
  --panel "$panel" \
  --panel-key dev_task_ids \
  --solutions "$solutions" \
  --stage-timeout 1200 \
  --matched-control-wall 2712.58 \
  --matched-control-delta 2.0 \
  --output "$work/comparison.json"
.venv/bin/python scripts/compare_primary_preserving_second_attempt_to_production.py \
  --production-root "$production_root" \
  --second-attempt-submission "$work/run/submission.json" \
  --panel "$panel" \
  --panel-key dev_task_ids \
  --solutions "$solutions" \
  --output "$work/production_primary_union_comparison.json" >/dev/null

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
say "immutable confirm15 stage-1200 early-handoff archive complete: $archive"
