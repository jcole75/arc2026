#!/usr/bin/env bash
set -euo pipefail

profile=${1:?usage: monitor_archive_gh200_airv8_20260828.sh A|B}
repo=/home/jcole75/arc2026
archive_parent=/media/jcole75/8T/arc2026-runs
task_ids=221dfab4,2d0172a1,332f06d7,446ef5d2,53fb4810,581f7754,7666fa5d,78332cb0,7b0280bc,88bcf3b4,8f215267,9bbf930d,b6f77b65,dd6b8c4b,e12f9a14
views=identity,rot90,rot180,rot270,hmirror,vmirror,dmirror,cmirror

case "$profile" in
  A)
    host=192.222.50.245
    unit=arc-gh200a-low-airv8-after-second15-20260828.service
    remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_low_directcode_airv8_consensus6_holdout15_hostA_20260828
    archive_name=gh200a-qwen38-27b-low-directcode-airv8-consensus6-holdout15-20260828
    ;;
  B)
    host=192.222.56.189
    unit=arc-gh200b-medium-airv8-after-second15-20260828.service
    remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_medium_directcode_airv8_consensus6_holdout15_hostB_20260828
    archive_name=gh200b-qwen38-27b-medium-directcode-airv8-consensus6-holdout15-20260828
    ;;
  *)
    echo "profile must be A or B" >&2
    exit 2
    ;;
esac

archive_dir="$archive_parent/$archive_name"
[[ ! -e "$archive_dir" ]] || {
  echo "archive target already exists: $archive_dir" >&2
  exit 1
}

echo "[$(date -Is)] waiting for $unit on ubuntu@$host"
while true; do
  if ! active_state=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "ubuntu@$host" \
    systemctl show --property=ActiveState --value "$unit"); then
    echo "[$(date -Is)] transient SSH failure while polling $unit; retrying" >&2
    sleep 20
    continue
  fi
  case "$active_state" in
    active | activating | deactivating)
      sleep 20
      ;;
    inactive | failed)
      break
      ;;
    *)
      echo "[$(date -Is)] unexpected unit state '$active_state'; retrying" >&2
      sleep 20
      ;;
  esac
done

unit_result=
for _ in 1 2 3 4 5 6; do
  if unit_result=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "ubuntu@$host" \
    systemctl show --property=Result --value "$unit"); then
    break
  fi
  sleep 10
done
if [[ "$unit_result" != success ]]; then
  echo "terminal unit result is not success: ${unit_result:-unavailable}" >&2
  exit 1
fi

ssh -o BatchMode=yes -o ConnectTimeout=10 "ubuntu@$host" \
  test -s "$remote_root/result.json"

stage=$(mktemp -d "$archive_parent/.${archive_name}.staging.XXXXXX")
run_root="$stage/$(basename "$remote_root")"
mkdir -p "$run_root"
rsync -a --protect-args "ubuntu@$host:$remote_root/" "$run_root/"

python3 "$repo/scripts/audit_airv_result.py" \
  --result "$run_root/result.json" \
  --scratch-root "$run_root/scratch" \
  --challenges "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  --solutions "$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
  --expected-task-ids "$task_ids" \
  --expected-views "$views" \
  --expected-consensus-min-votes 6 \
  --require-filesystem-sandboxed \
  --fail-on-forbidden-access \
  --output "$stage/independent_audit.json"

python3 - "$stage/independent_audit.json" "$stage/AUDIT.md" "$host" "$unit" <<'PY'
import json
import pathlib
import sys

audit_path, output_path, host, unit = sys.argv[1:]
audit = json.loads(pathlib.Path(audit_path).read_text())
scores = audit["scores"]
runtime = audit["runtime"]
coverage = audit["coverage"]
protocol = audit["protocol"]
text = f"""# Independent AIRV8 terminal audit

- Host: `{host}`
- Unit: `{unit}`
- Audit status: `{'PASS' if audit['ok'] else 'FAIL'}`
- Coverage: {coverage['tasks']} tasks, {coverage['queries']} queries, {coverage['rollouts']} rotated rollouts
- Official task-macro: {scores['official_task_macro_points']}/{scores['official_task_macro_denominator']}
- Query exact top-1/top-2: {scores['query_exact_top1']}/{scores['query_exact_top2']}
- Consensus queries accepted: {scores['consensus_queries_accepted']}
- Reported wall: {runtime['reported_wall_seconds']} seconds
- View errors: {runtime['view_errors']}
- Labels deferred until scoring: {protocol['solution_labels_deferred_until_scoring']}
- Filesystem sandboxed: {protocol['filesystem_sandboxed']}
- Forbidden tool-argument hits: {len(protocol['forbidden_tool_argument_hits'])}
- Strict no-test-execution: false

AIRV is label-safe here, but candidate programs are allowed to execute on the
unlabeled test input.  Therefore this result is an official ARC task-macro
score, not the separate strict no-test-execution score.
"""
pathlib.Path(output_path).write_text(text)
PY

(
  cd "$run_root"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum >"$stage/run.SHA256SUMS"
  mv "$stage/run.SHA256SUMS" SHA256SUMS
  sha256sum -c SHA256SUMS
)
tar -czf "$stage/run.tar.gz" -C "$stage" "$(basename "$run_root")"
(
  cd "$stage"
  sha256sum AUDIT.md independent_audit.json run.tar.gz >SHA256SUMS
  sha256sum -c SHA256SUMS
)
mv "$stage" "$archive_dir"
echo "[$(date -Is)] archived verified AIRV8 result at $archive_dir"
