#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
confirm_plan=$repo/docs/experiments/architects_llada_arc15_hard61_80_confirm20_selected_plan_20260901.json
airv_plan=$repo/docs/experiments/qwen38_nothink_direct_airv4_arc15_hard51_60_dev10_plan_20260901.json
run_id=qwen38_nothink_direct_airv4_arc15_hard51_60_dev10_gh200b_20260901
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-nothink-direct-airv4-arc15-dev10-20260901
remote_unit=arc-gh200b-qwen38-nothink-direct-airv4-arc15-dev10-20260901.service
local_unit=arc-finalize-gh200b-qwen38-nothink-direct-airv4-arc15-dev10-20260901.service

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ "$(sha256sum "$airv_plan" | awk '{print $1}')" == 1b5525b241afa6fa256f7b12d8b8388b84cd8941f7311f276161b5ee8091df74 ]]

say "waiting for frozen LLaDA confirm20 audit"
while [[ ! -s "$confirm_plan" ]]; do sleep 20; done
confirm_run=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$confirm_plan")
[[ "$confirm_run" =~ ^architects_llada_arc15_hard61_80_confirm20_[a-zA-Z0-9_]+_step(0|5|16)_gh200b_20260901$ ]]
confirm_archive=/media/jcole75/8T/arc2026-runs/$confirm_run
while [[ ! -e "$confirm_archive/AUDIT_COMPLETE" ]]; do
  if systemctl --user is-failed --quiet \
    arc-finalize-gh200b-architects-llada-arc15-hard61-80-confirm20-selected-20260901.service; then
    say "LLaDA confirm20 finalizer failed" >&2
    exit 13
  fi
  sleep 20
done
(cd "$confirm_archive" && sha256sum -c --quiet SHA256SUMS)

if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]

bundle=$(mktemp -d /tmp/qwen38-nothink-airv4-bundle.XXXXXX)
cleanup() { [[ ! -d "$bundle" ]] || rm -rf -- "$bundle"; }
trap cleanup EXIT
mkdir -p "$bundle/data" "$bundle/scripts" "$bundle/src/modules"
install -m 0444 "$airv_plan" "$bundle/plan.json"
install -m 0555 scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py "$bundle/scripts/"
install -m 0555 scripts/audit_airv_result.py "$bundle/scripts/"
install -m 0444 scripts/arc_eval_parse.py "$bundle/scripts/arc_eval_parse.py"
install -m 0444 scripts/qwen38_arc_session_report.py "$bundle/scripts/qwen38_arc_session_report.py"
install -m 0555 scripts/launch_gh200b_qwen38_nothink_direct_airv4_arc15_dev10_20260901.sh "$bundle/scripts/"
install -m 0444 src/modules/arc_tools.py "$bundle/src/modules/arc_tools.py"
python3 - \
  data/arc-agi-1-5_eval_set_100_hard_challenges.json \
  data/arc-agi-1-5_eval_set_100_hard_solutions.json \
  "$bundle/data/arc15-hard51-80-challenges.json" \
  "$bundle/data/arc15-hard51-80-solutions.json" <<'PY'
import json
import sys
from pathlib import Path

challenges = json.loads(Path(sys.argv[1]).read_text())
solutions = json.loads(Path(sys.argv[2]).read_text())
task_ids = [f"task_{number}" for number in range(51, 81)]
challenge_subset = {
    task_id: {
        "train": challenges[task_id]["train"],
        "test": [{"input": row["input"]} for row in challenges[task_id]["test"]],
    }
    for task_id in task_ids
}
solution_subset = {task_id: solutions[task_id] for task_id in task_ids}
compact = {"sort_keys": True, "separators": (",", ":")}
Path(sys.argv[3]).write_text(json.dumps(challenge_subset, **compact) + "\n")
Path(sys.argv[4]).write_text(json.dumps(solution_subset, **compact) + "\n")
PY
[[ "$(sha256sum "$bundle/data/arc15-hard51-80-challenges.json" | awk '{print $1}')" == 0d5f81a0b5655d507533f50762268c21a322d5468f1a81059eec24cc61691563 ]]
[[ "$(sha256sum "$bundle/data/arc15-hard51-80-solutions.json" | awk '{print $1}')" == f76036222bb0df919c36fef4048e590fd201cc29c67d8f816d9d75e2eccaa13f ]]
manifest=$(mktemp)
(cd "$bundle" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$bundle/SHA256SUMS"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)

remote_stage=${remote_bundle}.staging.$$
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_bundle' && test ! -e '$remote_stage' && test ! -e '$remote_root' && mkdir -p '$remote_stage'"
rsync -a --checksum "$bundle/" "$host:$remote_stage/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$remote_stage' && sha256sum -c --quiet SHA256SUMS && mv '$remote_stage' '$remote_bundle'"
rm -rf -- "$bundle"

if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "systemctl is-active --quiet '$remote_unit' || systemctl is-failed --quiet '$remote_unit'"; then
  say "refusing duplicate or stale AIRV unit" >&2
  exit 17
fi
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo -n systemd-run --uid=ubuntu --gid=ubuntu --unit='${remote_unit%.service}' --collect --property=RuntimeMaxSec=2400 \
    env QWEN38_NOTHINK_AIRV_BUNDLE='$remote_bundle' /bin/bash \
    '$remote_bundle/scripts/launch_gh200b_qwen38_nothink_direct_airv4_arc15_dev10_20260901.sh'"

if systemctl --user is-active --quiet "$local_unit" || systemctl --user is-failed --quiet "$local_unit"; then
  say "refusing duplicate or stale AIRV finalizer" >&2
  exit 19
fi
systemd-run --user --unit="${local_unit%.service}" --collect --property=RuntimeMaxSec=3000 \
  /bin/bash "$repo/scripts/finalize_gh200b_qwen38_nothink_direct_airv4_arc15_dev10_20260901.sh"
say "reasoning-off direct AIRV4 dev10 and finalizer launched"
