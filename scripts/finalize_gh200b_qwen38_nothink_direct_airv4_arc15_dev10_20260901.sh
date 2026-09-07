#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
run_id=qwen38_nothink_direct_airv4_arc15_hard51_60_dev10_gh200b_20260901
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
remote_bundle=/home/ubuntu/arc2026-staged/qwen38-nothink-direct-airv4-arc15-dev10-20260901
archive=/media/jcole75/8T/arc2026-runs/$run_id
tasks=task_51,task_52,task_53,task_54,task_55,task_56,task_57,task_58,task_59,task_60
views=identity,rot90,rot180,rot270

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]

say "waiting for reasoning-off direct AIRV4 dev10"
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-nothink-airv4-dev10-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle" "$work/source"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)
install -m 0444 scripts/audit_airv_result.py "$work/source/audit_airv_result.py"
install -m 0444 "$0" "$work/source/finalize.sh"

python3 scripts/audit_airv_result.py \
  --result "$work/run/result.json" \
  --challenges "$work/frozen_bundle/data/arc15-hard51-80-challenges.json" \
  --solutions "$work/frozen_bundle/data/arc15-hard51-80-solutions.json" \
  --expected-task-ids "$tasks" \
  --expected-views "$views" \
  --expected-consensus-min-votes 3 \
  --fail-on-forbidden-access \
  --output "$work/run/controller_independent_airv_audit.json"

python3 - "$work" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
run = root / "run"
bundle = root / "frozen_bundle"
plan = json.loads((run / "plan.json").read_text())
frozen_plan = json.loads((bundle / "plan.json").read_text())
result = json.loads((run / "result.json").read_text())
remote_audit = json.loads((run / "independent_airv_audit.json").read_text())
audit = json.loads((run / "controller_independent_airv_audit.json").read_text())
summary = json.loads((run / "summary.json").read_text())

if plan != frozen_plan:
    raise SystemExit("run plan differs from frozen bundle")
if hashlib.sha256((run / "plan.json").read_bytes()).hexdigest() != "1b5525b241afa6fa256f7b12d8b8388b84cd8941f7311f276161b5ee8091df74":
    raise SystemExit("plan identity drift")
remote_result = remote_audit.pop("result", None)
controller_result = audit.pop("result", None)
if (
    Path(str(remote_result)).name != "result.json"
    or Path(str(controller_result)).name != "result.json"
):
    raise SystemExit("independent AIRV audit result identity drift")
if remote_audit != audit or audit.get("ok") is not True:
    raise SystemExit("independent AIRV audits differ or failed")
s = result["summary"]
expected_tasks = [f"task_{number}" for number in range(51, 61)]
required = {
    "task_ids": expected_tasks,
    "tasks": 10,
    "queries": 10,
    "outer_views": ["identity", "rot90", "rot180", "rot270"],
    "consensus_min_votes": 3,
    "defer_solutions_until_scoring": True,
    "filesystem_sandboxed": True,
    "parallel_workers": 8,
    "reasoning_effort": "none",
    "reasoning_budget": -1,
    "reasoning_control": "none",
    "chat_template_thinking": "off",
    "max_tokens": 4096,
    "tools_enabled": False,
}
for key, value in required.items():
    if s.get(key) != value:
        raise SystemExit(f"result setting drift: {key}={s.get(key)!r}")
if len(result.get("records") or []) != 10:
    raise SystemExit("record-count drift")
checkpoint = json.loads((run / "result.checkpoint.json").read_text())
rollouts = checkpoint.get("rollouts") or []
if len(rollouts) != 40:
    raise SystemExit("rollout-count drift")
for row in rollouts:
    forbidden = {"gold", "solution", "correct", "top1_correct", "top2_correct"} & set(row)
    if forbidden:
        # `correct` is present but must be null in the deferred generation checkpoint.
        if forbidden != {"correct"} or row.get("correct") is not None:
            raise SystemExit(f"generation checkpoint contains scoring fields: {forbidden}")
if summary.get("status") != "complete" or summary.get("label_safe") is not True:
    raise SystemExit("summary status/label-safety failure")
if summary.get("consensus_accepted_queries") != s.get("consensus_queries_accepted"):
    raise SystemExit("consensus-count mismatch")
(run / "audit_receipt.json").write_text(
    json.dumps(
        {
            "status": "pass",
            "generation_checkpoint_label_free": True,
            "rollouts": 40,
            "tasks": 10,
            "queries": 10,
            "protocol": "reasoning_off_no_tools_direct_airv4",
            "promotion_gate_passed_before_xhigh_comparison": summary["promotion_gate_passed_before_xhigh_comparison"],
        },
        indent=2,
        sort_keys=True,
    )
    + "\n"
)
PY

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
jq . "$archive/run/summary.json"
say "immutable reasoning-off AIRV4 dev10 archive complete: $archive"
