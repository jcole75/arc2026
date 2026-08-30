#!/usr/bin/env bash
set -Eeuo pipefail

# Local coordinator for the post-OPSD GH200B handoff.  It is intentionally a
# barrier, not a generic idle watcher: no remote branch is dispatched until
# both independent arm archives and the paired comparison are immutable and
# independently checksum-verified.

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_repo=/home/ubuntu/arc2026
remote_dispatch=$remote_repo/scripts/launch_gh200b_post_opsd_branch_20260829.sh
local_status=$repo/eval_out/qwen38_bf16_opsd_post_pair_conditional_gh200b_20260829
remote_status=$remote_repo/eval_out/qwen38_bf16_opsd_post_pair_conditional_gh200b_20260829
plan=$repo/docs/experiments/qwen38_opsd_learning_curve_dev8_plan_20260829.json
panel=$repo/docs/experiments/qwen38_opsd_structured_skill_dev8_panel_20260829.json
arm_a=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_curve_seed20260829_dev8_5_15_50_gh200a_20260829
arm_b=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_curve_seed20260830_dev8_5_15_50_gh200b_20260829
pair=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_curve_pair_dev8_5_15_50_20260829
comparison=$pair/comparison.json
dispatcher=$repo/scripts/launch_gh200b_post_opsd_branch_20260829.sh

expected_plan_sha=7ad7db111b72eff02f32abb224eca2720db55184d6c07f0a68a0d058870bea4e
expected_panel_sha=f85860b432c3827c0669133084de5e74a132138dfc5627838beb3ed52a268dd4
expected_seed_a=20260829
expected_seed_b=20260830
expected_split_seed=20260829
expected_dev='ff72ca3e,12422b43,31adaf00,88207623,dae9d2b5,3428a4f5,9110e3c5,1cf80156'

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
fail() {
  rc=$?
  mkdir -p "$local_status" 2>/dev/null || true
  printf 'status=failed\nrc=%s\nfailed_at=%s\n' "$rc" "$(date -Is)" >"$local_status/QUEUE_FAILED" 2>/dev/null || true
  exit "$rc"
}
trap fail ERR

[[ "$(id -un)" == jcole75 ]]
cd "$repo"
exec 9>"$repo/eval_out/.gh200b-post-opsd-conditional.lock"
flock -n 9 || { say 'post-OPSD B conditional queue already has a coordinator'; exit 11; }
[[ -s "$plan" && "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ -s "$panel" && "$(sha256sum "$panel" | awk '{print $1}')" == "$expected_panel_sha" ]]
[[ -s "$dispatcher" && -x "$dispatcher" ]]

if [[ -e "$local_status/BRANCH_COMPLETE" || -e "$local_status/AUDIT_COMPLETE" ]]; then
  say "post-OPSD B queue already completed: $local_status"
  exit 0
fi
if [[ -e "$local_status/QUEUE_FAILED" ]]; then
  say "refusing to resume a failed post-OPSD B queue: $local_status" >&2
  exit 12
fi
mkdir -p "$local_status"
printf '%s\n' "$(date -Is)" >"$local_status/QUEUED"

archive_ready() {
  local path=$1
  [[ -e "$path/AUDIT_COMPLETE" && -s "$path/SHA256SUMS" ]] || return 1
  (cd "$path" && sha256sum -c --quiet SHA256SUMS)
}

say 'waiting for both OPSD arm archives and the pair comparison audit'
while :; do
  if [[ -e "$arm_a/AUDIT_FAILED" || -e "$arm_b/AUDIT_FAILED" || -e "$pair/AUDIT_FAILED" ]]; then
    say 'an upstream OPSD audit failed; refusing all post-OPSD branches' >&2
    exit 13
  fi
  if [[ -e "$arm_a/AUDIT_COMPLETE" && -e "$arm_b/AUDIT_COMPLETE" && -e "$pair/AUDIT_COMPLETE" ]]; then
    archive_ready "$arm_a"
    archive_ready "$arm_b"
    archive_ready "$pair"
    printf 'arm_a=%s\narm_b=%s\npair=%s\npassed_at=%s\n' \
      "$arm_a" "$arm_b" "$pair" "$(date -Is)" \
      >"$local_status/UPSTREAM_AUDIT_GATE_PASSED"
    break
  fi
  sleep 30
done

[[ -s "$comparison" ]]
decision_tmp="$local_status/decision.json.tmp"
decision="$local_status/decision.json"
python3 - "$comparison" "$plan" "$expected_dev" "$expected_plan_sha" "$decision_tmp" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

comparison_path = Path(sys.argv[1])
plan_path = Path(sys.argv[2])
expected_dev_csv = sys.argv[3]
expected_plan_sha = sys.argv[4]
output_path = Path(sys.argv[5])
comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
plan = json.loads(plan_path.read_text(encoding="utf-8"))
if hashlib.sha256(plan_path.read_bytes()).hexdigest() != expected_plan_sha:
    raise SystemExit("frozen OPSD plan hash changed")
if comparison.get("status") != "complete":
    raise SystemExit("paired OPSD comparison is not complete")
if comparison.get("query_labels_used_for_training") is not False:
    raise SystemExit("paired comparison is not label-safe")
if int(comparison.get("split_seed", -1)) != 20260829:
    raise SystemExit("paired comparison split seed changed")
if sorted(int(value) for value in comparison.get("checkpoints", [])) != [5, 15, 50]:
    raise SystemExit("paired comparison checkpoints changed")
expected_dev = expected_dev_csv.split(",")
if comparison.get("dev_task_ids") != expected_dev:
    raise SystemExit("paired comparison development panel changed")
if sorted(int(value) for value in comparison.get("training_seeds", [])) != [20260829, 20260830]:
    raise SystemExit("paired comparison seeds changed")
if plan.get("frozen_panel", {}).get("task_ids") != expected_dev:
    raise SystemExit("frozen plan development panel changed")

screen = comparison.get("screen_decision") or {}
status = str(screen.get("status") or "")
best = screen.get("consensus_checkpoint")
if status == "inconclusive_requires_third_training_seed":
    branch = "third_seed"
    step = None
elif status == "endpoint_peak_requires_extended_curve":
    if int(best) != 50:
        raise SystemExit("endpoint decision does not name step 50")
    branch = "extended_curve"
    step = 50
elif status == "consensus_candidate_requires_label_safe_opencode_gate":
    if int(best) not in (5, 15):
        raise SystemExit("interior decision is not step 5 or 15")
    branch = "selected_lora_opencode_gate"
    step = int(best)
elif status == "no_opsd_checkpoint_beats_base":
    branch = "structured_skill_replicate"
    step = None
else:
    raise SystemExit(f"unknown fail-closed OPSD decision: {status!r}")

payload = {
    "protocol": "qwen38-opsd-post-pair-conditional-b1",
    "branch": branch,
    "decision_status": status,
    "selected_checkpoint": step,
    "training_seeds": [20260829, 20260830],
    "split_seed": 20260829,
    "dev_task_ids": expected_dev,
    "pair_comparison_sha256": hashlib.sha256(comparison_path.read_bytes()).hexdigest(),
    "plan_sha256": expected_plan_sha,
    "source_pair_archive": str(comparison_path.parent),
    "remote_b_opsd_root": "/home/ubuntu/arc2026/eval_out/qwen38_bf16_opsd_curve_seed20260830_dev8_5_15_50_gh200b_20260829",
    "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
}
Path(output_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
mv -- "$decision_tmp" "$decision"
decision_sha=$(sha256sum "$decision" | awk '{print $1}')
cp --reflink=auto "$decision" "$local_status/decision.$decision_sha.json"
printf 'branch=%s\ndecision_sha256=%s\ncomparison=%s\n' \
  "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["branch"])' "$decision")" \
  "$decision_sha" "$comparison" >"$local_status/DISPATCH_PROVENANCE.txt"

say 'pair gate passed; copying immutable decision to GH200B'
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "mkdir -p '$remote_status' && test ! -e '$remote_status/BRANCH_COMPLETE' && test ! -e '$remote_status/AUDIT_COMPLETE' && test ! -e '$remote_status/BRANCH_FAILED'"
scp -q -p "$decision" "$host:$remote_status/decision.json"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test \"\$(sha256sum '$remote_status/decision.json' | awk '{print \$1}')\" = '$decision_sha'"
remote_dispatch_sha=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sha256sum '$remote_dispatch' | awk '{print \$1}'")
[[ "$remote_dispatch_sha" == "$(sha256sum "$dispatcher" | awk '{print $1}')" ]]

printf '%s\n' "$(date -Is)" >"$local_status/DISPATCH_READY"
say "dispatching gated B branch $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["branch"])' "$decision")"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "bash '$remote_dispatch' '$remote_status/decision.json'"

printf '%s\n' "$(date -Is)" >"$local_status/BRANCH_COMPLETE"
say 'post-OPSD B conditional branch completed; remote branch audit marker was required'
