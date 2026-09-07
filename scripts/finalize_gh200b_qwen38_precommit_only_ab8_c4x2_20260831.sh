#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_base=/home/ubuntu/arc2026/eval_out
control_name=qwen38_precommit_ab8_full_control_c4_gh200b_20260831
candidate_name=qwen38_precommit_ab8_none_candidate_c4_gh200b_20260831
archive=/media/jcole75/8T/arc2026-runs/qwen38_precommit_only_ab8_c4x2_gh200b_20260831
plan=$repo/docs/experiments/qwen38_precommit_only_ab8_c4x2_gh200b_plan_20260831.json
panel=$repo/docs/experiments/qwen38_precommit_ab8_panel_20260831.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runtime_tool=$repo/src/modules/arc_tools.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" && -s "$plan" && -s "$panel" ]]

say 'waiting for matched precommit A/B generation'
while true; do
  failed=false
  ready=true
  for name in "$control_name" "$candidate_name"; do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "test -e '$remote_base/$name/FAILED'"; then
      failed=true
    fi
    if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
      "test -f '$remote_base/$name/GENERATION_COMPLETE'"; then
      ready=false
    fi
  done
  if [[ "$failed" == true ]]; then
    say 'remote paired generation failed; preserving vLLM and remote artifacts' >&2
    exit 13
  fi
  if [[ "$ready" == true ]]; then break; fi
  sleep 20
done

work=$(mktemp -d /tmp/qwen38-precommit-ab8-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/control" "$work/candidate"
rsync -a --checksum --protect-args "$host:$remote_base/$control_name/" "$work/control/"
rsync -a --checksum --protect-args "$host:$remote_base/$candidate_name/" "$work/candidate/"
cp --reflink=auto "$plan" "$panel" \
  scripts/launch_gh200b_qwen38_precommit_only_ab8_c4x2_20260831.sh \
  scripts/finalize_gh200b_qwen38_precommit_only_ab8_c4x2_20260831.sh \
  scripts/analyze_qwen38_precommit_cost.py \
  docs/experiments/qwen38_precommit_cost_audit_plan_20260831.json \
  eval_out/qwen38_precommit_cost_audit_20260831/result.json \
  scripts/independent_rescore_opencode_records.py scripts/audit_opencode_sandbox_run.py \
  scripts/audit_arc2_skill_v2_code.py "$work/"

for arm in control candidate; do
  .venv/bin/python scripts/independent_rescore_opencode_records.py \
    --records "$work/$arm/final.records.json" --solutions "$solutions" \
    --output "$work/$arm.independent_score.json"
  set +e
  .venv/bin/python scripts/audit_opencode_sandbox_run.py \
    --records "$work/$arm/final.records.json" --challenges "$challenges" \
    --scratch-root "$work/$arm/scratch" --runtime-tool "$runtime_tool" \
    --output "$work/$arm.sandbox_audit.json"
  sandbox_rc=$?
  .venv/bin/python scripts/audit_arc2_skill_v2_code.py \
    --records "$work/$arm/final.records.json" --challenges "$challenges" \
    --panel-manifest "$panel" --panel dev \
    --output "$work/$arm.static_protocol_audit.json" >/dev/null
  static_rc=$?
  set -e
  printf '%s\n' "$sandbox_rc" >"$work/$arm.sandbox_audit_exit.txt"
  printf '%s\n' "$static_rc" >"$work/$arm.static_protocol_audit_exit.txt"
done

python3 - "$work" "$plan" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan = json.load(open(sys.argv[2]))

def load(name):
    return json.loads((root / name).read_text())

def stage_summary(records, stage_name):
    by_task = {}
    for record in records["records"]:
        task_id = str(record["task_id"])
        match = [row for row in record["stages"] if row.get("name") == stage_name]
        if len(match) != 1:
            raise SystemExit(f"{task_id}: expected one {stage_name} stage")
        seconds = float(match[0]["seconds"])
        prior = by_task.setdefault(task_id, seconds)
        if prior != seconds:
            raise SystemExit(f"{task_id}: {stage_name} time drift across query records")
    return {"task_count": len(by_task), "seconds": sum(by_task.values())}

def arm(name):
    score = load(f"{name}.independent_score.json")
    sandbox = load(f"{name}.sandbox_audit.json")
    static = load(f"{name}.static_protocol_audit.json")
    sandbox_rc = int((root / f"{name}.sandbox_audit_exit.txt").read_text())
    static_rc = int((root / f"{name}.static_protocol_audit_exit.txt").read_text())
    records = load(f"{name}/final.records.json")
    for key, value in {
        "task_count": 8,
        "query_count": 14,
        "protocol_clean_tasks": 8,
        "successful_forbidden_executions": 0,
    }.items():
        if score.get(key) != value:
            raise SystemExit(f"{name}: terminal score mismatch {key}")
    expected_panel_issue = [{"kind": "panel_solution_label_selection_not_false"}]
    if sandbox_rc or not sandbox.get("clean"):
        raise SystemExit(f"{name}: sandbox protocol audit failed")
    # The current auditor reports the expected label-selected-panel diagnostic
    # in JSON while exiting zero.  Fail closed on any nonzero process result or
    # any issue-set drift; the panel remains explicitly non-unbiased below.
    if static_rc != 0 or static.get("clean") or static.get("issues") != expected_panel_issue:
        raise SystemExit(f"{name}: unexpected static protocol audit result")
    if (sandbox.get("tool_trace_audit") or {}).get("successful_forbidden_count") != 0:
        raise SystemExit(f"{name}: successful forbidden execution")
    return {
        "official_top1_points": float(score["official_top1_points"]),
        "official_top2_points": float(score["official_top2_points"]),
        "strict_top1_points": float(score["strict_top1_points"]),
        "strict_top2_points": float(score["strict_top2_points"]),
        "fully_solved_tasks_top2": int(score["fully_solved_tasks_top2"]),
        "query_top2": int(score["query_top2"]),
        "orchestrator_wall_seconds": float(score["orchestrator_wall_seconds"]),
        "task_worker_seconds": float(score["task_time_sum_seconds"]),
        "precommit": stage_summary(records, "precommit_direct_task"),
        "solver": stage_summary(records, "solver"),
        "generation_protocol_clean": True,
        "evaluation_panel_label_selected": True,
        "expected_static_audit_issue": expected_panel_issue[0]["kind"],
    }

control = arm("control")
candidate = arm("candidate")
gate = plan["promotion_gate"]
quality = (
    candidate["official_top2_points"] >= control["official_top2_points"]
    and candidate["strict_top2_points"] >= control["strict_top2_points"]
)
speed_ratio = candidate["task_worker_seconds"] / control["task_worker_seconds"]
speed = speed_ratio <= float(gate["candidate_task_worker_seconds_at_most_control_ratio"])
comparison = {
    "format_version": 1,
    "protocol": plan["protocol"],
    "panel_is_unbiased_score_estimate": False,
    "generation_received_solution_labels": False,
    "control": control,
    "candidate": candidate,
    "candidate_worker_seconds_ratio": speed_ratio,
    "candidate_precommit_seconds_saved": control["precommit"]["seconds"] - candidate["precommit"]["seconds"],
    "gates": {
        "official_and_strict_no_loss": quality,
        "worker_seconds_reduction_at_least_10_percent": speed,
        "generation_protocol_clean": True,
        "evaluation_panel_unbiased": False,
    },
    "decision": "promote_for_actual_l4_review" if quality and speed else "do_not_promote",
}
(root / "comparison.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
PY

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"
for arm in control candidate; do
  if [[ -d "$work/$arm/scratch" ]]; then
    tar -C "$work/$arm" -czf "$work/$arm/scratch.tar.gz" scratch
    rm -rf -- "$work/$arm/scratch"
  fi
done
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
for name in "$control_name" "$candidate_name"; do
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "printf '%s\n' \"\$(date -Is)\" >'$remote_base/$name/AUDIT_COMPLETE'"
done
say "immutable precommit A/B archive complete: $archive"
