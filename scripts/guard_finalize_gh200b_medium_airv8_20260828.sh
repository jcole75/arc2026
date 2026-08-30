#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
airv_unit=arc-gh200b-medium-airv8-after-second15-20260828.service
successor_unit=arc-gh200b-post-airv8-qwen36-screen-20260828.service
expected_pid=522194
expected_starttime=517106204
expected_fragment=qwen38_27b_nvfp4_medium_directcode_airv8_consensus6_holdout15_hostB_20260828
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-medium-airv8-consensus6-holdout15-20260828.json
reference=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-rolling-confirm15-pre32k-c15-20260827.json
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_medium_directcode_airv8_consensus6_holdout15_hostB_20260828
remote_transition=/home/ubuntu/arc2026/scripts/transition_gh200_airv8_to_sparse_inductive_screen_20260828.sh
expected_transition_sha=3d01611373c3b1c0ac566c8d986deaa0c63ef500e477c6da9689b4c854d756ce

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

pid_is_exact() {
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
    "test -r /proc/$expected_pid/stat && test \"\$(awk '{print \$22}' /proc/$expected_pid/stat)\" = '$expected_starttime' && tr '\\0' ' ' </proc/$expected_pid/cmdline | grep -Fq '$expected_fragment'"
}

while true; do
  if ! pid_is_exact; then
    log "exact AIRV evaluator is no longer active; guard exits without touching vLLM"
    exit 0
  fi
  if [[ ! -s "$dashboard" || ! -s "$reference" ]]; then
    sleep 20
    continue
  fi

  gate_json=$(PYTHONPATH="$repo" python3 - "$dashboard" "$reference" <<'PY'
import hashlib, json, pathlib, sys
from scripts.watch_arc_taskgroup_dashboard import matched_expectation
dashboard_path, reference_path = map(pathlib.Path, sys.argv[1:])
current = json.loads(dashboard_path.read_text())
reference = json.loads(reference_path.read_text())
gate = matched_expectation(current, reference)
gate.update({
    "format_version": 1,
    "gate_crossed": bool(gate.get("clearly_below_expectations")),
    "completed_task_ids": gate.get("matched_task_ids") or [],
    "dashboard_sha256": hashlib.sha256(dashboard_path.read_bytes()).hexdigest(),
    "dashboard_updated_at": current.get("updated_at"),
    "wall_seconds": float((current.get("state") or {}).get("wall_seconds") or 0),
})
print(json.dumps(gate, sort_keys=True))
PY
  )
  log "gate $(python3 -c 'import json,sys; d=json.load(sys.stdin); print({k:d.get(k) for k in ("matched_tasks","reference_top1_points","historical_ease_ratio","top1_ratio","top2_ratio","gate_crossed")})' <<<"$gate_json")"
  if [[ "$(python3 -c 'import json,sys; print(str(bool(json.load(sys.stdin).get("gate_crossed"))).lower())' <<<"$gate_json")" != true ]]; then
    sleep 20
    continue
  fi

  task_csv=$(python3 -c 'import json,sys; print(",".join(json.load(sys.stdin)["completed_task_ids"]))' <<<"$gate_json")
  elapsed=$(python3 -c 'import json,sys; print(float(json.load(sys.stdin)["wall_seconds"]))' <<<"$gate_json")
  receipt=$(mktemp /tmp/gh200b-airv8-stop-receipt.XXXXXX.json)
  printf '%s\n' "$gate_json" >"$receipt"

  # Validate every handoff prerequisite before stopping any active work.
  ssh -o BatchMode=yes "$host" \
    "test \"\$(sha256sum '$remote_transition' | awk '{print \$1}')\" = '$expected_transition_sha' && test -s '$remote_root/result.checkpoint.json' && curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null"
  pid_is_exact

  log "registered gate crossed for $task_csv; stopping only the waiting successor and exact AIRV service"
  ssh -o BatchMode=yes "$host" \
    "sudo -n systemctl stop '$successor_unit'; sudo -n systemctl stop '$airv_unit'; sudo -n systemctl show '$airv_unit' -p ActiveState -p Result; curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null"

  log "materializing label-deferred partial result from completed checkpoint cohort"
  ssh -o BatchMode=yes "$host" /bin/bash -s -- "$task_csv" "$elapsed" <<'REMOTE'
set -euo pipefail
task_csv=$1
elapsed=$2
cd /home/ubuntu/arc2026
root=/home/ubuntu/arc2026/eval_out/qwen38_27b_nvfp4_medium_directcode_airv8_consensus6_holdout15_hostB_20260828
python3 -u scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py \
  --base-url http://127.0.0.1:8000 \
  --model-name qwen38-nvfp4 \
  --task-ids "$task_csv" \
  --output "$root/result.json" \
  --outer-views identity,rot90,rot180,rot270,hmirror,vmirror,dmirror,cmirror \
  --parallel-workers 8 \
  --scratch-root "$root/scratch" \
  --root-path /home/ubuntu/arc2026 \
  --bwrap-bin /usr/bin/bwrap \
  --max-tokens 12288 \
  --timeout-s 1800 \
  --wait-s 60 \
  --temperature 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  --presence-penalty 0.0 \
  --repetition-penalty 1.0 \
  --reasoning-effort medium \
  --reasoning-budget -1 \
  --thinking-token-budget 8192 \
  --reasoning-control legacy \
  --chat-template-thinking on \
  --tool-profile nemotron_sft \
  --max-tool-rounds 2 \
  --forced-verification-retries 1 \
  --consensus-min-votes 6 \
  --defer-solutions-until-scoring \
  --elapsed-offset-s "$elapsed"
python3 - "$root/result.json" "$root/scratch" "$root/registered_stop_scratch_subset" <<'PY'
import json, pathlib, sys
result_path, source_text, subset_text = sys.argv[1:]
source = pathlib.Path(source_text)
subset = pathlib.Path(subset_text)
subset.mkdir(exist_ok=False)
payload = json.load(open(result_path))
expected = set()
for record in payload.get("records") or []:
    for view in record.get("airv_views") or []:
        expected.add(f"scratch_{record['task_id']}_{record['test_index']}_{view['view']}")
for name in sorted(expected):
    target = source / name
    if not target.is_dir():
        raise SystemExit(f"missing registered-stop scratch directory: {target}")
    (subset / name).symlink_to(target, target_is_directory=True)
print(f"materialized {len(expected)} exact registered-stop scratch links")
PY
python3 scripts/audit_airv_result.py \
  --result "$root/result.json" \
  --scratch-root "$root/registered_stop_scratch_subset" \
  --challenges dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json \
  --solutions dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json \
  --expected-task-ids "$task_csv" \
  --expected-views identity,rot90,rot180,rot270,hmirror,vmirror,dmirror,cmirror \
  --expected-consensus-min-votes 6 \
  --require-filesystem-sandboxed \
  --fail-on-forbidden-access \
  --output "$root/registered_stop_audit.json"
python3 - "$root/registered_stop_audit.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
if d.get("ok") is not True:
    raise SystemExit("registered-stop AIRV audit failed")
print(json.dumps({"scores":d.get("scores"),"runtime":d.get("runtime")},sort_keys=True))
PY
REMOTE

  scp -q "$receipt" "$host:$remote_root/registered_stop_receipt.json.tmp"
  rm -f "$receipt"
  ssh -o BatchMode=yes "$host" \
    "mv '$remote_root/registered_stop_receipt.json.tmp' '$remote_root/registered_stop_receipt.json'; sudo -n systemd-run --unit='$successor_unit' --property=CollectMode=inactive-or-failed /bin/bash '$remote_transition' B; sleep 3; sudo -n systemctl show '$successor_unit' -p ActiveState -p SubState -p MainPID -p Result"
  log "AIRV registered stop finalized and Qwen3.6 successor relaunched"
  exit 0
done
