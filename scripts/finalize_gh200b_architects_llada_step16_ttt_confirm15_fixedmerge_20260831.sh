#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_nvarc_v2_step16_ttt_confirm15_fixedmerge_gh200b_20260831
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-step16-ttt-confirm15-fixedmerge-20260831
archive=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_confirm15_fixedmerge_gh200b_20260831
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
primary=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k
container=qwen38-nvfp4-opencode-taskgroup-c30

restore_vllm() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo docker start '$container' >/dev/null 2>&1 || true"
}

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then restore_vllm; exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-step16-confirm15-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)

for step in 0 16 64; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/submission_step_${step}.json" --solutions "$solutions" \
    --plan "$work/run/plan.json" --output "$work/run/independent_score_step_${step}.json"
done
python3 scripts/analyze_llada_deployable_two_attempt_merges.py \
  --llada-run "$work/run" --production-root "$primary" --solutions "$solutions" \
  --plan "$work/run/plan.json" --output-dir "$work/run/fixed_two_attempt_merges"

python3 - "$work/run" <<'PY'
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_text())
protocol = json.loads((root / "protocol.json").read_text())
merges = json.loads((root / "fixed_two_attempt_merges/two_attempt_merge_report.json").read_text())
policy = "production_1_llada_1"
fixed64 = merges["checkpoints"]["64"]["policies"][policy]
timing = {}
for step in (0, 16, 64):
    rows = [next(cp for cp in task["checkpoints"] if cp["step"] == step) for task in run["task_reports"]]
    timing[str(step)] = {
        "inference_wall_seconds_sum": sum(row["wall_seconds"] for row in rows),
        "inference_wall_seconds_mean": statistics.mean(row["wall_seconds"] for row in rows),
        "task_elapsed_seconds_mean": statistics.mean(row["task_elapsed_seconds"] for row in rows),
        "task_elapsed_seconds_max": max(row["task_elapsed_seconds"] for row in rows),
    }
label_safe = (
    run["query_labels_used_for_training"] is False
    and protocol["solution_file_argument_supported"] is False
    and protocol["test_outputs_used_for_training"] is False
    and protocol["test_outputs_used_for_generation"] is False
)
no_losses = not fixed64["lost_query_keys_vs_production_top2"]
promote = label_safe and no_losses and fixed64["net_official_delta_vs_production_top2"] >= 0
summary = {
    "status": "complete",
    "label_safe": label_safe,
    "panel_is_unbiased": False,
    "fixed_policy": policy,
    "production_top2_baseline": merges["production_top2_baseline"],
    "fixed_step64": fixed64,
    "checkpoint_timing": timing,
    "run_wall_seconds": run["wall_seconds"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
    "zero_lost_queries_at_step64": no_losses,
    "promote_to_full30_accounting": promote,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
if not label_safe:
    raise SystemExit("label-safety audit failed")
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
restore_vllm
printf 'immutable archive=%s\n' "$archive"
