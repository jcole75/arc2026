#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=${LLADA_REMOTE_ROOT:-/home/ubuntu/arc2026/eval_out/architects_llada_seed20260901_step8_zero_ttt_batch2_full30_gh200b_20260901}
remote_bundle=${LLADA_REMOTE_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-seed20260901-step8-zero-ttt-batch2-full30-20260901}
archive=${LLADA_ARCHIVE:-/media/jcole75/8T/arc2026-runs/architects_llada_seed20260901_step8_zero_ttt_batch2_full30_gh200b_20260901}
expected_seed_scope=${LLADA_EXPECTED_SEED_SCOPE:-panel_offset_v1}
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
container=qwen38-nvfp4-opencode-taskgroup-c30

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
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
say 'waiting for exact zero-TTT batch2 full30 run'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    restore_vllm
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-step8-zero-ttt-full30-finalize.XXXXXX)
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
cp --reflink=auto "$0" "$work/"

python3 scripts/score_architects_llada_holdout.py \
  --submission "$work/run/run/submission_step_0.json" \
  --solutions "$solutions" \
  --plan "$work/run/plan.json" \
  --output "$work/run/run/independent_score_step_0.json"

python3 - "$work/run" "$expected_seed_scope" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected_seed_scope = sys.argv[2]
run = json.loads((root / "run/run.json").read_text())
protocol = json.loads((root / "run/protocol.json").read_text())
score = json.loads((root / "run/independent_score_step_0.json").read_text())
plan = json.loads((root / "plan.json").read_text())
reports = json.loads((root / "run/task_reports.json").read_text())
expected = plan["panel"]["task_ids"]
if run["status"] != "complete":
    raise SystemExit("run did not complete")
if run["query_labels_used_for_training"] is not False:
    raise SystemExit("query labels were exposed to training")
if protocol["test_outputs_used_for_training"] is not False:
    raise SystemExit("test outputs were exposed to training")
if protocol["test_outputs_used_for_generation"] is not False:
    raise SystemExit("test outputs were exposed to generation")
if protocol.get("seed_scope", "panel_offset_v1") != expected_seed_scope:
    raise SystemExit("inference seed scope differs from finalizer contract")
if run["task_ids"] != expected:
    raise SystemExit("run task order differs from frozen plan")
if run["task_reports"] != reports:
    raise SystemExit("embedded and separately checkpointed task reports differ")
if [row["task_id"] for row in reports] != expected:
    raise SystemExit("task order differs from frozen plan")
if run["checkpoints"] != [0]:
    raise SystemExit("run contains a nonzero-TTT checkpoint")
if any([checkpoint["step"] for checkpoint in row["checkpoints"]] != [0] for row in reports):
    raise SystemExit("nonzero-TTT checkpoint observed")
query_count = sum(
    len(row["checkpoints"][0]["inference"]["queries"]) for row in reports
)
if len(reports) != 30 or query_count != 50:
    raise SystemExit(f"unexpected panel dimensions: {len(reports)} tasks/{query_count} queries")
summary = {
    "status": "complete",
    "label_safe": True,
    "tasks": len(reports),
    "queries": query_count,
    "official_top1_points": score["official_top1_points"],
    "official_top2_points": score["official_top2_points"],
    "exact_top1_task_ids": score["exact_top1_task_ids"],
    "exact_top2_task_ids": score["exact_top2_task_ids"],
    "query_hits_top1": score["query_hits_top1"],
    "query_hits_top2": score["query_hits_top2"],
    "wall_seconds": run["wall_seconds"],
    "cuda_peak_allocated_bytes": run["cuda_peak_allocated_bytes"],
    "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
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
say "immutable LLaDA full30 archive complete: $archive"
