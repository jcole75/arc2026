#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_oracle_miss9_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/architects_llada_oracle_miss9_gh200b_20260830
plan=$repo/docs/experiments/architects_llada_oracle_miss9_gh200b_plan_20260830.json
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
[[ ! -e "$archive" && -s "$plan" ]]
say 'waiting for LLaDA oracle-miss9 generation'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then restore_vllm; exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-miss9-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:/home/ubuntu/arc2026-staged/architects-llada-oracle-miss9-20260830/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)
cp --reflink=auto "$plan" \
  scripts/run_architects_llada_holdout.py scripts/score_architects_llada_holdout.py \
  scripts/launch_gh200b_architects_llada_oracle_miss9_20260830.sh \
  scripts/wait_launch_gh200b_architects_llada_oracle_miss9_20260830.sh \
  scripts/finalize_gh200b_architects_llada_oracle_miss9_20260830.sh "$work/"

python3 - "$work/run/protocol.json" "$work/run/run.json" "$work/run/submission.json" "$plan" <<'PY'
import json,sys
from pathlib import Path
protocol, run, submission, plan = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
if protocol.get("solution_file_argument_supported") is not False:
    raise SystemExit("generator advertised a solutions argument")
if protocol.get("query_labels_used_for_training") is not False:
    raise SystemExit("query labels used")
if run.get("status") != "complete":
    raise SystemExit("run incomplete")
if set(submission) != set(plan["panel"]["task_ids"]):
    raise SystemExit("submission task mismatch")
if sum(len(v) for v in submission.values()) != plan["panel"]["query_count"]:
    raise SystemExit("submission query-count mismatch")
PY
.venv/bin/python scripts/score_architects_llada_holdout.py \
  --submission "$work/run/submission.json" --solutions "$solutions" \
  --plan "$plan" --output "$work/independent_score.json"
cp "$work/run/submission.json" "$work/submission.json"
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
say "immutable LLaDA oracle-miss9 archive complete: $archive"
