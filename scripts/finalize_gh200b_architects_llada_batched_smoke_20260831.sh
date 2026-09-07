#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=${LLADA_REMOTE_ROOT:-/home/ubuntu/arc2026/eval_out/architects_llada_batched_smoke_gh200b_20260831}
remote_bundle=${LLADA_REMOTE_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-batched-smoke-20260831}
archive=${LLADA_ARCHIVE:-/media/jcole75/8T/arc2026-runs/architects_llada_batched_smoke_gh200b_20260831}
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
say 'waiting for the bounded LLaDA smoke'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then restore_vllm; exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-smoke-finalize.XXXXXX)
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
cp --reflink=auto scripts/finalize_gh200b_architects_llada_batched_smoke_20260831.sh "$work/"

for arm in b1 b4 b8; do
  plan="$work/frozen_bundle/docs/experiments/architects_llada_batched_smoke_${arm}_gh200b_plan_20260831.json"
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/$arm/submission.json" --solutions "$solutions" \
    --plan "$plan" --output "$work/run/$arm/independent_score.json"
done

python3 - "$work/run" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
report = json.loads((root / "matrix_report.json").read_text())
for arm in ("b1", "b4", "b8"):
    run = json.loads((root / arm / "run.json").read_text())
    remote_score = json.loads((root / arm / "score.json").read_text())
    independent = json.loads((root / arm / "independent_score.json").read_text())
    metrics = run["metrics"]["architects_llada_runner"]
    if run["status"] != "complete" or metrics["generation_errors"]:
        raise SystemExit(f"{arm} is not infrastructure-clean")
    if metrics["request_count"] != 8 or metrics["completed_request_count"] != 8:
        raise SystemExit(f"{arm} request count is not 8/8")
    keys = ("official_top1_points", "official_top2_points", "query_hits_top1", "query_hits_top2")
    if any(remote_score[key] != independent[key] for key in keys):
        raise SystemExit(f"{arm} independent-score mismatch")
if report.get("status") != "complete" or report.get("label_safe") is not True:
    raise SystemExit("matrix report failed")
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
say "immutable LLaDA batched-smoke archive complete: $archive"
