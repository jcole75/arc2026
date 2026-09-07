#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/architects_llada_confirm15_r4_b8_gh200b_20260831
remote_bundle=/home/ubuntu/arc2026-staged/architects-llada-confirm15-r4-b8-20260831
archive=/media/jcole75/8T/arc2026-runs/architects_llada_confirm15_r4_b8_gh200b_20260831
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
primary=/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k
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
say 'waiting for the bounded LLaDA confirm15 screen'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then restore_vllm; exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-confirm15-finalize.XXXXXX)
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
cp --reflink=auto scripts/finalize_gh200b_architects_llada_confirm15_r4_b8_20260831.sh "$work/"

python3 scripts/score_architects_llada_holdout.py \
  --submission "$work/run/submission.json" --solutions "$solutions" \
  --plan "$work/run/plan.json" --output "$work/run/independent_score.json"
python3 scripts/analyze_llada_against_production.py \
  --llada-submission "$work/run/submission.json" --production-root "$primary" \
  --solutions "$solutions" --plan "$work/run/plan.json" \
  --output "$work/run/production_union_analysis.json"

python3 - "$work/run" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_text())
score = json.loads((root / "independent_score.json").read_text())
union = json.loads((root / "production_union_analysis.json").read_text())
metrics = run["metrics"]["architects_llada_runner"]
if run["status"] != "complete" or metrics["generation_errors"]:
    raise SystemExit("LLaDA confirm15 is not infrastructure-clean")
if metrics["request_count"] != 200 or metrics["completed_request_count"] != 200:
    raise SystemExit("LLaDA confirm15 request-count mismatch")
if score["query_count"] != 25 or union["query_count"] != 25:
    raise SystemExit("LLaDA confirm15 query-count mismatch")
if score["official_top2_points"] != union["llada_top2_points"]:
    raise SystemExit("independent scorers disagree")
summary = {
    "status": "complete",
    "label_safe": True,
    "official_top1_points": score["official_top1_points"],
    "official_top2_points": score["official_top2_points"],
    "exact_top2_task_ids": score["exact_top2_task_ids"],
    "query_hits_top2": score["query_hits_top2"],
    "model_load_seconds": metrics["model_load_seconds"],
    "generation_seconds": metrics["generation_seconds"],
    "wall_seconds": run["wall_seconds"],
    "requests": metrics["request_count"],
    "requests_per_second": metrics["request_count"] / metrics["generation_seconds"],
    "production_top2_points": union["production_top2_points"],
    "candidate_bank_union_points": union["candidate_bank_union_points"],
    "official_union_delta": union["official_union_delta"],
    "new_union_exact_tasks": union["new_union_exact_tasks"],
    "unique_llada_hit_keys": union["unique_llada_hit_keys"],
    "shape_correct_queries_either_candidate": union["llada_shape_correct_either"],
    "candidate_bank_is_oracle_upper_bound": True,
    "promote_for_complementarity": union["official_union_delta"] > 0,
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
say "immutable LLaDA confirm15 archive complete: $archive"
