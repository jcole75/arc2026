#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runs=/media/jcole75/8T/arc2026-runs
hard8=$runs/architects_llada_nvarc_v2_step16_ttt_hard8_curve_local3090_20260831
remaining7=$runs/architects_llada_nvarc_v2_step16_ttt_remaining7_fixedmerge_local3090_20260831
confirm15=$runs/architects_llada_nvarc_v2_step16_ttt_confirm15_fixedmerge_gh200b_20260831
run_id=architects_llada_nvarc_v2_step16_ttt_full30_fixedmerge_deployment_20260901
root=$repo/eval_out/$run_id
archive=$runs/$run_id
production=$runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
analyzer=$repo/scripts/analyze_llada_full30_fixedmerge_deployment.py

cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE.json" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]

for dependency in "$hard8" "$remaining7" "$confirm15"; do
  while [[ ! -e "$dependency/AUDIT_COMPLETE" ]]; do
    sleep 30
  done
  (cd "$dependency" && sha256sum -c --quiet SHA256SUMS)
done

[[ ! -e "$root" ]]
mkdir -p "$root"
"$analyzer" \
  --run "hard8=$hard8" \
  --run "remaining7=$remaining7" \
  --run "confirm15=$confirm15" \
  --production-root "$production" \
  --solutions "$solutions" \
  --output-dir "$root"

python3 - "$root" "$solutions" "$analyzer" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
solutions = Path(sys.argv[2])
analyzer = Path(sys.argv[3])
report_path = root / "full30_fixedmerge_deployment_report.json"
report = json.loads(report_path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


receipt = {
    "protocol": "llada-disjoint-full30-fixedmerge-deployment-audit-complete-v1",
    "completed_at_unix": time.time(),
    "report_sha256": sha256(report_path),
    "solutions_source_sha256": sha256(solutions),
    "analyzer_sha256": sha256(analyzer),
    "deployment_gate": report["deployment_gate"],
}
(root / "AUDIT_COMPLETE.json").write_text(
    json.dumps(receipt, indent=2, sort_keys=True) + "\n"
)
PY

cp --reflink=auto "$analyzer" "$root/"
manifest=$(mktemp)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)

stage=$(mktemp -d "${archive}.staging.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
rsync -a --checksum "$root/" "$stage/"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
trap - EXIT
printf 'immutable full30 LLaDA deployment audit=%s\n' "$archive"
