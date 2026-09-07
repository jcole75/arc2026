#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/nvarc93k_positive3_gh200b_20260901
remote_bundle=/home/ubuntu/arc2026-staged/nvarc93k-positive3-gh200b-20260901
archive=/media/jcole75/8T/arc2026-runs/nvarc93k_llada_step16_positive3_gate_gh200b_20260901
llada=/media/jcole75/8T/arc2026-runs/architects_llada_nvarc_v2_step16_ttt_hard8_dense_horizon_local3090_20260901
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
task_ids=3dc255db,c7f57c3e,d35bdbdc

[[ ! -e "$archive" ]]
while true; do
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'" && break
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    echo 'remote NVARC93k source run failed' >&2
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/nvarc93k-positive3-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle"
rsync -a --checksum "$host:$remote_root/" "$work/run/"
rsync -a --checksum "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)

"$repo/.venv/bin/python" -u "$repo/scripts/audit_nvarc93k_llada_positive3_gate.py" \
  --nvarc-run "$work/run" \
  --llada-archive "$llada" \
  --challenges "$challenges" \
  --solutions "$solutions" \
  --task-ids "$task_ids" \
  --output-dir "$work/audit"

cp --reflink=auto "$repo/scripts/finalize_gh200b_nvarc93k_llada_positive3_20260901.sh" "$work/"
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
echo "$archive"
