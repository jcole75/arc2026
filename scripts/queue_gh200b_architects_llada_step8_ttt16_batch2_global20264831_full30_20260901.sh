#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
plan=$repo/docs/experiments/architects_llada_step8_ttt16_batch2_global20264831_full30_plan_20260901.json
runner=$repo/scripts/run_architects_llada_ttt_curve.py
launcher=$repo/scripts/launch_gh200b_architects_llada_step8_ttt16_batch2_global20264831_full30_20260901.sh
finalizer=$repo/scripts/finalize_gh200b_architects_llada_step8_ttt16_batch2_global20264831_full30_20260901.sh
run_id=architects_llada_step8_ttt16_batch2_global20264831_full30_gh200b_20260901
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
remote_bundle=/home/ubuntu/arc2026-staged/$run_id
remote_unit=arc-gh200b-architects-llada-step8-ttt16-full30-20260901.service
local_unit=arc-finalize-gh200b-architects-llada-step8-ttt16-full30-20260901.service
archive=/media/jcole75/8T/arc2026-runs/$run_id

cd "$repo"
[[ "$(id -un)" == jcole75 ]]
[[ -s "$plan" && -x "$launcher" && -x "$finalizer" ]]
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]
plan_sha=$(sha256sum "$plan" | awk '{print $1}')
[[ "$plan_sha" == 28e8db4b5f409e25da8576508e26421f23138c24e9642a47061de2d2b2cd5a7f ]]
[[ "$(sha256sum "$runner" | awk '{print $1}')" == 4f88226bb5e9e0ee7a18769c46f78043c54ee855ea88ac77b0d91bbf94b802e3 ]]

bundle=$(mktemp -d /tmp/architects-llada-full30-ttt16.XXXXXX)
trap 'rm -rf -- "$bundle"' EXIT
mkdir -p "$bundle/scripts" "$bundle/src/modules"
install -m 0444 "$plan" "$bundle/plan.json"
install -m 0555 "$runner" "$bundle/scripts/"
install -m 0555 "$launcher" "$bundle/scripts/"
install -m 0444 src/__init__.py "$bundle/src/__init__.py"
install -m 0444 src/modules/__init__.py "$bundle/src/modules/__init__.py"
install -m 0444 src/modules/architects_llada_runner.py "$bundle/src/modules/"
install -m 0444 src/modules/grid_utils.py "$bundle/src/modules/"
manifest=$(mktemp)
(cd "$bundle" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$bundle/SHA256SUMS"
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)

remote_stage=${remote_bundle}.staging.$$
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_bundle' && test ! -e '$remote_stage' && test ! -e '$remote_root' && mkdir -p '$remote_stage'"
rsync -a --checksum "$bundle/" "$host:$remote_stage/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$remote_stage' && sha256sum -c --quiet SHA256SUMS && mv '$remote_stage' '$remote_bundle'"

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo -n systemd-run --uid=ubuntu --gid=ubuntu --unit='${remote_unit%.service}' --collect --property=RuntimeMaxSec=4800 env LLADA_BUNDLE='$remote_bundle' LLADA_PLAN_SHA='$plan_sha' /bin/bash '$remote_bundle/scripts/$(basename "$launcher")'"
systemd-run --user --unit="${local_unit%.service}" --collect --property=RuntimeMaxSec=6000 \
  env LLADA_BUNDLE="$remote_bundle" /bin/bash "$finalizer"
