#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
bundle_name=codet5-large-oracle-miss9-ttt-airv-20260830
remote_bundle=/home/ubuntu/arc2026-staged/$bundle_name
remote_root=/home/ubuntu/arc2026/eval_out/codet5_large_oracle_miss9_ttt_airv_gh200b_20260830
eval_unit=arc-gh200b-codet5-large-oracle-miss9-ttt-airv-20260830.service
finalizer_unit=arc-local-finalize-gh200b-codet5-large-oracle-miss9-ttt-airv-20260830.service
launcher=$remote_bundle/scripts/launch_gh200b_codet5_large_oracle_miss9_ttt_airv_20260830.sh
archive=/media/jcole75/8T/arc2026-runs/codet5_large_oracle_miss9_ttt_airv_gh200b_20260830
container=qwen38-nvfp4-opencode-taskgroup-c30

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
resources_mutated=false
rollback() {
  [[ "$resources_mutated" == true ]] || return 0
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo systemctl stop '$eval_unit' 2>/dev/null || true; sudo docker start '$container' >/dev/null 2>&1 || true" || true
}
tmp=$(mktemp -d /tmp/codet5-large-miss9-ttt-airv-bundle.XXXXXX)
cleanup() { rm -rf -- "$tmp"; }
trap 'rollback; cleanup' ERR
trap cleanup EXIT

[[ ! -e "$archive" ]]
mkdir -p "$tmp/scripts" "$tmp/src" "$tmp/docs/experiments"
cp "$repo/scripts/run_codet5_large_holdout_ttt.py" \
  "$repo/scripts/score_architects_llada_holdout.py" \
  "$repo/scripts/launch_gh200b_codet5_large_oracle_miss9_ttt_airv_20260830.sh" "$tmp/scripts/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$repo/src/" "$tmp/src/"
cp "$repo/docs/experiments/codet5_large_oracle_miss9_ttt_airv_gh200b_plan_20260830.json" "$tmp/docs/experiments/"
(cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$tmp" && sha256sum -c --quiet SHA256SUMS)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$remote_root' && mkdir -p '$remote_bundle'"
rsync -a --checksum "$tmp/" "$host:$remote_bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$remote_bundle' && sha256sum -c --quiet SHA256SUMS"

say 'starting CodeT5-large grouped TTT+AIRV on GH200B oracle-miss9'
resources_mutated=true
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[r]un_codet5_large_holdout_ttt.py|[r]un_architects_llada_holdout.py|[t]rain_qwen35_arc_opsd_lora.py' | grep -q .
  test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu --property=TimeoutStopSec=90 /bin/bash '$launcher'
"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/evaluator.pid'"; do sleep 2; done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet '$eval_unit'; test ! -e '$remote_root/FAILED'"
systemd-run --user --unit="$finalizer_unit" --collect \
  /bin/bash "$repo/scripts/finalize_gh200b_codet5_large_oracle_miss9_ttt_airv_20260830.sh"
trap - ERR
say "launched $eval_unit on $host"
