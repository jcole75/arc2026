#!/usr/bin/env bash
set -euo pipefail

host=root@185.101.222.16
port=17358
key=/home/jcole75/.ssh/vast_ai_ed25519
remote_eval=/workspace/eval_out
direct_name=qwen38_fp8_tp2_nocustomar_nothink_direct_airv4_consensus3_holdout15_vast49013012_20260828
bake_name=qwen38_fp8_tp2_specdecode_multiturn_bakeoff_vast49013012_20260828
archive_root=/media/jcole75/8T/arc2026-runs/vast49013012-live-archive-20260828
deadline_epoch=$(date -u -d '2026-08-28 19:18:25Z' +%s)
ssh_cmd="ssh -o BatchMode=yes -o ConnectTimeout=10 -p $port -i $key"

mkdir -p "$archive_root/$direct_name" "$archive_root/$bake_name"
exec 9>"$archive_root/.archive.lock"
flock -n 9 || exit 0

sync_tree() {
  local name=$1
  rsync -a --partial --timeout=30 \
    -e "$ssh_cmd" \
    "$host:$remote_eval/$name/" "$archive_root/$name/"
}

write_local_sums() {
  local root=$1
  local tmp
  tmp=$(mktemp /tmp/arc-vast49013012-sums.XXXXXX)
  (
    cd "$root"
    find . -type f ! -name LOCAL_SHA256SUMS -print0 | sort -z | \
      xargs -0 sha256sum >"$tmp"
    mv "$tmp" LOCAL_SHA256SUMS
    sha256sum -c LOCAL_SHA256SUMS >/dev/null
  )
}

while (( $(date -u +%s) < deadline_epoch )); do
  if ! $ssh_cmd "$host" true; then
    echo "[$(date -u +%FT%TZ)] Vast host is unreachable; latest partial archive preserved" >&2
    exit 1
  fi
  sync_tree "$direct_name"
  sync_tree "$bake_name"

  if [[ -s "$archive_root/$direct_name/result.json" && \
        -s "$archive_root/$direct_name/independent_airv_audit.json" ]]; then
    write_local_sums "$archive_root/$direct_name"
  fi
  if [[ -s "$archive_root/$bake_name/SHA256SUMS" ]]; then
    write_local_sums "$archive_root/$bake_name"
    echo "[$(date -u +%FT%TZ)] terminal specdecode archive captured and verified"
    exit 0
  fi
  sleep 60
done

# The provider-side destroy guard owns the hard deadline.  Make one final
# best-effort copy without delaying that guard.
sync_tree "$direct_name" || true
sync_tree "$bake_name" || true
echo "[$(date -u +%FT%TZ)] archive monitor reached the exact budget deadline"
