#!/usr/bin/env bash
set -Eeuo pipefail
remote_user_host=${REMOTE_USER_HOST:-ubuntu@192.222.56.189}
remote_root=${REMOTE_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/opencode_failure_replay14_20260907}
ssh_key=${ARC_GH200_SSH_KEY:-/home/jcole75/.ssh/tpu_key}
archive=${LOCAL_ARCHIVE:-/media/jcole75/8T/arc2026-runs/opencode_failure_replay14_20260907}
mkdir -p "$archive"
mountpoint -q /media/jcole75/8T
ssh_base=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 -o IdentitiesOnly=yes -i "$ssh_key" "$remote_user_host")
while :; do
  if "${ssh_base[@]}" "test -f '$remote_root/run/CLEANUP_COMPLETE'" >/dev/null 2>&1; then break; fi
  sleep 30
done
rsync -a --partial --timeout=60 --exclude='*.part' -e "ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 -o IdentitiesOnly=yes -i $ssh_key" "$remote_user_host:$remote_root/" "$archive/"
# One final targeted pass captures markers written at the end of cleanup.
rsync -a --partial --timeout=60 --exclude='*.part' -e "ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 -o IdentitiesOnly=yes -i $ssh_key" "$remote_user_host:$remote_root/run/" "$archive/run/"
marker=FAILED
[[ -f "$archive/run/COMPLETED" ]] && marker=COMPLETED
python3 - "$archive/ARCHIVE_RECEIPT.json" "$remote_root" "$marker" <<'PY'
import json,sys,time
from pathlib import Path
out,remote_root,marker=sys.argv[1:]
Path(out).write_text(json.dumps({'schema':'opencode-failure-replay-archive-receipt-v1','remote_root':remote_root,'marker':marker,'archived_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'local_archive':str(Path(out).parent),'terminal_marker_present':(Path(out).parent/'run'/'CLEANUP_COMPLETE').is_file()},indent=2,sort_keys=True)+'\n')
PY
printf '%s\n' "$marker" > "$archive/ARCHIVE_COMPLETE"
