#!/usr/bin/env bash
set -Eeuo pipefail
remote_host=${1:-ubuntu@192.222.56.189}
ssh_key=${ARC_GH200_SSH_KEY:-/home/jcole75/.ssh/tpu_key}
remote_root=/lambda/nfs/east-3/arc2026-drm/runs/arc2_eval_support_fold_hard15_stagealigned_stageonly_adapter27_v1_20260907
archive=/media/jcole75/8T/arc2026-runs/arc2_eval_support_fold_hard15_stagealigned_stageonly_adapter27_v1_20260907
bundle=/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_stagealigned_stageonly_adapter27_v1_20260907
result=$bundle/RESULT.json

[[ ! -e "$archive" ]]
[[ ! -e "$result" ]]
mountpoint -q /media/jcole75/8T
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS && sha256sum -c --quiet HOST_ONLY_SHA256SUMS)
ssh -i "$ssh_key" -o BatchMode=yes "$remote_host" "test -f '$remote_root/ALL_ARMS_FROZEN' && test -f '$remote_root/stagealignedstageonly27-r0/GENERATION_FROZEN' && test -f '$remote_root/stagealignedstageonly27-r0/pilot/records.json'"
mkdir -p "$archive"
rsync -a -e "ssh -i $ssh_key -o BatchMode=yes" "$remote_host:$remote_root/" "$archive/"
python3 "$bundle/finalize_local.py" --root "$archive" --output "$result"
cp "$result" "$archive/RESULT.json"
find "$archive" -type f ! -name SHA256SUMS.absolute -print0 | sort -z | xargs -0 sha256sum > "$archive/SHA256SUMS.absolute"
sha256sum -c --quiet "$archive/SHA256SUMS.absolute"
python3 - "$result" <<'PY'
import json,sys
p=sys.argv[1];d=json.load(open(p))
assert d['status']=='frozen_scored' and d['scored_host_side_after_all_arms_frozen'] is True
assert d['evaluation_query_answers_used'] is False and d['original_evaluation_queries_present'] is False
print(json.dumps({'result':p,'arms':[{k:a[k] for k in ('name','official_equivalent_top1_points','official_equivalent_top2_points','elapsed_seconds','reported_tokens','airv_attempts')} for a in d['arms']]},sort_keys=True))
PY
