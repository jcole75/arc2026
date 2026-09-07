#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen local student scoring bundle}
repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/opencode-pro-student-development-20260904
teacher_archive=/media/jcole75/8T/arc2026-runs/opencode-pro-27b-development-20260904
runs=/lambda/nfs/east-3/arc2026-drm/runs
host=ubuntu@192.222.56.189
unit=arc-opencode-pro-handoff-audit-20260904.service
ssh_args=(-o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key)
for _ in $(seq 1 2900); do
  state=$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p ActiveState --value" 2>/dev/null || true)
  case "$state" in inactive|failed) break ;; *) sleep 60 ;; esac
done
[[ "$state" == inactive ]]
[[ "$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p Result --value")" == success ]]
ssh "${ssh_args[@]}" "$host" "test -f $runs/opencode_pro_student_text_handoff_20260904/HANDOFF_PROTOCOL_AUDITS_COMPLETE"
mountpoint -q /media/jcole75/8T
[[ -f "$teacher_archive/27B_GATE_COMPLETE.json" && ! -e "$archive" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
mkdir -p "$archive/alone" "$archive/handoff"
for category in alone text_handoff; do
  target=alone
  if [[ "$category" == text_handoff ]]; then target=handoff; fi
  rsync -a --bwlimit=10240 --exclude='workspace/' --exclude='scratch/' --exclude='http_capture/' --exclude='training/' \
    -e 'ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key' \
    "$host:$runs/opencode_pro_student_${category}_20260904/" "$archive/$target/"
done
python3 - "$archive" "$teacher_archive" <<'PY'
import json,sys
from pathlib import Path
r,teacher=map(Path,sys.argv[1:]);specs=[]
mapping={'base':[],'champion':[],'adapters':{'7':[],'14':[]},'handoff':[]}
assert (r/'alone/STUDENT_ALONE_ARMS_FROZEN').is_file()
assert (r/'handoff/TEXT_HANDOFF_ARMS_FROZEN').is_file()
for replicate in (0,1):
    for category,folder in [('base',f'base-r{replicate}'),('7',f'adapter-u7-r{replicate}'),('14',f'adapter-u14-r{replicate}')]:
        specs.append({'name':folder,'kind':'compact','root':str(r/'alone'/folder/'evaluation'),'replicate':replicate})
        (mapping['base'] if category=='base' else mapping['adapters'][category]).append(folder)
    name=f'champion-r{replicate}'
    specs.append({'name':name,'kind':'champion','root':str(teacher/'arms'/name),'replicate':replicate})
    mapping['champion'].append(name)
    name=f'handoff-r{replicate}';parent=r/'handoff'/name
    specs.append({'name':name,'kind':'compact','root':str(parent/'student/evaluation'),'handoff_root':str(parent),'replicate':replicate})
    mapping['handoff'].append(name)
(r/'runs.json').write_text(json.dumps(specs,indent=2)+'\n')
(r/'mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
PY
python=$repo/.venv/bin/python
"$python" "$bundle/score_opencode_cutoff_snapshots.py" --runs "$archive/runs.json" --split "$bundle/split_manifest.json" --solutions "$repo/data/arc-agi-2_training_solutions.json" --output "$archive/scores.json" > "$archive/scoring.log"
"$python" "$bundle/audit_opencode_comparison_protocol.py" --scores "$archive/scores.json" --runs "$archive/runs.json" --challenges "$bundle/challenges.json" --output "$archive/protocol_audit.json" > "$archive/audit.log"
"$python" "$bundle/select_opencode_student_policy.py" --scores "$archive/scores.json" --protocol-audit "$archive/protocol_audit.json" --mapping "$archive/mapping.json" --output "$archive/STUDENT_GATE_COMPLETE.json" > "$archive/selection.log"
scp -q -i /home/jcole75/.ssh/tpu_key "$archive/STUDENT_GATE_COMPLETE.json" "$host:$runs/opencode_pro_student_alone_20260904/STUDENT_GATE_COMPLETE.json"
