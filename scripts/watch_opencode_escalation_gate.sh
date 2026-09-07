#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen local scoring bundle}
repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/opencode-pro-escalation-development-20260904
student=/media/jcole75/8T/arc2026-runs/opencode-pro-student-development-20260904
champion=/media/jcole75/8T/arc2026-runs/opencode-pro-27b-development-20260904
remote=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_selected_student_escalation_20260904
host=ubuntu@192.222.56.189
unit=arc-opencode-pro-selected-escalation-20260904.service
ssh_args=(-o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key)
for _ in $(seq 1 3100); do
  state=$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p ActiveState --value" 2>/dev/null || true)
  case "$state" in inactive|failed) break ;; *) sleep 60 ;; esac
done
[[ "$state" == inactive ]]
[[ "$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p Result --value")" == success ]]
ssh "${ssh_args[@]}" "$host" "test -f $remote/ESCALATION_ARMS_FROZEN"
mountpoint -q /media/jcole75/8T
[[ ! -e "$archive" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
mkdir -p "$archive/arms"
rsync -a --bwlimit=10240 --exclude='workspace/' --exclude='scratch/' --exclude='http_capture/' \
  -e 'ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key' \
  "$host:$remote/" "$archive/arms/"
python3 - "$archive" "$student" "$champion" <<'PY'
import json,sys
from pathlib import Path
r,student,champion=map(Path,sys.argv[1:])
selection=json.loads((student/'STUDENT_GATE_COMPLETE.json').read_text())
assert json.loads((r/'arms/SELECTION_RECEIPT.json').read_text())==selection
policy=selection['escalation_student_policy'];assert policy in ('base','adapter-7','adapter-14')
mapping={'base':[],'champion':[],'candidates':{'selective-escalation':[]}};specs=[]
for replicate in (0,1):
    folder=f'base-r{replicate}' if policy=='base' else f'adapter-u{policy.split("-")[1]}-r{replicate}'
    name=f'selected-student-r{replicate}'
    specs.append({'name':name,'kind':'compact','root':str(student/'alone'/folder/'evaluation'),'replicate':replicate})
    mapping['base'].append(name)
    name=f'champion-r{replicate}'
    specs.append({'name':name,'kind':'champion','root':str(champion/'arms'/name),'replicate':replicate});mapping['champion'].append(name)
    name=f'escalation-r{replicate}'
    specs.append({'name':name,'kind':'cascade','root':str(r/'arms'/name),'replicate':replicate});mapping['candidates']['selective-escalation'].append(name)
(r/'runs.json').write_text(json.dumps(specs,indent=2)+'\n')
(r/'mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
PY
python=$repo/.venv/bin/python
"$python" "$bundle/score_opencode_cutoff_snapshots.py" --runs "$archive/runs.json" --split "$bundle/split_manifest.json" --solutions "$repo/data/arc-agi-2_training_solutions.json" --output "$archive/scores.json" > "$archive/scoring.log"
"$python" "$bundle/audit_opencode_comparison_protocol.py" --scores "$archive/scores.json" --runs "$archive/runs.json" --challenges "$bundle/challenges.json" --output "$archive/protocol_audit.json" > "$archive/audit.log"
"$python" "$bundle/select_opencode_compact_checkpoint.py" --scores "$archive/scores.json" --protocol-audit "$archive/protocol_audit.json" --mapping "$archive/mapping.json" --candidate-kind cascade --output "$archive/ESCALATION_GATE_COMPLETE.json" > "$archive/selection.log"
scp -q -i /home/jcole75/.ssh/tpu_key "$archive/ESCALATION_GATE_COMPLETE.json" "$host:$remote/ESCALATION_GATE_COMPLETE.json"
