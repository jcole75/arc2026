#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen local scoring bundle}
repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/opencode-pro-27b-fallback-development-20260904
student=/media/jcole75/8T/arc2026-runs/opencode-pro-27b-development-20260904
champion=/media/jcole75/8T/arc2026-runs/opencode-pro-27b-development-20260904
remote=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_selected_27b_fallback_20260904
host=ubuntu@192.222.56.189
unit=arc-opencode-pro-selected-27b-fallback-20260904.service
ssh_args=(-o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key)
for _ in $(seq 1 3300); do
  state=$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p ActiveState --value" 2>/dev/null || true)
  case "$state" in inactive|failed) break ;; *) sleep 60 ;; esac
done
[[ "$state" == inactive ]]
[[ "$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p Result --value")" == success ]]
ssh "${ssh_args[@]}" "$host" "test -f $remote/FALLBACK_ARMS_FROZEN || test -f $remote/SKIPPED_NO_QUALIFYING_27B_CHECKPOINT"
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
selection=json.loads((student/'27B_GATE_COMPLETE.json').read_text())
assert json.loads((r/'arms/SELECTION_RECEIPT.json').read_text())==selection
policy=selection['selected_checkpoint'];assert policy in (None,'7','14')
if policy is None:
    assert (r/'arms/SKIPPED_NO_QUALIFYING_27B_CHECKPOINT').is_file()
    (r/'FALLBACK_GATE_COMPLETE.json').write_text(json.dumps({'status':'SKIPPED_NO_QUALIFYING_27B_CHECKPOINT','selected_checkpoint':None,'promoted':False})+'\n')
    raise SystemExit(0)
assert (r/'arms/FALLBACK_ARMS_FROZEN').is_file()
mapping={'base':[],'champion':[],'candidates':{'27b-fallback':[]}};specs=[]
for replicate in (0,1):
    folder=f'adapter-u{policy}-r{replicate}'
    name=f'selected-27b-r{replicate}'
    specs.append({'name':name,'kind':'compact','root':str(student/'arms'/folder/'evaluation'),'replicate':replicate})
    mapping['base'].append(name)
    name=f'champion-r{replicate}'
    specs.append({'name':name,'kind':'champion','root':str(champion/'arms'/name),'replicate':replicate});mapping['champion'].append(name)
    name=f'fallback-r{replicate}'
    specs.append({'name':name,'kind':'cascade','root':str(r/'arms'/name),'replicate':replicate});mapping['candidates']['27b-fallback'].append(name)
(r/'runs.json').write_text(json.dumps(specs,indent=2)+'\n')
(r/'mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
PY
if [[ -f "$archive/FALLBACK_GATE_COMPLETE.json" ]]; then
  scp -q -i /home/jcole75/.ssh/tpu_key "$archive/FALLBACK_GATE_COMPLETE.json" "$host:$remote/FALLBACK_GATE_COMPLETE.json"
  exit 0
fi
python=$repo/.venv/bin/python
"$python" "$bundle/score_opencode_cutoff_snapshots.py" --runs "$archive/runs.json" --split "$bundle/split_manifest.json" --solutions "$repo/data/arc-agi-2_training_solutions.json" --output "$archive/scores.json" > "$archive/scoring.log"
"$python" "$bundle/audit_opencode_comparison_protocol.py" --scores "$archive/scores.json" --runs "$archive/runs.json" --challenges "$bundle/challenges.json" --output "$archive/protocol_audit.json" > "$archive/audit.log"
"$python" "$bundle/select_opencode_compact_checkpoint.py" --scores "$archive/scores.json" --protocol-audit "$archive/protocol_audit.json" --mapping "$archive/mapping.json" --candidate-kind cascade --output "$archive/FALLBACK_GATE_COMPLETE.json" > "$archive/selection.log"
scp -q -i /home/jcole75/.ssh/tpu_key "$archive/FALLBACK_GATE_COMPLETE.json" "$host:$remote/FALLBACK_GATE_COMPLETE.json"
