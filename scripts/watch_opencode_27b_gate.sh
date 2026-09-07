#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen local scoring bundle}
repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/opencode-pro-27b-development-20260904
remote=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_development_after_repair_20260904
host=ubuntu@192.222.56.189
unit=arc-opencode-pro-development-after-repair-20260904.service
ssh_args=(-o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key)
for _ in $(seq 1 1800); do
  state=$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p ActiveState --value" 2>/dev/null || true)
  case "$state" in inactive|failed) break ;; *) sleep 60 ;; esac
done
[[ "$state" == inactive ]]
[[ "$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p Result --value")" == success ]]
ssh "${ssh_args[@]}" "$host" "test -f $remote/ALL_ARMS_FROZEN"
mountpoint -q /media/jcole75/8T
[[ ! -e "$archive" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
mkdir -p "$archive/arms"
rsync -a --bwlimit=10240 --exclude='workspace/' --exclude='scratch/' --exclude='http_capture/' \
  -e 'ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key' \
  "$host:$remote/" "$archive/arms/"
python3 - "$archive" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);updates=[int(x) for x in (r/'arms/checkpoints.txt').read_text().splitlines()]
assert updates==[7,14]
specs=[]
mapping={'base':[],'champion':[],'candidates':{str(u):[] for u in updates}}
for replicate in (0,1):
    for category,folder,kind in [('base',f'base-r{replicate}','compact'),('champion',f'champion-r{replicate}','champion')]+[(str(u),f'adapter-u{u}-r{replicate}','compact') for u in updates]:
        name=folder;root=r/'arms'/folder
        if kind=='compact':root=root/'evaluation'
        specs.append({'name':name,'kind':kind,'root':str(root),'replicate':replicate})
        if category in ('base','champion'):mapping[category].append(name)
        else:mapping['candidates'][category].append(name)
(r/'runs.json').write_text(json.dumps(specs,indent=2)+'\n')
(r/'mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
PY
python=$repo/.venv/bin/python
"$python" "$bundle/score_opencode_cutoff_snapshots.py" --runs "$archive/runs.json" --split "$bundle/split_manifest.json" --solutions "$repo/data/arc-agi-2_training_solutions.json" --output "$archive/scores.json" > "$archive/scoring.log"
"$python" "$bundle/audit_opencode_comparison_protocol.py" --scores "$archive/scores.json" --runs "$archive/runs.json" --challenges "$bundle/challenges.json" --output "$archive/protocol_audit.json" > "$archive/audit.log"
"$python" "$bundle/select_opencode_compact_checkpoint.py" --scores "$archive/scores.json" --protocol-audit "$archive/protocol_audit.json" --mapping "$archive/mapping.json" --output "$archive/selection.json" > "$archive/selection.log"
python3 - "$archive" <<'PY'
import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1]);selected=json.loads((r/'selection.json').read_text())['selected_checkpoint']
value={'status':'27B_DEVELOPMENT_GATE_COMPLETE','selected_checkpoint':selected,
       'artifact_sha256':{n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in ['scores.json','protocol_audit.json','selection.json']},
       'local_archive':str(r),'confirmation_complete':False,'four_l4_complete':False,'promoted':False}
(r/'27B_GATE_COMPLETE.json').write_text(json.dumps(value,indent=2)+'\n')
PY
scp -q -i /home/jcole75/.ssh/tpu_key "$archive/27B_GATE_COMPLETE.json" "$host:$remote/27B_GATE_COMPLETE.json"
