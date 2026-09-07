#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen confirmation scoring bundle}
repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/opencode-pro-reserved-confirmation-20260904
remote=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_reserved_confirmation_20260904
host=ubuntu@192.222.56.189
unit=arc-opencode-pro-reserved-confirmation-20260904.service
ssh_args=(-o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key)
for _ in $(seq 1 4100); do
  state=$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p ActiveState --value" 2>/dev/null || true)
  case "$state" in inactive|failed) break ;; *) sleep 60 ;; esac
done
[[ "$state" == inactive ]]
[[ "$(ssh "${ssh_args[@]}" "$host" "systemctl show $unit -p Result --value")" == success ]]
ssh "${ssh_args[@]}" "$host" "test -f $remote/CONFIRMATION_GENERATION_COMPLETE || test -f $remote/SKIPPED_NO_QUALIFYING_POLICY"
mountpoint -q /media/jcole75/8T
[[ ! -e "$archive" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
mkdir "$archive"
rsync -a --bwlimit=10240 --exclude='workspace/' --exclude='scratch/' --exclude='http_capture/' \
  -e 'ssh -o BatchMode=yes -o ConnectTimeout=8 -i /home/jcole75/.ssh/tpu_key' "$host:$remote/" "$archive/"
python3 - "$archive" <<'PY'
import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1]);decision=json.loads((r/'DECISION.json').read_text())
if (r/'SKIPPED_NO_QUALIFYING_POLICY').exists():
    assert decision['status']=='NO_DEVELOPMENT_CANDIDATE_QUALIFIED'
    (r/'CONFIRMATION_GATE_COMPLETE.json').write_text(json.dumps({'status':'SKIPPED_NO_QUALIFYING_POLICY','confirmation_executed':False,'promoted':False})+'\n')
    raise SystemExit(0)
assert (r/'arms/ALL_CONFIRMATION_ARMS_FROZEN').is_file()
assert (r/'arms/POLICY_SHA256').read_text().strip()==hashlib.sha256((r/'POLICY.json').read_bytes()).hexdigest()
policy=json.loads((r/'POLICY.json').read_text());assert policy['status']=='POLICY_ARTIFACTS_FROZEN'
assert policy['policy_id']==decision['selected']['policy_id']
kind=policy['candidate']['kind'];assert kind in ('compact','handoff','cascade')
mapping={'base':[],'champion':[],'candidates':{policy['policy_id']:[]}};specs=[]
for replicate in (0,1):
    for category in ('candidate','control','champion'):
        name=f'{category}-r{replicate}';root=r/'arms'/name
        item={'name':name,'replicate':replicate}
        if category=='champion':item.update(kind='champion',root=str(root));mapping['champion'].append(name)
        elif category=='control':item.update(kind='compact',root=str(root/'evaluation'));mapping['base'].append(name)
        else:
            item.update(kind='cascade' if kind=='cascade' else 'compact',root=str(root if kind=='cascade' else root/('student/evaluation' if kind=='handoff' else 'evaluation')))
            if kind=='handoff':item['handoff_root']=str(root)
            mapping['candidates'][policy['policy_id']].append(name)
        specs.append(item)
(r/'runs.json').write_text(json.dumps(specs,indent=2)+'\n');(r/'mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')
(r/'candidate_kind.txt').write_text('cascade' if kind=='cascade' else 'compact')
PY
if [[ -f "$archive/CONFIRMATION_GATE_COMPLETE.json" ]]; then
  scp -q -i /home/jcole75/.ssh/tpu_key "$archive/CONFIRMATION_GATE_COMPLETE.json" "$host:$remote/CONFIRMATION_GATE_COMPLETE.json"
  exit 0
fi
python=$repo/.venv/bin/python
"$python" "$bundle/score_opencode_cutoff_snapshots.py" --runs "$archive/runs.json" --split "$bundle/split_manifest.json" --panel confirmation --solutions "$repo/data/arc-agi-2_training_solutions.json" --output "$archive/scores.json" > "$archive/scoring.log"
"$python" "$bundle/audit_opencode_comparison_protocol.py" --scores "$archive/scores.json" --runs "$archive/runs.json" --challenges "$bundle/challenges.json" --output "$archive/protocol_audit.json" > "$archive/audit.log"
"$python" "$bundle/select_opencode_compact_checkpoint.py" --scores "$archive/scores.json" --protocol-audit "$archive/protocol_audit.json" --mapping "$archive/mapping.json" --candidate-kind "$(cat "$archive/candidate_kind.txt")" --output "$archive/paired_assessment.json" > "$archive/selection.log"
python3 - "$archive" <<'PY'
import hashlib,json,sys
from pathlib import Path
r=Path(sys.argv[1]);assessment=json.loads((r/'paired_assessment.json').read_text())
result={'status':'CONFIRMATION_ASSESSED','confirmation_executed':True,
        'paired_gate_passed':assessment['selected_checkpoint'] is not None,
        'policy_id':json.loads((r/'POLICY.json').read_text())['policy_id'],
        'artifact_sha256':{n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in ['scores.json','protocol_audit.json','paired_assessment.json','POLICY.json']},
        'four_l4_complete':False,'promoted':False}
(r/'CONFIRMATION_GATE_COMPLETE.json').write_text(json.dumps(result,indent=2)+'\n')
PY
scp -q -i /home/jcole75/.ssh/tpu_key "$archive/CONFIRMATION_GATE_COMPLETE.json" "$host:$remote/CONFIRMATION_GATE_COMPLETE.json"
