"""Freeze a label-free teacher routing panel from the bounded student phase."""
import argparse
import hashlib
import json
from pathlib import Path

from opencode_selective_escalation import unresolved


def prepare(student,challenges,split,started,panel='development'):
    run=json.loads((student/'run.json').read_text())
    done=json.loads((student/'COMPLETE.json').read_text())
    frozen=json.loads((student/'GENERATION_FROZEN.json').read_text())
    if (run['global_started_unix']!=started or run['global_budget_seconds']!=1200
            or done['status']!='GENERATED_AND_HOST_FINALIZED_NOT_SCORED'
            or done['global_deadline_unix']!=started+1200
            or not started<=frozen['unix']<=done['completed_unix']<=started+1200):
        raise ValueError('student phase scope or deadline differs')
    if run.get('panel','development')!=panel:raise ValueError('student panel role differs')
    if set(challenges)!=set(split[panel+'_ids']):raise ValueError('requested panel differs')
    if any(set(q)!={'input'} for task in challenges.values() for q in task['test']):raise ValueError('query labels forbidden')
    submission=json.loads((student/'submission.json').read_text())
    expected={task:[{'attempt_1':[],'attempt_2':[]} for q in content['test']] for task,content in challenges.items()}
    last=frozen['unix']
    for delivery in done['deliveries']:
        relative=Path(delivery['snapshot'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('unsafe snapshot path')
        path=student/relative
        if hashlib.sha256(path.read_bytes()).hexdigest()!=delivery['submission_sha256']:raise ValueError('student snapshot changed')
        if not last<=delivery['observed_unix']<=started+1200:raise ValueError('student publication deadline differs')
        last=delivery['observed_unix'];expected=json.loads(path.read_text())
    if submission!=expected:raise ValueError('student final differs from frozen delivered snapshot')
    holes=unresolved(submission,challenges)
    ids=[task for task in split[panel+'_ids'] if task in holes]
    return {'challenges':{task:challenges[task] for task in ids},
            'split':{'development_ids':ids if panel=='development' else [],'confirmation_ids':ids if panel=='confirmation' else []},
            'routing':{'global_started_unix':started,'global_deadline_unix':started+3600,
                       'student_phase_seconds':1200,'unresolved_slots':holes,
                       'student_submission_sha256':hashlib.sha256((student/'submission.json').read_bytes()).hexdigest(),
                       'selection_basis':'missing valid slots only; no correctness labels'}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('student','challenges','split','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--started-unix',type=float,required=True)
    p.add_argument('--panel',choices=('development','confirmation'),default='development')
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    run=json.loads((args.student/'run.json').read_text())
    if run['challenges_sha256']!=hashlib.sha256(args.challenges.read_bytes()).hexdigest() or run['split_sha256']!=hashlib.sha256(args.split.read_bytes()).hexdigest():
        raise ValueError('student input identity differs')
    result=prepare(args.student,json.loads(args.challenges.read_text()),json.loads(args.split.read_text()),args.started_unix,args.panel)
    args.output.mkdir(parents=True)
    for name,key in [('challenges.json','challenges'),('split_manifest.json','split'),('routing.json','routing')]:
        (args.output/name).write_text(json.dumps(result[key],indent=2)+'\n')
    (args.output/'EVALUATION_PANEL').write_text(args.panel+'\n')
    (args.output/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(args.output.iterdir())))
    print(json.dumps(result['routing'],indent=2))


if __name__=='__main__':main()
