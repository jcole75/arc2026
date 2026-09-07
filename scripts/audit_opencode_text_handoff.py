"""Label-free audit of both phases of a frozen end-to-end text handoff."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_opencode_comparison_protocol import audit_compact
from opencode_text_handoff import load_handoff


def audit(root,tasks,teacher_relative='teacher/evaluation',student_relative='student/evaluation'):
    teacher=root/teacher_relative;student=root/student_relative
    teacher_run=json.loads((teacher/'run.json').read_text())
    student_run=json.loads((student/'run.json').read_text())
    started=teacher_run['global_started_unix']
    handoffs=load_handoff(root/'handoff.json',tasks,started)
    reports={'teacher':audit_compact(teacher,tasks,generation_only=True),
             'student':audit_compact(student,tasks,handoffs=handoffs)}
    failures=[]
    if student_run['global_started_unix']!=started or student_run['global_budget_seconds']!=3600:
        failures.append('student clock or total budget differs')
    handoff_sha=hashlib.sha256((root/'handoff.json').read_bytes()).hexdigest()
    if student_run['text_handoff_sha256']!=handoff_sha:
        failures.append('student did not bind handoff bytes')
    if teacher_run['replicate']!=student_run['replicate']:
        failures.append('phase replicate differs')
    sources={}
    for phase in (teacher,student):
        for path in phase.rglob('*'):
            if path.is_file() and 'workspace' not in path.relative_to(phase).parts:
                sources[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
    sources['handoff.json']=handoff_sha
    return {'status':'COMPLETE','protocol_clean':not failures and all(r['protocol_clean'] for r in reports.values()),
            'failures':failures,'phases':reports,'text_handoff_coverage':len(handoffs),
            'source_sha256':sources,'query_labels_read':False,
            'limitation':'Recorded protocol and timing, not proof of query correctness or deployment speed.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','challenges','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--synthetic-layout',action='store_true')
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    tasks=json.loads(args.challenges.read_text())
    if any(set(q)!={'input'} for task in tasks.values() for q in task['test']):raise ValueError('query labels forbidden')
    kwargs={'teacher_relative':'teacher','student_relative':'student'} if args.synthetic_layout else {}
    result=audit(args.root,tasks,**kwargs)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
    if not result['protocol_clean']:raise SystemExit(1)


if __name__=='__main__':main()
