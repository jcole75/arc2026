#!/usr/bin/env python3
"""Audit frozen compact requests and champion records independently of scoring."""
import argparse
import hashlib
import json
from pathlib import Path

from opencode_compact_policy import SYSTEM
from run_opencode_compact_policy import parse_response


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def archived_handoff(root,tasks):
    """Verify a remote label-free audit against its archived relative files."""
    path=root/'independent_protocol_audit.json'
    report=json.loads(path.read_text())
    if report['status']!='COMPLETE' or report['protocol_clean'] is not True or report['query_labels_read'] is not False:
        raise ValueError('handoff protocol audit not clean')
    sources=report['source_sha256']
    required={'handoff.json','teacher/evaluation/COMPLETE.json','teacher/evaluation/GENERATION_FROZEN.json',
              'student/evaluation/COMPLETE.json','student/evaluation/run.json'}
    if not required<=set(sources):raise ValueError('handoff audit sources incomplete')
    for name,expected in sources.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('unsafe audit source path')
        if sha(root/relative)!=expected:raise ValueError('handoff audit source changed')
    value=json.loads((root/'handoff.json').read_text())
    entries=value['entries']
    if not set(entries)<=set(tasks) or any(set(entry)!={'rule','evidence'} for entry in entries.values()):
        raise ValueError('archived handoff input scope differs')
    student=json.loads((root/'student/evaluation/run.json').read_text())
    if student['text_handoff_sha256']!=sha(root/'handoff.json'):
        raise ValueError('student handoff identity differs')
    return entries,sha(path)


def audit_compact(root,tasks,handoffs=None,generation_only=False):
    failures=[];requests=0;accepted=0
    frozen=json.loads((root/'GENERATION_FROZEN.json').read_text())
    complete=json.loads((root/'COMPLETE.json').read_text())
    expected_status='TEACHER_GENERATION_FROZEN_NO_QUERY_EXECUTION' if generation_only else 'GENERATED_AND_HOST_FINALIZED_NOT_SCORED'
    if complete['status']!=expected_status:failures.append('completion scope differs')
    if set(frozen['candidate_records'])!=set(tasks):failures.append('candidate task set differs')
    for task,content in tasks.items():
        for directory in sorted((root/task).glob('step-*')):
            body=json.loads((directory/'request.body').read_text());requests+=1
            messages=body['messages']
            if len(messages)!=2 or [m['role'] for m in messages]!=['system','user'] or messages[0]['content']!=SYSTEM:
                failures.append(f'{task}/{directory.name}: request contract differs');continue
            context=json.loads(messages[1]['content'])
            expected_fields={'demonstrations','previous_program','training_feedback'}
            if handoffs is not None and task in handoffs:
                expected_fields.add('teacher_text_handoff')
                if context.get('teacher_text_handoff')!=handoffs[task]:
                    failures.append(f'{task}/{directory.name}: verified teacher text differs')
            if set(context)!=expected_fields or context['demonstrations']!=content['train']:
                failures.append(f'{task}/{directory.name}: learner input scope differs')
            if body.get('tools') or body['chat_template_kwargs'].get('enable_thinking') is not False or body['max_tokens']!=8192:
                failures.append(f'{task}/{directory.name}: compact policy differs')
            if (directory/'candidate.json').exists():
                accepted+=1
                candidate=json.loads((directory/'candidate.json').read_text())
                matched=[r for r in frozen['candidate_records'][task] if r['step']==candidate['step']]
                if matched!=[candidate]:failures.append(f'{task}/{directory.name}: candidate differs from frozen generation')
                program,explanation=parse_response(json.loads((directory/'response.body').read_text()))
                if program!=(directory/'program.py').read_text() or hashlib.sha256(program.encode()).hexdigest()!=candidate['program_sha256']:
                    failures.append(f'{task}/{directory.name}: program response identity differs')
                verifier=json.loads((directory/'verifier.json').read_text())
                if verifier['training_only'] is not True or verifier['test_inputs_executed'] is not False or verifier['total_pairs']!=len(content['train']):
                    failures.append(f'{task}/{directory.name}: verifier scope differs')
    if generation_only:
        if complete.get('query_inputs_executed') is not False or list(root.rglob('host_query_inputs.json')) or list(root.rglob('host_query_result.json')):
            failures.append('teacher query execution detected')
    for delivery in complete.get('deliveries',[]):
        directory=root/delivery['task_id']/f"step-{delivery['step']}"
        verifier=json.loads((directory/'verifier.json').read_text())
        query=json.loads((directory/'host_query_result.json').read_text())
        if not verifier['full_pass'] or verifier['input_mutations'] or verifier['errors']:
            failures.append('delivered program did not pass strict demonstration verification')
        if query['observed_unix']<frozen['unix'] or delivery['observed_unix']<frozen['unix'] or not query['in_global_budget']:
            failures.append('query execution/publication timing differs')
    return {'protocol_clean':not failures,'failures':failures,'request_count':requests,'candidate_count':accepted,
            'scope':'recorded learner input, response/code identity, strict training verification and post-generation query timing'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['scores','runs','challenges','output']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    scores=json.loads(args.scores.read_text());specs=json.loads(args.runs.read_text())
    tasks=json.loads(args.challenges.read_text())
    if scores['challenges_sha256']!=sha(args.challenges):raise ValueError('audit challenge identity differs')
    if any(set(q)!={'input'} for task in tasks.values() for q in task['test']):raise ValueError('audit does not accept query labels')
    if {s['name'] for s in specs}!=set(scores['results']):raise ValueError('audit arm set differs')
    for path,expected in scores['source_sha256'].items():
        # Do not open the scorer's solutions file during this label-free audit.
        if path==scores['solutions_path']:continue
        if sha(Path(path))!=expected:raise ValueError('scored source changed before protocol audit')
    arms={}
    for spec in specs:
        root=Path(spec['root'])
        if spec['kind']=='compact':
            handoffs=None;receipt=None
            if spec.get('handoff_root'):
                parent=Path(spec['handoff_root'])
                if root.resolve()!=(parent/'student/evaluation').resolve():raise ValueError('handoff student path differs')
                handoffs,receipt=archived_handoff(parent,tasks)
            arms[spec['name']]=audit_compact(root,tasks,handoffs=handoffs)
            if receipt:arms[spec['name']]['handoff_audit_sha256']=receipt
        elif spec['kind']=='champion':
            records_path=root/'pilot/records.json'
            records=json.loads(records_path.read_text())['records']
            failures=[]
            for record in records:
                audit=record.get('audit',{})
                if audit.get('protocol_clean') is not True:failures.append(f"{record['task_id']}: champion protocol audit not clean")
            expected={(task,index) for task,content in tasks.items() for index in range(len(content['test']))}
            seen=[(r['task_id'],int(r['test_index'])) for r in records]
            if len(seen)!=len(set(seen)) or not set(seen)<=expected:failures.append('champion query coverage malformed')
            arms[spec['name']]={'protocol_clean':not failures,'failures':failures,
                'records_sha256':sha(records_path),'record_count':len(records),
                'scope':'existing production protocol audit; missing predictions are handled by cutoff scoring'}
        elif spec['kind']=='cascade':
            from audit_opencode_escalation import audit as audit_cascade
            arms[spec['name']]=audit_cascade(root,tasks)
        else:raise ValueError('unexpected arm kind')
    report={'status':'COMPLETE','score_file_sha256':sha(args.scores),'arms':arms,
            'challenges_sha256':sha(args.challenges),'query_labels_read':False,
            'limitation':'mechanical protocol audit; does not prove learned rule generality'}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
