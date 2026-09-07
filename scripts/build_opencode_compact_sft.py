#!/usr/bin/env python3
"""Assemble target-separated compact proposal/repair SFT candidates."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from opencode_compact_policy import learner_messages
from generate_opencode_compact_explanations import validate_explanation
from prepare_opencode_compaction_requests import verify_manifest


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def genuine_repair(row):
    context=json.loads(row['messages'][1]['content'])
    if context['previous_training_verifier'].get('passed') is not False:return False
    source=context['previous_program']
    if source==row['verified_target_program']:return False
    try:tree=ast.parse(source)
    except SyntaxError:return True
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='transform']
    if len(functions)!=1:return True
    body=[node for node in functions[0].body if not (isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str))]
    stub=(len(body)==1 and isinstance(body[0],ast.Raise) and isinstance(body[0].exc,ast.Call)
          and isinstance(body[0].exc.func,ast.Name) and body[0].exc.func.id=='NotImplementedError')
    return not stub


def assemble_row(row,recheck,explanation_result):
    if recheck['id']!=row['id'] or explanation_result['id']!=row['id']:raise ValueError('transition identity mismatch')
    if recheck['task_id']!=row['task_id'] or explanation_result['task_id']!=row['task_id']:raise ValueError('task identity mismatch')
    if not recheck['eligible_for_explanation'] or not recheck['verifier']['full_pass']:
        return None,'target_not_full_training_pass'
    if explanation_result['status']!='FORMATTED_EXPLANATION_FROZEN':return None,'teacher_explanation_rejected'
    if recheck['source_sha256']!=hashlib.sha256(row['verified_target_program'].encode()).hexdigest():
        raise ValueError('target changed after independent execution')
    explanation,_=validate_explanation({'content':json.dumps(explanation_result['explanation'])})
    messages=learner_messages(row,explanation)
    return {'id':row['id'],'task_id':row['task_id'],'messages':messages,
            'genuine_repair':genuine_repair(row),
            'target_source_sha256':recheck['source_sha256'],
            'teacher_response_sha256':explanation_result['response_sha256'],
            'teacher_explanation_semantics_verified':False},None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,action='append',required=True,help='JSON with requests, recheck, explanations paths')
    p.add_argument('--split',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise SystemExit('refusing overwrite')
    split=json.loads(args.split.read_text());plan=json.loads(args.plan.read_text())
    permitted=set(split['training_pool_ids'])
    prohibited=set(split['development_ids'])|set(split['confirmation_ids'])|set(split['excluded_ids'])
    rows=[];rejected=[];sources=[];seen=set()
    for spec_path in args.source:
        spec=json.loads(spec_path.read_text())
        request_root=Path(spec['requests']);explanation_root=Path(spec['explanations']);recheck_path=Path(spec['recheck'])
        request_manifest_sha=verify_manifest(request_root)
        explanation_manifest_sha=verify_manifest(explanation_root)
        request_path=request_root/'requests.jsonl'
        requests=[json.loads(line) for line in request_path.read_text().splitlines() if line]
        checks=json.loads(recheck_path.read_text());explanations=json.loads((explanation_root/'report.json').read_text())
        if checks['request_sha256']!=sha(request_path) or explanations['source_requests_sha256']!=sha(request_path):
            raise ValueError('source chain does not bind exact requests')
        if explanations['recheck_sha256']!=sha(recheck_path):raise ValueError('teacher used different recheck')
        checks_by_id={row['id']:row for row in checks['results']}
        descriptions={row['id']:row for row in explanations['results']}
        if len(checks_by_id)!=len(checks['results']) or len(descriptions)!=len(explanations['results']):
            raise ValueError('duplicate source results')
        if {r['id'] for r in requests}!=set(checks_by_id) or set(checks_by_id)!=set(descriptions):
            raise ValueError('source transition sets differ')
        for row in requests:
            if row['id'] in seen:raise ValueError('duplicate transition across sources')
            seen.add(row['id'])
            if row['task_id'] not in permitted or row['task_id'] in prohibited:raise ValueError('excluded task in training source')
            sample,reason=assemble_row(row,checks_by_id[row['id']],descriptions[row['id']])
            if sample:rows.append(sample)
            else:rejected.append({'id':row['id'],'task_id':row['task_id'],'reason':reason})
        sources.append({'spec_sha256':sha(spec_path),'requests_manifest_sha256':request_manifest_sha,
                        'explanations_manifest_sha256':explanation_manifest_sha,'recheck_sha256':sha(recheck_path)})
    counts=Counter(row['task_id'] for row in rows)
    for row in rows:row['task_weight']=1/counts[row['task_id']]
    repairs=sum(row['genuine_repair'] for row in rows)
    enough=(len(counts)>=plan['data_admission']['minimum_distinct_training_tasks']
            and repairs>=plan['data_admission']['minimum_non_stub_repair_transitions'])
    args.output.mkdir(parents=True)
    data=args.output/'train.jsonl'
    data.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in sorted(rows,key=lambda r:r['id'])))
    report={'schema':'opencode-compact-sft-candidates-v1','status':'READY_FOR_TOKENIZATION' if enough else 'NEEDS_MORE_VERIFIED_DATA',
            'rows':len(rows),'tasks':len(counts),'genuine_repairs':repairs,'rejected':rejected,'sources':sources,
            'split_sha256':sha(args.split),'plan_sha256':sha(args.plan),'train_sha256':sha(data),
            'policy_sha256':sha(Path(__file__).with_name('opencode_compact_policy.py')),
            'query_outputs_used':False,'training_approved':False,'assistant_only_loss_required':True}
    (args.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.output/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(args.output.iterdir()) if p.is_file()))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
