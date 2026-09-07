#!/usr/bin/env python3
"""Freeze real failed training programs for targeted repair; no synthetic corruption."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from prepare_opencode_compaction_requests import verify_manifest, canonical


def is_stub(source):
    try:tree=ast.parse(source)
    except SyntaxError:return False
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='transform']
    if len(functions)!=1:return False
    body=[n for n in functions[0].body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str))]
    if len(body)!=1 or not isinstance(body[0],ast.Raise):return False
    exc=body[0].exc
    return (isinstance(exc,ast.Name) and exc.id=='NotImplementedError') or (isinstance(exc,ast.Call) and isinstance(exc.func,ast.Name) and exc.func.id=='NotImplementedError')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--requests',type=Path,action='append',required=True)
    p.add_argument('--split',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    split=json.loads(args.split.read_text())
    permitted=set(split['training_pool_ids']);prohibited=set(split['development_ids'])|set(split['confirmation_ids'])|set(split['excluded_ids'])
    seeds={};already_repaired=set();sources=[]
    for root in args.requests:
        manifest=verify_manifest(root)
        for line in (root/'requests.jsonl').read_text().splitlines():
            row=json.loads(line);task_id=row['task_id']
            if task_id not in permitted or task_id in prohibited:raise ValueError('prohibited repair seed task')
            context=json.loads(row['messages'][1]['content'])
            if set(context)!={'demonstrations','previous_program','previous_training_verifier','verified_program','new_training_verifier'}:
                raise ValueError('unexpected seed source fields')
            if context['new_training_verifier']['passed']:
                already_repaired.add((task_id,hashlib.sha256(context['previous_program'].encode()).hexdigest()))
            for program,feedback in [(context['previous_program'],context['previous_training_verifier']),
                                     (context['verified_program'],context['new_training_verifier'])]:
                if feedback['passed'] is not False or is_stub(program):continue
                source_sha=hashlib.sha256(program.encode()).hexdigest()
                key=(task_id,source_sha)
                seed={'id':canonical({'task_id':task_id,'failed_source_sha256':source_sha}),
                      'task_id':task_id,'demonstrations':context['demonstrations'],
                      'previous_program':program,'training_feedback':feedback,
                      'source_transition_id':row['id'],'source_manifest_sha256':manifest,
                      'failed_source_sha256':source_sha,'query_inputs_present':False,
                      'fresh_independent_execution_required':True,'training_approved':False}
                if key in seeds and seeds[key]['demonstrations']!=seed['demonstrations']:raise ValueError('seed fixture differs')
                seeds.setdefault(key,seed)
        sources.append({'root':str(root),'manifest_sha256':manifest})
    unresolved=[seed for key,seed in seeds.items() if key not in already_repaired]
    args.output.mkdir(parents=True)
    path=args.output/'seeds.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in sorted(unresolved,key=lambda r:r['id'])))
    report={'status':'PREPARED_NOT_RECHECKED','rows':len(unresolved),'tasks':len({r['task_id'] for r in unresolved}),
            'already_repaired_failed_states_excluded':len(set(seeds)&already_repaired),'sources':sources,
            'seed_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'query_labels_read':False,
            'synthetic_corruption_used':False,'training_approved':False}
    (args.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.output/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(args.output.iterdir()) if p.is_file()))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
