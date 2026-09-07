#!/usr/bin/env python3
"""Join verified actions to training-only proposal/repair compaction requests.

This prepares teacher requests, not an approved SFT corpus. The teacher must
still explain the rule and repair; no explanation is inferred from token counts.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path


def sha(raw): return hashlib.sha256(raw).hexdigest()
def canonical(value): return sha(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())


def verify_manifest(root, allow_python_cache=False):
    manifest=root/'SHA256SUMS'
    paths=set()
    for line in manifest.read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        name=name.removeprefix('*').removeprefix('./')
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts or name in paths:
            raise ValueError('unsafe or duplicate manifest entry')
        paths.add(name)
        if sha((root/rel).read_bytes())!=expected:raise ValueError('manifest mismatch: '+name)
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS'
            and not (allow_python_cache and '__pycache__' in p.relative_to(root).parts and p.suffix=='.pyc')}
    if actual!=paths:raise ValueError('unmanifested corpus files')
    return sha(manifest.read_bytes())


def transform_contract(source):
    tree=ast.parse(source)
    functions=[n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='transform']
    if len(functions)!=1 or not isinstance(functions[0],ast.FunctionDef) or functions[0] not in tree.body:
        raise ValueError('expected one top-level synchronous transform')
    args=functions[0].args
    if len(args.posonlyargs)+len(args.args)!=1 or args.kwonlyargs or args.vararg or args.kwarg or args.defaults:
        raise ValueError('transform signature must accept exactly one grid')


def make_request(task, before, after, before_verifier, after_verifier):
    transform_contract(after)
    prompt={
        'demonstrations':task['train'],
        'previous_program':before,
        'previous_training_verifier':before_verifier,
        'verified_program':after,
        'new_training_verifier':after_verifier,
    }
    return [
        {'role':'system','content':
         'Summarize an ARC program discovery or repair from supplied demonstrations and two program states. '
         'Return JSON with rule, evidence, rejected_alternative, and repair_reason strings, totaling at most 250 words. '
         'Explain reusable relations and the specific demonstrated mismatch that the revision fixes. '
         'Do not invent a search history or claim query correctness. If an alternative is not distinguishable, state that ambiguity. '
         'Do not repeat the programs or grids. Preserve useful tests, backtracking and exceptions supported by demonstrations. '
         'No tools or execution are available. Only supplied training demonstrations are evidence.'},
        {'role':'user','content':json.dumps(prompt,separators=(',',':'))},
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run=args.run_root; bundle=args.bundle; out=args.output
    if out.exists():raise SystemExit('refusing overwrite')
    if not (run/'PHASE0_COMPLETE').exists() or (run/'FAILED').exists():
        raise ValueError('source collection is not complete and successful')
    bundle_sha=verify_manifest(bundle, allow_python_cache=True)
    corpus=run/'pilot/corpus'; journal=run/'pilot/state_journal'
    corpus_sha=verify_manifest(corpus); journal_sha=verify_manifest(journal)
    split=json.loads((bundle/'split_manifest.json').read_text())
    panel=json.loads((bundle/'data/panel.json').read_text())
    tasks=json.loads((bundle/'data/challenges.json').read_text())
    permitted=set(split['training_pool_ids'])
    excluded=set(split['development_ids'])|set(split['confirmation_ids'])|set(split['excluded_ids'])
    if set(tasks)!=set(panel['dev_task_ids']) or not set(tasks)<=permitted or set(tasks)&excluded:
        raise ValueError('collection training eligibility mismatch')
    if any(set(t)!= {'train','test'} or any(set(q)!={'input'} for q in t['test']) for t in tasks.values()):
        raise ValueError('unexpected generation data fields')
    summary=json.loads((corpus/'summary.json').read_text())
    if summary['status']!='PASS' or summary['split']!='train':raise ValueError('corpus is not training data')
    records=json.loads((run/'pilot/records.json').read_text())['records']
    clean_ids={tid for tid in tasks if all(r.get('audit',{}).get('protocol_clean') is True for r in records if r['task_id']==tid)
               and {int(r['test_index']) for r in records if r['task_id']==tid}==set(range(len(tasks[tid]['test'])))}
    actions=[json.loads(line) for line in (journal/'journal.jsonl').read_text().splitlines() if line]
    rows=[json.loads(line) for line in (corpus/'train.jsonl').read_text().splitlines() if line]
    result=[]; excluded_rows=[]
    for row in rows:
        meta=row['metadata'];tid=meta['task_id']
        if tid not in tasks:raise ValueError('corpus task absent from generation bundle')
        if tid not in clean_ids:
            excluded_rows.append({'task_id':tid,'reason':'task protocol not clean'});continue
        matched=[a for a in actions if a['task_id']==tid and a['mutation']
                 and a['state_before']['solver_sha256']==meta['before_solver_sha256']
                 and a['state_after']['solver_sha256']==meta['after_solver_sha256']
                 and a['call_id'] in meta['tool_call_ids']]
        if len(matched)!=1:raise ValueError('ambiguous or absent verified transition')
        action=matched[0]
        if action['task_state_sha256']!=canonical({'train':tasks[tid]['train']}):raise ValueError('training fixture mismatch')
        programs={}
        for which in ('before','after'):
            expected=meta[f'{which}_solver_sha256']
            raw=(journal/'solver_states'/tid/f'{expected}.py').read_bytes()
            if sha(raw)!=expected or action[f'state_{which}']['verifier']!=meta[f'{which}_verifier']:
                raise ValueError('solver or verifier provenance mismatch')
            programs[which]=raw.decode()
        try:
            messages=make_request(tasks[tid],programs['before'],programs['after'],meta['before_verifier'],meta['after_verifier'])
        except (SyntaxError,ValueError) as exc:
            excluded_rows.append({'task_id':tid,'reason':str(exc)});continue
        result.append({
            'id':canonical({'task_id':tid,'capture_sequence':meta['capture_sequence'],'after':meta['after_solver_sha256']}),
            'task_id':tid,'messages':messages,
            'verified_target_program':programs['after'],
            'provenance':{'before_sha256':meta['before_solver_sha256'],'after_sha256':meta['after_solver_sha256'],
                          'request_body_sha256':meta['request_body_sha256'],'response_body_sha256':meta['response_body_sha256'],
                          'call_ids':meta['tool_call_ids'],'after_training_verifier':meta['after_verifier']},
            'teacher_explanation':None,'approved_for_training':False,
        })
    if not result:raise ValueError('no eligible verified transitions')
    out.mkdir(parents=True)
    (out/'requests.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
    report={'schema':'opencode-pro-compaction-requests-v1','status':'PREPARED_NOT_TRAINING_APPROVED',
            'rows':len(result),'tasks':len({r['task_id'] for r in result}),'excluded_rows':excluded_rows,
            'source_bundle_sha256':bundle_sha,'source_corpus_sha256':corpus_sha,'source_journal_sha256':journal_sha,
            'query_inputs_in_requests':False,'query_outputs_read':False,
            'pending':['teacher_compact_rule_and_repair_explanations','input_immutability_and_executable_target_recheck',
                       'tokenizer_and_assistant_loss_boundary_audit','matched_development_generation_gate']}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file()))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
