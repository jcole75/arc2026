#!/usr/bin/env python3
"""Generate bounded, frozen teacher summaries of training-only program transitions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib import request
from urllib.parse import urlparse

KEYS={'rule','evidence','rejected_alternative','repair_reason'}


def validate_explanation(message):
    if message.get('tool_calls'):raise ValueError('explanation must not execute tools')
    value=json.loads(message['content'])
    if set(value)!=KEYS or any(not isinstance(v,str) or not v.strip() for v in value.values()):
        raise ValueError('explanation schema mismatch')
    words=sum(len(v.split()) for v in value.values())
    if words>250:raise ValueError('explanation exceeds 250-word cap')
    return value,words


def durable(path,raw):
    with path.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())


def generate(row,root,base_url,model):
    directory=root/row['id'];directory.mkdir()
    body={'model':model,'messages':row['messages'],'stream':False,'temperature':0.7,
          'top_p':0.95,'top_k':20,'seed':20260904,'max_tokens':8192,
          'chat_template_kwargs':{'enable_thinking':False},
          'response_format':{'type':'json_object'}}
    raw=json.dumps(body,separators=(',',':')).encode()
    durable(directory/'request.body',raw)
    started=time.time();reply=None
    result={'id':row['id'],'task_id':row['task_id'],'started_unix':started,
            'request_sha256':hashlib.sha256(raw).hexdigest(),'approved_for_training':False}
    try:
        req=request.Request(base_url.rstrip('/')+'/v1/chat/completions',data=raw,headers={'Content-Type':'application/json'})
        with request.urlopen(req,timeout=600) as response:reply=response.read()
        durable(directory/'response.body',reply)
        payload=json.loads(reply)
        if payload.get('model')!=model:raise ValueError('served model mismatch')
        choice=payload['choices'][0]
        if choice['finish_reason']!='stop':raise ValueError('incomplete or nonterminal teacher response')
        explanation,words=validate_explanation(choice['message'])
        result.update(status='FORMATTED_EXPLANATION_FROZEN',explanation=explanation,words=words,
                      usage=payload.get('usage'),response_sha256=hashlib.sha256(reply).hexdigest(),
                      explanation_semantics_independently_verified=False)
    except Exception as exc:
        result.update(status='REJECTED',error=f'{type(exc).__name__}: {exc}')
    result['elapsed_seconds']=time.time()-started
    durable(directory/'result.json',(json.dumps(result,indent=2)+'\n').encode())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--requests',type=Path,required=True)
    p.add_argument('--recheck',type=Path,required=True)
    p.add_argument('--base-url',default='http://127.0.0.1:8000')
    p.add_argument('--model',default='qwen38-nvfp4')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reuse-formatted-from',type=Path,help='Freeze accepted explanations from an earlier exact-source run; regenerate rejected formats only')
    args=p.parse_args()
    if urlparse(args.base_url).hostname not in {'localhost','127.0.0.1','::1'}:
        raise ValueError('teacher endpoint must be host-local')
    if args.output.exists():raise SystemExit('refusing overwrite')
    raw=(args.requests/'requests.jsonl').read_bytes()
    recheck=json.loads(args.recheck.read_text())
    if recheck['status'] not in {'PASS','REJECTED_TARGETS'} or recheck['request_sha256']!=hashlib.sha256(raw).hexdigest():
        raise ValueError('request corpus not independently rechecked')
    rows=[json.loads(line) for line in raw.splitlines() if line]
    if not rows or len(rows)>128 or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('unexpected or duplicate request count')
    approved={r['id'] for r in recheck['results'] if r['eligible_for_explanation']}
    if {r['id'] for r in rows}!={r['id'] for r in recheck['results']} or len(recheck['results'])!=len(rows):
        raise ValueError('recheck target IDs differ')
    reused=[];reuse_manifest_sha=None
    if args.reuse_formatted_from:
        if __package__:
            from .prepare_opencode_compaction_requests import verify_manifest
        else:
            from prepare_opencode_compaction_requests import verify_manifest
        reuse_manifest_sha=verify_manifest(args.reuse_formatted_from)
        previous=json.loads((args.reuse_formatted_from/'report.json').read_text())
        if previous['model']!=args.model:raise ValueError('reuse teacher model differs')
        if previous['source_requests_sha256']!=hashlib.sha256(raw).hexdigest() or previous['recheck_sha256']!=hashlib.sha256(args.recheck.read_bytes()).hexdigest():
            raise ValueError('reuse source or recheck identity differs')
        if {r['id'] for r in previous['results']}!={r['id'] for r in rows} or len(previous['results'])!=len(rows):
            raise ValueError('reuse transition set differs')
        reused=[r for r in previous['results'] if r['id'] in approved and r['status']=='FORMATTED_EXPLANATION_FROZEN']
        for result in reused:
            directory=args.reuse_formatted_from/result['id']
            if json.loads((directory/'result.json').read_text())!=result or hashlib.sha256((directory/'response.body').read_bytes()).hexdigest()!=result['response_sha256']:
                raise ValueError('reused response identity mismatch')
    with request.urlopen(args.base_url.rstrip('/')+'/v1/models',timeout=5) as response:
        models=response.read()
    if args.model not in {m['id'] for m in json.loads(models)['data']}:raise ValueError('teacher model unavailable')
    args.output.mkdir(parents=True)
    durable(args.output/'models.json',models)
    for result in reused:
        shutil.copytree(args.reuse_formatted_from/result['id'],args.output/result['id'])
    reused_ids={r['id'] for r in reused}
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda row:generate(row,args.output,args.base_url,args.model),
                              [row for row in rows if row['id'] in approved and row['id'] not in reused_ids]))
    results.extend(reused)
    results.extend({'id':row['id'],'task_id':row['task_id'],'status':'REJECTED_INDEPENDENT_EXECUTION',
                    'approved_for_training':False} for row in rows if row['id'] not in approved)
    results.sort(key=lambda row:row['id'])
    report={'schema':'opencode-pro-compact-explanations-v1','source_requests_sha256':hashlib.sha256(raw).hexdigest(),
            'explanation_policy':'posthoc_json_thinking_disabled_v2',
            'reused_format_count':len(reused),'reuse_manifest_sha256':reuse_manifest_sha,
            'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'recheck_sha256':hashlib.sha256(args.recheck.read_bytes()).hexdigest(),'model':args.model,
            'accepted_format':sum(r['status']=='FORMATTED_EXPLANATION_FROZEN' for r in results),
            'rejected':sum(r['status']!='FORMATTED_EXPLANATION_FROZEN' for r in results),'results':results,
            'query_feedback_used':False,'training_approved':False,
            'claim_scope':'post-hoc compact rule/repair explanations; not a verified reconstruction of original reasoning'}
    durable(args.output/'report.json',(json.dumps(report,indent=2)+'\n').encode())
    files=sorted(p for p in args.output.rglob('*') if p.is_file())
    durable(args.output/'SHA256SUMS',''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(args.output)}\n' for p in files).encode())
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))


if __name__=='__main__':main()
