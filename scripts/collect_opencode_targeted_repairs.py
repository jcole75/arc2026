#!/usr/bin/env python3
"""Collect bounded teacher repairs of genuine failed programs, demonstrations only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib import request
from urllib.parse import urlparse

from opencode_compact_policy import SYSTEM
from prepare_opencode_compaction_requests import verify_manifest,make_request,canonical
from run_opencode_compact_policy import parse_response


def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def sha(raw):return hashlib.sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['seeds','runtime-bundle','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--base-url',default='http://127.0.0.1:8000')
    args=p.parse_args()
    if urlparse(args.base_url).hostname not in {'localhost','127.0.0.1','::1'}:raise ValueError('teacher endpoint must be host-local')
    if args.output.exists():raise ValueError('refusing overwrite')
    seed_manifest=verify_manifest(args.seeds)
    runtime_manifest=verify_manifest(args.runtime_bundle,allow_python_cache=True)
    rows=[json.loads(line) for line in (args.seeds/'seeds.jsonl').read_text().splitlines()]
    if not 1<=len(rows)<=16 or len({r['id'] for r in rows})!=len(rows):raise ValueError('unexpected seed count')
    sys.path[:0]=[str(args.runtime_bundle),str(args.runtime_bundle/'scripts')]
    import eval_opencode_precommit_reconcile_arc2 as protocol
    from build_opencode_state_action_journal import parse_training_vector
    from src.modules import opencode_arc_runner as harness
    args.output.mkdir(parents=True)
    deadline=time.monotonic()+1800

    def verify(root,source,demonstrations):
        root.mkdir()
        harness.seed_task_code_workspace({'train':demonstrations,'test':[]},root,
            base_url='http://127.0.0.1:1',model_id='none',include_test_inputs=False)
        (root/'solver.py').write_text(source)
        (root/'tests.py').write_text(protocol.DETAILED_TRAIN_ONLY_TESTS.replace('__ARC_ROOT__',str(args.runtime_bundle)))
        result=protocol._run_solver_command(root,['/usr/bin/python3','tests.py'],bwrap_bin='/usr/bin/bwrap',
            sandbox=True,sandbox_network_mode='isolated',timeout_s=15)
        vector=parse_training_vector(result.stdout,result.stderr,returncode=result.returncode,pair_count=len(demonstrations))
        (root/'solver.py').write_text(source)
        (root/'atomic_training_score.py').write_text(protocol.ATOMIC_TRAINING_SCORE_SCRIPT)
        strict=protocol._run_solver_command(root,['/usr/bin/python3','atomic_training_score.py'],bwrap_bin='/usr/bin/bwrap',
            sandbox=True,sandbox_network_mode='isolated',timeout_s=15)
        encoded=[line.split('=',1)[1] for line in strict.stdout.splitlines() if line.startswith('ATOMIC_COMMIT_RESULT=')]
        if strict.returncode or len(encoded)!=1:raise ValueError('independent verifier did not return unambiguous result')
        report=json.loads(encoded[0])
        if report['training_only'] is not True or report['test_inputs_executed'] is not False:raise ValueError('verifier scope mismatch')
        save(root/'verification.json',{'vector':vector,'strict':report})
        return vector,report

    def solve(row):
        root=args.output/row['id'];root.mkdir()
        source=row['previous_program'];demonstrations=row['demonstrations']
        if sha(source.encode())!=row['failed_source_sha256']:raise ValueError('failed program identity mismatch')
        feedback,strict=verify(root/'seed_recheck',source,demonstrations)
        if feedback['passed'] or feedback['pair_passes']!=row['training_feedback']['pair_passes']:
            raise ValueError('seed no longer reproduces recorded failure')
        for step in range(3):
            remaining=deadline-time.monotonic()
            if remaining<=1:break
            directory=root/f'step-{step}';directory.mkdir()
            body={'model':'qwen38-nvfp4','messages':[{'role':'system','content':SYSTEM},
                  {'role':'user','content':json.dumps({'demonstrations':demonstrations,'previous_program':source,'training_feedback':feedback})}],
                  'max_tokens':32768,'temperature':0.7,'top_p':0.95,'top_k':20,
                  'seed':20260904,'chat_template_kwargs':{'enable_thinking':True},'reasoning_effort':'xhigh',
                  'response_format':{'type':'json_object'},'stream':False}
            raw=json.dumps(body).encode();(directory/'request.body').write_bytes(raw)
            try:
                req=request.Request(args.base_url.rstrip('/')+'/v1/chat/completions',data=raw,headers={'Content-Type':'application/json'})
                with request.urlopen(req,timeout=min(600,remaining)) as response:reply=response.read()
                (directory/'response.body').write_bytes(reply)
                payload=json.loads(reply)
                if payload.get('model')!='qwen38-nvfp4':raise ValueError('teacher model changed')
                proposed,explanation=parse_response(payload)
                (directory/'program.py').write_text(proposed)
                after,strict=verify(directory/'execution',proposed,demonstrations)
                if after['passed'] and strict['full_pass'] and not strict['input_mutations'] and not strict['errors']:
                    target={'id':canonical({'seed':row['id'],'step':step,'after':sha(proposed.encode())}),
                        'task_id':row['task_id'],'messages':make_request({'train':demonstrations},source,proposed,feedback,after),
                        'verified_target_program':proposed,'provenance':{'before_sha256':sha(source.encode()),
                            'after_sha256':sha(proposed.encode()),'after_training_verifier':after,
                            'request_body_sha256':sha(raw),'response_body_sha256':sha(reply),
                            'seed_id':row['id'],'collection_kind':'targeted_repair_json'},
                        'approved_for_training':False}
                    save(directory/'verified_repair.json',target)
                    return target
                source=proposed;feedback=after
            except Exception as exc:
                save(directory/'error.json',{'error':f'{type(exc).__name__}: {exc}'})
        return None

    def guarded(row):
        try:return solve(row)
        except Exception as exc:
            save(args.output/(row['id']+'.error.json'),{'error':f'{type(exc).__name__}: {exc}'})
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(guarded,rows))
    targets=[r for r in results if r is not None]
    requests=args.output/'requests';requests.mkdir()
    (requests/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in targets))
    summary={'status':'PREPARED_NOT_TRAINING_APPROVED','rows':len(targets),'seed_count':len(rows),
             'seed_manifest_sha256':seed_manifest,'runtime_manifest_sha256':runtime_manifest,
             'query_inputs_present':False,'query_labels_read':False,'training_approved':False}
    save(requests/'manifest.json',summary)
    (requests/'SHA256SUMS').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in sorted(requests.iterdir()) if p.is_file()))
    save(args.output/'COLLECTION_COMPLETE.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':main()
