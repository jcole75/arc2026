#!/usr/bin/env python3
"""Prepare six raw, outcome-blinded trace cases for a bounded website review."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modules.opencode_reasoning_candidates import disposable_database

RUNS = Path('/media/jcole75/8T/arc2026-runs')
SEED3 = 'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1'
RECOVERY = 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1'
OUT = RUNS / 'pro_source_batch_20260914_v1'
DOC = ROOT / 'docs/experiments/pro_reviews/20260914_source_batch'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(path):
    evidence = [path.with_name(path.name + suffix) for suffix in ('', '-wal', '-shm')]
    before = {str(p): sha(p) for p in evidence if p.exists()}
    with disposable_database(path) as connection:
        messages = [dict(zip(('id','session_id','time_created','time_updated','data'), row))
                    for row in connection.execute('SELECT id,session_id,time_created,time_updated,data FROM message ORDER BY time_created,id')]
        parts = [dict(zip(('id','message_id','session_id','time_created','time_updated','data'), row))
                 for row in connection.execute('SELECT id,message_id,session_id,time_created,time_updated,data FROM part ORDER BY time_created,id')]
    if {str(p):sha(p) for p in evidence if p.exists()} != before:
        raise ValueError('sealed database changed')
    for row in messages+parts:
        row['data'] = json.loads(row['data'])
    return messages, parts, before


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir()
    DOC.mkdir(parents=True, exist_ok=True)
    seed_root = RUNS / f'{SEED3}_capture_archive/sqlite_all30'
    # Eligibility uses presence of recorded messages, never score or task return.
    pool = []
    for directory in sorted(seed_root.glob('scratch_*')):
        db = directory / '.local/share/opencode/opencode.db'
        if db.exists():
            with disposable_database(db) as connection:
                if connection.execute('SELECT COUNT(*) FROM message').fetchone()[0]:
                    pool.append(directory.name.removeprefix('scratch_'))
    targeted = [(RECOVERY,'58f5dbd5'), (RECOVERY,'269e22fb'),
                (SEED3,'71e489b6'), (SEED3,'cbebaa4b')]
    salt = '20260914-pro-boundary-batch1'
    draw_pool = [task for task in pool if (SEED3,task) not in targeted]
    ordered = sorted(draw_pool, key=lambda task: hashlib.sha256((salt+':'+task).encode()).hexdigest())
    selected = targeted + [(SEED3,task) for task in ordered[:2]]
    manifest = {'schema':'opencode-pro-source-batch-v1','created_unix':time.time(),
        'selection':{'targeted':targeted,'draw_salt':salt,'eligible_message_present_pool':pool,
                     'draw_pool':draw_pool,'draw_order':ordered,'random_cases':ordered[:2],
                     'score_files_read':False},'cases':[],'files':[]}
    for index,(run,task) in enumerate(selected):
        case = chr(ord('A')+index)
        if run == RECOVERY:
            base = RUNS/f'{run}_trace_archive/recovery_scratch'/f'scratch_{task}'
            db = base/'.local/share/opencode/opencode.db'
        else:
            base = RUNS/f'{run}_capture_archive/scratch_all30'/f'scratch_{task}'
            db = seed_root/f'scratch_{task}/.local/share/opencode/opencode.db'
        messages,parts,hashes = snapshot(db)
        payloads = {}
        def compact(value):
            if isinstance(value,str) and len(value)>160:
                digest = hashlib.sha256(value.encode()).hexdigest()
                payloads.setdefault(digest,value)
                return {'verbatim_payload_sha256':digest,'characters':len(value)}
            if isinstance(value,dict):return {k:compact(v) for k,v in value.items()}
            if isinstance(value,list):return [compact(v) for v in value]
            return value
        path = OUT/f'case_{case}_{task}.md'
        body = [f'# Case {case}: {run} / {task}\n',
                'Complete persisted message and part rows, in stored order. Large repeated string payloads are represented by exact SHA references; every unique referenced string is appended verbatim. No host score or result narrative is included.\n',
                '## Messages\n```json\n'+json.dumps(compact(messages),ensure_ascii=False,indent=2)+'\n```\n',
                '## Parts\n```json\n'+json.dumps(compact(parts),ensure_ascii=False,indent=2)+'\n```\n']
        for digest,value in payloads.items():
            body.append(f'## Verbatim payload {digest} ({len(value)} characters)\n\n{value}\n\nEND PAYLOAD {digest}\n')
        path.write_text('\n'.join(body))
        manifest['cases'].append({'case':case,'run_id':run,'task_id':task,'database_hashes':hashes,
            'message_count':len(messages),'part_count':len(parts),'unique_long_payloads':len(payloads),
            'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size,
            'gaps':['HTTP chunk arrival boundaries and standalone helper requests are not reconstructed in this packet; persisted DB tool results include returned helper text where available.','This is complete persisted DB content, not proof every upstream streamed byte was persisted.']})
    # Actual captured first-request system/tools, with all original inference settings.
    first = sorted((RUNS/f'{SEED3}_capture_archive/http_capture').glob('*/request.body'))[0]
    raw = json.loads(first.read_text())
    common = {k:v for k,v in raw.items() if k!='messages'}
    common['messages']=[m for m in raw['messages'] if m.get('role')=='system']
    (OUT/'actual_system_and_tools.json').write_text(json.dumps(common,ensure_ascii=False,indent=2)+'\n')
    manifest['actual_system_source']={'path':str(first),'sha256':sha(first),
        'scope':'First seed3 challenge request. Do not assume every stage or recovery request has identical tools or system; DB user prompts are supplied per case.'}
    for label,run in [('seed3_reference',SEED3),('recovery_reference',RECOVERY)]:
        bundle=RUNS/f'{run}_prepared/bundle'
        names=['scripts/eval_opencode_precommit_reconcile_arc2.py',
               'src/modules/opencode_arc_runner.py',
               'scripts/run_opencode_fixed_run_budget.py']
        body=[]
        for name in names:
            path=bundle/name
            body.append(f'\n# {name} sha256={sha(path)}\n\n'+path.read_text())
        (OUT/f'{label}_implementation.txt').write_text('\n'.join(body))
    for path in sorted(OUT.iterdir()):
        manifest['files'].append({'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)})
    (DOC/'packet_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'directory':str(OUT),'cases':[(c['case'],c['task_id'],c['bytes']) for c in manifest['cases']],
                     'files':len(manifest['files']),'total_bytes':sum(f['bytes'] for f in manifest['files'])}))


if __name__=='__main__':
    main()
