#!/usr/bin/env python3
"""Record automatic skill-catalog omission without passing the schema-only gate."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from verify_opencode_c15_tool_visibility_payload_20260914 import (
    CONTROL,TREATMENT,HOST,REMOTE,
)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/experiments/opencode_tool_pruning_payload_confounds_20260914.json'
CODE=r'''import hashlib,json,pathlib,sys
canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
rows=[]
seen=set()
for p in sorted(pathlib.Path(sys.argv[1]).glob('*/request.body'))[:128]:
 p=p.with_name('forwarded_request.body') if p.with_name('forwarded_request.body').exists() else p
 b=json.loads(p.read_text()); messages=b.get('messages',[])
 if not b.get('tools') or any(m.get('role') not in ('system','user') for m in messages):continue
 users=[m for m in messages if m.get('role')=='user']
 if len(users)!=1:continue
 key=hashlib.sha256(canonical(users[0])).hexdigest()
 if key in seen:continue
 seen.add(key)
 no_tools={k:v for k,v in b.items() if k!='tools'}
 original_hash=hashlib.sha256(canonical(no_tools)).hexdigest()
 systems=[m for m in messages if m.get('role')=='system']
 if len(systems)!=1 or not isinstance(systems[0].get('content'),str):continue
 system=systems[0]['content']; marker='\nSkills provide specialized instructions and workflows for specific tasks.'
 suffix=system[system.index(marker):] if marker in system else ''
 normalized=json.loads(json.dumps(no_tools))
 if suffix:
  for m in normalized['messages']:
   if m.get('role')=='system':m['content']=system[:-len(suffix)]
 rows.append({'path':str(p),'request_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
  'user_sha256':key,'without_tools_sha256':original_hash,
  'without_tools_and_catalog_sha256':hashlib.sha256(canonical(normalized)).hexdigest(),
  'system_sha256':hashlib.sha256(system.encode()).hexdigest(),
  'system_characters':len(system),'removed_suffix':suffix,
  'tool_names':[t['function']['name'] for t in b['tools']],
  'tool_hashes':{t['function']['name']:hashlib.sha256(canonical(t)).hexdigest() for t in b['tools']}})
print(json.dumps(rows))
'''


def main():
    runs={}
    for run in (CONTROL,TREATMENT):
        command=shlex.join(['python3','-c',CODE,f'{REMOTE}/{run}/text/http_capture'])
        runs[run]=json.loads(subprocess.check_output(['ssh',HOST,command],text=True,timeout=30))
    a={r['user_sha256']:r for r in runs[CONTROL]}
    b={r['user_sha256']:r for r in runs[TREATMENT]}
    shared=sorted(a.keys()&b.keys())
    if not shared:raise ValueError('no matched tasks yet')
    pairs=[(a[k],b[k]) for k in shared]
    for left,right in pairs:
        if left['without_tools_and_catalog_sha256']!=right['without_tools_and_catalog_sha256']:
            raise ValueError('other payload change beyond tools and exact trailing catalog')
        if (not left['removed_suffix'] or right['removed_suffix']
                or '<name>customize-opencode</name>' not in left['removed_suffix']
                or not left['removed_suffix'].rstrip().endswith('</available_skills>')):
            raise ValueError('unexpected system omission')
        if set(left['tool_names'])-set(right['tool_names'])!={'grep','skill','todowrite'}:
            raise ValueError('unexpected tool removal')
        if any(left['tool_hashes'].get(t)!=h for t,h in right['tool_hashes'].items()):
            raise ValueError('retained schema changed')
    suffixes={x['removed_suffix'] for x,y in pairs}
    if len(suffixes)!=1:raise ValueError('catalog varies between matched tasks')
    suffix=suffixes.pop()
    result={'schema':'opencode-tool-pruning-payload-confounds-v1',
        'original_schema_only_gate_passed':False,
        'observed_intervention':'remove grep/skill/todowrite schemas and automatic built-in skill catalog',
        'status':'combined_intervention_verified_not_isolated_schema_pruning',
        'control_run_id':CONTROL,'treatment_run_id':TREATMENT,
        'matched_initial_tasks':len(pairs),'captured_request_prefix_limit':128,
        'catalog_removed_characters':len(suffix),'catalog_removed_sha256':hashlib.sha256(suffix.encode()).hexdigest(),
        'catalog_removed_text':suffix,'pairs':[{'control':l,'treatment':r} for l,r in pairs],
        'decision':'Finish frozen pair unchanged. Report combined effect. Do not pass the original tool-schema-only promotion gate or change prompts midway.'}
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('pairs','catalog_removed_text')}))


if __name__=='__main__':main()
