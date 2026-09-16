#!/usr/bin/env python3
"""Seal the terminal DSL-index mechanism pilot from host-only and GH200 evidence."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path('/home/jcole75/arc2026')
RID='opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_six_20260914_v1'
LOCAL=ROOT/'eval_out'/RID
REMOTE='/lambda/nfs/east-3/arc2026-drm/runs/'+RID
KEY='/home/jcole75/.ssh/tpu_key'; HOST='ubuntu@192.222.56.189'
IDS=('38007db0','446ef5d2','cbebaa4b','80a900e0','7b0280bc','58f5dbd5')
INDEX_SHA='4550598bd1427de924081421b786ef30a57db7c5c891bec448f53ba5b18ee74b'


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def remote_python(code):
 r=subprocess.run(['ssh','-i',KEY,'-o','BatchMode=yes','-o','ConnectTimeout=8',HOST,'python3','-'],input=code,text=True,capture_output=True,timeout=180)
 if r.returncode: raise RuntimeError(r.stderr)
 return json.loads(r.stdout)


def main():
 if not (LOCAL/'TERMINAL').exists(): raise SystemExit('Run is not terminal locally')
 budget=read(LOCAL/'BUDGET_RESULT.json'); score=read(LOCAL/'HOST_SCORE.json')
 records=read(LOCAL/'text/pilot/records.json')
 if budget.get('status') not in ('budget_censored','natural_complete'):
  raise ValueError('Unexpected terminal budget status')
 if score.get('submission_sha256') != records.get('metadata',{}).get('last_checkpoint_submission_sha256'):
  raise ValueError('Host score is not bound to final records')
 rows=[r for r in score['task_rows'] if r['task_id'] in IDS]
 if len(rows)!=6: raise ValueError('Host score lacks pilot rows')
 code=f'''import pathlib,json,re,subprocess,hashlib
root=pathlib.Path({REMOTE!r})
index_heading="Generic ARC-DSL primitive index"
requests=[]
for d in sorted((root/"text/http_capture").glob("*")):
 p=d/"forwarded_request.body"
 if not p.exists(): p=d/"request.body"
 if not p.exists(): continue
 try: body=json.loads(p.read_text())
 except Exception: continue
 messages=body.get("messages") or []
 meta=json.loads((d/"request.json").read_text()) if (d/"request.json").exists() else {{}}
 headers={{str(k).lower():v for k,v in meta.get("headers",[])}}
 requests.append({{"name":d.name,"complete":(d/"result.json").exists(),
  "session_id":headers.get("x-session-id"),"index_exposed":index_heading in json.dumps(messages),
  "body_sha256":hashlib.sha256(p.read_bytes()).hexdigest()}})
tasks=[]
for task in {IDS!r}:
 d=root/"text/pilot/scratch"/("scratch_"+task)
 tool_events=[]
 session_ids=[]
 for line in (d/".sandbox/solver.events.jsonl").read_text().splitlines() if (d/".sandbox/solver.events.jsonl").exists() else []:
  try: event=json.loads(line)
  except: continue
  if event.get("sessionID") and event["sessionID"] not in session_ids: session_ids.append(event["sessionID"])
  if event.get("type")=="tool_use": tool_events.append(event.get("part",{{}}))
 inputs=[json.dumps(e.get("state",{{}}).get("input"),sort_keys=True) for e in tool_events]
 quick=sum("arc_dsl_quickstart.md" in value for value in inputs)
 dsl_tool=sum(bool(re.search(r"(?:import dsl|arc_dsl_bridge|dsl\\.)",value)) for value in inputs)
 source=(d/"solver.py").read_text() if (d/"solver.py").exists() else ""
 verified=subprocess.run(["python3","tests.py"],cwd=d,capture_output=True,text=True,timeout=30)
 root_requests=[r for r in requests if r["session_id"] in session_ids]
 first_complete=next((r for r in root_requests if r["complete"]),None)
 tasks.append({{"task_id":task,"session_ids":session_ids,"root_request_count":len(root_requests),
  "first_completed_request_has_index":first_complete["index_exposed"] if first_complete else None,
  "tool_calls":len(tool_events),"quickstart_read_calls":quick,
  "dsl_in_tool_arguments":dsl_tool,"saved_source_uses_dsl":bool(re.search(r"(?:^|\\n)(?:import dsl|from arc_dsl_bridge)",source)),
  "solver_sha256":hashlib.sha256(source.encode()).hexdigest(),"training_verifier_exit":verified.returncode,
  "training_verifier_output":verified.stdout[-1000:]+verified.stderr[-1000:]}})
print(json.dumps({{"requests":requests,"tasks":tasks}}))
'''
 audit=remote_python(code)
 if not audit['requests'] or not all(t['first_completed_request_has_index'] is True for t in audit['tasks']):
  raise ValueError('Index absent from a task root session first completed request')
 pre=budget.get('pre_stop_snapshot',{}).get('files',{});post=budget.get('post_stop_snapshot',{}).get('files',{})
 stable=all(pre.get(n,{}).get('sha256') and pre[n]['sha256']==post.get(n,{}).get('sha256') for n in ('records.json','submission.json'))
 result={'schema':'opencode-dsl-index-six-terminal-v1','run_id':RID,
  'sealed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'status':budget['status'],'charged_seconds':budget.get('actual_elapsed_seconds'),
  'task_count':6,'query_count':sum(r['query_count'] for r in rows),
  'returned_tasks':sum(r['complete'] for r in rows),'top1_hits':sum(r['top1_hits'] for r in rows),
  'top2_hits':sum(r['top2_hits'] for r in rows),
  'fully_solved_tasks':sum(r['complete'] and r['top2_hits']==r['query_count'] for r in rows),
  'task_rows':rows,'final_output_hashes_stable_across_stop':stable,
  'index_sha256':INDEX_SHA,'request_count':len(audit['requests']),
  'completed_request_count':sum(r['complete'] for r in audit['requests']),
  'requests_with_index':sum(r['index_exposed'] for r in audit['requests']),
  'task_first_completed_requests_with_index':sum(t['first_completed_request_has_index'] is True for t in audit['tasks']),
  'tasks_reading_quickstart':sum(t['quickstart_read_calls']>0 for t in audit['tasks']),
  'tasks_using_dsl_in_tool_arguments':sum(t['dsl_in_tool_arguments']>0 for t in audit['tasks']),
  'tasks_saving_dsl_source':sum(t['saved_source_uses_dsl'] for t in audit['tasks']),
  'tasks_training_verified_at_terminal':sum(t['training_verifier_exit']==0 for t in audit['tasks']),
  'mechanism_tasks':audit['tasks'],'host_score_sha256':sha(LOCAL/'HOST_SCORE.json'),
  'budget_result_sha256':sha(LOCAL/'BUDGET_RESULT.json'),
  'scope_note':'Six-task exposed mechanism pilot at at most six-way concurrency; not a full30 score comparison.'}
 out=ROOT/'docs/experiments/opencode_dsl_index_six_terminal_20260914.json'
 out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2,sort_keys=True))

if __name__=='__main__': main()
