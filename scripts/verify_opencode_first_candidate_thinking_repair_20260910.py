import sys,json,tempfile,importlib.util,hashlib
from pathlib import Path
from types import SimpleNamespace
b=Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910_prepared/bundle')
sys.dont_write_bytecode=True;sys.path[:0]=[str(b),str(b/'scripts')]
spec=importlib.util.spec_from_file_location('first_eval',b/'scripts/eval_opencode_precommit_reconcile_arc2.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
stub=b'def transform(grid):\n    raise NotImplementedError\n';partial=b'def transform(grid):\n    return [[0]]\n';passing=b'def transform(grid):\n    return [[1]]\n'
checks=[]
for candidate in (partial,passing):
 with tempfile.TemporaryDirectory() as td:
  p=Path(td)/'workspace';p.mkdir();config={'agent':{'build':{'options':{'chat_template_kwargs':{'enable_thinking':True}}}}}
  for n,s in {'README.md':'training only','opencode.json':json.dumps(config),'tests.py':'immutable verifier','arc_data.json':json.dumps({'train':[{'input':[[0]],'output':[[1]]}]}),'solver.py':stub.decode()}.items():(p/n).write_text(s)
  fixture=e.create_host_fixture(p);original=(p/'opencode.json').read_bytes();calls=[]
  def verify(path,*a,**kw):
   passed=(path/'solver.py').read_bytes()==passing
   return SimpleNamespace(returncode=0 if passed else 1,stdout='TRAINING_ONLY_VERIFICATION=true' if passed else 'failed',stderr='')
  def fake(path,**kw):
   calls.append(kw);assert kw['session_id']=='synthetic-session';assert kw['max_steps'] is None or kw['max_steps']==0
   assert kw['stop_validator'](stub) is False
   assert kw['stop_validator'](candidate) is True
   (p/'solver.py').write_bytes(b'# simulated write after callback\n')
   d=p/'.sandbox';d.mkdir(exist_ok=True);ev=d/'fake.events.jsonl';ev.write_text('{}\n');err=d/'fake.stderr.log';err.write_text('')
   return {'event_log':str(ev),'stderr_log':str(err),'usage':{'steps':1},'stop_reason':'validated_watch'},'',[]
  e._run_solver_command=verify;e.harness.run_opencode_agent=fake
  args=SimpleNamespace(stage_timeout=float('inf'),atomic_commit_tool=False,raw_tool_recovery_rounds=0,max_agent_steps=0,max_unmodified_solver_steps=0,base_url='http://localhost:1',model_id='test',opencode_bin='/nonexistent',opencode_sandbox=False,sandbox_network_mode='isolated',bwrap_bin='/usr/bin/bwrap',opencode_variant='xhigh',context_compaction_threshold_chars=0,context_compaction_tail_chars=0)
  with e.stage_no_write_rescue_thinking_override(p,True):
   assert json.loads((p/'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking'] is False
   result=e.run_stage(p,name='no_write_rescue',prompt='synthetic',session_id='synthetic-session',stop_path=None,args=args,host_fixture=fixture,stop_on_training_pass=True,stop_after_first_nonstub=True)
  assert (p/'opencode.json').read_bytes()==original;assert (p/'solver.py').read_bytes()==candidate;assert len(calls)==1
  receipt=result['model_result']['first_candidate_stop'];assert receipt['captured'] and receipt['training_passed']==(candidate==passing)
  assert receipt['source_sha256']==hashlib.sha256(candidate).hexdigest();checks.append(receipt)
print(json.dumps({'status':'PASS','synthetic_only':True,'checks':['stub does not stop','first nonstub stops even if training fails','captured source restored after concurrent write','one native segment only','same session retained','config restored exactly','training pass distinguished'],'cases':checks}))
# Execute the production rescue/repair branch with synthetic native stages.
import ast
source=(b/'scripts/eval_opencode_precommit_reconcile_arc2.py').read_text()
node=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.If) and ast.unparse(n.test).startswith('no_write_rescue_timeout > 0'))
for passed in (False,True):
 with tempfile.TemporaryDirectory() as td:
  p=Path(td);(p/'solver.py').write_bytes(stub);(p/'opencode.json').write_text(json.dumps({'agent':{'build':{'options':{'chat_template_kwargs':{'enable_thinking':True}}}}}));original=(p/'opencode.json').read_bytes();calls=[]
  def stage(path,**kw):
   thinking=json.loads((path/'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking'];calls.append((kw['name'],thinking));assert kw['session_id']=='same-session'
   if kw['name']=='no_write_rescue':
    assert thinking is False and kw['stop_after_first_nonstub'];(path/'solver.py').write_bytes(partial)
    return {'session_id':'same-session','model_result':{'first_candidate_stop':{'captured':True,'training_passed':passed,'source_sha256':hashlib.sha256(partial).hexdigest()}}}
   assert thinking is True and (path/'opencode.json').read_bytes()==original
   assert kw['max_agent_steps_override']==0 and kw['max_unmodified_solver_steps_override']==0 and kw['timeout_s']==float('inf')
   assert kw['stop_on_training_pass'] is True;assert 'training' in kw['prompt'];return {'session_id':'same-session'}
  ns=dict(vars(e));ns.update(scratch_dir=p,no_write_rescue_timeout=float('inf'),solver_done_path=p/'solver_done.json',solver_stage={'session_id':'same-session'},atomic_commit_tool=False,args=SimpleNamespace(no_write_rescue_disable_thinking=True,stop_on_training_pass=True,no_write_rescue_max_steps=0),stages=[],host_fixture={},run_stage=stage)
  exec(compile(ast.Module(body=[node],type_ignores=[]),'production-rescue-branch','exec'),ns)
  assert calls==[('no_write_rescue',False)]+([] if passed else [('first_candidate_thinking_repair',True)])
print(json.dumps({'production_branch':'PASS','checks':['same-session thinking repair follows failed candidate only','restored config precedes repair','full uncapped repair allowance','training-only prompt']}))
with tempfile.TemporaryDirectory() as td:
 p=Path(td);(p/'.sandbox').mkdir()
 for n,s in {'README.md':'train only','tests.py':'immutable','arc_data.json':'{"train":[]}','opencode.json':'{}','solver.py':stub.decode()}.items():(p/n).write_text(s)
 fixture=e.create_host_fixture(p)
 def literal_agent(path,**kw):
  ev=p/'.sandbox/events';ev.write_text('{}\n');err=p/'.sandbox/stderr';err.write_text('')
  return {'event_log':str(ev),'stderr_log':str(err),'usage':{'steps':1},'stop_reason':None},'literal',[]
 def replay(path,*a,**kw):
  (path/'solver.py').write_bytes(partial);return [],'training-only feedback'
 e.harness.run_opencode_agent=literal_agent;e.parse_literal_tool_calls=lambda c:[{}];e.replay_literal_tool_calls=replay;e._run_solver_command=lambda *a,**kw:SimpleNamespace(returncode=1,stdout='failed',stderr='')
 args=SimpleNamespace(stage_timeout=float('inf'),atomic_commit_tool=False,raw_tool_recovery_rounds=4,max_agent_steps=0,max_unmodified_solver_steps=0,base_url='http://localhost:1',model_id='test',opencode_bin='/nonexistent',opencode_sandbox=False,sandbox_network_mode='isolated',bwrap_bin='/usr/bin/bwrap',opencode_variant='xhigh',context_compaction_threshold_chars=0,context_compaction_tail_chars=0)
 result=e.run_stage(p,name='rescue',prompt='synthetic',session_id='same',stop_path=None,args=args,host_fixture=fixture,stop_on_training_pass=True,stop_after_first_nonstub=True)
 assert result['model_result']['first_candidate_stop']['captured'];assert result['model_result']['segments']==1;assert result['model_result']['stop_reason']=='literal_replay_first_candidate';assert (p/'solver.py').read_bytes()==partial
print(json.dumps({'literal_replay_first_candidate':'PASS'}))
