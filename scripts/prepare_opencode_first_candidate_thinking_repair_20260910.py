import json,hashlib,shutil,sys,importlib,subprocess
from pathlib import Path
sys.dont_write_bytecode=True
old='opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910_validationfix2'
new='opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910'
base=Path('/media/jcole75/8T/arc2026-runs');src=base/(old+'_prepared')/'bundle';out=base/(new+'_prepared');b=out/'bundle';assert not out.exists();shutil.copytree(src,b,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
remote='/lambda/nfs/east-3/arc2026-drm/runs/';pred=remote+'opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_seed09_random15_20260910_validationfix2';prev=json.loads((src/'PLAN.json').read_text())['predecessor']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
canon=lambda j:hashlib.sha256(json.dumps(j,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def repl(x):
 if isinstance(x,str):
  if x==prev or x==prev+'/TERMINAL':return pred+('/TERMINAL' if x.endswith('/TERMINAL') else '')
  return x.replace(old,new).replace('arc-rlm27-nowrite6-nonthinking-resume-halfbudget-fix2-20260910','arc-rlm27-first-candidate-thinking-repair-20260910')
 if isinstance(x,list):return [repl(i) for i in x]
 if isinstance(x,dict):return {k:repl(v) for k,v in x.items()}
 return x
for n in ('PLAN.json','SERVER_COMMAND.json','COMMANDS.json','BUDGET_POLICY.json'):
 p=b/n;p.write_text(json.dumps(repl(json.loads(p.read_text())),sort_keys=True,indent=2)+'\n')
p=b/'scripts/eval_opencode_precommit_reconcile_arc2.py';s=p.read_text()
def patch(a,z):
 global s
 assert s.count(a)==1,(a[:80],s.count(a));s=s.replace(a,z)
patch('    source_snapshot_sink: Callable[[bytes, dict[str, Any]], None] | None = None,\n) -> dict[str, Any]:', '    source_snapshot_sink: Callable[[bytes, dict[str, Any]], None] | None = None,\n    stop_after_first_nonstub: bool = False,\n) -> dict[str, Any]:')
patch('    training_snapshot_journal: list[dict[str, Any]] = []\n','    first_candidate_source: bytes | None = None\n    training_snapshot_journal: list[dict[str, Any]] = []\n')
patch('        source_snapshot_journal.append(event)\n        if native_mutation_auto_verify:', '''        source_snapshot_journal.append(event)
        if stop_after_first_nonstub:
            nonlocal first_candidate_source
            if not _is_nonstub_solver_source(solver_source.decode('utf-8', 'replace')):
                return False
            first_candidate_source = bytes(solver_source)
            validate_training_snapshot(solver_source)
            return True
        if native_mutation_auto_verify:''')
patch('if stop_on_training_pass or max_unmodified_solver_steps > 0 or native_mutation_auto_verify or source_snapshot_sink is not None','if stop_after_first_nonstub or stop_on_training_pass or max_unmodified_solver_steps > 0 or native_mutation_auto_verify or source_snapshot_sink is not None')
patch('                if source_snapshot_sink is not None\n                else validate_native_mutation','                if source_snapshot_sink is not None or stop_after_first_nonstub\n                else validate_native_mutation')
patch('        if native_mutation_stopped:\n', '        if stop_after_first_nonstub and first_candidate_source is not None:\n            break\n\n        if native_mutation_stopped:\n')
patch('    discovered_session = current_session\n', '''    if first_candidate_source is not None:
        (scratch_dir / 'solver.py').write_bytes(first_candidate_source)
    discovered_session = current_session
''')
patch('            "training_snapshot_journal": training_snapshot_journal,','''            "first_candidate_stop": {
                "enabled": stop_after_first_nonstub,
                "captured": first_candidate_source is not None,
                "source_sha256": hashlib.sha256(first_candidate_source).hexdigest() if first_candidate_source is not None else None,
                "training_passed": bool(verified_solver_escrow),
            },
            "training_snapshot_journal": training_snapshot_journal,''')
patch('                max_unmodified_solver_steps_override=0,\n            )\n        no_write_rescue_stage["thinking_override"]', '                max_unmodified_solver_steps_override=0,\n                stop_after_first_nonstub=bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n            )\n        no_write_rescue_stage["thinking_override"]')
patch('        stages.append(no_write_rescue_stage)\n        rescued_source', '''        stages.append(no_write_rescue_stage)
        first_candidate = no_write_rescue_stage['model_result'].get('first_candidate_stop', {})
        if first_candidate.get('captured') and not first_candidate.get('training_passed'):
            repair_session = no_write_rescue_stage.get('session_id')
            if not repair_session:
                raise RuntimeError('first-candidate repair requires the original session')
            solver_done_path.unlink(missing_ok=True)
            repair_config_sha = _file_sha256_if_exists(scratch_dir / 'opencode.json')
            thinking_repair = run_stage(
                scratch_dir, name='first_candidate_thinking_repair',
                prompt='Your candidate is saved in solver.py. The host training-only verifier did not pass. Run the unchanged tests.py, inspect the training feedback, and repair or replace the transformation. Continue until the general solver passes the training examples.',
                session_id=repair_session, stop_path=solver_done_path, args=args,
                timeout_s=float('inf'), host_fixture=host_fixture,
                stop_on_training_pass=True, variant='xhigh',
                max_agent_steps_override=0, max_unmodified_solver_steps_override=0,
            )
            thinking_repair['pre_repair_config_sha256'] = repair_config_sha
            thinking_repair['thinking_override_restoration'] = dict(no_write_rescue_thinking_receipt)
            thinking_repair['candidate_source_sha256'] = first_candidate['source_sha256']
            stages.append(thinking_repair)
        rescued_source''')
patch('        raw_replays += 1\n        if stop_on_training_pass', """        raw_replays += 1
        if stop_after_first_nonstub and (scratch_dir / 'solver.py').is_file():
            replay_source = (scratch_dir / 'solver.py').read_bytes()
            if observe_source_snapshot(replay_source):
                model_result = {**model_result, 'stop_reason': 'literal_replay_first_candidate'}
                break
        if stop_on_training_pass""")
p.write_text(s);compile(s,str(p),'exec')
p=b/'PLAN.json';plan=json.loads(p.read_text());plan.update(first_candidate_thinking_repair=True,no_write_rescue_disable_thinking_scope='candidate delivery only; exact config restored before same-session training-based thinking repair',treatment='initial reasoning, nonthinking first candidate, thinking repair',source_run_id=old);plan['source_snapshot']['files']['scripts/eval_opencode_precommit_reconcile_arc2.py']=sha(b/'scripts/eval_opencode_precommit_reconcile_arc2.py');plan['source_snapshot']['sha256']=canon(plan['source_snapshot']['files']);plan['source_snapshot_sha256']=plan['source_snapshot']['sha256'];p.write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
sys.path[:0]=[str(b/'scripts'),str(b)];pair=importlib.import_module('run_rlm_vision_pair');pair.validate_public_inputs(plan,b);pair.validate_early_source_capture(plan);argv=pair.generation_command(plan,plan['arms'][0],Path(plan['remote_output'])/'text',b);fb=importlib.import_module('run_nvarc_opencode_fallback');sys.argv=argv[2:];args=fb.parse_args();assert fb._bounded_worker_args(args,'http://127.0.0.1:8043').no_write_rescue_disable_thinking
assert sha(b/'challenges.json')==sha(src/'challenges.json')
(b/'SHA256SUMS').write_text('\n'.join(f'{sha(p)}  {p.relative_to(b)}' for p in sorted(b.rglob('*')) if p.is_file() and p.name!='SHA256SUMS')+'\n');subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=b,check=True)
(out/'PREPARATION_RECEIPT.json').write_text(json.dumps({'run_id':new,'status':'prepared_requires_behavior_test','plan_sha256':sha(b/'PLAN.json'),'bundle_manifest_sha256':sha(b/'SHA256SUMS'),'input_parser_worker_validated':True,'actual_argv':argv,'query_labels_deployed':False},indent=2)+'\n');print(new)
