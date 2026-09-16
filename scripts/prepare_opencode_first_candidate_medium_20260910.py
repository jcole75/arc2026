import json,hashlib,shutil,sys,importlib,subprocess
from pathlib import Path
sys.dont_write_bytecode=True
old='opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910'
r='opencode_rlm27_first_candidate_medium_halfbudget_random15_20260910';pre='opencode_rlm27_rescue_mutation_watchdog_halfbudget_seed09_random15_20260910'
base=Path('/media/jcole75/8T/arc2026-runs');src=base/(old+'_prepared/bundle');out=base/(r+'_prepared');b=out/'bundle';assert not out.exists();shutil.copytree(src,b,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan0=json.loads((src/'PLAN.json').read_text());oldpre=plan0['predecessor'];newpre='/lambda/nfs/east-3/arc2026-drm/runs/'+pre
oldcontainer=plan0['container'];newcontainer='arc-rlm27-first-candidate-medium-20260910'
def fix(x):
 if isinstance(x,str):return x.replace(oldpre,newpre).replace(old,r).replace(oldcontainer,newcontainer)
 if isinstance(x,list):return [fix(v) for v in x]
 if isinstance(x,dict):return {k:fix(v) for k,v in x.items()}
 return x
for n in ['PLAN.json','COMMANDS.json','SERVER_COMMAND.json','BUDGET_POLICY.json']:
 p=b/n;p.write_text(json.dumps(fix(json.loads(p.read_text())),indent=2,sort_keys=True)+'\n')
p=b/'scripts/opencode_matched_eval_policy.py';s=p.read_text();assert s.count('"xhigh"')==3;s=s.replace('"xhigh"','"medium"');p.write_text(s)
p=b/'scripts/eval_opencode_precommit_reconcile_arc2.py';s=p.read_text();oldrepair="stop_on_training_pass=True, variant='xhigh',";assert s.count(oldrepair)==1;s=s.replace(oldrepair,"stop_on_training_pass=True, variant='medium',")
marker="    host_fixture = create_agent_stage_host_fixture(scratch_dir, args)\n    if rlm_vision:"
patch="""    # Frozen medium-effort treatment: keep the full context/output allowance.
    config_path = scratch_dir / 'opencode.json'
    medium_config = json.loads(config_path.read_text())
    provider_id, selected_model = medium_config['model'].split('/', 1)
    root_model = medium_config['provider'][provider_id]['models'][selected_model]
    root_model.setdefault('variants', {})['medium'] = {'reasoningEffort': 'medium'}
    root_options = root_model.setdefault('options', {})
    root_options['reasoningEffort'] = 'medium'
    root_options.setdefault('chat_template_kwargs', {}).update({'enable_thinking': True, 'reasoning_effort': 'medium'})
    build_agent = medium_config.setdefault('agent', {}).setdefault('build', {})
    build_agent['variant'] = 'medium'
    build_agent.setdefault('options', {})['reasoningEffort'] = 'medium'
    build_agent['options'].setdefault('chat_template_kwargs', {}).update({'enable_thinking': True, 'reasoning_effort': 'medium'})
    config_path.write_text(json.dumps(medium_config, indent=2) + '\\n')
    workspace_preflight['root_reasoning_effort'] = 'medium'
    host_fixture = create_agent_stage_host_fixture(scratch_dir, args)
    if rlm_vision:"""
assert s.count(marker)==1;s=s.replace(marker,patch);compile(s,str(p),'exec');p.write_text(s)
p=b/'PLAN.json';plan=json.loads(p.read_text());plan.update(reasoning_effort='medium',opencode_variant='medium',no_write_rescue_variant='medium',source_run_id=old,container=newcontainer,predecessor=newpre,treatment='First candidate and thinking repair with medium reasoning effort',purpose='Does medium reasoning deliver executable hypotheses earlier and improve official points per total hour with the full output allowance?',comparison_limits=['Only root reasoning effort changes from xhigh to medium; initial and repair phases use medium.','The same six-step trigger, nonthinking candidate delivery, prompt, full32768 output,262144 context, c15,seed20260910 and990s global allowance are retained.','Actual first wire requests must confirm medium reasoning effort; no quality inference before this check.'])
for f in ['scripts/opencode_matched_eval_policy.py','scripts/eval_opencode_precommit_reconcile_arc2.py']:plan['source_snapshot']['files'][f]=sha(b/f)
plan['source_snapshot']['sha256']=hashlib.sha256(json.dumps(plan['source_snapshot']['files'],sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest();plan['source_snapshot_sha256']=plan['source_snapshot']['sha256'];p.write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
for name in ['challenges.json','empty_baseline.json','INPUT_RECEIPT.json','SOURCE_PANEL_MANIFEST.json']:assert (src/name).read_bytes()==(b/name).read_bytes()
sys.path[:0]=[str(b/'scripts'),str(b)];pair=importlib.import_module('run_rlm_vision_pair');pair.validate_public_inputs(plan,b);argv=pair.generation_command(plan,plan['arms'][0],Path(plan['remote_output'])/'text',b);fb=importlib.import_module('run_nvarc_opencode_fallback');sys.argv=argv[2:];args=fb.parse_args();worker=fb._bounded_worker_args(args,'http://127.0.0.1:8043');assert worker.opencode_variant=='medium';assert worker.output_limit==32768;assert worker.context_size==262144;assert worker.max_unmodified_solver_steps==6;assert worker.no_write_rescue_disable_thinking
(b/'SHA256SUMS').write_text('\n'.join(f'{sha(p)}  {p.relative_to(b)}' for p in sorted(b.rglob('*')) if p.is_file() and p.name!='SHA256SUMS')+'\n');subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=b,check=True)
receipt={'run_id':r,'status':'frozen_ready_requires_live_wire_confirmation','plan_sha256':sha(b/'PLAN.json'),'bundle_manifest_sha256':sha(b/'SHA256SUMS'),'actual_argv':argv,'input_bytes_identical':True,'actual_parser_worker_validated':True,'query_labels_deployed':False,'source_changes':['root reasoning effort medium via variant/model/build options','repair variant medium'],'output_limit':worker.output_limit,'context_size':worker.context_size}
(out/'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='actual_argv'}))
