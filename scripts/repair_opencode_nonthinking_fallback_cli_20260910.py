import json,hashlib,shutil,sys,subprocess,importlib.util,copy
from pathlib import Path
sys.dont_write_bytecode=True
base=Path('/media/jcole75/8T/arc2026-runs');old='opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910';new=old+'_validationfix2';prior='opencode_rlm27_nowrite6_resume_halfbudget_seed09_random15_20260910'
src=base/(old+'_prepared')/'bundle';out=base/(new+'_prepared');b=out/'bundle';assert not out.exists();out.mkdir();shutil.copytree(src,b,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
canon=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def replace(x):
 if isinstance(x,str):return x.replace(old,new).replace(prior,old).replace('arc-rlm27-nowrite6-nonthinking-resume-halfbudget-20260910','arc-rlm27-nowrite6-nonthinking-resume-halfbudget-fix2-20260910')
 if isinstance(x,list):return [replace(i) for i in x]
 if isinstance(x,dict):return {k:replace(v) for k,v in x.items()}
 return x
for p in [b/n for n in ('PLAN.json','SERVER_COMMAND.json','COMMANDS.json','BUDGET_POLICY.json')]:
 d=json.loads(p.read_text());p.write_text(json.dumps(replace(d),sort_keys=True,indent=2)+'\n')
f=b/'scripts/run_nvarc_opencode_fallback.py';before=sha(f);s=f.read_text();needle='    parser.add_argument("--no-write-rescue-max-steps", type=int, default=8)\n';assert s.count(needle)==1
s=s.replace(needle,needle+'    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n')
for needle,add in [('            "no_write_rescue_max_steps": int(getattr(args, "no_write_rescue_max_steps", 8) or 0),\n','            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'),('        "no_write_rescue_max_steps": int(args.no_write_rescue_max_steps),\n','        "no_write_rescue_disable_thinking": bool(args.no_write_rescue_disable_thinking),\n')]:
 assert s.count(needle)==1;s=s.replace(needle,needle+add)
f.write_text(s);compile(s,str(f),'exec')
p=b/'PLAN.json';plan=json.loads(p.read_text());snap=plan['source_snapshot'];snap['files']['scripts/run_nvarc_opencode_fallback.py']=sha(f);snap['sha256']=canon(snap['files']);plan['source_snapshot_sha256']=snap['sha256'];plan['source_overrides']['patched_files']['scripts/run_nvarc_opencode_fallback.py']['patched_sha256']=sha(f);plan['source_overrides']['patched_files']['scripts/run_nvarc_opencode_fallback.py']['changes'].append('accept rescue-only thinking CLI opt-in and preserve it through worker copy')
plan['launch_repair']={'failed_run_id':old,'failed_plan_sha256':sha(src/'PLAN.json'),'reason':'outer fallback parser lacked opt-in flag','runtime_file':'scripts/run_nvarc_opencode_fallback.py','before_sha256':before,'after_sha256':sha(f),'experimental_settings_unchanged':True};p.write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
sys.path.insert(0,str(b));sys.path.insert(0,str(b/'scripts'))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
pair=load('root_fix_pair',b/'scripts/run_rlm_vision_pair.py');pair.validate_public_inputs(plan,b);pair.validate_early_source_capture(plan);argv=pair.generation_command(plan,plan['arms'][0],Path(plan['remote_output'])/'text',b)
fb=load('root_fix_fallback',f);sys.argv=argv[2:];args=fb.parse_args();w=fb._bounded_worker_args(args,'http://127.0.0.1:8043')
assert args.no_write_rescue_disable_thinking is True and w.no_write_rescue_disable_thinking is True
assert args.output_limit==32768 and args.no_write_rescue_timeout==float('inf') and args.no_write_rescue_max_steps==0
sys.argv=[argv[2]]+[a for a in argv[3:] if a!='--no-write-rescue-disable-thinking'];default=fb.parse_args();assert default.no_write_rescue_disable_thinking is False
rows=[f'{sha(p)}  {p.relative_to(b)}' for p in sorted(b.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'];(b/'SHA256SUMS').write_text('\n'.join(rows)+'\n');subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=b,check=True)
proof={'run_id':new,'status':'prepared_not_dispatched','plan_sha256':sha(b/'PLAN.json'),'bundle_manifest_sha256':sha(b/'SHA256SUMS'),'actual_argv':argv,'actual_fallback_parser_passed':True,'worker_flag_true':True,'default_flag_false':True,'native_verification_reused_from':str(base/(old+'_prepared')/'NATIVE_SAME_SESSION_VERIFICATION.json'),'evaluator_unchanged':sha(b/'scripts/eval_opencode_precommit_reconcile_arc2.py')==sha(src/'scripts/eval_opencode_precommit_reconcile_arc2.py'),'query_labels_read':False,'runtime_changed_files':['scripts/run_nvarc_opencode_fallback.py']}
(out/'PREPARATION_RECEIPT.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps({k:v for k,v in proof.items() if k!='actual_argv'}))
