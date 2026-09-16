#!/usr/bin/env python3
"""Freeze a 30-minute full-queue feasibility run for solver-diff attempt 2."""
from __future__ import annotations
import hashlib, json, shutil, subprocess, time
from pathlib import Path

from prepare_opencode_c15_task_allocation_pair_20260915 import generated_command
from prepare_opencode_c15_tool_visibility_pair_20260914 import manifest
from run_opencode_fixed_run_budget import validate_bundle

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path('/media/jcole75/8T/arc2026-runs'); REMOTE=Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID='opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1'
PREDECESSOR_ID='opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1'
TARGET_ID='opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_seed20260920_20260915_v1'
SOURCE=RUNS/f'{SOURCE_ID}_prepared/bundle'; TARGET=RUNS/f'{TARGET_ID}_prepared/bundle'
RECEIPT=ROOT/'docs/experiments/opencode_second_guess_diff_30min_preparation_20260915.json'

def sha(path:Path)->str: return hashlib.sha256(path.read_bytes()).hexdigest()
def replace_once(text:str,old:str,new:str,label:str)->str:
    if text.count(old)!=1: raise RuntimeError(f'{label}: expected one anchor, got {text.count(old)}')
    return text.replace(old,new,1)

def patch_evaluator(path:Path)->None:
    text=path.read_text(); root=(ROOT/'scripts/eval_opencode_precommit_reconcile_arc2.py').read_text()
    text=replace_once(text,'from arc_eval_parse import parse_grid_from_text  # noqa: E402\n',
        'from arc_eval_parse import parse_grid_from_text  # noqa: E402\nfrom opencode_second_guess_diff import DiffRejected, apply_solver_diff, prompt as second_guess_diff_prompt  # noqa: E402\n','diff import')
    function=root[root.index('def run_second_guess_solver_diff('):root.index('def _extract_delivery_python(')]
    text=replace_once(text,'def _extract_delivery_python(content: str) -> str:\n',function+'def _extract_delivery_python(content: str) -> str:\n','diff function')
    anchor='    training_verified = bool(code_final.get("training_ok") and source_written)\n'
    call='''    second_guess_candidates, second_guess_diff = run_second_guess_solver_diff(
        task=task,
        scratch_dir=scratch_dir,
        primary_source=solver_source_final,
        primary_candidates=code_final.get("candidates"),
        primary_training_verified=training_verified,
        solver_session_id=solver_stage.get("session_id"),
        args=args,
        stages=stages,
        host_fixture=host_fixture,
        host_test_inputs=host_test_inputs,
    )
'''
    text=replace_once(text,anchor,anchor+call,'diff call')
    candidate_anchor='''        code_candidates=code_final.get("candidates"),
        precommits=None,
        code_error=code_final.get("error") or code_initial.get("error"),
'''
    candidate_replacement='''        code_candidates=code_final.get("candidates"),
        precommits=second_guess_candidates,
        code_error=code_final.get("error") or code_initial.get("error"),
'''
    text=replace_once(text,candidate_anchor,candidate_replacement,'diff candidates')
    text=replace_once(text,'        require_two_candidates=bool(getattr(args, "post_code_second_candidate", False)),\n',
        '        require_two_candidates=(bool(getattr(args, "post_code_second_candidate", False)) and not bool(getattr(args, "second_guess_solver_diff", False))),\n','direct fallback disable')
    finalize='''    )
    audit = audit_precommit_protocol(
'''
    source_adjust='''    )
    if second_guess_diff.get("accepted"):
        source_2 = ["training_verified_solver_diff" if value is not None else source
                    for value, source in zip(attempt_2, source_2)]
    audit = audit_precommit_protocol(
'''
    text=replace_once(text,finalize,source_adjust,'attempt2 provenance')
    receipt_anchor='''        "training_verified": training_verified,
        "final_candidate_generation": finalization,
'''
    text=replace_once(text,receipt_anchor,
        '        "training_verified": training_verified,\n        "final_candidate_generation": finalization,\n        "second_guess_solver_diff": second_guess_diff,\n','diff receipt')
    setting='            "final_candidate_reasoning_budget": getattr(args, "final_candidate_reasoning_budget", 8192),\n'
    text=replace_once(text,setting,setting+'            "second_guess_solver_diff": bool(getattr(args, "second_guess_solver_diff", False)),\n            "second_guess_diff_timeout": float(getattr(args, "second_guess_diff_timeout", 120.0)),\n            "second_guess_diff_max_chars": int(getattr(args, "second_guess_diff_max_chars", 6000)),\n','diff settings')
    arg_anchor='''    parser.add_argument(
        "--reconcile-output-limit",
'''
    args='''    parser.add_argument("--second-guess-solver-diff", action="store_true")
    parser.add_argument("--second-guess-diff-timeout", type=float, default=120.0)
    parser.add_argument("--second-guess-diff-max-chars", type=int, default=6000)
'''
    text=replace_once(text,arg_anchor,args+arg_anchor,'diff evaluator args')
    path.write_text(text)

def patch_runner(path:Path)->None:
    text=path.read_text()
    anchor='''    parser.add_argument(
        "--prompt-only-test-inputs",
'''
    args='''    parser.add_argument("--second-guess-solver-diff", action="store_true")
    parser.add_argument("--second-guess-diff-timeout", type=float, default=120.0)
    parser.add_argument("--second-guess-diff-max-chars", type=int, default=6000)
'''
    text=replace_once(text,anchor,args+anchor,'diff runner args')
    validation='''    if (args.code_only_phase2_prompt or args.post_code_second_candidate) and not args.single_code_only:
        option = "--code-only-phase2-prompt" if args.code_only_phase2_prompt else "--post-code-second-candidate"
        raise SystemExit(f"{option} requires --single-code-only")
'''
    added=validation+'''    if args.second_guess_solver_diff and not (args.single_code_only and args.prompt_only_test_inputs):
        raise SystemExit("--second-guess-solver-diff requires single-code-only prompt-only execution")
    if args.second_guess_diff_timeout <= 0 or args.second_guess_diff_max_chars < 256:
        raise SystemExit("invalid second-guess diff bounds")
'''
    text=replace_once(text,validation,added,'diff runner validation'); path.write_text(text)

def patch_controller(path:Path)->None:
    text=path.read_text()
    anchor='''        run.extend(["--job-order", "explicit", "--job-order-manifest", str(bundle / order_manifest)])
        return run
'''
    added='''        run.extend(["--job-order", "explicit", "--job-order-manifest", str(bundle / order_manifest)])
        if type(plan.get("second_guess_solver_diff", False)) is not bool:
            raise ValueError("second_guess_solver_diff must be boolean")
        if plan.get("second_guess_solver_diff") is True:
            run.extend(["--second-guess-solver-diff", "--second-guess-diff-timeout",
                        str(plan.get("second_guess_diff_timeout", 120.0)),
                        "--second-guess-diff-max-chars", str(plan.get("second_guess_diff_max_chars", 6000))])
        return run
'''
    text=replace_once(text,anchor,added,'diff controller forwarding'); path.write_text(text)

def main()->None:
    if TARGET.parent.exists() or RECEIPT.exists(): raise FileExistsError(TARGET.parent if TARGET.parent.exists() else RECEIPT)
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=SOURCE,check=True)
    shutil.copytree(SOURCE,TARGET,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo'))
    patch_evaluator(TARGET/'scripts/eval_opencode_precommit_reconcile_arc2.py')
    patch_runner(TARGET/'scripts/run_nvarc_opencode_fallback.py')
    patch_controller(TARGET/'scripts/run_rlm_vision_pair.py')
    shutil.copy2(ROOT/'scripts/opencode_second_guess_diff.py',TARGET/'scripts/opencode_second_guess_diff.py')
    tasks=json.loads((TARGET/'challenges.json').read_text()); ids=list(tasks)
    challenge_sha=sha(TARGET/'challenges.json'); baseline_sha=sha(TARGET/'empty_baseline.json')
    order=json.loads((TARGET/'task_order_manifest.json').read_text()); order.update({'task_ids':ids,'challenges_sha256':challenge_sha,
        'order_seed':20260920,'order_role':'frozen_all_multi_panel_order_for_diff_mechanism_feasibility'})
    (TARGET/'task_order_manifest.json').write_text(json.dumps(order,indent=2,sort_keys=True)+'\n')
    policy=TARGET/'scripts/opencode_matched_eval_policy.py'; s=policy.read_text()
    s=replace_once(s,'_PUBLIC_SEED = 20260919\n','_PUBLIC_SEED = 20260920\n','seed guard'); policy.write_text(s)
    plan_path=TARGET/'PLAN.json'; plan=json.loads(plan_path.read_text()); query_count=sum(len(t['test']) for t in tasks.values())
    plan.update({'run_id':TARGET_ID,'experiment':TARGET_ID,'remote_output':str(REMOTE/TARGET_ID),
        'remote_bundle':str(REMOTE/TARGET_ID/'bundle'),'container':'arc-second-guess-diff-30min-s20',
        'predecessor':str(REMOTE/PREDECESSOR_ID),'source_run_id':SOURCE_ID,'source_bundle':str(SOURCE),
        'seed':20260920,'concurrency':15,'external_budget_seconds':1800.0,'task_ids':ids,'task_count':30,
        'query_count':query_count,'challenge_sha256':challenge_sha,'empty_baseline_sha256':baseline_sha,
        'order_seed':20260920,'order_role':order['order_role'],'second_guess_solver_diff':True,
        'second_guess_diff_timeout':120.0,'second_guess_diff_max_chars':6000,
        'dispatch_status':'prepared_not_uploaded_not_queued','purpose':'Thirty-minute full-queue feasibility test of a compact same-session solver.py diff as attempt 2.',
        'comparison_limit':'Mechanism feasibility only. Primary-versus-top2 within-run yield does not measure displaced primary throughput; promotion requires a matched fresh-run comparison.',
        'promotion_authorized':False,'policy_frozen':True})
    plan_path.write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    manifest(TARGET); subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=TARGET,check=True); validate_bundle(TARGET)
    argv=generated_command(TARGET,plan)
    for flag in ('--second-guess-solver-diff','--second-guess-diff-timeout','--second-guess-diff-max-chars'):
        if argv.count(flag)!=1: raise RuntimeError(f'{flag} not forwarded exactly once')
    receipt={'schema':'opencode-second-guess-diff-30min-preparation-v1','status':'prepared_not_uploaded_not_queued_not_scored',
        'prepared_unix':time.time(),'run_id':TARGET_ID,'source_run_id':SOURCE_ID,'predecessor_run_id':PREDECESSOR_ID,
        'bundle':str(TARGET),'manifest_sha256':sha(TARGET/'SHA256SUMS'),'task_ids':ids,'task_count':30,
        'query_count':query_count,'concurrency':15,'budget_seconds':1800,'sampling_seed':20260920,
        'selection_rule':'complete already-frozen all-multi 30-task order; no outcomes or labels used',
        'second_guess_diff_timeout':120.0,'second_guess_diff_max_chars':6000,'query_labels_deployed':False,
        'query_outputs_on_remote':False,'generated_argv':argv}
    RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n'); print(RECEIPT)

if __name__=='__main__': main()
