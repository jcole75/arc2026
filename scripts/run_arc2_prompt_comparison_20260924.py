#!/usr/bin/env python3
"""One board-only treatment against an immutable, independently valid base control."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

import run_arc2_model_comparison_20260923 as c
from rlvr_prompt_presentation import (audit_presentation_capture, effective_server_command,
                                      reference_prompts, inline_prompt, text_hash)


def reference(bundle, panel):
    pin = c.read_json(bundle/'REFERENCE.json')
    for name, expected in pin['files'].items():
        if c.digest(Path(name)) != expected:
            raise ValueError('reference artifact changed: '+name)
    root = Path(pin['reference_run'])/'work/compare'
    plan = c.read_json(root/'PLAN.json')
    if (plan['policy'] != c.POLICY or plan['seed'] != 2026092301 or plan['concurrency'] != 15
            or plan['maximum_seconds_per_arm'] != 3600 or plan['task_order'] != list(panel)
            or plan['dataset_sha256'] != c.DATASET_SHA or plan['image'] != c.IMAGE
            or plan['arm_model_routes']['base'] != 'qwen38-nvfp4'):
        raise ValueError('reference policy mismatch')
    result = {}
    for stage, tasks in (('eval', panel), ('acceptance', {
            c.CANARY_TASK:c.read_json(c.DATA/'actor/train_challenges.json')[c.CANARY_TASK]})):
        folder = root/'base'/stage
        records = c.read_json(folder/'records.json')['records']
        execution = c.audit_evaluation_records(tasks, records)
        capture = c.audit_evaluation_capture(folder/'capture')
        c.require_model_route(capture, 'qwen38-nvfp4')
        if len(capture['system_prompt_sha256']) != 1 or len(capture['tool_schema_sha256']) != 1:
            raise ValueError('reference does not have one stable system/tool contract')
        prompts = reference_prompts(records,tasks)
        presentation = audit_presentation_capture(folder/'capture',tasks,prompts,inline=False)
        if set(presentation['task_ids']) != set(tasks):
            raise ValueError('reference initial requests do not cover the entire panel')
        result[stage] = {'prompts':prompts,'control_users':presentation['control_user_text'],
                         'capture':capture,'execution':execution,'presentation':presentation}
    score = c.read_json(root/'base/SCORE.json')
    cov = result['eval']['execution']['coverage']
    if (score['total_outputs'] != 50 or cov['model_attempted_outputs'] != 50
            or cov['returned_outputs'] != 50 or cov['execution_error_outputs']
            or cov['deadline_skipped_outputs'] or score['charged_seconds'] > 3601
            or c.read_json(root/'base/ACCEPTANCE.json')['status'] != 'PASS'):
        raise ValueError('reference lacks independent arm acceptance/coverage')
    # Validate the frozen renderer itself before admitting any model request.
    import sys
    sys.path.insert(0,str(bundle/'harness'))
    from src.modules.opencode_arc_runner import build_task_user_prompt
    for stage, tasks in (('eval',panel),('acceptance',{
            c.CANARY_TASK:c.read_json(c.DATA/'actor/train_challenges.json')[c.CANARY_TASK]})):
        for tid, task in tasks.items():
            old = build_task_user_prompt({**task,'train':[]})
            new = build_task_user_prompt(task)
            if inline_prompt(old,task) != new or old not in result[stage]['prompts'][tid]:
                raise ValueError('frozen board renderer differs from reference: '+tid)
    return pin, root, plan, score, result


def same_system_tools(reference_capture, actual):
    for key in ('system_prompt_sha256','tool_schema_sha256'):
        if reference_capture[key] != actual[key]:
            raise ValueError('board-only comparison changed '+key)


def main():
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('terminated')))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False)
    began=time.time()
    try:
        source=c.check_bundle(args.bundle)
        if c.digest(c.DATA/'MANIFEST.json') != c.DATASET_SHA:
            raise ValueError('dataset changed')
        manifest,panel,gold=c.validate_development(c.DATA)
        panel=dict(sorted(panel.items(),key=lambda item:(-len(item[1]['test']),item[0])))
        pin,ref,ref_plan,base_score,refs=reference(args.bundle,panel)
        checkpoint=c.checkpoint_identity()
        adapter=Path(ref_plan['serving_adapter']['path'])
        serving=c.serving_adapter_identity(adapter,ref_plan['serving_adapter']['adapter_sha256'],checkpoint)
        name='arc2-prompt-inline-r57-'+str(os.getpid())
        command=c.server_command(name,c.BASE,adapter)
        if effective_server_command(command) != effective_server_command(c.read_json(ref/'base/SERVER_COMMAND.json')):
            raise ValueError('serving settings differ from the reused control')
        plan={**ref_plan,'comparison':'inline_training','arms':['base','inline'],
              'arm_sources':{'base':str(ref/'base')},
              'arm_labels':{'base':'Base · external boards (R56 control reused)',
                            'inline':'Base · training boards in prompt'},
              'arm_model_routes':{'base':'qwen38-nvfp4','inline':'qwen38-nvfp4'},
              'presentation_by_arm':{'base':'external','inline':'inline_boards_only'},
              'hypothesis':'Adding all training boards, with unchanged instructions, increases exact outputs per fully charged hour.',
              'source':source,'reference_pin_sha256':c.digest(args.bundle/'REFERENCE.json'),
              'reference_pair_status':'R56 failed final date equality; its independently accepted Sep24 base arm is reused explicitly.',
              'comparison_limit':'One sequential seed; reused control, not an independent replication.',
              'system_prompt_date_iso':pin['system_prompt_date_iso'],
              'system_prompt_date_scope':'Pinned to the independently accepted reference base date for every treatment request.',
              'second_answer_phase':False,'training_updates':0,
              'adapter_role':'Loaded only to match control serving configuration; all efficacy requests use the unmodified base route.'}
        c.write_json(args.output/'PLAN.json',plan)
        c.write_json(args.output/'REFERENCE_ACCEPTANCE.json',{
            'status':'PASS','source':str(ref/'base'),'score':base_score,
            'reference_files':pin['files'],
            'presentations':{stage:row['presentation'] for stage,row in refs.items()}})
        lock=(c.SETUP/'gpu.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not c.gpu_idle():
            raise RuntimeError('GPU is owned by another workload')
        arm=args.output/'inline';arm.mkdir()
        c.write_json(arm/'SERVER_COMMAND.json',command)
        arm_started=time.monotonic();deadline=arm_started+3600
        def status(phase):
            c.write_json(args.output/'STATUS.json',{'phase':phase,'arm':'inline','observed_unix':time.time()})
        status('starting_server')
        try:
            with (arm/'container_id').open('w') as log:
                subprocess.run(command,check=True,stdout=log)
            while True:
                if time.monotonic()>min(deadline-80,arm_started+900):
                    raise TimeoutError('server startup exceeded its budget')
                if subprocess.check_output(['sudo','docker','inspect','-f','{{.State.Running}}',name],text=True).strip()!='true':
                    raise RuntimeError('server exited')
                try:
                    identity=c.models()
                    if not {'qwen38-nvfp4','checkpoint74'} <= {x['id'] for x in identity['data']}:
                        raise ValueError('server identity mismatch')
                    c.write_json(arm/'MODELS.json',identity)
                    break
                except OSError:
                    time.sleep(2)
            status('native_solver_gate')
            c.adapter_effect_gate(arm) # Same unscored overhead as the reference base.
            c.write_json(arm/'CHECKPOINT_IDENTITY.json',checkpoint)
            canary=c.CANARY_TASK
            gate_score,gate_execution,gate_capture=c.harness(arm/'acceptance',args.bundle,
                {canary:c.read_json(c.DATA/'actor/train_challenges.json')[canary]},
                {canary:c.read_json(c.DATA/'grader/train_solutions.json')[canary]},
                'qwen38-nvfp4',min(300,deadline-time.monotonic()-80),1,plan['seed'],
                system_date=pin['system_prompt_date_iso'],inline_training_boards=True,
                presentation_reference=refs['acceptance'])
            if not gate_score['solver_written_outputs'] or not gate_score['training_verified_outputs']:
                raise RuntimeError('inline native solver gate failed')
            same_system_tools(refs['acceptance']['capture'],gate_capture)
            c.write_json(arm/'ACCEPTANCE.json',{'status':'PASS','score':gate_score,
                'execution':gate_execution,'capture':gate_capture})
            status('evaluating')
            score,execution,capture=c.harness(arm/'eval',args.bundle,panel,gold,'qwen38-nvfp4',
                deadline-time.monotonic()-20,15,plan['seed'],system_date=pin['system_prompt_date_iso'],
                inline_training_boards=True,presentation_reference=refs['eval'])
        finally:
            c.stop_container(name,arm)
        charged=time.monotonic()-arm_started
        if charged>3601:
            raise RuntimeError('one-hour clock exceeded')
        if checkpoint!=c.checkpoint_identity() or serving!=c.serving_adapter_identity(adapter,serving['adapter_sha256'],checkpoint):
            raise ValueError('preserved checkpoint/export changed')
        score.update(charged_seconds=charged,correct_outputs_per_hour=score['correct_top2']*3600/charged)
        c.write_json(arm/'SCORE.json',score)
        same_system_tools(refs['eval']['capture'],capture)
        for tid,task in panel.items():
            expected=inline_prompt(refs['eval']['prompts'][tid],task)
            if execution['task_prompt_sha256'][tid]!=text_hash(expected):
                raise ValueError('recorded prompt drift: '+tid)
        def hits(s):
            return {(r['task_id'],r['test_index']) for r in s['rows'] if r['top2']}
        before,after=hits(base_score),hits(score)
        c.write_json(args.output/'RESULT.json',{'status':'complete','plan':plan,
            'arms':{'base':{'score':base_score,'execution':refs['eval']['execution'],
                            'capture':refs['eval']['capture'],'reused_from':str(ref/'base')},
                    'inline':{'score':score,'execution':execution,'capture':capture}},
            'gained':sorted(after-before),'lost':sorted(before-after),'shared':sorted(before&after),
            'total_wall_seconds':time.time()-began})
        status('completed')
    except BaseException as error:
        c.write_json(args.output/'STATUS.json',{'phase':'failed','error':repr(error),'observed_unix':time.time()})
        raise
    finally:
        c.write_json(args.output/'TERMINAL.json',{'finished_unix':time.time()})


if __name__=='__main__':
    main()
