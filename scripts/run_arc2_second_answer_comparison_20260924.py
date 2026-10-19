#!/usr/bin/env python3
"""Test an optional second executable answer on the measured board-policy winner."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

import run_arc2_model_comparison_20260923 as c
import run_arc2_prompt_comparison_20260924 as boards
from rlvr_prompt_presentation import audit_presentation_capture, effective_server_command, reference_prompts
from rlvr_second_answer_audit import replace_prompt

PARENT = Path('/lambda/nfs/east-3/arc2026-drm/runs/arc2_prompt_boards_r57_20260924')
PARENT_SHA = '0adbdc66dbdc50539ac6cf0ff4e1c0bd10a69c7698856b59f919aede20323959'


def wait_for_parent(output, maximum_seconds=4200):
    """No GPU allocation while the accepted parent owns the device."""
    receipt=output.parent/'QUEUE_STATUS.json'
    started=time.monotonic()
    try:
        while True:
            parent=c.read_json(PARENT/'work/compare/STATUS.json')
            service=subprocess.run(['systemctl','--user','is-active',
                'arc2-prompt-boards-r57-20260924.service'],capture_output=True,text=True)
            if parent.get('phase')=='failed':
                raise RuntimeError('R57 failed; automatic successor is not admitted')
            ready=parent.get('phase')=='completed' and service.stdout.strip() in ('inactive','failed')
            c.write_json(receipt,{'phase':'parent_completed' if ready else 'waiting_for_r57',
                'parent_status':parent,'parent_service':service.stdout.strip(),
                'observed_unix':time.time(),'gpu_job_started':False})
            if ready:
                if not c.gpu_idle():
                    raise RuntimeError('another workload acquired GPU after R57; refusing automatic dispatch')
                return
            if time.monotonic()-started>maximum_seconds:
                raise TimeoutError('parent completion wait exceeded its finite bound')
            time.sleep(10)
    except BaseException as error:
        c.write_json(receipt,{'phase':'queue_failed','error':repr(error),'observed_unix':time.time(),
                             'gpu_job_started':False})
        raise


def selected_reference(bundle, panel):
    pin, external_root, external_plan, external_score, external_refs = boards.reference(bundle, panel)
    parent = PARENT/'work/compare'
    if (c.digest(PARENT/'bundle/SHA256SUMS') != PARENT_SHA
            or c.read_json(parent/'STATUS.json').get('phase') != 'completed'):
        raise ValueError('R57 must finish its original checks before a successor')
    result = c.read_json(parent/'RESULT.json')
    plan = c.read_json(parent/'PLAN.json')
    score = c.read_json(parent/'inline/SCORE.json')
    if (result.get('status') != 'complete' or result['arms']['inline']['score'] != score
            or result['arms']['base']['score'] != external_score
            or plan['policy'] != c.POLICY or plan['seed'] != external_plan['seed']
            or plan['task_order'] != list(panel) or plan['system_prompt_date_iso'] != pin['system_prompt_date_iso']
            or c.read_json(parent/'inline/ACCEPTANCE.json')['status'] != 'PASS'):
        raise ValueError('R57 accepted-result identity differs from the pinned policy')
    inline_refs = {}
    for stage, tasks in (('eval',panel),('acceptance',{
            c.CANARY_TASK:c.read_json(c.DATA/'actor/train_challenges.json')[c.CANARY_TASK]})):
        folder = parent/'inline'/stage
        records = c.read_json(folder/'records.json')['records']
        execution = c.audit_evaluation_records(tasks,records,inline_training_boards=True)
        capture = c.audit_evaluation_capture(folder/'capture')
        c.require_model_route(capture,'qwen38-nvfp4')
        boards.same_system_tools(external_refs[stage]['capture'],capture)
        presentation = audit_presentation_capture(folder/'capture',tasks,external_refs[stage]['prompts'],
            inline=True,control_users=external_refs[stage]['control_users'])
        if set(presentation['task_ids']) != set(tasks):
            raise ValueError('R57 does not have complete captured board presentation')
        prompts = reference_prompts(records,tasks)
        users = {tid:replace_prompt(external_refs[stage]['control_users'][tid],
                 external_refs[stage]['prompts'][tid],prompts[tid]) for tid in tasks}
        inline_refs[stage] = {'prompts':prompts,'control_users':users,'execution':execution,'capture':capture}
    cov = inline_refs['eval']['execution']['coverage']
    if (score['total_outputs'] != 50 or score['charged_seconds'] > 3601
            or cov['returned_outputs'] != 50 or cov['execution_error_outputs']):
        raise ValueError('R57 control selection lacks final accepted coverage')
    inline_wins = score['correct_outputs_per_hour'] > external_score['correct_outputs_per_hour']
    chosen = (parent/'inline', plan, score, inline_refs) if inline_wins else (
        external_root/'base', external_plan, external_score, external_refs)
    decision = {'rule':'Higher exact top2 outputs per fully charged hour; ties retain the external control.',
        'selected_presentation':'inline_boards_only' if inline_wins else 'external',
        'external_correct_per_hour':external_score['correct_outputs_per_hour'],
        'inline_correct_per_hour':score['correct_outputs_per_hour'],
        'caveat':'Selection from one sequential seed with a reused control; not an established universal best prompt.',
        'parent_result_sha256':c.digest(parent/'RESULT.json'),'parent_manifest_sha256':PARENT_SHA}
    return pin, inline_wins, chosen, decision


def main():
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('terminated')))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--wait-for-parent',action='store_true')
    args=parser.parse_args()
    source=c.check_bundle(args.bundle)
    if args.wait_for_parent:
        wait_for_parent(args.output)
    if c.digest(c.DATA/'MANIFEST.json') != c.DATASET_SHA:
        raise ValueError('dataset changed')
    manifest,panel,gold=c.validate_development(c.DATA)
    panel=dict(sorted(panel.items(),key=lambda item:(-len(item[1]['test']),item[0])))
    pin,inline,(control,control_plan,control_score,refs),decision=selected_reference(args.bundle,panel)
    if args.preflight_only:
        print(decision)
        return
    args.output.mkdir(exist_ok=False)
    began=time.time()
    try:
        checkpoint=c.checkpoint_identity()
        adapter=Path(control_plan['serving_adapter']['path'])
        serving=c.serving_adapter_identity(adapter,control_plan['serving_adapter']['adapter_sha256'],checkpoint)
        name='arc2-second-answer-r58-'+str(os.getpid())
        command=c.server_command(name,c.BASE,adapter)
        if effective_server_command(command) != effective_server_command(c.read_json(control/'SERVER_COMMAND.json')):
            raise ValueError('serving settings differ from selected control')
        plan={**control_plan,'comparison':'optional_second_answer','arms':['base','second'],
            'arm_sources':{'base':str(control)},
            'arm_labels':{'base':'Base · first answer (selected control reused)',
                          'second':'Base · optional second executable answer'},
            'arm_model_routes':{'base':'qwen38-nvfp4','second':'qwen38-nvfp4'},
            'presentation_by_arm':{'base':decision['selected_presentation'],'second':decision['selected_presentation']},
            'policy_selection':decision,'source':source,
            'hypothesis':'A separate source-only executable hypothesis increases exact top2 solves per charged hour.',
            'second_answer_by_arm':{'base':False,'second':True},
            'second_answer_configuration':{'maximum_seconds':180,'maximum_reserve_fraction':0.25,
                'deadline':'Inside original task and run limits; preserve first answer, no extra clock.'},
            'training_updates':0,'comparison_limit':'One new treatment against an explicitly reused selected control.',
            'system_prompt_date_iso':pin['system_prompt_date_iso']}
        c.write_json(args.output/'PLAN.json',plan)
        c.write_json(args.output/'REFERENCE_ACCEPTANCE.json',{'status':'PASS','decision':decision,
            'control':str(control),'score':control_score,'score_sha256':c.digest(control/'SCORE.json'),
            'records_sha256':c.digest(control/'eval/records.json'),
            'control_plan_sha256':c.digest(control.parent/'PLAN.json')})
        lock=(c.SETUP/'gpu.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not c.gpu_idle():
            raise RuntimeError('GPU is owned by another workload')
        arm=args.output/'second';arm.mkdir()
        c.write_json(arm/'SERVER_COMMAND.json',command)
        started=time.monotonic();deadline=started+3600
        def status(phase):
            c.write_json(args.output/'STATUS.json',{'phase':phase,'arm':'second','observed_unix':time.time()})
        status('starting_server')
        try:
            with (arm/'container_id').open('w') as log:
                subprocess.run(command,check=True,stdout=log)
            while True:
                if time.monotonic()>min(deadline-80,started+900):
                    raise TimeoutError('server startup exceeded bounded allowance')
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
            status('native_two_phase_gate')
            c.adapter_effect_gate(arm)  # Same loaded-export server acceptance as the reused control.
            c.write_json(arm/'CHECKPOINT_IDENTITY.json',checkpoint)
            canary=c.CANARY_TASK
            gate_score,gate_execution,gate_capture=c.harness(arm/'acceptance',args.bundle,
                {canary:c.read_json(c.DATA/'actor/train_challenges.json')[canary]},
                {canary:c.read_json(c.DATA/'grader/train_solutions.json')[canary]},'qwen38-nvfp4',
                min(300,deadline-time.monotonic()-80),1,plan['seed'],system_date=pin['system_prompt_date_iso'],
                inline_training_boards=inline,presentation_reference=refs['acceptance'],second_answer_phase=True)
            phases=gate_execution['answer_phases']
            presentation=c.read_json(arm/'acceptance/PRESENTATION_INTEGRITY.json')
            for phase in ('first','second'):
                cov=phases[phase+'_phase']['coverage']
                if (cov['model_attempted_outputs'] != 1 or cov['solver_written_outputs'] != 1
                        or cov['training_verified_outputs'] != 1
                        or presentation['task_ids_by_phase'][phase] != [canary]):
                    raise RuntimeError('native two-phase solver/tool/isolation gate failed: '+phase)
                if presentation['tokens_by_phase'][phase]['native_tool_calls'] == 0:
                    raise RuntimeError('native phase delivered no tool calls: '+phase)
            boards.same_system_tools(refs['acceptance']['capture'],gate_capture)
            c.write_json(arm/'ACCEPTANCE.json',{'status':'PASS','score':gate_score,
                'execution':gate_execution,'capture':gate_capture,'presentation':presentation})
            status('evaluating')
            score,execution,capture=c.harness(arm/'eval',args.bundle,panel,gold,'qwen38-nvfp4',
                deadline-time.monotonic()-20,15,plan['seed'],system_date=pin['system_prompt_date_iso'],
                inline_training_boards=inline,presentation_reference=refs['eval'],second_answer_phase=True)
        finally:
            c.stop_container(name,arm)
        charged=time.monotonic()-started
        if charged>3601:
            raise RuntimeError('one-hour clock exceeded')
        if checkpoint != c.checkpoint_identity() or serving != c.serving_adapter_identity(adapter,serving['adapter_sha256'],checkpoint):
            raise ValueError('preserved checkpoint/export changed')
        score.update(charged_seconds=charged,correct_outputs_per_hour=score['correct_top2']*3600/charged)
        c.write_json(arm/'SCORE.json',score)
        boards.same_system_tools(refs['eval']['capture'],capture)
        for tid,prompt in refs['eval']['prompts'].items():
            if tid in execution['task_prompt_sha256'] and execution['task_prompt_sha256'][tid] != boards.text_hash(prompt):
                raise ValueError('first-phase prompt drift: '+tid)
        def hits(s):
            return {(r['task_id'],r['test_index']) for r in s['rows'] if r['top2']}
        before,after=hits(control_score),hits(score)
        c.write_json(args.output/'RESULT.json',{'status':'complete','plan':plan,
            'arms':{'base':{'score':control_score,'execution':refs['eval']['execution'],
                            'capture':refs['eval']['capture'],'reused_from':str(control)},
                    'second':{'score':score,'execution':execution,'capture':capture}},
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
