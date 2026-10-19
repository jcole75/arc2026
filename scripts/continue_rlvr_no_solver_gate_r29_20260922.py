#!/usr/bin/env python3
"""Resume the verified checkpoint after a no-solver policy abort, then evaluate dev32."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r29_20260922')
OLD=ROOT.parent/'arc2_rlvr_harness_dense_r28_20260922'
RUNTIME=ROOT.parent/'arc2_rlvr_runtime_fast_20260922'
BASE_PYTHON=ROOT.parent/'arc2_rlvr_setup_20260917_r1/venv-lego/bin/python'


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def status(phase,**extra):
    value={'phase':phase,'observed_unix':time.time(),**extra}
    write(ROOT/'work/ORCHESTRATOR_STATUS.json',value)
    print(json.dumps(value),flush=True)


def main():
    work=ROOT/'work'; work.mkdir(exist_ok=True)
    if (work/'campaign').exists():raise FileExistsError('refusing to overwrite a prior campaign')
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=ROOT/'bundle',check=True)
    status('waiting_for_runtime_acceptance',completed_updates=67)
    while True:
        receipt=read(RUNTIME/'STATUS.json')
        if receipt['phase']=='passed':break
        if receipt['phase']=='failed':raise RuntimeError('runtime acceptance failed: '+str(receipt))
        time.sleep(5)
    acceptance=read(Path(receipt['result']))
    if acceptance['status']!='PASS' or not acceptance['adapter_unchanged'] or acceptance['optimizer_steps']:
        raise RuntimeError('runtime test modified weights or did not pass')
    import hashlib
    runtime=acceptance['runtime']
    kernel_sha=hashlib.sha256((ROOT/'bundle/rlvr/rlvr_training_kernels.py').read_bytes()).hexdigest()
    profile=runtime['kernel_profile']['profile']
    if profile not in ('torch_full','torch_segmented','delta_fp32_tf32x3') or runtime['kernel_source_sha256']!=kernel_sha:
        raise RuntimeError('accepted kernel profile differs from the training bundle')
    write(ROOT/'RUNTIME_ACCEPTANCE.json',acceptance)
    if not (OLD/'work/campaign/TERMINAL').exists():raise RuntimeError('predecessor still active')
    prior=read(OLD/'work/campaign/STATUS.json')
    abort=read(OLD/'POLICY_ABORT_UPDATE_068.json')
    if (prior['phase']!='failed' or prior['completed_updates']!=67 or
        abort['completed_checkpoint']!=67 or abort['group_task_id']!='cb2d8a2c'):
        raise RuntimeError('predecessor is not the authorized checkpoint-67 policy abort')
    adapter=Path(prior['final_adapter']); optimizer=Path(prior['final_optimizer'])
    initial=int(prior['completed_updates'])
    verified=read(adapter.parent/'RESULT.json')
    if verified['status']!='PASS' or verified['optimizer_updates']!=initial:
        raise RuntimeError('predecessor checkpoint not verified')
    if hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()!=verified['adapter_sha256']:
        raise RuntimeError('predecessor adapter checksum changed')
    if hashlib.sha256(optimizer.read_bytes()).hexdigest()!=verified['optimizer_sha256']:
        raise RuntimeError('predecessor optimizer checksum changed')
    prior_plan=read(OLD/'work/campaign/PLAN.json')
    curriculum=read(OLD/'CURRICULUM.json')
    consumed={read(path)['identity']['task_id'] for path in (OLD/'work/campaign').glob('group_*/GROUP.json')}
    curriculum['task_order']=[key for key in curriculum['task_order'] if key not in consumed]
    curriculum['rows']=[row for row in curriculum['rows'] if row['task_id'] in curriculum['task_order']]
    curriculum['continued_from']=str(OLD/'CURRICULUM.json')
    curriculum['completed_groups_excluded']=sorted(consumed)
    write(ROOT/'CURRICULUM.json',curriculum)
    command=[str(BASE_PYTHON),'-u',str(ROOT/'bundle/rlvr/run_rlvr_harness_continuation_20260920.py'),
        '--source',str(ROOT/'bundle/harness'),'--output',str(work/'campaign'),
        '--updates',str(74-initial),'--max-groups',str(len(curriculum['task_order'])),
        '--seconds','600','--retry-no-write-seconds','1200','--seed','20261002',
        '--predecessor',str(OLD/'work/campaign'),'--initial-adapter',str(adapter),
        '--initial-optimizer',str(optimizer),'--initial-update',str(initial),
        '--curriculum-manifest',str(ROOT/'CURRICULUM.json'),
        '--training-python',runtime['python'],
        '--max-sequence-tokens','65536', '--kernel-profile',profile]
    if profile not in ('torch_full','torch_segmented'):command.append('--require-fast-kernels')
    for path in [*prior_plan['excluded_campaigns'],str(OLD/'work/campaign')]:
        command.extend(['--exclude-campaign',path])
    write(ROOT/'COMMAND.json',command)
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',
        TOKENIZERS_PARALLELISM='false',TRITON_CACHE_DIR=str(RUNTIME/'triton_cache'))
    status('campaign_starting',completed_updates=initial,target_updates=74)
    with (ROOT/'campaign.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    terminal=read(work/'campaign/STATUS.json')
    if terminal['phase']=='paused_at_group_boundary':
        status('paused_at_group_boundary',completed_updates=terminal['completed_updates'])
        return
    if terminal['phase'] not in ('completed','stopped_at_group_budget'):
        raise RuntimeError('campaign did not finish cleanly')
    final=Path(terminal['final_adapter'])
    command=[str(BASE_PYTHON),'-u',str(ROOT/'bundle/rlvr/run_rlvr_matched_dev32_20260922.py'),
             '--bundle',str(ROOT/'bundle'),'--output',str(work/'dev32'),
             '--adapter',str(final),'--seconds','3600']
    write(ROOT/'EVALUATION_COMMAND.json',command)
    status('evaluating_dev32',completed_updates=terminal['completed_updates'],adapter=str(final))
    with (ROOT/'evaluation.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    result=read(work/'dev32/RESULT.json')
    if result['status']!='complete':raise RuntimeError('matched evaluation did not finish')
    status('campaign_and_evaluation_completed',completed_updates=terminal['completed_updates'],
           evaluation=str(work/'dev32/RESULT.json'),promotion_claimed=False)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        status('failed',error=repr(error))
        raise
