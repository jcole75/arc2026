#!/usr/bin/env python3
"""Wait for the owned training boundary and run the isolated kernel acceptance test."""
import fcntl
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_runtime_fast_20260922')
PREDECESSOR = Path('/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r27_20260922/work/campaign')
SETUP = Path('/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1')


def state(phase, **extra):
    value = {'phase': phase, 'observed_unix': time.time(), **extra}
    temp = ROOT/'STATUS.json.tmp'
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(ROOT/'STATUS.json')
    print(json.dumps(value), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--kernel-profile', choices=['torch_full','torch_segmented','delta_fp32_tf32x3'], default='torch_full')
    args=parser.parse_args()
    if args.attempt < 1:raise ValueError('attempt must be positive')
    label='acceptance' if args.attempt==1 else f'acceptance_{args.attempt}'
    state('waiting_for_completed_training_boundary')
    while not (PREDECESSOR/'TERMINAL').exists():
        time.sleep(5)
    with (SETUP/'gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'], text=True)
        if active.strip():
            raise RuntimeError('unowned GPU process after boundary: '+active)
        python = SETUP/'venv-lego/bin/python' if args.kernel_profile in ('torch_full','torch_segmented') else ROOT/'venv/bin/python'
        command = [str(python), '-u',
            str(ROOT/'probe_source/benchmark_rlvr_fast_runtime_20260922.py'),
            '--group', '/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r27_20260922/work/smoke/group_000/GROUP.json',
            '--adapter', '/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r26_20260922/work/campaign/update_063/policy_adapter',
            '--output', str(ROOT/label), '--kernel-profile',args.kernel_profile]
        (ROOT/f'PROBE_COMMAND_{args.attempt}.json').write_text(json.dumps(command,indent=2)+'\n')
        state('testing_full_context', kernel_profile=args.kernel_profile)
        environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
            TRITON_F32_DEFAULT='tf32x3',
            TRITON_CACHE_DIR=str(ROOT/'triton_cache'))
        with (ROOT/f'{label}.log').open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
            try:
                code = process.wait(timeout=7200)
                if code:
                    raise RuntimeError(f'acceptance subprocess failed: {code}')
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
        result = json.loads((ROOT/label/'RESULT.json').read_text())
        if result['status'] != 'PASS' or not result['adapter_unchanged']:
            raise RuntimeError('acceptance evidence incomplete')
    state('passed', result=str(ROOT/label/'RESULT.json'))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        state('failed', error=repr(error))
        raise
