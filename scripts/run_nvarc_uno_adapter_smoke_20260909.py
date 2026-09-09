#!/usr/bin/env python3
"""Load a trained 4B proposal adapter in Uno; compare two synthetic AR outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import os

import run_nvarc_uno_ar_canary_20260909 as ar
q=ar.q

def child(args):
    import torch
    torch.manual_seed(20260909)
    torch.cuda.manual_seed_all(20260909)
    sys.path.insert(0,str(ar.BASE/'source'))
    from ar_control.cpu_weight_loader import install_cpu_weight_staging
    from ar_control.ar_decoder import install_model_runner_decoder
    from generation import generate
    from nano_vllm_uno import SamplingParams
    from contextlib import nullcontext
    install_cpu_weight_staging()
    block=1 if args.arm=='ar' else 4
    params=SamplingParams(temperature=0.0,top_k=None,top_p=None,max_tokens=64,
        stop_token_ids=[15],mask_token_id=13,noise_mode='random_uniform',diffusion_block_size=block)
    context=install_model_runner_decoder(source_root=ar.BASE/'source') if args.arm=='ar' else nullcontext()
    started=time.perf_counter()
    with context:
        outputs,metrics=generate(ar.prompts(),params,model=str(ar.MODEL),tokenizer_path=str(ar.MODEL),
            request_max_tokens=[64,64],use_tqdm=False,hf_local_files_only=True,
            max_num_seqs=1,max_model_len=512,max_num_batched_tokens=512,
            gpu_memory_utilization=.6,attention_backend='fa2',max_diffusion_block_size=block,
            cuda_graph_block_sizes=[block],tensor_parallel_size=1,
            **({'gated_lora_path':str(args.adapter)} if args.arm=='uno' else {}))
    q.atomic_json(args.output/f'{args.arm}.json',dict(status='complete',arm=args.arm,
        outputs=outputs,normalized_token_ids=[ar.normalized(o['token_ids']) for o in outputs],
        metrics=metrics,startup_inclusive_seconds=time.perf_counter()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),adapter_active=args.arm=='uno'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adapter',type=Path,default=Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_bf16_canary_20260909/adapter'))
    p.add_argument('--output',type=Path,default=Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_adapter_smoke_20260909'))
    p.add_argument('--arm',choices=['ar','uno'])
    args=p.parse_args()
    if args.arm: return child(args)
    q._require_8t_mounted()
    training=json.loads((args.adapter.parent/'canary_result.json').read_text())
    if training.get('status')!='complete_training_runtime_load_pending':
        raise RuntimeError('Training export must have a successful terminal result before adapter smoke')
    for name in ('adapter_config.json','adapter_model.safetensors'):
        if not (args.adapter/name).is_file(): raise FileNotFoundError(args.adapter/name)
    args.output.mkdir(exist_ok=False)
    state=dict(status='preflight',pid=os.getpid(),started_unix=time.time(),scope='Two synthetic prompts; no ARC score or throughput claim')
    q.atomic_json(args.output/'STATUS.json',state)
    try:
        source=ar.validate_source()
        config=json.loads((args.adapter/'adapter_config.json').read_text())
        q.atomic_json(args.output/'PLAN.json',dict(adapter=str(args.adapter),adapter_sha256={n:q.sha256_file(args.adapter/n) for n in ('adapter_config.json','adapter_model.safetensors')},adapter_config=config,model=str(ar.MODEL),source=source,script_sha256=q.sha256_file(Path(__file__)),prompts=ar.prompts(),seed=20260909,concurrency=1,max_new_tokens=64,synthetic_only=True))
        with q.owned_lock(q.DEFAULT_GPU_LOCK_PATH,require_8t=False):
            for arm in ('ar','uno'):
                q.wait_for_empty_gpu(wait_seconds=30)
                state.update(status='running',stage=arm);q.atomic_json(args.output/'STATUS.json',state)
                with (args.output/f'{arm}.log').open('w') as log:
                    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--adapter',str(args.adapter),'--output',str(args.output),'--arm',arm],stdout=log,stderr=subprocess.STDOUT)
                if result.returncode: raise RuntimeError(f'{arm} exited {result.returncode}; inspect {arm}.log')
        control=json.loads((args.output/'ar.json').read_text())
        treatment=json.loads((args.output/'uno.json').read_text())
        state.update(status='complete',exact_match=[a==b for a,b in zip(control['normalized_token_ids'],treatment['normalized_token_ids'],strict=True)],finished_unix=time.time(),adapter_engine_load_verified=True)
    except Exception as exc:
        state.update(status='failed',error=str(exc),finished_unix=time.time())
        raise
    finally: q.atomic_json(args.output/'STATUS.json',state)

if __name__=='__main__':main()
