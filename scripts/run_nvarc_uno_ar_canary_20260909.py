#!/usr/bin/env python3
"""Synthetic, offline HF vs Nano-Uno AR compatibility check; no diffusion/TTT."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path('/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908')
OUT = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_ar_canary_20260909_retry2')
MODEL = Path('/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle')
sys.path.insert(0, str(BASE))
from ar_control import run_benchmark_queue as q
from ar_control.run_ar_control import validate_source


def prompts():
    def message(role, grid):
        return [14, role, 10] + grid + [15, 10]
    return [message(11, g) + message(12, g) + message(11, query) + [14, 12, 10]
            for g, query in [([1, 2, 10, 3, 4], [5, 6, 10, 7, 8]),
                             ([0, 1, 0, 10, 1, 1, 1], [2, 0, 2, 10, 0, 2, 0])]]


def normalized(ids):
    return ids[:ids.index(15)] if 15 in ids else ids


def child(arm):
    import torch
    torch.manual_seed(20260909)
    torch.cuda.manual_seed_all(20260909)
    started = time.perf_counter()
    if arm == 'hf':
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(str(MODEL), local_files_only=True,
                 torch_dtype=torch.bfloat16,
                 attn_implementation='flash_attention_2').to('cuda:0').eval()
        torch.cuda.synchronize()
        ready = time.perf_counter()
        outputs = []
        with torch.inference_mode():
            for p in prompts():
                inp = torch.tensor([p], device='cuda')
                ids = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp),
                        max_new_tokens=64, do_sample=False, eos_token_id=15,
                        pad_token_id=13, use_cache=True)[0, len(p):].tolist()
                outputs.append({'token_ids': ids})
        torch.cuda.synchronize()
        metrics = {'elapsed_seconds': time.perf_counter() - ready,
                   'load_seconds': ready - started}
    else:
        sys.path.insert(0, str(BASE / 'source'))
        from ar_control.ar_decoder import install_model_runner_decoder
        from ar_control.cpu_weight_loader import install_cpu_weight_staging
        from generation import generate
        from nano_vllm_uno import SamplingParams
        install_cpu_weight_staging()
        params = SamplingParams(temperature=0.0, top_k=None, top_p=None, max_tokens=64,
                    stop_token_ids=[15], mask_token_id=13, noise_mode='random_uniform',
                    diffusion_block_size=1)
        with install_model_runner_decoder(source_root=BASE / 'source'):
            outputs, metrics = generate(prompts(), params, model=str(MODEL),
                tokenizer_path=str(MODEL), request_max_tokens=[64, 64], use_tqdm=False,
                hf_local_files_only=True, max_num_seqs=1, max_model_len=512,
                max_num_batched_tokens=512, gpu_memory_utilization=0.6,
                attention_backend='fa2', max_diffusion_block_size=1,
                cuda_graph_block_sizes=[1], tensor_parallel_size=1)
    q.atomic_json(OUT / f'{arm}.json', dict(arm=arm, status='complete', outputs=outputs,
        normalized_token_ids=[normalized(o['token_ids']) for o in outputs], metrics=metrics,
        total_seconds=time.perf_counter() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        torch_version=torch.__version__, model=str(MODEL), prompt_ids=prompts(),
        diffusion_adapter_active=False, ttt=False, official_score=None))


def main():
    if len(sys.argv) > 1:
        child(sys.argv[1])
        return
    q._require_8t_mounted()
    OUT.mkdir(exist_ok=False)
    status = dict(status='preflight', pid=os.getpid(), started_unix=time.time(),
                  scope='Synthetic grid-token inference compatibility; no ARC score or diffusion speed claim')
    q.atomic_json(OUT / 'STATUS.json', status)
    try:
        source = validate_source()
        index = json.loads((MODEL / 'model.safetensors.index.json').read_text())
        files = sorted(set(index['weight_map'].values()) | {'config.json', 'tokenizer.json',
                        'tokenizer_config.json', 'model.safetensors.index.json'})
        bindings = {name: q.sha256_file(MODEL / name) for name in files}
        q.atomic_json(OUT / 'PLAN.json', dict(model=str(MODEL), model_files_sha256=bindings,
             source=source, script_sha256=q.sha256_file(Path(__file__)), prompts=prompts(),
             seed=20260909, max_new_tokens=64, concurrency=1, dtype='bfloat16',
             attention='flash_attention_2', arms=['hf','nano'], query_answers_used=False,
             scope=status['scope'], stop_token_id=15,
             comparison='Exact output tokens before first EOS; raw outputs retained'))
        with q.owned_lock(q.DEFAULT_GPU_LOCK_PATH, require_8t=False):
            for arm in ('hf', 'nano'):
                q.wait_for_empty_gpu(wait_seconds=30)
                status.update(status='running', stage=arm)
                q.atomic_json(OUT / 'STATUS.json', status)
                with (OUT / f'{arm}.log').open('w') as log:
                    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), arm],
                                            stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'{arm} exited {result.returncode}; see preserved log')
        hf = json.loads((OUT / 'hf.json').read_text())
        nano = json.loads((OUT / 'nano.json').read_text())
        exact = [a == b for a, b in zip(hf['normalized_token_ids'], nano['normalized_token_ids'])]
        status.update(status='complete', exact_match=exact, finished_unix=time.time())
    except Exception as exc:
        status.update(status='failed', error=str(exc), finished_unix=time.time())
        raise
    finally:
        q.atomic_json(OUT / 'STATUS.json', status)


if __name__ == '__main__':
    main()
