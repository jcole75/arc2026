#!/usr/bin/env python3
"""Root-owned prefill diagnostic; no generation, fitting, or query outputs."""
import gc
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import run_nvarc_uno_full4b_teacher_equivalence_20260909 as gate

ROOT = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_base_prefill_probe_20260909')
REFERENCE = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909_r2')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rounded_add_rms(self, x, residual):
    # Isolated diagnostic of HF's BF16 residual-add-before-normalization.
    dtype = x.dtype
    residual = (x.float() + residual.float()).to(dtype)
    values = residual.float()
    values = values * (values.pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
    return values.to(dtype) * self.weight, residual


def main():
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    if (ROOT / 'STARTED.json').exists():
        raise RuntimeError('Refusing to overwrite a started diagnostic')
    plan = json.loads((REFERENCE / 'PLAN.json').read_text())
    gate.validate_source(Path(plan['uno_source']['source_root']), Path(plan['uno_source']['manifest_path']))
    model_path = Path(plan['model']['path'])
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    prompts = json.loads((REFERENCE / 'PROMPTS.json').read_text())
    assert prompts['query_outputs_included'] is False
    rows = [(p['name'], tokenizer.encode(p['text'], add_special_tokens=False)) for p in prompts['prompts']]
    gate.atomic_json(ROOT / 'STARTED.json', {
        'started_unix': time.time(), 'script_sha256': digest(__file__),
        'gate_script_sha256': digest(gate.__file__), 'prompt_file_sha256': digest(REFERENCE / 'PROMPTS.json'),
        'model_path': str(model_path), 'model_config_sha256': digest(model_path / 'config.json'),
        'source_manifest_sha256': digest(plan['uno_source']['manifest_path']),
        'exact_prompt_tokens': rows, 'query_outputs_read': False,
        'scope': 'Base prefill numerical isolation; no adapter, generation, score or throughput claim',
    })
    results = {}
    def persist():
        gate.atomic_json(ROOT / 'PREFILLS.json', results)
    for backend in ('sdpa', 'flash_attention_2', 'eager'):
        print('HF', backend, flush=True)
        model = Qwen3ForCausalLM.from_pretrained(str(model_path), local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation=backend).to('cuda').eval()
        results['hf_' + backend] = {name: gate.hf_logits(model, ids).tolist() for name, ids in rows}
        persist()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    sys.path.insert(0, plan['uno_source']['source_root'])
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.layers.layernorm import RMSNorm
    from nano_vllm_uno.utils.context import reset_context
    original = RMSNorm.add_rms_forward
    runner = ModelRunner(gate.runner_config(model_path, max(len(ids) for _, ids in rows), 1024, teacher=None), 0, [])
    try:
        for variant in ('original', 'rounded_residual'):
            print('Uno', variant, flush=True)
            RMSNorm.add_rms_forward = original if variant == 'original' else rounded_add_rms
            results['uno_' + variant] = {name: gate.runtime_prefill(runner, Sequence, reset_context, ids, 1024).tolist() for name, ids in rows}
            persist()
    finally:
        RMSNorm.add_rms_forward = original
        runner.exit()
    comparisons = []
    for left, right in itertools.combinations(results, 2):
        for name, _ in rows:
            a, b = (torch.tensor(results[k][name], dtype=torch.float64) for k in (left, right))
            pa, pb = a.softmax(-1), b.softmax(-1)
            comparisons.append({'left': left, 'right': right, 'prompt': name,
                'max_abs_logit_error': float((a-b).abs().max()),
                'max_abs_probability_error': float((pa-pb).abs().max()),
                'total_variation': float((pa-pb).abs().sum()/2),
                'argmax_equal': int(a.argmax()) == int(b.argmax()),
                'left_margin': float(a.topk(2).values.diff().abs()[0]),
                'right_margin': float(b.topk(2).values.diff().abs()[0])})
    gate.atomic_json(ROOT / 'RESULT.json', {'status': 'complete', 'finished_unix': time.time(),
        'scope': 'Numerical diagnostic only; original teacher gate remains failed',
        'comparisons': comparisons, 'prefills_sha256': digest(ROOT / 'PREFILLS.json')})
    print('DONE', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        gate.atomic_json(ROOT / 'ERROR.json', {'status': 'failed', 'finished_unix': time.time(), 'error': repr(exc)})
        raise
