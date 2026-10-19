#!/usr/bin/env python3
"""Compare kernel probabilities/gradients and exercise full-context backprop.

Uses frozen training captures; never updates an adapter or optimizer.
"""
from __future__ import annotations
import argparse
import contextlib
import gc
import time
from pathlib import Path


@contextlib.contextmanager
def torch_fallback(model, components=('delta', 'conv', 'norm')):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    changed = []
    for layer in model.modules():
        if not isinstance(layer, q.Qwen3_5GatedDeltaNet):
            continue
        changed.append((layer, layer.chunk_gated_delta_rule, layer.causal_conv1d_fn, layer.norm))
        norm = q.Qwen3_5RMSNormGated(layer.head_v_dim, eps=layer.layer_norm_epsilon)
        norm.weight = layer.norm.weight
        if 'delta' in components:layer.chunk_gated_delta_rule = q.torch_chunk_gated_delta_rule
        if 'delta_external_norm' in components or 'delta_fp32' in components:
            fast_delta = layer.chunk_gated_delta_rule
            fp32 = 'delta_fp32' in components
            def matched_delta(query, key, value, *, _fast=fast_delta, _fp32=fp32, **kwargs):
                dtype = query.dtype
                if kwargs.pop('use_qk_l2norm_in_kernel', False):
                    query, key = q.l2norm(query, eps=1e-6), q.l2norm(key, eps=1e-6)
                if _fp32:
                    query, key, value = query.float(), key.float(), value.float()
                    kwargs['beta'] = kwargs['beta'].float()
                output, state = _fast(query, key, value, use_qk_l2norm_in_kernel=False, **kwargs)
                return output.to(dtype), state
            layer.chunk_gated_delta_rule = matched_delta
        if 'conv' in components:layer.causal_conv1d_fn = None
        if 'norm' in components:layer.norm = norm
    try:
        yield
    finally:
        for layer, chunk, conv, norm in changed:
            layer.chunk_gated_delta_rule, layer.causal_conv1d_fn, layer.norm = chunk, conv, norm


def main():
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from rlvr_core import MODEL, digest, read_json, write_json
    from rlvr_harness_adaptation_update import response_logprobs, training_runtime
    from rlvr_training_kernels import configure_kernel_environment, configure_training_kernels

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--diagnose-components', action='store_true')
    parser.add_argument('--diagnose-rounding', action='store_true')
    parser.add_argument('--diagnose-ieee', action='store_true')
    parser.add_argument('--diagnose-tf32x3', action='store_true')
    parser.add_argument('--kernel-profile', choices=['native','torch_full','torch_segmented','delta_fp32_tf32x3'], default='native')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    group = read_json(args.group)
    if digest(args.adapter/'adapter_model.safetensors') != group['identity']['policy_sha256']:
        raise ValueError('probe actor does not match frozen captures')
    configure_kernel_environment(args.kernel_profile)
    runtime = training_runtime(require_fast=args.kernel_profile not in ('torch_full','torch_segmented'))
    if args.diagnose_ieee or args.diagnose_tf32x3:
        import triton.language as tl
        import fla.ops.gated_delta_rule.chunk_fwd as chunk_fwd
        chunk_fwd.SOLVE_TRIL_DOT_PRECISION = tl.constexpr('tf32x3' if args.diagnose_tf32x3 else 'ieee')
    write_json(args.output/'RUNTIME.json', runtime)
    requests = [r for e in group['episodes'] if e.get('valid') for r in e['requests']]
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
        device_map='cuda:0', local_files_only=True)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    runtime['kernel_profile'] = configure_training_kernels(model, args.kernel_profile)
    runtime['kernel_source_sha256'] = digest(Path(__file__).with_name('rlvr_training_kernels.py'))
    write_json(args.output/'RUNTIME.json', runtime)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.p = 0
    model.train()
    results = []

    def probe(name, request, fallback=False, keep_gradients=False, fallback_components=None):
        write_json(args.output/'STATUS.json', {'phase': name, 'observed_unix': time.time()})
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        mode = torch_fallback(model, fallback_components if fallback_components is not None else ('delta','conv','norm')) if fallback else contextlib.nullcontext()
        with mode:
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                logp = response_logprobs(model, request, gradients=True)
                loss = -logp.mean()
            loss.backward()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        gradients = {}
        squares = 0.0
        for key, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.grad is not None:
                if not torch.isfinite(parameter.grad).all():
                    raise RuntimeError('nonfinite gradient: '+key)
                value = parameter.grad.detach().float().cpu()
                squares += float(value.square().sum())
                if keep_gradients:
                    gradients[key] = value
        row = {'name': name, 'seconds': elapsed,
               'prompt_tokens': len(request['prompt_token_ids']),
               'generated_tokens': len(request['gen_token_ids']),
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
               'gradient_norm': squares ** .5, 'loss': float(loss.detach())}
        if not squares > 0:
            raise RuntimeError('zero probe gradient')
        results.append(row)
        write_json(args.output/'PROBES.json', results)
        print(row, flush=True)
        return logp.detach().float().cpu(), gradients

    # A real causal prefix with unchanged positions, tokens and context.
    parity = dict(requests[0])
    parity['gen_token_ids'] = parity['gen_token_ids'][:128]
    slow, slow_grad = probe('torch_parity', parity, fallback=True, keep_gradients=True)
    if args.diagnose_components or args.diagnose_rounding or args.diagnose_ieee or args.diagnose_tf32x3:
        comparisons=[]
        modes = [('torch_repeat',('delta','conv','norm')),
            ('fast_conv_only',('delta','norm')),('fast_norm_only',('delta','conv')),
            ('fast_delta_only',('conv','norm'))]
        if args.diagnose_rounding:
            modes = [('fast_delta_external_norm', ('conv','norm','delta_external_norm')),
                     ('fast_delta_fp32', ('conv','norm','delta_fp32'))]
        if args.diagnose_ieee:
            modes = [('fast_delta_fp32_ieee', ('conv','norm','delta_fp32'))]
        if args.diagnose_tf32x3:
            modes = [('fast_delta_fp32_tf32x3', ('conv','norm','delta_fp32'))]
        for name, components in modes:
            current, gradients=probe(name,parity,fallback=True,keep_gradients=True,fallback_components=components)
            diff=(current-slow).abs()
            dot=sum(float((slow_grad[k]*gradients[k]).sum()) for k in slow_grad)
            norm_s=sum(float(x.square().sum()) for x in slow_grad.values())**.5
            norm_f=sum(float(x.square().sum()) for x in gradients.values())**.5
            comparisons.append({'mode':name,'logprob_mean_abs':float(diff.mean()),
                'logprob_max_abs':float(diff.max()),'gradient_cosine':dot/(norm_s*norm_f),
                'gradient_norm_ratio':norm_f/norm_s})
            write_json(args.output/'COMPONENTS.json',comparisons)
            del gradients
        write_json(args.output/'RESULT.json',{'status':'diagnostic_only','comparisons':comparisons,'optimizer_steps':0})
        return 0
    fast, fast_grad = probe('candidate_parity_compile', parity, keep_gradients=True)
    difference = (fast-slow).abs()
    dot = sum(float((slow_grad[k]*fast_grad[k]).sum()) for k in slow_grad)
    norm_s = sum(float(x.square().sum()) for x in slow_grad.values()) ** .5
    norm_f = sum(float(x.square().sum()) for x in fast_grad.values()) ** .5
    cosine = dot / (norm_s*norm_f)
    parity_result = {'logprob_mean_abs': float(difference.mean()),
                     'logprob_max_abs': float(difference.max()),
                     'gradient_cosine': cosine, 'gradient_norm_ratio': norm_f/norm_s}
    write_json(args.output/'PARITY.json', parity_result)
    if parity_result['logprob_mean_abs'] > .05 or parity_result['logprob_max_abs'] > .5 or cosine < .98 or not .8 < norm_f/norm_s < 1.2:
        raise RuntimeError('kernel parity gate failed: '+str(parity_result))
    del slow_grad, fast_grad
    probe('candidate_parity_warm', parity)
    longest = max(requests, key=lambda r: len(r['prompt_token_ids'])+len(r['gen_token_ids']))
    probe('candidate_real_full_request', longest)
    # Capacity-only adversarial shape, never used as RL data or checkpoint input.
    capacity = dict(longest)
    count = len(capacity['gen_token_ids'])
    prompt_length = 65536-count
    original = capacity['prompt_token_ids']
    capacity['prompt_token_ids'] = (original * ((prompt_length+len(original)-1)//len(original)))[:prompt_length]
    probe('candidate_65536_capacity_only', capacity)
    write_json(args.output/'RESULT.json', {'status': 'PASS', 'runtime': runtime,
        'parity': parity_result, 'probes': results, 'adapter_unchanged':
        digest(args.adapter/'adapter_model.safetensors') == group['identity']['policy_sha256'],
        'optimizer_steps': 0})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
