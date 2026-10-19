#!/usr/bin/env python3
"""Validate candidate LoRA gradients and complete 65K backward before ARC2 RL."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time


def write(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def request(total_tokens: int, generated_tokens: int) -> dict:
    rng = random.Random(20260923 + total_tokens)
    tokens = [rng.randrange(100, 10000) for _ in range(total_tokens)]
    return {'prompt_token_ids': tokens[:-generated_tokens], 'gen_token_ids': tokens[-generated_tokens:]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--context-tokens', type=int, default=65536)
    parser.add_argument('--initial-adapter', type=Path)
    parser.add_argument('--optimizer-step', action='store_true',
                        help='run one synthetic full-context AdamW step for capacity only')
    args = parser.parse_args()
    if args.context_tokens != 65536:
        parser.error('acceptance requires the complete 65,536-token context')
    args.output.mkdir(exist_ok=False)
    if not (args.model/'config.json').is_file():
        raise FileNotFoundError(args.model/'config.json')
    started = time.time()
    write(args.output/'PLAN.json', {'model': str(args.model), 'context_tokens': args.context_tokens,
        'lora_rank': 8, 'lora_alpha': 16,
        'target_modules': ['q_proj','k_proj','v_proj','o_proj','in_proj_qkv','in_proj_z',
                           'in_proj_b','in_proj_a','out_proj'],
        'training_labels_used': False, 'query_labels_used': False,
        'initial_adapter': str(args.initial_adapter) if args.initial_adapter else None,
        'optimizer_step_requested':args.optimizer_step,
        'optimizer_steps': 0, 'started_unix': started})
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM
        from rlvr_harness_adaptation_update import response_logprobs
        from rlvr_training_kernels import configure_training_kernels

        torch.set_num_threads(4)
        torch.manual_seed(20260923)
        write(args.output/'STATUS.json', {'phase':'loading_model', 'observed_unix':time.time()})
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
            device_map='cuda:0', local_files_only=True, trust_remote_code=False)
        if args.initial_adapter:
            if not (args.initial_adapter/'adapter_model.safetensors').is_file():
                raise FileNotFoundError(args.initial_adapter/'adapter_model.safetensors')
            model = PeftModel.from_pretrained(model,args.initial_adapter,is_trainable=True)
        else:
            config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
                task_type='CAUSAL_LM', target_modules=json.loads((args.output/'PLAN.json').read_text())['target_modules'])
            model = get_peft_model(model, config)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.dropout._DropoutNd):
                layer.p = 0.0
        trainable = [(name, tensor) for name, tensor in model.named_parameters() if tensor.requires_grad]
        if not trainable or any('lora_' not in name for name, _ in trainable):
            raise RuntimeError('only LoRA parameters may require gradients')
        model.train()
        adapter = args.output/'initial_adapter'
        model.save_pretrained(adapter)
        adapter_sha = sha(adapter/'adapter_model.safetensors')
        if args.initial_adapter and adapter_sha != sha(args.initial_adapter/'adapter_model.safetensors'):
            raise RuntimeError('loaded adapter does not match parent on-disk adapter')
        write(args.output/'MODEL_READY.json', {'adapter_sha256':adapter_sha,
            'trainable_parameters':sum(p.numel() for _, p in trainable),
            'allocated_bytes':torch.cuda.memory_allocated(),
            'reserved_bytes':torch.cuda.memory_reserved(),
            'observed_unix':time.time()})

        def probe(name: str, sequence: dict, *, retain_gradients: bool) -> tuple:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            write(args.output/'STATUS.json', {'phase':name,'observed_unix':time.time()})
            began = time.monotonic()
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                logp = response_logprobs(model, sequence, gradients=True)
                loss = -logp.mean()
            loss.backward()
            torch.cuda.synchronize()
            vectors = []
            squared = 0.0
            for label, parameter in trainable:
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise RuntimeError('absent/nonfinite gradient: '+label)
                grad = parameter.grad.detach().float().cpu()
                squared += float(grad.square().sum())
                if retain_gradients:
                    vectors.append(grad.flatten())
            if squared <= 0 or not torch.isfinite(logp).all():
                raise RuntimeError('nonfinite or zero-gradient probe')
            row = {'name':name, 'tokens':len(sequence['prompt_token_ids'])+len(sequence['gen_token_ids']),
                'generated_tokens':len(sequence['gen_token_ids']),
                'elapsed_seconds':time.monotonic()-began,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'gradient_norm':squared**.5,'loss':float(loss.detach())}
            write(args.output/(name.upper()+'.json'),row)
            print(row,flush=True)
            return logp.detach().float().cpu(), torch.cat(vectors) if retain_gradients else None

        parity={}
        for name, sequence in (('short',request(512,128)),
                               ('moe_chunk_boundary',request(2304,32))):
            configure_training_kernels(model,'torch_full')
            reference, reference_grad = probe('torch_full_'+name,sequence,retain_gradients=True)
            configure_training_kernels(model,'torch_segmented')
            candidate, candidate_grad = probe('torch_segmented_'+name,sequence,retain_gradients=True)
            diff=(reference-candidate).abs()
            reference_64, candidate_64 = reference_grad.double(), candidate_grad.double()
            reference_norm, candidate_norm = reference_64.norm(), candidate_64.norm()
            cosine=float(torch.dot(reference_64, candidate_64)/(reference_norm*candidate_norm))
            norm_ratio=float(candidate_norm/reference_norm)
            row={'logprob_mean_abs':float(diff.mean()),'logprob_max_abs':float(diff.max()),
                 'gradient_cosine':cosine,'gradient_norm_ratio':norm_ratio}
            parity[name]=row
            if row['logprob_mean_abs']>.05 or row['logprob_max_abs']>.5 or cosine<.98 or not .8<norm_ratio<1.2:
                raise RuntimeError('model-gradient parity gate failed: '+str({name:row}))
            del reference_grad,candidate_grad
        write(args.output/'PARITY.json',parity)
        capacity = request(args.context_tokens,128)
        probe('torch_segmented_full_65536',capacity,retain_gradients=False)
        if sha(adapter/'adapter_model.safetensors')!=adapter_sha:
            raise RuntimeError('adapter changed during no-update acceptance')
        step_receipt = None
        if args.optimizer_step:
            optimizer = torch.optim.AdamW([parameter for _, parameter in trainable],
                                          lr=1e-5,weight_decay=0.0)
            write(args.output/'STATUS.json',{'phase':'optimizer_step','observed_unix':time.time()})
            optimizer.step()
            if any(not torch.isfinite(parameter).all() for _,parameter in trainable):
                raise RuntimeError('nonfinite adapter after optimizer step')
            if any(not torch.isfinite(state_tensor).all()
                   for state in optimizer.state.values() for state_tensor in state.values()
                   if torch.is_tensor(state_tensor)):
                raise RuntimeError('nonfinite optimizer state')
            updated=args.output/'updated_adapter'
            model.save_pretrained(updated)
            updated_sha=sha(updated/'adapter_model.safetensors')
            if updated_sha==adapter_sha:
                raise RuntimeError('optimizer step did not change adapter')
            optimizer_file=args.output/'optimizer.pt'
            torch.save(optimizer.state_dict(),optimizer_file)
            step_receipt={'status':'diagnostic_only','optimizer_steps':1,
                'parent_adapter_sha256':adapter_sha,'updated_adapter_sha256':updated_sha,
                'optimizer_sha256':sha(optimizer_file),
                'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
            write(args.output/'OPTIMIZER_STEP.json',step_receipt)
        write(args.output/'RESULT.json', {'status':'PASS','model':str(args.model),
            'adapter_sha256':adapter_sha,'parity':parity,'full_context_gradient':True,
            'optimizer_steps':1 if args.optimizer_step else 0,
            'optimizer_step_receipt':step_receipt,
            'elapsed_seconds':time.time()-started})
        write(args.output/'STATUS.json', {'phase':'completed','observed_unix':time.time()})
        return 0
    except BaseException as error:
        write(args.output/'STATUS.json', {'phase':'failed','error':repr(error),'observed_unix':time.time()})
        raise


if __name__=='__main__':
    raise SystemExit(main())
