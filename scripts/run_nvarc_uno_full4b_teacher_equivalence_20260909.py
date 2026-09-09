#!/usr/bin/env python3
"""Prepare or run the BF16 full-Qwen3-4B NVARC teacher-equivalence gate.

The GPU path is root-owned and intentionally disabled for this agent.  It
compares the same authentic train-only TTT adapter in HF and the frozen Uno
fork: base prefill, teacher prefill, and deterministic greedy completion.  Uno
loads the FP32 adapter and casts it to its BF16 activation dtype; the HF
reference records both that matched BF16-cast arithmetic and an FP32-adapter
arithmetic control.  No query/held-out output labels are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import gc
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909')
DEFAULT_SOURCE = Path('/media/jcole75/8T/arc2026-runs/uno_ttt_tiny_gpu_gate_20260909_r2/source')
DEFAULT_MANIFEST = DEFAULT_SOURCE.parent / 'SOURCE_MANIFEST.json'
DEFAULT_FIXTURE = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_gate_20260909_prepared_v2/TRAIN_ONLY_FIXTURES.json')
DEFAULT_MODEL = Path('/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle')
DEFAULT_ADAPTER = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_export_aa4ec2a5_20260909_shortipc/adapter')
TASK = 'aa4ec2a5'
MAX_NEW_TOKENS = 1024
LOGIT_TOLERANCE = 5e-2
MIN_TEACHER_EFFECT = 1e-4

class GateError(RuntimeError):
    pass

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str)
        f.write('\n')
        tmp = Path(f.name)
    tmp.replace(path)

def read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f'cannot read {label}: {path}: {exc}') from exc

def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise GateError(f'missing {label}: {path}')
    return path

def require_fresh(path: Path, label: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise GateError(f'refusing to overwrite non-empty {label}: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)

def grid_text(grid: list[list[int]]) -> str:
    return ''.join(''.join(str(int(x)) for x in row) + '\n' for row in grid).rstrip()

def arc_pair_text(pair: dict[str, Any]) -> str:
    return (f'<|im_start|>user\n{grid_text(pair["input"])}<|im_end|>'
            f'<|im_start|>assistant\n{grid_text(pair["output"])}<|im_end|>')

def query_text(grid: list[list[int]]) -> str:
    return f'<|im_start|>user\n{grid_text(grid)}<|im_end|><|im_start|>assistant\n'

def build_prompts(fixture_source: Path) -> tuple[list[dict[str, Any]], str]:
    rows = read_json(fixture_source, 'train-only fixtures')
    matches = [row for row in rows if isinstance(row, dict) and row.get('task_id') == TASK]
    if len(matches) != 1:
        raise GateError(f'expected one {TASK} fixture, got {len(matches)}')
    row = matches[0]
    support = row.get('support_train_pairs')
    held_out = row.get('held_out_train_input')
    if not isinstance(support, list) or not isinstance(held_out, list):
        raise GateError('fixture support/input shape invalid')
    if row.get('query_test_outputs_included') is not False:
        raise GateError('fixture does not declare query outputs excluded')
    prompts = []
    for indices in ([0, 1], [0], [1]):
        if any(index >= len(support) for index in indices):
            continue
        text = ''.join(arc_pair_text(support[index]) for index in indices) + query_text(held_out)
        prompts.append({'name': 'support_' + '_'.join(map(str, indices)), 'support_pair_indices': list(indices), 'text': text})
    if not prompts:
        raise GateError('no support-only prompts constructed')
    return prompts, sha256(fixture_source)

def validate_adapter(adapter: Path) -> dict[str, Any]:
    adapter = adapter.resolve()
    config_path = require_file(adapter / 'adapter_config.json', 'teacher adapter config')
    weights_path = require_file(adapter / 'adapter_model.safetensors', 'teacher adapter weights')
    receipt_path = require_file(adapter / 'EXPORT_RECEIPT.json', 'teacher export receipt')
    config = read_json(config_path, 'teacher adapter config')
    receipt = read_json(receipt_path, 'teacher export receipt')
    contract = receipt.get('adapter_contract', {})
    if receipt.get('schema') != 'nvarc-ttt-teacher-adapter-export-v1' or receipt.get('status') != 'complete':
        raise GateError('teacher adapter receipt is not a completed authentic export')
    if receipt.get('task_id') != TASK or receipt.get('query_outputs_read') is not False:
        raise GateError('teacher receipt task/query-label contract mismatch')
    expected = {'rank': 64, 'lora_alpha': 64.0, 'use_rslora': True, 'scaling': 8.0, 'layers': 36, 'tensor_count': 504}
    for key, value in expected.items():
        if contract.get(key) != value:
            raise GateError(f'teacher receipt contract mismatch {key}: {contract.get(key)!r} != {value!r}')
    if config.get('r') != 64 or float(config.get('lora_alpha')) != 64.0 or config.get('use_rslora') is not True:
        raise GateError('adapter_config rank/alpha/RS-LoRA mismatch')
    if set(config.get('target_modules') or []) != {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}:
        raise GateError('adapter_config target set mismatch')
    if receipt.get('files', {}).get('adapter_model.safetensors', {}).get('sha256') != sha256(weights_path):
        raise GateError('teacher adapter weights changed since export receipt')
    if receipt.get('files', {}).get('adapter_config.json', {}).get('sha256') != sha256(config_path):
        raise GateError('teacher adapter config changed since export receipt')
    if contract.get('dtype_counts') != {'torch.float32': 504}:
        raise GateError(f'expected FP32 exported adapter tensors, got {contract.get("dtype_counts")!r}')
    if int(receipt.get('training', {}).get('global_step', 0) or 0) <= 0:
        raise GateError('teacher receipt has no completed optimizer steps')
    if int(receipt.get('training', {}).get('lora_B_nonzero_elements', 0) or 0) <= 0:
        raise GateError('teacher receipt has no nonzero trained LoRA-B values')
    # Header-only key admission.  The full tensor file hash above is the
    # immutable byte binding; loading happens only in the GPU phase.
    from safetensors import safe_open
    with safe_open(str(weights_path), framework='pt', device='cpu') as handle:
        keys = set(handle.keys())
    expected_keys = set()
    for layer in range(36):
        for scope, targets in (('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')), ('mlp', ('gate_proj', 'up_proj', 'down_proj'))):
            for target in targets:
                for suffix in ('lora_A.weight', 'lora_B.weight'):
                    expected_keys.add(f'model.layers.{layer}.{scope}.{target}.{suffix}')
    if keys != expected_keys:
        # The runtime loader accepts base_model.model. prefixes, but this
        # export is normalized.  Accept the wrapper form only if it is exact.
        wrapped = {'base_model.model.' + key for key in expected_keys}
        if keys != wrapped:
            raise GateError(f'teacher adapter key set mismatch: {len(keys)} keys')
    return {'path': str(adapter), 'config_sha256': sha256(config_path), 'weights_sha256': sha256(weights_path), 'receipt_sha256': sha256(receipt_path), 'receipt': receipt, 'config': config, 'tensor_count': len(keys), 'exported_dtype': 'float32', 'runtime_expected_dtype': 'bfloat16'}

def validate_model(model: Path) -> dict[str, Any]:
    config = read_json(require_file(model / 'config.json', 'model config'), 'model config')
    if config.get('architectures') != ['Qwen3ForCausalLM'] or config.get('vocab_size') != 16 or int(config.get('num_hidden_layers', 0)) != 36:
        raise GateError('unexpected Qwen3-4B vocab/layer architecture')
    if config.get('torch_dtype') != 'bfloat16' or config.get('quantization_config') is not None:
        raise GateError('equivalence gate requires unquantized BF16 base')
    return {'path': str(model), 'config_sha256': sha256(model / 'config.json'), 'architecture': config['architectures'], 'vocab_size': config['vocab_size'], 'layers': config['num_hidden_layers'], 'dtype': config['torch_dtype'], 'quantization_config_present': False}

def validate_source(source: Path, manifest: Path) -> dict[str, Any]:
    # Reuse the exact frozen-source admission from the tiny gate without
    # importing CUDA or constructing a model.
    from run_nvarc_uno_tiny_gpu_correctness_gate_20260909 import validate_prepared
    return validate_prepared(source_root=source, manifest_path=manifest)

def prepare(root: Path, source: Path, manifest: Path, fixture: Path, model: Path, adapter: Path) -> None:
    require_fresh(root, 'equivalence run directory')
    root.mkdir(parents=True, exist_ok=True)
    source_info = validate_source(source, manifest)
    model_info = validate_model(model)
    adapter_info = validate_adapter(adapter)
    prompts, fixture_hash = build_prompts(fixture)
    atomic_json(root / 'PROMPTS.json', {'schema': 'nvarc-support-only-prompts-v1', 'task_id': TASK, 'query_outputs_included': False, 'fixture_sha256': fixture_hash, 'prompts': prompts})
    plan = {'schema': 'nvarc-uno-full4b-teacher-equivalence-plan-v1', 'status': 'prepared', 'gpu_launch_allowed': False, 'gpu_launch_owner': 'root', 'scope': 'BF16 full-Qwen3-4B same-teacher prefill and greedy sequence equality; no ARC score/throughput claim', 'task_id': TASK, 'model': model_info, 'teacher_adapter': adapter_info, 'support_only_fixture': {'source': str(fixture), 'sha256': fixture_hash, 'prompts_path': str(root / 'PROMPTS.json'), 'query_outputs_included': False}, 'uno_source': source_info, 'precision_contract': {'exported_adapter_dtype': 'float32', 'uno_loader_casts_to_activation_dtype': 'bfloat16', 'hf_cast_reference_dtype': 'bfloat16', 'hf_fp32_control_dtype': 'float32', 'acceptance_reference': 'HF additive teacher with adapter matrices explicitly cast to BF16, matching Uno storage'}, 'gate': {'prefill_prompts': len(prompts), 'max_new_tokens': MAX_NEW_TOKENS, 'logit_tolerance': LOGIT_TOLERANCE, 'min_teacher_effect': MIN_TEACHER_EFFECT, 'teacher_only_first': True, 'proposal_phase': 'not included; run only after teacher gate passes'}, 'runtime': {'attention_backend': 'fa2', 'enforce_eager': True, 'load_in_4bit': False, 'base_dtype': 'bfloat16', 'local_files_only': True, 'num_kvcache_blocks': 'computed from prompt/cap with safety margin', 'python': '/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python'}}
    atomic_json(root / 'PLAN.json', plan)
    atomic_json(root / 'STATUS.json', {'schema': 'nvarc-uno-full4b-teacher-equivalence-status-v1', 'status': 'prepared', 'prepared_unix': time.time(), 'gpu_launch_allowed': False, 'plan': str(root / 'PLAN.json')})
    script = Path(__file__).resolve()
    (root / 'LAUNCH_COMMAND.txt').write_text(f'/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python {script} --run --prepared-root {root}\n', encoding='utf-8')

def validate_prepared(root: Path) -> dict[str, Any]:
    plan = read_json(require_file(root / 'PLAN.json', 'equivalence plan'), 'equivalence plan')
    status = read_json(require_file(root / 'STATUS.json', 'equivalence status'), 'equivalence status')
    if plan.get('schema') != 'nvarc-uno-full4b-teacher-equivalence-plan-v1' or plan.get('gpu_launch_allowed') is not False:
        raise GateError('plan schema/admission mismatch')
    if status.get('status') not in {'prepared', 'running', 'complete', 'failed'}:
        raise GateError('invalid run status')
    prompts = read_json(require_file(root / 'PROMPTS.json', 'support-only prompts'), 'support-only prompts')
    if prompts.get('query_outputs_included') is not False or not prompts.get('prompts'):
        raise GateError('prompt bundle is not support-only')
    source = Path(plan['uno_source']['source_root']); manifest = Path(plan['uno_source']['manifest_path'])
    validate_source(source, manifest)
    validate_model(Path(plan['model']['path']))
    validate_adapter(Path(plan['teacher_adapter']['path']))
    if plan.get('support_only_fixture', {}).get('sha256') != prompts.get('fixture_sha256'):
        raise GateError('fixture/prompt provenance mismatch')
    return {'status': 'valid', 'prepared_root': str(root), 'task_id': TASK, 'prompt_count': len(prompts['prompts']), 'teacher_adapter': plan['teacher_adapter']['path'], 'source_manifest': plan['uno_source']['manifest_path']}

def _load_hf_teacher(model_path: Path, adapter: Path, precision: str):
    import torch
    import torch.nn.functional as F
    from transformers import Qwen3ForCausalLM
    model = Qwen3ForCausalLM.from_pretrained(str(model_path), local_files_only=True, torch_dtype=torch.bfloat16).to('cuda').eval()
    from safetensors import safe_open
    tensors = {}
    with safe_open(str(adapter / 'adapter_model.safetensors'), framework='pt', device='cpu') as handle:
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    handles = []
    for layer in range(36):
        for scope, targets in (('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')), ('mlp', ('gate_proj', 'up_proj', 'down_proj'))):
            for target in targets:
                prefix = f'model.layers.{layer}.{scope}.{target}'
                if prefix + '.lora_A.weight' not in tensors:
                    prefix = 'base_model.model.' + prefix
                A_cpu = tensors[prefix + '.lora_A.weight']; B_cpu = tensors[prefix + '.lora_B.weight']
                module = getattr(getattr(layer_module := model.model.layers[layer], scope), target)
                if precision == 'bf16':
                    A = A_cpu.to(device='cuda', dtype=torch.bfloat16); B = B_cpu.to(device='cuda', dtype=torch.bfloat16)
                elif precision == 'fp32':
                    A = A_cpu.to(device='cuda', dtype=torch.float32); B = B_cpu.to(device='cuda', dtype=torch.float32)
                else:
                    raise GateError(f'unknown HF adapter precision {precision}')
                def hook(mod, inputs, output, *, A=A, B=B, precision=precision):
                    del mod
                    x = inputs[0]
                    if precision == 'fp32':
                        delta = F.linear(F.linear(x.float(), A), B) * 8.0
                    else:
                        delta = F.linear(F.linear(x, A), B) * 8.0
                    return output + delta.to(dtype=output.dtype)
                handles.append(module.register_forward_hook(hook))
    return model, handles

def hf_logits(model, ids):
    import torch
    with torch.inference_mode():
        return model(input_ids=torch.tensor([ids], dtype=torch.long, device='cuda')).logits[0, -1].float().cpu()

def hf_greedy(model, ids, eos: int, max_new: int) -> tuple[list[int], bool]:
    import torch
    input_ids = torch.tensor([ids], dtype=torch.long, device='cuda')
    with torch.inference_mode():
        output = model.generate(input_ids=input_ids, do_sample=False, max_new_tokens=max_new, eos_token_id=eos, pad_token_id=eos, use_cache=True)
    generated = [int(x) for x in output[0, len(ids):].detach().cpu().tolist()]
    return generated, bool(generated and generated[-1] == eos)

def _hf_phase_binding(plan: dict[str, Any], prompt_ids: list[tuple[str, list[int]]], eos: int) -> dict[str, Any]:
    """Bind a resumable CPU reference receipt to the exact prepared inputs."""
    return {
        'model_path': plan['model']['path'],
        'model_config_sha256': plan['model']['config_sha256'],
        'adapter_path': plan['teacher_adapter']['path'],
        'adapter_config_sha256': plan['teacher_adapter']['config_sha256'],
        'adapter_weights_sha256': plan['teacher_adapter']['weights_sha256'],
        'adapter_receipt_sha256': plan['teacher_adapter']['receipt_sha256'],
        'prompt_names': [name for name, _ in prompt_ids],
        'prompt_token_lengths': [len(ids) for _, ids in prompt_ids],
        'eos_token_id': int(eos),
        'max_new_tokens': MAX_NEW_TOKENS,
    }

def _load_hf_phase_receipt(path: Path, binding: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = read_json(path, 'HF phase receipt')
    if payload.get('schema') != 'nvarc-uno-full4b-hf-phase-receipt-v1':
        raise GateError(f'unsupported HF phase receipt schema: {path}')
    for key, value in binding.items():
        if payload.get(key) != value:
            raise GateError(f'HF phase receipt binding mismatch for {key}: {path}')
    return payload

def _save_hf_phase_receipt(path: Path, binding: dict[str, Any], phases: dict[str, Any]) -> None:
    payload = {'schema': 'nvarc-uno-full4b-hf-phase-receipt-v1', **binding, 'phases': phases, 'updated_unix': time.time()}
    atomic_json(path, payload)

def _restore_prefills(torch, phase: dict[str, Any]) -> list[Any]:
    return [torch.tensor(values, dtype=torch.float32) for values in phase['prefills']]

def _restore_sequences(phase: dict[str, Any]) -> list[tuple[list[int], bool]]:
    return [(list(map(int, row['tokens'])), bool(row['complete'])) for row in phase['sequences']]

def runner_config(model: Path, prompt_max: int, max_new: int, *, teacher: Path | None):
    from nano_vllm_uno.config import Config
    required_blocks = math.ceil((prompt_max + max_new + 4) / 256) + 2
    block_size = 256
    max_model_len = min(8192, prompt_max + max_new + 16)
    return Config(str(model), hf_local_files_only=True, max_num_batched_tokens=max(1, prompt_max), max_num_seqs=1, max_model_len=max_model_len, gpu_memory_utilization=0.60, tensor_parallel_size=1, enforce_eager=True, attention_backend='fa2', teacher_lora_path=str(teacher) if teacher else None, max_diffusion_block_size=1, cuda_graph_block_sizes=[1], cuda_graph_batch_sizes=[1], kvcache_block_size=block_size, num_kvcache_blocks=max(8, required_blocks), torch_compile=False)

def _direct_sequence(Sequence, runner, ids: list[int], max_new: int):
    """Create the manually staged sequence with exactly the needed pages.

    The direct diagnostic bypasses Scheduler.allocate/reserve.  The old extra
    ``+1`` therefore made a 2600-token prompt ask for 16 table columns while
    BlockForwardWorkspace (max_model_len=3640) owns 15.  Keep one complete
    page for every token in prompt+cap and check the frozen workspace before
    touching CUDA staging.
    """
    block_size = 256
    table_blocks = math.ceil((len(ids) + max_new + 4) / block_size)
    capacity = int(getattr(runner.block_workspace, 'max_blocks_per_seq', 0))
    if capacity <= 0:
        raise GateError('Uno runner did not expose block workspace capacity')
    if table_blocks > capacity:
        raise GateError(
            f'direct sequence requires {table_blocks} block-table columns but '
            f'workspace capacity is {capacity} (max_model_len={runner.config.max_model_len})'
        )
    seq = Sequence(ids, max_completion_tokens=max_new)
    seq.block_table = list(range(table_blocks))
    return seq

def runtime_prefill(runner, Sequence, reset_context, ids: list[int], max_new: int):
    import torch
    seq = _direct_sequence(Sequence, runner, ids, max_new)
    input_ids, positions = runner.stage_prefill([seq])
    try:
        with torch.inference_mode():
            return runner.model.compute_logits(runner.model(input_ids, positions))[0].detach().float().cpu()
    finally:
        reset_context()

def runtime_greedy(runner, Sequence, SamplingParams, ids: list[int], eos: int, max_new: int):
    import torch
    seq = _direct_sequence(Sequence, runner, ids, max_new)
    params = SamplingParams(temperature=0.0, top_k=None, top_p=None, max_tokens=max_new, ignore_eos=False, stop_token_ids=[eos], diffusion_block_size=1)
    out = []
    first = runner.run([seq], True, params) or [[]]
    if first[0]: out.extend(int(x) for x in first[0])
    while len(out) < max_new and (not out or out[-1] != eos):
        step = runner.run([seq], False, params) or [[]]
        if not step[0]:
            break
        out.extend(int(x) for x in step[0])
    return out[:max_new], bool(out and out[-1] == eos), dict(seq.stats)

def run_gpu(root: Path) -> dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        raise GateError('GPU gate requires CUDA')
    plan = read_json(root / 'PLAN.json', 'plan')
    prompts_payload = read_json(root / 'PROMPTS.json', 'prompts')
    model_path = Path(plan['model']['path']); adapter = Path(plan['teacher_adapter']['path'])
    source = Path(plan['uno_source']['source_root']); sys.path.insert(0, str(source))
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.sampling_params import SamplingParams
    from nano_vllm_uno.utils.context import reset_context
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    prompt_ids = []
    for row in prompts_payload['prompts']:
        ids = tokenizer.encode(row['text'], add_special_tokens=False)
        prompt_ids.append((row['name'], ids))
    prompt_max = max(len(ids) for _, ids in prompt_ids)
    eos = int(getattr(tokenizer, 'eos_token_id', 15) or 15)
    phase_receipt_path = root / 'HF_PHASE_RECEIPT.json'
    phase_receipt = _load_hf_phase_receipt(
        phase_receipt_path,
        _hf_phase_binding(plan, prompt_ids, eos),
    )
    phases = dict(phase_receipt.get('phases', {}))
    hf_base = None; hf_cast = None; hf_fp32 = None; cast_handles = []; fp32_handles = []; base_runner = None; teacher_runner = None
    try:
        torch.manual_seed(20260909); torch.cuda.manual_seed_all(20260909)
        # Run each HF reference one at a time.  Three simultaneous 4B copies
        # exceed a 24 GB 3090 once Uno/workspace memory is included.
        from transformers import Qwen3ForCausalLM
        if 'base' in phases:
            hf_base_prefills = _restore_prefills(torch, phases['base'])
        else:
            hf_base = Qwen3ForCausalLM.from_pretrained(str(model_path), local_files_only=True, torch_dtype=torch.bfloat16).to('cuda').eval()
            hf_base_prefills = [hf_logits(hf_base, ids) for _, ids in prompt_ids]
            phases['base'] = {'prefills': [row.tolist() for row in hf_base_prefills]}
            _save_hf_phase_receipt(phase_receipt_path, _hf_phase_binding(plan, prompt_ids, eos), phases)
            del hf_base; hf_base = None; gc.collect(); torch.cuda.empty_cache()
        if 'cast' in phases:
            hf_cast_prefills = _restore_prefills(torch, phases['cast'])
            hf_cast_sequences = _restore_sequences(phases['cast'])
        else:
            hf_cast, cast_handles = _load_hf_teacher(model_path, adapter, 'bf16')
            hf_cast_prefills = [hf_logits(hf_cast, ids) for _, ids in prompt_ids]
            hf_cast_sequences = [hf_greedy(hf_cast, ids, eos, MAX_NEW_TOKENS) for _, ids in prompt_ids]
            phases['cast'] = {'prefills': [row.tolist() for row in hf_cast_prefills], 'sequences': [{'tokens': tokens, 'complete': complete} for tokens, complete in hf_cast_sequences]}
            _save_hf_phase_receipt(phase_receipt_path, _hf_phase_binding(plan, prompt_ids, eos), phases)
            for handle in cast_handles: handle.remove()
            cast_handles = []; del hf_cast; hf_cast = None; gc.collect(); torch.cuda.empty_cache()
        if 'fp32' in phases:
            hf_fp32_prefills = _restore_prefills(torch, phases['fp32'])
            hf_fp32_sequences = _restore_sequences(phases['fp32'])
        else:
            hf_fp32, fp32_handles = _load_hf_teacher(model_path, adapter, 'fp32')
            hf_fp32_prefills = [hf_logits(hf_fp32, ids) for _, ids in prompt_ids]
            hf_fp32_sequences = [hf_greedy(hf_fp32, ids, eos, MAX_NEW_TOKENS) for _, ids in prompt_ids]
            phases['fp32'] = {'prefills': [row.tolist() for row in hf_fp32_prefills], 'sequences': [{'tokens': tokens, 'complete': complete} for tokens, complete in hf_fp32_sequences]}
            _save_hf_phase_receipt(phase_receipt_path, _hf_phase_binding(plan, prompt_ids, eos), phases)
            for handle in fp32_handles: handle.remove()
            fp32_handles = []; del hf_fp32; hf_fp32 = None; gc.collect(); torch.cuda.empty_cache()
        base_runner = ModelRunner(runner_config(model_path, prompt_max, MAX_NEW_TOKENS, teacher=None), 0, [])
        base_prefills = [runtime_prefill(base_runner, Sequence, reset_context, ids, MAX_NEW_TOKENS) for _, ids in prompt_ids]
        base_runner.exit(); base_runner = None; gc.collect(); torch.cuda.empty_cache()
        teacher_runner = ModelRunner(runner_config(model_path, prompt_max, MAX_NEW_TOKENS, teacher=adapter), 0, [])
        runtime_teacher_info = []
        sample = teacher_runner.model.model.layers[0].self_attn.qkv_proj.teacher_lora_slices[0]
        runtime_storage_dtype = str(sample.lora_A.dtype)
        if runtime_storage_dtype != 'torch.bfloat16':
            raise GateError(f'Uno teacher adapter storage dtype is {runtime_storage_dtype}, expected BF16 cast')
        load_slice_count = sum(len(module.teacher_lora_slices) for module in teacher_runner.model.modules() if hasattr(module, 'teacher_lora_slices'))
        teacher_prefills = []
        teacher_sequences = []
        for (name, ids), base_runtime in zip(prompt_ids, base_prefills, strict=True):
            teacher_runtime = runtime_prefill(teacher_runner, Sequence, reset_context, ids, MAX_NEW_TOKENS)
            runtime_teacher_tokens, runtime_complete, runtime_stats = runtime_greedy(teacher_runner, Sequence, SamplingParams, ids, eos, MAX_NEW_TOKENS)
            teacher_prefills.append(teacher_runtime)
            teacher_sequences.append((runtime_teacher_tokens, runtime_complete, runtime_stats))
        for index, ((name, ids), base_runtime) in enumerate(zip(prompt_ids, base_prefills, strict=True)):
            teacher_runtime = teacher_prefills[index]
            runtime_teacher_tokens, runtime_complete, runtime_stats = teacher_sequences[index]
            base_ref = hf_base_prefills[index]; cast_ref = hf_cast_prefills[index]; fp32_ref = hf_fp32_prefills[index]
            cast_tokens, cast_complete = hf_cast_sequences[index]
            fp32_tokens, fp32_complete = hf_fp32_sequences[index]
            base_token = int(base_runtime.argmax()); base_ref_token = int(base_ref.argmax()); teacher_token = int(teacher_runtime.argmax()); cast_token = int(cast_ref.argmax())
            teacher_effect = float((cast_ref - base_ref).abs().max())
            runtime_complete_comparison = bool(runtime_complete and cast_complete and len(runtime_teacher_tokens) < MAX_NEW_TOKENS and len(cast_tokens) < MAX_NEW_TOKENS)
            runtime_teacher_info.append({'name': name, 'prompt_tokens': len(ids), 'base_prefill_max_abs_error': float((base_runtime - base_ref).abs().max()), 'teacher_prefill_cast_max_abs_error': float((teacher_runtime - cast_ref).abs().max()), 'teacher_prefill_fp32_max_abs_error': float((teacher_runtime - fp32_ref).abs().max()), 'hf_fp32_vs_bf16_cast_max_abs': float((fp32_ref - cast_ref).abs().max()), 'teacher_effect_max_abs': teacher_effect, 'base_runtime_token': base_token, 'base_hf_token': base_ref_token, 'teacher_runtime_token': teacher_token, 'teacher_hf_cast_token': cast_token, 'unadapted_vs_teacher_error': float((base_runtime - cast_ref).abs().max()), 'runtime_tokens': runtime_teacher_tokens, 'hf_cast_tokens': cast_tokens, 'hf_fp32_tokens': fp32_tokens, 'runtime_complete': runtime_complete, 'hf_cast_complete': cast_complete, 'hf_fp32_complete': fp32_complete, 'sequence_cap_hit': not runtime_complete_comparison, 'sequence_equal_to_cast_prefix': runtime_teacher_tokens == cast_tokens, 'sequence_equal_to_cast': bool(runtime_complete_comparison and runtime_teacher_tokens == cast_tokens and runtime_complete == cast_complete), 'sequence_equal_to_fp32': bool(runtime_complete_comparison and runtime_teacher_tokens == fp32_tokens and runtime_complete == fp32_complete), 'runtime_decode_stats': runtime_stats})
        base_pass = all(x['base_prefill_max_abs_error'] <= LOGIT_TOLERANCE and x['base_runtime_token'] == x['base_hf_token'] for x in runtime_teacher_info)
        teacher_pass = all(x['teacher_prefill_cast_max_abs_error'] <= LOGIT_TOLERANCE and x['teacher_runtime_token'] == x['teacher_hf_cast_token'] for x in runtime_teacher_info)
        effect_pass = all(x['teacher_effect_max_abs'] >= MIN_TEACHER_EFFECT for x in runtime_teacher_info)
        negative_pass = all(not (x['unadapted_vs_teacher_error'] <= LOGIT_TOLERANCE and x['base_runtime_token'] == x['teacher_hf_cast_token']) for x in runtime_teacher_info)
        sequence_pass = all(x['sequence_equal_to_cast'] for x in runtime_teacher_info)
        precision_control_finite = all(math.isfinite(x['teacher_prefill_fp32_max_abs_error']) and math.isfinite(x['hf_fp32_vs_bf16_cast_max_abs']) for x in runtime_teacher_info)
        result = {'schema': 'nvarc-uno-full4b-teacher-equivalence-result-v1', 'status': 'complete' if all((base_pass, teacher_pass, effect_pass, negative_pass, sequence_pass, precision_control_finite)) else 'failed', 'base_prefill_pass': base_pass, 'teacher_prefill_cast_pass': teacher_pass, 'teacher_effect_pass': effect_pass, 'negative_control_pass': negative_pass, 'teacher_sequence_pass': sequence_pass, 'precision_control_finite': precision_control_finite, 'records': runtime_teacher_info, 'runtime_teacher_storage_dtype': runtime_storage_dtype, 'runtime_teacher_slice_count': load_slice_count, 'expected_teacher_slice_count': 252, 'adapter_exported_dtype': 'torch.float32', 'hf_cast_reference_dtype': 'torch.bfloat16', 'hf_fp32_control_dtype': 'torch.float32', 'sequence_cap_is_inconclusive': True, 'model': str(model_path), 'teacher_adapter': str(adapter), 'source_root': str(source), 'support_only': True, 'query_outputs_read': False, 'arc_score_claim': False, 'throughput_claim': False, 'max_new_tokens': MAX_NEW_TOKENS, 'logit_tolerance': LOGIT_TOLERANCE, 'min_teacher_effect': MIN_TEACHER_EFFECT}
        return result
    finally:
        if teacher_runner is not None: teacher_runner.exit()
        if base_runner is not None: base_runner.exit()
        for handle in cast_handles + fp32_handles: handle.remove()
        del hf_base, hf_cast, hf_fp32
        torch.cuda.empty_cache()

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--prepared-root', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--fixture', type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--teacher-adapter', type=Path, default=DEFAULT_ADAPTER)
    args = parser.parse_args()
    modes = sum(bool(x) for x in (args.prepare, args.validate_only, args.run))
    if modes != 1:
        parser.error('choose exactly one of --prepare, --validate-only, --run')
    root = args.prepared_root.expanduser().resolve()
    try:
        if args.prepare:
            prepare(root, args.source_root.expanduser().resolve(), args.manifest.expanduser().resolve(), args.fixture.expanduser().resolve(), args.model.expanduser().resolve(), args.teacher_adapter.expanduser().resolve())
            print(json.dumps({'status': 'prepared', 'prepared_root': str(root)}, sort_keys=True))
            return 0
        if args.validate_only:
            print(json.dumps(validate_prepared(root), indent=2, sort_keys=True))
            return 0
        plan = read_json(require_file(root / 'PLAN.json', 'plan'), 'plan')
        status_path = require_file(root / 'STATUS.json', 'status')
        status = read_json(status_path, 'status')
        if status.get('status') != 'prepared':
            raise GateError(f'run admission requires status=prepared, got {status.get("status")!r}')
        validate_prepared(root)
        started = time.time(); atomic_json(status_path, {'schema': 'nvarc-uno-full4b-teacher-equivalence-status-v1', 'status': 'running', 'started_unix': started, 'gpu_launch_allowed': False, 'plan': str(root / 'PLAN.json')})
        try:
            result = run_gpu(root); result.update({'started_unix': started, 'finished_unix': time.time()}); atomic_json(root / 'RESULT.json', result); atomic_json(status_path, {'schema': 'nvarc-uno-full4b-teacher-equivalence-status-v1', 'status': result['status'], 'started_unix': started, 'finished_unix': result['finished_unix'], 'result': result})
            return 0 if result['status'] == 'complete' else 2
        except Exception as exc:
            failure = {'schema': 'nvarc-uno-full4b-teacher-equivalence-status-v1', 'status': 'failed', 'started_unix': started, 'finished_unix': time.time(), 'error': repr(exc)}; atomic_json(root / 'RESULT.json', failure); atomic_json(status_path, failure); raise
    except Exception as exc:
        print(f'teacher equivalence failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2

if __name__ == '__main__':
    raise SystemExit(main())
