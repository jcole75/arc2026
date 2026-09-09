#!/usr/bin/env python3
"""Prepare or run a bounded NVARC/Uno prefill mismatch diagnostic.

This diagnostic is base-only and prefill-only.  It compares HF SDPA and eager
attention with the frozen Uno FA2 runner, then repeats Uno with a runtime-only
RMSNorm residual-rounding variant.  The variant mirrors the BF16 residual add
in Transformers Qwen3 before the norm's FP32 accumulation; it is deliberately
monkey-patched in this worker and never changes the pinned source fork.

No ARC query labels, generated completions, or score claims are included.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_R2 = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909_r2')
DEFAULT_RUN = Path('/media/jcole75/8T/arc2026-runs/nvarc_uno_prefill_mismatch_aa4ec2a5_20260909_prepared')
TASK = 'aa4ec2a5'
BLOCK_SIZE = 256
PROBE_LAYERS = (0, 17, 35)
HF_BACKENDS = ('hf_sdpa', 'hf_eager')
UNO_BACKENDS = ('uno_fa2', 'uno_fa2_rounded_residual')


class DiagnosticError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    ).hexdigest()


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
        raise DiagnosticError(f'cannot read {label}: {path}: {exc}') from exc


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise DiagnosticError(f'missing {label}: {path}')
    return path


def require_fresh(path: Path, label: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise DiagnosticError(f'refusing to overwrite non-empty {label}: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)


def validate_source(source: Path, manifest: Path) -> dict[str, Any]:
    manifest_data = read_json(require_file(manifest, 'source manifest'), 'source manifest')
    files = manifest_data.get('files')
    if not isinstance(files, list) or not files:
        raise DiagnosticError('source manifest has no file list')
    checked = 0
    for row in files:
        rel = row.get('path') if isinstance(row, dict) else None
        expected = row.get('sha256') if isinstance(row, dict) else None
        if not isinstance(rel, str) or not isinstance(expected, str):
            raise DiagnosticError('malformed source manifest entry')
        actual = sha256(source / rel)
        if actual != expected:
            raise DiagnosticError(f'Uno source drift at {rel}')
        checked += 1
    return {
        'source_root': str(source.resolve()),
        'manifest_path': str(manifest.resolve()),
        'manifest_sha256': sha256(manifest),
        'file_count': checked,
        'changed_files': manifest_data.get('changed_files', []),
    }


def validate_model(model: Path) -> dict[str, Any]:
    config_path = require_file(model / 'config.json', 'model config')
    config = read_json(config_path, 'model config')
    if config.get('architectures') != ['Qwen3ForCausalLM']:
        raise DiagnosticError('unexpected model architecture')
    if config.get('vocab_size') != 16 or int(config.get('num_hidden_layers', 0)) != 36:
        raise DiagnosticError('unexpected model vocab/layer count')
    if config.get('torch_dtype') != 'bfloat16' or config.get('quantization_config') is not None:
        raise DiagnosticError('diagnostic requires unquantized BF16 base')
    weight_files = []
    for path in sorted(model.glob('*.safetensors')):
        weight_files.append({'name': path.name, 'size': path.stat().st_size})
    if not weight_files:
        raise DiagnosticError('model has no safetensor weights')
    return {
        'path': str(model.resolve()),
        'config_sha256': sha256(config_path),
        'architecture': config['architectures'],
        'vocab_size': config['vocab_size'],
        'layers': int(config['num_hidden_layers']),
        'dtype': config['torch_dtype'],
        'weight_files': weight_files,
        # Weight bytes remain externally bound by the root launch receipt; the
        # diagnostic intentionally does not reread 7 GB just to prepare a plan.
        'weight_bytes_rehashed': False,
    }


def load_prompt_bundle(r2_root: Path) -> tuple[dict[str, Any], str]:
    payload = read_json(require_file(r2_root / 'PROMPTS.json', 'r2 prompt bundle'), 'r2 prompt bundle')
    if payload.get('query_outputs_included') is not False:
        raise DiagnosticError('r2 prompt bundle is not query-label safe')
    rows = payload.get('prompts')
    if not isinstance(rows, list) or len(rows) != 3:
        raise DiagnosticError('expected exactly the three r2 support-only prompts')
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('text'), str):
            raise DiagnosticError('malformed prompt row')
    return payload, sha256(r2_root / 'PROMPTS.json')


def token_binding(model: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    encoded = []
    for row in rows:
        ids = [int(x) for x in tokenizer.encode(row['text'], add_special_tokens=False)]
        encoded.append({'name': row['name'], 'ids': ids})
    return {
        'tokenizer_eos_token_id': int(getattr(tokenizer, 'eos_token_id', 15) or 15),
        'prompt_token_lengths': [len(row['ids']) for row in encoded],
        'prompt_token_sha256': canonical_sha(encoded),
        'encoded_prompts': encoded,
    }


def rounded_add_rms_forward(self, x, residual):
    """Qwen3-compatible BF16 residual add followed by FP32 RMSNorm."""
    import torch
    orig_dtype = x.dtype
    summed = (x.float() + residual.float()).to(orig_dtype)
    rounded_residual = summed
    normed = summed.float()
    variance = normed.pow(2).mean(dim=-1, keepdim=True)
    normed = normed * torch.rsqrt(variance + self.eps)
    return normed.to(orig_dtype).mul(self.weight), rounded_residual


def patch_sha256() -> str:
    return hashlib.sha256(inspect.getsource(rounded_add_rms_forward).encode()).hexdigest()


def validate_patch_semantics() -> dict[str, Any]:
    import torch
    torch.manual_seed(20260909)
    x = torch.randn(3, 17, dtype=torch.bfloat16)
    residual = torch.randn(3, 17, dtype=torch.bfloat16)
    class Norm:
        eps = 1e-6
        weight = torch.ones(17, dtype=torch.bfloat16)
    y, saved = rounded_add_rms_forward(Norm(), x, residual)
    expected_sum = (x.float() + residual.float()).to(torch.bfloat16)
    expected = expected_sum.float()
    expected = expected * torch.rsqrt(expected.pow(2).mean(-1, keepdim=True) + 1e-6)
    expected = expected.to(torch.bfloat16)
    if y.dtype != torch.bfloat16 or saved.dtype != torch.bfloat16:
        raise DiagnosticError('rounded RMSNorm dtype contract failed')
    if not torch.equal(saved, expected_sum) or not torch.equal(y, expected):
        raise DiagnosticError('rounded RMSNorm reference contract failed')
    return {'status': 'passed', 'dtype': 'torch.bfloat16', 'patch_sha256': patch_sha256()}


def prepare(root: Path, r2_root: Path) -> None:
    require_fresh(root, 'prefill diagnostic root')
    r2_plan = read_json(require_file(r2_root / 'PLAN.json', 'r2 plan'), 'r2 plan')
    prompts, r2_prompts_sha = load_prompt_bundle(r2_root)
    source = Path(r2_plan['uno_source']['source_root'])
    manifest = Path(r2_plan['uno_source']['manifest_path'])
    model = Path(r2_plan['model']['path'])
    source_info = validate_source(source, manifest)
    model_info = validate_model(model)
    tokens = token_binding(model, prompts['prompts'])
    patch_check = validate_patch_semantics()
    script_sha = sha256(Path(__file__).resolve())
    prompt_rows = [
        {'name': row['name'], 'support_pair_indices': row.get('support_pair_indices', []), 'text': row['text']}
        for row in prompts['prompts']
    ]
    atomic_json(root / 'PROMPTS.json', {
        'schema': 'nvarc-uno-prefill-mismatch-prompts-v1',
        'task_id': TASK,
        'query_outputs_included': False,
        'source_r2_root': str(r2_root.resolve()),
        'r2_prompts_sha256': r2_prompts_sha,
        'prompts': prompt_rows,
        'token_binding': tokens,
    })
    plan = {
        'schema': 'nvarc-uno-prefill-mismatch-diagnostic-plan-v1',
        'status': 'prepared',
        'gpu_launch_allowed': False,
        'gpu_launch_owner': 'root',
        'scope': 'base-only prefill logits and layer probes; no greedy generation, ARC score, or throughput claim',
        'task_id': TASK,
        'model': model_info,
        'uno_source': source_info,
        'r2_plan_sha256': sha256(r2_root / 'PLAN.json'),
        'r2_prompts_sha256': r2_prompts_sha,
        'prompt_token_sha256': tokens['prompt_token_sha256'],
        'reference_script_sha256': script_sha,
        'residual_patch_sha256': patch_check['patch_sha256'],
        'backends': {
            'hf_sdpa': {'kind': 'transformers', 'attn_implementation': 'sdpa'},
            'hf_eager': {'kind': 'transformers', 'attn_implementation': 'eager'},
            'uno_fa2': {'kind': 'frozen_uno', 'attention_backend': 'fa2', 'residual_variant': 'original'},
            'uno_fa2_rounded_residual': {'kind': 'frozen_uno_runtime_patch', 'attention_backend': 'fa2', 'residual_variant': 'bf16_sum_before_norm'},
        },
        'capture': {
            'probe_layers': list(PROBE_LAYERS),
            'full_logits': True,
            'full_probability_vectors': True,
            'layer_last_hidden_all_36': True,
            'projection_probes': ['q_proj', 'k_proj', 'v_proj', 'qkv_proj'],
            'no_generated_tokens': True,
        },
        'runtime': {
            'base_dtype': 'bfloat16',
            'attention_backend': 'fa2',
            'max_num_seqs': 1,
            'max_new_tokens_for_prefill_allocation': 1,
            'local_files_only': True,
            'reference_phase_reuse': False,
            'weight_bytes_rehashed': False,
        },
    }
    atomic_json(root / 'PLAN.json', plan)
    atomic_json(root / 'STATUS.json', {
        'schema': 'nvarc-uno-prefill-mismatch-status-v1',
        'status': 'prepared',
        'prepared_unix': time.time(),
        'gpu_launch_allowed': False,
        'plan': str(root / 'PLAN.json'),
    })
    script = Path(__file__).resolve()
    (root / 'LAUNCH_COMMAND.txt').write_text(
        f'/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python '
        f'{script} --run --prepared-root {root}\n', encoding='utf-8')


def validate_prepared(root: Path) -> dict[str, Any]:
    plan = read_json(require_file(root / 'PLAN.json', 'diagnostic plan'), 'diagnostic plan')
    status = read_json(require_file(root / 'STATUS.json', 'diagnostic status'), 'diagnostic status')
    if plan.get('schema') != 'nvarc-uno-prefill-mismatch-diagnostic-plan-v1':
        raise DiagnosticError('diagnostic plan schema mismatch')
    if plan.get('gpu_launch_allowed') is not False:
        raise DiagnosticError('diagnostic is not root-launch gated')
    if status.get('status') not in {'prepared', 'running', 'complete', 'failed'}:
        raise DiagnosticError('invalid diagnostic status')
    source = Path(plan['uno_source']['source_root'])
    manifest = Path(plan['uno_source']['manifest_path'])
    source_info = validate_source(source, manifest)
    if source_info['manifest_sha256'] != plan['uno_source']['manifest_sha256']:
        raise DiagnosticError('source manifest changed after preparation')
    model_info = validate_model(Path(plan['model']['path']))
    if model_info['config_sha256'] != plan['model']['config_sha256'] or model_info['weight_files'] != plan['model']['weight_files']:
        raise DiagnosticError('model identity changed after preparation')
    prompts = read_json(require_file(root / 'PROMPTS.json', 'diagnostic prompts'), 'diagnostic prompts')
    if prompts.get('query_outputs_included') is not False:
        raise DiagnosticError('diagnostic prompts include query outputs')
    current_tokens = token_binding(Path(plan['model']['path']), prompts['prompts'])
    if current_tokens['prompt_token_sha256'] != plan['prompt_token_sha256']:
        raise DiagnosticError('tokenized prompts changed after preparation')
    if prompts.get('token_binding', {}).get('prompt_token_sha256') != current_tokens['prompt_token_sha256']:
        raise DiagnosticError('prompt receipt/tokenizer mismatch')
    if sha256(Path(__file__).resolve()) != plan['reference_script_sha256']:
        raise DiagnosticError('diagnostic script changed after preparation')
    if patch_sha256() != plan['residual_patch_sha256']:
        raise DiagnosticError('residual patch source changed after preparation')
    validate_patch_semantics()
    return {
        'status': 'valid',
        'prepared_root': str(root),
        'task_id': TASK,
        'prompt_count': len(prompts['prompts']),
        'prompt_token_lengths': current_tokens['prompt_token_lengths'],
        'backends': list(plan['backends']),
        'reference_phase_reuse': False,
    }


def _last_tensor(value):
    if isinstance(value, (tuple, list)):
        value = value[0]
    if hasattr(value, 'dim') and value.dim() == 3:
        value = value[0, -1]
    elif hasattr(value, 'dim') and value.dim() == 2:
        value = value[-1]
    return value.detach().float().cpu()


def _hook(store: dict[str, Any], key: str):
    def capture(_module, _inputs, output):
        store[key] = _last_tensor(output)
    return capture


def _install_hf_hooks(model, store: dict[str, Any]):
    handles = []
    for index, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.q_proj.register_forward_hook(_hook(store, f'proj.{index}.q_proj')) if index in PROBE_LAYERS else None)
        handles.append(layer.self_attn.k_proj.register_forward_hook(_hook(store, f'proj.{index}.k_proj')) if index in PROBE_LAYERS else None)
        handles.append(layer.self_attn.v_proj.register_forward_hook(_hook(store, f'proj.{index}.v_proj')) if index in PROBE_LAYERS else None)
        if index in PROBE_LAYERS:
            handles.append(layer.input_layernorm.register_forward_hook(_hook(store, f'norm.{index}.input')))
            handles.append(layer.post_attention_layernorm.register_forward_hook(_hook(store, f'norm.{index}.post_attention')))
    return [handle for handle in handles if handle is not None]


def _install_uno_hooks(model, store: dict[str, Any]):
    handles = []
    for index, layer in enumerate(model.model.layers):
        def layer_capture(_module, _inputs, output, *, index=index):
            hidden, residual = output
            store[f'layer.{index}'] = _last_tensor(hidden + residual)
        handles.append(layer.register_forward_hook(layer_capture))
        if index in PROBE_LAYERS:
            handles.append(layer.self_attn.qkv_proj.register_forward_hook(_hook(store, f'proj.{index}.qkv_proj')))
            handles.append(layer.input_layernorm.register_forward_hook(_hook(store, f'norm.{index}.input')))
            handles.append(layer.post_attention_layernorm.register_forward_hook(_hook(store, f'norm.{index}.post_attention')))
    return handles


def _summarize_logits(logits):
    import torch
    logits = logits.float().cpu()
    probs = torch.softmax(logits, dim=-1)
    values, indices = torch.topk(logits, k=min(2, logits.numel()))
    return {
        'logits': [float(x) for x in logits.tolist()],
        'probabilities': [float(x) for x in probs.tolist()],
        'top_token': int(indices[0]),
        'second_token': int(indices[1]) if indices.numel() > 1 else None,
        'top_margin': float(values[0] - values[1]) if values.numel() > 1 else None,
    }


def _run_hf_backend(model_path: Path, rows: list[dict[str, Any]], encoded: list[dict[str, Any]], implementation: str) -> dict[str, Any]:
    import torch
    from transformers import Qwen3ForCausalLM
    model = Qwen3ForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation=implementation,
    ).to('cuda').eval()
    actual_impl = str(getattr(model.config, '_attn_implementation', 'unknown'))
    if actual_impl != implementation:
        raise DiagnosticError(f'HF requested {implementation} but model reports {actual_impl}')
    results = []
    try:
        for row, item in zip(rows, encoded, strict=True):
            store: dict[str, Any] = {}
            handles = _install_hf_hooks(model, store)
            try:
                ids = torch.tensor([item['ids']], dtype=torch.long, device='cuda')
                with torch.inference_mode():
                    output = model(input_ids=ids, output_hidden_states=True, use_cache=False, return_dict=True)
                hidden = [x[0, -1].float().cpu() for x in output.hidden_states[1:]]
                results.append({'backend': f'hf_{implementation}', 'name': row['name'], 'prompt_tokens': len(item['ids']), **_summarize_logits(output.logits[0, -1]), '_layers': hidden, '_probes': store})
            finally:
                for handle in handles:
                    handle.remove()
    finally:
        del model
        gc.collect(); torch.cuda.empty_cache()
    return {'backend': f'hf_{implementation}', 'implementation': actual_impl, 'records': results}


def _runner_config(Config, model_path: Path, prompt_max: int):
    max_new = 1
    required_blocks = math.ceil((prompt_max + max_new + 4) / BLOCK_SIZE) + 2
    return Config(
        str(model_path), hf_local_files_only=True,
        max_num_batched_tokens=max(1, prompt_max), max_num_seqs=1,
        max_model_len=min(8192, prompt_max + 16), gpu_memory_utilization=0.60,
        tensor_parallel_size=1, enforce_eager=True, attention_backend='fa2',
        max_diffusion_block_size=1, cuda_graph_block_sizes=[1],
        cuda_graph_batch_sizes=[1], kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=max(8, required_blocks), torch_compile=False,
    )


def _run_uno_backend(source: Path, model_path: Path, rows: list[dict[str, Any]], encoded: list[dict[str, Any]], rounded: bool) -> dict[str, Any]:
    import torch
    sys.path.insert(0, str(source))
    from nano_vllm_uno.config import Config
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.utils.context import reset_context
    from nano_vllm_uno.layers.layernorm import RMSNorm
    original = RMSNorm.add_rms_forward
    runner = None
    if rounded:
        RMSNorm.add_rms_forward = rounded_add_rms_forward
    try:
        prompt_max = max(len(item['ids']) for item in encoded)
        runner = ModelRunner(_runner_config(Config, model_path, prompt_max), 0, [])
        results = []
        for row, item in zip(rows, encoded, strict=True):
            ids = item['ids']
            table_blocks = math.ceil((len(ids) + 1 + 4) / BLOCK_SIZE)
            capacity = int(runner.block_workspace.max_blocks_per_seq)
            if table_blocks > capacity:
                raise DiagnosticError(f'Uno diagnostic table {table_blocks} exceeds workspace {capacity}')
            seq = Sequence(ids, max_completion_tokens=1)
            seq.block_table = list(range(table_blocks))
            store: dict[str, Any] = {}
            handles = _install_uno_hooks(runner.model, store)
            try:
                input_ids, positions = runner.stage_prefill([seq])
                with torch.inference_mode():
                    output = runner.model(input_ids, positions)
                    logits = runner.model.compute_logits(output)[0]
                results.append({'backend': 'uno_fa2_rounded_residual' if rounded else 'uno_fa2', 'name': row['name'], 'prompt_tokens': len(ids), **_summarize_logits(logits), '_layers': [store[f'layer.{i}'] for i in range(36)], '_probes': store})
            finally:
                for handle in handles:
                    handle.remove()
                reset_context()
        return {'backend': 'uno_fa2_rounded_residual' if rounded else 'uno_fa2', 'implementation': 'fa2', 'residual_variant': 'bf16_sum_before_norm' if rounded else 'original', 'records': results}
    finally:
        if runner is not None:
            runner.exit()
        RMSNorm.add_rms_forward = original
        if str(source) in sys.path:
            sys.path.remove(str(source))
        gc.collect(); torch.cuda.empty_cache()


def _diff(a, b):
    import torch
    delta = (a.float() - b.float()).abs()
    return {'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}


def _compare(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    import torch
    out = []
    for ref, cand in zip(reference['records'], candidate['records'], strict=True):
        ref_logits = torch.tensor(ref['logits'])
        cand_logits = torch.tensor(cand['logits'])
        ref_probs = torch.tensor(ref['probabilities'])
        cand_probs = torch.tensor(cand['probabilities'])
        layer_max, layer_mean = [], []
        for ref_layer, cand_layer in zip(ref['_layers'], cand['_layers'], strict=True):
            d = _diff(ref_layer, cand_layer)
            layer_max.append(d['max_abs']); layer_mean.append(d['mean_abs'])
        probe = {}
        common = sorted(set(ref['_probes']) & set(cand['_probes']))
        for key in common:
            probe[key] = _diff(ref['_probes'][key], cand['_probes'][key])
        # HF exposes separate q/k/v projections while Uno packs them.  Compare
        # the concatenated HF vectors to the packed Uno projection explicitly
        # so a layerwise mismatch is not hidden by different module names.
        for index in PROBE_LAYERS:
            q_key = f'proj.{index}.q_proj'
            k_key = f'proj.{index}.k_proj'
            v_key = f'proj.{index}.v_proj'
            packed_key = f'proj.{index}.qkv_proj'
            if q_key in ref['_probes'] and k_key in ref['_probes'] and v_key in ref['_probes'] and packed_key in cand['_probes']:
                packed_ref = torch.cat((ref['_probes'][q_key], ref['_probes'][k_key], ref['_probes'][v_key]))
                probe[f'proj.{index}.qkv_concat_vs_packed'] = _diff(packed_ref, cand['_probes'][packed_key])
        out.append({
            'name': ref['name'], 'prompt_tokens': ref['prompt_tokens'],
            'logit_max_abs': float((ref_logits - cand_logits).abs().max()),
            'logit_mean_abs': float((ref_logits - cand_logits).abs().mean()),
            'prob_l1': float((ref_probs - cand_probs).abs().sum()),
            'top_token_equal': ref['top_token'] == cand['top_token'],
            'top_margin_reference': ref['top_margin'], 'top_margin_candidate': cand['top_margin'],
            'layer_max_abs': layer_max, 'layer_mean_abs': layer_mean,
            'probe_differences': probe,
        })
    return {'reference': reference['backend'], 'candidate': candidate['backend'], 'records': out}


def _public_backend(backend: dict[str, Any]) -> dict[str, Any]:
    records = []
    for row in backend['records']:
        records.append({k: v for k, v in row.items() if not k.startswith('_')})
    return {k: v for k, v in backend.items() if k != 'records'} | {'records': records}


def run_gpu(root: Path) -> dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        raise DiagnosticError('prefill diagnostic requires CUDA')
    plan = read_json(root / 'PLAN.json', 'diagnostic plan')
    prompts = read_json(root / 'PROMPTS.json', 'diagnostic prompts')
    model = Path(plan['model']['path'])
    source = Path(plan['uno_source']['source_root'])
    rows = prompts['prompts']
    encoded = prompts['token_binding']['encoded_prompts']
    binding = {
        'schema': 'nvarc-uno-prefill-mismatch-phase-v1',
        'plan_sha256': sha256(root / 'PLAN.json'),
        'script_sha256': plan['reference_script_sha256'],
        'source_manifest_sha256': plan['uno_source']['manifest_sha256'],
        'model_config_sha256': plan['model']['config_sha256'],
        'prompt_token_sha256': plan['prompt_token_sha256'],
        'residual_patch_sha256': plan['residual_patch_sha256'],
    }
    backends = []
    for implementation in ('sdpa', 'eager'):
        phase = _run_hf_backend(model, rows, encoded, implementation)
        backends.append(phase)
        atomic_json(root / f'PHASE_hf_{implementation}.json', {**binding, 'backend': _public_backend(phase)})
    for rounded in (False, True):
        phase = _run_uno_backend(source, model, rows, encoded, rounded)
        backends.append(phase)
        name = 'uno_fa2_rounded_residual' if rounded else 'uno_fa2'
        atomic_json(root / f'PHASE_{name}.json', {**binding, 'backend': _public_backend(phase)})
    reference = next(x for x in backends if x['backend'] == 'hf_sdpa')
    comparisons = [_compare(reference, candidate) for candidate in backends if candidate is not reference]
    return {
        'schema': 'nvarc-uno-prefill-mismatch-diagnostic-result-v1',
        'status': 'complete',
        'task_id': TASK,
        'support_only': True,
        'query_outputs_read': False,
        'generated_tokens': False,
        'arc_score_claim': False,
        'throughput_claim': False,
        'backends': [_public_backend(x) for x in backends],
        'comparisons_to_hf_sdpa': comparisons,
        'hypothesis_tested': 'BF16 residual add before FP32 RMSNorm versus Uno FP32 residual accumulation',
        'plan_sha256': sha256(root / 'PLAN.json'),
        'finished_unix': time.time(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--prepared-root', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--r2-root', type=Path, default=DEFAULT_R2)
    args = parser.parse_args()
    if sum(bool(x) for x in (args.prepare, args.validate_only, args.run)) != 1:
        parser.error('choose exactly one of --prepare, --validate-only, --run')
    root = args.prepared_root.expanduser().resolve()
    try:
        if args.prepare:
            prepare(root, args.r2_root.expanduser().resolve())
            print(json.dumps({'status': 'prepared', 'prepared_root': str(root)}, sort_keys=True))
            return 0
        if args.validate_only:
            print(json.dumps(validate_prepared(root), indent=2, sort_keys=True))
            return 0
        status_path = require_file(root / 'STATUS.json', 'diagnostic status')
        status = read_json(status_path, 'diagnostic status')
        if status.get('status') != 'prepared':
            raise DiagnosticError(f'run admission requires status=prepared, got {status.get("status")!r}')
        validate_prepared(root)
        started = time.time()
        atomic_json(status_path, {'schema': 'nvarc-uno-prefill-mismatch-status-v1', 'status': 'running', 'started_unix': started, 'gpu_launch_allowed': False, 'plan': str(root / 'PLAN.json')})
        try:
            result = run_gpu(root)
            result.update({'started_unix': started, 'finished_unix': time.time()})
            atomic_json(root / 'RESULT.json', result)
            atomic_json(status_path, {'schema': 'nvarc-uno-prefill-mismatch-status-v1', 'status': 'complete', 'started_unix': started, 'finished_unix': result['finished_unix'], 'result': result})
            return 0
        except Exception as exc:
            failure = {'schema': 'nvarc-uno-prefill-mismatch-status-v1', 'status': 'failed', 'started_unix': started, 'finished_unix': time.time(), 'error': repr(exc)}
            atomic_json(root / 'RESULT.json', failure); atomic_json(status_path, failure)
            raise
    except Exception as exc:
        print(f'prefill mismatch diagnostic failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
