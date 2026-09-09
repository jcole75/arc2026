#!/usr/bin/env python3
"""Prepare or (root-only) run one train-only BF16 NVARC teacher export.

Preparation is CPU-only.  The explicit --run path calls the existing copied
NVARC worker/trainer, exports the PEFT state immediately after unwrap_model,
and returns before inference or adapter reset.  This script never launches
--run itself.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import queue
import random
import shutil
import sys
import tempfile
import time
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RUN_BASE = Path('/media/jcole75/8T/arc2026-runs')
DEFAULT_ROOT = RUN_BASE / 'nvarc_uno_teacher_export_aa4ec2a5_20260909'
PROFILE3 = RUN_BASE / 'uno_nvarc_qwen3_4b_stage_profile3_20260908.extract'
FIXTURES = RUN_BASE / 'nvarc_uno_full4b_teacher_gate_20260909_prepared_v2' / 'TRAIN_ONLY_FIXTURES.json'
MODEL = Path('/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle')
NVARC_PYTHON = REPO / 'work/runtime/nvarc93k-kaggle2025-py311/venv/bin/python'
TASK = 'aa4ec2a5'
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
LAYERS = 36
TENSOR_COUNT = LAYERS * len(TARGETS) * 2

class ExportError(RuntimeError):
    pass

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'item'):
        return value.item()
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)

def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=json_default)
        f.write('\n')
        tmp = Path(f.name)
    tmp.replace(path)

def read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f'cannot read {label}: {path}: {exc}') from exc

def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ExportError(f'missing {label}: {path}')
    return path

def require_fresh(path: Path, label: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ExportError(f'refusing to overwrite non-empty {label}: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)

def get_fixture(source: Path) -> dict[str, Any]:
    rows = read_json(source, 'train-only fixtures')
    matches = [row for row in rows if isinstance(row, dict) and row.get('task_id') == TASK]
    if len(matches) != 1:
        raise ExportError(f'expected one fixture for {TASK}, got {len(matches)}')
    row = matches[0]
    if row.get('query_test_outputs_included') is not False:
        raise ExportError('fixture does not explicitly exclude query outputs')
    if not isinstance(row.get('support_train_pairs'), list) or not isinstance(row.get('held_out_train_input'), list):
        raise ExportError('fixture has invalid train-only shape')
    return row

def write_fixture(path: Path, source: Path) -> dict[str, Any]:
    row = get_fixture(source)
    payload = {TASK: {'train': row['support_train_pairs'], 'test': [{'input': row['held_out_train_input']}]}}
    if any('output' in item for item in payload[TASK]['test']):
        raise ExportError('held-out/query output leaked into fixture')
    atomic_json(path, payload)
    return {
        'path': str(path), 'sha256': sha256(path), 'task_id': TASK,
        'support_train_pair_count': len(row['support_train_pairs']),
        'test_input_count': 1, 'query_test_outputs_included': False,
        'held_out_train_output_host_only_read_for_validation': True,
    }

def normalize_peft_key(raw: str) -> str:
    """Normalize PEFT's common wrapper prefixes to the Uno loader contract."""
    key = str(raw)
    if key.startswith('base_model.model.'):
        key = key[len('base_model.model.'):]
    elif key.startswith('base_model.'):
        key = key[len('base_model.'):]
    if key.startswith('model.model.layers.'):
        key = key[len('model.'):]
    elif key.startswith('layers.'):
        key = 'model.' + key
    return key

def patch_solver(source: Path) -> dict[str, Any]:
    path = require_file(source / 'arc_solver.py', 'copied arc_solver.py')
    text = path.read_text(encoding='utf-8')
    before = hashlib.sha256(text.encode()).hexdigest()
    replacements = {
        '        learning_rate=5e-5,\n': '        learning_rate=float(os.getenv("NVARC_LEARNING_RATE", "2e-5")),\n',
        '        optim="adamw_torch_fused",\n': '        optim=os.getenv("NVARC_OPTIM", "adamw_torch"),\n',
        '        lora_alpha=128,\n': '        lora_alpha=64,\n',
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise ExportError(f'patch marker count is not one: {old!r}')
        text = text.replace(old, new, 1)
    marker = '\n\ndef process_group(rank, group_keys, arc_test_set, model, tokenizer, default_weights, collator, formatter, max_new_tokens, max_score, end_time):\n'
    if text.count(marker) != 1:
        raise ExportError('process_group boundary not found')
    helper = r'''


def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return str(value)


def _atomic_export_json(path, payload):
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _sha256_path(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_peft_key(raw):
    key = str(raw)
    if key.startswith("base_model.model."):
        key = key[len("base_model.model."):]
    elif key.startswith("base_model."):
        key = key[len("base_model."):]
    if key.startswith("model.model.layers."):
        key = key[len("model."):]
    elif key.startswith("layers."):
        key = "model." + key
    return key


def export_ttt_adapter(model, trainer, stats, task_id, tokenizer, collator, train_dataset):
    """Export PEFT state before inference and before the next reset."""
    from safetensors.torch import save_file
    expected_layers = 36
    expected_tensor_count = 504
    output_dir = os.environ.get("NVARC_EXPORT_OUTPUT_DIR", "").strip()
    if not output_dir:
        raise RuntimeError("NVARC_EXPORT_OUTPUT_DIR is required")
    output_dir = os.path.abspath(output_dir)
    if os.path.exists(output_dir):
        if not os.path.isdir(output_dir) or os.listdir(output_dir):
            raise RuntimeError(f"refusing to overwrite export directory: {output_dir}")
    else:
        os.makedirs(output_dir, exist_ok=False)
    live_configs = getattr(model, "peft_config", {}) or {}
    live_config = live_configs.get("default")
    if live_config is None:
        raise RuntimeError("default PEFT config is missing at export boundary")
    live_targets = set(getattr(live_config, "target_modules", ()) or ())
    live_r = int(getattr(live_config, "r", -1))
    live_alpha = float(getattr(live_config, "lora_alpha", -1))
    live_rs = bool(getattr(live_config, "use_rslora", False))
    if live_r != 64 or live_alpha != 64.0 or live_rs is not True or live_targets != set(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]):
        raise RuntimeError(f"live PEFT config mismatch: r={live_r} alpha={live_alpha} use_rslora={live_rs} targets={sorted(live_targets)}")
    raw_state = get_peft_model_state_dict(model, adapter_name="default")
    state = {}
    raw_keys = {}
    for raw_key, tensor in raw_state.items():
        key = _normalize_peft_key(raw_key)
        if key in state:
            raise RuntimeError(f"PEFT key collision after normalization: {raw_key!r} and {raw_keys[key]!r}")
        state[key] = tensor
        raw_keys[key] = str(raw_key)
    keys = sorted(state)
    expected = set(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    layers = set(); targets = set(); invalid = []
    for key in keys:
        parts = key.split('.')
        if len(parts) < 6 or parts[0:2] != ['model', 'layers']:
            invalid.append(key); continue
        try:
            layer = int(parts[2])
        except ValueError:
            invalid.append(key); continue
        suffix = parts[-2:]
        target = parts[-3]
        if target not in expected or suffix not in (['lora_A', 'weight'], ['lora_B', 'weight']):
            invalid.append(key); continue
        layers.add(layer); targets.add(target)
    module_paths = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
                    "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
    expected_keys = set()
    for layer in range(expected_layers):
        for target, parent in module_paths.items():
            for suffix in ("lora_A.weight", "lora_B.weight"):
                expected_keys.add(f"model.layers.{layer}.{parent}.{target}.{suffix}")
    if invalid or set(keys) != expected_keys:
        raise RuntimeError(f'unexpected adapter contract tensors={len(keys)} layers={sorted(layers)} targets={sorted(targets)} invalid={invalid[:3]}')
    cpu_state = {}; shapes = {}; dtypes = {}
    lora_b_nonzero = 0
    lora_b_max_abs = 0.0
    for key in keys:
        tensor = state[key].detach().contiguous().cpu()
        if key.endswith('.lora_A.weight') and int(tensor.shape[0]) != 64:
            raise RuntimeError(f'rank mismatch in {key}: {tuple(tensor.shape)}')
        if key.endswith('.lora_B.weight') and int(tensor.shape[1]) != 64:
            raise RuntimeError(f'rank mismatch in {key}: {tuple(tensor.shape)}')
        cpu_state[key] = tensor
        shapes[key] = list(tensor.shape)
        dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1
        if key.endswith('.lora_B.weight'):
            lora_b_nonzero += int((tensor != 0).sum().item())
            lora_b_max_abs = max(lora_b_max_abs, float(tensor.float().abs().max().item()))
    weights = os.path.join(output_dir, 'adapter_model.safetensors')
    weights_tmp = f'{weights}.tmp.{os.getpid()}'
    save_file(cpu_state, weights_tmp, metadata={'format': 'pt', 'nvarc_role': 'teacher_all_rows'})
    os.replace(weights_tmp, weights)
    config = {
        'base_model_name_or_path': os.environ.get('NVARC_MODEL_PATH', ''),
        'bias': 'none', 'fan_in_fan_out': False, 'inference_mode': False,
        'init_lora_weights': True, 'lora_alpha': 64.0, 'lora_dropout': 0.0,
        'modules_to_save': None, 'peft_type': 'LORA', 'r': 64,
        'target_modules': sorted(expected), 'task_type': 'CAUSAL_LM', 'use_rslora': True,
    }
    config_path = os.path.join(output_dir, 'adapter_config.json')
    _atomic_export_json(config_path, config)
    metrics = getattr(stats, 'metrics', None) or {}
    trainer_state = getattr(trainer, 'state', None)
    log_history = list(getattr(trainer_state, 'log_history', []) or [])
    last_loss = next((row.get('loss') for row in reversed(log_history) if isinstance(row, dict) and row.get('loss') is not None), None)
    args = getattr(trainer, 'args', None)
    effective = args.to_dict() if args is not None and hasattr(args, 'to_dict') else {}
    label_token_count = 0
    label_count_error = None
    try:
        for row in train_dataset:
            encoded = tokenizer(row['text'], add_special_tokens=False)
            labels = collator.torch_call([{'input_ids': encoded['input_ids']}])['labels'][0]
            label_token_count += int((labels != -100).sum().item())
    except Exception as exc:
        label_count_error = f'{type(exc).__name__}: {exc}'
    receipt = {
        'schema': 'nvarc-ttt-teacher-adapter-export-v1', 'status': 'complete',
        'task_id': str(task_id), 'role': 'teacher_all_rows', 'query_outputs_read': False,
        'base_model_path': os.environ.get('NVARC_MODEL_PATH', ''), 'model_dtype': 'bfloat16', 'load_in_4bit': False,
        'adapter_contract': {'rank': 64, 'lora_alpha': 64.0, 'use_rslora': True, 'scaling': 8.0,
                            'target_modules': sorted(expected), 'layers': expected_layers, 'tensor_count': len(keys),
                            'live_peft_config': {'r': live_r, 'lora_alpha': live_alpha, 'use_rslora': live_rs, 'target_modules': sorted(live_targets)},
                            'dtype_counts': dtypes, 'shapes': shapes},
        'training': {'optimizer': getattr(args, 'optim', None), 'learning_rate': getattr(args, 'learning_rate', None),
                     'global_step': getattr(trainer_state, 'global_step', None), 'epoch': getattr(trainer_state, 'epoch', None),
                     'last_logged_loss': last_loss, 'metrics': metrics, 'log_history': log_history,
                     'effective_training_kwargs': effective,
                     'config_settings': {'max_seq_length': int(CFG.MAX_SEQ_LENGTH),
                                         'train_aug_permute_n': int(CFG.TRAIN_AUG_PERMUTE_N),
                                         'train_aug_exact_count': CFG.TRAIN_AUG_EXACT_COUNT,
                                         'train_aug_seed': int(CFG.TRAIN_AUG_SEED),
                                         'train_sample_count': len(train_dataset)},
                     'supervised_label_token_count': label_token_count,
                     'supervised_label_token_count_error': label_count_error,
                     'lora_B_nonzero_elements': lora_b_nonzero,
                     'lora_B_max_abs': lora_b_max_abs},
        'files': {'adapter_model.safetensors': {'path': weights, 'bytes': os.path.getsize(weights), 'sha256': _sha256_path(weights)},
                  'adapter_config.json': {'path': config_path, 'bytes': os.path.getsize(config_path), 'sha256': _sha256_path(config_path)}},
        'source': {'export_boundary': 'after unwrap_model and before del trainer/FastLanguageModel.for_inference/next adapter reset'},
    }
    receipt_path = os.path.join(output_dir, 'EXPORT_RECEIPT.json')
    _atomic_export_json(receipt_path, receipt)
    status_path = os.environ.get('NVARC_EXPORT_STATUS_PATH', '').strip()
    if status_path:
        _atomic_export_json(status_path, {'schema': 'nvarc-teacher-export-status-v1', 'status': 'exported',
                                          'task_id': str(task_id), 'export_receipt': receipt_path,
                                          'tensor_count': len(keys), 'global_step': getattr(trainer_state, 'global_step', None),
                                          'last_logged_loss': last_loss, 'updated_unix': time.time()})
    return receipt
'''
    text = text.replace(marker, helper + marker, 1)
    boundary = '            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)\n            del trainer\n'
    replacement = '''            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            export_ttt_adapter(model, trainer, stats, group_label, tokenizer, collator, Dataset.from_list(train_ds.as_list(formatter)))
            del trainer
            if os.getenv("NVARC_EXPORT_ONLY", "0").strip().lower() in {"1", "true", "yes", "on"}:
                print(f"[Rank {rank}] exported TTT adapter for {group_label}; stopping before inference/reset", flush=True)
                return
'''
    if text.count(boundary) != 1:
        raise ExportError('unwrap_model boundary not found')
    text = text.replace(boundary, replacement, 1)
    path.write_text(text, encoding='utf-8')
    return {'path': str(path), 'sha256_before_patch': before, 'sha256_after_patch': sha256(path),
            'markers': {'alpha64': 'lora_alpha=64' in text, 'rs_lora': 'use_rslora=True' in text,
                        'export_boundary': 'export_ttt_adapter(model, trainer, stats, group_label, tokenizer, collator' in text,
                        'clean_export_return': 'stopping before inference/reset' in text}}

def source_receipt(source: Path) -> dict[str, Any]:
    files = {}
    for name in ('arc_solver.py', 'arc_loader.py', 'settings.py'):
        p = require_file(source / name, f'source sibling {name}')
        files[name] = {'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha256(p)}
    return {'root': str(source), 'files': files}

def write_status(path: Path, status: str, **fields: Any) -> None:
    old = read_json(path, 'status') if path.exists() else {}
    payload = dict(old) if isinstance(old, dict) else {}
    payload.update({'schema': 'nvarc-teacher-export-status-v1', 'status': status, 'updated_unix': time.time()})
    payload.update(fields)
    atomic_json(path, payload)

def prepare(root: Path, fixture_source: Path) -> None:
    require_fresh(root, 'prepared run directory')
    root.mkdir(parents=True, exist_ok=True)
    if not all((PROFILE3 / name).is_file() for name in ('arc_solver.py', 'arc_loader.py', 'settings.py')):
        raise ExportError('profile3 source lacks required siblings')
    source = root / 'source'
    shutil.copytree(PROFILE3, source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    patched = patch_solver(source)
    fixture_meta = write_fixture(root / 'data' / f'{TASK}_train_only.json', fixture_source)
    plan = {
        'schema': 'nvarc-uno-teacher-export-plan-v1', 'status': 'prepared', 'gpu_launch_allowed': False,
        'gpu_launch_owner': 'root', 'scope': 'one BF16 NVARC TTT teacher export; no inference or ARC score',
        'task_id': TASK, 'prepared_root': str(root),
        'model': {'path': str(MODEL), 'architecture': 'Qwen3ForCausalLM', 'dtype': 'bfloat16', 'load_in_4bit': False},
        'data': fixture_meta,
        'teacher_contract': {'rank': 64, 'lora_alpha': 64.0, 'use_rslora': True, 'scaling': 8.0,
                             'target_modules': list(TARGETS), 'layers': LAYERS, 'tensor_count': TENSOR_COUNT,
                             'embed_tokens_or_lm_head': False},
        'training_contract': {'pipeline': 'copied profile3 arc_solver.worker / UnslothFixedTrainer',
                              'source_profile': 'uno_nvarc_qwen3_4b_stage_profile3_20260908',
                              'source_profile_not_canonical_external_solver': True,
                              'optimizer_requested': 'adamw_torch', 'learning_rate_requested': 2e-5,
                              'base_dtype': 'bfloat16', 'attn_implementation': 'sdpa', 'local_files_only': True,
                              'train_aug_permute_n': 4, 'save_strategy': 'no (explicit adapter export hook)'},
        'runtime': {'python_launcher': str(NVARC_PYTHON),
                    'expected_packages': {'torch': '2.8.0+cu128', 'transformers': '4.55.4', 'peft': '0.17.1', 'unsloth': '2025.9.7'},
                    'source': source_receipt(source)},
        'patch': patched, 'export': {'directory': str(root / 'adapter'), 'receipt': str(root / 'adapter/EXPORT_RECEIPT.json')},
        'no_query_labels': True, 'provenance': {'fixture_source': str(fixture_source), 'fixture_source_sha256': sha256(fixture_source)},
    }
    atomic_json(root / 'PLAN.json', plan)
    atomic_json(root / 'STATUS.json', {'schema': 'nvarc-teacher-export-status-v1', 'status': 'prepared',
                                       'prepared_unix': time.time(), 'gpu_launch_allowed': False, 'plan': str(root / 'PLAN.json')})
    (root / 'LAUNCH_COMMAND.txt').write_text(
        f'{NVARC_PYTHON} {REPO / "scripts/prepare_nvarc_uno_teacher_export_20260909.py"} --run --prepared-root {root}\n',
        encoding='utf-8')

def validate(root: Path) -> None:
    plan = read_json(require_file(root / 'PLAN.json', 'plan'), 'plan')
    status = read_json(require_file(root / 'STATUS.json', 'status'), 'status')
    if plan.get('schema') != 'nvarc-uno-teacher-export-plan-v1' or plan.get('gpu_launch_allowed') is not False:
        raise ExportError('plan schema/admission mismatch')
    if status.get('status') not in {'prepared', 'running', 'exported', 'complete', 'failed'}:
        raise ExportError('invalid status')
    fixture = read_json(require_file(root / 'data' / f'{TASK}_train_only.json', 'fixture'), 'fixture')
    if set(fixture) != {TASK} or any('output' in item for item in fixture[TASK].get('test', [])):
        raise ExportError('fixture includes query/held-out output')
    for name in ('arc_solver.py', 'arc_loader.py', 'settings.py'):
        path = require_file(root / 'source' / name, f'source {name}')
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')
    text = (root / 'source' / 'arc_solver.py').read_text(encoding='utf-8')
    for marker in ('lora_alpha=64', 'use_rslora=True', 'export_ttt_adapter(model, trainer, stats, group_label, tokenizer, collator', 'stopping before inference/reset'):
        if marker not in text:
            raise ExportError(f'missing solver marker: {marker}')
    representative = {
        'model.layers.0.self_attn.q_proj.lora_A.weight': 'model.layers.0.self_attn.q_proj.lora_A.weight',
        'base_model.model.model.layers.35.mlp.down_proj.lora_B.weight': 'model.layers.35.mlp.down_proj.lora_B.weight',
        'base_model.model.layers.1.self_attn.k_proj.lora_A.weight': 'model.layers.1.self_attn.k_proj.lora_A.weight',
    }
    if any(normalize_peft_key(raw) != expected for raw, expected in representative.items()):
        raise ExportError('PEFT wrapper-prefix normalization test failed')
    if len({normalize_peft_key(raw) for raw in representative}) != len(representative):
        raise ExportError('PEFT normalization collision in representative keys')
    planned_files = plan.get('runtime', {}).get('source', {}).get('files', {})
    for name, metadata in planned_files.items():
        current = root / 'source' / name
        if not current.is_file() or sha256(current) != metadata.get('sha256'):
            raise ExportError(f'source hash drift before launch: {name}')
    if plan.get('data', {}).get('sha256') != sha256(root / 'data' / f'{TASK}_train_only.json'):
        raise ExportError('fixture hash drift before launch')
    print(json.dumps({'status': 'valid', 'prepared_root': str(root), 'task_id': TASK, 'tensor_count': TENSOR_COUNT}, sort_keys=True))

def install_runtime_guards(arc_solver: Any) -> list[dict[str, Any]]:
    original = arc_solver.make_train_args
    args_type = arc_solver.UnslothTrainingArguments
    supported = set(getattr(args_type, '__dataclass_fields__', {})) | set(inspect.signature(args_type).parameters)
    removed = []
    def compatible():
        values = dict(original())
        for key in ('half_precision_backend', 'no_cuda'):
            if key in values and key not in supported:
                removed.append({'key': key, 'value': values.pop(key)})
        return values
    arc_solver.make_train_args = compatible
    return removed

def run(root: Path) -> int:
    plan = read_json(require_file(root / 'PLAN.json', 'plan'), 'plan')
    validate(root)
    status_path = require_file(root / 'STATUS.json', 'status')
    status = read_json(status_path, 'status')
    if status.get('status') != 'prepared':
        raise ExportError(f'run admission requires status=prepared, got {status.get("status")!r}')
    adapter = root / 'adapter'; worker = root / 'worker_output'
    if adapter.exists() or worker.exists():
        raise ExportError('refusing run because adapter/worker output already exists')
    if sys.executable != str(NVARC_PYTHON):
        raise ExportError(f'run must use pinned launcher {NVARC_PYTHON}; got {sys.executable}')
    worker.mkdir(parents=True, exist_ok=False)
    started = time.time()
    write_status(status_path, 'running', started_unix=started, task_id=TASK, pid=os.getpid(), gpu_launch_allowed=False)
    source = root / 'source'; fixture = root / 'data' / f'{TASK}_train_only.json'
    os.environ.update({'NVARC_MODEL_PATH': str(MODEL), 'NVARC_DATA_PATH': str(fixture), 'NVARC_OUTPUT_DIR': str(worker),
                       'NVARC_EXPORT_OUTPUT_DIR': str(adapter), 'NVARC_EXPORT_STATUS_PATH': str(status_path),
                       'NVARC_EXPORT_ONLY': '1', 'NVARC_EXPORT_TASK_ID': TASK, 'NVARC_LOAD_IN_4BIT': '0',
                       'NVARC_LEARNING_RATE': '2e-5', 'NVARC_OPTIM': 'adamw_torch', 'NVARC_INITIAL_ADAPTER_PATH': '',
                       'TOKENIZERS_PARALLELISM': 'false'})
    try:
        import torch
        random.seed(42); torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        sys.path.insert(0, str(source))
        import settings as CFG
        CFG.MODEL_PATH = str(MODEL); CFG.EVALUATION_CHALLENGES_PATH = str(fixture); CFG.TEST_CHALLENGES_PATH = str(fixture)
        CFG.OUTPUT_DIR = str(worker); CFG.EVAL_ONLY_KEYS = [TASK]; CFG.TOTAL_RUN_SECONDS = 8 * 3600; CFG.TIMEOUT_SAFETY_SECONDS = 0; CFG.MIN_SECONDS_TO_START_GROUP = 0
        import arc_solver
        adjustments = install_runtime_guards(arc_solver)
        jobs = queue.Queue(); jobs.put(TASK); jobs.put(None)
        arc_solver.worker(0, jobs, time.time() + 8 * 3600)
        receipt = adapter / 'EXPORT_RECEIPT.json'
        if not receipt.is_file() or read_json(receipt, 'export receipt').get('adapter_contract', {}).get('tensor_count') != TENSOR_COUNT:
            raise ExportError('worker returned without a valid 504-tensor export receipt')
        atomic_json(root / 'RUN_RECEIPT.json', {'schema': 'nvarc-teacher-export-run-v1', 'status': 'complete', 'started_unix': started, 'finished_unix': time.time(), 'task_id': TASK, 'query_outputs_read': False, 'runtime_python': sys.executable, 'compatibility_adjustments': adjustments, 'export_receipt': str(receipt)})
        write_status(status_path, 'complete', started_unix=started, finished_unix=time.time(), task_id=TASK, export_receipt=str(receipt), tensor_count=TENSOR_COUNT)
        return 0
    except Exception as exc:
        (root / 'ERROR.txt').write_text(f'{type(exc).__name__}: {exc}\n', encoding='utf-8')
        write_status(status_path, 'failed', started_unix=started, finished_unix=time.time(), task_id=TASK, error=str(exc))
        raise

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--fixture-source', type=Path, default=FIXTURES)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--run', action='store_true', help='root-only GPU launch')
    args = parser.parse_args()
    root = args.prepared_root.expanduser().resolve()
    try:
        if args.run:
            return run(root)
        if args.validate_only:
            validate(root)
        else:
            prepare(root, args.fixture_source.expanduser().resolve())
            validate(root)
            print(json.dumps({'status': 'prepared', 'prepared_root': str(root)}, sort_keys=True))
        return 0
    except Exception as exc:
        print(f'teacher export failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2

if __name__ == '__main__':
    raise SystemExit(main())
