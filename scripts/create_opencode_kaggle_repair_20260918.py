#!/usr/bin/env python3
"""Rebuild the actual v11 notebook with bounded stages and durable publication."""
from __future__ import annotations
import ast
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'notebooks/arc2026-opencode-l4x4-multitest-first-20260917.ipynb'
OUT = ROOT / 'notebooks/arc2026-opencode-l4x4-repaired-20260918.ipynb'
DIST = ROOT / 'dist/kaggle-kernels/opencode-repair-20260918'
CODE_SHA = 'f3e2d3dc3e26e95aefa0379756aceecd9322490410c35ef794997cde2c79b06b'
SLUG = 'jcole75/opencode-rlm-l4x4-c8-multi-test-items-first-kv-unl'

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected one patch anchor: {old[:90]!r}')
    return text.replace(old, new, 1)

def replace_node(text, name, replacement):
    nodes = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name]
    node = nodes[-1]
    lines = text.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1]) + replacement.rstrip() + '\n' + ''.join(lines[node.end_lineno:])

def patch_bundle(files):
    helper = (ROOT / 'scripts/opencode_kaggle_deadline_20260918.py').read_bytes()
    files['scripts/opencode_kaggle_deadline_20260918.py'] = helper
    name = 'scripts/run_nvarc_opencode_fallback.py'
    text = files[name].decode()
    text = replace_once(text, 'def _bounded_worker_args(',
        'from opencode_kaggle_deadline_20260918 import scheduler_stop_unix\n\ndef _bounded_worker_args(')
    text = replace_once(text, '    publication_allowance = 10.0\n',
        '    if getattr(args, "no_task_timeout", False):\n'
        '        worker_args.scheduler_remaining_seconds_at_dispatch = max(0.0, stop_at - time.time())\n'
        '        return worker_args  # run_stage enforces the shared absolute deadline.\n\n'
        '    publication_allowance = 10.0\n')
    anchor = '    parser.add_argument("--deadline-seconds", type=float, default=0)'
    text = replace_once(text, anchor, anchor + '\n    parser.add_argument("--global-stop-unix", type=float, default=float("inf"))')
    text = replace_once(text, '    args.stop_at_unix = stop_at\n',
        '    stop_at = scheduler_stop_unix(args, started)\n    args.stop_at_unix = stop_at\n')
    text = replace_once(text, '    metadata = {\n        **shared_slot_identity(args),\n',
        '    metadata = {\n        **shared_slot_identity(args),\n        "global_generation_stop_unix": stop_at,\n')
    files[name] = text.encode()
    name = 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    text = files[name].decode()
    text = replace_once(text, 'def run_stage(  # noqa:',
        'from opencode_kaggle_deadline_20260918 import stage_remaining_seconds\n\ndef run_stage(  # noqa:')
    text = replace_once(text, '        remaining = max(1.0, stage_budget - (time.time() - started))\n',
        '        remaining = stage_remaining_seconds(args, stage_budget - (time.time() - started), time.time())\n'
        '        if remaining <= 0:\n'
        '            model_result = {**model_result, "stop_reason": "global_or_stage_deadline", "timed_out": True}\n'
        '            break\n')
    text = replace_once(text, '        replay_trace, replay_feedback = replay_literal_tool_calls(\n',
        '        remaining = stage_remaining_seconds(args, stage_budget - (time.time() - started), time.time())\n'
        '        if remaining <= 0:\n            break\n'
        '        replay_trace, replay_feedback = replay_literal_tool_calls(\n')
    text = replace_once(text, "'deadline_unix': (None if getattr(args, 'no_task_timeout', False)\n                              else started + float(args.stage_timeout) - 10),",
        "'deadline_unix': (getattr(args, 'stop_at_unix', None) if getattr(args, 'no_task_timeout', False)\n"
        "                              else min(getattr(args, 'stop_at_unix', float('inf')), started + float(args.stage_timeout) - 10)),")
    text = replace_once(text, '            "literal_tool_replays": raw_replays,\n',
        '            "literal_tool_replays": raw_replays,\n'
        '            "global_generation_stop_unix": getattr(args, "stop_at_unix", None),\n')
    files[name] = text.encode()
    for name, raw in files.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
    files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(raw).hexdigest()}  {name}\n'
        for name, raw in sorted(files.items()) if name != 'SHA256SUMS').encode()
    return files

def archive(files, modes=None):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.PAX_FORMAT) as tar:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(raw), (modes or {}).get(name, 0o644), 0
            tar.addfile(info, io.BytesIO(raw))
    return gzip.compress(buffer.getvalue(), mtime=0)

def build():
    nb = json.loads(SOURCE.read_text())
    source = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    assert hashlib.sha256(source.encode()).hexdigest() == CODE_SHA, 'Source differs from downloaded v11'
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'CONSTANTS' for t in n.targets))
    constants = ast.literal_eval(node.value)
    packed = gzip.decompress(base64.b64decode(constants['BUNDLE_B64']))
    with tarfile.open(fileobj=io.BytesIO(packed), mode='r:gz') as tar:
        files = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
        modes = {m.name: m.mode for m in tar.getmembers() if m.isfile()}
    files = patch_bundle(files)
    packed = archive(files, modes)
    constants['BUNDLE_B64'] = base64.b64encode(gzip.compress(packed, mtime=0)).decode()
    meta = constants['METADATA']
    meta.update(run_id='opencode_l4x4_repaired_20260918', context_size=65536,
        server_context_size=262144, publication_drain_seconds=120,
        repair_source_code_sha256=CODE_SHA, repair_version='deadline-publication-v1',
        bundle_archive_sha256=hashlib.sha256(packed).hexdigest(),
        transport_manifest_sha256=hashlib.sha256(files['SHA256SUMS']).hexdigest())
    lines = source.splitlines(keepends=True)
    source = ''.join(lines[:node.lineno-1]) + 'CONSTANTS = ' + repr(constants) + '\n' + ''.join(lines[node.end_lineno:])
    helper = (ROOT / 'scripts/opencode_kaggle_deadline_20260918.py').read_text()
    helper = helper.replace('from __future__ import annotations\n', '')
    source = replace_once(source, 'def runner_command(', helper + '\n\ndef runner_command(')
    source = replace_once(source, '    set_after("--concurrency", concurrency)\n',
        '    set_after("--concurrency", concurrency)\n    set_after("--context-size", 65536)\n'
        '    argv.extend(["--global-stop-unix", str(publication_deadline(STARTED, MAX_SECONDS, ARCHIVE_RESERVE, now(), budget))])\n')
    publication = (ROOT / 'scripts/opencode_kaggle_publication_20260918.py').read_text()
    source = replace_node(source, '_mirror_submission', publication)
    anchor = '        if any(not isinstance(row, dict) or "attempt_1" not in row or "attempt_2" not in row for row in rows):\n            return False\n'
    source = replace_once(source, anchor, anchor +
        '        if any(not _valid_grid(row[attempt]) for row in rows for attempt in ("attempt_1", "attempt_2")):\n            return False\n')
    compile(source, '<repaired-notebook>', 'exec')
    nb['cells'][0]['source'] = ['# OpenCode-only ARC2: deadline and publication repair\n',
        'Same Qwen3.8 NVFP4, TP4, c8, MTP2 and multi-test-first order. Solver context: 65,536.\n',
        'Every model stage shares the global generation deadline; finalization has a 120-second reserve.\n',
        'Cumulative checkpoints require matching hash-bound records and cannot erase committed predictions.\n',
        'Visible runs remain 58 minutes; hidden reruns retain the 11h45m startup-inclusive budget.\n']
    nb['cells'][1]['source'] = source.splitlines(keepends=True)
    nb['cells'][1]['outputs'] = []
    nb['cells'][1]['execution_count'] = None
    nb['metadata']['arc2026_opencode_multitest_first'] = meta.copy()
    OUT.write_text(json.dumps(nb, indent=1) + '\n')
    DIST.mkdir(parents=True, exist_ok=True)
    target = DIST / 'opencode-rlm-l4x4-c8-multi-test-items-first-kv-unl.ipynb'
    target.write_bytes(OUT.read_bytes())
    metadata = dict(id=SLUG, id_no=134120044,
        title='OpenCode RLM L4x4 c8 Multi-Test Items First KV unl',
        code_file=target.name, language='python', kernel_type='notebook',
        is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
        dataset_sources=[meta['model_dataset'], meta['wheel_dataset'], meta['runtime_dataset']],
        competition_sources=['arc-prize-2026-arc-agi-2'], kernel_sources=[], model_sources=[],
        machine_shape='NvidiaL4', docker_image=meta['docker_image'])
    (DIST / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'notebook':str(OUT), 'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),
                      'kernel':SLUG, 'bundle_files':len(files)}, indent=2))
    return source, files

if __name__ == '__main__':
    build()
