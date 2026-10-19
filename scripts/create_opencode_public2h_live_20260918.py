#!/usr/bin/env python3
"""Create a public-only two-hour diagnostic from the verified v12 notebook."""
from __future__ import annotations
import ast
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from create_opencode_kaggle_repair_20260918 import archive, replace_once

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'notebooks/arc2026-opencode-l4x4-repaired-20260918.ipynb'
SOURCE_SHA = '44081f932a3e50914b019b831a05ea8b6fe448f0d566465a2c1bf236042e1412'
RUN_ID = 'opencode_public2h_live_20260918'
SLUG = 'jcole75/opencode-l4x4-public-eval-2h-live-score'
DIST = ROOT / 'dist/kaggle-kernels' / RUN_ID
OUT = ROOT / 'notebooks/arc2026-opencode-public2h-live-20260918.ipynb'


def append_after_function(text, name, extra):
    node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name][-1]
    lines = text.splitlines(keepends=True)
    return ''.join(lines[:node.end_lineno]) + '\n\n' + extra + '\n' + ''.join(lines[node.end_lineno:])


def build():
    nb = json.loads(SOURCE.read_text())
    code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    if hashlib.sha256(code.encode()).hexdigest() != SOURCE_SHA:
        raise RuntimeError('Source changed from audited version 12')
    node = next(n for n in ast.parse(code).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'CONSTANTS' for t in n.targets))
    constants = ast.literal_eval(node.value)
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(base64.b64decode(constants['BUNDLE_B64']))), mode='r:gz') as tar:
        files = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
        modes = {m.name: m.mode for m in tar.getmembers() if m.isfile()}
    original_files = dict(files)
    telemetry = 'opencode_public2h_lifecycle_20260918'
    files['scripts/' + telemetry + '.py'] = (ROOT / 'scripts' / (telemetry + '.py')).read_bytes()
    edits = [('scripts/run_nvarc_opencode_fallback.py', '_evaluate_job', 'instrument_job'),
             ('scripts/eval_opencode_precommit_reconcile_arc2.py', 'run_stage', 'instrument_stage')]
    for path, name, decorator in edits:
        text = append_after_function(files[path].decode(), name,
            f'from {telemetry} import {decorator}\n{name} = {decorator}({name})')
        files[path] = text.encode()
    for name, raw in files.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
    files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(raw).hexdigest()}  {name}\n'
        for name, raw in sorted(files.items()) if name != 'SHA256SUMS').encode()
    packed = archive(files, modes)
    constants['BUNDLE_B64'] = base64.b64encode(gzip.compress(packed, mtime=0)).decode()
    meta = constants['METADATA']
    meta.update(run_id=RUN_ID, visible_max_seconds=7200.0, hidden_rerun_enabled=False,
        public_diagnostic_only=True, source_v12_code_sha256=SOURCE_SHA,
        reporting_interval_seconds=30, milestone_seconds=[1800,3600,5400,7200],
        bundle_archive_sha256=hashlib.sha256(packed).hexdigest(),
        transport_manifest_sha256=hashlib.sha256(files['SHA256SUMS']).hexdigest())
    lines = code.splitlines(keepends=True)
    code = ''.join(lines[:node.lineno-1]) + 'CONSTANTS = ' + repr(constants) + '\n' + ''.join(lines[node.end_lineno:])
    gate = 'HIDDEN_RERUN = _RERUN_ENV not in {"", "0", "false", "no", "off"}\n'
    code = replace_once(code, gate, gate +
        'if HIDDEN_RERUN:\n    raise RuntimeError("Public-only diagnostic refuses a competition rerun")\n')
    live = (ROOT / 'scripts/opencode_public2h_live_20260918.py').read_text()
    code = append_after_function(code, '_score_checkpoint_isolated', live)
    code = replace_once(code, '            "multi_test_task_count": multi_count,\n',
        '            "multi_test_task_count": multi_count,\n'
        '            "query_count": sum(len(t["test"]) for t in challenges.values()),\n')
    code = replace_once(code, '    event = {\n        "schema": "arc-submission-observation-v2",',
        '    live_checkpoint(payload, bound, score_result[2] if score_result is not None else None, checkpoint_id, observed)\n'
        '    event = {\n        "schema": "arc-submission-observation-v2",')
    code = replace_once(code, '        print("ARC_PUBLIC_SCORE_OBSERVATION " + json.dumps(event, sort_keys=True), flush=True)',
        '        # Detailed observation retained in observations.jsonl; ARC_LIVE is the display.')
    code = replace_once(code, '        print("ARC_SUBMISSION_OBSERVATION " + json.dumps(event, sort_keys=True), flush=True)',
        '        # Missing-label/scorer status appears in ARC_LIVE.')
    code = replace_once(code, '    print("ARC_RUNTIME_PROGRESS " + json.dumps(progress, sort_keys=True), flush=True)',
        '    with (WORK / "runtime_observations.jsonl").open("a") as stream:\n'
        '        stream.write(json.dumps(progress, sort_keys=True) + "\\n")\n'
        '    live_tick()')
    from create_opencode_kaggle_repair_20260918 import replace_node
    defs = {n.name: ast.get_source_segment(code,n) for n in ast.parse(code).body if isinstance(n,ast.FunctionDef)}
    runner = replace_once(defs['run_runner'], '    RUNNER = None\n',
        '    live_tick(force=True)\n    RUNNER = None\n')
    code = replace_node(code, 'run_runner', runner)
    finish = replace_once(defs['archive_and_finish'], '    write_json("RECEIPT_PREARCHIVE.json", STATE)',
        '    live_tick(force=True, final=True)\n    write_json("RECEIPT_PREARCHIVE.json", STATE)')
    code = replace_node(code, 'archive_and_finish', finish)
    code = code.replace('"startup_inclusive_elapsed_seconds": event.get("startup_inclusive_elapsed_seconds"),',
        '"startup_inclusive_elapsed_seconds": event.get("startup_inclusive_observed_seconds"),')
    compile(code, '<public-two-hour-diagnostic>', 'exec')
    nb['cells'][1].update(source=code.splitlines(keepends=True), outputs=[], execution_count=None)
    nb['cells'][0]['source'] = ['# OpenCode public evaluation: two-hour live diagnostic\n',
        'Same solver/model/prompt/seed/order/concurrency as audited v12; only visible duration and telemetry change.\n',
        'Live query top-2 score, task-average score, verified prediction coverage and task lifecycle every 30 seconds.\n',
        'One-hour and final snapshots retain actual observation times. No competition submission; hidden reruns refused.\n']
    nb['metadata']['arc2026_opencode_multitest_first'] = meta.copy()
    OUT.write_text(json.dumps(nb, indent=1) + '\n')
    DIST.mkdir(parents=True, exist_ok=True)
    target = DIST / 'public2h-live.ipynb'
    target.write_bytes(OUT.read_bytes())
    metadata = dict(id=SLUG, title='OpenCode L4x4 Public Eval 2h Live Score',
        code_file=target.name, language='python', kernel_type='notebook', is_private=True,
        enable_gpu=True, enable_tpu=False, enable_internet=False,
        dataset_sources=[meta['model_dataset'], meta['wheel_dataset'], meta['runtime_dataset']],
        competition_sources=['arc-prize-2026-arc-agi-2'], kernel_sources=[], model_sources=[],
        machine_shape='NvidiaL4', docker_image=meta['docker_image'])
    (DIST / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    receipt = dict(source_sha256=SOURCE_SHA, code_sha256=hashlib.sha256(code.encode()).hexdigest(),
        notebook_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(), kernel=SLUG,
        visible_budget_seconds=7200, solver_context=65536, output_limit=32768, concurrency=8,
        modified_bundle_files=[name for name in files if files[name] != original_files.get(name)],
        hidden_rerun_refused=True, competition_submission=False)
    (DIST / 'BUILD_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return code, files


if __name__ == '__main__':
    build()
