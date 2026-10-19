#!/usr/bin/env python3
"""Public-only two-hour diagnostic built from the exact completed v12 source."""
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
BASE = ROOT / 'notebooks/arc2026-opencode-l4x4-repaired-20260918.ipynb'
OUT = ROOT / 'notebooks/arc2026-opencode-public2h-live-verified-20260918.ipynb'
DIST = ROOT / 'dist/kaggle-kernels/opencode-public2h-live-verified-20260918'
SLUG = 'jcole75/opencode-public2h-live-verified-20260918'
BASE_SHA = '44081f932a3e50914b019b831a05ea8b6fe448f0d566465a2c1bf236042e1412'
LIFECYCLE = 'opencode_public2h_lifecycle_verified_20260918'
LIVE = 'opencode_public2h_live_verified_20260918'


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected one patch anchor: {old[:100]!r}; found {text.count(old)}')
    return text.replace(old, new, 1)


def replace_last(text, old, new):
    before, found, after = text.rpartition(old)
    if not found:
        raise ValueError("Missing final function patch anchor")
    return before + new + after


def repack(files, modes):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.PAX_FORMAT) as tar:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), modes.get(name, 0o644), 0
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(buffer.getvalue(), mtime=0)


def build():
    nb = json.loads(BASE.read_text())
    code = ''.join(nb['cells'][1]['source'])
    if hashlib.sha256(code.encode()).hexdigest() != BASE_SHA:
        raise ValueError('Completed v12 source changed; refusing an unmatched diagnostic')
    node = next(n for n in ast.parse(code).body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'CONSTANTS' for t in n.targets))
    constants = ast.literal_eval(node.value)
    packed = gzip.decompress(base64.b64decode(constants['BUNDLE_B64']))
    with tarfile.open(fileobj=io.BytesIO(packed), mode='r:gz') as tar:
        files = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
        modes = {m.name: m.mode for m in tar.getmembers() if m.isfile()}
    original_hashes = {name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
    files['scripts/' + LIFECYCLE + '.py'] = (ROOT / 'scripts' / (LIFECYCLE + '.py')).read_bytes()
    for filename, function, decorator in (
        ('scripts/run_nvarc_opencode_fallback.py', 'def _evaluate_job(', 'instrument_job'),
        ('scripts/eval_opencode_precommit_reconcile_arc2.py', 'def run_stage(', 'instrument_stage')):
        text = files[filename].decode()
        text = replace_once(text, function,
            f'from {LIFECYCLE} import {decorator}\n\n@{decorator}\n' + function)
        files[filename] = text.encode()
    for name, data in files.items():
        if name.endswith('.py'):
            compile(data, name, 'exec')
    files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n'
        for name,data in sorted(files.items()) if name != 'SHA256SUMS').encode()
    packed = repack(files, modes)
    constants['BUNDLE_B64'] = base64.b64encode(gzip.compress(packed, mtime=0)).decode()
    meta = constants['METADATA']
    meta.update(run_id='opencode_public2h_live_verified_20260918', visible_max_seconds=7200.0,
        hidden_rerun_enabled=False, public_only_diagnostic=True, baseline_code_sha256=BASE_SHA,
        intervention='visible duration and host-only reporting; no inference policy change',
        live_report_interval_seconds=30, snapshot_seconds=[1800,3600,5400,7200],
        bundle_archive_sha256=hashlib.sha256(packed).hexdigest(),
        transport_manifest_sha256=hashlib.sha256(files['SHA256SUMS']).hexdigest())
    lines = code.splitlines(keepends=True)
    code = ''.join(lines[:node.lineno-1]) + 'CONSTANTS = ' + repr(constants) + '\n' + ''.join(lines[node.end_lineno:])
    gate = 'HIDDEN_RERUN = _RERUN_ENV not in {"", "0", "false", "no", "off"}\n'
    code = replace_once(code, gate, gate +
        'if HIDDEN_RERUN:\n    raise RuntimeError("Public-only diagnostic refuses competition reruns")\n')
    live = (ROOT / 'scripts' / (LIVE + '.py')).read_text()
    code = replace_once(code, 'def _observe_submission(payload, path):', live + '\n\ndef _observe_submission(payload, path):')
    code = replace_once(code, '    LAST_OBSERVED_CHECKPOINT_ID = checkpoint_id\n    return event',
        '    live_checkpoint(payload, bound, score_result[2] if score_result else None, checkpoint_id, observed)\n'
        '    LAST_OBSERVED_CHECKPOINT_ID = checkpoint_id\n    return event')
    code = replace_once(code, '            "task_count": len(challenges), "selected_task_ids": ids,',
        '            "task_count": len(challenges), "query_count": sum(len(t["test"]) for t in challenges.values()), "selected_task_ids": ids,')
    code = replace_once(code, '        write_json("COMPETITION_INPUT.json", STATE["competition"])\n',
        '        write_json("COMPETITION_INPUT.json", STATE["competition"])\n        live_tick(force=True)\n')
    code = replace_once(code, '    print("ARC_RUNTIME_PROGRESS " + json.dumps(progress, sort_keys=True), flush=True)',
        '    try:\n        with (WORK / "runtime_progress.jsonl").open("a") as stream:\n'
        '            stream.write(json.dumps(progress, sort_keys=True) + "\\n")\n'
        '    except OSError as exc:\n        STATE["runtime_log_error"] = type(exc).__name__\n'
        '    STATE["live_phase"] = phase\n    live_tick()')
    code = replace_last(code, '    STATE["elapsed_seconds_before_archive"] = now() - STARTED\n',
        '    STATE["elapsed_seconds_before_archive"] = now() - STARTED\n'
        '    STATE["live_phase"] = "finished"\n    live_tick(force=True, final=True)\n')
    code = replace_once(code, '    STATE["public_scorer"]["process_returncode"] = completed.returncode\n',
        '    STATE["public_scorer"]["process_returncode"] = completed.returncode\n'
        '    if completed.returncode != 0:\n        STATE["public_scorer"]["last_error"] = completed.stderr[-600:]\n')
    # Correct the elapsed-time alias; retain legacy task-macro fields for compatibility.
    code = replace_once(code, '            "startup_inclusive_elapsed_seconds": event.get("startup_inclusive_elapsed_seconds"),',
        '            "startup_inclusive_elapsed_seconds": event.get("startup_inclusive_observed_seconds"),')
    code = replace_once(code, '            "official_top2_rate": score.get("official_top2_rate"),',
        '            "official_top2_rate": score.get("official_top2_rate"),\n'
        '            "query_top2_hits": score.get("query_top2_hits"),\n'
        '            "query_top2_rate": score["query_top2_hits"] / score["query_count"],\n'
        '            "legacy_rate_basis": "official_top2_rate is task-macro, not query accuracy",')
    code = replace_once(code, '            "official_top2_rate": event.get("official_top2_rate"),',
        '            "official_top2_rate": event.get("official_top2_rate"),\n'
        '            "query_top2_hits": event.get("query_top2_hits"),\n'
        '            "query_top2_rate": event.get("query_top2_rate"),')
    compile(code, '<public-two-hour>', 'exec')
    nb['cells'][0]['source'] = ['# Public-only OpenCode two-hour diagnostic\n',
        'Version 12 inference settings are unchanged. Live public top-2 query accuracy, verified coverage,\n',
        'task completion/censoring, and active-stage ages print every 30 seconds and at each checkpoint.\n',
        'The 7,200-second clock includes startup and cleanup; generation retains a finalization reserve.\n',
        'This diagnostic refuses competition reruns and is not a competition submission.\n']
    nb['cells'][1].update(source=code.splitlines(keepends=True), execution_count=None, outputs=[])
    nb['metadata']['arc2026_opencode_multitest_first'] = dict(meta)
    OUT.write_text(json.dumps(nb, indent=1) + '\n')
    DIST.mkdir(parents=True, exist_ok=True)
    target = DIST / 'opencode-public2h-live-verified-20260918.ipynb'
    target.write_bytes(OUT.read_bytes())
    metadata = dict(id=SLUG, title='OpenCode Public2h Live Verified 20260918',
        code_file=target.name, language='python', kernel_type='notebook', is_private=True,
        enable_gpu=True, enable_tpu=False, enable_internet=False,
        dataset_sources=[meta['model_dataset'], meta['wheel_dataset'], meta['runtime_dataset']],
        competition_sources=['arc-prize-2026-arc-agi-2'], kernel_sources=[], model_sources=[],
        machine_shape='NvidiaL4', docker_image=meta['docker_image'])
    (DIST / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    receipt = {'baseline_code_sha256':BASE_SHA, 'code_sha256':hashlib.sha256(code.encode()).hexdigest(),
        'notebook_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),
        'changed_bundle_files':[n for n,d in files.items() if original_hashes.get(n) != hashlib.sha256(d).hexdigest()],
        'unchanged_bundle_files':[n for n,d in files.items() if original_hashes.get(n) == hashlib.sha256(d).hexdigest()],
        'public_budget_seconds':7200, 'no_competition_submission':True,
        'kernel':SLUG, 'context_size':65536, 'concurrency':8}
    (DIST / 'BUILD_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    return code, files


if __name__ == '__main__':
    build()
