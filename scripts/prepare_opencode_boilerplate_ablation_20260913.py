#!/usr/bin/env python3
"""Freeze a short-prompt arm that removes only OpenCode's appended boilerplate.

The source is the already frozen short-prompt arm. Its model, panel, task
prompt, runtime and capture proxy stay the same; only the model-facing system
message suffix is removed. The raw and forwarded HTTP bodies are both kept.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_prompt_short_n30_c16_20260913_v1'
RUN_ID = 'opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1'
PREDECESSOR_ID = 'opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1'
SOURCE = ARCHIVE / f'{SOURCE_ID}_prepared/bundle'
DESTINATION = ARCHIVE / f'{RUN_ID}_prepared'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(path: Path, before: str, after: str) -> None:
    source = path.read_text()
    if source.count(before) != 1:
        raise RuntimeError(f'Expected one anchor in {path}: {before[:60]!r}')
    path.write_text(source.replace(before, after, 1))


FILTER = '''def strip_known_opencode_suffix(body: bytes) -> tuple[bytes, dict]:
    """Preserve the entire request unless the pinned generated suffix matches."""
    try:
        payload = json.loads(body)
        messages = payload.get('messages')
        systems = [m for m in messages if isinstance(m, dict) and m.get('role') == 'system']
        if len(systems) != 1 or not isinstance(systems[0].get('content'), str):
            raise ValueError('not_one_text_system_message')
        original = systems[0]['content']
        marker = '\\nYou are powered by the model named '
        if original.count(marker) != 1:
            raise ValueError('model_marker_not_unique')
        kept, suffix = original.split(marker, 1)
        if ('Here is some useful information about the environment you are running in:' not in suffix
                or suffix.count('<env>') != 1 or suffix.count('</env>') != 1):
            raise ValueError('environment_marker_unrecognized')
        tail = suffix.split('</env>', 1)[1].strip()
        if tail and not (tail.startswith('Skills provide specialized instructions and workflows')
                         and tail.endswith('</available_skills>')):
            raise ValueError('suffix_tail_unrecognized')
        kept = kept.rstrip()
        if not kept:
            raise ValueError('empty_system_prompt')
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return body, {'requested': True, 'stripped': False, 'reason': str(exc)}
    systems[0]['content'] = kept
    forwarded = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode()
    return forwarded, {
        'requested': True, 'stripped': True,
        'removed_characters': len(original) - len(kept),
        'original_system_sha256': sha256_bytes(original.encode()),
        'forwarded_system_sha256': sha256_bytes(kept.encode()),
    }


'''


def main() -> None:
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    assert source_plan['run_id'] == SOURCE_ID
    assert source_plan['task_count'] == 30 and source_plan['query_count'] == 43
    assert source_plan['concurrency'] == 16 and source_plan['external_budget_seconds'] == 3600
    bundle = DESTINATION / 'bundle'
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    remote = REMOTE_BASE / RUN_ID
    plan = json.loads(json.dumps(source_plan))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-rlm27-prompt-short-stripped-20260913',
        'predecessor': str(REMOTE_BASE / PREDECESSOR_ID),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID, 'source_bundle': str(SOURCE),
        'prompt_ablation': 'short_stripped',
        'capture_strip_opencode_boilerplate': True,
        'comparison_scope': 'Same frozen short arm except the proxy removes OpenCode model/environment/skill suffix from the model-facing system message.',
        'purpose': 'Measure the additive effect and token savings of removing generated OpenCode boilerplate.',
        'query_labels_deployed': False, 'query_outputs_on_remote': False,
    })

    runner = bundle / 'scripts/run_rlm_vision_pair.py'
    anchor = "                    '--capture-root', str(folder / 'http_capture')]\n"
    replace_once(runner, anchor, anchor +
                 "                if plan.get('capture_strip_opencode_boilerplate'):\n"
                 "                    proxy_command.append('--strip-opencode-boilerplate')\n")
    compile(runner.read_text(), str(runner), 'exec')

    proxy = bundle / 'scripts/capture_openai_http_traffic.py'
    replace_once(proxy, 'def atomic_json(path: Path, payload: object) -> None:\n',
                 FILTER + 'def atomic_json(path: Path, payload: object) -> None:\n')
    replace_once(proxy,
        '            (capture_dir / "request.body").write_bytes(request_body)\n',
        '            (capture_dir / "request.body").write_bytes(request_body)\n'
        '            forwarded_body = request_body\n'
        '            prompt_filter = {"requested": False, "stripped": False}\n'
        '            if (getattr(self.server, "strip_opencode_boilerplate", False)\n'
        '                    and self.command == "POST"\n'
        '                    and self.path.split("?", 1)[0] == "/v1/chat/completions"):\n'
        '                forwarded_body, prompt_filter = strip_known_opencode_suffix(request_body)\n'
        '            if forwarded_body != request_body:\n'
        '                (capture_dir / "forwarded_request.body").write_bytes(forwarded_body)\n')
    replace_once(proxy,
        '                    "body_sha256": sha256_bytes(request_body),\n',
        '                    "body_sha256": sha256_bytes(request_body),\n'
        '                    "forwarded_body_sha256": sha256_bytes(forwarded_body),\n'
        '                    "prompt_filter": prompt_filter,\n')
    replace_once(proxy,
        '                forwarded_headers["Content-Length"] = str(len(request_body))\n',
        '                forwarded_headers["Content-Length"] = str(len(forwarded_body))\n')
    replace_once(proxy,
        '                body=request_body if request_body else None,\n',
        '                body=forwarded_body if forwarded_body else None,\n')
    replace_once(proxy,
        '    parser.add_argument("--connect-timeout", type=float, default=1800.0)\n',
        '    parser.add_argument("--connect-timeout", type=float, default=1800.0)\n'
        '    parser.add_argument("--strip-opencode-boilerplate", action="store_true")\n')
    replace_once(proxy,
        '    print(\n        json.dumps(\n            {\n                "event": "capture_proxy_ready",\n',
        '    server.strip_opencode_boilerplate = args.strip_opencode_boilerplate\n'
        '    print(\n        json.dumps(\n            {\n                "event": "capture_proxy_ready",\n')
    compile(proxy.read_text(), str(proxy), 'exec')

    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    files = sorted(p for p in bundle.rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo'))
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(bundle)}\n' for p in files))
    sys.path.insert(0, str(bundle / 'scripts'))
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(bundle)
    import importlib.util
    spec = importlib.util.spec_from_file_location('frozen_capture', proxy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    example = ("Solve with training examples.\nYou are powered by the model named qwen. "
               "The exact model ID is llama.cpp/qwen\nHere is some useful information about the "
               "environment you are running in:\n<env>\n  Working directory: /workspace\n</env>")
    original = json.dumps({'model': 'qwen', 'messages': [
        {'role': 'system', 'content': example},
        {'role': 'user', 'content': 'Run python3 tests.py against training pairs.'}]}).encode()
    forwarded, receipt = module.strip_known_opencode_suffix(original)
    assert receipt['stripped'] and json.loads(forwarded)['messages'][0]['content'] == 'Solve with training examples.'
    assert json.loads(forwarded)['messages'][1] == json.loads(original)['messages'][1]
    DESTINATION.joinpath('PREPARATION_RECEIPT.json').write_text(json.dumps({
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'filter_smoke': receipt, 'query_labels_deployed': False,
    }, indent=2, sort_keys=True) + '\n')
    print(f'{RUN_ID}: prepared')


if __name__ == '__main__':
    main()
