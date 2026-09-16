#!/usr/bin/env python3
"""Archive a terminal GH200 prompt run's raw HTTP capture with integrity receipts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time


HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
REMOTE_BASE = '/lambda/nfs/east-3/arc2026-drm/runs'
ARCHIVE_BASE = Path('/media/jcole75/8T/arc2026-runs')
ALLOWED = (
    'opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1',
    'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1',
    'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1',
    'opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_repetition_guard24_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260912_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_tool_visibility_control_20260914_v1',
    'opencode_rlm27_ctx65k_n30_c15_tool_visibility_pruned_20260914_v1',
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id', choices=ALLOWED)
    args = parser.parse_args()
    run_id = args.run_id
    remote_run = f'{REMOTE_BASE}/{run_id}'
    terminal = subprocess.run(['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                               HOST, 'test', '-e', f'{remote_run}/TERMINAL'], timeout=15)
    if terminal.returncode != 0:
        raise RuntimeError('Remote run has no terminal marker; do not archive an active capture')
    remote_capture = f'{remote_run}/text/http_capture'
    archive = ARCHIVE_BASE / f'{run_id}_capture_archive'
    capture = archive / 'http_capture'
    if (archive / 'HTTP_CAPTURE_SHA256_MANIFEST.json').exists():
        raise FileExistsError('Capture manifest already exists; archive is immutable')
    capture.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-a', '--partial', '-e',
                    f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
                    f'{HOST}:{remote_capture}/', f'{capture}/'], check=True, timeout=1800)
    files = []
    for path in sorted(capture.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Symlink in HTTP capture: {path}')
        if path.is_file():
            files.append({'path': str(path.relative_to(capture)), 'size': path.stat().st_size,
                          'sha256': sha(path)})
    manifest_path = archive / 'HTTP_CAPTURE_SHA256_MANIFEST.json'
    write(manifest_path, {'source_run': run_id, 'source_path': remote_capture,
                          'archive_completed_unix': time.time(), 'transfer_exit_code': 0,
                          'file_count': len(files), 'total_bytes': sum(row['size'] for row in files),
                          'files': files})
    issues = []
    complete = Counter()
    status = Counter()
    request_dirs = sorted(path.parent for path in capture.glob('*/request.body'))
    results = sorted(capture.glob('*/result.json'))
    missing_result = [path.name for path in request_dirs if not (path / 'result.json').is_file()]
    for folder in request_dirs:
        forwarded = folder / 'forwarded_request.body'
        if forwarded.exists():
            info_path = folder / 'request.json'
            if not info_path.is_file() or sha(forwarded) != json.loads(info_path.read_text()).get('forwarded_body_sha256'):
                issues.append({'capture': folder.name, 'file': forwarded.name,
                               'reason': 'forwarded request hash mismatch'})
    for result_path in results:
        result = json.loads(result_path.read_text())
        folder = result_path.parent
        complete[str(result.get('complete'))] += 1
        status[str(result.get('upstream_status'))] += 1
        for key, name in [('request_body', 'request.body'), ('response_body',
                           'response.body' if result.get('complete') else 'response.body.partial')]:
            path = folder / name
            expected_size = result.get(f'{key}_bytes')
            expected_sha = result.get(f'{key}_sha256')
            if not path.is_file() or path.stat().st_size != expected_size or sha(path) != expected_sha:
                issues.append({'capture': folder.name, 'file': name, 'reason': 'result hash or size mismatch'})
    write(archive / 'CAPTURE_INTEGRITY.json', {
        'source_manifest': str(manifest_path), 'source_manifest_sha256': sha(manifest_path),
        'checked_unix': time.time(), 'request_count': len(request_dirs),
        'result_count': len(results), 'missing_result_captures': missing_result,
        'complete_counts': dict(complete), 'upstream_status_counts': dict(status),
        'issues': issues,
        'note': 'Incomplete responses retain only their observed prefix; the unknown tail is an audit gap.',
    })
    print(json.dumps({'archive': str(archive), 'files': len(files),
                      'bytes': sum(row['size'] for row in files), 'results': len(results),
                      'issues': len(issues)}))
    if issues:
        raise RuntimeError('HTTP capture integrity issues found')


if __name__ == '__main__':
    main()
