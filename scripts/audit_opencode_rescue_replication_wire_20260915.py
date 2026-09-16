#!/usr/bin/env python3
"""Compare live seed-15 OFF root requests with the frozen seed-10 OFF wire."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = 'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1'
CURRENT = 'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260915_replication_20260915_v1'
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs'
OUT = ROOT / 'docs/experiments/opencode_c15_onoff_seed15_off_live_wire_audit_20260915.json'


REMOTE_CODE = r'''
import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1])
rows=[]
for path in sorted(root.glob('*/request.body')):
    try: sequence=int(path.parent.name.split('_',1)[0])
    except (TypeError,ValueError): continue
    if sequence > 15:
        continue
    try: body=json.loads(path.read_text())
    except (OSError,ValueError): continue
    messages=body.get('messages') or []
    if [m.get('role') for m in messages] != ['system','user']:
        continue
    user=json.dumps(messages[1].get('content'),sort_keys=True,separators=(',',':'))
    normalized=dict(body); normalized['seed']='<SEED>'
    wire=json.dumps(normalized,sort_keys=True,separators=(',',':'))
    rows.append({
      'request_id':path.parent.name,
      'user_prompt_sha256':hashlib.sha256(user.encode()).hexdigest(),
      'normalized_body_sha256':hashlib.sha256(wire.encode()).hexdigest(),
      'seed':body.get('seed'),
      'model':body.get('model'),
      'max_tokens':body.get('max_tokens'),
      'roles':[m.get('role') for m in messages],
      'tool_names':[t.get('function',{}).get('name') for t in body.get('tools') or []],
    })
print(json.dumps(rows))
'''


def fetch(run_id: str) -> list[dict]:
    capture = f'{REMOTE}/{run_id}/text/http_capture'
    command = 'python3 -c ' + shlex.quote(REMOTE_CODE) + ' ' + shlex.quote(capture)
    raw = subprocess.check_output([
        'ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=8', 'ubuntu@192.222.56.189', command,
    ], text=True, timeout=45)
    value = json.loads(raw)
    if not isinstance(value, list):
        raise RuntimeError('remote request inventory is not a list')
    return value


def indexed(rows: list[dict], run_id: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = row['user_prompt_sha256']
        if key in result:
            raise RuntimeError(f'{run_id}: duplicate initial user prompt hash')
        result[key] = row
    return result


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    reference = indexed(fetch(REFERENCE), REFERENCE)
    current = indexed(fetch(CURRENT), CURRENT)
    if len(reference) != 15 or len(current) != 15:
        raise RuntimeError(f'unexpected initial root request counts: {len(reference)} / {len(current)}')
    missing = sorted(set(current) - set(reference))
    comparisons = []
    for prompt_hash in sorted(current):
        now, prior = current[prompt_hash], reference.get(prompt_hash, {})
        comparisons.append({
            'user_prompt_sha256': prompt_hash,
            'current_request_id': now['request_id'],
            'reference_request_id': prior.get('request_id'),
            'normalized_body_equal': now.get('normalized_body_sha256') == prior.get('normalized_body_sha256'),
            'current_seed': now.get('seed'),
            'reference_seed': prior.get('seed'),
        })
    result = {
        'schema': 'opencode-c15-onoff-seed15-off-live-wire-v1',
        'status': 'first_wave_live_wire_match' if (
            not missing
            and all(row['normalized_body_equal'] for row in comparisons)
            and all(row['current_seed'] == 20260915 and row['reference_seed'] == 20260910
                    for row in comparisons)
        ) else 'live_wire_mismatch',
        'captured_unix': time.time(),
        'reference_run_id': REFERENCE,
        'current_run_id': CURRENT,
        'reference_initial_root_requests': len(reference),
        'current_initial_root_requests': len(current),
        'current_prompts_missing_from_reference': missing,
        'all_current_normalized_bodies_equal_reference': all(
            row['normalized_body_equal'] for row in comparisons
        ),
        'all_seeds_changed_20260910_to_20260915': all(
            row['current_seed'] == 20260915 and row['reference_seed'] == 20260910
            for row in comparisons
        ),
        'comparisons': comparisons,
        'query_labels_deployed': False,
        'limit': (
            'Matches the 15 initial root requests admitted before any task returned. It does not cover '
            'later continuations, later task admission, terminal scoring, or the other three fresh arms.'
        ),
    }
    if result['status'] != 'first_wave_live_wire_match':
        raise RuntimeError(json.dumps(result, sort_keys=True))
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUT)


if __name__ == '__main__':
    main()
