#!/usr/bin/env python3
"""Read-only forwarded-payload gate, matched by task prompt rather than arrival."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs'
HOST = 'ubuntu@192.222.56.189'
SOURCE = 'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1'
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_control_20260914_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_tool_visibility_pruned_20260914_v1'
OUTPUT = ROOT / 'docs/experiments/opencode_c15_tool_visibility_forwarded_payload_20260914.json'
EXTRACT = '''import hashlib,json,pathlib,sys
base=pathlib.Path(sys.argv[1])
seen=set()
for raw in sorted(base.glob("*/request.body"))[:128]:
    forwarded=raw.with_name("forwarded_request.body")
    path=forwarded if forwarded.is_file() else raw
    try: body=json.loads(path.read_text())
    except (OSError,ValueError): continue
    tools=body.get("tools") or []
    if not tools: continue
    # Only initial task requests: later rounds contain assistant/tool history.
    if any(m.get("role") not in ("system","user") for m in body.get("messages",[])): continue
    names={t.get("function",{}).get("name"):t for t in tools}
    if not names or None in names: continue
    systems=[m.get("content") for m in body.get("messages",[]) if m.get("role")=="system"]
    if not systems or not isinstance(systems[0],str): continue
    users=[m.get("content") for m in body.get("messages",[]) if m.get("role")=="user"]
    if len(users)!=1: continue
    canonical=lambda obj:json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
    user_hash=hashlib.sha256(canonical(users[0])).hexdigest()
    if user_hash in seen: continue
    seen.add(user_hash)
    result={"request_path":str(path),"request_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "payload_without_tools_sha256":hashlib.sha256(canonical({k:v for k,v in body.items() if k!="tools"})).hexdigest(),
        "system_sha256":hashlib.sha256(canonical(systems)).hexdigest(),
        "system_characters":sum(len(s) for s in systems),
        "first_user_sha256":hashlib.sha256(canonical(users[0])).hexdigest() if users else None,
        "tools":list(names),"tool_schema_sha256":{n:hashlib.sha256(canonical(t)).hexdigest() for n,t in names.items()},
        "settings":{k:body.get(k) for k in ("model","temperature","top_p","max_tokens","stream","chat_template_kwargs")}}
    print(json.dumps(result,sort_keys=True))
'''


def remote_initial_requests(run_id: str) -> list[dict]:
    path = f'{REMOTE}/{run_id}/text/http_capture'
    command = shlex.join(['python3', '-c', EXTRACT, path])
    raw = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                                   HOST, command], text=True, timeout=30).strip()
    if not raw:
        raise RuntimeError(f'no forwarded initial task request yet: {run_id}')
    return [json.loads(line) for line in raw.splitlines()]


def matched_initial_requests(control: list[dict], treatment: list[dict]) -> list[tuple[dict, dict]]:
    """Concurrency can reorder the first arrivals even with an identical plan."""
    left = {row['first_user_sha256']: row for row in control}
    right = {row['first_user_sha256']: row for row in treatment}
    shared = sorted(left.keys() & right.keys())
    if not shared:
        raise ValueError('no identical initial task prompts captured in both arms yet')
    pairs = [(left[key], right[key]) for key in shared]
    for a, b in pairs:
        if a['payload_without_tools_sha256'] != b['payload_without_tools_sha256']:
            raise ValueError(f'matched initial task payload differs beyond tool visibility: {a["first_user_sha256"]}')
    return pairs


def main() -> None:
    requests = {name: remote_initial_requests(name) for name in (SOURCE, CONTROL, TREATMENT)}
    pairs = matched_initial_requests(requests[CONTROL], requests[TREATMENT])
    control, treatment = pairs[0]
    source = requests[SOURCE][0]
    rows = {SOURCE: source, CONTROL: control, TREATMENT: treatment}
    expected_source = ['bash', 'edit', 'glob', 'grep', 'read', 'skill', 'task', 'todowrite', 'write']
    expected_pruned = ['bash', 'edit', 'glob', 'read', 'task', 'write']
    if (source['tools'] != expected_source or control['tools'] != expected_source
            or treatment['tools'] != expected_pruned):
        raise ValueError('forwarded tool names differ from the frozen hypothesis')
    if len({row['system_sha256'] for row in rows.values()}) != 1:
        raise ValueError('model-facing system prompts differ')
    for left, right in pairs:
        if left['tools'] != expected_source or right['tools'] != expected_pruned:
            raise ValueError('matched task tool names differ from the frozen hypothesis')
    if len({json.dumps(row['settings'], sort_keys=True) for row in rows.values()}) != 1:
        raise ValueError('forwarded model settings differ')
    for name in expected_pruned:
        if len({row['tool_schema_sha256'][name] for row in rows.values()}) != 1:
            raise ValueError(f'preserved tool schema changed: {name}')
    result = {'schema': 'opencode-c15-tool-visibility-forwarded-payload-v2',
              'status': 'forwarded_payload_mechanism_verified_not_score_result',
              'source_run_id': SOURCE, 'control_run_id': CONTROL,
              'treatment_run_id': TREATMENT, 'rows': rows,
              'matching': 'identical initial user-prompt hash, independent of request arrival order',
              'request_prefix_limit_per_run': 128,
              'matched_initial_task_count': len(pairs),
              'matched_initial_requests': [{'control': a, 'treatment': b} for a, b in pairs],
              'query_labels_deployed': False,
              'caveat': 'Captured matched initial task requests only; inspect full traffic and scores after terminal.'}
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
