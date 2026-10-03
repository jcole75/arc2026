import collections
import hashlib
import json
from pathlib import Path

ROOT = Path('/lambda/nfs/east-3/arc2026-drm/runs')
RUNS = {
    'record18': ('opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1', 'text/pilot', 'text/http_capture'),
    'multi15': ('opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1', 'text/pilot', 'text/http_capture'),
    'r49_base': ('arc2_rlvr_rescue_reclaim_r49_20260923', 'work/dev32/base', 'work/dev32/base/capture'),
}

def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

def text_content(message):
    content = message.get('content')
    if isinstance(content, list):
        content = '\n'.join(x.get('text', '') for x in content if isinstance(x, dict))
    return content if isinstance(content, str) else ''

def unquote(text):
    try:
        parsed = json.loads(text, strict=False)
        return parsed if isinstance(parsed, str) else text
    except (ValueError, TypeError):
        return text

def kind(text):
    if text.startswith('Implement the ARC transformation as executable code.'):
        return 'initial_task'
    if text.startswith('The initial exploration budget ended before solver.py was changed.'):
        return 'no_write_rescue'
    if text.startswith('Your candidate is saved in solver.py.'):
        return 'first_candidate_thinking_repair'
    return 'other'

out = {}
for label, (run, records_rel, capture_rel) in RUNS.items():
    root = ROOT / run
    records_path = root / records_rel / 'records.json'
    rows = json.loads(records_path.read_text())['records']
    tasks = {}
    for row in rows:
        tasks.setdefault(row['task_id'], row)
    summary = {
        'run': run, 'records_path': str(records_path),
        'task_records': len(tasks), 'task_records_with_stages': sum(bool(row.get('stages')) for row in tasks.values()), 'output_records': len(rows),
        'stage_counts_completed_tasks': dict(collections.Counter(s['name'] for row in tasks.values() for s in row.get('stages', []))),
        'selected_task_prompt': tasks['247ef758']['prompt'],
        'selected_task_prompt_sha256': sha(tasks['247ef758']['prompt']),
        'selected_task_stages': [{
            'name': stage['name'], 'seconds': stage['seconds'],
            'thinking_override': stage.get('thinking_override'),
            'model_result': {key: value for key, value in stage.get('model_result', {}).items() if key in {'stop_reason', 'timed_out', 'first_candidate_stop', 'training_pass_stop'}},
        } for stage in tasks['247ef758']['stages']],
        'config': json.loads((root / records_rel / 'scratch/scratch_247ef758/opencode.json').read_text()),
        'artifact_contract': (root / records_rel / 'scratch/scratch_247ef758/autonomous-artifact-contract.txt').read_text(),
    }
    systems = {}
    prompts = {}
    tools = collections.Counter()
    request_kinds = collections.Counter()
    others = {}
    request_count = 0
    selected_initial = None
    for path in sorted((root / capture_rel).glob('*/request.body')):
        try:
            request = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        messages = request.get('messages', [])
        if not messages:
            continue
        request_count += 1
        for message in messages:
            if message.get('role') != 'system':
                continue
            text = text_content(message)
            h = sha(text)
            if h not in systems:
                systems[h] = {'text': text, 'first_request': str(path), 'requests': 0}
            systems[h]['requests'] += 1
        tools[sha(json.dumps(request.get('tools', []), sort_keys=True))] += 1
        users = [text_content(m) for m in messages if m.get('role') == 'user']
        last_user = unquote(users[-1]) if users else ''
        k = kind(last_user)
        request_kinds[k] += 1
        if k in {'no_write_rescue', 'first_candidate_thinking_repair'}:
            h = sha(last_user)
            if h not in prompts:
                prompts[h] = {'kind': k, 'text': last_user, 'first_request': str(path), 'requests': 0, 'request_options': {key: value for key, value in request.items() if key not in {'messages', 'tools'}}}
            prompts[h]['requests'] += 1
        if k == 'other':
            h = sha(last_user)
            if h not in others:
                others[h] = {'text_prefix': last_user[:500], 'characters': len(last_user), 'first_request': str(path), 'requests': 0}
                if len(last_user) < 6000:
                    others[h]['text'] = last_user
            others[h]['requests'] += 1
        if selected_initial is None and len(messages) == 2 and users and unquote(users[0]) == tasks['247ef758']['prompt']:
            selected_initial = {'request_path': str(path), 'wire_user_prompt': users[0], 'system_prompt': text_content(messages[0]), 'request_options': {key: value for key, value in request.items() if key not in {'messages', 'tools'}}, 'tools': request.get('tools', [])}
    summary.update(request_count=request_count, system_prompts=systems, tool_schema_counts=dict(tools), stage_prompt_variants=prompts, last_user_kind_counts=dict(request_kinds), other_user_prompts=others, selected_initial_request=selected_initial)
    out[label] = summary
print(json.dumps(out))
