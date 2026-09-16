#!/usr/bin/env python3
"""Read saved OpenCode requests and tool events; never load query solutions."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics

ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
AUDIT = ARCHIVE / 'qwen38_swift_tool_prompt_audit_20260913'
RUNS = {
    'swift': AUDIT / 'swift',
    'base_partial': AUDIT / 'base',
    'nvfp4_vllm': ARCHIVE / 'opencode_rlm27_ctx65k_n30_c16_sjf_batch8192_20260913_v1/text',
}
STATIC = ('README.md', 'tests.py', 'arc_training_repl.py', 'arc_rlm_support.py',
          'opencode.json', 'rlm_config.json', 'autonomous-artifact-contract.txt')


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def stats(values):
    v = sorted(float(x) for x in values if x is not None)
    return {'n': len(v), 'sum': sum(v), 'min': v[0], 'median': statistics.median(v),
            'max': v[-1]} if v else {'n': 0}


def classify(tool, args, output, written):
    path = str(args.get('filePath', args.get('path', '')))
    command = str(args.get('command', ''))
    if tool in ('write', 'edit') and path.endswith('solver.py'):
        return 'solver_mutation'
    if tool == 'bash' and re.search(r'(?:>\s*solver\.py|open\([\'\"]solver\.py[\'\"],\s*[\'\"]w|Path\([\'\"]solver\.py[\'\"]\)\.write_text)', command):
        return 'solver_mutation'
    if tool == 'read':
        if Path(path).name in STATIC:
            return 'setup_source_read'
        if path.endswith('solver.py'):
            return 'solver_read' if written else 'solver_stub_read'
        if path.endswith('arc_data.json'):
            return 'raw_training_read'
        return 'other_file_read'
    if tool in ('glob', 'grep'):
        return 'workspace_discovery'
    if tool == 'bash':
        if re.search(r'python\d*\s+tests\.py', command):
            return 'training_verifier'
        if re.match(r'\s*(?:ls\b|pwd\b|find\b)', command):
            return 'workspace_discovery'
        if re.match(r'\s*(?:cat|head|sed)\b', command):
            if any(name in command for name in STATIC):
                return 'setup_source_read'
            if 'solver.py' in command:
                return 'solver_read' if written else 'solver_stub_read'
            if 'arc_data.json' in command:
                return 'raw_training_read'
        if 'arc_training_repl.py' in command or 'arc_data.json' in command:
            return 'training_inspection'
        return 'other_shell'
    return tool


def events(root):
    tasks = {}
    session_map = {}
    for directory in sorted((root / 'pilot/scratch').glob('scratch_*')):
        task = directory.name.removeprefix('scratch_')
        by_id = {}
        for f in sorted(directory.glob('.sandbox/*.events.jsonl')):
            if f.name == 'opencode.events.jsonl':
                continue
            for line in f.read_text(errors='replace').splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                part = e.get('part', {})
                key = (e.get('type'), part.get('id', part.get('callID')), e.get('timestamp'))
                e['stage'] = f.name.removesuffix('.events.jsonl')
                by_id.setdefault(key, e)
                sid = e.get('sessionID')
                if sid:
                    session_map[sid] = task
        ordered = sorted(by_id.values(), key=lambda e: e.get('timestamp', 0))
        tools = []
        written = False
        first_write = None
        steps = Counter()
        for e in ordered:
            stage = e['stage']
            if e.get('type') == 'step_start':
                steps[stage] += 1
            if e.get('type') != 'tool_use':
                continue
            part = e['part']; state = part.get('state', {}); args = state.get('input', {})
            out = state.get('output', state.get('error', ''))
            category = classify(part.get('tool', ''), args, out, written)
            time = state.get('time', {})
            t = {
                'tool': part.get('tool'), 'args': args, 'output': str(out),
                'category': category, 'stage': stage, 'step': steps[stage],
                'before_first_write': not written, 'call_id': part.get('callID'),
                'message_id': part.get('messageID'), 'session_id': e.get('sessionID'),
                'timestamp': e.get('timestamp', 0) / 1000,
                'duration_seconds': (time['end'] - time['start']) / 1000
                    if 'end' in time and 'start' in time else None,
                'status': state.get('status'),
                'error_marker': bool(re.search(r'Traceback \(most recent|NameError:|SyntaxError:|ModuleNotFoundError:|Error:|not found|timed out', str(out))),
            }
            tools.append(t)
            if category == 'solver_mutation':
                if first_write is None:
                    first_write = t['timestamp']
                written = True
        journal = []
        f = directory / 'training_repl_journal.jsonl'
        if f.exists():
            for line in f.read_text(errors='replace').splitlines():
                try: journal.append(json.loads(line))
                except ValueError: pass
        tasks[task] = {'tools': tools, 'steps': dict(steps), 'first_write_unix': first_write,
                       'journal': journal, 'directory': str(directory)}
    return tasks, session_map


def response(path):
    result = {'content': '', 'reasoning': '', 'tool_calls': {}, 'finish_reason': None}
    if not path.exists() and path.with_name('response.body.partial').exists():
        path = path.with_name('response.body.partial')
        result['partial_body'] = True
    try:
        raw = path.read_text(errors='replace')
    except OSError:
        return result
    lines = raw.splitlines() if raw.startswith('data:') else ['data: ' + raw]
    for line in lines:
        if not line.startswith('data:') or line[5:].strip() == '[DONE]':
            continue
        try: e = json.loads(line[5:])
        except ValueError: continue
        if 'timings' in e: result['timings'] = e['timings']
        for c in e.get('choices', []):
            if c.get('index', 0) != 0: continue
            if c.get('finish_reason'): result['finish_reason'] = c['finish_reason']
            delta = c.get('delta', c.get('message', {}))
            result['content'] += delta.get('content') or ''
            result['reasoning'] += delta.get('reasoning_content', delta.get('reasoning', '')) or ''
            for t in delta.get('tool_calls', []):
                target = result['tool_calls'].setdefault(t.get('index', 0), {'name': '', 'arguments': '', 'id': ''})
                f = t.get('function', {})
                target['name'] += f.get('name') or ''
                target['arguments'] += f.get('arguments') or ''
                target['id'] += t.get('id') or ''
    return result


def analyze(name, root):
    tasks, session_map = events(root)
    requests = []
    tool_categories = {t['call_id']: t['category'] for d in tasks.values() for t in d['tools']}
    tools_by_id = {t['call_id']: t for d in tasks.values() for t in d['tools']}
    initial = None
    for directory in sorted((root / 'http_capture').iterdir()):
        request = read(directory / 'request.body')
        meta = read(directory / 'request.json', {})
        final = read(directory / 'result.json', {})
        usage = read(directory / 'usage.json', {}).get('usage', final.get('usage', {})) or {}
        if not request: continue
        headers = dict(meta.get('headers', []))
        sid = headers.get('x-session-id', headers.get('x-session-affinity'))
        task = session_map.get(sid)
        res = response(directory / 'response.body')
        if initial is None and request.get('tools'):
            initial = request
        messages = request.get('messages', [])
        root_call = bool(request.get('tools'))
        categories = Counter()
        for t in res['tool_calls'].values():
            try: args = json.loads(t['arguments'])
            except ValueError: args = {}
            categories[tool_categories.get(t['id'], classify(t['name'], args, '', False))] += 1
        only_setup = bool(categories) and not set(categories) - {
            'workspace_discovery', 'setup_source_read', 'solver_stub_read'}
        linked_tools = [tools_by_id[t['id']] for t in res['tool_calls'].values() if t['id'] in tools_by_id]
        initial_setup = only_setup and bool(linked_tools) and all(
            t['stage'] == 'solver' and t['step'] <= 2 for t in linked_tools)
        requests.append({
            'capture': str(directory), 'session_id': sid, 'task_id': task,
            'root_call': root_call, 'sequence': meta.get('sequence'),
            'started_unix': meta.get('started_unix'), 'finished_unix': final.get('finished_unix'),
            'duration_seconds': final.get('duration_seconds'),
            'http_status': final.get('upstream_status'), 'error': final.get('error'),
            'complete': final.get('complete', False), 'usage': usage,
            'timings': res.get('timings'), 'only_setup': only_setup,
            'initial_setup_only': initial_setup,
            'stage': linked_tools[0]['stage'] if linked_tools else None,
            'response_body_partial': res.get('partial_body', False),
            'tool_categories': dict(categories),
            'finish_reason': res['finish_reason'], 'reasoning_chars': len(res['reasoning']),
            'content_chars': len(res['content']), 'tool_argument_chars': sum(len(t['arguments']) for t in res['tool_calls'].values()),
            'tool_message_chars': sum(len(str(m.get('content') or '')) for m in messages if m.get('role') == 'tool'),
            'bootstrap_tool_message_chars': sum(len(str(m.get('content') or '')) for m in messages
                if m.get('role') == 'tool' and tool_categories.get(m.get('tool_call_id')) in
                ('workspace_discovery', 'setup_source_read', 'solver_stub_read')),
            'message_count': len(messages),
            'user_message_chars': sum(len(str(m.get('content') or '')) for m in messages if m.get('role') == 'user'),
            'thinking_options': request.get('chat_template_kwargs', {}),
            'max_tokens': request.get('max_tokens'),
        })
    rows = []
    for task, d in tasks.items():
        rs = [r for r in requests if r['task_id'] == task]
        begins = [r['started_unix'] for r in rs if r['started_unix']]
        setup = [t for t in d['tools'] if t['category'] in ('workspace_discovery','setup_source_read','solver_stub_read')]
        signatures = Counter((t['tool'], json.dumps(t['args'], sort_keys=True)) for t in setup)
        rows.append({
            'task_id': task, 'requests': len(rs), 'tool_calls': len(d['tools']),
            'tools_by_category': dict(Counter(t['category'] for t in d['tools'])),
            'steps_by_stage': d['steps'], 'setup_calls': len(setup),
            'setup_output_chars': sum(len(t['output']) for t in setup),
            'setup_exact_duplicate_calls': sum(max(n-1,0) for n in signatures.values()),
            'setup_only_requests': sum(r['only_setup'] for r in rs),
            'setup_only_request_seconds': sum(r['duration_seconds'] or 0 for r in rs if r['only_setup']),
            'initial_setup_only_request_seconds': sum(r['duration_seconds'] or 0 for r in rs if r['initial_setup_only']),
            'first_write_seconds': d['first_write_unix']-min(begins) if d['first_write_unix'] and begins else None,
            'tool_runtime_seconds': sum(t['duration_seconds'] or 0 for t in d['tools']),
            'request_seconds': sum(r['duration_seconds'] or 0 for r in rs),
            'tool_error_markers': sum(t['error_marker'] for t in d['tools']),
            'training_repl_cells': len(d['journal']),
        })
    ts = [t for d in tasks.values() for t in d['tools']]
    finals = [r for r in requests if r['usage']]
    timing = [r['timings'] for r in requests if r.get('timings')]
    summary = {
        'root': str(root), 'tasks_started': len(tasks), 'request_count': len(requests),
        'requests_with_usage': len(finals), 'root_requests': sum(r['root_call'] for r in requests),
        'tool_calls': len(ts), 'tools_by_category': dict(Counter(t['category'] for t in ts)),
        'tool_names': dict(Counter(t['tool'] for t in ts)),
        'setup_only_requests': sum(r['only_setup'] for r in requests),
        'setup_only_request_seconds': sum(r['duration_seconds'] or 0 for r in requests if r['only_setup']),
        'initial_setup_only_requests': sum(r['initial_setup_only'] for r in requests),
        'initial_setup_only_request_seconds': sum(r['duration_seconds'] or 0 for r in requests if r['initial_setup_only']),
        'request_seconds': sum(r['duration_seconds'] or 0 for r in requests),
        'tool_duration_seconds': sum(t['duration_seconds'] or 0 for t in ts),
        'per_task_first_write_seconds': stats(r['first_write_seconds'] for r in rows),
        'per_task_setup_only_request_seconds': stats(r['setup_only_request_seconds'] for r in rows),
        'per_task_initial_setup_only_request_seconds': stats(r['initial_setup_only_request_seconds'] for r in rows),
        'per_task_setup_calls': stats(r['setup_calls'] for r in rows),
        'setup_calls_within_initial_two_steps': sum(t['stage']=='solver' and t['step']<=2 and t['category'] in ('workspace_discovery','setup_source_read','solver_stub_read') for t in ts),
        'setup_output_chars': sum(r['setup_output_chars'] for r in rows),
        'bootstrap_tool_chars_repeated_in_requests': sum(r['bootstrap_tool_message_chars'] for r in requests),
        'all_tool_chars_repeated_in_requests': sum(r['tool_message_chars'] for r in requests),
        'completion_tokens': sum(r['usage'].get('completion_tokens',0) for r in finals) if finals else None,
        'prompt_tokens': sum(r['usage'].get('prompt_tokens',0) for r in finals) if finals else None,
        'cached_prompt_tokens': sum((r['usage'].get('prompt_tokens_details') or {}).get('cached_tokens',0) for r in finals) if finals else None,
        'reply_reasoning_chars': sum(r['reasoning_chars'] for r in requests),
        'reply_content_chars': sum(r['content_chars'] for r in requests),
        'reply_tool_argument_chars': sum(r['tool_argument_chars'] for r in requests),
        'prompt_processing_seconds_sum': sum(t.get('prompt_ms',0)/1000 for t in timing),
        'decode_seconds_sum': sum(t.get('predicted_ms',0)/1000 for t in timing),
        'per_request_prefill_tokens_per_second': stats(t.get('prompt_per_second') for t in timing),
        'per_request_decode_tokens_per_second': stats(t.get('predicted_per_second') for t in timing),
        'http_status_counts': dict(Counter(str(r['http_status']) for r in requests)),
        'finish_reasons': dict(Counter(str(r['finish_reason']) for r in requests)),
        'tasks_using_no_write_rescue': sum('no_write_rescue' in r['steps_by_stage'] for r in rows),
        'tasks_using_thinking_repair': sum('first_candidate_thinking_repair' in r['steps_by_stage'] for r in rows),
        'nonthinking_root_requests': sum(r['root_call'] and r['thinking_options'].get('enable_thinking') is False for r in requests),
        'exact_duplicate_inspection_calls_after_first': sum(sum(n-1 for n in Counter(json.dumps(t['args'],sort_keys=True) for t in d['tools'] if t['category']=='training_inspection').values()) for d in tasks.values()),
        'exact_duplicate_tool_calls_after_first': sum(sum(n-1 for n in Counter((t['tool'],json.dumps(t['args'],sort_keys=True)) for t in d['tools']).values()) for d in tasks.values()),
        'helper_calls': sum(sum('llm_query(' in str(t['args']) for t in d['tools'] if t['category']=='training_inspection') for d in tasks.values()),
        'tool_error_markers': sum(t['error_marker'] for t in ts),
        'initial_system_chars': sum(len(str(m.get('content') or '')) for m in (initial or {}).get('messages',[]) if m.get('role')=='system'),
        'initial_tool_schema_chars': len(json.dumps((initial or {}).get('tools',[]))),
        'tool_schema_sizes': {t['function']['name']:len(json.dumps(t)) for t in (initial or {}).get('tools',[])},
    }
    errors = [{'task_id': task, **t} for task,d in tasks.items() for t in d['tools'] if t['error_marker'] or t['status']=='error']
    for e in errors:
        e['source_text_false_positive'] = e['category'] in ('setup_source_read','solver_stub_read','solver_read','other_file_read')
    summary['execution_error_markers_excluding_source_reads'] = sum(not e['source_text_false_positive'] for e in errors)
    return {'summary': summary, 'tasks': rows, 'requests': requests, 'errors': errors}


def main():
    AUDIT.mkdir(exist_ok=True, parents=True)
    result = {
        'schema': 'swift-prompt-tool-audit-v1',
        'query_labels_read': False,
        'notes': ['Setup categories are rule-based and independently inspectable.',
                  'Request seconds sum concurrent work; they are not run wall time.',
                  'Active base snapshot and unreturned responses are censored.',
                  'Usage totals exclude requests without final usage; reasoning/content chars include captured partial output.',
                  'Historical NVFP4 uses a different serving runtime and quantization; this is not an adapter-only ablation.'],
        'runs': {name:analyze(name,root) for name,root in RUNS.items()},
    }
    path = AUDIT / 'audit.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({n:r['summary'] for n,r in result['runs'].items()},indent=2))


if __name__ == '__main__':
    main()
