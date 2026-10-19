#!/usr/bin/env python3
"""Read archived prompts and receipts; never dispatch inference or edit a run."""
import hashlib
import json
import re
import shutil
import sqlite3
from pathlib import Path

REPO = Path('/home/jcole75/arc2026')
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
OUT = REPO / 'docs/experiments/arc2_training_pair_history_audit_20260924'
PAYLOAD = ARCHIVE / 'arc2_training_pair_history_audit_20260924'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def text_content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return '\n'.join(p.get('text', '') for p in value if isinstance(p, dict))
    return ''


def normalized(value):
    return value.replace('\\"', '"').strip().strip('"').strip()


def prompt_stats(prompt):
    return {
        'characters': len(prompt),
        'sha256': hashlib.sha256(prompt.encode()).hexdigest(),
        'training_input_headings': len(re.findall(r'Example \d+ input \(shape', prompt)),
        'training_output_headings': len(re.findall(r'Example \d+ output \(shape', prompt)),
        'test_input_headings': len(re.findall(r'Test input \d+ \(shape', prompt)),
        'external_context_instruction': 'training examples are external context' in prompt,
    }


def records_audit(name, records_path, capture=None):
    records_path = Path(records_path)
    data = load(records_path)
    unique = {r['task_id']: r for r in data['records']}
    rows = []
    for tid, row in sorted(unique.items()):
        prompt = row.get('prompt', '')
        dest = PAYLOAD / name / f'{tid}.prompt.txt'
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(prompt)
        rows.append({'task_id': tid, **prompt_stats(prompt), 'prompt_file': str(dest)})
    matched = {}
    if capture:
        for request in sorted(Path(capture).glob('*/request.body')):
            try:
                body = load(request)
            except (ValueError, UnicodeDecodeError):
                continue
            messages = body.get('messages', [])
            if any(m.get('role') in ('assistant', 'tool') for m in messages):
                continue
            user = normalized('\n'.join(text_content(m.get('content')) for m in messages if m.get('role') == 'user'))
            for tid, row in unique.items():
                if tid not in matched and normalized(row.get('prompt', '')) in user:
                    matched[tid] = {'request_path': str(request), 'request_sha256': sha(request), **prompt_stats(user)}
            if len(matched) == len(unique):
                break
    metadata = data.get('metadata', {})
    return {
        'records_path': str(records_path), 'records_sha256': sha(records_path),
        'task_count': len(unique), 'output_rows': len(data['records']),
        'tasks_with_inline_boards': sum(x['training_input_headings'] > 0 for x in rows),
        'tasks_with_external_context_instruction': sum(x['external_context_instruction'] for x in rows),
        'capture_matched_initial_tasks': len(matched), 'capture': matched, 'prompts': rows,
        'settings': {k: metadata.get(k) for k in (
            'concurrency', 'context_size', 'output_limit', 'elapsed_seconds', 'stage_timeout',
            'no_task_timeout', 'max_unmodified_solver_steps', 'structured_synthesis_prompt',
            'stop_on_training_pass', 'no_write_rescue_timeout', 'code_only_phase2_prompt')},
    }


def reveal_audit():
    root = ARCHIVE / 'qwen38_opencode_two_pair_reveal_dev4_recovered_gh200b_20260901'
    result = {'summary_path': str(root/'combined_audit/summary.json'),
              'summary_sha256': sha(root/'combined_audit/summary.json'),
              'summary': load(root/'combined_audit/summary.json'), 'tasks': []}
    for line in (root/'reveal_recovery/generation_attempts.jsonl').read_text().splitlines():
        r = json.loads(line)
        tid = r['task_id']
        item = {'task_id': tid, 'session_id': r.get('session_id'),
                'revealed_indices_by_round': [s.get('revealed_indices') for s in r['rounds']]}
        source = root/'reveal_recovery/stateful_reveal'/tid/'workspace/.local/share/opencode/opencode.db'
        copy_dir = PAYLOAD/'reveal_sqlite'/tid
        copy_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ['', '-wal', '-shm']:
            f = Path(str(source)+suffix)
            if f.exists():
                shutil.copy2(f, copy_dir/f.name)
        item['source_database_sha256'] = sha(source)
        wal = Path(str(source)+'-wal')
        item['source_wal_sha256'] = sha(wal) if wal.exists() else None
        conn = sqlite3.connect('file:'+str(copy_dir/'opencode.db')+'?mode=ro', uri=True)
        messages = []
        for mid, raw in conn.execute('SELECT id,data FROM message ORDER BY time_created,id'):
            msg = json.loads(raw)
            if msg.get('role') != 'user':
                continue
            parts = [json.loads(x[0]) for x in conn.execute('SELECT data FROM part WHERE message_id=? ORDER BY time_created,id',(mid,))]
            prompt = '\n'.join(p.get('text','') for p in parts if p.get('type') == 'text')
            dest = PAYLOAD/'reveal_prompts'/f'{tid}_{len(messages):02}.txt'
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(prompt)
            messages.append({'message_id': mid, 'path': str(dest), **prompt_stats(prompt), 'excerpt': prompt[:600]})
        conn.close()
        item['native_user_messages'] = messages
        result['tasks'].append(item)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PAYLOAD.mkdir(parents=True, exist_ok=True)
    root = ARCHIVE/'opencode_rlm_matched_random15_20260908'
    results = {'scope': 'Read-only archived prompt audit; no inference, training or prompt deployment.'}
    for arm in ['original', 'rlm']:
        results['sept8_'+arm] = records_audit('sept8_'+arm, root/arm/'pilot/records.json', root/arm/'http_capture')
        results['sept8_'+arm]['clock'] = load(root/arm/'CLOCK.json')
        results['sept8_'+arm]['score'] = load(REPO/'eval_out/opencode_rlm_matched_public_pairs_20260908/random15/live_score'/f'OFFICIAL_QUERY_SCORE_{arm}.json')['current']
    root = ARCHIVE/'gh200-experiment-archives/20260826T2305Z-gh200a-best44-compat-c8-complete'
    results['aug26_best44'] = records_audit('aug26_best44', next(root.glob('*.records.json')))
    results['aug26_best44']['presentation_status'] = 'UNKNOWN_FROM_THIS_ARCHIVE'
    results['aug26_best44']['limitation'] = (
        'The old record prompt field contains instruction templates without task boards. '
        'No initial HTTP capture was found in this archive. Zero board headings here '
        'must not be interpreted as evidence that the model did not receive boards.'
    )
    results['sept1_reveal'] = reveal_audit()
    for name in ['opencode_rlm_training15_20260907', 'opencode_training_repl_train15_20260907']:
        root = ARCHIVE/name
        results[name] = records_audit(name, root/'pilot/records.json', root/'http_capture' if (root/'http_capture').exists() else None)
    (OUT/'HISTORICAL_PROMPTS.json').write_text(json.dumps(results,indent=2)+'\n')
    for name,d in results.items():
        if isinstance(d,dict) and 'task_count' in d:
            print(name,{k:d[k] for k in ('task_count','tasks_with_inline_boards','tasks_with_external_context_instruction','capture_matched_initial_tasks')})
    for task in results['sept1_reveal']['tasks']:
        print('reveal',task['task_id'],task['revealed_indices_by_round'],len(task['native_user_messages']))


if __name__ == '__main__':
    main()
