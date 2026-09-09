#!/usr/bin/env python3
"""Audit archived OpenCode SQLite/WAL traces without touching the originals.

Reads model messages and runtime timings, never task solutions. Completed-step
usage excludes interrupted generations; reasoning characters are not tokens.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile


def analyze(root):
    records = json.loads((root / 'final.records.json').read_text())['records']
    unique = {r['task_id']: r for r in records}
    tasks = []
    sources = {}
    for task_id, record in sorted(unique.items()):
        stage = next(s for s in record['stages'] if s['name'] == 'solver')
        source = root / 'scratch' / f'scratch_{task_id}' / '.local/share/opencode'
        with tempfile.TemporaryDirectory(prefix='opencode-sqlite-audit-') as temporary:
            directory = Path(temporary)
            for path in source.glob('opencode.db*'):
                sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
                shutil.copy2(path, directory / path.name)
            connection = sqlite3.connect(directory / 'opencode.db')
            messages = []
            for mid, created, updated, raw in connection.execute(
                'select id,time_created,time_updated,data from message order by time_created'
            ):
                message = json.loads(raw)
                if message.get('role') != 'assistant':
                    continue
                parts = [json.loads(r[0]) for r in connection.execute(
                    'select data from part where message_id=?', (mid,)
                )]
                messages.append(dict(
                    message_id=mid, completed=bool(message.get('finish')),
                    seconds=(updated-created)/1000,
                    finish=message.get('finish'), tokens=message.get('tokens', {}),
                    reasoning_characters=sum(len(p.get('text', '')) for p in parts if p.get('type') == 'reasoning'),
                    tool_calls=sum(p.get('type') == 'tool' for p in parts),
                    summary=bool(message.get('summary')),
                ))
            connection.close()
        long_steps = [m for m in messages if m['completed'] and m['tokens'].get('output', 0) >= 8192]
        tools = stage.get('tool_trace', [])
        tasks.append(dict(
            task_id=task_id, solver_seconds=stage['seconds'],
            solver_unchanged=record['solver_source_initial'] == record['solver_source_final'],
            training_verified=record['training_ok_final'],
            tool_counts=dict(Counter(t['name'] for t in tools)),
            completed_step_usage=stage['model_result'].get('usage'),
            reasoning_characters=sum(m['reasoning_characters'] for m in messages),
            long_output_steps=len(long_steps),
            long_output_seconds=sum(m['seconds'] for m in long_steps),
            assistant_messages=messages,
        ))
    timing = []
    for path in sorted(root.glob('llama-server-gpu*.log')):
        source_text = path.read_text()
        sources[path.name] = hashlib.sha256(source_text.encode()).hexdigest()
        prompt = re.findall(r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens', source_text)
        decode = re.findall(r'\|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens', source_text)
        seconds = sum(float(x[0]) for x in decode)/1000
        tokens = sum(int(x[1]) for x in decode)
        timing.append(dict(server=path.name, completed_prompt_seconds=sum(float(x[0]) for x in prompt)/1000,
                           completed_decode_seconds=seconds, completed_decode_tokens=tokens,
                           completed_decode_tokens_per_second=tokens/seconds if seconds else None))
    sources['final.records.json'] = hashlib.sha256((root/'final.records.json').read_bytes()).hexdigest()
    return dict(schema='opencode-l4-stall-audit-v1', archive=str(root),
                query_solutions_read=False, sources_sha256=sources, tasks=tasks, server_timings=timing,
                limitations=['Usage and final timing totals omit interrupted requests.',
                             'OpenCode reports reasoning tokens as zero; recovered text proves reasoning occurred.',
                             '8192 output tokens identifies long steps, not an exact reasoning-token count.',
                             'This four-task execution regression panel is not representative ARC evaluation.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['schema', 'server_timings']}))
