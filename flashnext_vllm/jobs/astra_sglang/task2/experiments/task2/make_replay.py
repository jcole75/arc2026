"""Calibration conversations for expert pruning, rebuilt from this solution's own native traces.

Source: Kaggle v13 records (artifacts/kaggle-validation-13/records). Tasks in the 28-task holdout are excluded so
that the expert keep map is never calibrated on a task it is scored on. Only the model's own messages, tool
outputs and the task prompts (training pairs and test inputs) are included; no solutions.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arcsolver.agent import SYSTEM, normalize_calls  # noqa: E402
from arcsolver.grids import prompt  # noqa: E402


def conversation(task, record, max_chars):
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt(task, True)}]
    pending = []
    size = sum(len(m['content']) for m in messages)
    for event in record['transcript']:
        if 'turn' in event:
            calls, _ = normalize_calls(event.get('calls') or [], event['turn'])
            msg = {'role': 'assistant', 'content': event.get('content') or '',
                   'reasoning_content': event.get('reasoning') or ''}
            if calls:
                msg['tool_calls'] = calls
            pending = [c['id'] for c in calls]
            messages.append(msg)
            size += len(msg['content']) + len(msg['reasoning_content']) + sum(len(c['function']['arguments']) for c in calls)
            if not calls:
                messages.append({'role': 'user', 'content': 'Act on your current hypothesis: call python to measure or submit a complete transform. Keep reasoning brief.'})
        elif 'tool' in event and pending:
            messages.append({'role': 'tool', 'tool_call_id': pending.pop(0), 'content': str(event.get('output', ''))[:6000]})
            size += len(messages[-1]['content'])
        if size > max_chars:
            break
    # A request must end with a user/tool turn for the chat template.
    while messages[-1]['role'] == 'assistant':
        messages.pop()
    return messages, size


def main(out, max_chars=70000):
    hold = set(json.loads((ROOT / 'results-20261105/holdout28_task_ids.json').read_text()))
    tasks = json.loads((ROOT / 'data/arc-agi-2_evaluation_challenges.json').read_text())
    rows = []
    for path in sorted((ROOT / 'artifacts/kaggle-validation-13/records').glob('*.json')):
        rec = json.loads(path.read_text())
        if not rec.get('tokens') or rec['task_id'] in hold:
            continue
        task = {'train': tasks[rec['task_id']]['train'], 'test': [{'input': t['input']} for t in tasks[rec['task_id']]['test']]}
        messages, size = conversation(task, rec, max_chars)
        if len(messages) > 2:
            rows.append({'task_id': rec['task_id'], 'chars': size, 'messages': messages})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows))
    print(len(rows), 'conversations', sum(r['chars'] for r in rows) / 1e6, 'M chars', len({r['task_id'] for r in rows}), 'tasks')


if __name__ == '__main__':
    main(sys.argv[1])
