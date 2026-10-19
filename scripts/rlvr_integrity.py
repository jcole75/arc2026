"""Checks for serving failures and actual completed-task coverage."""
from __future__ import annotations

import json
import re
from pathlib import Path


TOOL_BLOCK = re.compile(r'<tool_call>\s*(?:<function[=>]|\{\s*"(?:name|function)")', re.S)


def tool_stream_integrity(text):
    reasoning, content, calls = [], [], set()
    finishes = []
    for event in text.replace('\r\n', '\n').split('\n\n'):
        payload = '\n'.join(line[5:].lstrip() for line in event.splitlines()
                            if line.startswith('data:'))
        if not payload or payload.strip() == '[DONE]':
            continue
        value = json.loads(payload)
        for choice in value.get('choices', []):
            delta = choice.get('delta') or choice.get('message') or {}
            reasoning.append(delta.get('reasoning') or delta.get('reasoning_content') or '')
            content.append(delta.get('content') or '')
            for tool in delta.get('tool_calls') or []:
                calls.add(tool.get('index', tool.get('id', 0)))
            if choice.get('finish_reason'):
                finishes.append(choice['finish_reason'])
    swallowed = bool(TOOL_BLOCK.search(''.join(reasoning)))
    unparsed_content = bool(TOOL_BLOCK.search(''.join(content))) and not calls
    return {'parsed_tool_calls': len(calls), 'tool_markup_in_reasoning': swallowed,
            'unparsed_tool_markup_in_content': unparsed_content,
            'finish_reason': finishes[-1] if finishes else None,
            'valid': not (swallowed or unparsed_content)}


def require_tool_integrity(text):
    result = tool_stream_integrity(text)
    if not result['valid']:
        raise ValueError('parser integrity: executable tool markup was not delivered as a tool call')
    return result


def audit_capture_tools(root: Path):
    rows = []
    for folder in sorted(root.glob('*')):
        if not (folder / 'result.json').is_file() or not (folder / 'response.body').is_file():
            continue  # In-flight requests are not completed evidence.
        result = json.loads((folder / 'result.json').read_text())
        if not result.get('complete') or result.get('upstream_status') != 200:
            continue
        text = (folder / 'response.body').read_text()
        if text.lstrip().startswith('{'):
            text = 'data: ' + text + '\n\n'
        receipt = require_tool_integrity(text)
        rows.append({'capture': folder.name, **receipt})
    return {'requests': len(rows), 'parsed_tool_calls': sum(row['parsed_tool_calls'] for row in rows),
            'valid': True, 'rows': rows}


def completed_coverage(panel, records):
    expected = {(task_id, index) for task_id, task in panel.items() for index in range(len(task['test']))}
    seen, written, verified, attempted, execution_errors, skipped = set(), set(), set(), set(), set(), set()
    for row in records:
        key = (row.get('task_id'), row.get('test_index'))
        if key not in expected or key in seen:
            raise ValueError('foreign or duplicate returned-output receipt')
        seen.add(key)
        if row.get('execution_status') == 'not_started_deadline_exhausted':
            skipped.add(key)
        if str(row.get('error') or '').startswith(('fallback worker failed:', 'AIRV ')):
            execution_errors.add(key)
        for stage in row.get('stages') or []:
            model_result = stage.get('model_result') or {}
            usage = model_result.get('usage') or {}
            if (any(isinstance(usage.get(k), (int, float)) and usage[k] > 0
                    for k in ('input_tokens', 'output_tokens', 'total_tokens'))
                    or stage.get('tool_trace') or stage.get('content') or stage.get('reasoning')):
                attempted.add(key)
                break
        if row.get('source_written') is True:
            written.add(key)
        if row.get('training_ok_final') is True:
            verified.add(key)
    return {'returned_outputs': len(seen), 'pending_outputs': len(expected - seen),
            'administrative_returned_outputs': len(seen),
            'model_attempted_outputs': len(attempted),
            'not_model_attempted_outputs': len(expected - attempted),
            'execution_error_outputs': len(execution_errors),
            'deadline_skipped_outputs': len(skipped),
            'solver_written_outputs': len(written), 'training_verified_outputs': len(verified),
            'total_outputs': len(expected)}


def require_episode_isolation(records):
    if not records:
        raise ValueError('missing host protocol audit')
    for row in records:
        if (row.get('second_answer') or {}).get('attempted'):
            second = row.get('second_answer_record') or {}
            if ((second.get('task_id'), second.get('test_index')) !=
                    (row.get('task_id'), row.get('test_index')) or not second
                    or second.get('second_answer_record')):
                raise ValueError('missing or foreign second-phase isolation receipt')
            require_episode_isolation([second])
        audit = row.get('audit') or {}
        preflight = audit.get('workspace_preflight') or {}
        if not (audit.get('protocol_clean') is True and audit.get('filesystem_sandboxed') is True
                and audit.get('sandbox_network_mode') == 'isolated'
                and preflight.get('label_free_test_projection') is True
                and preflight.get('test_solution_keys_present') is False):
            raise ValueError('missing or failed host label-isolation/protocol receipt')
