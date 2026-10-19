"""Host-side integrity and accounting for the optional executable second answer."""
import hashlib
import json
from pathlib import Path

from arc_second_answer import alternative_prompt
from rlvr_eval_policy import audit_evaluation_records
from rlvr_integrity import require_episode_isolation, tool_stream_integrity
from rlvr_prompt_presentation import user_text


def replace_prompt(wrapper, previous, replacement):
    variants = {(previous, replacement),
                (previous.replace('"', '\\"'), replacement.replace('"', '\\"'))}
    matches = [(old, new) for old, new in variants if wrapper.count(old) == 1]
    if len(matches) != 1:
        raise ValueError('ambiguous captured native prompt wrapper')
    old, new = matches[0]
    return wrapper.replace(old, new, 1)


def first_groups(folder):
    groups = {}
    for path in Path(folder).glob('scratch/two_answers/*/FIRST_ANSWER.json'):
        rows = json.loads(path.read_text())
        tid = path.parent.name
        if not rows or any(row.get('task_id') != tid for row in rows):
            raise ValueError('invalid preserved first-answer group')
        groups[tid] = (path, rows)
    return groups


def audit_records(folder, panel, records, *, inline, final=False):
    first_audit = audit_evaluation_records(panel, records, inline_training_boards=inline)
    groups = first_groups(folder)
    seconds = []
    promoted, skipped, attempted = set(), set(), set()
    for row in records:
        tid, index = row['task_id'], row['test_index']
        receipt = row.get('second_answer') or {}
        if not row.get('stages'):
            # A genuinely undispatched task remains a scored zero.
            continue
        if receipt.get('enabled') is not True:
            raise ValueError('missing explicit optional-phase receipt')
        if not receipt.get('attempted'):
            skipped.add(tid)
        if receipt.get('skip_reason') == 'insufficient_original_budget':
            if receipt.get('reserved_seconds') != 0 or row.get('second_answer_record'):
                raise ValueError('short window unexpectedly executed a second phase')
            continue
        path, original = groups[tid]
        if (str(path) != receipt.get('first_records_path') or
                hashlib.sha256(path.read_bytes()).hexdigest() != receipt.get('first_records_sha256')):
            raise ValueError('preserved first-answer records changed')
        expected = {i for i in range(len(panel[tid]['test']))}
        by_index = {r['test_index']: r for r in original}
        if len(original) != len(expected) or set(by_index) != expected:
            raise ValueError('first answer did not preserve the complete task')
        first = by_index[index]
        changed = {'attempt_2', 'attempt_2_source', 'second_answer', 'second_answer_record', 'seconds', 'settings'}
        # The scheduler annotates the completed worker result after the phase
        # has frozen FIRST_ANSWER.json. Check these host annotations separately;
        # they are not mutations of an answer or its execution evidence.
        if 'endpoint' in row and 'endpoint' not in first:
            if row['endpoint'] != first.get('settings',{}).get('base_url'):
                raise ValueError('scheduler endpoint differs from captured first-phase configuration')
            changed.add('endpoint')
        if 'fallback_priority' in row and 'fallback_priority' not in first:
            if type(row['fallback_priority']) is not int or row['fallback_priority'] < 0:
                raise ValueError('invalid scheduler priority annotation')
            changed.add('fallback_priority')
        phase_settings = {'second_answer_phase','second_answer_max_seconds','second_answer_reserve_fraction'}
        if ({k:v for k,v in row.get('settings',{}).items() if k not in phase_settings}
                != {k:v for k,v in first.get('settings',{}).items() if k not in phase_settings}):
            raise ValueError('second phase changed first-phase generation settings')
        if {k:v for k,v in row.items() if k not in changed} != {k:v for k,v in first.items() if k not in changed}:
            raise ValueError('second phase overwrote first-answer evidence')
        if row['attempt_1'] != first['attempt_1']:
            raise ValueError('first submitted answer was overwritten')
        workspace = Path(first['workspace'])
        if first.get('solver_source_final') is not None and (workspace/'solver.py').read_text() != first['solver_source_final']:
            raise ValueError('second phase altered the first solver')
        if receipt['first_deadline_unix'] > receipt['deadline_unix']:
            raise ValueError('first phase exceeded the enclosing deadline')
        other = row.get('second_answer_record')
        if receipt.get('attempted'):
            attempted.add(tid)
            if not other or (other['task_id'], other['test_index']) != (tid, index):
                raise ValueError('second answer lacks a matching output receipt')
            require_episode_isolation([other])
            if Path(other['workspace']).resolve() == workspace.resolve():
                raise ValueError('answer phases share a workspace')
            if other['prompt'] != first['prompt'] + alternative_prompt(original[0].get('solver_source_final')):
                raise ValueError('second prompt differs from source-only alternative contract')
            if receipt['second_deadline_unix'] > receipt['deadline_unix']:
                raise ValueError('second phase exceeded the original deadline')
            seconds.append(other)
        if row.get('attempt_2_source') == 'second_executable_answer':
            if (not other or not other.get('training_ok_final') or not other.get('source_written')
                    or row.get('attempt_2') != other.get('attempt_1')
                    or row.get('attempt_2') == row.get('attempt_1')
                    or first.get('attempt_2') not in (None, first.get('attempt_1'))):
                raise ValueError('second answer promotion violated the executable-candidate contract')
            promoted.add((tid, index))
        elif row.get('attempt_2') != first.get('attempt_2'):
            raise ValueError('unrecorded second-slot modification')
    second_audit = audit_evaluation_records(panel, seconds, inline_training_boards=inline)
    if final and first_audit['coverage']['returned_outputs'] != sum(len(t['test']) for t in panel.values()):
        raise ValueError('missing final administrative receipts')
    return {'valid':True, 'first_phase':first_audit, 'second_phase':second_audit,
            'second_attempted_tasks':sorted(attempted), 'second_skipped_tasks':sorted(skipped),
            'promoted_outputs':sorted(promoted), 'first_records_sha256':{
                tid:hashlib.sha256(path.read_bytes()).hexdigest() for tid,(path,_) in groups.items()}}


def audit_presentation(folder, panel, reference, *, final=False, records=()):
    expected = {(tid, 'first'): reference['control_users'][tid] for tid in panel}
    for tid, (_, first) in first_groups(folder).items():
        if tid not in panel or first[0]['prompt'] != reference['prompts'][tid]:
            raise ValueError('first prompt differs from selected presentation')
        expected[(tid, 'second')] = replace_prompt(reference['control_users'][tid],
            first[0]['prompt'], first[0]['prompt']+alternative_prompt(first[0].get('solver_source_final')))
    reverse = {value:key for key,value in expected.items()}
    if len(reverse) != len(expected):
        raise ValueError('ambiguous two-phase initial prompts')
    initial = []
    observed = {'first':set(), 'second':set()}
    tokens = {key:{'completed_requests':0,'incomplete_requests':0,'completion_tokens':0,
                  'reasoning_tokens_observed':0,'reasoning_telemetry_requests':0,'native_tool_calls':0}
              for key in ('first','second','unattributed')}
    for path in sorted((Path(folder)/'capture').glob('*/forwarded_request.body')):
        try:
            request = json.loads(path.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(request,dict) or 'messages' not in request:
            continue
        messages = request['messages']
        content = user_text(messages)
        key = reverse.get(content)
        is_initial = request.get('tools') and not any(m.get('role') in ('assistant','tool') for m in messages)
        if is_initial:
            if key is None:
                raise ValueError('initial request is not an exact declared first or source-only second prompt: '+str(path))
            tid, phase = key
            observed[phase].add(tid)
            initial.append({'capture':path.parent.name,'task_id':tid,'phase':phase,
                            'user_sha256':hashlib.sha256(content.encode()).hexdigest()})
        # Later histories can append training feedback. Attribute only when the
        # full original user prompt is still present; compactions stay unknown.
        matches = [(tid,phase) for (tid,phase), value in expected.items() if value in content]
        matches = [k for k in matches if k[1]=='second'] or matches
        phase = matches[0][1] if len(matches)==1 else 'unattributed'
        result_path = path.parent/'result.json'
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        complete = bool(result.get('complete') and result.get('upstream_status')==200)
        tokens[phase]['completed_requests' if complete else 'incomplete_requests'] += 1
        response_path = path.parent/'response.body'
        if complete and response_path.exists():
            response = response_path.read_text()
            if response.lstrip().startswith('{'):
                response = 'data: '+response+'\n\n'
            tokens[phase]['native_tool_calls'] += tool_stream_integrity(response)['parsed_tool_calls']
        usage_path = path.parent/'usage.json'
        if complete and usage_path.exists():
            usage = json.loads(usage_path.read_text()).get('usage') or {}
            tokens[phase]['completion_tokens'] += usage.get('completion_tokens',0) or 0
            reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
            if isinstance(reasoning,(int,float)):
                tokens[phase]['reasoning_tokens_observed'] += reasoning
                tokens[phase]['reasoning_telemetry_requests'] += 1
    if final:
        first_required = {r['task_id'] for r in records if r.get('stages')}
        second_required = {r['task_id'] for r in records if (r.get('second_answer') or {}).get('attempted')}
        if observed['first'] != first_required or observed['second'] != second_required:
            raise ValueError('actual initial requests do not match executed answer phases')
    return {'valid':True,'initial_requests':initial,
            'task_ids_by_phase':{p:sorted(ids) for p,ids in observed.items()},
            'tokens_by_phase':tokens,
            'token_caveat':'Only completed requests have counted usage; interrupted and unattributed tokens are not claimed complete.'}


def score_phases(panel, gold, records, scorer):
    first, second = {}, {}
    for row in records:
        tid,index = row['task_id'],row['test_index']
        if tid not in first:
            first[tid] = [{} for _ in panel[tid]['test']]
            second[tid] = [{} for _ in panel[tid]['test']]
        original = row
        receipt = row.get('second_answer') or {}
        if receipt.get('first_records_path'):
            original = next(r for r in json.loads(Path(receipt['first_records_path']).read_text()) if r['test_index']==index)
        first[tid][index] = {k:original.get(k) for k in ('attempt_1','attempt_2')}
        second[tid][index] = {k:(row.get('second_answer_record') or {}).get(k) for k in ('attempt_1','attempt_2')}
    before, after = scorer(panel,gold,first), scorer(panel,gold,second)
    return {'first_preserved_score':before,'second_alone_score':after}
