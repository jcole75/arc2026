"""CPU admission contracts for the fresh, independently served RL restart."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

from rlvr_core import digest, read_json, valid_grid
from rlvr_eval_policy import POLICY
from rlvr_prompt_presentation import user_text
from rlvr_second_answer_audit import replace_prompt

PARENT_SHA = '6be5744b0291768eebdb985f6b8629404063fc2b48e9601db295f43c6bef3c72'
DATA_SHA = 'd25726444c56b51844f7a652ab984e88f832fdbc154b59f585186ded437245cc'
CANARY = '007bbfb7'


def verify_manifest(bundle, expected=None):
    bundle = Path(bundle).resolve()
    if expected and digest(bundle/'SHA256SUMS') != expected:
        raise ValueError('bundle manifest identity changed')
    for line in (bundle/'SHA256SUMS').read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        path = (bundle/name).resolve()
        if not path.is_relative_to(bundle) or digest(path) != sha:
            raise ValueError('frozen bundle file differs: '+name)


def select_policy(result):
    if result.get('status') != 'complete':
        raise ValueError('policy selection requires an accepted completed comparison')
    plan = result['plan']
    if (plan.get('policy') != POLICY or plan.get('comparison') != 'optional_second_answer'
            or plan.get('presentation_by_arm') != {'base':'external', 'second':'external'}
            or plan.get('second_answer_by_arm') != {'base':False, 'second':True}):
        raise ValueError('parent effective policy differs from the audited external-board comparison')
    rates = {}
    for name in ('base', 'second'):
        arm = result['arms'][name]
        score, coverage = arm['score'], arm['execution']['coverage']
        seconds, rate = score['charged_seconds'], score['correct_outputs_per_hour']
        if (score['total_outputs'] != 50 or not 0 < seconds <= 3601
                or not math.isfinite(rate)
                or abs(rate - score['correct_top2']*3600/seconds) > 1e-7
                or coverage['returned_outputs'] != 50 or coverage['model_attempted_outputs'] != 50
                or coverage['execution_error_outputs'] or coverage['deadline_skipped_outputs']
                or arm['execution'].get('valid') is not True or arm['capture'].get('valid') is not True
                or arm['capture'].get('model_ids') != ['qwen38-nvfp4']):
            raise ValueError('policy selection lacks complete accepted model-execution evidence: '+name)
        rates[name] = rate
    return {'training_boards':'external', 'second_answer_phase':rates['second'] > rates['base'],
            'rule':'Higher full-denominator exact top2 per fully charged hour; ties retain one phase.',
            'correct_outputs_per_hour':rates, 'system_date':plan['system_prompt_date_iso'],
            'evidence_limit':'One sequential seed with a reused control; exploratory policy selection.'}


def query_block(task):
    """Independently construct only the fixed digits-format query input block."""
    parts = ['Training examples (compact digit format):']
    if not task.get('test'):
        raise ValueError('at least one visible query is required')
    for i, pair in enumerate(task['test']):
        if set(pair) != {'input'} or not valid_grid(pair['input']):
            raise ValueError('query labels or malformed inputs reached the actor contract')
        grid = pair['input']
        parts += [f'\nTest input {i} (shape {len(grid)}x{len(grid[0])}):',
                  '\n'.join(''.join(map(str,row)) for row in grid), f'Test output {i}:']
    return '\n'.join(parts)


def presentation_template(folder, task):
    rows = read_json(folder/'records.json')['records']
    if not rows or any(r['task_id'] != CANARY or r['prompt'] != rows[0]['prompt'] for r in rows):
        raise ValueError('invalid parent native canary prompt')
    prompt, block = rows[0]['prompt'], query_block(task)
    if prompt.count(block) != 1 or not prompt.endswith(block):
        raise ValueError('parent prompt does not have the expected external query block')
    initial = []
    for path in sorted((folder/'capture').glob('*/forwarded_request.body')):
        try:
            request = read_json(path)
        except (ValueError,UnicodeDecodeError):
            continue
        if not isinstance(request,dict) or not request.get('tools'):
            continue
        if any(m.get('role') in ('assistant','tool') for m in request.get('messages', [])):
            continue
        content = user_text(request['messages'])
        # The second-phase initial message also contains the first prompt.
        # Attribute using the parent's already passed explicit phase audit.
        initial.append((path.parent.name, content, request))
    audit = read_json(folder/'PRESENTATION_INTEGRITY.json')
    first_ids = {r['capture'] for r in audit['initial_requests'] if r['phase'] == 'first'}
    initial = [(text, request) for name,text,request in initial if name in first_ids]
    if not initial or len({text for text,_ in initial}) != 1:
        raise ValueError('parent lacks one exact first-phase native wrapper')
    wrapper, request = initial[0]
    replace_prompt(wrapper, prompt, prompt)  # Exact, unambiguous embedding.
    system = [m for m in request['messages'] if m.get('role') == 'system']
    sha = lambda value: hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return {'prompt_prefix':prompt[:-len(block)], 'canary_prompt':prompt, 'canary_wrapper':wrapper,
            'system_prompt_sha256':[sha(system)], 'tool_schema_sha256':[sha(request['tools'])],
            'parent_records_sha256':digest(folder/'records.json'),
            'parent_presentation_sha256':digest(folder/'PRESENTATION_INTEGRITY.json')}


def task_reference(template, tid, task):
    prompt = template['prompt_prefix'] + query_block(task)
    return {'prompts':{tid:prompt}, 'control_users':{tid:replace_prompt(
        template['canary_wrapper'],template['canary_prompt'],prompt)}}


def balanced_curriculum(tasks, manifest, seed, *, exclude=(CANARY,)):
    def size(t):
        return sum(len(row) for pair in t['train']+t['test']
                   for key in ('input','output') for row in pair.get(key,[]))
    rng, pools, metadata = random.Random(seed), {}, {}
    for source in ('official_evaluation','official_training'):
        ids = sorted((tid for tid in tasks if tid not in exclude
                      and manifest['source_by_task'].get(tid) == source),
                     key=lambda tid:(size(tasks[tid]),tid))
        buckets = [ids[i*len(ids)//4:(i+1)*len(ids)//4] for i in range(4)]
        for band,bucket in enumerate(buckets):
            rng.shuffle(bucket)
            for tid in bucket:
                metadata[tid] = {'task_id':tid,'source':source,'size_quartile':band,
                                 'visible_cells':size(tasks[tid])}
        pools[source] = []
        while any(buckets):
            for bucket in buckets:
                if bucket:
                    pools[source].append(bucket.pop())
    available = {source:len(ids) for source,ids in pools.items()}
    order = []
    while any(pools.values()):
        for ids in pools.values():
            if ids:
                order.append(ids.pop(0))
    if set(order) != set(tasks)-set(exclude) or len(order) != len(set(order)):
        raise ValueError('source curriculum is incomplete or contains an unknown source')
    return {'seed':seed,'task_order':order,'rows':[metadata[t] for t in order],
            'available_by_source':available,'excluded_acceptance_ids':list(exclude),
            'policy':'Alternate official source, round-robin within-source size quartiles; all sizes eligible.'}


def require_update(result, preflight, *, original_sha):
    gradient = result.get('backend_audit',{}).get('gradient_selection',{})
    if (result.get('status') != 'PASS' or result.get('native_rl_update') is not True
            or result.get('optimizer_updates') != 1 or result.get('optimizer_state_preserved') is not False
            or result.get('full_gradient_coverage') is not True
            or result.get('adapter_sha256') in (None,original_sha)
            or result.get('changed_adapter_tensors',0) <= 0
            or preflight.get('max_sequence_tokens') != 65536 or preflight.get('dropped_tokens') != 0
            or result.get('backend_audit',{}).get('usable_with_correction') is not True
            or gradient.get('selected_fraction') != 1 or gradient.get('skipped_requests') != 0):
        raise ValueError('fresh update has not passed full-action/backend/lineage acceptance')
    for key in ('gradient_norm','loss'):
        if not math.isfinite(result[key]) or (key == 'gradient_norm' and result[key] <= 0):
            raise ValueError('nonfinite or absent real gradient')
    return True
