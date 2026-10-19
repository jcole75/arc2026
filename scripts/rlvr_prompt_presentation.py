"""Board-only presentation checks against a pinned external-context control."""
import hashlib
import json
from pathlib import Path


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def training_block(task):
    """Exact digits-format training fragment, with no behavioral instructions."""
    parts = []
    for index, pair in enumerate(task['train'], 1):
        for side in ('input', 'output'):
            grid = pair[side]
            if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
                raise ValueError('training grid must be nonempty and rectangular')
            if any(type(cell) is not int or not 0 <= cell <= 9 for row in grid for cell in row):
                raise ValueError('training grid must contain ARC palette integers')
            prefix = '\n' if side == 'input' else ''
            parts += [f'{prefix}Example {index} {side} (shape {len(grid)}x{len(grid[0])}):',
                      '\n'.join(''.join(str(cell) for cell in row) for row in grid)]
    if not parts:
        raise ValueError('a presentation comparison requires training pairs')
    return '\n'+'\n'.join(parts)


def inline_prompt(external, task):
    marker = '\n\nTest input 0 (shape '
    if external.count(marker) != 1:
        raise ValueError('external prompt does not contain exactly one first query heading')
    return external.replace(marker, training_block(task)+marker, 1)


def reference_prompts(records, panel):
    prompts = {}
    for row in records:
        tid = row['task_id']
        prompt = row.get('prompt')
        if tid not in panel or not isinstance(prompt, str) or not prompt:
            raise ValueError('missing or unknown control task prompt')
        if tid in prompts and prompts[tid] != prompt:
            raise ValueError('control output rows disagree on the shared task prompt')
        prompts[tid] = prompt
    if prompts.keys() != panel.keys():
        raise ValueError('control does not contain every panel task prompt')
    return prompts


def user_text(messages):
    parts = []
    for message in messages:
        if message.get('role') != 'user':
            continue
        content = message.get('content', '')
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list) and all(isinstance(p, dict) and p.get('type') == 'text' for p in content):
            parts.extend(p['text'] for p in content)
        else:
            raise ValueError('unexpected user content in board presentation audit')
    return '\n'.join(parts)


def audit_presentation_capture(root, panel, external_prompts, *, inline, control_users=None):
    expected = {tid: inline_prompt(external_prompts[tid], task) if inline else external_prompts[tid]
                for tid, task in panel.items()}
    observed, users = {}, {}
    initial_requests = 0
    for folder in sorted(Path(root).glob('*')):
        path = folder/'forwarded_request.body'
        if not path.is_file():
            path = folder/'request.body'
        if not path.is_file():
            continue
        try:
            request = json.loads(path.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(request, dict):
            continue
        messages = request.get('messages') or []
        if not request.get('tools') or any(m.get('role') in ('assistant','tool') for m in messages):
            continue
        content = user_text(messages)
        # The native OpenCode CLI preserves its shell-style quote escaping in
        # message content. Match that observed wrapper without changing it.
        matches = []
        for tid, prompt in expected.items():
            variants = {(prompt, external_prompts[tid]),
                        (prompt.replace('"', '\\"'), external_prompts[tid].replace('"', '\\"'))}
            matches.extend((tid, rendered, original) for rendered, original in variants
                           if content.count(rendered) == 1)
        if len(matches) != 1:
            raise ValueError('initial solver request does not match exactly one declared presentation: '+str(path))
        tid, rendered, original = matches[0]
        if content.count('Test input 0 (shape ') != 1:
            raise ValueError('query inputs duplicated in the initial request')
        recovered = content.replace(rendered, original, 1)
        if control_users is not None and recovered != control_users[tid]:
            raise ValueError('initial user message differs beyond training boards: '+tid)
        if tid in users and users[tid] != recovered:
            raise ValueError('initial user prompt differs between sessions: '+tid)
        users[tid] = recovered
        observed[tid] = {'declared_task_prompt_sha256':text_hash(expected[tid]),
                        'external_task_prompt_sha256':text_hash(external_prompts[tid]),
                        'training_pair_count':len(panel[tid]['train']),
                        'query_input_count':len(panel[tid]['test']),
                        'initial_user_sha256':text_hash(content),
                        'recovered_external_user_sha256':text_hash(recovered)}
        initial_requests += 1
    return {'valid':True, 'presentation':'inline_boards_only' if inline else 'external',
            'initial_requests':initial_requests, 'task_ids':sorted(observed), 'tasks':observed,
            'control_user_text':users}


def effective_server_command(command):
    output = []
    index = 0
    while index < len(command):
        if command[index] in ('--name', '--label'):
            index += 2
        else:
            output.append(command[index]); index += 1
    return output
