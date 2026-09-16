#!/usr/bin/env python3
"""Bounded depth-one RLM helpers for the training-only ARC REPL.

The model endpoint is the existing isolated loopback relay. Helper completions
share the root task deadline, and their full prompts, responses and usage are
journaled. Query inputs and labels are never loaded by this module.
"""
import json
import fcntl
import time
from pathlib import Path
from urllib import request
from urllib.parse import urlparse

CONFIG_NAME = 'rlm_config.json'
JOURNAL_NAME = 'rlm_calls.jsonl'
STATE_NAME = '.rlm-call-count'
MAX_CALLS = 2
MAX_INPUT_CHARS = 24000
MAX_TOKENS = 8192
CALL_SECONDS = 90

RLM_PROMPT = """The training examples are external context in a persistent Python REPL.
`train` is a list of dictionaries with integer grids at pair["input"] and
pair["output"]. Inspect the data programmatically; print selected examples,
objects, or summaries when useful. Variables and imports persist between cells.

Run a cell with:
python3 arc_training_repl.py <<'PY'
for i, pair in enumerate(train):
    print(i, len(pair["input"]), len(pair["input"][0]),
          len(pair["output"]), len(pair["output"][0]))
PY

You can call `llm_query(question, context)` from a cell to ask a helper model
about selected training examples or derived summaries. `context` can be a string,
list or dictionary; only that context and your question reach the helper. Its
response is a dictionary with content, reasoning, error and finish_reason.
Use helper calls when useful for the transformation; they have no tools and their
suggestions are fallible. Up to two calls are available per task, each with up to
8192 generated tokens and 90 seconds, within your existing task deadline. Calls
are sequential and do not increase per-task simultaneous model requests.

REPL cells have a 100-second limit and return up to 24000 characters. Keep query
inputs out of REPL cells and helper calls. Save the final general transform(grid)
in solver.py and verify it with the unchanged tests.py.
"""


def external_context_readme():
    return '# ARC task workspace\n\n' + RLM_PROMPT + '\n'


def make_helper(workspace):
    workspace = Path(workspace)
    config = json.loads((workspace / CONFIG_NAME).read_text())
    task_deadline = float(config['deadline_unix']) if config['deadline_unix'] is not None else float('inf')
    parsed = urlparse(config['base_url'])
    if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}:
        raise ValueError('RLM helpers require the isolated local model endpoint')
    thinking_budget = config.get('helper_thinking_budget')
    if thinking_budget is not None:
        if isinstance(thinking_budget, bool) or not isinstance(thinking_budget, int) or not 0 < thinking_budget < MAX_TOKENS:
            raise ValueError('Helper thinking budget must leave room for a final answer')
    reasoning_effort = config.get('helper_reasoning_effort')
    if reasoning_effort not in {None, 'low', 'medium', 'xhigh'}:
        raise ValueError('Unsupported helper reasoning effort')
    endpoint = config['base_url'].rstrip('/') + '/v1/arc-rlm/chat/completions'

    def query_impl(question, context):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('question must be a nonempty string')
        context_text = context if isinstance(context, str) else json.dumps(context)
        prompt = question + '\n\nSelected training context:\n' + context_text
        if len(prompt) > MAX_INPUT_CHARS:
            raise ValueError('Select a smaller context: helper input exceeds 24000 characters')
        remaining = task_deadline - time.time()
        if remaining <= 5:
            raise TimeoutError('Original task deadline reached')
        # The REPL serves cells sequentially. Persist counts across stage restarts.
        count_path = workspace / STATE_NAME
        count = int(count_path.read_text()) if count_path.exists() else 0
        if count >= MAX_CALLS:
            raise RuntimeError('Two helper calls already used for this task')
        count_path.write_text(str(count + 1))
        started = time.time()
        deadline = min(task_deadline - 2, started + CALL_SECONDS)
        payload = {
            'model': config['model_id'],
            'messages': [
                {'role': 'system', 'content': 'Help infer a general ARC transformation from the supplied training context. Explain useful hypotheses or code; identify uncertainty. You have no tools or query examples.'},
                {'role': 'user', 'content': prompt},
            ],
            'stream': True, 'stream_options': {'include_usage': True},
            'max_tokens': MAX_TOKENS, 'temperature': 0.6,
            'seed': int(config.get('seed', 20260909)) + count + 1,
            'chat_template_kwargs': {'enable_thinking': True},
        }
        # Opt-in policy fields: absent values preserve frozen legacy behavior.
        # A total output cap alone can be exhausted entirely by reasoning.
        if thinking_budget is not None:
            payload['thinking_token_budget'] = thinking_budget
        if reasoning_effort is not None:
            payload['chat_template_kwargs']['reasoning_effort'] = reasoning_effort
        event = {'name': f'rlm_helper_{count + 1}', 'depth': 1, 'prompt': prompt,
                 'started_unix': started, 'content': '', 'reasoning': '',
                 'usage': {}, 'usage_incomplete': True, 'finish_reason': None,
                 'error': None, 'max_tokens': MAX_TOKENS,
                 'thinking_token_budget': thinking_budget,
                 'reasoning_effort': reasoning_effort}
        # Write a start receipt so interrupted calls are not silently omitted.
        with (workspace / JOURNAL_NAME).open('a') as journal:
            journal.write(json.dumps({**event, 'event': 'started'}) + '\n')
        req = request.Request(endpoint, data=json.dumps(payload).encode(),
                              headers={'Content-Type': 'application/json'})
        try:
            with request.urlopen(req, timeout=max(1, deadline-time.time())) as response:
                while True:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        raise TimeoutError('Helper call deadline reached')
                    # The socket timeout must follow the absolute deadline even
                    # while the model continues sending individual SSE events.
                    response.fp.raw._sock.settimeout(remaining)
                    line = response.readline()
                    if not line:
                        break
                    if not line.startswith(b'data:'):
                        continue
                    data = line[5:].strip()
                    if data == b'[DONE]':
                        break
                    chunk = json.loads(data)
                    if chunk.get('usage'):
                        event['usage'] = chunk['usage']
                        event['usage_incomplete'] = False
                    for choice in chunk.get('choices', []):
                        delta = choice.get('delta') or {}
                        event['content'] += delta.get('content') or ''
                        event['reasoning'] += delta.get('reasoning_content') or delta.get('reasoning') or ''
                        if choice.get('finish_reason'):
                            event['finish_reason'] = choice['finish_reason']
        except Exception as exc:
            event['error'] = f'{type(exc).__name__}: {exc}'
        event['seconds'] = time.time() - started
        with (workspace / JOURNAL_NAME).open('a') as journal:
            journal.write(json.dumps({**event, 'event': 'finished'}) + '\n')
        return {key: event[key] for key in ('content', 'reasoning', 'finish_reason', 'error')}

    def llm_query(question, context):
        # Reject concurrent calls, including user-created REPL threads. One
        # helper replaces the waiting root request instead of adding streams.
        with (workspace / '.rlm-request.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('A helper request is already active for this task') from exc
            return query_impl(question, context)

    return llm_query


def helper_stages(workspace):
    path = Path(workspace) / JOURNAL_NAME
    stages = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            stages[event['name']] = event
    result = list(stages.values())
    for stage in result:
        stage['model_result'] = {'usage': stage.get('usage') or {},
                                 'error': stage.get('error'),
                                 'finish_reason': stage.get('finish_reason')}
    return result
